"""FR3 + Robotiq peg-in-hole task configuration."""

from collections.abc import Mapping
import math
from pathlib import Path
import time

from absl import logging
from dm_env import specs
from gdm_robotics.interfaces import types as gdmr_types
import mujoco
from mujoco_playground import asset
from mujoco_playground.robots.fr3_robotiq.sim import constant
from mujoco_playground.robots.fr3_robotiq.sim import scene
from mujoco_playground.tasks.manipulation.peg_in_hole import mdp
from mujoco_playground.tasks.manipulation.peg_in_hole import process_mjcf
from mujoco_playground.tasks.manipulation.peg_in_hole import reset
from mujoco_playground.tasks.manipulation.peg_in_hole import task as peg_task
from mujoco_playground.tasks.manipulation.peg_in_hole import world_assets
import numpy as np
from reaf.core import commands_processor
from reaf.simulation import torch as sim_device
from reaf.simulation.torch import action_history
from reaf.simulation.torch import flat_scene as config
from reaf.simulation.torch import types
from reaf.simulation.torch._src.core import device as device_module
from reaf.simulation.torch._src.core import simulator as simulator_module
import torch

_FINGER_GEOMS = (
    "robotiq/right_pad1",
    "robotiq/right_pad2",
    "robotiq/left_pad1",
    "robotiq/left_pad2",
)
_FINGER_FRICTION_RANGE = (1.41, 2.0)
_FINGER_CONTACT_TIMECONST_RANGE = (0.78, 1.34)
_GRIPPER_FORCE_CAP_RANGE = (1.41, 2.83)
_ARM_KP = 80.0
_ARM_KD = 20.0
_ACTOR_HISTORY_FRAMES = 30


class _GripperKinematicsDevice(device_module.Device):
  """Measures gripper position, Euler orientation, and world-frame twist."""

  _SENSOR_SUFFIXES = ("pos", "quat", "linvel", "angvel")

  def __init__(self, *, site_name: str):
    self._site_name = site_name
    self._sensor_names = {
        suffix: f"peg_in_hole_ee_{suffix}" for suffix in self._SENSOR_SUFFIXES
    }
    self._sensor_slices: dict[str, slice] = {}

  @property
  def name(self) -> str:
    return "ee_kinematics"

  def configure_spec(self, spec: mujoco.MjSpec) -> mujoco.MjSpec:
    for suffix, sensor_type in zip(
        self._SENSOR_SUFFIXES,
        (
            mujoco.mjtSensor.mjSENS_FRAMEPOS,
            mujoco.mjtSensor.mjSENS_FRAMEQUAT,
            mujoco.mjtSensor.mjSENS_FRAMELINVEL,
            mujoco.mjtSensor.mjSENS_FRAMEANGVEL,
        ),
        strict=True,
    ):
      spec.add_sensor(
          name=self._sensor_names[suffix],
          type=sensor_type,
          objtype=mujoco.mjtObj.mjOBJ_SITE,
          objname=self._site_name,
      )
    return spec

  def initialize(self, simulator: simulator_module.Simulator) -> None:
    for suffix, name in self._sensor_names.items():
      sensor = simulator.mj_model.sensor(name)
      start = int(sensor.adr[0])
      self._sensor_slices[suffix] = slice(start, start + int(sensor.dim[0]))

  def reset(
      self,
      simulator: simulator_module.Simulator,
      env_mask: torch.Tensor | None = None,
  ) -> None:
    del simulator, env_mask

  def substep_measurements_spec(self) -> Mapping[str, specs.Array]:
    return {"ee_kinematics/pose_twist": specs.Array((12,), np.float32)}

  def get_measurements(
      self, simulator: simulator_module.Simulator
  ) -> Mapping[str, torch.Tensor]:
    sensors = simulator.data.sensordata
    pos = sensors[:, self._sensor_slices["pos"]]
    quat = sensors[:, self._sensor_slices["quat"]]
    w, x, y, z = quat.unbind(dim=-1)
    roll = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = torch.asin(torch.clamp(2 * (w * y - z * x), -1.0, 1.0))
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    euler = torch.stack((roll, pitch, yaw), dim=-1)
    twist = torch.cat(
        (
            sensors[:, self._sensor_slices["linvel"]],
            sensors[:, self._sensor_slices["angvel"]],
        ),
        dim=-1,
    )
    return {"ee_kinematics/pose_twist": torch.cat((pos, euler, twist), dim=-1)}


class _ArmTargetProcessor(commands_processor.CommandsProcessor):
  """Adds the fixed closed-gripper command to seven arm position targets."""

  @property
  def name(self) -> str:
    return "arm_target"

  def consumed_commands_spec(
      self,
  ) -> Mapping[str, gdmr_types.AnyArraySpec]:
    return {
        "actions": gdmr_types.UnboundedArraySpec(
            shape=(len(constant.ARM_ACTUATORS),), dtype=np.float32
        )
    }

  def produced_commands_keys(self) -> set[str]:
    return {"robot/ctrl"}

  def reset(self, env_mask: torch.Tensor | None = None) -> None:
    del env_mask

  def process_commands(
      self, consumed_commands: Mapping[str, torch.Tensor]
  ) -> Mapping[str, torch.Tensor]:
    arm_targets = consumed_commands["actions"]
    closed_gripper = torch.full_like(arm_targets[:, :1], 255.0)
    return {"robot/ctrl": torch.cat((arm_targets, closed_gripper), dim=-1)}


def _actor_state(features: Mapping[str, torch.Tensor]) -> torch.Tensor:
  """Returns the 33D actor state, excluding the gripper actuator."""
  return torch.cat(
      (
          features["robot_state/joint_pos"][:, :7],
          features["robot_state/joint_vel"][:, :7],
          features["ee_kinematics/pose_twist"],
          features["actions"][:, :7],
      ),
      dim=-1,
  )


def _peg_pose_relative_to_plate(
    features: Mapping[str, torch.Tensor],
) -> torch.Tensor:
  """Returns peg translation and roll-pitch-yaw in the plate frame."""
  plate_rot = features["peg_hole_geometry/plate_xmat"].reshape(-1, 3, 3)
  peg_rot = features["peg_hole_geometry/peg_xmat"].reshape(-1, 3, 3)
  plate_rot_t = plate_rot.transpose(-1, -2)
  relative_pos = torch.einsum(
      "bij,bj->bi",
      plate_rot_t,
      features["peg_hole_geometry/peg_pos"]
      - features["peg_hole_geometry/plate_pos"],
  )
  relative_rot = plate_rot_t @ peg_rot
  roll = torch.atan2(relative_rot[:, 2, 1], relative_rot[:, 2, 2])
  pitch = torch.asin(torch.clamp(-relative_rot[:, 2, 0], -1.0, 1.0))
  yaw = torch.atan2(relative_rot[:, 1, 0], relative_rot[:, 0, 0])
  return torch.cat(
      (relative_pos, torch.stack((roll, pitch, yaw), dim=-1)), dim=-1
  )


def _log_uniform(bounds: tuple[float, float]) -> float:
  return float(np.exp(np.random.uniform(np.log(bounds[0]), np.log(bounds[1]))))


def _robot_spec_with_contact_scales(
    scales: dict[str, float],
    gravity_compensation: bool = True,
    robot_spec_fn=scene.fr3_robotiq,
) -> mujoco.MjSpec:
  """Builds the FR3 spec with joint impedance and sampled contact parameters."""
  spec = robot_spec_fn()
  if gravity_compensation:
    for body in spec.bodies:
      if body.name != "world":
        body.gravcomp = 1.0
  for name in constant.ARM_ACTUATORS:
    actuator = spec.actuator(name)
    if actuator is None:
      raise ValueError(f"FR3/Robotiq spec is missing arm actuator {name!r}.")
    actuator.gaintype = mujoco.mjtGain.mjGAIN_FIXED
    actuator.biastype = mujoco.mjtBias.mjBIAS_AFFINE
    actuator.gainprm[0] = _ARM_KP
    actuator.biasprm[1] = -_ARM_KP
    actuator.biasprm[2] = -_ARM_KD

  for name in _FINGER_GEOMS:
    geom = spec.geom(name)
    if geom is None:
      raise ValueError(f"FR3/Robotiq spec is missing finger geom {name!r}.")
    friction = np.asarray(geom.friction).copy()
    friction[0] *= scales["finger_friction"]
    geom.friction = friction
    solref = np.asarray(geom.solref).copy()
    solref[0] *= scales["finger_contact_timeconst"]
    geom.solref = solref

  actuator = spec.actuator(constant.GRIPPER_ACTUATOR)
  if actuator is None:
    raise ValueError("FR3/Robotiq spec is missing its gripper actuator.")
  actuator.forcerange = (
      np.asarray(actuator.forcerange).copy() * scales["gripper_force_cap"]
  )
  return spec


def _base_peg_in_hole_env(
    xml_path: str | None = None,
    plate_pos: tuple[float, float, float] | None = None,
    peg_pos: tuple[float, float, float] | None = None,
    peg_quat: tuple[float, float, float, float] | None = None,
    generate_mjfit_object: bool = False,
    mjfit_output_dir: str | None = None,
    mjfit_parameters: dict[str, float] | None = None,
    robot_contact_scales: dict[str, float] | None = None,
    gravity_compensation: bool = True,
    nworld: int = 1,
    robot_spec_factory=scene.fr3_robotiq,
) -> config.Environment:
  """Builds the peg-in-hole task around the FR3 + Robotiq model.

  When ``generate_mjfit_object`` is true, one randomized peg and fixture pair
  is generated per world and remains fixed across resets. Otherwise,
  ``xml_path`` must point to a preprocessed peg/plate MJCF; relative filenames
  also resolve under
  ``peg_xmls`` when they are not found from the current working directory.
  ``gravity_compensation`` defaults to true and compensates the robot and
  gripper bodies; the free peg and fixture retain their own gravity settings.
  """
  world_paths = None
  world_sites = None
  world_plate_sites = None
  peg_assets = plate_assets = None
  if nworld < 1:
    raise ValueError("nworld must be positive.")
  if generate_mjfit_object:
    output_dir = (
        Path(mjfit_output_dir).expanduser()
        if mjfit_output_dir is not None
        else Path.home() / ".cache" / "mujoco_playground" / "peg_in_hole"
    )
    rng = np.random.default_rng(np.random.randint(0, 2**32))
    logging.info(
        "Peg-in-hole: generating or loading assets for %d worlds in %s",
        nworld,
        output_dir,
    )
    started = time.monotonic()
    world_paths = []
    for index in range(nworld):
      world_paths.append(
          str(
              process_mjcf.generate_randomized_mjfit_xml(
                  output_dir, parameters=mjfit_parameters, rng=rng
              )
          )
      )
      world_assets.log_progress("asset generation", index + 1, nworld, started)
    xml_path = world_paths[0]
    if nworld > 1:
      peg_assets, plate_assets, world_sites, world_rims, world_heights = (
          world_assets.world_geometry(world_paths)
      )
    else:
      world_paths = None
  else:
    peg_xml_dir = Path(__file__).resolve().parents[1] / "peg_xmls"
    if xml_path is None:
      xml_path = str(peg_xml_dir / "peg_with_sites.xml")
    else:
      requested_xml = Path(xml_path).expanduser()
      if not requested_xml.is_absolute() and not requested_xml.is_file():
        packaged_xml = peg_xml_dir / requested_xml
        if packaged_xml.is_file():
          xml_path = str(packaged_xml)

  if robot_contact_scales is None:
    robot_contact_scales = {
        "finger_friction": _log_uniform(_FINGER_FRICTION_RANGE),
        "finger_contact_timeconst": _log_uniform(
            _FINGER_CONTACT_TIMECONST_RANGE
        ),
        "gripper_force_cap": _log_uniform(_GRIPPER_FORCE_CAP_RANGE),
    }
  else:
    robot_contact_scales = dict(robot_contact_scales)

  def robot_spec_fn() -> mujoco.MjSpec:
    return _robot_spec_with_contact_scales(
        robot_contact_scales,
        gravity_compensation=gravity_compensation,
        robot_spec_fn=robot_spec_factory,
    )

  cfg = peg_task.peg_in_hole_env(
      xml_path=xml_path,
      plate_pos=plate_pos,
      peg_pos=peg_pos,
      peg_quat=peg_quat,
  )
  cfg.sim.nworld = nworld
  cfg.episode_length_secs = 5.0
  cfg.task_layer.terminations["peg_far_from_plate"] = config.Term(
      mdp.terminate_peg_far_from_plate,
      max_distance=0.10,
  )
  cfg.task_layer.terminations["lost_grasp"] = config.Term(
      mdp.terminate_lost_grasp
  )
  cfg.task_layer.terminations["insertion"] = config.Term(
      mdp.terminate_on_insertion
  )
  peg_site_names, plate_edge_rings, plate_top_z = mdp.site_names_from_spec(
      cfg.base_scene
  )
  if world_paths is not None:
    plate = cfg.base_scene.body("plate")
    for i in range(len(plate_edge_rings[0]), world_rims.shape[1]):
      plate.add_site(
          name=f"plate_edge_0_{i}",
          pos=(0.0, 0.0, 0.0),
          type=mujoco.mjtGeom.mjGEOM_SPHERE,
          size=cfg.base_scene.site("plate_edge_0_0").size,
          rgba=(0.0, 0.8, 1.0, 1.0),
      )
    world_plate_sites = np.concatenate(
        (
            world_rims,
            np.broadcast_to(
                world_heights[:, None, None], (*world_rims.shape[:2], 1)
            ),
        ),
        axis=-1,
    )
    plate_edge_rings = (world_rims,)
    plate_top_z = tuple(world_heights)
  critic_observations = {
      "contact_labels": (
          config.Obs(mdp.contact_loss_labels).configure(output_shape=(64, 3))
      ),
      "peg_pose_relative": (
          config.Obs(_peg_pose_relative_to_plate).configure(output_shape=(6,))
      ),
      "actor_state": config.Obs(_actor_state).configure(output_shape=(33,)),
  }
  actor_observations = {
      "current": config.Obs(_actor_state).configure(output_shape=(33,)),
      "temporal": (
          config.Obs(_actor_state).configure(
              output_shape=(33,),
              history_length=_ACTOR_HISTORY_FRAMES - 1,
          )
      ),
  }

  cfg.device_layer.devices = {
      "robot_state": (
          config.Component(
              sim_device.ArticulatedDevice,
              joint_names=constant.JOINTS,
              home_qpos=constant.HOME_QPOS,
              measurements=["home_qpos", "joint_pos", "joint_vel"],
          ).attach(robot_spec_fn, prefix=constant.ATTACHMENT_PREFIX)
      ),
      "robot": config.Component(
          sim_device.ActuatorDevice,
          targets=constant.ACTUATORS,
          home_ctrl=constant.HOME_CTRL,
      ),
      "ee": config.Component(
          sim_device.SiteDevice,
          name="ee",
          site_name=constant.EE_SITE,
      ),
      "ee_kinematics": config.Component(
          _GripperKinematicsDevice,
          site_name=constant.EE_SITE,
      ),
      "peg_hole_geometry": config.Component(
          mdp.PegHoleGeometryDevice,
          peg_site_names=peg_site_names,
          world_peg_sites=world_sites,
          world_plate_sites=world_plate_sites,
      ),
      "left_peg_contact": (
          config.Component(
              sim_device.ContactSensorDevice,
              fields=("found",),
              history_length=100,
          ).configure_spec(
              objtype="geom",
              objname=("robot/robotiq/left_pad1", "robot/robotiq/left_pad2"),
              reftype="body",
              refname="peg",
          )
      ),
      "right_peg_contact": (
          config.Component(
              sim_device.ContactSensorDevice,
              fields=("found",),
              history_length=100,
          ).configure_spec(
              objtype="geom",
              objname=("robot/robotiq/right_pad1", "robot/robotiq/right_pad2"),
              reftype="body",
              refname="peg",
          )
      ),
  }
  if world_paths is not None:
    cfg.device_layer.devices["peg_assets"] = config.Component(
        world_assets.LoggedMultiAssetDevice,
        body_name="peg",
        assets=peg_assets,
        resample_on_reset=False,
    )
    cfg.device_layer.devices["plate_assets"] = config.Component(
        world_assets.MocapMultiAssetDevice,
        body_name="plate",
        assets=plate_assets,
        resample_on_reset=False,
    )
  cfg.task_layer.command_processors = {
      "arm_target": config.Component(_ArmTargetProcessor),
  }
  cfg.task_layer.command_feature_producers["action_history"] = config.Component(
      action_history.ActionHistory,
      key="actions",
      history_length=0,
      feature_shape=(len(constant.ARM_ACTUATORS),),
  )
  cfg.task_layer.feature_producers = {
      "peg_hole_state": config.Component(
          mdp.PegHoleStateProducer,
          plate_edge_rings=plate_edge_rings,
          plate_top_z=plate_top_z,
          insertion_depth=0.002,
          free_height=0.001,
      ),
  }
  cfg.task_layer.rewards = {
      "catch": config.Reward(
          mdp.reward_from_feature,
          feature_key="peg_hole_state/catch_event",
          weight=1.0,
      ),
      "insertion": config.Reward(
          mdp.reward_from_feature,
          feature_key="peg_hole_state/insertion_event",
          weight=1.0,
      ),
  }
  cfg.resetters["peg_in_hole"] = config.Component(
      reset.PegInHoleResetter,
      world_xml_paths=world_paths,
      robot_spec_fn=robot_spec_fn if world_paths is not None else None,
  )
  cfg.observation_adapter = {
      "policy": config.ObsGroup(terms=actor_observations),
      "critic": config.ObsGroup(terms=critic_observations),
  }
  return cfg


_TAXIM_GRIPPER = (
    Path(__file__).resolve().parents[6]
    / "mujoco-taxim/assets/robotiq_2f85/robotiq_2f85.xml"
)


def _digit_robot_spec(gripper_xml: str) -> mujoco.MjSpec:
  """Attach the DIGIT-equipped Robotiq to the existing FR3."""
  spec = asset.get(
      "github:google-deepmind/mujoco_menagerie/franka_fr3/fr3.xml"
  ).spec()
  gripper = mujoco.MjSpec.from_file(gripper_xml)
  if gripper.site("pinch") is None:
    gripper.body("base").add_site(name="pinch", pos=(0.0, 0.0, 0.145))
  spec.option.cone = gripper.option.cone
  spec.option.impratio = gripper.option.impratio
  spec.attach(gripper, site="attachment_site", prefix="robotiq/")
  for key in list(spec.keys):
    spec.delete(key)
  return spec


class TaximDevice(device_module.Device):
  """Owns one Taxim sensor per fingertip and world."""

  def __init__(
      self,
      raster_backend: str = "cuda",
      batch_size: int = 8,
      render_resolution: tuple[int, int] = (480, 640),
  ):
    if raster_backend != "warp" and tuple(render_resolution) != (480, 640):
      raise ValueError("Reduced Taxim render resolution requires warp mode.")
    self._raster_backend = raster_backend
    self._batch_size = batch_size
    self._render_resolution = render_resolution
    self.sensors = []
    self.data = []
    self._images = {}
    self._warp_sensor = None

  @property
  def name(self) -> str:
    return "taxim"

  def initialize(self, simulator) -> None:
    try:
      from TaximSensor import TaximSensor  # pylint: disable=g-import-not-at-top
    except ImportError as exc:
      raise ImportError(
          "The tactile task requires mujoco-taxim and its norm2tex dependency. "
          "Install the CUDA branch and norm2tex in the Playground environment."
      ) from exc

    model = simulator.mj_model
    peg_id = model.body("peg").id
    peg_geoms = [
        i for i in range(model.ngeom) if model.geom_bodyid[i] == peg_id
    ]
    if len(peg_geoms) != 1:
      raise ValueError(
          "Taxim currently requires a peg with exactly one geom; "
          f"found {len(peg_geoms)}."
      )
    geom = model.geom(peg_geoms[0])
    geom_name = geom.name
    if not geom_name:
      raise ValueError("Taxim requires a named peg geom.")
    if self._raster_backend == "warp":
      if simulator.impl != types.Impl.WARP:
        raise ValueError("Taxim warp mode requires the MuJoCo Warp simulator")
      from TaximSensor.warp import WarpTaximSensor  # pylint: disable=g-import-not-at-top

      self._warp_sensor = WarpTaximSensor(
          model,
          simulator.data.obj,
          site_names=[
              f"robot/robotiq/{side}_digit_pad" for side in ("left", "right")
          ],
          pad_geom_names=[
              f"robot/robotiq/{side}_digit_pad" for side in ("left", "right")
          ],
          object_geom_name=geom_name,
          device=simulator.xpu_device,
          image_size=(64, 96),
          batch_size=self._batch_size,
          render_resolution=self._render_resolution,
      )
      self._images = {
          side: (
              self._warp_sensor.blank.expand(
                  simulator.nworld, -1, -1, -1
              ).clone()
          )
          for side in ("left", "right")
      }
      return
    mesh_name = (
        model.mesh(int(model.geom_dataid[geom.id])).name
        if model.geom_type[geom.id] == mujoco.mjtGeom.mjGEOM_MESH
        else ""
    )
    xpu = torch.device(simulator.xpu_device)
    cuda_device = xpu.index or 0
    blank_images = {"left": [], "right": []}
    for _ in range(simulator.nworld):
      data = mujoco.MjData(model)
      mujoco.mj_forward(model, data)
      self.data.append(data)
      fingers = {}
      for side in ("left", "right"):
        site = f"robot/robotiq/{side}_digit_pad"
        pad = f"robot/robotiq/{side}_digit_pad"
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site) < 0:
          raise ValueError(f"DIGIT site {site!r} is missing from the gripper.")
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, pad) < 0:
          raise ValueError(f"DIGIT pad {pad!r} is missing from the gripper.")
        sensor = TaximSensor(
            sensor_type="digit",
            raster_backend=self._raster_backend,
            cuda_device=cuda_device,
            resize=(96, 64),
        )
        sensor.add_camera_mujoco(site, model, data)
        sensor.set_sensor_pad_geom(pad)
        sensor.add_geom_mujoco(geom_name, model, data, mesh_name=mesh_name)
        fingers[side] = sensor
        image = np.ascontiguousarray(sensor.render_blank_taxim())
        blank_images[side].append(torch.from_numpy(image).permute(2, 0, 1))
      self.sensors.append(fingers)
    self._images = {
        side: torch.stack(images).to(device=xpu, dtype=torch.float32) / 255.0
        for side, images in blank_images.items()
    }
    logging.info(
        "Initialized Taxim for %d worlds with two DIGIT sensors per world",
        simulator.nworld,
    )

  def reset(self, simulator, env_mask=None) -> None:
    del simulator, env_mask

  def substep_measurements_spec(self):
    return {
        f"taxim/{side}": specs.Array((3, 64, 96), np.float32)
        for side in ("left", "right")
    }

  def get_measurements(self, simulator):
    del simulator
    return {f"taxim/{side}": image for side, image in self._images.items()}

  def on_step(self, simulator) -> None:
    if self._warp_sensor is not None:
      # mjw.step integrates qpos after computing poses and contacts. Refresh
      # derived state so the image corresponds to the returned timestep.
      simulator.forward()
    self._render(simulator, None)

  def on_begin_stepping(self, simulator, env_mask=None) -> None:
    self._render(simulator, env_mask)

  def _render(self, simulator, env_mask) -> None:
    if self._warp_sensor is not None:
      images = self._warp_sensor.render(world_mask=env_mask)
      for side_index, side in enumerate(("left", "right")):
        if env_mask is None:
          self._images[side].copy_(images[:, side_index])
        else:
          self._images[side].copy_(
              torch.where(
                  env_mask[:, None, None, None],
                  images[:, side_index],
                  self._images[side],
              )
          )
      return
    model = simulator.mj_model
    worlds = (
        range(simulator.nworld)
        if env_mask is None
        else torch.nonzero(env_mask).flatten().cpu().tolist()
    )
    for world in worlds:
      data = self.data[world]
      if simulator.impl == types.Impl.CPP:
        state_spec = (
            int(mujoco.mjtState.mjSTATE_PHYSICS)
            | int(mujoco.mjtState.mjSTATE_MOCAP_POS)
            | int(mujoco.mjtState.mjSTATE_MOCAP_QUAT)
        )
        state = np.empty(mujoco.mj_stateSize(model, state_spec))
        mujoco.mj_getState(model, simulator.mj_data, state, state_spec)
        mujoco.mj_setState(model, data, state, state_spec)
      else:
        import mujoco_warp as mjw  # pylint: disable=g-import-not-at-top

        mjw.get_data_into(data, model, simulator.data.obj, world_id=world)
      mujoco.mj_forward(model, data)
      for side, sensor in self.sensors[world].items():
        image, _, _ = sensor.render_taxim(
            model,
            data,
            get_depth=False,
            img_noise_sigma=0,
            visualize=False,
            cycle_bg=False,
        )
        image = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)
        self._images[side][world].copy_(image.to(self._images[side]) / 255.0)


def _tactile_observation(features, side: str):
  return torch.nn.functional.interpolate(
      features[f"taxim/{side}"],
      size=(64, 64),
      mode="bilinear",
      align_corners=False,
  )


def _digit_contact(side: str):
  return config.Component(
      sim_device.ContactSensorDevice,
      fields=("found",),
      history_length=100,
  ).configure_spec(
      objtype="geom",
      objname=(
          f"robot/robotiq/{side}_pad1",
          f"robot/robotiq/{side}_pad2",
          f"robot/robotiq/{side}_digit_pad",
      ),
      reftype="body",
      refname="peg",
  )


def _taxim_peg_in_hole_env(
    nworld: int = 2,
    gripper_xml: str | None = None,
    raster_backend: str = "warp",
    taxim_batch_size: int = 8,
    taxim_render_resolution: tuple[int, int] = (480, 640),
    **kwargs,
) -> config.Environment:
  """Builds the peg task with initialized DIGIT sensors for each world."""
  if kwargs.get("generate_mjfit_object", False):
    raise ValueError(
        "Taxim per-world randomized geometry is not supported yet."
    )
  path = Path(gripper_xml).expanduser() if gripper_xml else _TAXIM_GRIPPER
  if not path.is_file():
    raise FileNotFoundError(f"DIGIT Robotiq XML not found: {path}")
  cfg = _base_peg_in_hole_env(
      nworld=nworld,
      robot_spec_factory=lambda: _digit_robot_spec(str(path.resolve())),
      **kwargs,
  )
  cfg.device_layer.devices["taxim"] = config.Component(
      TaximDevice,
      raster_backend=raster_backend,
      batch_size=taxim_batch_size,
      render_resolution=taxim_render_resolution,
  )
  for side in ("left", "right"):
    cfg.observation_adapter[f"tactile_{side}"] = config.ObsGroup(
        terms={
            "image": (
                config.Obs(_tactile_observation, side=side).configure(
                    output_shape=(3, 64, 64)
                )
            )
        }
    )
    cfg.device_layer.devices[f"{side}_peg_contact"] = _digit_contact(side)
  return cfg


_GRIPPER = (
    Path(__file__).resolve().parents[6]
    / "mujoco-taxim/assets/robotiq_2f85/robotiq_2f85_tactile.xml"
)
_SIDES = ("left", "right")
_NTAXEL = 352


class NativeTactileDevice(device_module.Device):
  """Read depth and tangential speeds from the two gripper sensors."""

  @property
  def name(self):
    return "native_tactile"

  def configure_spec(self, spec):
    # MuJoCo tactile queries need SDFs for objects represented by meshes.
    for geom in spec.geoms:
      if (geom.contype or geom.conaffinity) and (
          geom.type == mujoco.mjtGeom.mjGEOM_MESH and geom.meshname
      ):
        mesh = spec.mesh(geom.meshname)
        if mesh is not None:
          mesh.needsdf = True
    return spec

  def initialize(self, simulator):
    self._slices = {}
    model = simulator.mj_model
    for side in _SIDES:
      sensor = model.sensor(f"robot/robotiq/{side}_digit_tactile")
      count = int(model.mesh_vertnum[int(sensor.objid[0])])
      if count != _NTAXEL or int(sensor.dim[0]) != 3 * count:
        raise ValueError(
            f"Unexpected {side} tactile sensor shape: {count} taxels,"
            f" {int(sensor.dim[0])} values"
        )
      start = int(sensor.adr[0])
      self._slices[side] = slice(start, start + 3 * count)

  def reset(self, simulator, env_mask=None):
    del simulator, env_mask

  def substep_measurements_spec(self):
    result = {}
    for side in _SIDES:
      result[f"native_tactile/{side}"] = specs.Array((_NTAXEL,), np.float32)
      result[f"native_tactile/{side}_sliding"] = specs.Array(
          (2, _NTAXEL), np.float32
      )
    return result

  def get_measurements(self, simulator):
    result = {}
    for side, sensor_slice in self._slices.items():
      raw = simulator.data.sensordata[:, sensor_slice]
      result[f"native_tactile/{side}"] = raw[:, :_NTAXEL]
      result[f"native_tactile/{side}_sliding"] = raw[:, _NTAXEL:].reshape(
          -1, 2, _NTAXEL
      )
    return result

  def on_step(self, simulator):
    # Step integrates qpos after its sensor pass; refresh at the returned pose.
    simulator.forward()


def _depth_observation(features, side, reference_depth_m):
  return features[f"native_tactile/{side}"] / reference_depth_m


def _sliding_observation(features, side, reference_speed_mps):
  return features[f"native_tactile/{side}_sliding"] / reference_speed_mps


def _native_peg_in_hole_env(
    nworld: int = 2,
    gripper_xml: str | None = None,
    tactile_reference_depth_m: float = 0.001,
    tactile_reference_speed_mps: float = 0.01,
    **kwargs,
) -> config.Environment:
  """Expose normalized depth and tangential speeds per taxel."""
  if (
      not math.isfinite(tactile_reference_depth_m)
      or tactile_reference_depth_m <= 0
  ):
    raise ValueError("tactile_reference_depth_m must be finite and positive")
  if (
      not math.isfinite(tactile_reference_speed_mps)
      or tactile_reference_speed_mps <= 0
  ):
    raise ValueError("tactile_reference_speed_mps must be finite and positive")
  path = Path(gripper_xml).expanduser() if gripper_xml else _GRIPPER
  if not path.is_file():
    raise FileNotFoundError(f"Native tactile gripper XML not found: {path}")
  cfg = _base_peg_in_hole_env(
      nworld=nworld,
      robot_spec_factory=lambda: _digit_robot_spec(str(path.resolve())),
      **kwargs,
  )
  cfg.device_layer.devices["native_tactile"] = config.Component(
      NativeTactileDevice
  )
  for side in _SIDES:
    cfg.observation_adapter[f"native_tactile_{side}"] = config.ObsGroup(
        terms={
            "depth": (
                config.Obs(
                    _depth_observation,
                    side=side,
                    reference_depth_m=tactile_reference_depth_m,
                ).configure(output_shape=(_NTAXEL,))
            )
        }
    )
    cfg.observation_adapter[f"native_tactile_{side}_sliding"] = config.ObsGroup(
        terms={
            "sliding": (
                config.Obs(
                    _sliding_observation,
                    side=side,
                    reference_speed_mps=tactile_reference_speed_mps,
                ).configure(output_shape=(2, _NTAXEL))
            )
        }
    )
    cfg.device_layer.devices[f"{side}_peg_contact"] = _digit_contact(side)
  return cfg


def fr3_robotiq_peg_in_hole_env(
    nworld: int = 1, sensor: str = "blind", **kwargs
) -> config.Environment:
  """Build the peg task with blind, Taxim, or native tactile observations."""
  if sensor == "blind":
    return _base_peg_in_hole_env(nworld=nworld, **kwargs)
  if sensor == "taxim":
    return _taxim_peg_in_hole_env(nworld=nworld, **kwargs)
  if sensor in ("native", "native_tactile"):
    return _native_peg_in_hole_env(nworld=nworld, **kwargs)
  raise ValueError(f"Unknown peg-in-hole sensor: {sensor!r}")
