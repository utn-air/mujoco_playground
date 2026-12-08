"""FR3 gear-meshing initialization and simulation configuration."""

from collections.abc import Mapping
import math
import xml.etree.ElementTree as ET

from gdm_robotics.interfaces import types as gdmr_types
import mjfit
import mujoco
from mujoco_playground.robots.fr3_robotiq.sim import constant
from mujoco_playground.tasks.manipulation.blind_precise_assembly.gear_meshing import process_mjcf
from mujoco_playground.tasks.manipulation.blind_precise_assembly.peg_in_hole import reset as peg_reset
from mujoco_playground.tasks.manipulation.blind_precise_assembly.peg_in_hole.fr3_robotiq import task as peg_robot
import numpy as np
from reaf.core import commands_processor
from reaf.simulation import torch as sim_device
from reaf.simulation.torch import flat_scene as config
import torch

_PAD_GRASP_REFERENCE_BELOW_PINCH = 0.014


class _SharedSimulation:
  sim = None


class GearResetter(peg_reset.PegInHoleResetter):
  """Use peg grasp calibration with gear-specific positions and anchors."""

  def __init__(self, *, face_width: float, shared: _SharedSimulation):
    self._face_width = face_width
    self._shared = shared
    super().__init__(
        peg_offset_range=(-0.0075, 0.0075),
        grasp_offset_range=(-0.0025, 0.0025),
        grasp_tilt_range=(-5.0, 5.0),
        gripper_peg_z_offset=face_width / 2
        + _PAD_GRASP_REFERENCE_BELOW_PINCH
        + 0.0085,
    )

  def on_startup(self) -> None:
    super().on_startup()
    # The pad-axis grasp perturbation can move the part downward by 2.5 mm.
    # Leave that much vertical space so its lowest point stays above the shaft.
    self._plate_top_z += 0.0025
    self._shared.sim = self._env.device_layer.sim
    model = self._shared.sim.mj_model
    self._anchor_qpos = [
        int(model.joint(name).qposadr[0])
        for name in ('gear_a_hinge', 'gear_c_hinge')
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) >= 0
    ]
    self._anchor_dof = [
        int(model.joint(name).dofadr[0])
        for name in ('gear_a_hinge', 'gear_c_hinge')
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) >= 0
    ]

  def on_reset(self, config: object, env_mask: torch.Tensor) -> None:
    self._gripper_peg_z_offset = (
        self._face_width / 2
        + _PAD_GRASP_REFERENCE_BELOW_PINCH
        + float(torch.empty(()).uniform_(0.00675, 0.01025))
    )
    super().on_reset(config, env_mask)
    sim = self._shared.sim
    for qpos, dof in zip(self._anchor_qpos, self._anchor_dof, strict=True):
      value = torch.rand_like(sim.data.qpos[:, qpos]) * math.radians(20)
      sim.data.qpos[:, qpos] = torch.where(
          env_mask, value, sim.data.qpos[:, qpos]
      )
      sim.data.qvel[:, dof] = torch.where(env_mask, 0.0, sim.data.qvel[:, dof])


class _MeasuredDeltaActions(commands_processor.CommandsProcessor):
  """Add policy increments to measured arm positions each control step."""

  def __init__(self, *, shared: _SharedSimulation):
    self._shared = shared

  @property
  def name(self) -> str:
    return 'measured_delta_actions'

  def consumed_commands_spec(self) -> Mapping[str, gdmr_types.AnyArraySpec]:
    return {
        'actions': gdmr_types.UnboundedArraySpec(shape=(7,), dtype=np.float32)
    }

  def produced_commands_keys(self) -> set[str]:
    return {'robot/ctrl'}

  def process_commands(
      self, consumed_commands: Mapping[str, torch.Tensor]
  ) -> Mapping[str, torch.Tensor]:
    sim = self._shared.sim
    ids = [
        int(sim.mj_model.joint(name).qposadr[0]) for name in constant.JOINTS[:7]
    ]
    targets = sim.data.qpos[:, ids] + 0.04 * consumed_commands['actions']
    return {
        'robot/ctrl': torch.cat(
            (targets, torch.full_like(targets[:, :1], 255.0)), dim=-1
        )
    }

  def reset(self, env_mask: torch.Tensor | None = None) -> None:
    del env_mask


def _gear_scene(params: dict) -> mujoco.MjSpec:
  """Adapt generated fixture to the shared peg grasp-reset interface."""
  root = ET.fromstring(mjfit.gear_fixture(**params))
  wb = root.find('worldbody')
  fixture = wb.find("body[@name='gear_fixture']")
  gear = wb.find("body[@name='gear_b']")
  shaft = fixture.find("body[@name='gear_b_shaft_body']")
  shaft_pos = np.fromstring(shaft.get('pos'), sep=' ')
  for element in list(fixture):
    if element.tag in ('body', 'geom', 'site'):
      position = np.fromstring(element.get('pos', '0 0 0'), sep=' ')
      position[:2] -= shaft_pos[:2]
      element.set('pos', ' '.join(map(str, position)))
  gear_pos = np.fromstring(gear.get('pos'), sep=' ')
  gear_pos[:2] -= shaft_pos[:2]
  gear.set('pos', ' '.join(map(str, gear_pos)))
  fixture.set('name', 'plate')
  gear.set('name', 'peg')
  gear.find("freejoint[@name='gear_b_free']").set('name', 'peg_joint')
  for exclude in root.findall('./contact/exclude'):
    for key in ('body1', 'body2'):
      if exclude.get(key) == 'gear_fixture':
        exclude.set(key, 'plate')
  shaft_geom = shaft.find('geom')
  half_height = float(shaft_geom.get('size').split()[1])
  shaft_top = shaft_pos[2] + 2 * half_height
  ET.SubElement(
      fixture,
      'site',
      name='plate_edge_0_0',
      pos=f'0 0 {shaft_top - 0.005}',
      size='0.001',
  )
  radius = params['module'] * (params['teeth'][1] / 2 + 1)
  for i in range(64):
    angle = i * 2 * math.pi / 64
    ET.SubElement(
        gear,
        'site',
        name=f'peg_{i}',
        pos=(
            f'{radius * math.cos(angle)} {radius * math.sin(angle)}'
            f' {-params["face_width"] / 2}'
        ),
        size='0.001',
    )
  spec = mujoco.MjSpec.from_string(ET.tostring(root, encoding='unicode'))
  plate = spec.body('plate')
  plate.mocap = True
  plate.pos = (0.58, 0, 0)
  return spec


def fr3_robotiq_gear_meshing_env(
    *, nworld: int = 1, parameters: dict | None = None, seed: int = 0
) -> config.Environment:
  """Build a single-world FR3 gear initialization environment."""
  if nworld != 1:
    raise ValueError(
        'Gear meshing currently supports one world per environment.'
    )
  rng = np.random.default_rng(seed)
  if parameters is None:
    parameters = process_mjcf.sample_mjfit_parameters(rng)
  parameters = dict(parameters)
  parameters['motor'] = False
  spec = _gear_scene(parameters)
  scales = {
      'finger_friction': float(
          np.exp(rng.uniform(*np.log(peg_robot._FINGER_FRICTION_RANGE)))
      ),
      'finger_contact_timeconst': float(
          np.exp(
              rng.uniform(*np.log(peg_robot._FINGER_CONTACT_TIMECONST_RANGE))
          )
      ),
      'gripper_force_cap': float(
          np.exp(rng.uniform(*np.log(peg_robot._GRIPPER_FORCE_CAP_RANGE)))
      ),
  }

  def robot_spec_fn():
    return peg_robot._robot_spec_with_contact_scales(
        scales, arm_kp=40.0, arm_kd=20.0
    )

  shared = _SharedSimulation()
  cfg = config.Environment(
      base_scene=spec,
      sim=config.Sim(
          simulation_timestep=0.001,
          control_timestep=0.02,
          nworld=1,
          nconmax=4096,
          njmax=16384,
      ),
  )
  cfg.episode_length_secs = 5.0
  cfg.device_layer.devices = {
      'robot_state': (
          config.Component(
              sim_device.ArticulatedDevice,
              joint_names=constant.JOINTS,
              home_qpos=constant.HOME_QPOS,
              measurements=['home_qpos', 'joint_pos', 'joint_vel'],
          ).attach(robot_spec_fn, prefix=constant.ATTACHMENT_PREFIX)
      ),
      'robot': config.Component(
          sim_device.ActuatorDevice,
          targets=constant.ACTUATORS,
          home_ctrl=constant.HOME_CTRL,
      ),
      'ee': config.Component(
          sim_device.SiteDevice, name='ee', site_name=constant.EE_SITE
      ),
      'ee_kinematics': config.Component(
          peg_robot._GripperKinematicsDevice, site_name=constant.EE_SITE
      ),
  }
  cfg.task_layer.command_processors = {
      'action': config.Component(_MeasuredDeltaActions, shared=shared)
  }
  cfg.resetters['gear'] = config.Component(
      GearResetter, face_width=parameters['face_width'], shared=shared
  )
  cfg.observation_adapter = {
      'policy': config.ObsGroup(
          terms={
              'joint_pos': (
                  config.Obs(
                      lambda f: f['robot_state/joint_pos'][:, :7]
                  ).configure(output_shape=(7,))
              ),
              'joint_vel': (
                  config.Obs(
                      lambda f: f['robot_state/joint_vel'][:, :7]
                  ).configure(output_shape=(7,))
              ),
          }
      )
  }
  return cfg
