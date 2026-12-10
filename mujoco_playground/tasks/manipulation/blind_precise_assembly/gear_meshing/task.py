"""FR3 gear-meshing initialization and simulation configuration."""

from collections.abc import Mapping
import math
import xml.etree.ElementTree as ET

import mjfit
import mujoco
from mujoco_playground.robots.fr3_robotiq.sim import constant
from mujoco_playground.tasks.manipulation.blind_precise_assembly.fr3_robotiq import task as peg_robot
from mujoco_playground.tasks.manipulation.blind_precise_assembly.gear_meshing import mdp
from mujoco_playground.tasks.manipulation.blind_precise_assembly.gear_meshing import process_mjcf
from mujoco_playground.tasks.manipulation.blind_precise_assembly.peg_in_hole import mdp as peg_mdp
from mujoco_playground.tasks.manipulation.blind_precise_assembly.peg_in_hole import reset as peg_reset
import numpy as np
from reaf.simulation import torch as sim_device
from reaf.simulation.torch import action_history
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


def _gear_pose_relative_to_fixture(
    features: Mapping[str, torch.Tensor],
) -> torch.Tensor:
  return peg_robot._peg_pose_relative_to_plate({
      'peg_hole_geometry/plate_xmat': features['gear_geometry/fixture_rot'],
      'peg_hole_geometry/peg_xmat': features['gear_geometry/gear_rot'],
      'peg_hole_geometry/peg_pos': features['gear_geometry/gear_pos'],
      'peg_hole_geometry/plate_pos': features['gear_geometry/fixture_pos'],
  })


def _gear_scene(params: dict) -> mujoco.MjSpec:
  """Adapt generated fixture to the shared peg grasp-reset interface."""
  root = ET.fromstring(
      process_mjcf.add_sites_to_xml(mjfit.gear_fixture(**params))
  )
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
  # Keep the uninitialized free gear clear until the grasp reset places it.
  gear_pos[2] += 0.1
  gear.set('pos', ' '.join(map(str, gear_pos)))
  fixture.set('name', 'plate')
  gear.set('name', 'peg')
  free_joint = gear.find("freejoint[@name='gear_b_free']")
  if free_joint is None:
    free_joint = gear.find("joint[@name='gear_b_free']")
  if free_joint is None:
    raise ValueError('Generated gear has no gear_b_free joint.')
  free_joint.set('name', 'peg_joint')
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
      group='5',
      rgba='0 0 0 0',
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
        group='5',
        rgba='0 0 0 0',
    )
  spec = mujoco.MjSpec.from_string(ET.tostring(root, encoding='unicode'))
  plate = spec.body('plate')
  plate.mocap = True
  plate.pos = (0.58, 0, 0)
  return spec


def fr3_robotiq_gear_meshing_env(
    *,
    nworld: int = 1,
    parameters: dict | None = None,
    seed: int = 0,
    episode_length_secs: float = 10.0,
) -> config.Environment:
  """Build batched FR3 gear environments sharing one generated fixture."""
  if nworld < 1 or episode_length_secs <= 0:
    raise ValueError('nworld and episode_length_secs must be positive.')
  rng = np.random.default_rng(seed)
  if parameters is None:
    parameters = process_mjcf.sample_mjfit_parameters(rng)
  parameters = dict(parameters)
  parameters['motor'] = False
  spec = _gear_scene(parameters)
  # MuJoCo Warp supports Newton and CG, not the fixture generator PGS default.
  spec.option.solver = mujoco.mjtSolver.mjSOL_NEWTON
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
          nworld=nworld,
          nccdmax=512,
          nconmax=4096,
          njmax=8192,
      ),
  )
  cfg.episode_length_secs = episode_length_secs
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
      'gear_geometry': config.Component(
          mdp.GearGeometryDevice, anchor_count=len(parameters['teeth']) - 1
      ),
  }
  cfg.task_layer.command_processors = {
      'arm_target': config.Component(peg_robot._ArmTargetProcessor)
  }
  cfg.task_layer.command_feature_producers['action_history'] = config.Component(
      action_history.ActionHistory,
      key='actions',
      history_length=0,
      feature_shape=(len(constant.ARM_ACTUATORS),),
  )
  cfg.resetters['gear'] = config.Component(
      GearResetter, face_width=parameters['face_width'], shared=shared
  )
  anchor_count = len(parameters['teeth']) - 1
  cfg.task_layer.feature_producers['gear_state'] = config.Component(
      mdp.GearStateProducer,
      anchor_count=anchor_count,
      module=parameters['module'],
      outlines=process_mjcf.tooth_outlines(spec, anchor_count),
  )
  cfg.task_layer.rewards = {
      key: config.Reward(
          peg_mdp.reward_from_feature,
          feature_key=f'gear_state/{event}',
          weight=1.0,
      )
      for key, event in (
          ('catch', 'catch_event'),
          ('mesh', 'mesh_event'),
          ('success', 'success_event'),
      )
  }
  cfg.task_layer.terminations['success'] = config.Term(mdp.terminate_on_success)
  cfg.observation_adapter = {
      'policy': config.ObsGroup(
          terms={
              'current': (
                  config.Obs(peg_robot._actor_state).configure(
                      output_shape=(33,)
                  )
              ),
              'temporal': (
                  config.Obs(peg_robot._actor_state).configure(
                      output_shape=(33,),
                      history_length=peg_robot._ACTOR_HISTORY_FRAMES - 1,
                  )
              ),
          }
      ),
      'critic': config.ObsGroup(
          terms={
              'shaft_contact_labels': (
                  config.Obs(
                      peg_mdp.contact_loss_labels,
                      site_labels_key='gear_state/shaft_labels',
                  ).configure(output_shape=(64, 3))
              ),
              'gear_contact_labels': (
                  config.Obs(
                      peg_mdp.contact_loss_labels,
                      site_labels_key='gear_state/free_labels',
                  ).configure(output_shape=(64, 3))
              ),
              'gear_pose_relative': (
                  config.Obs(_gear_pose_relative_to_fixture).configure(
                      output_shape=(6,)
                  )
              ),
              'actor_state': (
                  config.Obs(peg_robot._actor_state).configure(
                      output_shape=(33,)
                  )
              ),
          }
      ),
  }
  return cfg
