"""FR3 peg task exposing native MuJoCo tactile data without Taxim."""

import math
from pathlib import Path

from dm_env import specs
import mujoco
from mujoco_playground.tasks.manipulation.peg_in_hole.fr3_robotiq import tactile_task
from mujoco_playground.tasks.manipulation.peg_in_hole.fr3_robotiq import task
import numpy as np
from reaf.simulation.torch import flat_scene as config
from reaf.simulation.torch._src.core import device as device_module
import torch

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


def fr3_robotiq_native_tactile_peg_in_hole_env(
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
  cfg = task.fr3_robotiq_peg_in_hole_env(
      nworld=nworld,
      robot_spec_factory=lambda: tactile_task._digit_robot_spec(
          str(path.resolve())
      ),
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
    cfg.device_layer.devices[f"{side}_peg_contact"] = config.Component(
        task.sim_device.ContactSensorDevice,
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
  return cfg
