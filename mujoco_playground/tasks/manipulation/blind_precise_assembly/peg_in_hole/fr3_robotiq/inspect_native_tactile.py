"""Print native tactile observations from the FR3 peg task."""

from absl import app
from absl import flags
from mujoco_playground._src.rl import env_registry
import torch

_NWORLD = flags.DEFINE_integer("nworld", 2, "Number of parallel worlds.")
_STEPS = flags.DEFINE_integer("steps", 2, "Number of zero-action steps.")
_DEVICE = flags.DEFINE_string("device", "cuda:0", "Simulation device.")
_REFERENCE_DEPTH = flags.DEFINE_float(
    "reference_depth_m", 0.001, "Depth in metres corresponding to 1.0."
)
_REFERENCE_SPEED = flags.DEFINE_float(
    "reference_speed_mps",
    0.01,
    "Sliding speed in metres per second corresponding to 1.0.",
)
_SHOW_VALUES = flags.DEFINE_bool(
    "show_values", False, "Print all world-0 taxels."
)


def main(argv):
  del argv
  env = env_registry.get("FR3RobotiqPegInHoleNativeTactile").env_builder(
      nworld=_NWORLD.value,
      device=_DEVICE.value,
      tactile_reference_depth_m=_REFERENCE_DEPTH.value,
      tactile_reference_speed_mps=_REFERENCE_SPEED.value,
  )
  timestep = env.reset_with_options(options=env.default_reset_options())
  for step in range(_STEPS.value + 1):
    for side in ("left", "right"):
      value = timestep.observation[f"native_tactile_{side}"]
      sensor = env.device_layer.sim.mj_model.sensor(
          f"robot/robotiq/{side}_digit_tactile"
      )
      start = int(sensor.adr[0])
      raw_depth = env.device_layer.sim.data.sensordata[:, start : start + 352]
      sliding = timestep.observation[f"native_tactile_{side}_sliding"]
      raw_sliding = env.device_layer.sim.data.sensordata[
          :, start + 352 : start + 1056
      ].reshape(-1, 2, 352)
      if not torch.allclose(value, raw_depth / _REFERENCE_DEPTH.value):
        raise RuntimeError(
            f"{side} normalized depth does not match sensor data"
        )
      if not torch.allclose(sliding, raw_sliding / _REFERENCE_SPEED.value):
        raise RuntimeError(
            f"{side} normalized sliding speeds do not match sensor data"
        )
      print(
          f"step={step} side={side} shape={tuple(value.shape)} "
          f"dtype={value.dtype} device={value.device} "
          f"depth_min={value.min().item():.6f} "
          f"depth_max={value.max().item():.6f} "
          f"active_taxels={(value > 0).sum().item()} "
          f"sliding_shape={tuple(sliding.shape)} "
          f"max_sliding_normalized={sliding.max().item():.8f} "
          f"max_sliding_m_per_s={raw_sliding.max().item():.8f}"
      )
      if _SHOW_VALUES.value:
        print(f"world 0 {side} normalized depths: {value[0].tolist()}")
        print(
            f"world 0 {side} normalized sliding speeds: {sliding[0].tolist()}"
        )
    if step < _STEPS.value:
      timestep = env.step(
          {"actions": torch.zeros((_NWORLD.value, 7), device=_DEVICE.value)}
      )
  env.close()


if __name__ == "__main__":
  app.run(main)
