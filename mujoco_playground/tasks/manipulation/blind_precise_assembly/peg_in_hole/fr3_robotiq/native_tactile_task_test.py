"""Tests for native tactile observation units and channel layout."""

from types import SimpleNamespace

from mujoco_playground.tasks.manipulation.blind_precise_assembly.peg_in_hole.fr3_robotiq import task
import pytest
import torch


def test_depth_and_speed_scaling_preserves_values_above_reference():
  n = 352
  raw = torch.zeros((2, 3 * n))
  raw[:, 0] = 0.001
  raw[:, 1] = 0.003
  raw[:, n] = 0.0012
  raw[:, 2 * n] = 0.034
  simulator = SimpleNamespace(data=SimpleNamespace(sensordata=raw))
  device = task.NativeTactileDevice()
  device._slices = {"left": slice(0, 3 * n)}
  features = device.get_measurements(simulator)

  depth = task._depth_observation(features, "left", 0.002)
  speeds = task._sliding_observation(features, "left", 0.01)
  assert depth.shape == (2, n)
  assert depth[0, :2].tolist() == pytest.approx([0.5, 1.5])
  assert speeds.shape == (2, 2, n)
  assert speeds[0, :, 0].tolist() == pytest.approx([0.12, 3.4])
  assert task._depth_observation(features, "left", 0.001)[
      0, 0
  ].item() == pytest.approx(1.0)


@pytest.mark.parametrize("reference", [0.0, -0.001, float("inf"), float("nan")])
def test_invalid_reference_depth_rejected(reference):
  with pytest.raises(ValueError, match="finite and positive"):
    task._native_peg_in_hole_env(tactile_reference_depth_m=reference)


@pytest.mark.parametrize("reference", [0.0, -0.1, float("inf"), float("nan")])
def test_invalid_reference_speed_rejected(reference):
  with pytest.raises(ValueError, match="finite and positive"):
    task._native_peg_in_hole_env(tactile_reference_speed_mps=reference)
