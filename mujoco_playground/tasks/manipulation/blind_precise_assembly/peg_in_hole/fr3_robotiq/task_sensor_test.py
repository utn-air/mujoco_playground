"""Sensor selection for the shared peg-in-hole task."""

from unittest import mock

from mujoco_playground.tasks.manipulation.blind_precise_assembly.peg_in_hole.fr3_robotiq import task
import pytest


@pytest.mark.parametrize(
    ("sensor", "builder"),
    [
        ("blind", "_base_peg_in_hole_env"),
        ("taxim", "_taxim_peg_in_hole_env"),
        ("native", "_native_peg_in_hole_env"),
        ("native_tactile", "_native_peg_in_hole_env"),
    ],
)
def test_sensor_dispatch(sensor, builder):
  with mock.patch.object(task, builder) as build:
    result = task.fr3_robotiq_peg_in_hole_env(nworld=3, sensor=sensor)
  build.assert_called_once_with(nworld=3)
  assert result is build.return_value


def test_unknown_sensor_rejected():
  with pytest.raises(ValueError, match="Unknown peg-in-hole sensor"):
    task.fr3_robotiq_peg_in_hole_env(sensor="unknown")
