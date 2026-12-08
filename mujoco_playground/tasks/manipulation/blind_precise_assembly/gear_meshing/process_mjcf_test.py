"""Tests for randomized gear assembly assets."""

import mjfit
import mujoco
from mujoco_playground.tasks.manipulation.blind_precise_assembly.gear_meshing import process_mjcf
import numpy as np
import pytest


@pytest.mark.parametrize("anchors", [1, 2])
def test_study_samples_compile_and_match_parameters(anchors):
  rng = np.random.default_rng(42)
  for _ in range(8):
    params = process_mjcf.sample_mjfit_parameters(rng, anchors=anchors)
    assert len(params["teeth"]) == anchors + 1
    assert all(16 <= t <= 24 for t in params["teeth"])
    assert not params["motor"]
    for key, (low, high) in process_mjcf._RANGES.items():
      assert all(low <= value <= high for value in np.atleast_1d(params[key]))
    model = mujoco.MjModel.from_xml_string(mjfit.gear_fixture(**params))
    assert model.body("gear_b").mass[0] == pytest.approx(
        params["free_mass"], rel=1e-5
    )
    assert 2 * model.geom("gear_b_shaft").size[1] == pytest.approx(
        0.001 + params["face_width"] + params["shaft_stickout"]
    )
    assert model.geom("gear_b_shaft").friction[0] == pytest.approx(
        params["shaft_friction"]
    )
    assert model.geom("fixture_plate").friction[0] == pytest.approx(
        params["fixture_friction"]
    )
    assert model.geom("gear_a_disc_center").friction[0] == pytest.approx(
        params["anchor_friction"]
    )
    assert model.geom("gear_b_shaft").solref[0] == pytest.approx(
        params["contact_time"]
    )
    assert model.joint("gear_a_hinge").frictionloss[0] == pytest.approx(
        params["hinge_frictionloss"]
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    bodies = {model.body(f"gear_{name}").id for name in "abc"[: anchors + 1]}
    assert not [
        c
        for c in data.contact[: data.ncon]
        if model.geom_bodyid[c.geom1] in bodies
        and model.geom_bodyid[c.geom2] in bodies
        and c.dist < -1e-6
    ]


def test_seed_and_asset_cache(tmp_path):
  params = process_mjcf.sample_mjfit_parameters(
      np.random.default_rng(8), anchors=2
  )
  assert params == process_mjcf.sample_mjfit_parameters(
      np.random.default_rng(8), anchors=2
  )
  path = process_mjcf.generate_randomized_mjfit_xml(tmp_path, parameters=params)
  before = path.read_text()
  assert path == process_mjcf.generate_randomized_mjfit_xml(
      tmp_path, parameters=params
  )
  assert path.read_text() == before
  other = {**params, "free_mass": 0.19 if params["free_mass"] != 0.19 else 0.18}
  assert (
      process_mjcf.generate_randomized_mjfit_xml(tmp_path, parameters=other)
      != path
  )
  assert mujoco.MjModel.from_xml_path(str(path)).body("gear_b").mass[
      0
  ] == pytest.approx(params["free_mass"], rel=1e-5)
  with pytest.raises(ValueError, match="anchors"):
    process_mjcf.sample_mjfit_parameters(anchors=3)
