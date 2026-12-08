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
    model = mujoco.MjModel.from_xml_string(
        process_mjcf.add_sites_to_xml(mjfit.gear_fixture(**params))
    )
    assert model.nsite == 64 * (anchors + 3)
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


@pytest.mark.parametrize("teeth", [(16, 20, 24), (17, 19, 23), (18, 24)])
def test_sites_are_on_surfaces_and_move_with_bodies(teeth):
  xml = mjfit.gear_fixture(teeth=teeth)
  spec = mujoco.MjSpec.from_string(process_mjcf.add_sites_to_xml(xml))
  model = spec.compile()
  assert model.nsite == 64 * (len(teeth) + 2)
  shaft = model.geom("gear_b_shaft")
  shaft_body = model.body("gear_b_shaft_body")
  rim = np.array([model.site(f"shaft_rim_{i:02d}").pos for i in range(64)])
  np.testing.assert_allclose(
      np.linalg.norm(rim[:, :2], axis=1), shaft.size[0], atol=1e-8
  )
  np.testing.assert_allclose(rim[:, 2], shaft.pos[2] + shaft.size[1], atol=1e-8)
  angles = np.unwrap(np.arctan2(rim[:, 1], rim[:, 0]))
  np.testing.assert_allclose(np.diff(angles), 2 * np.pi / 64, atol=2e-6)
  assert all(
      model.site(f"shaft_rim_{i:02d}").bodyid[0] == shaft_body.id
      for i in range(64)
  )
  bore = np.array([model.site(f"gear_b_bore_{i:02d}").pos for i in range(64)])
  np.testing.assert_allclose(bore[:, 2], 0.0115 / 2 + 0.018, atol=1e-8)
  assert np.linalg.norm(bore[:, :2], axis=1).min() > shaft.size[0]
  assert all(
      model.site(f"gear_b_bore_{i:02d}").bodyid[0] == model.body("gear_b").id
      for i in range(64)
  )

  for index, count in enumerate(teeth):
    name = f"gear_{'abc'[index]}"
    points = np.array(
        [model.site(f"{name}_tooth_tip_{i:02d}").pos for i in range(64)]
    )
    assert all(
        model.site(f"{name}_tooth_tip_{i:02d}").bodyid[0] == model.body(name).id
        for i in range(64)
    )
    np.testing.assert_allclose(
        points[:, 2], (-1 if name == "gear_b" else 1) * 0.0115 / 2, atol=1e-8
    )
    outer = 0.00275 * (count / 2 + 1)
    assert np.all(np.abs(np.linalg.norm(points[:, :2], axis=1) - outer) < 1e-5)
    angles = np.sort(np.mod(np.arctan2(points[:, 1], points[:, 0]), 2 * np.pi))
    gaps = np.diff(np.r_[angles, angles[0] + 2 * np.pi])
    boundaries = np.flatnonzero(gaps > np.pi / count)
    assert len(boundaries) == count
    per_tooth = np.diff(np.r_[boundaries, boundaries[0] + 64])
    assert max(per_tooth) - min(per_tooth) <= 1
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  site_id = model.site("gear_a_tooth_tip_00").id
  before = data.site_xpos[site_id].copy()
  data.joint("gear_a_hinge").qpos[0] = 0.1
  mujoco.mj_forward(model, data)
  assert np.linalg.norm(data.site_xpos[site_id] - before) > 0.001
  with pytest.raises(ValueError, match="already exist"):
    process_mjcf.add_sites_to_xml(spec.to_xml())


def test_site_output_does_not_overwrite(tmp_path):
  input_path = tmp_path / "input.xml"
  output_path = tmp_path / "sites.xml"
  input_path.write_text(mjfit.gear_fixture())
  process_mjcf.add_gear_sites(str(input_path), str(output_path))
  assert mujoco.MjModel.from_xml_path(str(output_path)).nsite == 320
  with pytest.raises(ValueError, match="new file"):
    process_mjcf.add_gear_sites(str(input_path), str(output_path))


def test_inspection_lift_keeps_site_attachment():
  xml = mjfit.gear_fixture()
  initial = mujoco.MjModel.from_xml_string(process_mjcf.add_sites_to_xml(xml))
  lifted = mujoco.MjModel.from_xml_string(
      process_mjcf.add_sites_to_xml(
          xml, inspection_lift=0.04, inspection_x=0.08
      )
  )
  assert lifted.body("gear_b").pos[2] == pytest.approx(
      initial.body("gear_b").pos[2] + 0.04
  )
  assert lifted.body("gear_b").pos[0] == pytest.approx(
      initial.body("gear_b").pos[0] + 0.08
  )
  np.testing.assert_array_equal(lifted.opt.gravity, np.zeros(3))
  assert initial.opt.gravity[2] < 0
  np.testing.assert_allclose(
      lifted.site("gear_b_tooth_tip_00").pos,
      initial.site("gear_b_tooth_tip_00").pos,
  )
