"""Gear contact classification and one-shot event behavior."""

import math

import mjfit
import mujoco
from mujoco_playground.tasks.manipulation.blind_precise_assembly.gear_meshing import mdp
from mujoco_playground.tasks.manipulation.blind_precise_assembly.gear_meshing import process_mjcf
from mujoco_playground.tasks.manipulation.blind_precise_assembly.peg_in_hole import mdp as peg_mdp
import numpy as np
import pytest
import torch


def _producer(*, anchor_count, outlines=None, **kwargs):
  if outlines is None:
    # A thin diamond places x=20 mm in the tooth-space annulus.
    diamond = np.array([[-0.019, 0], [0, -0.021], [0.019, 0], [0, 0.021]])
    outlines = (diamond,) * (anchor_count + 1)
  return mdp.GearStateProducer(
      anchor_count=anchor_count, outlines=outlines, **kwargs
  )


def _features(nworld=1, anchor_count=2):
  angles = torch.arange(64) * (2 * math.pi / 64)
  ring = torch.stack((torch.cos(angles), torch.sin(angles)), dim=-1)
  shaft = torch.cat((ring * 0.005, torch.full((64, 1), 0.01)), dim=-1)
  bore = torch.cat((ring * 0.006, torch.zeros((64, 1))), dim=-1)
  free = torch.zeros((64, 3))
  free[:, 0] = 0.02
  free[:, 2] = 0.005
  anchors = torch.zeros((anchor_count, 64, 3))
  anchors[..., 0] = 0.1
  anchors[..., 2] = 0.01
  eye = torch.eye(3).reshape(1, 9).repeat(nworld, 1)
  return {
      'gear_geometry/shaft_sites': shaft.unsqueeze(0).repeat(nworld, 1, 1),
      'gear_geometry/bore_sites': bore.unsqueeze(0).repeat(nworld, 1, 1),
      'gear_geometry/free_sites': free.unsqueeze(0).repeat(nworld, 1, 1),
      'gear_geometry/anchor_sites': (
          anchors.unsqueeze(0).repeat(nworld, 1, 1, 1)
      ),
      'gear_geometry/anchor_pos': torch.zeros((nworld, anchor_count, 3)),
      'gear_geometry/anchor_rot': eye[:, None].repeat(1, anchor_count, 1),
      'gear_geometry/gear_pos': torch.zeros((nworld, 3)),
      'gear_geometry/gear_rot': eye,
      'gear_geometry/fixture_pos': torch.zeros((nworld, 3)),
      'gear_geometry/fixture_rot': eye.clone(),
      'gear_geometry/shaft_base': torch.zeros((nworld, 3)),
  }


def test_shaft_states_and_one_hot():
  producer = _producer(name='test', anchor_count=1, module=0.003, nworld=4)
  f = _features(4, 1)
  # The shaft is above the bore plane, near the plane outside, and below it
  # inside the opening. Below the plane outside the bore is not "inside".
  f['gear_geometry/bore_sites'][1, :, 2] = 0.0095
  f['gear_geometry/shaft_sites'][1, :, 0] += 0.02
  f['gear_geometry/bore_sites'][2, :, 2] = 0.011
  f['gear_geometry/bore_sites'][3, :, 2] = 0.012
  f['gear_geometry/shaft_sites'][3, :, 0] += 0.02
  producer.on_step(f)
  out = producer.produce_features(f)
  assert out['test/shaft_labels'][:, 0].tolist() == [-1, 0, 1, -1]
  assert out['test/catch_event'].tolist() == [0, 0, 1, 0]
  encoded = peg_mdp.contact_loss_labels(
      out, site_labels_key='test/shaft_labels'
  )
  assert encoded.shape == (4, 64, 3)
  assert encoded[:, 0].tolist() == [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]]


def test_catch_requires_31_shaft_sites_inside():
  producer = _producer(name='test', anchor_count=1, module=0.003)
  f = _features()
  f['gear_geometry/bore_sites'][..., 2] = 0.011
  f['gear_geometry/shaft_sites'][..., 2] = 0.012
  f['gear_geometry/shaft_sites'][0, :31, 2] = 0.01
  producer.on_step(f)
  out = producer.produce_features(f)
  assert (out['test/shaft_labels'] == 1).sum() == 31
  assert out['test/catch_event'][0] == 1
  producer.reset()
  f['gear_geometry/shaft_sites'][0, 30, 2] = 0.012
  producer.on_step(f)
  out = producer.produce_features(f)
  assert (out['test/shaft_labels'] == 1).sum() == 30
  assert out['test/catch_event'][0] == 0


def test_mesh_requires_nearby_sites_and_all_anchors_for_event():
  producer = _producer(name='test', anchor_count=2, module=0.003)
  f = _features()
  free = f['gear_geometry/free_sites']
  anchors = f['gear_geometry/anchor_sites']
  free[0, 0] = torch.tensor([0.02, 0, 0.0105])
  anchors[0, 0, 0] = torch.tensor([0.02, 0, 0.01])
  producer.on_step(f)
  out = producer.produce_features(f)
  assert out['test/anchor_labels'][0, 0, 0] == 0
  assert (out['test/anchor_labels'][0, 1] == -1).all()
  assert out['test/mesh_event'][0] == 0
  free[0, 0, 2] = 0.009
  producer.on_step(f)
  assert producer.produce_features(f)['test/anchor_labels'][0, 0, 0] == 1
  assert producer.produce_features(f)['test/mesh_event'][0] == 0
  anchors[0, 1, 0] = torch.tensor([0.02, 0, 0.01])
  producer.on_step(f)
  assert producer.produce_features(f)['test/mesh_event'][0] == 1
  producer.on_step(f)
  assert producer.produce_features(f)['test/mesh_event'][0] == 0
  producer.reset()
  producer.on_step(f)
  assert producer.produce_features(f)['test/mesh_event'][0] == 1


@pytest.mark.parametrize('anchors', [1, 2])
def test_success_requires_bore_seating_and_mesh(anchors):
  producer = _producer(name='test', anchor_count=anchors, module=0.003)
  f = _features(1, anchors)
  f['gear_geometry/bore_sites'][..., 2] = 0.011
  f['gear_geometry/free_sites'][..., 2] = 0.0005
  f['gear_geometry/anchor_sites'][..., 0] = 0.02
  f['gear_geometry/anchor_sites'][..., 2] = 0.01
  producer.on_step(f)
  out = producer.produce_features(f)
  assert out['test/catch_event'][0] == 1
  assert out['test/mesh_event'][0] == 1
  assert out['test/success_event'][0] == 1
  producer.on_step(f)
  assert producer.produce_features(f)['test/success_event'][0] == 0
  producer.reset()
  f['gear_geometry/shaft_sites'][..., 0] += 0.02
  producer.on_step(f)
  assert producer.produce_features(f)['test/success_event'][0] == 0
  f['gear_geometry/shaft_sites'][..., 0] -= 0.02
  producer.reset()
  f['gear_geometry/free_sites'][..., 2] = 0.0011
  producer.on_step(f)
  assert producer.produce_features(f)['test/success_event'][0] == 0
  f['gear_geometry/free_sites'][..., 2] = 0.0005
  producer.reset()
  f['gear_geometry/free_sites'][0, 0, 2] = 0.002
  producer.on_step(f)
  assert producer.produce_features(f)['test/success_event'][0] == 0
  f['gear_geometry/free_sites'][0, 0, 2] = 0.0005
  producer.reset()
  f['gear_geometry/anchor_sites'][0, -1, :, 0] = 0.1
  producer.on_step(f)
  assert producer.produce_features(f)['test/success_event'][0] == 0


def test_masked_reset_preserves_other_world():
  producer = _producer(name='test', anchor_count=1, module=0.003, nworld=2)
  f = _features(2, 1)
  f['gear_geometry/bore_sites'][..., 2] = 0.011
  producer.on_step(f)
  assert producer.produce_features(f)['test/catch_event'].tolist() == [1, 1]
  producer.reset(torch.tensor([True, False]))
  producer.on_step(f)
  assert producer.produce_features(f)['test/catch_event'].tolist() == [1, 0]


def test_labels_are_invariant_to_fixture_pose():
  f = _features(1, 2)
  f['gear_geometry/bore_sites'][..., 2] = 0.011
  f['gear_geometry/free_sites'][..., 2] = 0.0005
  f['gear_geometry/anchor_sites'][..., 0] = 0.02
  f['gear_geometry/anchor_sites'][..., 2] = 0.01
  original = _producer(name='test', anchor_count=2, module=0.003)
  original.on_step(f)
  rotation = torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
  translation = torch.tensor([0.4, -0.1, 0.2])
  transformed = {}
  for key, value in f.items():
    if key.endswith(('gear_rot', 'fixture_rot', 'anchor_rot')):
      transformed[key] = rotation.reshape(1, 9).expand_as(value)
    else:
      transformed[key] = value @ rotation.T + translation
  moved = _producer(name='test', anchor_count=2, module=0.003)
  moved.on_step(transformed)
  for key, value in original.produce_features(f).items():
    torch.testing.assert_close(moved.produce_features(transformed)[key], value)


def test_real_fixture_seated_and_above_shaft():
  xml = process_mjcf.add_sites_to_xml(mjfit.gear_fixture())
  model = mujoco.MjModel.from_xml_string(xml)
  data = mujoco.MjData(model)
  outlines = process_mjcf.tooth_outlines(mujoco.MjSpec.from_string(xml), 2)
  producer = _producer(
      name='test', anchor_count=2, module=0.00275, outlines=outlines
  )

  def measurements():
    mujoco.mj_forward(model, data)
    tensor = lambda value: torch.as_tensor(
        np.array(value), dtype=torch.float32
    ).unsqueeze(0)
    sites = lambda prefix: tensor(
        [data.site(f'{prefix}_{i:02d}').xpos.copy() for i in range(64)]
    )
    return {
        'gear_geometry/shaft_sites': sites('shaft_rim'),
        'gear_geometry/bore_sites': sites('gear_b_bore'),
        'gear_geometry/free_sites': sites('gear_b_tooth_tip'),
        'gear_geometry/anchor_sites': torch.stack(
            (sites('gear_a_tooth_tip'), sites('gear_c_tooth_tip')), dim=1
        ),
        'gear_geometry/anchor_pos': torch.stack(
            (
                tensor(data.body('gear_a').xpos),
                tensor(data.body('gear_c').xpos),
            ),
            dim=1,
        ),
        'gear_geometry/anchor_rot': torch.stack(
            (
                tensor(data.body('gear_a').xmat),
                tensor(data.body('gear_c').xmat),
            ),
            dim=1,
        ),
        'gear_geometry/gear_pos': tensor(data.body('gear_b').xpos),
        'gear_geometry/gear_rot': tensor(data.body('gear_b').xmat),
        'gear_geometry/fixture_pos': tensor(data.body('gear_fixture').xpos),
        'gear_geometry/fixture_rot': tensor(data.body('gear_fixture').xmat),
        'gear_geometry/shaft_base': tensor(data.body('gear_b_shaft_body').xpos),
    }

  data.joint('gear_b_free').qpos[2] += 0.03
  producer.on_step(measurements())
  assert producer.produce_features({})['test/catch_event'][0] == 0
  assert (producer.produce_features({})['test/shaft_labels'] == -1).all()
  data.joint('gear_b_free').qpos[2] -= 0.03
  producer.on_step(measurements())
  result = producer.produce_features({})
  assert (result['test/shaft_labels'] == 1).all()
  assert result['test/mesh_event'][0] == 1
  assert result['test/success_event'][0] == 1
  assert (result['test/free_labels'] == -1).any()
  # These tips reach deep into the free gear gaps. Their nearest opposing
  # tips are over 2 modules away, despite being in the meshing region.
  assert (result['test/anchor_labels'][0, 0, [4, 5, 6, 7]] == 1).all()
  assert (result['test/anchor_labels'][0, 1, [23, 24, 25]] == 1).all()
  assert (result['test/anchor_labels'][0, :, 40:] == -1).all()


def test_mesh_requires_tooth_space_and_excludes_far_side():
  producer = _producer(name='test', anchor_count=1, module=0.003)
  features = _features(1, 1)
  free = features['gear_geometry/free_sites']
  anchor = features['gear_geometry/anchor_sites']
  # The first point is in the diamond's tooth space; the second is in its
  # solid material; the rest are close to each other but outside its radius.
  free[:] = torch.tensor([0.1, 0, 0.009])
  anchor[:] = torch.tensor([0.1, 0, 0.01])
  free[0, 0] = torch.tensor([0.020, 0, 0.009])
  anchor[0, 0, 0] = torch.tensor([0.020, 0, 0.01])
  free[0, 1] = torch.tensor([0, 0.020, 0.009])
  anchor[0, 0, 1] = torch.tensor([0, 0.020, 0.01])
  producer.on_step(features)
  labels = producer.produce_features(features)
  assert labels['test/free_labels'][0, :2].tolist() == [1, -1]
  assert labels['test/anchor_labels'][0, 0, :2].tolist() == [1, -1]
  assert (labels['test/free_labels'][0, 2:] == -1).all()
  assert (labels['test/anchor_labels'][0, 0, 2:] == -1).all()

  # The same far-side sites remain free even when their heights are close.
  free[..., 2] = 0.0105
  producer.on_step(features)
  labels = producer.produce_features(features)
  assert (labels['test/free_labels'][0, 2:] == -1).all()
  assert (labels['test/anchor_labels'][0, 0, 2:] == -1).all()


def test_aligned_shaft_is_captured_only_above_gear_bottom():
  producer = _producer(name='test', anchor_count=1, module=0.003)
  features = _features(1, 1)
  features['gear_geometry/bore_sites'][..., 2] = 0.02
  free = features['gear_geometry/free_sites']
  # The shaft is aligned and below the bore opening, but the whole gear is
  # still above it; touching the bottom plane alone is not inside either.
  for bottom in (0.011, 0.01):
    free[..., 2] = bottom
    producer.on_step(features)
    labels = producer.produce_features(features)
    assert (labels['test/shaft_labels'] == -1).all()
    assert labels['test/catch_event'][0] == 0
  free[..., 2] = 0.009
  producer.on_step(features)
  labels = producer.produce_features(features)
  assert (labels['test/shaft_labels'] == 1).all()
  assert labels['test/catch_event'][0] == 1


def test_mesh_contact_penetration_tolerance():
  producer = _producer(name='test', anchor_count=1, module=0.003)
  features = _features(1, 1)
  free = features['gear_geometry/free_sites']
  anchor = features['gear_geometry/anchor_sites']
  free[:] = torch.tensor([0.1, 0, 0.009])
  anchor[:] = torch.tensor([0.1, 0, 0.01])
  # Both points are inside the other outline. The first is only 0.05 mm
  # inside its tip boundary; the second is 0.2 mm inside.
  for i, y in enumerate((0.02095, 0.0208)):
    free[0, i] = torch.tensor([0, y, 0.009])
    anchor[0, 0, i] = torch.tensor([0, y, 0.01])
  producer.on_step(features)
  labels = producer.produce_features(features)
  assert labels['test/free_labels'][0, :2].tolist() == [1, -1]
  assert labels['test/anchor_labels'][0, 0, :2].tolist() == [1, -1]
