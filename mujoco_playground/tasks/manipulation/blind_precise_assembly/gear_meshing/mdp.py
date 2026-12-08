"""Geometric shaft and tooth labels and one-shot gear assembly events."""

from collections.abc import Mapping

from dm_env import specs
from mujoco_playground.tasks.manipulation.blind_precise_assembly.peg_in_hole.sites import _classify_sites_and_opening
import numpy as np
from reaf.simulation.torch import Device
from reaf.simulation.torch import termination_checker
from reaf.simulation.torch._src.core import feature_producer
from reaf.simulation.torch._src.core import simulator as simulator_module
import torch

_SITE_COUNT = 64
_FREE_HEIGHT = 0.001


class GearGeometryDevice(Device):
  """Expose shaft, bore and tooth sites in world coordinates."""

  def __init__(self, *, name: str, anchor_count: int):
    if anchor_count not in (1, 2):
      raise ValueError('anchor_count must be one or two.')
    self._name = name
    self._anchor_count = anchor_count

  @property
  def name(self) -> str:
    return self._name

  def initialize(self, simulator: simulator_module.Simulator) -> None:
    model = simulator.mj_model
    self._shaft = [
        model.site(f'shaft_rim_{i:02d}').id for i in range(_SITE_COUNT)
    ]
    self._bore = [
        model.site(f'gear_b_bore_{i:02d}').id for i in range(_SITE_COUNT)
    ]
    self._free = [
        model.site(f'gear_b_tooth_tip_{i:02d}').id for i in range(_SITE_COUNT)
    ]
    self._anchors = [
        [
            model.site(f'gear_{name}_tooth_tip_{i:02d}').id
            for i in range(_SITE_COUNT)
        ]
        for name in ('a', 'c')[: self._anchor_count]
    ]
    self._anchor_ids = [
        model.body(f'gear_{name}').id
        for name in ('a', 'c')[: self._anchor_count]
    ]
    self._gear_id = model.body('peg').id
    self._fixture_id = model.body('plate').id
    self._shaft_id = model.body('gear_b_shaft_body').id

  def reset(self, simulator, env_mask=None) -> None:
    del simulator, env_mask

  def substep_measurements_spec(self) -> Mapping[str, specs.Array]:
    return {
        f'{self.name}/shaft_sites': specs.Array((_SITE_COUNT, 3), np.float32),
        f'{self.name}/bore_sites': specs.Array((_SITE_COUNT, 3), np.float32),
        f'{self.name}/free_sites': specs.Array((_SITE_COUNT, 3), np.float32),
        f'{self.name}/anchor_sites': specs.Array(
            (self._anchor_count, _SITE_COUNT, 3), np.float32
        ),
        f'{self.name}/anchor_pos': specs.Array(
            (self._anchor_count, 3), np.float32
        ),
        f'{self.name}/anchor_rot': specs.Array(
            (self._anchor_count, 9), np.float32
        ),
        f'{self.name}/gear_pos': specs.Array((3,), np.float32),
        f'{self.name}/gear_rot': specs.Array((9,), np.float32),
        f'{self.name}/fixture_pos': specs.Array((3,), np.float32),
        f'{self.name}/fixture_rot': specs.Array((9,), np.float32),
        f'{self.name}/shaft_base': specs.Array((3,), np.float32),
    }

  def get_measurements(
      self, simulator: simulator_module.Simulator
  ) -> Mapping[str, torch.Tensor]:
    data = simulator.data
    return {
        f'{self.name}/shaft_sites': data.site_xpos[:, self._shaft],
        f'{self.name}/bore_sites': data.site_xpos[:, self._bore],
        f'{self.name}/free_sites': data.site_xpos[:, self._free],
        f'{self.name}/anchor_sites': torch.stack(
            [data.site_xpos[:, ids] for ids in self._anchors], dim=1
        ),
        f'{self.name}/anchor_pos': data.xpos[:, self._anchor_ids],
        f'{self.name}/anchor_rot': (
            data.xmat[:, self._anchor_ids].reshape(-1, self._anchor_count, 9)
        ),
        f'{self.name}/gear_pos': data.xpos[:, self._gear_id],
        f'{self.name}/gear_rot': data.xmat[:, self._gear_id].reshape(-1, 9),
        f'{self.name}/fixture_pos': data.xpos[:, self._fixture_id],
        f'{self.name}/fixture_rot': (
            data.xmat[:, self._fixture_id].reshape(-1, 9)
        ),
        f'{self.name}/shaft_base': data.xpos[:, self._shaft_id],
    }


class GearStateProducer(feature_producer.FeatureProducer):
  """Compute site labels and first catch, all-anchor mesh and success events."""

  def __init__(
      self,
      *,
      name: str,
      anchor_count: int,
      module: float,
      outlines: tuple[np.ndarray, ...],
      nworld: int = 1,
      xpu_device: str = 'cpu',
  ):
    super().__init__()
    if anchor_count not in (1, 2) or module <= 0:
      raise ValueError('Expected one or two anchors and a positive module.')
    self._name = name
    self._anchor_count = anchor_count
    if len(outlines) != anchor_count + 1:
      raise ValueError('Expected an outline for the free gear and each anchor.')
    self._device = torch.device(xpu_device)
    self._outlines = tuple(
        torch.as_tensor(o.copy(), dtype=torch.float32, device=self._device)
        for o in outlines
    )
    self._caught = torch.zeros(nworld, dtype=torch.bool, device=self._device)
    self._meshed = torch.zeros_like(self._caught)
    self._succeeded = torch.zeros_like(self._caught)
    self._shaft_labels = torch.full((nworld, 64), -1.0, device=self._device)
    self._free_labels = torch.full_like(self._shaft_labels, -1.0)
    self._anchor_labels = torch.full(
        (nworld, anchor_count, 64), -1.0, device=self._device
    )
    self._catch_event = torch.zeros(nworld, device=self._device)
    self._mesh_event = torch.zeros_like(self._catch_event)
    self._success_event = torch.zeros_like(self._catch_event)

  @property
  def name(self) -> str:
    return self._name

  def required_features_keys(self) -> set[str]:
    return {
        f'gear_geometry/{key}'
        for key in (
            'shaft_sites',
            'bore_sites',
            'free_sites',
            'anchor_sites',
            'anchor_pos',
            'anchor_rot',
            'gear_pos',
            'gear_rot',
            'fixture_pos',
            'fixture_rot',
            'shaft_base',
        )
    }

  def produced_features_spec(self) -> Mapping[str, specs.Array]:
    return {
        f'{self.name}/shaft_labels': specs.Array((64,), np.float32),
        f'{self.name}/free_labels': specs.Array((64,), np.float32),
        f'{self.name}/anchor_labels': specs.Array(
            (self._anchor_count, 64), np.float32
        ),
        f'{self.name}/catch_event': specs.Array((), np.float32),
        f'{self.name}/mesh_event': specs.Array((), np.float32),
        f'{self.name}/success_event': specs.Array((), np.float32),
    }

  def _evaluate(
      self,
      features: Mapping[str, torch.Tensor],
      env_mask: torch.Tensor | None,
      *,
      emit_events: bool,
  ) -> None:
    g = lambda key: features[f'gear_geometry/{key}']
    gear_rot = g('gear_rot').reshape(-1, 3, 3)
    gear_pos = g('gear_pos')
    shaft_local = torch.einsum(
        'bij,bpj->bpi',
        gear_rot.transpose(-1, -2),
        g('shaft_sites') - gear_pos[:, None],
    )
    bore_local = torch.einsum(
        'bij,bpj->bpi',
        gear_rot.transpose(-1, -2),
        g('bore_sites') - gear_pos[:, None],
    )
    plane_z = bore_local[..., 2].mean(dim=-1, keepdim=True)
    _, inside_bore = _classify_sites_and_opening(
        shaft_local, (bore_local[..., :2],), plane_z, _FREE_HEIGHT
    )
    z = shaft_local[..., 2] - plane_z
    free_local = torch.einsum(
        'bij,bpj->bpi',
        gear_rot.transpose(-1, -2),
        g('free_sites') - gear_pos[:, None],
    )
    # A shaft point below the upper opening but still below the bottom face
    # has not entered the gear. This prevents a false catch while hovering.
    bottom_z = free_local[..., 2].mean(dim=-1, keepdim=True)
    inside = inside_bore & (z < 0) & (shaft_local[..., 2] > bottom_z)
    contact = ~inside_bore & (z.abs() <= _FREE_HEIGHT)
    shaft_labels = torch.where(inside, 1.0, torch.where(contact, 0.0, -1.0))

    fixture_rot = g('fixture_rot').reshape(-1, 3, 3).transpose(-1, -2)
    fixture_pos = g('fixture_pos')
    free = torch.einsum(
        'bij,bpj->bpi', fixture_rot, g('free_sites') - fixture_pos[:, None]
    )
    anchor = torch.einsum(
        'bij,bapj->bapi',
        fixture_rot,
        g('anchor_sites') - fixture_pos[:, None, None],
    )
    distance = torch.cdist(
        free[..., :2].unsqueeze(1).expand(-1, self._anchor_count, -1, -1),
        anchor[..., :2],
    )
    nearest_anchor = distance.argmin(dim=-1)
    nearest_free = distance.argmin(dim=-2)
    free_z = free[:, None, :, 2].expand(-1, self._anchor_count, -1)
    anchor_z = anchor[..., 2]
    free_delta = free_z - torch.gather(anchor_z, 2, nearest_anchor)
    anchor_delta = torch.gather(free_z, 2, nearest_free) - anchor_z

    # A tip is in mesh only in the opposing gear's tooth annulus and in a
    # tooth space. Proximity alone also marks nearby teeth that overlap solid
    # material. Permit a small numerical/physics contact penetration.
    def tooth_space(points, center, rotation, outline):
      local = torch.einsum(
          'bij,bpj->bpi', rotation.transpose(-1, -2), points - center[:, None]
      )
      xy = local[..., :2]
      ring = outline.unsqueeze(0).expand(xy.shape[0], -1, -1)
      _, inside = _classify_sites_and_opening(local, (ring,), 0.0, _FREE_HEIGHT)
      edge = torch.roll(ring, -1, dims=1) - ring
      relative = xy[:, :, None, :] - ring[:, None, :, :]
      t = (relative * edge[:, None]).sum(-1) / edge.square().sum(-1)[
          :, None
      ].clamp_min(1e-20)
      nearest = relative - t.clamp(0, 1)[..., None] * edge[:, None]
      boundary_distance = torch.linalg.vector_norm(nearest, dim=-1).amin(-1)
      radius = torch.linalg.vector_norm(xy, dim=-1)
      ring_radius = torch.linalg.vector_norm(outline, dim=-1)
      annulus = (radius >= ring_radius.min() - 0.0001) & (
          radius <= ring_radius.max() + 0.0001
      )
      return annulus, annulus & (~inside | (boundary_distance <= 0.0001))

    free_mesh = []
    anchor_mesh = []
    free_annulus = []
    anchor_annulus = []
    anchor_pos = g('anchor_pos')
    anchor_rot = g('anchor_rot').reshape(-1, self._anchor_count, 3, 3)
    for i in range(self._anchor_count):
      annulus, mesh = tooth_space(
          g('free_sites'),
          anchor_pos[:, i],
          anchor_rot[:, i],
          self._outlines[i + 1],
      )
      free_annulus.append(annulus)
      free_mesh.append(mesh)
      annulus, mesh = tooth_space(
          g('anchor_sites')[:, i], gear_pos, gear_rot, self._outlines[0]
      )
      anchor_annulus.append(annulus)
      anchor_mesh.append(mesh)
    free_mesh = torch.stack(free_mesh, dim=1)
    anchor_mesh = torch.stack(anchor_mesh, dim=1)

    def labels(delta, annulus, in_space):
      active = torch.stack(annulus, dim=1)
      mesh = active & in_space & (delta < 0)
      touching = active & (delta >= 0) & (delta <= _FREE_HEIGHT)
      return torch.where(mesh, 1.0, torch.where(touching, 0.0, -1.0))

    free_labels = labels(free_delta, free_annulus, free_mesh).amax(dim=1)
    anchor_labels = labels(anchor_delta, anchor_annulus, anchor_mesh)
    all_mesh = (anchor_labels == 1).any(dim=-1).all(dim=-1)
    catch = inside.any(dim=-1)
    shaft_base = torch.einsum(
        'bij,bj->bi', fixture_rot, g('shaft_base') - fixture_pos
    )
    # The unextended shaft body starts at the fixture surface (its collar).
    seated = (free[..., 2] - shaft_base[:, None, 2]).abs().amax(
        dim=-1
    ) <= _FREE_HEIGHT + 1e-7
    success = inside.all(dim=-1) & seated & all_mesh
    if env_mask is None:
      env_mask = torch.ones_like(self._caught)
    self._shaft_labels[env_mask] = shaft_labels[env_mask]
    self._free_labels[env_mask] = free_labels[env_mask]
    self._anchor_labels[env_mask] = anchor_labels[env_mask]
    for value, event, happened in (
        (catch, self._catch_event, self._caught),
        (all_mesh, self._mesh_event, self._meshed),
        (success, self._success_event, self._succeeded),
    ):
      event[env_mask] = (value & ~happened & emit_events)[env_mask].float()
      if emit_events:
        happened[env_mask] |= value[env_mask]

  def reset(self, env_mask: torch.Tensor | None = None) -> None:
    if env_mask is None:
      env_mask = torch.ones_like(self._caught)
    for state in (self._caught, self._meshed, self._succeeded):
      state[env_mask] = False
    for labels in (self._shaft_labels, self._free_labels, self._anchor_labels):
      labels[env_mask] = -1
    for event in (self._catch_event, self._mesh_event, self._success_event):
      event[env_mask] = 0

  def on_begin_stepping(self, required_features, env_mask=None) -> None:
    self._evaluate(required_features, env_mask, emit_events=False)

  def on_step(self, required_features) -> None:
    self._evaluate(required_features, None, emit_events=True)

  def produce_features(self, required_features) -> Mapping[str, torch.Tensor]:
    del required_features
    return {
        f'{self.name}/shaft_labels': self._shaft_labels,
        f'{self.name}/free_labels': self._free_labels,
        f'{self.name}/anchor_labels': self._anchor_labels,
        f'{self.name}/catch_event': self._catch_event,
        f'{self.name}/mesh_event': self._mesh_event,
        f'{self.name}/success_event': self._success_event,
    }


def terminate_on_success(features: Mapping[str, torch.Tensor]) -> torch.Tensor:
  """Terminate on the first fully seated and meshed success."""
  return torch.where(
      features['gear_state/success_event'] > 0,
      termination_checker.TerminationResult.TERMINATE,
      termination_checker.TerminationResult.DO_NOT_TERMINATE,
  )
