"""Peg and fixture site discovery and geometric contact labels."""

import re

import mujoco
import torch

_SITE_COUNT = 64
_FREE_HEIGHT = 0.001


def site_names_from_spec(
    spec: mujoco.MjSpec,
) -> tuple[tuple[str, ...], tuple[tuple[tuple[float, float], ...], ...], float]:
  """Reads the 64 peg sites and ordered plate edge rings from an MJCF spec."""
  peg = spec.body("peg")
  plate = spec.body("plate")
  if peg is None or plate is None:
    raise ValueError("The MJCF must define bodies named 'peg' and 'plate'.")

  peg_sites = {}
  for site in peg.sites:
    match = re.fullmatch(r"peg_(\d+)", site.name)
    if match:
      peg_sites[int(match.group(1))] = site.name
  if sorted(peg_sites) != list(range(_SITE_COUNT)):
    raise ValueError(
        f"Expected peg_0 through peg_{_SITE_COUNT - 1}; found "
        f"{len(peg_sites)} peg sites. Run process_mjcf.py first."
    )

  edge_sites: dict[int, dict[int, object]] = {}
  for site in plate.sites:
    match = re.fullmatch(r"plate_edge_(\d+)_(\d+)", site.name)
    if match:
      ring_id, point_id = (int(value) for value in match.groups())
      edge_sites.setdefault(ring_id, {})[point_id] = site
  if not edge_sites:
    raise ValueError(
        "The plate has no plate_edge_<ring>_<point> sites; "
        "run process_mjcf.py first."
    )

  rings = []
  for ring_id in range(max(edge_sites) + 1):
    ring = edge_sites.get(ring_id, {})
    if sorted(ring) != list(range(len(ring))) or len(ring) < 3:
      raise ValueError(f"Plate edge ring {ring_id} has invalid point indices.")
    rings.append(tuple(tuple(ring[i].pos[:2]) for i in range(len(ring))))
  plate_top_z = float(next(iter(edge_sites[0].values())).pos[2])
  return (
      tuple(peg_sites[i] for i in range(_SITE_COUNT)),
      tuple(rings),
      plate_top_z,
  )


def classify_sites(
    peg_sites_plate: torch.Tensor,
    plate_edge_rings: tuple[torch.Tensor, ...],
    plate_top_z: float | torch.Tensor,
    free_height: float = _FREE_HEIGHT,
) -> torch.Tensor:
  """Labels peg sites geometrically as free (-1), contact (0), or inside (1).

  Args:
    peg_sites_plate: Peg sample points in plate coordinates, shape (..., 64, 3).
    plate_edge_rings: Ordered XY vertices, shared or batched by world.
    plate_top_z: Plate top height, scalar or shape (nworld, 1).
    free_height: Distance threshold from the plate top and rim.

  The opening uses an even-odd fill rule across its rings. Thus the first ring
  is the opening boundary and additional rings mark islands or holes.
  Sites below the top plane and inside the opening are inside. Sites more than
  ``free_height`` above the top plane are free. Sites above the opening are
  also free when their distance to the rim exceeds ``free_height``. All other
  sites are contact. These labels do not depend on MuJoCo collision contacts.
  """
  labels, _ = _classify_sites_and_opening(
      peg_sites_plate, plate_edge_rings, plate_top_z, free_height
  )
  print(labels)
  return labels


def _classify_sites_and_opening(
    peg_sites_plate: torch.Tensor,
    plate_edge_rings: tuple[torch.Tensor, ...],
    plate_top_z: float | torch.Tensor,
    free_height: float,
    *,
    return_rim_distance_sq: bool = False,
) -> (
    tuple[torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
):
  """Return labels, opening mask and optionally squared XY rim distance."""
  xy = peg_sites_plate[..., :2]
  inside_opening = torch.zeros(
      xy.shape[:-1], dtype=torch.bool, device=xy.device
  )
  rim_distance_sq = torch.full_like(xy[..., 0], float("inf"))
  px = xy[..., 0]
  py = xy[..., 1]
  for ring in plate_edge_rings:
    start = ring if ring.ndim == 2 else ring[:, None, :, :]
    end = torch.roll(start, shifts=-1, dims=-2)
    xi, yi = start[..., 0], start[..., 1]
    xj, yj = end[..., 0], end[..., 1]
    crosses_y = (yi > py[..., None]) != (yj > py[..., None])
    x_intersection = xi + (py[..., None] - yi) * (xj - xi) / torch.where(
        yj != yi, yj - yi, torch.ones_like(yj)
    )
    crosses_x = px[..., None] < x_intersection
    ring_inside = torch.remainder(
        torch.sum(crosses_y & crosses_x, dim=-1), 2
    ).bool()
    inside_opening ^= ring_inside

    edge = end - start
    offset = xy[..., None, :] - start
    edge_length_sq = (edge * edge).sum(dim=-1)
    projection = (offset * edge).sum(dim=-1) / edge_length_sq.clamp_min(
        torch.finfo(xy.dtype).tiny
    )
    nearest_offset = offset - projection.clamp(0.0, 1.0)[..., None] * edge
    ring_distance_sq = (
        (nearest_offset * nearest_offset).sum(dim=-1).amin(dim=-1)
    )
    rim_distance_sq = torch.minimum(rim_distance_sq, ring_distance_sq)

  z = peg_sites_plate[..., 2]
  inside = inside_opening & (z < plate_top_z)
  free = z > plate_top_z + free_height
  free |= (
      inside_opening
      & (z >= plate_top_z)
      & (rim_distance_sq + (z - plate_top_z).square() > free_height**2)
  )
  labels = torch.where(inside, 1.0, torch.where(free, -1.0, 0.0))
  if return_rim_distance_sq:
    return labels, inside_opening, rim_distance_sq
  return labels, inside_opening
