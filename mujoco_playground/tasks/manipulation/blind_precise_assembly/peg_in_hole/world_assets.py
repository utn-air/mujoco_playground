"""Paired peg and fixture geometry for individual simulation worlds."""

from collections.abc import Sequence
import time

from absl import logging
import mujoco
from mujoco_playground.tasks.manipulation.blind_precise_assembly.peg_in_hole import mdp
from mujoco_playground.tasks.manipulation.blind_precise_assembly.world_assets import _body_asset
from mujoco_playground.tasks.manipulation.blind_precise_assembly.world_assets import _copy_inline_meshes
from mujoco_playground.tasks.manipulation.blind_precise_assembly.world_assets import log_progress
from mujoco_playground.tasks.manipulation.blind_precise_assembly.world_assets import LoggedMultiAssetDevice
from mujoco_playground.tasks.manipulation.blind_precise_assembly.world_assets import MocapMultiAssetDevice
import numpy as np
from reaf.simulation import torch as sim_device


def world_geometry(
    paths: Sequence[str],
) -> tuple[
    list[sim_device.MultiAsset],
    list[sim_device.MultiAsset],
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
  """Load paired assets and contact geometry in world order."""
  peg_assets, plate_assets, sites, rings, heights = [], [], [], [], []
  logging.info("Peg-in-hole: preparing geometry for %d worlds", len(paths))
  started = time.monotonic()
  for index, path in enumerate(paths, start=1):
    spec = mujoco.MjSpec.from_file(path)
    names, edges, height = mdp.site_names_from_spec(spec)
    peg_assets.append(_body_asset(spec, "peg"))
    plate_assets.append(_body_asset(spec, "plate"))
    sites.append([spec.site(name).pos.copy() for name in names])
    if len(edges) != 1:
      raise ValueError("Randomized stadium fixtures must have one rim ring.")
    rings.append(np.asarray(edges[0], dtype=np.float32))
    heights.append(height)
    log_progress("geometry preparation", index, len(paths), started)
  max_edges = max(len(ring) for ring in rings)
  padded = np.stack([
      np.pad(ring, ((0, max_edges - len(ring)), (0, 0)), mode="edge")
      for ring in rings
  ])
  return (
      peg_assets,
      plate_assets,
      np.asarray(sites),
      padded,
      np.asarray(heights),
  )
