"""Asset helpers for per-world assembly geometry."""

import time

from absl import logging
import mujoco
from reaf.simulation import torch as sim_device


def log_progress(
    stage: str, completed: int, total: int, started: float
) -> None:
  """Report the first item, every 100 items, and the final item."""
  if completed == 1 or completed % 100 == 0 or completed == total:
    logging.info(
        "Assembly %s: %d/%d (%.1f s)",
        stage,
        completed,
        total,
        time.monotonic() - started,
    )


def _body_asset(spec: mujoco.MjSpec, name: str) -> sim_device.MultiAsset:
  spec = spec.copy()
  for body in list(spec.worldbody.bodies):
    if body.name != name:
      spec.delete(body)
  body = spec.body(name)
  body.mocap = False
  for item in (*list(body.joints), *list(body.sites)):
    spec.delete(item)
  return sim_device.MultiAsset(spec=spec)


def _copy_inline_meshes(
    spec: mujoco.MjSpec, prefix: str, asset_spec: mujoco.MjSpec
) -> bool:
  """Copy simple inline convex meshes; leave other assets to the generic path."""
  if asset_spec.assets or asset_spec.materials or asset_spec.textures:
    return False
  body = asset_spec.worldbody.first_body()
  if any(geom.material for geom in body.geoms):
    return False
  names = dict.fromkeys(geom.meshname for geom in body.geoms if geom.meshname)
  meshes = [asset_spec.mesh(name) for name in names]
  if any(
      mesh is None
      or mesh.file
      or mesh.material
      or mesh.needsdf
      or mesh.plugin.active
      or not len(mesh.uservert)
      or len(mesh.userface)
      or len(mesh.usernormal)
      or len(mesh.usertexcoord)
      or len(mesh.userfacenormal)
      or len(mesh.userfacetexcoord)
      or len(mesh.usernode)
      or len(mesh.usertet)
      for mesh in meshes
  ):
    return False
  for mesh in meshes:
    spec.add_mesh(
        name=prefix + mesh.name,
        uservert=list(mesh.uservert),
        scale=mesh.scale,
        refpos=mesh.refpos,
        refquat=mesh.refquat,
        inertia=mesh.inertia,
        smoothnormal=mesh.smoothnormal,
        maxhullvert=mesh.maxhullvert,
    )
  return True


class LoggedMultiAssetDevice(sim_device.MultiAssetDevice):
  """Reports the stages of compiling and installing multi-world geometry."""

  def __init__(self, *, name, body_name, assets, resample_on_reset=False):
    started = time.monotonic()
    logging.info("Assembly %s: compiling %d assets", name, len(assets))
    super().__init__(
        name=name,
        body_name=body_name,
        assets=assets,
        resample_on_reset=resample_on_reset,
        progress_callback=self._log_asset_progress,
        asset_copy_callback=_copy_inline_meshes,
    )
    logging.info(
        "Assembly %s: compiled %d assets (%.1f s)",
        name,
        len(assets),
        time.monotonic() - started,
    )

  def configure_spec(self, spec: mujoco.MjSpec) -> mujoco.MjSpec:
    started = time.monotonic()
    self._addition_started = started
    logging.info("Assembly %s: adding assets to the model", self.name)
    spec = super().configure_spec(spec)
    logging.info(
        "Assembly %s: assets added (%.1f s)",
        self.name,
        time.monotonic() - started,
    )
    return spec

  def _log_asset_progress(self, completed: int, total: int) -> None:
    log_progress(
        f"{self.name} asset addition", completed, total, self._addition_started
    )

  def initialize(self, simulator) -> None:
    started = time.monotonic()
    logging.info("Assembly %s: assigning world geometry", self.name)
    super().initialize(simulator)
    logging.info(
        "Assembly %s: world geometry assigned (%.1f s)",
        self.name,
        time.monotonic() - started,
    )


class MocapMultiAssetDevice(LoggedMultiAssetDevice):
  """Use MultiAssetDevice with a mocap fixture body."""

  def configure_spec(self, spec: mujoco.MjSpec) -> mujoco.MjSpec:
    body = spec.body(self._body_name)
    if body is None or not body.mocap:
      raise ValueError("The fixture must be a mocap body.")
    body.mocap = False
    joint = body.add_freejoint(name=f"{self.name}/temporary_joint")
    try:
      spec = super().configure_spec(spec)
    finally:
      spec.delete(joint)
      body.mocap = True
    logging.info("Assembly: compiling the shared MuJoCo/Warp model")
    return spec
