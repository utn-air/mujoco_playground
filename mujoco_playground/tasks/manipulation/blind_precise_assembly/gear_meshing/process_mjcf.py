"""Sample study-range gear assemblies and generate their MJCF assets."""

import hashlib
import json
import os
import tempfile
from typing import Any

from absl import app
from absl import flags
from absl import logging
from etils import epath
import mjfit
from mujoco_playground.tasks.manipulation.blind_precise_assembly.mjfit_helpers import _sample_log_uniform
import numpy as np

_OUTPUT_DIR = flags.DEFINE_string(
    "gear_output_dir", None, "Asset output directory."
)
_SEED = flags.DEFINE_integer("gear_seed", 0, "Random seed.")
_COUNT = flags.DEFINE_integer("gear_count", 1, "Number of gear assemblies.")
_ANCHORS = flags.DEFINE_integer(
    "gear_anchors", None, "Anchor count: 1 or 2; omit to sample."
)

_RANGES = {
    "module": (0.002375, 0.003125),
    "pressure_angle": (21.25, 23.75),
    "tooth_width": (0.45, 0.47),
    "face_width": (0.00975, 0.01325),
    "backlash": (0.0004, 0.0006),
    "bore_clearance": (0.00075, 0.001),
    "shaft_radius": (0.0045, 0.0055),
    "shaft_stickout": (0.00475, 0.00825),
    "free_mass": (0.128, 0.202),
    "fixture_friction": (0.5, 2.0),
    "shaft_friction": (0.5, 2.0),
    "anchor_friction": (0.30, 0.67),
    "contact_time": (0.0035, 0.0071),
    "damping": (0.00032, 0.0032),
    "hinge_frictionloss": (0.00027, 0.0019),
}
_LOG_PARAMETERS = (
    "fixture_friction",
    "shaft_friction",
    "anchor_friction",
    "contact_time",
    "damping",
    "hinge_frictionloss",
)


def sample_mjfit_parameters(
    rng: np.random.Generator | None = None, *, anchors: int | None = None
) -> dict[str, Any]:
  """Draw one feasible study-range gear config for ``mjfit.gear_fixture``.

  Geometry and mass are uniform, contact and hinge values log-uniform. The
  mass is sampled independently as an approximation. Infeasible combinations
  of tooth width and backlash are rejected, conditioning the distribution.
  """
  if anchors not in (None, 1, 2):
    raise ValueError("anchors must be 1, 2, or None.")
  rng = rng if rng is not None else np.random.default_rng()
  count = anchors if anchors is not None else int(rng.integers(1, 3))
  for _ in range(1000):
    params = {
        "motor": False,
        "teeth": [int(t) for t in rng.integers(16, 25, size=count + 1)],
    }
    for key, bounds in _RANGES.items():
      if key == "backlash":
        params[key] = [float(v) for v in rng.uniform(*bounds, size=count)]
      elif key in _LOG_PARAMETERS:
        params[key] = _sample_log_uniform(rng, *bounds)
      else:
        params[key] = float(rng.uniform(*bounds))
    try:
      mjfit.gear_fixture(**params)
    except ValueError as exc:
      if "Requested backlash cannot be attained" not in str(exc):
        raise
      continue
    return params
  raise ValueError(
      "Could not sample a feasible gear assembly after 1000 attempts."
  )


def generate_randomized_mjfit_xml(
    output_dir: str | epath.Path,
    parameters: dict[str, Any] | None = None,
    rng: np.random.Generator | None = None,
    *,
    anchors: int | None = None,
) -> epath.Path:
  """Generate or reuse an MJCF file identified by all generator parameters."""
  if parameters is not None and anchors is not None:
    raise ValueError(
        "Specify anchors when sampling, not with explicit parameters."
    )
  if parameters is None:
    parameters = sample_mjfit_parameters(rng, anchors=anchors)
  identity = json.dumps(
      {"fixture_asset_revision": 3, "parameters": parameters},
      sort_keys=True,
      separators=(",", ":"),
      allow_nan=False,
  )
  digest = hashlib.sha256(identity.encode()).hexdigest()[:20]
  directory = epath.Path(output_dir).expanduser().resolve()
  directory.mkdir(parents=True, exist_ok=True)
  path = directory / f"gear_{digest}.xml"
  if path.exists():
    return path
  xml = mjfit.gear_fixture(**parameters)
  with tempfile.NamedTemporaryFile(
      mode="w", suffix=".xml", prefix=".gear_", dir=directory, delete=False
  ) as file:
    temp_path = file.name
    try:
      file.write(xml)
      file.flush()
    except BaseException:
      os.unlink(temp_path)
      raise
  try:
    os.replace(temp_path, os.fspath(path))
  finally:
    if os.path.exists(temp_path):
      os.unlink(temp_path)
  return path


def main(argv: list[str]) -> None:
  del argv
  if _OUTPUT_DIR.value is None:
    raise app.UsageError("--gear_output_dir is required.")
  if _COUNT.value < 1:
    raise app.UsageError("--gear_count must be positive.")
  rng = np.random.default_rng(_SEED.value)
  for _ in range(_COUNT.value):
    path = generate_randomized_mjfit_xml(
        _OUTPUT_DIR.value, rng=rng, anchors=_ANCHORS.value
    )
    logging.info("Generated %s", path)


if __name__ == "__main__":
  app.run(main)
