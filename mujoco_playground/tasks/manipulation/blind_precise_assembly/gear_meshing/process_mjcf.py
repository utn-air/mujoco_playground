"""Sample study-range gear assemblies and generate their MJCF assets."""

import hashlib
import json
import os
import tempfile
from typing import Any
import xml.etree.ElementTree as ET

from absl import app
from absl import flags
from absl import logging
from etils import epath
import mjfit
import mujoco
from mujoco_playground.tasks.manipulation.blind_precise_assembly.mjfit_helpers import _sample_log_uniform
import numpy as np
import shapely

_OUTPUT_DIR = flags.DEFINE_string(
    "gear_output_dir", None, "Asset output directory."
)
_SEED = flags.DEFINE_integer("gear_seed", 0, "Random seed.")
_COUNT = flags.DEFINE_integer("gear_count", 1, "Number of gear assemblies.")
_ANCHORS = flags.DEFINE_integer(
    "gear_anchors", None, "Anchor count: 1 or 2; omit to sample."
)
_INPUT_XML = flags.DEFINE_string(
    "gear_input_xml", None, "Existing gear fixture XML to add sites to."
)
_OUTPUT_XML = flags.DEFINE_string(
    "gear_output_xml", None, "New XML file to write with visible sites."
)
_INSPECTION_LIFT = flags.DEFINE_float(
    "gear_inspection_lift",
    0.0,
    "Raise the free gear in the output XML for visual inspection, in meters.",
)
_INSPECTION_X = flags.DEFINE_float(
    "gear_inspection_x",
    0.0,
    "Shift the free gear along x in the output XML for inspection, in meters.",
)

_SITE_COUNT = 64
_SITE_RADIUS = 0.00012
_SITE_REVISION = 4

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


def tooth_outlines(spec: mujoco.MjSpec, anchor_count: int):
  """Extract each gear's actual disc silhouette in its body coordinates."""
  outlines = []
  for name in ("gear_b", "gear_a", "gear_c")[: anchor_count + 1]:
    mesh = spec.mesh(spec.geom(f"{name}_visual").meshname)
    vertices = np.asarray(mesh.uservert).reshape(-1, 3)
    faces = np.asarray(mesh.userface).reshape(-1, 3)
    radii = np.linalg.norm(vertices[:, :2], axis=1)
    top = vertices[np.isclose(radii, radii.max(), atol=1e-8), 2].max()
    triangles = vertices[faces]
    triangles = triangles[
        np.all(np.isclose(triangles[:, :, 2], top, atol=1e-8), axis=1), :, :2
    ]
    polygons = [shapely.Polygon(t) for t in triangles]
    polygons = [p for p in polygons if p.area > 1e-12]
    # Triangulated facets may differ by nanometers at their shared edges.
    polygon = (
        shapely.union_all(polygons, grid_size=1e-9).buffer(1e-8).buffer(-1e-8)
    )
    if polygon.geom_type == "MultiPolygon":
      largest = max(polygon.geoms, key=lambda part: part.area)
      if polygon.area - largest.area <= largest.area * 1e-8:
        polygon = largest
    if polygon.geom_type != "Polygon":
      raise ValueError(f"Could not reconstruct {name} tooth outline.")
    outline = np.asarray(polygon.simplify(1e-8).exterior.coords[:-1])
    outlines.append(outline)
  return tuple(outlines)


def _tooth_tip_sites(spec: mujoco.MjSpec, name: str) -> np.ndarray:
  """Distribute 64 points over the actual polygonal tooth-tip edges."""
  geom = spec.geom(f"{name}_visual")
  if geom is None or geom.type != mujoco.mjtGeom.mjGEOM_MESH:
    raise ValueError(f"Missing visual mesh geom for {name}.")
  mesh = spec.mesh(geom.meshname)
  if mesh is None or mesh.file or not len(mesh.uservert):
    raise ValueError(f"{name} requires an inline visual mesh.")
  if not np.allclose(geom.pos, 0) or not np.allclose(geom.quat, (1, 0, 0, 0)):
    raise ValueError(f"{name} visual mesh must use the gear body frame.")
  vertices = np.asarray(mesh.uservert, dtype=np.float64).reshape(-1, 3)
  radii = np.linalg.norm(vertices[:, :2], axis=1)
  radius = float(radii.max())
  tip_vertices = vertices[np.abs(radii - radius) < max(1e-8, radius * 2e-6)]
  xy = np.unique(np.round(tip_vertices[:, :2], decimals=10), axis=0)
  angles = np.mod(np.arctan2(xy[:, 1], xy[:, 0]), 2 * np.pi)
  order = np.argsort(angles)
  xy, angles = xy[order], angles[order]
  gaps = np.diff(np.r_[angles, angles[0] + 2 * np.pi])
  threshold = (float(np.min(gaps)) + float(np.max(gaps))) / 2
  breaks = np.flatnonzero(gaps > threshold)
  if len(breaks) < 3 or len(breaks) > _SITE_COUNT:
    raise ValueError(f"Cannot identify 3–64 tooth tips for {name}.")
  groups = []
  for i, end in enumerate(breaks):
    previous = breaks[i - 1]
    indices = (previous + np.arange(1, (end - previous) % len(xy) + 1)) % len(
        xy
    )
    points = xy[indices]
    if len(points) < 2:
      raise ValueError(f"Cannot identify the tip edges for {name}.")
    groups.append(points)
  edge_z = float(
      tip_vertices[:, 2].min() if name == "gear_b" else tip_vertices[:, 2].max()
  )
  result = []
  for tooth, points in enumerate(groups):
    count = (tooth + 1) * _SITE_COUNT // len(
        groups
    ) - tooth * _SITE_COUNT // len(groups)
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.r_[0.0, np.cumsum(lengths)]
    if cumulative[-1] <= 0:
      raise ValueError(f"Degenerate tooth tip on {name}.")
    for j in range(count):
      distance = cumulative[-1] * (j + 0.5) / count
      edge = min(
          int(np.searchsorted(cumulative, distance, side="right")) - 1,
          len(lengths) - 1,
      )
      point = points[edge] + (points[edge + 1] - points[edge]) * (
          (distance - cumulative[edge]) / lengths[edge]
      )
      result.append((point[0], point[1], edge_z))
  return np.asarray(result)


def add_sites_to_xml(
    xml: str, *, inspection_lift: float = 0.0, inspection_x: float = 0.0
) -> str:
  """Attach visible shaft and tooth-tip sites to a generated gear fixture."""
  if not np.isfinite(inspection_lift) or inspection_lift < 0:
    raise ValueError("inspection_lift must be finite and nonnegative.")
  if not np.isfinite(inspection_x):
    raise ValueError("inspection_x must be finite.")
  spec = mujoco.MjSpec.from_string(xml)
  root = ET.fromstring(xml)
  shaft = spec.geom("gear_b_shaft")
  shaft_body = spec.body("gear_b_shaft_body")
  if (
      shaft is None
      or shaft_body is None
      or shaft.type != mujoco.mjtGeom.mjGEOM_CYLINDER
  ):
    raise ValueError(
        "The fixture must contain the free gear's cylindrical shaft."
    )
  gear_names = [
      name for name in ("gear_a", "gear_b", "gear_c") if spec.body(name)
  ]
  if gear_names not in (["gear_a", "gear_b"], ["gear_a", "gear_b", "gear_c"]):
    raise ValueError("Expected gear_a, gear_b, and optionally gear_c.")
  expected = [f"shaft_rim_{i:02d}" for i in range(_SITE_COUNT)]
  expected += [
      f"{name}_tooth_tip_{i:02d}"
      for name in gear_names
      for i in range(_SITE_COUNT)
  ]
  expected += [f"gear_b_bore_{i:02d}" for i in range(_SITE_COUNT)]
  if any(spec.site(name) is not None for name in expected):
    raise ValueError("Gear or shaft sites already exist in the fixture.")
  rotation = np.empty(9)
  mujoco.mju_quat2Mat(rotation, shaft.quat)
  rotation = rotation.reshape(3, 3)
  shaft_element = root.find(".//body[@name='gear_b_shaft_body']")

  def add_site(body, name, position, color):
    ET.SubElement(
        body,
        "site",
        name=name,
        pos=" ".join(format(float(v), ".17g") for v in position),
        type="sphere",
        size=format(_SITE_RADIUS, ".17g"),
        rgba=" ".join(str(v) for v in color),
        group="0",
    )

  for i in range(_SITE_COUNT):
    angle = 2 * np.pi * i / _SITE_COUNT
    local = np.array([
        shaft.size[0] * np.cos(angle),
        shaft.size[0] * np.sin(angle),
        shaft.size[1],
    ])
    add_site(
        shaft_element,
        f"shaft_rim_{i:02d}",
        shaft.pos + rotation @ local,
        (0, 1, 1, 1),
    )
  colors = ((1, 0.25, 0.2, 1), (1, 0.85, 0, 1), (0.25, 1, 0.25, 1))
  for name, color in zip(gear_names, colors):
    body = root.find(f".//body[@name='{name}']")
    for i, point in enumerate(_tooth_tip_sites(spec, name)):
      add_site(body, f"{name}_tooth_tip_{i:02d}", point, color)
  free_geom = spec.geom("gear_b_visual")
  vertices = np.asarray(spec.mesh(free_geom.meshname).uservert).reshape(-1, 3)
  radii = np.linalg.norm(vertices[:, :2], axis=1)
  inner = vertices[np.abs(radii - radii.min()) < 1e-8]
  ring = np.unique(np.round(inner[:, :2], decimals=10), axis=0)
  if len(ring) != _SITE_COUNT:
    raise ValueError(f"Expected 64 bore vertices, found {len(ring)}.")
  ring = ring[np.argsort(np.mod(np.arctan2(ring[:, 1], ring[:, 0]), 2 * np.pi))]
  bore_top = float(inner[:, 2].max())
  free_body = root.find(".//body[@name='gear_b']")
  for i, point in enumerate(ring):
    add_site(
        free_body, f"gear_b_bore_{i:02d}", (*point, bore_top), (0.8, 0.2, 1, 1)
    )
  if inspection_lift or inspection_x:
    body = root.find(".//body[@name='gear_b']")
    position = np.asarray(spec.body("gear_b").pos).copy()
    position[0] += inspection_x
    position[2] += inspection_lift
    body.set("pos", " ".join(format(float(v), ".17g") for v in position))
    option = root.find("option")
    if option is None:
      option = ET.Element("option")
      root.insert(0, option)
    option.set("gravity", "0 0 0")
  result = ET.tostring(root, encoding="unicode")
  mujoco.MjSpec.from_string(result).compile()
  return result


def add_gear_sites(
    input_xml: str,
    output_xml: str,
    *,
    inspection_lift: float = 0.0,
    inspection_x: float = 0.0,
) -> None:
  """Write a new fixture XML containing visible contact sites."""
  source = epath.Path(input_xml).expanduser().resolve()
  destination = epath.Path(output_xml).expanduser().resolve()
  if source == destination or destination.exists():
    raise ValueError("Output must be a new file, distinct from the input.")
  xml = add_sites_to_xml(
      source.read_text(),
      inspection_lift=inspection_lift,
      inspection_x=inspection_x,
  )
  destination.parent.mkdir(parents=True, exist_ok=True)
  destination.write_text(xml)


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
      {
          "fixture_asset_revision": 3,
          "site_revision": _SITE_REVISION,
          "parameters": parameters,
      },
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
  xml = add_sites_to_xml(mjfit.gear_fixture(**parameters))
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
  if _INPUT_XML.value:
    if not _OUTPUT_XML.value:
      raise app.UsageError(
          "--gear_output_xml is required with --gear_input_xml."
      )
    add_gear_sites(
        _INPUT_XML.value,
        _OUTPUT_XML.value,
        inspection_lift=_INSPECTION_LIFT.value,
        inspection_x=_INSPECTION_X.value,
    )
    logging.info("Wrote %s", _OUTPUT_XML.value)
    return
  if _OUTPUT_XML.value:
    if _COUNT.value != 1:
      raise app.UsageError("--gear_output_xml requires --gear_count=1.")
    destination = epath.Path(_OUTPUT_XML.value).expanduser().resolve()
    if destination.exists():
      raise app.UsageError("--gear_output_xml must not already exist.")
    params = sample_mjfit_parameters(
        np.random.default_rng(_SEED.value), anchors=_ANCHORS.value
    )
    xml = add_sites_to_xml(
        mjfit.gear_fixture(**params),
        inspection_lift=_INSPECTION_LIFT.value,
        inspection_x=_INSPECTION_X.value,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(xml)
    logging.info("Wrote %s", destination)
    return
  if _OUTPUT_DIR.value is None:
    raise app.UsageError("--gear_output_dir is required.")
  if _INSPECTION_LIFT.value or _INSPECTION_X.value:
    raise app.UsageError("Inspection offsets require --gear_output_xml.")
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
