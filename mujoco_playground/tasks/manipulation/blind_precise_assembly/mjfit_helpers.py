"""Sampling helpers for procedural assembly geometry."""

import numpy as np


def _quantize(
    value: float,
    step: float,
    lower: float | None = None,
    upper: float | None = None,
) -> float:
  """Rounds a value to a grid, optionally aligned to a lower bound."""
  origin = 0.0 if lower is None else lower
  result = origin + round((value - origin) / step) * step
  if lower is not None:
    result = max(result, lower)
  if upper is not None:
    result = min(result, upper)
  return float(result)


def _sample_log_uniform(
    rng: np.random.Generator, lower: float, upper: float
) -> float:
  """Samples x with log(x) uniform between log(lower) and log(upper)."""
  return float(np.exp(rng.uniform(np.log(lower), np.log(upper))))
