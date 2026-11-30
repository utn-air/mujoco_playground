"""Opt-in synchronized timing of the tactile rollout path, per rank.

Diagnostic only: synchronizing around nested stages changes scheduling and
therefore timings. The actor and renderer figures are included in their parent
stage, not additional time.
"""

from __future__ import annotations

from collections import defaultdict
import functools
import json
import os
import time

import torch


def install(runner, device: str, warmup_steps: int, profile_steps: int):
  """Print one per-rank JSON summary after the selected rollout steps."""
  if profile_steps <= 0 or warmup_steps < 0:
    raise ValueError("profile_steps must be positive and warmup non-negative")
  from mujoco_playground.tasks.manipulation.peg_in_hole.fr3_robotiq import tactile_task

  alg = runner.alg
  device = torch.device(device)
  elapsed = defaultdict(float)
  calls = defaultdict(int)
  state = {"step": 0, "active": False, "phase": ""}

  def synchronize():
    if device.type == "cuda":
      torch.cuda.synchronize(device)

  def timed(name, fn):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
      if not state["active"]:
        return fn(*args, **kwargs)
      synchronize()
      start = time.perf_counter()
      try:
        return fn(*args, **kwargs)
      finally:
        synchronize()
        elapsed[name] += time.perf_counter() - start
        calls[name] += 1

    return wrapped

  act = timed("action", alg.act)
  step = timed("environment", runner.env.step)
  process = timed("process_transition", alg.process_env_step)
  alg.storage.add_transition = timed(
      "rollout_storage", alg.storage.add_transition
  )
  actor = alg._raw_actor
  if hasattr(actor, "encode_tactile"):
    original_encode = actor.encode_tactile

    def encode(*args, **kwargs):
      return timed("encoder_" + state["phase"], original_encode)(
          *args, **kwargs
      )

    actor.encode_tactile = encode
  tactile_task.TaximDevice._render = timed(
      "taxim_render", tactile_task.TaximDevice._render
  )

  def profiled_act(*args, **kwargs):
    state["active"] = (
        warmup_steps <= state["step"] < warmup_steps + profile_steps
    )
    state["phase"] = "action"
    return act(*args, **kwargs)

  def profiled_step(*args, **kwargs):
    state["phase"] = "environment"
    return step(*args, **kwargs)

  def profiled_process(*args, **kwargs):
    state["phase"] = "process"
    result = process(*args, **kwargs)
    state["active"] = False
    state["step"] += 1
    if state["step"] == warmup_steps + profile_steps:
      report = {
          "rank": int(os.environ.get("RANK", "0")),
          "device": str(device),
          "worlds": runner.env.num_envs,
          "warmup_steps": warmup_steps,
          "profile_steps": profile_steps,
          "mean_ms_per_step": {
              name: round(total * 1000 / profile_steps, 3)
              for name, total in sorted(elapsed.items())
          },
          "calls": dict(sorted(calls.items())),
          "note": (
              "Nested stages are included in parent stages; synchronization"
              " changes timing."
          ),
      }
      print(
          "COLLECTION_PROFILE " + json.dumps(report, sort_keys=True), flush=True
      )
    return result

  alg.act = profiled_act
  runner.env.step = profiled_step
  alg.process_env_step = profiled_process
