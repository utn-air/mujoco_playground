# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Script to train RL agent with RSL-RL.

Supports single-GPU and multi-GPU distributed training via torchrun.
"""

from collections.abc import Mapping
import copy
import dataclasses
import difflib
import json
import math
import os
import shutil
import sys

from absl import app
from absl import flags
from absl import logging
from etils import epath
from rsl_rl import runners as rls_rl_runners
import torch
import warp as wp

try:
  from mujoco_playground._src.internal_imports import multiproc  # pyrefly: ignore[missing-import]
except ImportError:
  multiproc = None

from mujoco_playground._src import xpu
from mujoco_playground._src.rl import env_registry
from mujoco_playground._src.rl import rng
from mujoco_playground._src.rl.rsl_rl import vecenv_wrapper

_REMOTE_LOG_DIR = flags.DEFINE_string(
    "remote_logdir", None, "Remote path to save checkpoints and logs."
)
_ENV = flags.DEFINE_string("env", "SO101PickCube", "Environment name to train.")
_SEED = flags.DEFINE_integer("seed", 0, "Random seed.")
_OVERRIDES = flags.DEFINE_string(
    "overrides",
    None,
    "JSON dict string for config overrides with dotted keys for nested params.",
)
_WP_KERNEL_CACHE_DIR = flags.DEFINE_string(
    "wp_kernel_cache_dir",
    "/tmp/wp_kernel_cache",
    "Path to the Warp kernel cache directory.",
)
_DEVICE = flags.DEFINE_string(
    "device",
    None,
    "Device or CUDA index to use, e.g. cuda:0, 0, or cpu (default: cuda:0 if"
    " available).",
)
_LOG_DIR = flags.DEFINE_string(
    "logdir",
    "/tmp/rslrl_logs",
    "Local directory to save logs and checkpoints.",
)
_RESUME_PATH = flags.DEFINE_string(
    "resume_path",
    None,
    "Path to the checkpoint to resume training from.",
)
_ENV_OVERRIDES = flags.DEFINE_string(
    "env_overrides",
    None,
    "JSON dict string for environment config overrides.",
)
_TACTILE_CONFIG = flags.DEFINE_string(
    "tactile_config", None, "JSON file selecting a blind or tactile peg policy."
)
_WANDB_PROJECT = flags.DEFINE_string(
    "wandb_project", "mujoco-playground", "Weights & Biases project name."
)
_WANDB_OFFLINE = flags.DEFINE_bool(
    "wandb_offline", False, "Save W&B runs locally for later syncing."
)
_USE_BFLOAT16 = flags.DEFINE_bool(
    "use_bfloat16", False, "Use bfloat16 AMP autocast for PPO updates."
)
_TORCH_COMPILE_MODE = flags.DEFINE_string(
    "torch_compile_mode",
    None,
    "Override torch_compile_mode ('default', 'reduce-overhead', etc.).",
)

_COLLECTION_PROFILE_STEPS = flags.DEFINE_integer(
    "collection_profile_steps",
    0,
    "Opt-in synchronized rollout timing steps per rank.",
)
_COLLECTION_PROFILE_WARMUP_STEPS = flags.DEFINE_integer(
    "collection_profile_warmup_steps", 8, "Rollout steps before timing begins."
)


def _check_key(obj: object, name: str, full_key: str) -> None:
  """Validates that `name` is a known dataclass field or dict key on `obj`."""
  if dataclasses.is_dataclass(obj):
    available = sorted(f.name for f in dataclasses.fields(obj))
  elif isinstance(obj, dict):
    available = sorted(k for k in obj if isinstance(k, str))
  else:
    raise KeyError(f"Unknown key {name!r} in override {full_key!r}.")
  if name not in available:
    close = difflib.get_close_matches(name, available, n=3, cutoff=0.6)
    hint = (
        f" Did you mean: {', '.join(repr(m) for m in close)}?" if close else ""
    )
    raise KeyError(
        f"Unknown config field {name!r} in override {full_key!r}.{hint}"
        f" Available: {available}"
    )


def update_from_dotted_keys(
    dc_instance: object, overrides_dict: Mapping[str, object]
) -> None:
  """Updates nested dataclass or dict fields, rejecting unknown keys."""
  for key, value in overrides_dict.items():
    *path, leaf = key.split(".")
    obj: object = dc_instance
    for part in path:
      _check_key(obj, part, key)
      obj = obj[part] if isinstance(obj, dict) else getattr(obj, part)
    _check_key(obj, leaf, key)
    if isinstance(obj, dict):
      obj[leaf] = value
    else:
      setattr(obj, leaf, value)


def _tactile_encoder_settings(config: dict, device: str) -> dict[str, bool]:
  taxim_cuda = config.get("sensor", "taxim") == "taxim" and device.startswith(
      "cuda"
  )
  return {
      "compile_encoder": config.get("compile_encoder", taxim_cuda),
      "encoder_bfloat16": config.get(
          "encoder_bfloat16", taxim_cuda and torch.cuda.is_bf16_supported()
      ),
      "encoder_channels_last": config.get("encoder_channels_last", False),
  }


class OnPolicyRunnerTB(rls_rl_runners.OnPolicyRunner):
  """OnPolicyRunner with custom logger and mixed precision update support."""

  def __init__(self, env: vecenv_wrapper.RslRlVecEnvWrapper, *args, **kwargs):
    self.remote_log_dir = kwargs.pop("remote_log_dir", None)
    self.use_bfloat16 = kwargs.pop("use_bfloat16", True)
    self.writer = None
    super().__init__(env, *args, **kwargs)
    self._vec_env = env

    if (
        self.use_bfloat16
        and torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
    ):
      orig_update = self.alg.update

      def bf16_update(*u_args, **u_kwargs):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
          return orig_update(*u_args, **u_kwargs)

      self.alg.update = bf16_update

  def _prepare_logging_writer(self):
    """Prepares the logging writers."""
    self.logger_type = self.cfg.get("logger", "wandb")
    self.logger_type = self.logger_type.lower()
    if self.logger_type == "wandb":
      if self.logger.log_dir is not None and not self.logger.disable_logs:
        from mujoco_playground.rl.rsl_rl import wandb_writer  # pylint: disable=g-import-not-at-top

        self.writer = wandb_writer.WandbWriter(
            self.logger.log_dir, _WANDB_PROJECT.value, _WANDB_OFFLINE.value
        )
        self.logger.writer = self.writer
        self.logger.logger_type = "WandbLogWriter"
        self.logger.init_logging_writer = lambda: None
      return
    if self.logger_type != "tensorboard":
      raise ValueError("Logger must be 'wandb' or 'tensorboard'.")
    self.logger.logger_type = self.logger_type
    log_dir = (
        self.remote_log_dir if self.remote_log_dir else self.logger.log_dir
    )
    if (
        log_dir is not None
        and self.logger.writer is None
        and not self.logger.disable_logs
    ):
      try:
        from clu import metric_writers
        import tensorflow as tf  # pylint: disable=g-import-not-at-top

        # Prevent TensorFlow from allocating GPU memory when imported by CLU to
        # avoid GPU memory contention with PyTorch and MuJoCo Warp.
        tf.config.set_visible_devices([], "GPU")

        writer = metric_writers.create_default_writer(
            log_dir,
            asynchronous=True,
        )
        pending_scalars: dict[str, float] = {}

        def add_scalar(name: str, value: float | torch.Tensor, step: int):
          del step
          if not name.endswith("/time"):
            pending_scalars[name] = float(value)

        writer.add_scalar = add_scalar  # pyrefly: ignore[missing-attribute]
        orig_log = self.logger.log

        def batched_log(*args, **kwargs):
          orig_log(*args, **kwargs)
          sys.stdout.flush()
          if pending_scalars:
            step = int(kwargs["it"] if "it" in kwargs else args[0])
            writer.write_scalars(step, dict(pending_scalars))
            pending_scalars.clear()

        self.logger.log = batched_log  # pyrefly: ignore[bad-assignment]
        self.writer = writer
      except ImportError:
        from torch.utils.tensorboard import SummaryWriter

        self.writer = SummaryWriter(log_dir=log_dir, flush_secs=10)
        self.writer.write_hparams = lambda h: self.writer.add_hparams(  # pytype: disable=attribute-error  # pyrefly: ignore[missing-attribute]
            h, {}
        )
      if self.writer is not None:
        self.logger.writer = self.writer  # pyrefly: ignore[bad-assignment]
        self.logger.init_logging_writer = lambda *args, **kwargs: None

  def save(self, path, infos=None):
    env_state = {"global_step": self._vec_env.global_step}
    infos = {**(infos or {}), "env_state": env_state}
    super().save(path, infos)
    if self.remote_log_dir and self.logger.log_dir:
      rel = os.path.relpath(path, self.logger.log_dir)
      remote_dest = epath.Path(self.remote_log_dir) / rel
      remote_dest.parent.mkdir(parents=True, exist_ok=True)
      epath.Path(path).copy(remote_dest, overwrite=True)
      logging.info("Copied checkpoint to remote logdir: %s", remote_dest)

  def load(self, path, load_cfg=None, strict=True, map_location=None):
    infos = super().load(path, load_cfg, strict, map_location)
    if load_cfg is None or load_cfg.get("iteration"):
      env_state = (infos or {}).get("env_state") or {}
      # Older checkpoints lack `env_state["global_step"]`; the runner takes
      # `num_steps_per_env` env steps per learning iteration.
      self._vec_env.global_step = env_state.get(
          "global_step",
          self.current_learning_iteration * self.cfg["num_steps_per_env"],
      )
    return infos


def main(argv, device: str | int | None = None):
  del argv

  tactile_config = None
  if _TACTILE_CONFIG.value:
    with open(_TACTILE_CONFIG.value, encoding="utf-8") as config_file:
      tactile_config = json.load(config_file)
    if not isinstance(tactile_config, dict):
      raise ValueError("The policy configuration must be a JSON object.")
    mode = tactile_config.get("mode")
    sensor = tactile_config.get(
        "sensor", "blind" if mode == "blind" else "taxim"
    )
    if sensor == "native_tactile":
      sensor = "native"
    allowed = (
        {"mode", "sensor"}
        if mode == "blind"
        else {
            "mode",
            "sensor",
            "reconstruction_coef",
            "weights_path",
            "compile_encoder",
            "encoder_bfloat16",
            "encoder_channels_last",
        }
    )
    unknown = set(tactile_config) - allowed
    if unknown or tactile_config.get("mode") not in (
        "blind",
        "current",
        "history",
        "predictive",
    ):
      raise ValueError(f"Invalid tactile configuration: {tactile_config}")
    if sensor not in ("blind", "taxim", "native"):
      raise ValueError(f"Unknown tactile sensor: {sensor!r}")
    if (mode == "blind") != (sensor == "blind"):
      raise ValueError(
          "The blind policy requires sensor='blind' and vice versa."
      )
    if sensor == "native" and "weights_path" in tactile_config:
      raise ValueError("weights_path is only supported for Taxim")
    for key in ("compile_encoder", "encoder_bfloat16", "encoder_channels_last"):
      value = tactile_config.get(key, False)
      if not isinstance(value, bool):
        raise ValueError(f"{key} must be a boolean")
      if value and sensor != "taxim":
        raise ValueError(f"{key} is only supported for Taxim")
    aliases = {
        "FR3RobotiqPegInHoleTactile": "taxim",
        "FR3RobotiqPegInHoleNativeTactile": "native",
    }
    if (
        _ENV.value != "FR3RobotiqPegInHole"
        and aliases.get(_ENV.value) != sensor
    ):
      raise ValueError(f"Sensor {sensor!r} requires --env=FR3RobotiqPegInHole.")
    coefficient = float(tactile_config.get("reconstruction_coef", 1.0))
    if not math.isfinite(coefficient) or coefficient < 0:
      raise ValueError("reconstruction_coef must be non-negative.")

  xpu.configure_torch_backends()

  info = xpu.get_device_info(_DEVICE.value if device is None else device)
  device_str, rank, local_rank = info.device, info.rank, info.local_rank
  if device_str.startswith("cuda") and torch.cuda.is_available():
    torch.cuda.set_device(device_str)

  seed = _SEED.value + rank
  rng.seed(seed)

  if _WP_KERNEL_CACHE_DIR.value:
    wp.config.kernel_cache_dir = _WP_KERNEL_CACHE_DIR.value

  logging.info(
      "Training with: device=%s, seed=%d, local_rank=%d, rank=%d",
      device_str,
      seed,
      local_rank,
      rank,
  )

  entry = env_registry.get(_ENV.value)
  agent_cfg = copy.deepcopy(entry.runner_cfg)
  if rank == 0:
    logging.info(
        "Agent config:\n%s",
        json.dumps(dataclasses.asdict(agent_cfg), indent=2),
    )

  overrides = json.loads(_OVERRIDES.value) if _OVERRIDES.value else {}
  update_from_dotted_keys(agent_cfg, overrides)
  if (
      tactile_config is not None
      and sensor != "blind"
      and _ENV.value == "FR3RobotiqPegInHole"
      and "nworld" not in overrides
  ):
    agent_cfg.nworld = 2
  print(f"Effective nworld: {agent_cfg.nworld}")

  agent_cfg.seed = seed

  env_overrides = (
      json.loads(_ENV_OVERRIDES.value) if _ENV_OVERRIDES.value else {}
  )
  if tactile_config is not None:
    if "sensor" in env_overrides and env_overrides["sensor"] != sensor:
      raise ValueError("Sensor in env_overrides conflicts with tactile_config.")
    env_overrides["sensor"] = sensor

  env = entry.env_builder(
      nworld=agent_cfg.nworld,
      device=device_str,
      **env_overrides,
  )
  env = vecenv_wrapper.RslRlVecEnvWrapper(
      env,
      clip_actions=agent_cfg.clip_actions,
      cfg=agent_cfg.vecenv_wrapper_cfg,
  )

  if (
      tactile_config is not None
      and tactile_config["mode"] in ("history", "predictive")
      and not math.isclose(env._control_timestep, 0.02, abs_tol=1e-9)
  ):
    raise ValueError(
        "Tactile history requires the task's 50 Hz observation rate."
    )

  log_dir = _LOG_DIR.value
  remote_dest_dir = None

  if rank == 0:
    epath.Path(log_dir).mkdir(parents=True, exist_ok=True)
    if _REMOTE_LOG_DIR.value:
      remote_dest_dir = epath.Path(_REMOTE_LOG_DIR.value)
      remote_dest_dir.mkdir(parents=True, exist_ok=True)
      logging.info("Logging remotely to %s", remote_dest_dir)
    logging.info("Logging locally to %s", log_dir)

  if _TORCH_COMPILE_MODE.value is not None:
    agent_cfg.torch_compile_mode = _TORCH_COMPILE_MODE.value
  elif (
      not device_str.startswith("cuda")
      and "torch_compile_mode" not in overrides
  ):
    agent_cfg.torch_compile_mode = None

  runner_config = dataclasses.asdict(agent_cfg)
  if tactile_config is not None and tactile_config["mode"] != "blind":
    module = "mujoco_playground.tasks.manipulation.blind_precise_assembly.peg_in_hole.fr3_robotiq.tactile_models:"
    runner_config["actor"].update(
        class_name=module + "TactileActor",
        tactile_mode=tactile_config["mode"],
        weights_path=tactile_config.get("weights_path"),
        tactile_source="native_tactile" if sensor == "native" else sensor,
        **_tactile_encoder_settings(tactile_config, device_str),
    )
    runner_config["algorithm"].update(
        class_name=module + "TactilePPO",
        reconstruction_coef=tactile_config.get("reconstruction_coef", 1.0),
    )
    if agent_cfg.torch_compile_mode is not None:
      logging.warning("Disabling torch.compile for tactile policies.")
      runner_config["torch_compile_mode"] = None
  if tactile_config is not None and rank == 0:
    if tactile_config["mode"] != "blind":
      tactile_config = dict(tactile_config)
      for key in (
          "compile_encoder",
          "encoder_bfloat16",
          "encoder_channels_last",
      ):
        tactile_config[key] = runner_config["actor"][key]
    with open(
        os.path.join(log_dir, "tactile_config.json"), "w", encoding="utf-8"
    ) as config_file:
      json.dump(tactile_config, config_file, indent=2)

  runner = OnPolicyRunnerTB(
      env,
      runner_config,
      device=device_str,
      log_dir=log_dir,
      use_bfloat16=_USE_BFLOAT16.value,
      remote_log_dir=_REMOTE_LOG_DIR.value if rank == 0 else None,
  )

  if _COLLECTION_PROFILE_STEPS.value:
    from mujoco_playground.rl.rsl_rl import collection_profile  # pylint: disable=g-import-not-at-top

    collection_profile.install(
        runner,
        device_str,
        _COLLECTION_PROFILE_WARMUP_STEPS.value,
        _COLLECTION_PROFILE_STEPS.value,
    )

  if rank == 0:
    hparams_to_log = {
        "nworld": agent_cfg.nworld,
        "learn_iterations": agent_cfg.max_iterations,
    }
    for k, v in overrides.items():
      if not isinstance(v, (bool, str, float, int, type(None))):
        v = str(v)
      hparams_to_log[k.replace(".", "/")] = v
    runner._prepare_logging_writer()  # pylint: disable=protected-access
    if runner.writer is not None:
      runner.writer.write_hparams(  # pyrefly: ignore[missing-attribute]
          hparams_to_log
      )
      runner.writer.flush()
    logging.info("Logged hparams with %s in %s", runner.logger_type, log_dir)

  if _RESUME_PATH.value and epath.Path(_RESUME_PATH.value).exists():
    logging.info("Loading from checkpoint: %s", _RESUME_PATH.value)
    load_cfg = {
        "actor": True,
        # re-initialize the critic assuming the mdp changed and the old critic
        # is no longer valid.
        "critic": False,
        "optimizer": True,
        "iteration": True,
    }
    runner.load(
        str(_RESUME_PATH.value), load_cfg=load_cfg, map_location=device_str
    )

  runner.learn(
      num_learning_iterations=agent_cfg.max_iterations,
      init_at_random_ep_len=True,
  )
  if runner.writer is not None:
    runner.writer.flush()

  if rank == 0 and _REMOTE_LOG_DIR.value:
    if epath.Path(log_dir).exists():
      try:
        shutil.copytree(  # pyrefly: ignore[bad-specialization]
            log_dir, remote_dest_dir, dirs_exist_ok=True
        )  # pyrefly: ignore[bad-specialization]
        logging.info("Copied logs to %s", remote_dest_dir)
      except Exception as e:
        logging.exception(e)

  env.close()


if __name__ == "__main__":
  if multiproc is not None:
    multiproc.handle_main(main)
  else:
    app.run(main)
