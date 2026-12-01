"""Tests for the opt-in W&B scalar writer."""

from types import SimpleNamespace
from unittest import mock

from mujoco_playground._src.rl.rsl_rl import rsl_config
from mujoco_playground.rl.rsl_rl import train
from mujoco_playground.rl.rsl_rl import wandb_writer


def test_offline_writer_logs_scalars_without_uploading_checkpoints(tmp_path):
  with mock.patch("wandb.init") as init:
    writer = wandb_writer.WandbWriter(str(tmp_path), "test-project", True)
    assert init.call_args.kwargs["mode"] == "offline"
    assert init.call_args.kwargs["dir"] == str(tmp_path)
    writer.write_hparams({"nworld": 2})
    writer.add_scalar("Loss/value", 1.5, 3)
    writer.save_model("checkpoint.pt", 3)
    writer.save_file("source.diff")
    writer.flush()
    writer.stop()
  run = init.return_value
  run.config.update.assert_called_once_with(
      {"nworld": 2}, allow_val_change=True
  )
  run.log.assert_called_once_with({"Loss/value": 1.5}, step=3)
  run.finish.assert_called_once()
  run.save.assert_not_called()


def test_nonzero_rank_does_not_start_wandb(tmp_path):
  runner = object.__new__(train.OnPolicyRunnerTB)
  runner.cfg = {"logger": "wandb"}
  runner.writer = None
  runner.logger = SimpleNamespace(log_dir=str(tmp_path), disable_logs=True)
  with mock.patch.object(wandb_writer, "WandbWriter") as writer:
    runner._prepare_logging_writer()
  writer.assert_not_called()
  assert runner.writer is None


def test_default_logger_uses_online_wandb(tmp_path):
  assert rsl_config.RslRlBaseRunnerCfg().logger == "wandb"
  with mock.patch("wandb.init") as init:
    writer = wandb_writer.WandbWriter(str(tmp_path), "test-project", False)
    assert init.call_args.kwargs["mode"] is None
    writer.stop()
