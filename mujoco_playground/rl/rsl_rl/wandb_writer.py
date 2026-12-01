"""W&B scalar logging for RSL-RL."""

import os

from rsl_rl.utils.log_writer import LogWriter


class WandbWriter(LogWriter):
  """Log metrics without automatically uploading checkpoints or code."""

  def __init__(self, log_dir: str, project: str, offline: bool):
    import wandb  # pylint: disable=g-import-not-at-top

    self.run = wandb.init(
        project=project,
        name=os.path.basename(os.path.normpath(log_dir)),
        dir=os.path.abspath(log_dir),
        mode="offline" if offline else None,
        settings=wandb.Settings(
            disable_git=True, disable_code=True, console="off"
        ),
    )

  def add_scalar(self, tag: str, scalar_value: float, global_step: int) -> None:
    self.run.log({tag: float(scalar_value)}, step=global_step)

  def write_hparams(self, hparams: dict) -> None:
    self.run.config.update(hparams, allow_val_change=True)

  def flush(self) -> None:
    pass

  def stop(self) -> None:
    self.run.finish()
