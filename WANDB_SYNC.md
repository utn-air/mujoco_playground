# Weights & Biases logging

W&B is the default logger and logs online by default. It is included in the RL
extra; the default project is `mujoco-playground`, configurable with
`--wandb_project`. Authenticate with `wandb login` and select a team with
`WANDB_ENTITY` if needed. TensorBoard remains available via
`--overrides='{"logger":"tensorboard"}'`.

For a compute node without network access, add `--wandb_offline`:

```bash
uv run --locked --extra rl --group dev python -m mujoco_playground.rl.rsl_rl.train \
  --env=FR3RobotiqPegInHoleTactile \
  --tactile_config=configs/tactile/taxim/current.json \
  --wandb_project=my-project --wandb_offline \
  --logdir=/shared/results/my-run
```

Use a unique, persistent `--logdir` for each run. Rank 0 writes the offline
run to `my-run/wandb/offline-run-*`; training metrics, selected hyperparameters
and W&B run metadata are stored there. Checkpoints remain under `my-run` and
are not automatically uploaded to W&B. Source code and console capture are
disabled for this writer. If the compute node uses local scratch, copy the
entire log directory to the login node or shared storage before deleting it.
`--remote_logdir` also copies the log directory after a normal training exit.

On a networked login node, install the same W&B client, authenticate, then
sync the completed run directory (this command uploads it):

```bash
wandb login
wandb sync --no-sync-tensorboard /shared/results/my-run/wandb/offline-run-<timestamp>-<id>
```

When using the project's environment, replace `wandb` with
`uv run --locked --extra rl --group dev wandb`. Use `--entity TEAM` on the
sync command if the run should go to a particular team. Sync each run directory
separately. A resume of training creates a new W&B run; the checkpoint can still
be resumed with `--resume_path`.
