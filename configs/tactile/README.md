# Tactile policies

Select one JSON file with `--tactile_config`. Use `blind.json` with the
`FR3RobotiqPegInHole` environment for the default proprioception-only policy.
The other files require `FR3RobotiqPegInHoleTactile`. The current policy uses the two
64×64 DIGIT observations and a shared ImageNet-1K ResNet-18; the encoder is
fine-tuned. It uses ImageNet normalization and fixed BatchNorm running
statistics so rollout and PPO replay use the same mapping. Both finger features
are concatenated with the existing proprioceptive actor inputs. The privileged
critic and contact auxiliary loss are unchanged.

* `blind.json`: default proprioception-only policy, with no tactile renderer.
* `current.json`: current pair of images only.
* `history.json`: current pair plus a temporal convolution compressing the
  previous 30 pairs of encoded images (0.6 seconds at 50 Hz).
* `predictive.json`: current pair plus all 30 previous pairs, uncompressed,
  passed to the policy MLP. A transformer predicts the next pair's embeddings
  from those tokens, the compressed proprioceptive history, and the actual
  sampled action. PPO adds the mean squared error weighted by
  `reconstruction_coef`. Next embeddings are detached, and episode-ending
  transitions are excluded because their returned observations are reset states.

History consists of detached embeddings cached during collection, zero-padded at
reset. PPO re-encodes the current image with gradients; older embeddings do not
backpropagate into the ResNet and can be up to 30 steps stale after an optimizer
update. The detached prediction target is computed during collection and held
fixed for the PPO update. These approximations avoid storing an image sequence
at every rollout step. The 0.6-second setting requires the default 50 Hz control
rate. Inference with a history policy must likewise maintain and reset the
`tactile_history` observation; the standard bare RSL-RL exported actor does not
provide this cache.

By default torchvision downloads its official ResNet18 ImageNet-1K V1 checkpoint
on first use. Set `"weights_path"` to a locally accessible copy of that checkpoint
in the JSON to work offline. The Docker compose setup persists the download cache.
Resolved JSON is copied to `tactile_config.json` in the run log directory.

To start the default no-tactile training from the workspace root:

```bash
docker compose -f compose.taxim.yaml run --rm -T -e MUJOCO_GL=osmesa playground \
  uv run --locked --extra rl --group dev python -m mujoco_playground.rl.rsl_rl.train \
  --env=FR3RobotiqPegInHole \
  --tactile_config=configs/tactile/blind.json \
  --overrides='{"nworld":2720,"max_iterations":500,"logger":"tensorboard","save_interval":25}' \
  --logdir=/workspace/results/blind-training
```

This uses the existing blind actor and default training settings. The JSON can
also be omitted for the same behavior. `/workspace/results` is mounted from
`experiments/taxim` on the host. Select a different log directory for each run.

Tactile example using a conservative smoke-test size:

```bash
docker compose -f compose.taxim.yaml run --rm -T -e MUJOCO_GL=osmesa playground \
  uv run --locked --extra rl --group dev python -m mujoco_playground.rl.rsl_rl.train \
  --env=FR3RobotiqPegInHoleTactile \
  --tactile_config=configs/tactile/history.json \
  --overrides='{"nworld":2,"num_steps_per_env":4,"max_iterations":2,"algorithm.num_mini_batches":2,"algorithm.num_learning_epochs":1}' \
  --env_overrides='{"raster_backend":"warp","taxim_batch_size":2,"taxim_render_resolution":[120,160]}' \
  --logdir=/tmp/tactile-training
```

Start with few worlds and measure memory before increasing the count. The rollout
stores two 64×64 images per step and, in history modes, 30 pairs of 512-float
embeddings per step; training the ResNet also needs activation memory. Existing
blind-policy world limits therefore do not establish a safe tactile-policy size.
The predictive policy additionally stores a next-token target and has a wider
policy MLP and transformer. Changing world count, rollout length, minibatch count,
resolution or precision can significantly change peak memory.
