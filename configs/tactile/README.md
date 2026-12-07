# Tactile policies

## Native tactile array inspection

The native sensor configuration uses the inspection gripper in the sibling
`mujoco-taxim` checkout. It exposes four float32 observation groups, in mesh
vertex order, for the 16-by-22 taxel grid:

- `native_tactile_left` and `native_tactile_right`: shape `(nworld, 352)`.
  Depth in metres is divided by `tactile_reference_depth_m`, which defaults to
  `0.001` (1 mm). Thus 1 mm maps to 1.0. Values are not
  clipped, so depths exceeding the reference yield values above 1.
- `native_tactile_left_sliding` and `native_tactile_right_sliding`: shape
  `(nworld, 2, 352)`. MuJoCo's two non-negative tangential speed magnitudes
  are divided by `tactile_reference_speed_mps`, default `0.01` m/s (1 cm/s).
  Values are not clipped.

These are depth and sliding speeds, not forces or Taxim images. The underlying
MuJoCo sensor has 1,056 values per finger in three contiguous taxel blocks.
The environment exposes all three blocks without rearranging vertices.

The 0.01 m/s speed reference is provisional: three 250-step single-world
trials with untrained joint-target perturbations reached up to 0.059 m/s;
the largest trial's 99th percentile was 0.0057 m/s. This is not a bound for
trained or more aggressive motions; readings above 1 are retained. The full probe and results are in the
workspace's `experiments/taxim/native_slip_probe.py` and
`experiments/taxim/NATIVE_SLIP_RESULTS.md`.

Inspect a reset and two zero-action steps from the Playground repository:

```bash
uv run --locked --extra rl --group dev python -m \
  mujoco_playground.tasks.manipulation.blind_precise_assembly.peg_in_hole.fr3_robotiq.inspect_native_tactile \
  --nworld=2 --steps=2 --show_values
```

For different scales, add `--reference_depth_m=0.002 --reference_speed_mps=0.05`
to the inspector. In a training command, use
`--env_overrides='{"tactile_reference_depth_m":0.002,"tactile_reference_speed_mps":0.05}'`.

Run with the same Docker environment as below if needed. Zero values indicate
no detected penetration at those taxels. These groups are available from the RL
environment. A training run without `--tactile_config` still trains the
state-only policy. The
sensor is refreshed at the returned post-step pose. Its full forward pass and
mesh distance-field initialization have not been benchmarked at scale. This
environment uses the inspection asset's geometry and contact settings; it does
not load Taxim.

Select `configs/tactile/native_tactile/current.json`, `history.json`, or
`predictive.json` for the native sensor actor. A shared 3-layer CNN encodes
each sensor's normalized depth and two speed channels on the 16-by-22 grid
into 64 features. The resulting 128-value token is handled by the same
current/history/predictive pipeline as Taxim. The history is 30 tokens, and
predictive mode adds a detached next-token reconstruction objective.

Example (run from the Playground repository):

```bash
uv run --locked --extra rl --group dev python -m mujoco_playground.rl.rsl_rl.train \
  --env=FR3RobotiqPegInHole \
  --tactile_config=configs/tactile/native_tactile/current.json \
  --overrides='{"nworld":2,"num_steps_per_env":4,"max_iterations":2,"algorithm.num_mini_batches":1,"algorithm.num_learning_epochs":1}' \
  --logdir=/tmp/native-tactile-training
```

## Image policies

Select one JSON file with `--tactile_config` and use the
`FR3RobotiqPegInHole` environment for all three sensor setups. The JSON's
`sensor` field selects `blind`, `taxim`, or `native`; its `mode` selects the
policy. Use `blind.json` for the proprioception-only policy, or the files in
`taxim/` and `native_tactile/` for the respective sensors. The original
environment names and top-level Taxim JSON paths remain usable. The current policy uses the two
64×64 DIGIT observations and a shared ImageNet-1K ResNet-18; the encoder is
fine-tuned. It uses ImageNet normalization and fixed BatchNorm running
statistics so rollout and PPO replay use the same mapping. Both finger features
are concatenated with the existing proprioceptive actor inputs. The privileged
critic and contact auxiliary loss are unchanged.

When a tactile JSON is selected, the unified environment defaults to two
worlds; set `nworld` in `--overrides` to increase it. Without a tactile JSON,
the unified environment uses the blind policy.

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

On CUDA, Taxim uses `torch.compile` for the ResNet and BF16 autocast for its
forward pass during both rollout and PPO replay when the GPU supports BF16.
Features are returned to float32, and encoder parameters and optimizer state
remain float32. On CPU the defaults are eager FP32. Set `"compile_encoder":
false` or `"encoder_bfloat16": false` in the Taxim JSON to disable either
optimization. `"encoder_channels_last": true` is another opt-in setting.
The first rollout and PPO update compile separate graphs; different batch
shapes may trigger further compilation. Floating-point results may differ,
so validate training on the target GPU. The separate `--use_bfloat16` option
autocasts the entire PPO update only; it changes replay precision outside the
encoder and does not provide the same rollout/replay precision matching.
See [WANDB_SYNC.md](../../WANDB_SYNC.md) for W&B logging and offline syncing.

To start the default no-tactile training from the workspace root:

```bash
docker compose -f compose.taxim.yaml run --rm -T -e MUJOCO_GL=osmesa playground \
  uv run --locked --extra rl --group dev python -m mujoco_playground.rl.rsl_rl.train \
  --env=FR3RobotiqPegInHole \
  --tactile_config=configs/tactile/blind.json \
  --overrides='{"nworld":2720,"max_iterations":500,"save_interval":25}' \
  --logdir=/workspace/results/blind-training
```

This uses the existing blind actor and default training settings. The JSON can
also be omitted for the same behavior. `/workspace/results` is mounted from
`experiments/taxim` on the host. Select a different log directory for each run.

Tactile example using a conservative smoke-test size:

```bash
docker compose -f compose.taxim.yaml run --rm -T -e MUJOCO_GL=osmesa playground \
  uv run --locked --extra rl --group dev python -m mujoco_playground.rl.rsl_rl.train \
  --env=FR3RobotiqPegInHole \
  --tactile_config=configs/tactile/taxim/history.json \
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
