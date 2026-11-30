# Profiling tactile collection

The optional synchronized profiler reports per-rank wall time for the action,
environment and transition stages, and nested timings for Taxim rendering,
ResNet encoding and rollout-storage insertion. It uses CUDA synchronization,
which changes scheduling and adds overhead: use it to locate costs, then
measure normal training without profiling for throughput. Nested timings are
included in their parent stage and must not be summed with them. Averages can
include extra Taxim render calls for world resets; inspect `calls`.

Enable it with `--collection_profile_warmup_steps=2` and
`--collection_profile_steps=4` on the training command. Each worker prints one
`COLLECTION_PROFILE` JSON line with its rank, device, local world count, mean
milliseconds per profiled step and call counts. `encoder_action` is part of
`action`; `encoder_process` and `rollout_storage` are parts of
`process_transition`; `taxim_render` is part of `environment`. The remaining
part of a parent stage includes other work and synchronization overhead. If
there are fewer rollout steps than warmup plus profile steps, no report is
printed. For CUDA, synchronization includes preceding outstanding work, so
nested breakdowns are diagnostic rather than precise exclusive GPU times.

For the cluster launcher discussed on 29 November 2026, after transferring these
code changes into its Apptainer image, a small diagnostic command is:

```bash
export GPUS_PER_NODE=2
srun --ntasks=1 ./train-rsl-rl-egl.sh \
  --env=FR3RobotiqPegInHoleTactile \
  --tactile_config=configs/tactile/predictive.json \
  --overrides='{"nworld":1024,"num_steps_per_env":8,"max_iterations":2,"algorithm.num_mini_batches":4,"algorithm.num_learning_epochs":1,"save_interval":100}' \
  --env_overrides='{"raster_backend":"warp","taxim_batch_size":8,"taxim_render_resolution":[120,160]}' \
  --collection_profile_warmup_steps=2 --collection_profile_steps=4
```

This is 1,024 worlds **per GPU**, 2,048 total with two workers. The shorter
rollout and single PPO epoch are for diagnostics and do not reproduce the
original training workload. Repeat with only `taxim_batch_size` changed from 8
to 64, if GPU memory permits, and compare matching rank timings and contact
behavior; larger rendering chunks may use more VRAM. Then repeat without the
profiling flags to obtain actual collection and iteration times. Wait for the
reported `Collection time` and `Learning time`, and compare multiple warmed-up
iterations. The reference 120×160 benchmark used 1,024 worlds, four steps, chunk
size 64 and a state-only actor; it did not run an image encoder.
