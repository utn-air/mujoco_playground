# Blind precise assembly tasks

`peg_in_hole/` contains the existing peg task, including its peg-specific
site labels, procedural geometry, reset logic and FR3/Robotiq configuration.

`gear_meshing/process_mjcf.py` samples gear asset parameters and calls the
local `mjfit.gear_fixture` generator. Its RNG is supplied by the caller, and the XML
cache key includes every sampled parameter. For example:

```bash
uv run --locked --extra rl --group dev python -m \
  mujoco_playground.tasks.manipulation.blind_precise_assembly.gear_meshing.process_mjcf \
  --gear_output_dir=/tmp/gear_assets --gear_seed=42 --gear_count=16 --gear_anchors=2
```

Omitting `--gear_anchors` samples either one or two anchors. The sampler uses
the paper's Table 1 study ranges for geometry, backlash, clearance, mass,
fixture friction and contact time, and anchor friction and hinge parameters.
It fixes the boss protrusion at 18 mm and leaves the anchors unactuated. Mass
is sampled independently rather than derived from geometry. Infeasible
backlash and tooth combinations are redrawn, so their distribution is
conditional. The specified backlash is nominal: the actual contact gap can
differ due to the polygonal flanks. These assets do not yet constitute a gear
task or implement its randomized episode starts.

`gear_meshing.task.fr3_robotiq_gear_meshing_env` builds a single-world FR3
initialization environment from a sampled fixture. It reuses the peg grasp
calibration and fixture pose ranges, places the gear above its shaft, and
randomizes the anchor angles and grasp. The grasp-height reference is 14 mm
below the Robotiq pinch site; that mapping should be checked against the
paper's grasp frame before training. The initialization includes an extra
2.5 mm above the shaft to keep the gear uninserted under pad translation.
Actions are 0.04-radian increments from measured arm positions. This initial
environment does not yet implement gear-specific rewards, success criteria,
multi-world asset randomization, or registration with the RL training runner.

To inspect this environment with zero actions in a local browser:

```bash
uv run --locked --extra rl --group dev python -m \
  mujoco_playground.rl.rsl_rl.play --env=FR3RobotiqGearMeshing \
  --zero_actions --device=cpu --env_overrides='{"episode_length_secs": 0.5}'
```

The viewer resets automatically at the episode boundary. You can also change the default `cfg.episode_length_secs` in
`gear_meshing/task.py`. Initialization includes grasp calibration and can take
several seconds. This viewer does not load an RSL-RL policy or checkpoint.

Shared components live alongside the task:

- `tactile.py`: DIGIT gripper setup, Taxim and native tactile devices, and
  observation preparation. The Taxim device currently expects a body named
  `peg` with one geom; a gear task will need an appropriate object interface.
- `mjfit_helpers.py`: parameter sampling and quantization helpers.
- `world_assets.py`: multi-world asset devices and inline mesh helpers.

The peg task's `sites.py` contains its site discovery and geometric labels;
its opening and height logic is peg-specific. Gear site placement and labels
will need their own geometry rules.

RL environment IDs remain unchanged. Python imports and saved configuration
strings referring to the former `tasks.manipulation.peg_in_hole` package must
be updated to `tasks.manipulation.blind_precise_assembly.peg_in_hole`.
