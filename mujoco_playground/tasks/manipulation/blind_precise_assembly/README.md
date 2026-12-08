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

Generated gear assets include 64 cyan sites around the top rim of the free
gear's shaft, 64 purple sites around the upper bore opening, and 64 tooth-tip
sites per gear: red on the upper edge of anchor A, yellow on the lower edge of
free gear B, and green on the upper edge of anchor C. Counts are distributed as
evenly as possible across teeth. A two-gear fixture has 256 sites in total; a
three-gear fixture has 320. To generate a three-gear inspection file:

```bash
uv run --locked --extra rl --group dev python -m \
  mujoco_playground.tasks.manipulation.blind_precise_assembly.gear_meshing.process_mjcf \
  --gear_seed=42 --gear_anchors=2 --gear_output_xml=gear_sites.xml \
  --gear_inspection_lift=0.04 --gear_inspection_x=0.08
uv run --locked --extra rl --group dev python -m mujoco.viewer --mjcf=gear_sites.xml
```

The inspection offsets separate the free gear to expose the shaft sites and
disable gravity for that inspection file. Do not treat it as an episode start.
To add sites to an existing fixture, specify `--gear_input_xml` and a new
`--gear_output_xml`. Omit the offsets for ordinary simulated assets.

`gear_meshing.task.fr3_robotiq_gear_meshing_env` builds batched FR3
environments from a sampled fixture shared across the batch. It reuses the peg grasp
calibration and fixture pose ranges, places the gear above its shaft, and
randomizes the anchor angles and grasp. The grasp-height reference is 14 mm
below the Robotiq pinch site; that mapping should be checked against the
paper's grasp frame before training. The initialization includes an extra
2.5 mm above the shaft to keep the gear uninserted under pad translation.
The shared assembly actor produces 0.04-radian increments from measured arm positions. One-shot catch,
all-anchor mesh, and success rewards use geometric labels; success additionally
requires the shaft rim inside the bore and the gear bottom within 1 mm of the
shaft base. Shaft and tooth labels use peg's `[free, contact, inside/in mesh]`
one-hot format in critic observations. Tooth labels use the opposing gear
outline to identify the tooth region and spaces between teeth; the nearest
opposing tip supplies the reference height. This is a geometric approximation,
not a MuJoCo collision-contact check. Shaft points
must also be above the gear bottom to count as inside, preventing false catches
when the gear hovers above the shaft. Geometry is sampled once per batch;
per-world gear geometry randomization is not yet implemented. The blind actor
receives the same 1,023 inputs as peg insertion. The critic receives 384
shaft and free-gear contact labels, six relative-pose values and 33 actor-state
values (423 total); the auxiliary decoder predicts the 384 labels.

The robot and common actor/PPO live in `fr3_robotiq/`. Gear meshing is
registered as `FR3RobotiqGearMeshing` with the RSL-RL trainer.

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
its opening and height logic is peg-specific.

RL environment IDs remain unchanged. Python imports and saved configuration
strings referring to the former `tasks.manipulation.peg_in_hole` package must
be updated to `tasks.manipulation.blind_precise_assembly.peg_in_hole`.

To inspect the geometric labels during a deterministic scripted insertion,
run the following from the `mujoco_playground` directory in a desktop session:

```bash
uv run --locked --extra rl --group dev python -m \
  mujoco_playground.tasks.manipulation.blind_precise_assembly.gear_meshing.inspect_labels
```

This is a kinematic visualization, not a physics rollout: inverse kinematics
moves the robot, the gear is carried along the scripted path, and the anchor
angles are set to their generated meshing phases. The terminal prints the site
indices for each label at the start, alignment, first events, and seating.
Sites are gray for free, yellow for contact, green for inside/in mesh, and
purple for the bore reference. Use `--frames=70 --period=0.1` to slow the
movement, or `--headless` to check the sequence without a window. The viewer
remains open at the final pose; close it to exit.

Run the focused gear tests and peg-label regression tests with:

```bash
OMP_NUM_THREADS=1 MUJOCO_GL=osmesa uv run --locked --extra rl --group dev pytest \
  mujoco_playground/tasks/manipulation/blind_precise_assembly/gear_meshing/mdp_test.py \
  mujoco_playground/tasks/manipulation/blind_precise_assembly/gear_meshing/process_mjcf_test.py \
  mujoco_playground/tasks/manipulation/blind_precise_assembly/gear_meshing/task_test.py \
  mujoco_playground/tasks/manipulation/blind_precise_assembly/peg_in_hole/mdp_test.py -v
```
