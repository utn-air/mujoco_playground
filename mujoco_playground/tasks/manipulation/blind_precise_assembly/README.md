# Blind precise assembly tasks

`peg_in_hole/` contains the existing peg task, including its peg-specific
site labels, procedural geometry, reset logic and FR3/Robotiq configuration.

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
