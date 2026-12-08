"""Visualize a scripted gear insertion and its geometric contact labels.

This is a kinematic inspection, not a physics rollout or trained policy. The
robot follows an IK path and the free gear is rigidly carried by the gripper.
"""

import contextlib
import time

from absl import app
from absl import flags
import mujoco
import mujoco.viewer
from mujoco_playground.robots.fr3_robotiq.sim import constant
from mujoco_playground.tasks.manipulation.blind_precise_assembly.gear_meshing import mdp
from mujoco_playground.tasks.manipulation.blind_precise_assembly.gear_meshing import process_mjcf
from mujoco_playground.tasks.manipulation.blind_precise_assembly.gear_meshing import task
from mujoco_playground.tasks.manipulation.blind_precise_assembly.peg_in_hole import reset
import numpy as np
from reaf.simulation.torch import flat_scene
import torch

_HEADLESS = flags.DEFINE_bool(
    'headless', False, 'Run the sequence without a viewer or delays.'
)
_SEED = flags.DEFINE_integer(
    'seed', 2, 'Seed for the initial robot and fixture pose.'
)
_FRAMES = flags.DEFINE_integer('frames', 35, 'Frames per movement segment.')
_PERIOD = flags.DEFINE_float('period', 0.08, 'Seconds per visualized frame.')

# RGBA: free, contact, inside bore / in mesh. Bore reference sites stay purple.
_COLORS = np.asarray([[0.55, 0.55, 0.55, 0.8], [1, 0.72, 0, 1], [0, 1, 0.2, 1]])
_LABEL_NAMES = ('free', 'contact', 'inside/mesh')


def _ids(model, prefix):
  return np.array([model.site(f'{prefix}_{i:02d}').id for i in range(64)])


def _report(stage, result):
  print(f'\n{stage}', flush=True)
  for name, labels in (
      ('shaft', result['inspect/shaft_labels'][0]),
      ('free gear', result['inspect/free_labels'][0]),
      ('anchor A', result['inspect/anchor_labels'][0, 0]),
      ('anchor C', result['inspect/anchor_labels'][0, 1]),
  ):
    values = labels.cpu().numpy()
    details = ' '.join(
        f'{label}={np.flatnonzero(values == value).tolist()}'
        for value, label in zip((-1, 0, 1), _LABEL_NAMES, strict=True)
    )
    print(f'  {name}: {details}', flush=True)
  print(
      '  first events: '
      + ' '.join(
          f'{name}={int(result[f"inspect/{name}_event"][0].item())}'
          for name in ('catch', 'mesh', 'success')
      ),
      flush=True,
  )


def main(_):
  if _FRAMES.value < 2 or _PERIOD.value < 0:
    raise app.UsageError(
        '--frames must be at least 2 and --period nonnegative.'
    )
  torch.manual_seed(_SEED.value)
  # The generator defaults are a known meshing, three-gear fixture.
  params = process_mjcf.sample_mjfit_parameters(
      np.random.default_rng(_SEED.value), anchors=2
  )
  params.update(
      teeth=[16, 20, 24],
      module=0.00275,
      pressure_angle=22.5,
      tooth_width=0.46,
      face_width=0.0115,
      backlash=[0.0005, 0.0005],
      bore_clearance=0.000875,
      shaft_radius=0.005,
      shaft_stickout=0.0065,
  )
  cfg = task.fr3_robotiq_gear_meshing_env(seed=_SEED.value, parameters=params)
  cfg.sim.impl = 'cpp'
  cfg.sim.xpu_device = 'cpu'
  env = flat_scene.build_env(cfg)
  try:
    env.reset()
    sim = env.device_layer.sim
    model, data = sim.mj_model, sim.mj_data
    # The fixture's generated phases mesh at zero hinge angles.
    for name in ('gear_a_hinge', 'gear_c_hinge'):
      data.joint(name).qpos[0] = 0
    mujoco.mj_forward(model, data)
    producer = mdp.GearStateProducer(
        name='inspect',
        anchor_count=2,
        module=params['module'],
        outlines=process_mjcf.tooth_outlines(cfg.base_scene, 2),
    )
    device = mdp.GearGeometryDevice(name='gear_geometry', anchor_count=2)
    device.initialize(sim)
    site_ids = {
        'shaft': _ids(model, 'shaft_rim'),
        'free': _ids(model, 'gear_b_tooth_tip'),
        'a': _ids(model, 'gear_a_tooth_tip'),
        'c': _ids(model, 'gear_c_tooth_tip'),
    }
    bore_ids = _ids(model, 'gear_b_bore')
    for ids in (*site_ids.values(), bore_ids):
      model.site_size[ids, 0] = 0.0005
    model.site_rgba[bore_ids] = [0.8, 0.2, 1, 1]
    ee = data.site(constant.EE_SITE)
    ee_start = ee.xpos.copy()
    ee_rotation = ee.xmat.reshape(3, 3).copy()
    gear_start = data.body('peg').xpos.copy()
    fixture_rotation = data.body('plate').xmat.reshape(3, 3).copy()
    fixture_quat = data.body('plate').xquat.copy()
    shaft_base = data.body('gear_b_shaft_body').xpos.copy()
    relative = fixture_rotation.T @ (gear_start - shaft_base)
    aligned = shaft_base + fixture_rotation @ np.array([0, 0, relative[2]])
    seated = shaft_base + fixture_rotation @ np.array(
        [0, 0, params['face_width'] / 2]
    )
    gear_qpos = int(model.joint('peg_joint').qposadr[0])

    def set_pose(gear_target):
      target_ee = ee_start + gear_target - gear_start
      reset._solve_gripper_pose(model, data, target_ee, ee_rotation)
      if np.linalg.norm(data.site(constant.EE_SITE).xpos - target_ee) > 0.001:
        raise RuntimeError(
            'Robot IK could not follow the scripted path within 1 mm.'
        )
      data.qpos[gear_qpos : gear_qpos + 3] = gear_target
      data.qpos[gear_qpos + 3 : gear_qpos + 7] = fixture_quat
      mujoco.mj_forward(model, data)
      features = device.get_measurements(sim)
      producer.on_step(features)
      result = producer.produce_features(features)
      labels = {
          'shaft': result['inspect/shaft_labels'][0],
          'free': result['inspect/free_labels'][0],
          'a': result['inspect/anchor_labels'][0, 0],
          'c': result['inspect/anchor_labels'][0, 1],
      }
      for key, values in labels.items():
        model.site_rgba[site_ids[key]] = _COLORS[
            values.cpu().numpy().astype(int) + 1
        ]
      return result

    print(
        'Kinematic inspection: gray=free, yellow=contact, green=inside/mesh,'
        ' purple=bore.\nThe shaft, free-gear tips and both anchor tips are'
        ' colored by their labels.',
        flush=True,
    )
    viewer_context = (
        contextlib.nullcontext(None)
        if _HEADLESS.value
        else mujoco.viewer.launch_passive(model, data)
    )
    with viewer_context as viewer:
      if viewer is not None:
        viewer.opt.sitegroup[0] = 1
        viewer.cam.lookat[:] = shaft_base
        viewer.cam.distance = 0.45
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -30
      result = set_pose(gear_start)
      _report('Start (uninserted)', result)
      saw = {name: False for name in ('catch', 'mesh', 'success')}
      reported_contact = False
      for stage, start, end in (
          ('Aligned above shaft', gear_start, aligned),
          ('Seated', aligned, seated),
      ):
        for index, fraction in enumerate(
            np.linspace(0, 1, _FRAMES.value)[1:], 1
        ):
          result = set_pose(start + fraction * (end - start))
          if not reported_contact and any(
              bool((result[f'inspect/{key}'] == 0).any())
              for key in ('shaft_labels', 'free_labels', 'anchor_labels')
          ):
            reported_contact = True
            _report(f'First contact label (frame {index})', result)
          for name in saw:
            if result[f'inspect/{name}_event'][0] and not saw[name]:
              saw[name] = True
              _report(f'First {name} (frame {index})', result)
          if viewer is not None:
            if not viewer.is_running():
              return
            viewer.sync()
            time.sleep(_PERIOD.value)
        _report(stage, result)
      print(f'Observed events: {saw}', flush=True)
      if not all(saw.values()):
        raise RuntimeError(
            'The scripted insertion did not trigger all expected events.'
        )
      if viewer is not None:
        print('Sequence complete. Close the viewer to exit.', flush=True)
        while viewer.is_running():
          viewer.sync()
          time.sleep(0.1)
  finally:
    env.close()


if __name__ == '__main__':
  app.run(main)
