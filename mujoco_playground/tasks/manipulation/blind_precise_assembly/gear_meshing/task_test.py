"""Gear initialization and half-second hold rollout."""

import mujoco
from mujoco_playground.robots.fr3_robotiq.sim import constant
from mujoco_playground.tasks.manipulation.blind_precise_assembly.gear_meshing import task
import numpy as np
import pytest
from reaf.simulation.torch import flat_scene
import torch


def test_reset_and_half_second_hold():
  torch.manual_seed(12)
  cfg = task.fr3_robotiq_gear_meshing_env(seed=2)
  cfg.sim.impl = "cpp"
  cfg.sim.xpu_device = "cpu"
  env = flat_scene.build_env(cfg)
  try:
    initial_timestep = env.reset()
    critic_labels = initial_timestep.observation["critic"][:, :384].reshape(
        1, -1, 3
    )
    torch.testing.assert_close(
        critic_labels.sum(dim=-1), torch.ones_like(critic_labels[..., 0])
    )
    assert initial_timestep.observation["policy"].shape == (1, 1023)
    assert initial_timestep.observation["critic"].shape == (1, 423)
    assert critic_labels.shape == (1, 128, 3)
    assert (critic_labels[:, :64, 0] == 1).all()
    sim = env.device_layer.sim
    model, data = sim.mj_model, sim.mj_data
    assert model.site("gear_b_tooth_tip_00").bodyid[0] == model.body("peg").id
    assert model.site("peg_0").group[0] == 5
    assert (
        model.site("shaft_rim_00").bodyid[0]
        == model.body("gear_b_shaft_body").id
    )
    initial_pos = data.body("peg").xpos.copy()
    plate_id = model.body("plate").id
    plate_rot = data.body(plate_id).xmat.reshape(3, 3)
    sites = np.array([data.site(f"peg_{i}").xpos for i in range(64)])
    lowest = np.min((sites - data.body(plate_id).xpos) @ plate_rot, axis=0)[2]
    shaft_top = model.site("plate_edge_0_0").pos[2] + 0.005
    assert lowest >= shaft_top - 1e-5
    for name in ("gear_a_hinge", "gear_c_hinge"):
      joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
      if joint >= 0:
        assert 0 <= data.qpos[model.jnt_qposadr[joint]] <= np.deg2rad(20)
    for name in constant.ARM_ACTUATORS:
      actuator = model.actuator(f"robot/{name}")
      assert actuator.gainprm[0] == pytest.approx(40)
      assert actuator.biasprm[2] == pytest.approx(-20)
    processor = task.peg_robot._ArmTargetProcessor()
    actions = torch.full((1, 7), 0.5)
    command = processor.process_commands({"actions": actions})["robot/ctrl"]
    torch.testing.assert_close(command[:, :7], actions)
    # In a closed grasp, slight pad/boss overlap is expected; deep contact
    # anywhere or a contact between a pad and the gear disc indicates clipping.
    for contact in data.contact[: data.ncon]:
      names = (model.geom(contact.geom1).name, model.geom(contact.geom2).name)
      assert contact.dist > -0.002
      assert not (
          any("robotiq/" in (n or "") for n in names)
          and any("gear_b_disc_" in (n or "") for n in names)
          and contact.dist < -0.0005
      )
    for _ in range(25):
      qpos = sim.data.qpos[
          :, [int(model.joint(name).qposadr[0]) for name in constant.JOINTS[:7]]
      ].clone()
      env.step({"actions": qpos})
      assert np.isfinite(data.qpos).all()
      assert np.max(np.abs(data.qvel)) < 10
    assert np.linalg.norm(data.body("peg").xpos - initial_pos) < 0.01
    assert all(w.number == 0 for w in data.warning)
  finally:
    env.close()


def test_invalid_world_count():
  with pytest.raises(ValueError, match="nworld"):
    task.fr3_robotiq_gear_meshing_env(nworld=0)
