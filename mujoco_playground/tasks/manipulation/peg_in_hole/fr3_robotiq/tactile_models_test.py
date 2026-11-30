"""Tests for tactile policy replay and predictive loss."""

from unittest import mock

from mujoco_playground.tasks.manipulation.peg_in_hole.fr3_robotiq import tactile_models
import pytest
from tensordict import TensorDict
import torch
from torchvision.models import resnet18


def observations(n=2):
  return TensorDict(
      {
          "policy": torch.randn(n, 33 * 31),
          "tactile_left": torch.rand(n, 3, 64, 64),
          "tactile_right": torch.rand(n, 3, 64, 64),
          "tactile_history": torch.randn(n, 30, 1024),
      },
      batch_size=[n],
  )


@pytest.mark.parametrize("mode", ["current", "history", "predictive"])
def test_actor_gradients_and_consistent_replay(mode):
  torch.set_num_threads(2)
  obs = observations()
  with mock.patch.object(
      tactile_models, "resnet18", side_effect=lambda **_: resnet18(weights=None)
  ):
    actor = tactile_models.TactileActor(
        obs,
        {"actor": ["policy"]},
        "actor",
        7,
        tactile_mode=mode,
        distribution_cfg={
            "class_name": "GaussianDistribution",
            "init_std": 0.5,
        },
    )
  actor.train()
  assert not actor.encoder.bn1.training
  output = actor(obs)
  assert output.shape == (2, 7)
  assert torch.allclose(output, actor(obs))
  output.square().mean().backward()
  assert actor.encoder.conv1.weight.grad is not None
  assert actor.encoder.conv1.weight.grad.abs().sum() > 0


def test_prediction_mask_and_target_detached():
  torch.set_num_threads(2)
  obs = observations()
  with mock.patch.object(
      tactile_models, "resnet18", side_effect=lambda **_: resnet18(weights=None)
  ):
    actor = tactile_models.TactileActor(
        obs,
        {"actor": ["policy"]},
        "actor",
        7,
        tactile_mode="predictive",
        distribution_cfg={
            "class_name": "GaussianDistribution",
            "init_std": 0.5,
        },
    )
  actor.train()
  actor(obs)
  target = torch.randn(2, 1024, requires_grad=True)
  obs["tactile_next_token"] = target
  obs["tactile_next_valid"] = torch.tensor([[1.0], [0.0]])
  ppo = object.__new__(tactile_models.TactilePPO)
  ppo._raw_actor = actor
  ppo.reconstruction_coef = 1.0
  batch = type(
      "Batch", (), {"observations": obs, "actions": torch.randn(2, 7)}
  )()
  loss, _ = ppo.additional_loss(batch)
  loss.backward()
  assert target.grad is None
  assert actor.predict_output.weight.grad.abs().sum() > 0
  assert actor.encoder.conv1.weight.grad.abs().sum() > 0
  obs["tactile_next_valid"].zero_()
  zero, _ = ppo.additional_loss(batch)
  assert zero.item() == 0


def test_cache_and_targets_respect_world_resets():
  ppo = object.__new__(tactile_models.TactilePPO)
  ppo.device = "cpu"
  ppo._history = None
  ppo._raw_actor = mock.Mock(tactile_mode="predictive", token_dim=1024)
  ppo._raw_actor._last_token = torch.stack(
      (torch.ones(1024), torch.full((1024,), 2.0))
  )
  ppo._raw_actor.encode_tactile.return_value = torch.full((2, 1024), 3.0)
  ppo.transition = mock.Mock()
  obs = observations()

  def record_transition(_self, input_obs):
    _self.transition.observations = input_obs
    return torch.zeros(2, 7)

  with mock.patch.object(
      tactile_models.models.PegInHolePPO, "act", record_transition
  ):
    ppo.act(obs)
  assert not ppo.transition.observations["tactile_history"].any()
  assert torch.equal(ppo._history[:, -1], ppo._raw_actor._last_token)
  with mock.patch.object(
      tactile_models.models.PegInHolePPO, "process_env_step"
  ):
    ppo.process_env_step(obs, torch.zeros(2), torch.tensor([0, 1]), {})
  assert ppo.transition.observations[
      "tactile_next_valid"
  ].flatten().tolist() == [1.0, 0.0]
  assert ppo._history[0, -1].sum() == 1024
  assert not ppo._history[1].any()


@pytest.mark.parametrize("mode", ["current", "history", "predictive"])
def test_native_policy_encodes_both_sensors_and_trains(mode):
  torch.set_num_threads(2)
  n = 2
  obs = TensorDict(
      {
          "policy": torch.randn(n, 33 * 31),
          "native_tactile_left": torch.rand(n, 352),
          "native_tactile_right": torch.rand(n, 352),
          "native_tactile_left_sliding": torch.rand(n, 2, 352),
          "native_tactile_right_sliding": torch.rand(n, 2, 352),
          "tactile_history": torch.randn(n, 30, 128),
      },
      batch_size=[n],
  )
  actor = tactile_models.TactileActor(
      obs,
      {"actor": ["policy"]},
      "actor",
      7,
      tactile_mode=mode,
      tactile_source="native_tactile",
      distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.5},
  )
  assert actor.token_dim == 128
  token = actor.encode_tactile(obs)
  assert token.shape == (n, 128)
  output = actor(obs)
  loss = output.square().mean()
  if mode == "predictive":
    assert actor.predict_next(obs, torch.randn(n, 7)).shape == (n, 128)
    loss = loss + actor.predict_next(obs, torch.randn(n, 7)).square().mean()
  loss.backward()
  assert actor.encoder[0].weight.grad.abs().sum() > 0
