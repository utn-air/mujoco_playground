"""Shared assembly actor dimensions for peg and gear tasks."""

from mujoco_playground.tasks.manipulation.blind_precise_assembly.fr3_robotiq import models
import pytest
from tensordict import TensorDict
import torch


@pytest.mark.parametrize('sites,scale', [(64, 0.02), (128, 0.04)])
def test_shared_actor_contact_head_and_action_scale(sites, scale):
  obs = TensorDict({'policy': torch.randn(2, 33 * 31)}, batch_size=[2])
  actor = models.AssemblyActor(
      obs,
      {'actor': ['policy']},
      'actor',
      7,
      contact_sites=sites,
      delta_scale=scale,
      distribution_cfg={'class_name': 'GaussianDistribution', 'init_std': 0.5},
  )
  logits = actor.contact_logits(obs)
  assert logits.shape == (2, sites, 3)
  actions = actor(obs)
  assert actions.shape == (2, 7)
  torch.testing.assert_close(actor._delta_scale, torch.tensor(scale))
  loss = logits.square().mean() + actions.square().mean()
  loss.backward()
  assert actor.contact_decoder[-1].weight.grad is not None
  assert actor.temporal_encoder[0].weight.grad is not None
