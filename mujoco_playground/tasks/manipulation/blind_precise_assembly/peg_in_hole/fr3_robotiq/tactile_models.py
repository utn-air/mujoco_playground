"""Tactile peg-in-hole policies and a next-token auxiliary task."""

from __future__ import annotations

import contextlib

from mujoco_playground.tasks.manipulation.blind_precise_assembly.peg_in_hole.fr3_robotiq import models
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18
from torchvision.models import ResNet18_Weights

_TOKEN_DIM = 1024  # The two 512-dimensional finger embeddings, concatenated.
_NATIVE_TOKEN_DIM = 128
_HISTORY = 30  # 0.6 seconds at the task's 50 Hz observation rate.


class TactileActor(models.PegInHoleActor):
  """Shared fingertip encoder and optional tactile history or prediction."""

  def __init__(
      self,
      *args,
      tactile_mode,
      weights_path=None,
      tactile_source="taxim",
      compile_encoder=False,
      encoder_bfloat16=False,
      encoder_channels_last=False,
      **kwargs,
  ):
    if tactile_mode not in ("current", "history", "predictive"):
      raise ValueError(f"Unknown tactile mode: {tactile_mode!r}")
    super().__init__(*args, **kwargs)
    self.tactile_mode = tactile_mode
    self.tactile_source = tactile_source
    self.encoder_bfloat16 = encoder_bfloat16
    self.encoder_channels_last = encoder_channels_last
    if tactile_source == "taxim":
      self.token_dim = _TOKEN_DIM
      self.encoder = resnet18(
          weights=None if weights_path else ResNet18_Weights.IMAGENET1K_V1
      )
      if weights_path:
        self.encoder.load_state_dict(
            torch.load(weights_path, map_location="cpu", weights_only=True)
        )
      self.encoder.fc = nn.Identity()
      if encoder_channels_last:
        self.encoder.to(memory_format=torch.channels_last)
      if compile_encoder:
        self.encoder.forward = torch.compile(self.encoder.forward)
      self.register_buffer(
          "image_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
      )
      self.register_buffer(
          "image_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
      )
    elif tactile_source == "native_tactile":
      if compile_encoder or encoder_bfloat16 or encoder_channels_last:
        raise ValueError(
            "Encoder optimizations are only supported for Taxim ResNet"
        )
      if weights_path:
        raise ValueError("weights_path is only supported for Taxim ResNet")
      self.token_dim = _NATIVE_TOKEN_DIM
      self.encoder = nn.Sequential(
          nn.Conv2d(3, 16, 3, stride=1, padding=1),
          nn.ELU(),
          nn.Conv2d(16, 32, 3, stride=2, padding=1),
          nn.ELU(),
          nn.Conv2d(32, 32, 3, stride=2, padding=1),
          nn.ELU(),
          nn.Flatten(),
          nn.Linear(32 * 4 * 6, 64),
          nn.ELU(),
      )
    else:
      raise ValueError(f"Unknown tactile source: {tactile_source!r}")
    token_dim = self.token_dim
    extra = token_dim
    if tactile_mode == "history":
      self.tactile_history = nn.Sequential(
          nn.Conv1d(token_dim, 64, 3, padding=1),
          nn.ELU(),
          nn.Flatten(),
          nn.Linear(64 * _HISTORY, 32),
          nn.ELU(),
      )
      extra += 32
    elif tactile_mode == "predictive":
      # Preserve every history token for the policy, without temporal compression.
      extra += _HISTORY * token_dim
      self.predict_projection = nn.Linear(token_dim, 128)
      self.condition_projection = nn.Linear(32 + 7, 128)
      self.position = nn.Parameter(torch.zeros(1, _HISTORY + 2, 128))
      layer = nn.TransformerEncoderLayer(
          128, 4, 256, dropout=0.0, batch_first=True
      )
      self.predict_transformer = nn.TransformerEncoder(layer, 2)
      self.predict_output = nn.Linear(128, token_dim)
    self.mlp = models._mlp(
        33 + 32 + extra,
        self.distribution.input_dim,
        kwargs.get("hidden_dims", (256, 256, 128)),
        kwargs.get("activation", "elu"),
    )
    self.distribution.init_mlp_weights(self.mlp)
    self._last_token = None
    self._last_proprio = None

  def train(self, mode=True):
    super().train(mode)
    # Rollout and PPO replay must use the same feature mapping independent of
    # minibatch composition. BatchNorm affine weights still receive gradients.
    for module in self.encoder.modules():
      if isinstance(module, nn.modules.batchnorm._BatchNorm):
        module.eval()
    return self

  def encode_tactile(self, obs):
    if self.tactile_source == "taxim":
      left, right = (
          obs[f"tactile_{side}"].reshape(-1, 3, 64, 64)
          for side in ("left", "right")
      )
      images = torch.cat((left, right), dim=0)
      images = (images - self.image_mean) / self.image_std
      if self.encoder_channels_last:
        images = images.contiguous(memory_format=torch.channels_last)
      autocast = (
          torch.autocast(device_type=images.device.type, dtype=torch.bfloat16)
          if self.encoder_bfloat16
          else contextlib.nullcontext()
      )
      with autocast:
        features = self.encoder(images)
      if self.encoder_bfloat16:
        features = features.float()
    else:
      grids = []
      for side in ("left", "right"):
        depth = obs[f"native_tactile_{side}"].reshape(-1, 1, 16, 22)
        sliding = obs[f"native_tactile_{side}_sliding"].reshape(-1, 2, 16, 22)
        grids.append(torch.cat((depth, sliding), dim=1))
      features = self.encoder(torch.cat(grids, dim=0))
    return torch.cat(features.chunk(2, dim=0), dim=-1)

  def forward(
      self, obs, masks=None, hidden_state=None, stochastic_output=False
  ):
    if masks is not None or hidden_state is not None:
      raise NotImplementedError(
          "TactileActor expects non-recurrent PPO batches."
      )
    current, history = self._split_observation(obs)
    proprio = self.temporal_encoder(history.transpose(1, 2))
    token = self.encode_tactile(obs)
    inputs = [current, proprio, token]
    if self.tactile_mode == "history":
      inputs.append(
          self.tactile_history(obs["tactile_history"].transpose(1, 2))
      )
    elif self.tactile_mode == "predictive":
      inputs.append(obs["tactile_history"].flatten(start_dim=1))
    self._last_token = token
    self._last_proprio = proprio
    self._current_q = current[..., :7]
    output = self.mlp(torch.cat(inputs, dim=-1))
    self.distribution.update(output)
    delta = (
        self.distribution.sample()
        if stochastic_output
        else self.distribution.deterministic_output(output)
    )
    return self._current_q + self._delta_scale * delta

  def predict_next(self, obs, actions):
    tokens = torch.cat(
        (obs["tactile_history"], self._last_token[:, None]), dim=1
    )
    tokens = self.predict_projection(tokens)
    condition = self.condition_projection(
        torch.cat((self._last_proprio, actions), dim=-1)
    )[:, None]
    sequence = torch.cat((tokens, condition), dim=1) + self.position
    return self.predict_output(self.predict_transformer(sequence)[:, -1])


class TactilePPO(models.PegInHolePPO):
  """Caches detached tactile features and trains the prediction head."""

  def __init__(self, *args, reconstruction_coef=1.0, **kwargs):
    super().__init__(*args, **kwargs)
    self.reconstruction_coef = float(reconstruction_coef)
    self._history = None

  @staticmethod
  def construct_algorithm(obs, env, cfg, device):
    # RSL-RL allocates rollout storage from this example TensorDict.
    obs = obs.clone(recurse=False)
    mode = cfg["actor"]["tactile_mode"]
    token_dim = (
        _NATIVE_TOKEN_DIM
        if cfg["actor"].get("tactile_source") == "native_tactile"
        else _TOKEN_DIM
    )
    if mode != "current":
      obs["tactile_history"] = torch.zeros(
          env.num_envs, _HISTORY, token_dim, device=device
      )
    if mode == "predictive":
      obs["tactile_next_token"] = torch.zeros(
          env.num_envs, token_dim, device=device
      )
      obs["tactile_next_valid"] = torch.zeros(env.num_envs, 1, device=device)
    return models.PegInHolePPO.construct_algorithm(obs, env, cfg, device)

  def act(self, obs):
    obs = obs.clone(recurse=False)
    mode = self._raw_actor.tactile_mode
    token_dim = self._raw_actor.token_dim
    if mode != "current":
      if self._history is None:
        self._history = torch.zeros(
            obs.batch_size[0], _HISTORY, token_dim, device=self.device
        )
      obs["tactile_history"] = self._history.clone()
    if mode == "predictive":
      obs["tactile_next_token"] = torch.zeros(
          obs.batch_size[0], token_dim, device=self.device
      )
      obs["tactile_next_valid"] = torch.zeros(
          obs.batch_size[0], 1, device=self.device
      )
    actions = super().act(obs)
    if mode != "current":
      self._history = torch.cat(
          (self._history[:, 1:], self._raw_actor._last_token.detach()[:, None]),
          dim=1,
      )
    return actions

  def process_env_step(self, obs, rewards, dones, extras):
    if self._raw_actor.tactile_mode == "predictive":
      # Done worlds have already been reset by the wrapper. Mask those targets.
      self.transition.observations["tactile_next_token"] = (
          self._raw_actor.encode_tactile(obs).detach()
      )
      self.transition.observations["tactile_next_valid"] = (
          (~dones.bool()).float().reshape(-1, 1)
      )
    super().process_env_step(obs, rewards, dones, extras)
    if self._history is not None:
      self._history[dones.bool().reshape(-1)] = 0

  def additional_loss(self, batch):
    if self._raw_actor.tactile_mode != "predictive":
      return super().additional_loss(batch)
    predicted = self._raw_actor.predict_next(batch.observations, batch.actions)
    target = batch.observations["tactile_next_token"].detach()
    valid = batch.observations["tactile_next_valid"].reshape(-1)
    per_sample = (predicted - target).square().mean(dim=-1)
    loss = (per_sample * valid).sum() / valid.sum().clamp_min(1)
    return self.reconstruction_coef * loss, {
        "tactile_reconstruction": loss.item()
    }
