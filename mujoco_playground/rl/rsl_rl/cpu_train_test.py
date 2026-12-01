# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU test for train.py execution."""

import glob
import os
import tempfile
from unittest import mock

from absl import flags
from absl.testing import absltest
from absl.testing import flagsaver
from mujoco_playground._src.rl import env_registry
from mujoco_playground.rl.rsl_rl import train


class CpuTrainTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls) -> None:
    super().setUpClass()
    flags.FLAGS.mark_as_parsed()

  def test_train_one_step_cpu_device(self) -> None:
    """Test train.py runs successfully when explicitly targeting CPU."""
    tmpdir = self.enterContext(tempfile.TemporaryDirectory())

    with flagsaver.flagsaver(
        env="CartpoleBalance",
        device="cpu",
        logdir=os.path.join(tmpdir, "logdir"),
        wp_kernel_cache_dir=os.path.join(tmpdir, "wp_kernel_cache"),
        overrides=(
            '{"logger":"tensorboard", "max_iterations": 1, "nworld": 2,'
            ' "num_steps_per_env": 2, "algorithm.num_learning_epochs": 1,'
            ' "algorithm.num_mini_batches": 1, "actor.hidden_dims": [8],'
            ' "critic.hidden_dims": [8]}'
        ),
    ):
      train.main([])

  def test_offline_wandb_training_saves_run_and_checkpoint(self) -> None:
    tmpdir = self.enterContext(tempfile.TemporaryDirectory())
    logdir = os.path.join(tmpdir, "logs")
    with flagsaver.flagsaver(
        env="CartpoleBalance",
        device="cpu",
        logdir=logdir,
        wandb_offline=True,
        wandb_project="offline-test",
        wp_kernel_cache_dir=os.path.join(tmpdir, "wp_kernel_cache"),
        overrides=(
            '{"max_iterations":1, "nworld":2,'
            ' "num_steps_per_env":2, "algorithm.num_learning_epochs":1,'
            ' "algorithm.num_mini_batches":1, "actor.hidden_dims":[8],'
            ' "critic.hidden_dims":[8]}'
        ),
    ):
      train.main([])
    self.assertTrue(os.path.isfile(os.path.join(logdir, "model_0.pt")))
    self.assertLen(
        glob.glob(os.path.join(logdir, "wandb", "offline-run-*", "*.wandb")), 1
    )

  def test_update_from_dotted_keys_rejects_unknown_fields_with_hint(
      self,
  ) -> None:
    cfg = env_registry.get("CartpoleBalance").runner_cfg
    with self.assertRaisesRegex(
        KeyError, r"Unknown config field 'max_iteration'.*Did you mean:"
    ):
      train.update_from_dotted_keys(cfg, {"max_iteration": 5})

    with self.assertRaisesRegex(
        KeyError, r"Unknown config field 'learning_rat'.*Did you mean:"
    ):
      train.update_from_dotted_keys(cfg, {"algorithm.learning_rat": 1e-4})

    with self.assertRaisesRegex(
        KeyError, r"Unknown config field 'actr'.*Did you mean: 'actor'"
    ):
      train.update_from_dotted_keys(cfg, {"obs_groups.actr": ["policy"]})

  def test_taxim_encoder_defaults_and_overrides(self) -> None:
    with mock.patch.object(
        train.torch.cuda, "is_bf16_supported", return_value=True
    ):
      self.assertEqual(
          train._tactile_encoder_settings({}, "cuda:0"),
          {
              "compile_encoder": True,
              "encoder_bfloat16": True,
              "encoder_channels_last": False,
          },
      )
      self.assertEqual(
          train._tactile_encoder_settings(
              {"compile_encoder": False, "encoder_bfloat16": False}, "cuda:0"
          ),
          {
              "compile_encoder": False,
              "encoder_bfloat16": False,
              "encoder_channels_last": False,
          },
      )
      for config, device in (
          ({}, "cpu"),
          ({"sensor": "native_tactile"}, "cuda:0"),
      ):
        self.assertEqual(
            train._tactile_encoder_settings(config, device),
            {
                "compile_encoder": False,
                "encoder_bfloat16": False,
                "encoder_channels_last": False,
            },
        )
    with mock.patch.object(
        train.torch.cuda, "is_bf16_supported", return_value=False
    ):
      settings = train._tactile_encoder_settings({}, "cuda:0")
      self.assertTrue(settings["compile_encoder"])
      self.assertFalse(settings["encoder_bfloat16"])


if __name__ == "__main__":
  absltest.main()
