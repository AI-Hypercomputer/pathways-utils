# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The trainer's flags: their checks, and the config they give the trainer."""

import os
import tempfile
from unittest import mock

from absl import app
from absl import flags
from absl.testing import absltest
from absl.testing import flagsaver
from absl.testing import parameterized
import jax
from pw import init
from pw import main
from pw import multislice
from pw import observe
from pw import packed
from pw import patches
import train  # Flax Gemma example.

# main.py requires --tfds_data_dir, and absltest.main() parses the flags.
flags.FLAGS.set_default("tfds_data_dir", "gs://bucket/tfds")


class _PastTheChecksError(Exception):
  """Raised by the first call after the checks, so the trainer doesn't run."""


class _FlagsTestCase(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if not flags.FLAGS.is_parsed():  # Under pytest.
      flags.FLAGS.mark_as_parsed()
    self.enter_context(flagsaver.flagsaver())
    # main() sets TFDS_DATA_DIR.
    self.enter_context(mock.patch.dict(os.environ))
    self.select_backend = self.enter_context(
        mock.patch.object(
            init, "select_backend", autospec=True, return_value=False
        )
    )


class FlagChecksTest(_FlagsTestCase):

  def setUp(self):
    super().setUp()
    self.process_count = self.enter_context(
        mock.patch.object(jax, "process_count", autospec=True, return_value=1)
    )
    self.enter_context(
        mock.patch.object(
            patches, "apply", autospec=True, side_effect=_PastTheChecksError
        )
    )

  def test_a_gcs_profile_needs_30_steps(self):
    flags.FLAGS.builtin_profiler = "gcs"
    flags.FLAGS.profile_dir = "gs://bucket/profiles"
    flags.FLAGS.steps = 29
    with self.assertRaisesRegex(
        app.UsageError, "steps 10 to 29, so it needs --steps=30 or more"
    ):
      main.main([])
    # It fails before it joins the other hosts.
    self.select_backend.assert_not_called()

  @parameterized.named_parameters(
      ("no_directory", None),
      ("local_directory", "/tmp/profiles"),
  )
  def test_a_gcs_profile_needs_a_gs_directory(self, profile_dir):
    flags.FLAGS.builtin_profiler = "gcs"
    flags.FLAGS.profile_dir = profile_dir
    flags.FLAGS.steps = 30
    with self.assertRaisesRegex(app.UsageError, "needs --profile_dir=gs://"):
      main.main([])
    self.select_backend.assert_not_called()

  def test_a_gcs_profile_of_30_steps_goes_on(self):
    flags.FLAGS.builtin_profiler = "gcs"
    flags.FLAGS.profile_dir = "gs://bucket/profiles"
    flags.FLAGS.steps = 30
    with self.assertRaises(_PastTheChecksError):
      main.main([])

  def test_several_processes_need_a_vocab(self):
    self.process_count.return_value = 2
    with self.assertRaisesRegex(app.UsageError, "2 processes, pass --vocab"):
      main.main([])

  @parameterized.named_parameters(
      ("one_process", 1, None),
      ("several_processes_with_a_vocab", 2, "gs://bucket/vocab.model"),
  )
  def test_vocab_check_goes_on(self, process_count, vocab):
    self.process_count.return_value = process_count
    flags.FLAGS.vocab = vocab
    with self.assertRaises(_PastTheChecksError):
      main.main([])


class ConfigOverridesTest(_FlagsTestCase):

  @parameterized.named_parameters(
      (
          "evaluation_at_the_last_step",
          {"steps": 50},
          {"num_train_steps": 50, "eval_every_steps": 50},
      ),
      (
          "evaluation_every_10_steps",
          {"steps": 50, "eval_every": 10},
          {"num_train_steps": 50, "eval_every_steps": 10},
      ),
      ("evaluation_batches", {"num_eval_steps": 3}, {"num_eval_steps": 3}),
      (
          "tensor_parallelism",
          {"tensor_parallelism": 2},
          {"tensor_parallelism": 2},
      ),
      ("grain_workers", {"data_workers": 2}, {"prefetch_num_workers": 2}),
      (
          "grain_picks_the_workers",
          {"data_workers": -1},
          {"prefetch_num_workers": None},
      ),
      (
          "batch_size",
          {"per_device_batch_size": 4},
          {"per_device_batch_size": 4, "eval_per_device_batch_size": 4},
      ),
      (
          "local_copy_of_the_vocab",
          {"vocab": "gs://bucket/vocab.model", "workdir": "/tmp/train"},
          {"vocab_path": "/tmp/train/sentencepiece_model"},
      ),
  )
  def test_flags_set_the_config(self, flag_values, expected):
    with flagsaver.flagsaver(**flag_values):
      overrides = main._config_overrides()  # pylint: disable=protected-access
    self.assertEqual({k: overrides.get(k) for k in expected}, expected)

  def test_training_doesnt_checkpoint(self):
    overrides = main._config_overrides()  # pylint: disable=protected-access
    self.assertIs(overrides["save_checkpoints"], False)
    self.assertIs(overrides["restore_checkpoints"], False)

  def test_unset_flags_keep_the_configs_batch_size_and_vocab(self):
    overrides = main._config_overrides()  # pylint: disable=protected-access
    self.assertNotIn("per_device_batch_size", overrides)
    self.assertNotIn("eval_per_device_batch_size", overrides)
    self.assertNotIn("vocab_path", overrides)


class MainTest(_FlagsTestCase):
  """Runs main() up to the trainer, which it mocks."""

  def setUp(self):
    super().setUp()
    self.enter_context(mock.patch.object(patches, "apply", autospec=True))
    self.enter_context(mock.patch.object(multislice, "apply", autospec=True))
    self.add_data_axis = self.enter_context(
        mock.patch.object(multislice, "add_data_axis", autospec=True)
    )
    self.num_slices = self.enter_context(
        mock.patch.object(multislice, "num_slices", autospec=True)
    )
    self.use_packed_rows = self.enter_context(
        mock.patch.object(packed, "use", autospec=True)
    )
    self.configure_profiler = self.enter_context(
        mock.patch.object(observe, "configure", autospec=True)
    )
    self.train_and_evaluate = self.enter_context(
        mock.patch.object(train, "train_and_evaluate", autospec=True)
    )
    self.workdir = self.enter_context(tempfile.TemporaryDirectory())
    flags.FLAGS.workdir = self.workdir

  def _trainers_config(self):
    main.main([])
    config, workdir = self.train_and_evaluate.call_args.args
    self.assertEqual(workdir, self.workdir)
    return config

  @parameterized.named_parameters(
      ("one_slice", "data", 1, ("fsdp", "tensor"), ("fsdp",)),
      (
          "two_slices_with_a_data_axis",
          "data",
          2,
          ("data", "fsdp", "tensor"),
          ("data", "fsdp"),
      ),
      ("two_slices_on_fsdp", "fsdp", 2, ("fsdp", "tensor"), ("fsdp",)),
  )
  def test_the_slice_axis_decides_the_mesh(
      self, slice_axis, slices, mesh_axes, data_sharding
  ):
    flags.FLAGS.slice_axis = slice_axis
    self.num_slices.return_value = slices
    config = self._trainers_config()
    self.assertEqual(config.mesh_axes, mesh_axes)
    self.assertEqual(config.data_sharding, data_sharding)
    self.assertEqual(self.add_data_axis.called, mesh_axes[0] == "data")
    # The flags set the rest of the config.
    self.assertEqual(config.num_train_steps, 200)
    self.assertIs(config.save_checkpoints, False)

  def test_each_process_trains_on_a_local_copy_of_the_vocab(self):
    vocab = os.path.join(self.workdir, "vocab.model")
    with open(vocab, "wb") as f:
      f.write(b"vocab")
    flags.FLAGS.vocab = vocab
    self.num_slices.return_value = 1
    config = self._trainers_config()
    self.assertEqual(
        config.vocab_path, os.path.join(self.workdir, "sentencepiece_model")
    )
    with open(config.vocab_path, "rb") as f:
      self.assertEqual(f.read(), b"vocab")

  def test_the_flags_reach_the_profiler_and_the_packed_rows(self):
    flags.FLAGS.builtin_profiler = "gcs"
    flags.FLAGS.profile_dir = "gs://bucket/profiles"
    flags.FLAGS.trace_hosts = 2
    flags.FLAGS.packed = "gs://bucket/packed.npz"
    self.select_backend.return_value = True
    self.num_slices.return_value = 1
    self._trainers_config()
    self.configure_profiler.assert_called_once_with(
        "gcs", "gs://bucket/profiles", pathways=True, hosts=2
    )
    self.use_packed_rows.assert_called_once_with("gs://bucket/packed.npz")


if __name__ == "__main__":
  absltest.main()
