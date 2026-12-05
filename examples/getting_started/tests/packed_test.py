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

"""Packed batches hold the same rows in the same order on any runtime."""

import os
import tempfile
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import input_pipeline  # Flax Gemma example.
import jax
import jax.numpy as jnp
import numpy as np
import pw
from pw import packed
import train_cfg  # Flax Gemma example.

jax.config.update("jax_platforms", "cpu")
jax.config.update("jax_num_cpu_devices", 8)


def _config(max_target_length: int = 4) -> train_cfg.TrainConfig:
  """The example's tiny config, with rows of max_target_length tokens."""
  config = pw.load_config(os.path.join(pw.MODEL_DIR, "configs", "tiny.py"))
  return config.replace(
      per_device_batch_size=1,
      prefetch_num_workers=8,
      max_target_length=max_target_length,
  )


def _rows(n: int, length: int = 4) -> dict[str, np.ndarray]:
  """Packed rows whose first column is the row number, offset by key."""
  rows = np.arange(n * length, dtype=np.uint16).reshape(n, length) // length
  return {k: rows + i for i, k in enumerate(packed.KEYS)}


def _batch_sharding() -> jax.sharding.NamedSharding:
  mesh = jax.make_mesh(
      (8,), ("fsdp",), axis_types=(jax.sharding.AxisType.Explicit,)
  )
  return jax.sharding.NamedSharding(mesh, jax.P("fsdp"))


class RowsForStepTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("first_step", 0, [0, 1, 2, 3]),
      ("next_step", 1, [4, 5, 6, 7]),
      ("wraps_around", 2, [8, 9, 0, 1]),
  )
  def test_each_step_takes_the_next_rows(self, step, expected):
    np.testing.assert_array_equal(
        packed.rows_for_step(step, num_rows=10, per_step=4), expected
    )


class BatchesTest(absltest.TestCase):

  def test_batches_are_sharded_int32_rows_in_order(self):
    arrays = _rows(20)
    sharding = _batch_sharding()
    batches = packed.batches(arrays, sharding, per_step=8)
    rows_of_each_step = (
        [0, 1, 2, 3, 4, 5, 6, 7],
        [8, 9, 10, 11, 12, 13, 14, 15],
        [16, 17, 18, 19, 0, 1, 2, 3],  # Wraps around.
    )
    for rows in rows_of_each_step:
      batch = next(batches)
      for k, v in arrays.items():
        self.assertEqual(batch[k].dtype, jnp.int32)
        self.assertEqual(batch[k].sharding, sharding)
        np.testing.assert_array_equal(batch[k], v[rows])


class PackTest(absltest.TestCase):

  def _pack(self, pipeline_batches, rows):
    stock = self.enter_context(
        mock.patch.object(
            packed,
            "_STOCK_GET_DATASETS",
            autospec=True,
            return_value=(iter(pipeline_batches), None, None),
        )
    )
    out = os.path.join(
        self.enter_context(tempfile.TemporaryDirectory()), "packed.npz"
    )
    packed.pack(_config(), "vocab.model", rows=rows, out_path=out, workers=2)
    return stock, out

  def test_saves_the_first_rows_as_uint16(self):
    pipeline_batches = [
        {k: np.full((3, 4), b, np.int32) for k in packed.KEYS} for b in range(5)
    ]
    _, out = self._pack(pipeline_batches, rows=7)
    arrays = packed.load(out)
    self.assertEqual(arrays["inputs"].dtype, np.uint16)
    np.testing.assert_array_equal(arrays["inputs"][:, 0], [0, 0, 0, 1, 1, 1, 2])

  def test_packs_batches_of_128_rows_with_the_given_workers(self):
    # Together they decide which rows get packed.
    stock, _ = self._pack([{k: np.zeros((2, 4)) for k in packed.KEYS}], rows=2)
    config = stock.call_args.args[0]
    self.assertEqual(config.per_device_batch_size, 128)
    self.assertEqual(config.prefetch_num_workers, 2)

  def test_rejects_values_that_dont_fit_in_uint16(self):
    pipeline_batches = [{k: np.full((2, 4), 70_000) for k in packed.KEYS}]
    with self.assertRaisesRegex(ValueError, "uint16"):
      self._pack(pipeline_batches, rows=2)

  def test_rejects_a_pipeline_that_ends_early(self):
    pipeline_batches = [{k: np.zeros((2, 4), np.int32) for k in packed.KEYS}]
    with self.assertRaisesRegex(ValueError, "ended after 2 of 5 rows"):
      self._pack(pipeline_batches, rows=5)


class UseTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.enter_context(
        mock.patch.object(
            input_pipeline, "get_datasets", input_pipeline.get_datasets
        )
    )
    self.stock = self.enter_context(
        mock.patch.object(
            packed,
            "_STOCK_GET_DATASETS",
            autospec=True,
            return_value=(None, "eval batches", "encoder"),
        )
    )
    self.path = os.path.join(
        self.enter_context(tempfile.TemporaryDirectory()), "packed.npz"
    )
    self.arrays = _rows(16)
    np.savez(self.path, **self.arrays)

  def test_training_batches_come_from_the_file(self):
    packed.use(self.path)
    # The trainer's call.
    train_ds, eval_ds, encoder = input_pipeline.get_datasets(
        config=_config(),
        vocab_path="vocab.model",
        data_sharding=_batch_sharding(),
    )
    self.assertEqual((eval_ds, encoder), ("eval batches", "encoder"))
    self.assertEqual(self.stock.call_args.args[0].prefetch_num_workers, 0)
    np.testing.assert_array_equal(
        next(train_ds)["inputs"], self.arrays["inputs"][:8]
    )

  def test_the_global_batch_holds_the_rows_of_every_process(self):
    # As if each of two processes had all eight devices of the test mesh.
    self.enter_context(
        mock.patch.object(jax, "process_count", autospec=True, return_value=2)
    )
    packed.use(self.path)
    with self.assertLogs("absl", level="INFO") as logs:
      train_ds, _, _ = input_pipeline.get_datasets(
          config=_config(), data_sharding=_batch_sharding()
      )
    self.assertIn("16 rows per step, 8 from this process", logs.output[-1])
    np.testing.assert_array_equal(
        next(train_ds)["inputs"], self.arrays["inputs"][:16]
    )

  def test_rejects_rows_of_another_length(self):
    packed.use(self.path)
    with self.assertRaisesRegex(ValueError, "rows of 4 tokens"):
      input_pipeline.get_datasets(
          config=_config(max_target_length=8), data_sharding=_batch_sharding()
      )

  def test_needs_the_trainers_data_sharding(self):
    packed.use(self.path)
    with self.assertRaisesRegex(ValueError, "need the trainer's data sharding"):
      input_pipeline.get_datasets(config=_config(), data_sharding=None)


if __name__ == "__main__":
  absltest.main()
