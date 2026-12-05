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

"""Packed training batches: the example's input pipeline, run once, up front.

The example's input pipeline reads lm1b in random order, then tokenizes and
packs it on the fly in Grain worker processes. Under McJAX, each TPU host runs
its share of that work. Under Pathways, the whole pipeline runs in your one
process on the CPU head node, where it made each step take about five times as
long as on McJAX. So scripts/setup.sh runs the same pipeline once, in pw.data,
and saves the packed rows, and training reads them from memory on both
runtimes, with the same rows in the same order at each step. At scale, the
Pathways porting guide recommends running the input pipeline next to the TPUs
with colocated Python.
"""

from collections.abc import Iterator, Mapping
import functools
import itertools
import os
import tempfile
import time
from typing import Any

from absl import logging
import input_pipeline  # Flax Gemma example.
import jax
import numpy as np
import tensorflow as tf
import train_cfg  # Flax Gemma example.

KEYS = (
    "inputs",
    "targets",
    "inputs_segmentation",
    "targets_segmentation",
    "inputs_position",
    "targets_position",
)
# Token ids and positions are stored as uint16 to halve the file.
_MAX_VALUE = np.iinfo(np.uint16).max
# The rows of each batch while packing. With the worker count, it decides
# which rows get packed.
_PACK_BATCH_ROWS = 128

_STOCK_GET_DATASETS = input_pipeline.get_datasets


def pack(
    config: train_cfg.TrainConfig,
    vocab_path: str,
    rows: int,
    out_path: str,
    workers: int,
) -> None:
  """Runs the example's training input pipeline and saves its packed rows.

  The worker count and the batch decide which rows get packed, and in what
  order: Grain gives each worker its own share of the data to pack, then takes
  one batch from each worker in turn. Pack with the same workers to get the
  same rows.

  Args:
    config: The config whose dataset and max_target_length to pack.
    vocab_path: The SentencePiece model.
    rows: How many rows to save.
    out_path: Where to write the .npz file: a gs:// or a local path.
    workers: Grain worker processes.

  Raises:
    ValueError: If a value doesn't fit in uint16, or if the pipeline ends
      before it yields `rows` rows.
  """
  config = config.replace(
      per_device_batch_size=_PACK_BATCH_ROWS, prefetch_num_workers=workers
  )
  train_ds, _, _ = _STOCK_GET_DATASETS(
      config, vocab_path=vocab_path, data_sharding=None
  )
  start = time.perf_counter()
  parts = {k: [] for k in KEYS}
  collected = 0
  for batch in train_ds:
    for k in KEYS:
      parts[k].append(np.asarray(batch[k]))
    collected += len(parts["inputs"][-1])
    if collected >= rows:
      break
  else:
    raise ValueError(
        f"The input pipeline ended after {collected} of {rows} rows."
    )

  arrays = {}
  for k, v in parts.items():
    array = np.concatenate(v)[:rows]
    if array.min() < 0 or array.max() > _MAX_VALUE:
      raise ValueError(f"{k} holds values that don't fit in uint16.")
    arrays[k] = array.astype(np.uint16)
  with tempfile.TemporaryDirectory() as tmp:
    local = os.path.join(tmp, "packed.npz")
    np.savez(local, **arrays)
    tf.io.gfile.makedirs(os.path.dirname(out_path))
    tf.io.gfile.copy(local, out_path, overwrite=True)
  logging.info(
      "data | packed %d rows of %d tokens in %.1f min -> %s",
      rows,
      arrays["inputs"].shape[1],
      (time.perf_counter() - start) / 60,
      out_path,
  )


def load(path: str) -> dict[str, np.ndarray]:
  """Loads the arrays that pack() saved, from a gs:// or a local path."""
  with tempfile.TemporaryDirectory() as tmp:
    local = os.path.join(tmp, "packed.npz")
    tf.io.gfile.copy(path, local, overwrite=True)
    with np.load(local) as f:
      return {k: f[k] for k in KEYS}


def rows_for_step(step: int, num_rows: int, per_step: int) -> np.ndarray:
  """Returns the rows of the global batch at one training step.

  Each step takes the next per_step rows, and wraps around after the last row.

  Args:
    step: The training step.
    num_rows: The number of packed rows.
    per_step: Rows in each global batch.

  Returns:
    The indices of the rows, in the order of the global batch.
  """
  return (step * per_step + np.arange(per_step)) % num_rows


def _global_batch(
    values: np.ndarray, rows: np.ndarray, data_sharding: jax.sharding.Sharding
) -> jax.Array:
  """Returns values[rows] as int32, sharded as data_sharding.

  JAX asks for each shard of this process by its index in the global batch, so
  the process reads only the rows of its own shards.

  Args:
    values: The packed rows of one key.
    rows: The indices of the global batch's rows in `values`.
    data_sharding: The sharding of the global batch.

  Returns:
    The global batch of this key.
  """
  return jax.make_array_from_callback(
      (len(rows), values.shape[1]),
      data_sharding,
      lambda index: values[rows[index[0]], index[1]].astype(np.int32),
  )


def batches(
    arrays: Mapping[str, np.ndarray],
    data_sharding: jax.sharding.Sharding,
    per_step: int,
) -> Iterator[dict[str, jax.Array]]:
  """Yields the training batches, without end.

  Each process builds its shards of the global batch from global row indices.
  So each batch holds the same rows in the same order however many processes
  there are, whatever devices each process has.

  Args:
    arrays: The packed rows, by key.
    data_sharding: The sharding of the global batch.
    per_step: Rows in each global batch.

  Yields:
    The global batch of each step, by key.
  """
  num_rows = len(arrays["inputs"])
  for step in itertools.count():
    rows = rows_for_step(step, num_rows, per_step)
    yield {k: _global_batch(v, rows, data_sharding) for k, v in arrays.items()}


def _get_datasets(
    path: str,
    config: train_cfg.TrainConfig,
    *,
    vocab_path: str | None = None,
    data_sharding: jax.sharding.Sharding | None = None,
) -> tuple[Iterator[dict[str, jax.Array]], Any, Any]:
  """Returns the example's datasets, with the training batches from `path`."""
  if data_sharding is None:
    raise ValueError("Packed batches need the trainer's data sharding.")
  # Evaluation reads a few batches, which this process can make on its own,
  # without Grain workers.
  _, eval_ds, encoder = _STOCK_GET_DATASETS(
      config.replace(prefetch_num_workers=0),
      vocab_path=vocab_path,
      data_sharding=data_sharding,
  )
  start = time.perf_counter()
  arrays = load(path)
  num_rows, length = arrays["inputs"].shape
  if length != config.max_target_length:
    raise ValueError(
        f"{path} holds rows of {length} tokens, and the config trains on"
        f" {config.max_target_length}."
    )
  # The global batch of the example's pipeline: each process makes
  # per_device_batch_size rows for each of its devices.
  per_process = config.per_device_batch_size * len(
      data_sharding.addressable_devices
  )
  per_step = per_process * jax.process_count()
  logging.info(
      "data | %d packed rows from %s in %.1f s, %d rows per step, %d from this"
      " process",
      num_rows,
      path,
      time.perf_counter() - start,
      per_step,
      per_process,
  )
  return batches(arrays, data_sharding, per_step), eval_ds, encoder


def use(path: str) -> None:
  """Makes the trainer read its training batches from `path`.

  Evaluation keeps the example's own input pipeline.

  Args:
    path: The .npz file that pack() wrote.
  """
  input_pipeline.get_datasets = functools.partial(_get_datasets, path)
