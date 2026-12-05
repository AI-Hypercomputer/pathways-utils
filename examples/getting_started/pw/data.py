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

r"""Prepares the data once: lm1b, the vocab and the packed rows.

The example's trainer reads lm1b with tfds.data_source, which needs the
ArrayRecord format, and it trains a SentencePiece vocab on first use. Doing both
once, up front, keeps every training run from repeating the work. It also
avoids a problem on several hosts: the example's tokenizer has process 0 write
the vocab file while the other processes wait for it on disk, which works only
when the processes share a file system.

TFDS converts only the first --max_examples_per_split sentences of each split:
the sample packs far fewer, and converting all 30 million training sentences of
lm1b takes about half an hour in one process. The ArrayRecord writer opens only
local files, so the dataset is built in --staging_dir and then copied to
--tfds_data_dir. Last, the script runs the example's training input pipeline
once and saves the packed rows to --packed_out, which training reads instead
of packing on the fly (see pw/packed.py). The dataset, the vocab size and the
row length come from --config.

  python -m pw.data --tfds_data_dir=gs://BUCKET/tfds \
      --vocab_out=gs://BUCKET/vocab/lm1b_sentencepiece.model \
      --packed_out=gs://BUCKET/packed/lm1b-1024.npz --pack_workers=8
"""

from collections.abc import Sequence
import os
import time

from absl import app
from absl import flags
from absl import logging
import pw

_CONFIG = flags.DEFINE_string(
    "config",
    os.path.join(pw.MODEL_DIR, "configs", "gemma3_270m.py"),
    "A config file of the Gemma example: its dataset, vocab size and row"
    " length.",
)
_TFDS_DATA_DIR = flags.DEFINE_string(
    "tfds_data_dir",
    None,
    "Where the prepared dataset goes: a gs:// or a local directory.",
    required=True,
)
_STAGING_DIR = flags.DEFINE_string(
    "staging_dir",
    "/tmp/tfds-staging",
    "The local directory the dataset is built in.",
)
_DOWNLOAD_DIR = flags.DEFINE_string(
    "download_dir",
    "/tmp/tfds-downloads",
    "The local directory for the raw archive.",
)
_VOCAB_OUT = flags.DEFINE_string(
    "vocab_out",
    None,
    "Where to write the SentencePiece model: a gs:// or a local path.",
    required=True,
)
_PACKED_OUT = flags.DEFINE_string(
    "packed_out",
    None,
    "Where to write the packed training rows: a gs:// or a local path.",
)
_MAX_EXAMPLES_PER_SPLIT = flags.DEFINE_integer(
    "max_examples_per_split",
    5_000_000,
    "How many sentences of each split TFDS converts. The default keeps the"
    " whole lm1b test split and enough of the training split for the packed"
    " rows.",
    lower_bound=1,
)
_PACK_ROWS = flags.DEFINE_integer(
    "pack_rows",
    51_200,
    "Packed rows: 200 steps of the global batch on two slices, 256 rows.",
    lower_bound=1,
)
_PACK_WORKERS = flags.DEFINE_integer(
    "pack_workers",
    8,
    "Grain worker processes while packing, each about 0.7 GB of memory. With"
    " the batch of 128 rows, the worker count decides which rows get packed."
    " More workers barely help: 24 packed only 1.4 times as fast as 8.",
    lower_bound=0,
)


def main(argv: Sequence[str]) -> None:
  del argv  # Unused.
  # The example reads the dataset from tensorflow_datasets' default data
  # directory, which tensorflow_datasets reads from this variable when it's
  # imported.
  os.environ["TFDS_DATA_DIR"] = _STAGING_DIR.value
  # Imported here, after TFDS_DATA_DIR is set. Grain starts its workers with
  # spawn, and each worker imports this module again, so its top level imports
  # only what the flags need.
  # pylint: disable=g-import-not-at-top,import-outside-toplevel
  import input_pipeline_grain  # Flax Gemma example.
  import jax
  from pw import dataset
  from pw import packed
  import tensorflow as tf
  import tokenizer  # Flax Gemma example.
  # pylint: enable=g-import-not-at-top,import-outside-toplevel

  logging.info("jax %s on %s", jax.__version__, jax.devices()[0].platform)
  config = pw.load_config(_CONFIG.value)

  start = time.perf_counter()
  dataset_dir = dataset.prepare(
      config.dataset_name,
      _STAGING_DIR.value,
      _DOWNLOAD_DIR.value,
      _MAX_EXAMPLES_PER_SPLIT.value,
  )
  logging.info(
      "data | %s prepared in %.1f min -> %s",
      config.dataset_name,
      (time.perf_counter() - start) / 60,
      dataset_dir,
  )

  start = time.perf_counter()
  local_vocab = os.path.join(
      _STAGING_DIR.value, f"{config.dataset_name}_sentencepiece.model"
  )
  # The tokenizer loads the vocab of an earlier run, if the staging directory
  # holds one.
  vocab_source = "loaded" if os.path.exists(local_vocab) else "trained"
  tokenizer.load_or_train_tokenizer(
      input_pipeline_grain.get_raw_dataset(config.dataset_name, split="train"),
      vocab_path=local_vocab,
      vocab_size=config.vocab_size,
      max_corpus_chars=config.max_corpus_chars,
  )
  tf.io.gfile.makedirs(os.path.dirname(_VOCAB_OUT.value))
  tf.io.gfile.copy(local_vocab, _VOCAB_OUT.value, overwrite=True)
  logging.info(
      "data | vocab %s in %.1f min -> %s",
      vocab_source,
      (time.perf_counter() - start) / 60,
      _VOCAB_OUT.value,
  )

  if _PACKED_OUT.value:
    packed.pack(
        config,
        local_vocab,
        _PACK_ROWS.value,
        _PACKED_OUT.value,
        _PACK_WORKERS.value,
    )

  if _TFDS_DATA_DIR.value.rstrip("/") != _STAGING_DIR.value.rstrip("/"):
    start = time.perf_counter()
    relative = os.path.relpath(dataset_dir, _STAGING_DIR.value)
    target = os.path.join(_TFDS_DATA_DIR.value, relative)
    count = dataset.copy_tree(dataset_dir, target)
    logging.info(
        "data | copied %d files in %.1f min -> %s",
        count,
        (time.perf_counter() - start) / 60,
        target,
    )


if __name__ == "__main__":
  app.run(main)
