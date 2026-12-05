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

"""Trains the Flax Gemma example on McJAX or on Pathways.

  ./scripts/run.sh mcjax train               # One process per TPU host.
  ./scripts/run.sh pathways train            # One process drives every chip.
  PROFILE=1 ./scripts/run.sh pathways train  # The same, with a profile.
  SLICES=2 ./scripts/run.sh pathways train   # The same program on two slices.

The environment the job starts in decides the runtime (see pw/init.py).
Everything after that is the example's trainer: the same model, the same loop
and, on one slice, the same mesh. pw/multislice.py covers several slices, and
pw/packed.py explains why the training batches come packed, from the data that
scripts/setup.sh prepares.
"""

from collections.abc import Sequence
import os
import time
from typing import Any

from absl import app
from absl import flags
from absl import logging
import pw

_CONFIG = flags.DEFINE_string(
    "config",
    os.path.join(pw.MODEL_DIR, "configs", "gemma3_270m.py"),
    "A config file of the Gemma example.",
)
_WORKDIR = flags.DEFINE_string(
    "workdir", "/tmp/workdir", "A local directory for the trainer's files."
)
_STEPS = flags.DEFINE_integer("steps", 200, "Training steps.", lower_bound=1)
_PER_DEVICE_BATCH_SIZE = flags.DEFINE_integer(
    "per_device_batch_size",
    None,
    "Overrides the config's batch size per device, in training and evaluation.",
    lower_bound=1,
)
_EVAL_EVERY = flags.DEFINE_integer(
    "eval_every",
    None,
    "Steps between evaluations and text samples. Unset, they run at the last"
    " step only.",
    lower_bound=1,
)
_NUM_EVAL_STEPS = flags.DEFINE_integer(
    "num_eval_steps", 5, "Batches in each evaluation.", lower_bound=1
)
_PACKED = flags.DEFINE_string(
    "packed",
    None,
    "The packed training rows that scripts/setup.sh prepares. Unset, the"
    " example's own input pipeline makes the batches.",
)
_DATA_WORKERS = flags.DEFINE_integer(
    "data_workers",
    8,
    "Grain worker processes of the example's own input pipeline. -1 lets"
    " Grain pick.",
    lower_bound=-1,
)
_TENSOR_PARALLELISM = flags.DEFINE_integer(
    "tensor_parallelism",
    1,
    "The size of the mesh's 'tensor' axis. 'fsdp' takes the rest.",
    lower_bound=1,
)
_TFDS_DATA_DIR = flags.DEFINE_string(
    "tfds_data_dir",
    None,
    "Where scripts/setup.sh put lm1b: gs://BUCKET/tfds.",
    required=True,
)
_VOCAB = flags.DEFINE_string(
    "vocab",
    None,
    "The SentencePiece model that scripts/setup.sh prepares. Unset, the"
    " trainer trains one, which works with one process only.",
)
_BUILTIN_PROFILER = flags.DEFINE_enum(
    "builtin_profiler",
    "off",
    ["off", "gcs", "stock"],
    "The trainer's own profiler: off, to --profile_dir, or as it is.",
)
_PROFILE_DIR = flags.DEFINE_string(
    "profile_dir", None, "A gs:// directory for --builtin_profiler=gcs."
)
_TRACE_HOSTS = flags.DEFINE_integer(
    "trace_hosts",
    1,
    "On Pathways, how many TPU hosts to trace.",
    lower_bound=1,
)
_SLICE_AXIS = flags.DEFINE_enum(
    "slice_axis",
    "data",
    ["data", "fsdp"],
    "On several slices: 'data' keeps a copy of the model on each slice, and"
    " 'fsdp' keeps the trainer's own mesh, with the parameters sharded over"
    " every chip.",
)


def _config_overrides() -> dict[str, Any]:
  """Returns the values of the trainer's config that the flags set."""
  overrides = {
      "num_train_steps": _STEPS.value,
      "eval_every_steps": (
          _STEPS.value if _EVAL_EVERY.value is None else _EVAL_EVERY.value
      ),
      "num_eval_steps": _NUM_EVAL_STEPS.value,
      # This sample doesn't checkpoint.
      "save_checkpoints": False,
      "restore_checkpoints": False,
      "tensor_parallelism": _TENSOR_PARALLELISM.value,
      "prefetch_num_workers": (
          None if _DATA_WORKERS.value == -1 else _DATA_WORKERS.value
      ),
  }
  if _PER_DEVICE_BATCH_SIZE.value is not None:
    overrides.update(
        per_device_batch_size=_PER_DEVICE_BATCH_SIZE.value,
        eval_per_device_batch_size=_PER_DEVICE_BATCH_SIZE.value,
    )
  if _VOCAB.value:
    # main() copies --vocab here.
    overrides["vocab_path"] = os.path.join(
        _WORKDIR.value, "sentencepiece_model"
    )
  return overrides


def main(argv: Sequence[str]) -> None:
  del argv  # Unused.
  # The example's input pipeline reads lm1b with tensorflow_datasets, which
  # reads its data directory from this variable when it's imported.
  os.environ["TFDS_DATA_DIR"] = _TFDS_DATA_DIR.value
  # Imported here, after TFDS_DATA_DIR is set. Grain starts its workers with
  # spawn, and each worker imports this module again, so its top level imports
  # only what the flags need.
  # pylint: disable=g-import-not-at-top,import-outside-toplevel
  import jax
  from pw import init
  from pw import multislice
  from pw import observe
  from pw import packed
  from pw import patches
  import tensorflow as tf
  import train  # Flax Gemma example.
  # pylint: enable=g-import-not-at-top,import-outside-toplevel

  if _BUILTIN_PROFILER.value == "gcs":
    first_step = observe.PROFILE_FIRST_STEP
    steps_needed = first_step + observe.PROFILE_NUM_STEPS
    if _STEPS.value < steps_needed:
      raise app.UsageError(
          f"--builtin_profiler=gcs traces steps {first_step} to"
          f" {steps_needed - 1}, so it needs --steps={steps_needed} or more."
      )
    if not (_PROFILE_DIR.value or "").startswith("gs://"):
      raise app.UsageError(
          "--builtin_profiler=gcs needs --profile_dir=gs://..., got"
          f" {_PROFILE_DIR.value!r}."
      )

  pathways = init.select_backend()
  if not _VOCAB.value and jax.process_count() > 1:
    raise app.UsageError(
        f"With {jax.process_count()} processes, pass --vocab, the SentencePiece"
        " model that scripts/setup.sh prepares. Without it, the example's"
        " tokenizer has process 0 write the vocab to its own disk while the"
        " other processes wait for it forever."
    )
  patches.apply()
  multislice.apply()
  if _PACKED.value:
    packed.use(_PACKED.value)

  overrides = _config_overrides()
  if _SLICE_AXIS.value == "data" and multislice.num_slices() > 1:
    multislice.add_data_axis()
    overrides.update(multislice.DATA_AXIS_OVERRIDES)
  if _VOCAB.value:
    # SentencePiece and the trainer open the vocab as a local file. Each
    # process copies it to its own disk, so that no process waits for
    # another's file.
    tf.io.gfile.makedirs(_WORKDIR.value)
    tf.io.gfile.copy(_VOCAB.value, overrides["vocab_path"], overwrite=True)
  config = pw.load_config(_CONFIG.value).replace(**overrides)

  observe.configure(
      _BUILTIN_PROFILER.value,
      _PROFILE_DIR.value,
      pathways=pathways,
      hosts=_TRACE_HOSTS.value,
  )

  if _PACKED.value:
    data = _PACKED.value
  elif config.prefetch_num_workers is None:
    data = "the example's pipeline, Grain's choice of workers"
  else:
    data = f"the example's pipeline, {config.prefetch_num_workers} workers"
  runtime = init.runtime_name(pathways)
  logging.info(
      "train | runtime=%s | config=%s | steps=%d | per_device_batch=%d |"
      " mesh axes=%s | data=%s",
      runtime,
      os.path.basename(_CONFIG.value),
      config.num_train_steps,
      config.per_device_batch_size,
      config.mesh_axes,
      data,
  )
  start = time.perf_counter()
  train.train_and_evaluate(config, _WORKDIR.value)
  logging.info(
      "train | runtime=%s | done in %.1f s",
      runtime,
      time.perf_counter() - start,
  )


if __name__ == "__main__":
  app.run(main)
