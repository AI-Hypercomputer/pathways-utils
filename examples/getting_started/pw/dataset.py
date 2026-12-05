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

"""Prepares the dataset for pw.data: converts it with TFDS, then copies it.

The module defines no flags, so the tests can import it next to pw.main.
TensorFlow Datasets reads TFDS_DATA_DIR when it's imported, so pw.data imports
this module only after setting it.
"""

from concurrent import futures
import os

import tensorflow as tf
import tensorflow_datasets as tfds

# scripts/setup.sh takes this file as the sign that a copy finished.
_MARKER = "dataset_info.json"


def prepare(
    name: str, data_dir: str, download_dir: str, max_examples_per_split: int
) -> str:
  """Downloads a TFDS dataset and converts it to ArrayRecord.

  Args:
    name: The TFDS dataset name.
    data_dir: The local directory to convert it in.
    download_dir: The local directory for the raw archive.
    max_examples_per_split: How many examples of each split to convert.

  Returns:
    The directory of the converted dataset.
  """
  builder = tfds.builder(name, data_dir=data_dir)
  builder.download_and_prepare(
      download_dir=download_dir,
      file_format="array_record",
      download_config=tfds.download.DownloadConfig(
          max_examples_per_split=max_examples_per_split
      ),
  )
  return builder.data_dir


def copy_tree(src: str, dst: str) -> int:
  """Copies a local directory tree to a gs:// or a local directory.

  The files named dataset_info.json go last, once every other file is copied,
  so that a copy that fails leaves none of them behind.

  Args:
    src: The local directory.
    dst: The destination directory.

  Returns:
    The number of files copied.
  """
  pairs = []
  for root, _, files in os.walk(src):
    for name in files:
      path = os.path.join(root, name)
      pairs.append((path, os.path.join(dst, os.path.relpath(path, src))))
  for directory in {os.path.dirname(target) for _, target in pairs}:
    tf.io.gfile.makedirs(directory)
  last = [pair for pair in pairs if os.path.basename(pair[0]) == _MARKER]
  first = [pair for pair in pairs if pair not in last]
  with futures.ThreadPoolExecutor(16) as pool:
    # list() raises the first error, once the pool has run every copy.
    list(pool.map(_copy, first))
  for pair in last:
    _copy(pair)
  return len(pairs)


def _copy(pair: tuple[str, str]) -> None:
  """Copies the file pair[0] to pair[1], over any file there."""
  tf.io.gfile.copy(*pair, overwrite=True)
