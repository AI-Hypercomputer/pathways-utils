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

"""Preparing the dataset: the TFDS conversion and the copy to its destination."""

import os
import tempfile
import threading
import time
from unittest import mock

from absl.testing import absltest
from pw import dataset
import tensorflow as tf
import tensorflow_datasets as tfds


def _files(root: str) -> dict[str, bytes]:
  """Returns the content of every file under root, by path relative to root."""
  files = {}
  for directory, _, names in os.walk(root):
    for name in names:
      path = os.path.join(directory, name)
      with open(path, "rb") as f:
        files[os.path.relpath(path, root)] = f.read()
  return files


def _write_tree(root: str, tree: dict[str, bytes]) -> None:
  """Writes each file of tree, by path relative to root, under root."""
  for path, content in tree.items():
    os.makedirs(os.path.join(root, os.path.dirname(path)), exist_ok=True)
    with open(os.path.join(root, path), "wb") as f:
      f.write(content)


class CopyTreeTest(absltest.TestCase):

  def test_copies_every_file_to_the_same_relative_path(self):
    src = self.enter_context(tempfile.TemporaryDirectory())
    # A tree like a TFDS dataset: files at the top and two levels down.
    tree = {
        "dataset_info.json": b"info",
        os.path.join("lm1b", "train.array_record-00000-of-00002"): b"a",
        os.path.join("lm1b", "1.1.0", "test.array_record-00000-of-00001"): b"b",
    }
    _write_tree(src, tree)
    # The destination doesn't exist yet.
    dst = os.path.join(
        self.enter_context(tempfile.TemporaryDirectory()), "tfds"
    )

    self.assertEqual(dataset.copy_tree(src, dst), 3)
    self.assertEqual(_files(dst), tree)

  def test_copies_dataset_info_once_every_other_file_is_copied(self):
    # setup.sh takes dataset_info.json as the sign that the copy finished.
    src = self.enter_context(tempfile.TemporaryDirectory())
    shards = [f"train.array_record-0000{i}-of-00004" for i in range(4)]
    _write_tree(src, {name: b"x" for name in [*shards, "dataset_info.json"]})
    dst = self.enter_context(tempfile.TemporaryDirectory())
    copied = []
    copied_when_info_started = []
    lock = threading.Lock()
    copy = tf.io.gfile.copy

    def slow_copy(source: str, target: str, overwrite: bool = False) -> None:
      name = os.path.basename(source)
      if name == "dataset_info.json":
        with lock:
          copied_when_info_started.extend(copied)
      else:
        # Long enough for a copy of dataset_info.json in parallel to start.
        time.sleep(0.2)
      copy(source, target, overwrite=overwrite)
      with lock:
        copied.append(name)

    self.enter_context(
        mock.patch.object(tf.io.gfile, "copy", side_effect=slow_copy)
    )

    self.assertEqual(dataset.copy_tree(src, dst), 5)
    self.assertCountEqual(copied_when_info_started, shards)
    self.assertEqual(copied[-1], "dataset_info.json")


class PrepareTest(absltest.TestCase):

  def test_converts_a_capped_number_of_examples_to_array_record(self):
    builder = mock.MagicMock(data_dir="/tmp/staging/lm1b/1.1.0")
    tfds_builder = self.enter_context(
        mock.patch.object(tfds, "builder", return_value=builder)
    )

    dataset_dir = dataset.prepare(
        "lm1b", "/tmp/staging", "/tmp/downloads", 5_000_000
    )

    self.assertEqual(dataset_dir, "/tmp/staging/lm1b/1.1.0")
    tfds_builder.assert_called_once_with("lm1b", data_dir="/tmp/staging")
    kwargs = builder.download_and_prepare.call_args.kwargs
    self.assertEqual(kwargs["download_dir"], "/tmp/downloads")
    self.assertEqual(kwargs["file_format"], "array_record")
    self.assertEqual(
        kwargs["download_config"].max_examples_per_split, 5_000_000
    )


if __name__ == "__main__":
  absltest.main()
