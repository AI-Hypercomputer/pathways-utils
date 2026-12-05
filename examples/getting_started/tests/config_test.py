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

"""Loading the Gemma example's config files from model/."""

import os
import tempfile

from absl.testing import absltest
import pw


class LoadConfigTest(absltest.TestCase):

  def test_loads_a_config_of_the_example(self):
    config = pw.load_config(os.path.join(pw.MODEL_DIR, "configs", "tiny.py"))
    self.assertEqual(type(config).__name__, "TrainConfig")
    self.assertEqual(config.mesh_axes, ("fsdp", "tensor"))

  def test_rejects_a_file_that_isnt_python(self):
    path = os.path.join(
        self.enter_context(tempfile.TemporaryDirectory()), "config.txt"
    )
    with open(path, "w", encoding="utf-8") as f:
      f.write("get_config = None\n")
    with self.assertRaisesRegex(ValueError, "Can't load a config"):
      pw.load_config(path)


if __name__ == "__main__":
  absltest.main()
