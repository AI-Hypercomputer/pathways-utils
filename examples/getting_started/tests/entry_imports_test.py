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

"""The entry modules import the heavy packages only when main() runs.

Grain starts its workers with spawn, and each worker imports the entry module
again, so every module imported at its top level costs each worker memory and
startup time. Also, tensorflow_datasets reads TFDS_DATA_DIR when it's imported,
so it must not be imported before main() sets the variable.
"""

import json
import os
import subprocess
import sys

from absl.testing import absltest
from absl.testing import parameterized

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_HEAVY = (
    "flax",
    "orbax.checkpoint",
    "tensorflow",
    "tensorflow_datasets",
    "train",
)


class EntryImportsTest(parameterized.TestCase):

  # One process per module: both define --tfds_data_dir.
  @parameterized.parameters("pw.main", "pw.data")
  def test_importing_leaves_out_the_heavy_packages(self, module):
    code = (
        "import importlib, json, sys\n"
        f"importlib.import_module({module!r})\n"
        f"print(json.dumps([m for m in {_HEAVY!r} if m in sys.modules]))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=_REPO,
        env=dict(os.environ, JAX_PLATFORMS="cpu"),
        capture_output=True,
        text=True,
        check=False,
    )
    self.assertEqual(result.returncode, 0, result.stderr)
    self.assertEmpty(json.loads(result.stdout.splitlines()[-1]))


if __name__ == "__main__":
  absltest.main()
