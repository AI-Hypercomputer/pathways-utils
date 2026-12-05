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

"""The sample's own code: everything that isn't the Flax Gemma example.

scripts/fetch_model.sh downloads the example, unchanged, into ../model/, for
the image and for your machine. The example imports its modules by file name
(`import train`), so importing this package puts that directory on sys.path.
"""

import importlib.util
import os
import sys
from typing import Any

MODEL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model"
)
if MODEL_DIR not in sys.path:
  sys.path.insert(0, MODEL_DIR)


def load_config(path: str) -> Any:
  """Loads a config file of the Gemma example.

  Args:
    path: The config file, such as model/configs/gemma3_270m.py.

  Returns:
    The TrainConfig that the file's get_config() returns.

  Raises:
    ValueError: If `path` can't be loaded as a Python module.
  """
  spec = importlib.util.spec_from_file_location("gemma_config", path)
  if spec is None or spec.loader is None:
    raise ValueError(f"Can't load a config from {path}")
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module.get_config()
