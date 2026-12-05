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

"""The runtime choice: Pathways, McJAX on several hosts, or one process."""

from unittest import mock

from absl.testing import absltest
import jax
import pathwaysutils
from pw import init

jax.config.update("jax_platforms", "cpu")
jax.config.update("jax_num_cpu_devices", 8)


class SelectBackendTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.initialize = self.enter_context(
        mock.patch.object(pathwaysutils, "initialize", autospec=True)
    )
    self.distributed_initialize = self.enter_context(
        mock.patch.object(jax.distributed, "initialize", autospec=True)
    )
    self.is_initialized = self.enter_context(
        mock.patch.object(
            jax.distributed, "is_initialized", autospec=True, return_value=False
        )
    )

  def _use_pathways(self, pathways: bool | None) -> None:
    self.enter_context(
        mock.patch.object(
            pathwaysutils,
            "is_pathways_backend_used",
            autospec=True,
            return_value=pathways,
        )
    )

  def test_pathways_skips_jax_distributed(self):
    self._use_pathways(True)
    with self.assertLogs("absl", level="INFO") as logs:
      self.assertIs(init.select_backend(), True)
    self.initialize.assert_called_once_with()
    self.distributed_initialize.assert_not_called()
    self.assertIn("runtime | pathways: process 0 of 1 sees", logs.output[-1])

  def test_mcjax_joins_the_other_hosts(self):
    self._use_pathways(False)
    with self.assertLogs("absl", level="INFO") as logs:
      self.assertIs(init.select_backend(), False)
    self.initialize.assert_called_once_with()
    self.distributed_initialize.assert_called_once_with()
    self.assertIn("runtime | mcjax: process 0 of 1 sees", logs.output[-1])

  def test_mcjax_without_jax_platforms_returns_false(self):
    # pathwaysutils returns None when JAX_PLATFORMS is unset, as on McJAX.
    self._use_pathways(None)
    self.assertIs(init.select_backend(), False)
    self.distributed_initialize.assert_called_once_with()

  def test_mcjax_already_joined_doesnt_join_again(self):
    self._use_pathways(False)
    self.is_initialized.return_value = True
    self.assertIs(init.select_backend(), False)
    self.distributed_initialize.assert_not_called()

  def test_mcjax_without_other_hosts_runs_alone(self):
    self._use_pathways(False)
    self.distributed_initialize.side_effect = ValueError("No cluster found.")
    with self.assertLogs("absl", level="WARNING") as logs:
      self.assertIs(init.select_backend(), False)
    self.assertIn("running as a single process", logs.output[0])

  def test_other_distributed_errors_stop_the_program(self):
    # JAX raises RuntimeError when a backend already exists. That must stop the
    # program, or each host would train on its own.
    self._use_pathways(False)
    self.distributed_initialize.side_effect = RuntimeError(
        "jax.distributed.initialize() must be called before any JAX calls that"
        " might initialise the XLA backend."
    )
    with self.assertRaises(RuntimeError):
      init.select_backend()


if __name__ == "__main__":
  absltest.main()
