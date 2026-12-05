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

"""Where and when the trainer's own profiler traces, on each runtime."""

import functools
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from clu import periodic_actions
import jax
from pw import observe


class ConfigureTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.stock_profile = mock.MagicMock()
    self.enter_context(
        mock.patch.object(observe, "_STOCK_PROFILE", self.stock_profile)
    )
    # Restore both after each test.
    self.enter_context(
        mock.patch.object(periodic_actions, "Profile", periodic_actions.Profile)
    )
    self.start_trace = self.enter_context(
        mock.patch.object(jax.profiler, "start_trace")
    )

  def test_gcs_overrides_the_trainers_directory_and_steps(self):
    observe.configure("gcs", "gs://bucket/profiles", pathways=False)
    # What the example's trainer does on process 0.
    periodic_actions.Profile(logdir="/tmp/workdir", num_profile_steps=10)
    self.stock_profile.assert_called_once_with(
        logdir="gs://bucket/profiles",
        first_profile=9,
        num_profile_steps=20,
        profile_duration_ms=None,
        every_secs=None,
    )

  def test_gcs_on_pathways_traces_more_hosts(self):
    observe.configure("gcs", "gs://bucket/profiles", pathways=True, hosts=2)
    jax.profiler.start_trace("gs://bucket/profiles")
    self.start_trace.assert_called_once_with(
        "gs://bucket/profiles", max_num_hosts=2
    )

  def test_gcs_on_mcjax_keeps_the_stock_start_trace(self):
    # The stock start_trace has no max_num_hosts argument.
    observe.configure("gcs", "gs://bucket/profiles", pathways=False, hosts=2)
    self.assertIs(jax.profiler.start_trace, self.start_trace)

  def test_a_second_gcs_call_replaces_the_hosts(self):
    observe.configure("gcs", "gs://bucket/profiles", pathways=True, hosts=2)
    observe.configure("gcs", "gs://bucket/profiles", pathways=True, hosts=3)
    start_trace = jax.profiler.start_trace
    self.assertIsInstance(start_trace, functools.partial)
    self.assertIs(start_trace.func, self.start_trace)
    self.assertEqual(start_trace.keywords, {"max_num_hosts": 3})

  def test_a_second_gcs_call_with_one_host_traces_one_host(self):
    observe.configure("gcs", "gs://bucket/profiles", pathways=True, hosts=2)
    observe.configure("gcs", "gs://bucket/profiles", pathways=True, hosts=1)
    self.assertIs(jax.profiler.start_trace, self.start_trace)

  @parameterized.parameters("off", "stock")
  def test_a_later_mode_restores_start_trace(self, mode):
    observe.configure("gcs", "gs://bucket/profiles", pathways=True, hosts=2)
    observe.configure(mode, None, pathways=True)
    self.assertIs(jax.profiler.start_trace, self.start_trace)

  @parameterized.named_parameters(
      ("local_directory", "/tmp/profiles"),
      ("no_directory", None),
  )
  def test_gcs_needs_a_gs_directory(self, profile_dir):
    with self.assertRaisesRegex(ValueError, "needs a gs:// directory"):
      observe.configure("gcs", profile_dir, pathways=True)

  def test_off_profiles_nothing(self):
    observe.configure("off", None, pathways=True)
    profile = periodic_actions.Profile(
        logdir="/tmp/workdir", num_profile_steps=10
    )
    profile(1)
    self.stock_profile.assert_not_called()

  def test_stock_keeps_the_trainers_profiler(self):
    observe.configure("stock", None, pathways=True)
    self.assertIs(periodic_actions.Profile, self.stock_profile)

  def test_rejects_an_unknown_mode(self):
    with self.assertRaisesRegex(ValueError, "Unknown profiler mode"):
      observe.configure("tensorboard", None, pathways=True)


class ProfileStepsTest(absltest.TestCase):
  """Drives clu's real Profile the way the example's trainer calls it."""

  def test_traces_steps_10_to_29_once_and_waits_for_the_chips_to_stop(self):
    calls = mock.Mock()
    self.enter_context(
        mock.patch.object(periodic_actions, "Profile", periodic_actions.Profile)
    )
    self.enter_context(
        mock.patch.object(jax.profiler, "start_trace", calls.start_trace)
    )
    self.enter_context(
        mock.patch.object(jax.profiler, "stop_trace", calls.stop_trace)
    )
    self.enter_context(
        mock.patch.object(observe, "_wait_for_the_chips", calls.wait)
    )
    observe.configure("gcs", "gs://bucket/profiles", pathways=False)
    profile = periodic_actions.Profile(
        logdir="/tmp/workdir", num_profile_steps=10
    )

    calls_by_step = {}
    # The trainer calls it after it sends each step. At one minute per step,
    # this run lasts more than three hours.
    for step in range(200):
      before = len(calls.mock_calls)
      profile(step, t=step * 60.0)
      if len(calls.mock_calls) > before:
        calls_by_step[step] = [c[0] for c in calls.mock_calls[before:]]
    # Starting after step 9 and stopping after step 29 traces steps 10 to 29, so
    # a run of 30 steps writes the trace.
    self.assertEqual(
        calls_by_step, {9: ["start_trace"], 29: ["wait", "stop_trace"]}
    )
    calls.start_trace.assert_called_once_with("gs://bucket/profiles")


if __name__ == "__main__":
  absltest.main()
