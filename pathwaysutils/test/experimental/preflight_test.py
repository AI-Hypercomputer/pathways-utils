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

import math
import threading
import time
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import numpy as np
from pathwaysutils.elastic import elastic
from pathwaysutils.experimental import preflight


def setUpModule():
  jax.config.update("jax_num_cpu_devices", 4)


def _slice_down_error(message: str = "DATA_LOSS: slice down") -> Exception:
  return jax.errors.JaxRuntimeError(message)


class RunPreflightTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.devices = list(jax.devices())
    self.slice_to_devices = {
        10: [self.devices[0]],
        20: [self.devices[1]],
        30: [self.devices[2]],
    }

  def test_runs_concurrently_sets_thread_context_and_partitions_slices(self):
    outer_mesh = jax.sharding.Mesh(np.array(self.devices), ("x",))
    barrier = threading.Barrier(len(self.slice_to_devices), timeout=5.0)
    observed = {}
    lock = threading.Lock()

    def probe(devices):
      barrier.wait()
      with lock:
        observed[devices[0].id] = jax.get_abstract_mesh().empty
      return None if devices[0] == self.devices[2] else devices[0].id

    def evaluate(results):
      self.assertEqual(list(results.keys()), [10, 20, 30])
      passed = {k for k, v in results.items() if v is not None}
      failed = {k for k, v in results.items() if v is None}
      return passed, failed

    with jax.set_mesh(outer_mesh):
      result = preflight.run_preflight(
          probe, evaluate, slice_to_devices=self.slice_to_devices
      )

    self.assertEqual(result.passed_slice_indices, frozenset({10, 20}))
    self.assertEqual(result.failed_slice_indices, frozenset({30}))
    self.assertEqual(
        dict(result.results),
        {10: self.devices[0].id, 20: self.devices[1].id, 30: None},
    )
    self.assertEmpty(result.errors)
    self.assertEqual(
        observed,
        {
            self.devices[0].id: True,
            self.devices[1].id: True,
            self.devices[2].id: True,
        },
    )

  def test_sets_thread_local_default_device(self):
    seen_defaults = {}
    lock = threading.Lock()

    def probe(devices):
      arr = jax.numpy.zeros(())
      with lock:
        seen_defaults[devices[0].id] = next(iter(arr.devices()))
      return 1

    preflight.run_preflight(
        probe,
        lambda results: (set(results), set()),
        slice_to_devices=self.slice_to_devices,
    )

    self.assertEqual(
        seen_defaults,
        {d.id: d for d in self.devices[:3]},
    )

  def test_defaults_slice_to_devices_from_elastic(self):
    with mock.patch.object(
        elastic,
        "get_slice_to_devices",
        return_value={7: [self.devices[0]]},
        autospec=True,
    ) as mock_get:
      result = preflight.run_preflight(
          lambda devices: "ok",
          lambda results: (set(results), set()),
      )

    mock_get.assert_called_once_with(jax.devices())
    self.assertEqual(result.passed_slice_indices, frozenset({7}))
    self.assertEqual(dict(result.results), {7: "ok"})

  def test_records_slice_down_error_and_evaluates_remaining_slices(self):
    err = _slice_down_error()
    seen_keys = []

    def probe(devices):
      if devices[0] == self.devices[1]:
        raise err
      return devices[0].id

    def evaluate(results):
      seen_keys.extend(results.keys())
      return {10}, {30}

    result = preflight.run_preflight(
        probe, evaluate, slice_to_devices=self.slice_to_devices
    )

    self.assertEqual(seen_keys, [10, 30])
    self.assertEqual(result.passed_slice_indices, frozenset({10}))
    self.assertEqual(result.failed_slice_indices, frozenset({20, 30}))
    self.assertEqual(dict(result.errors), {20: err})

  def test_skips_evaluate_when_all_slices_fail_slice_down(self):
    evaluate = mock.Mock()

    def probe(devices):
      del devices
      raise _slice_down_error()

    result = preflight.run_preflight(
        probe, evaluate, slice_to_devices=self.slice_to_devices
    )

    evaluate.assert_not_called()
    self.assertEmpty(result.passed_slice_indices)
    self.assertEqual(result.failed_slice_indices, frozenset({10, 20, 30}))
    self.assertEqual(set(result.errors), {10, 20, 30})

  @parameterized.named_parameters(
      (
          "non_slice_down_jax_error",
          jax.errors.JaxRuntimeError("INVALID_ARGUMENT: bad"),
      ),
      ("value_error", ValueError("boom")),
  )
  def test_reraises_fatal_errors_without_calling_evaluate(self, error):
    evaluate = mock.Mock()

    def probe(devices):
      if devices[0] == self.devices[1]:
        raise error
      return 1

    with self.assertRaises(type(error)):
      preflight.run_preflight(
          probe, evaluate, slice_to_devices=self.slice_to_devices
      )
    evaluate.assert_not_called()

  def test_rejects_empty_slices_or_devices(self):
    with self.assertRaisesRegex(ValueError, "at least one slice"):
      preflight.run_preflight(
          lambda devices: 1,
          lambda results: (set(results), set()),
          slice_to_devices={},
      )
    with self.assertRaisesRegex(ValueError, "at least one device"):
      preflight.run_preflight(
          lambda devices: 1,
          lambda results: (set(results), set()),
          slice_to_devices={0: []},
      )

  @parameterized.named_parameters(
      ("overlap", lambda r: ({10, 20}, {20, 30}), "overlapping"),
      ("missing", lambda r: ({10}, {30}), "classify every completed slice"),
      (
          "extra",
          lambda r: ({10, 20, 99}, {30}),
          "classify every completed slice",
      ),
  )
  def test_rejects_invalid_evaluate_partition(self, evaluate, pattern):
    with self.assertRaisesRegex(ValueError, pattern):
      preflight.run_preflight(
          lambda devices: 1,
          evaluate,
          slice_to_devices=self.slice_to_devices,
      )


class RunStepTimePreflightTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.devices = list(jax.devices())
    self.slice_to_devices = {
        0: [self.devices[0]],
        1: [self.devices[1]],
        2: [self.devices[2]],
    }

  def _patch_step_clock(self, durations_by_device_id):
    thread_local = threading.local()
    iterators = {k: iter(v) for k, v in durations_by_device_id.items()}

    def fake_now():
      return thread_local.__dict__.setdefault("t", 0.0)

    def fake_block_until_ready(device_id):
      thread_local.__dict__["t"] = fake_now() + next(iterators[device_id])
      return device_id

    self.enter_context(
        mock.patch.object(
            time, "perf_counter", side_effect=fake_now, autospec=True
        )
    )
    self.enter_context(
        mock.patch.object(
            jax,
            "block_until_ready",
            side_effect=fake_block_until_ready,
            autospec=True,
        )
    )

  def test_skips_warmup_and_fails_slow_slice(self):
    self._patch_step_clock({
        self.devices[0].id: [9.0, 1.0, 1.0, 1.0],
        self.devices[1].id: [9.0, 1.05, 1.05, 1.05],
        self.devices[2].id: [9.0, 1.5, 1.5, 1.5],
    })

    result = preflight.run_step_time_preflight(
        lambda devices: (lambda: devices[0].id),
        slice_to_devices=self.slice_to_devices,
        num_steps=4,
        warmup_steps=1,
        max_step_time_ratio=1.15,
    )

    self.assertEqual(result.passed_slice_indices, frozenset({0, 1}))
    self.assertEqual(result.failed_slice_indices, frozenset({2}))
    self.assertEqual(dict(result.results)[0], (1.0, 1.0, 1.0))
    self.assertEqual(dict(result.results)[2], (1.5, 1.5, 1.5))

  def test_slice_down_during_warmup_unblocks_healthy_slices(self):
    self._patch_step_clock({
        self.devices[0].id: [0.5, 1.0, 1.0],
        self.devices[2].id: [0.5, 1.0, 1.0],
    })
    err = _slice_down_error()

    def make_step(devices):
      if devices[0] == self.devices[1]:
        raise err
      return lambda: devices[0].id

    result = preflight.run_step_time_preflight(
        make_step,
        slice_to_devices=self.slice_to_devices,
        num_steps=3,
        warmup_steps=1,
    )

    self.assertEqual(result.passed_slice_indices, frozenset({0, 2}))
    self.assertEqual(result.failed_slice_indices, frozenset({1}))
    self.assertEqual(dict(result.errors), {1: err})

  def test_fatal_error_during_warmup_unblocks_and_reraises(self):
    def make_step(devices):
      if devices[0] == self.devices[1]:
        raise RuntimeError("compile failure")
      return lambda: 0

    with self.assertRaisesRegex(RuntimeError, "compile failure"):
      preflight.run_step_time_preflight(
          make_step,
          slice_to_devices=self.slice_to_devices,
          num_steps=2,
          warmup_steps=1,
      )

  @parameterized.named_parameters(
      ("during_warmup", 3, 2),
      ("during_timed_steps", 3, 0),
  )
  def test_non_slice_down_jax_error_stops_peer_early(
      self, num_steps, warmup_steps
  ):
    peer_started = threading.Event()
    barrier_aborted = threading.Event()

    class _SignalingBarrier(threading.Barrier):

      def abort(self):
        super().abort()
        barrier_aborted.set()

    peer_calls = 0

    def make_step(devices):
      if devices[0] == self.devices[1]:

        def fail():
          self.assertTrue(peer_started.wait(timeout=5.0))
          raise jax.errors.JaxRuntimeError("INVALID_ARGUMENT: bad")

        return fail

      def peer_step():
        nonlocal peer_calls
        peer_calls += 1
        peer_started.set()
        self.assertTrue(barrier_aborted.wait(timeout=5.0))
        return 0

      return peer_step

    with mock.patch.object(threading, "Barrier", new=_SignalingBarrier):
      with self.assertRaisesRegex(
          jax.errors.JaxRuntimeError, "INVALID_ARGUMENT: bad"
      ):
        preflight.run_step_time_preflight(
            make_step,
            slice_to_devices={
                0: [self.devices[0]],
                1: [self.devices[1]],
            },
            num_steps=num_steps,
            warmup_steps=warmup_steps,
        )
    self.assertEqual(peer_calls, 1)

  @parameterized.named_parameters(
      ("zero_steps", 0, 0, 1.15, "num_steps"),
      ("negative_warmup", 2, -1, 1.15, "warmup_steps"),
      ("warmup_equals_steps", 2, 2, 1.15, "warmup_steps"),
      ("ratio_below_one", 2, 1, 0.9, "max_step_time_ratio"),
      ("ratio_inf", 2, 1, math.inf, "max_step_time_ratio"),
      ("ratio_nan", 2, 1, math.nan, "max_step_time_ratio"),
  )
  def test_rejects_invalid_args(self, num_steps, warmup_steps, ratio, pattern):
    with self.assertRaisesRegex(ValueError, pattern):
      preflight.run_step_time_preflight(
          lambda devices: (lambda: 0),
          slice_to_devices=self.slice_to_devices,
          num_steps=num_steps,
          warmup_steps=warmup_steps,
          max_step_time_ratio=ratio,
      )


if __name__ == "__main__":
  absltest.main()
