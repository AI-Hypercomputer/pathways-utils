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
"""Timer tests."""

import logging
import threading
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from pathwaysutils import timer


class TimerTest(parameterized.TestCase):

  @parameterized.parameters(["test", "loop", "retry"])
  def test_thread_name(self, timer_name: str):
    called = threading.Event()
    recorded_name = None

    def callback():
      nonlocal recorded_name
      recorded_name = threading.current_thread().name
      called.set()

    with timer.timer(name=timer_name, timeout=0.001, callback=callback):
      self.assertTrue(called.wait(timeout=5))

    self.assertEqual(recorded_name, timer_name)

  def test_thread_is_daemon(self):
    called = threading.Event()
    recorded_daemon = False

    def callback():
      nonlocal recorded_daemon
      recorded_daemon = threading.current_thread().daemon
      called.set()

    with timer.timer(name="test", timeout=0.001, callback=callback):
      self.assertTrue(called.wait(timeout=5))

    self.assertTrue(recorded_daemon)

  @parameterized.named_parameters(
      ("zero", 0),
      ("negative", -1),
      ("nan", float("nan")),
      ("neg_inf", float("-inf")),
      ("pos_inf", float("inf")),
      ("exceeds_timeout_max", threading.TIMEOUT_MAX + 1),
  )
  def test_rejects_invalid_timeout(self, invalid_timeout: float):
    callback = mock.Mock()

    with self.assertRaisesRegex(ValueError, "timeout must be finite"):
      with timer.timer(
          name="test", timeout=invalid_timeout, callback=callback
      ):
        pass

    callback.assert_not_called()

  def test_forwards_timeout_to_event_wait(self):
    real_wait = threading.Event.wait
    seen_timeouts: list[float] = []

    def record_wait(event: threading.Event, wait_timeout: float | None = None):
      if wait_timeout is not None:
        seen_timeouts.append(wait_timeout)
      return real_wait(event, wait_timeout)

    self.enter_context(
        mock.patch.object(
            threading.Event, "wait", side_effect=record_wait, autospec=True
        )
    )

    with timer.timer(name="test", timeout=42.5, callback=mock.Mock()):
      pass

    self.assertEqual(seen_timeouts, [42.5])

  def test_does_not_call_callback_when_exiting_before_timeout(self):
    callback = mock.Mock()

    with timer.timer(name="test", timeout=60, callback=callback):
      pass

    callback.assert_not_called()

  def test_calls_callback_once_by_default(self):
    called = threading.Event()
    callback_threads: list[threading.Thread] = []

    def callback():
      callback_threads.append(threading.current_thread())
      called.set()

    with timer.timer(name="test", timeout=0.001, callback=callback):
      self.assertTrue(called.wait(timeout=5))
      callback_threads[0].join(timeout=5)
      self.assertFalse(callback_threads[0].is_alive())

    self.assertLen(callback_threads, 1)

  def test_calls_callback_repeatedly_when_repeat_true(self):
    done = threading.Event()
    call_count = 0

    def callback():
      nonlocal call_count
      call_count += 1
      if call_count == 3:
        done.set()

    with timer.timer(
        name="test", timeout=0.001, callback=callback, repeat=True
    ):
      self.assertTrue(done.wait(timeout=5))

    self.assertGreaterEqual(call_count, 3)

  def test_waits_for_running_callback_on_exit(self):
    started = threading.Event()
    exiting = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    callback_released = False
    runner_saw_started = False
    finished_before_exit = False

    def callback():
      nonlocal callback_released
      started.set()
      callback_released = release.wait(timeout=5)
      finished.set()

    def enter_and_exit():
      nonlocal runner_saw_started, finished_before_exit
      with timer.timer(name="test", timeout=0.001, callback=callback):
        runner_saw_started = started.wait(timeout=5)
        exiting.set()
      finished_before_exit = finished.is_set()

    runner = threading.Thread(target=enter_and_exit, daemon=True)
    runner.start()
    self.addCleanup(runner.join, timeout=5)
    self.addCleanup(release.set)
    self.assertTrue(exiting.wait(timeout=5))
    runner.join(timeout=0.05)
    self.assertTrue(runner.is_alive())

    release.set()
    runner.join(timeout=5)
    self.assertFalse(runner.is_alive())
    self.assertTrue(runner_saw_started)
    self.assertTrue(callback_released)
    self.assertTrue(finished_before_exit)

  def test_stops_timer_on_exception(self):
    callback = mock.Mock()
    thread_name = "test-timer-exception"

    with self.assertRaisesRegex(ValueError, "boom"):
      with timer.timer(name=thread_name, timeout=60, callback=callback):
        raise ValueError("boom")

    callback.assert_not_called()
    self.assertNotIn(thread_name, {t.name for t in threading.enumerate()})

  @parameterized.named_parameters(
      dict(
          testcase_name="single_shot",
          name_arg="single",
          timeout=1,
          repeat=False,
          expected_messages=[
              "Starting 'single' timer with timeout 1 seconds and repeat=False",
              "Stopped 'single' timer",
          ],
      ),
      dict(
          testcase_name="repeating",
          name_arg="repeating",
          timeout=2,
          repeat=True,
          expected_messages=[
              (
                  "Starting 'repeating' timer with timeout 2 seconds and"
                  " repeat=True"
              ),
              "Stopped 'repeating' timer",
          ],
      ),
  )
  def test_logs(
      self,
      name_arg: str,
      timeout: float,
      repeat: bool,
      expected_messages: list[str],
  ):
    with self.assertLogs(timer._logger, logging.DEBUG) as log_output:
      with timer.timer(
          name=name_arg, timeout=timeout, callback=mock.Mock(), repeat=repeat
      ):
        pass

    actual_messages = [record.getMessage() for record in log_output.records]
    self.assertEqual(actual_messages, expected_messages)


if __name__ == "__main__":
  absltest.main()
