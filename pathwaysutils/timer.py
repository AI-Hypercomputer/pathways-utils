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
"""Callback timer context manager."""

from collections.abc import Callable, Iterator
import contextlib
import logging
import math
import sys
import threading
from typing import Any


_logger = logging.getLogger(__name__)


@contextlib.contextmanager
def timer(
    name: str,
    timeout: float,
    callback: Callable[[], Any],
    repeat: bool = False,
) -> Iterator[None]:
  """Runs `callback` on a background thread after `timeout` seconds.

  If the context exits before `timeout` elapses, the timer is cancelled without
  running `callback`. On exit, the timer stops and waits for the background
  thread to finish. Unhandled exceptions in `callback` are not re-raised to the
  caller; they are handled by `threading.excepthook` and stop the timer thread
  (including when `repeat` is True).

  Args:
    name: The name of the timer, used as the thread name and in log messages.
    timeout: The delay in seconds before calling `callback`, and between calls
      when `repeat` is True. Must be finite, positive, and at most
      `threading.TIMEOUT_MAX`.
    callback: A zero-argument callable executed on the background thread when
      `timeout` elapses.
    repeat: Whether to repeatedly wait `timeout` seconds and call `callback`
      until the context exits. If False, `callback` runs at most once.

  Yields:
    None

  Raises:
    ValueError: If `timeout` is not finite, is non-positive, or exceeds
      `threading.TIMEOUT_MAX`.
  """
  if (
      not math.isfinite(timeout)
      or timeout <= 0
      or timeout > threading.TIMEOUT_MAX
  ):
    raise ValueError(
        f"timeout must be finite and in (0, {threading.TIMEOUT_MAX}], got"
        f" {timeout}"
    )

  stop_event = threading.Event()

  def handler() -> None:
    while not stop_event.wait(timeout):
      callback()
      if not repeat:
        break

  _logger.debug(
      "Starting '%s' timer with timeout %s seconds and repeat=%s",
      name,
      timeout,
      repeat,
  )
  timer_thread = threading.Thread(target=handler, name=name, daemon=True)
  timer_thread.start()
  try:
    yield
  finally:
    stop_event.set()
    # Skip join during interpreter shutdown; daemon threads are halted by
    # Py_FinalizeEx and joining one during generator GC can hang.
    if not sys.is_finalizing():
      timer_thread.join()
    _logger.debug("Stopped '%s' timer", name)
