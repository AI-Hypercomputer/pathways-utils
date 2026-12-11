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
"""Generic per-slice preflight runner and step-time deviation check."""

from collections.abc import Callable, Mapping, Sequence, Set
import concurrent.futures
import dataclasses
import logging
import math
import statistics
import threading
import time
import types
from typing import Any, Generic, TypeVar

import jax
from pathwaysutils.elastic import elastic


_logger = logging.getLogger(__name__)
_T = TypeVar("_T")


@dataclasses.dataclass(frozen=True)
class PreflightResult(Generic[_T]):
  """Outcome of running a per-slice preflight check.

  Attributes:
    passed_slice_indices: Slice indices marked as passing by `evaluate_fn`.
    failed_slice_indices: Slice indices marked as failing by `evaluate_fn`,
      combined with slices that raised a slice-down
      `jax.errors.JaxRuntimeError`.
    results: Mapping from each completed slice index to the value returned by
      `probe_fn`.
    errors: Mapping from each failed slice index to the caught slice-down
      `jax.errors.JaxRuntimeError`.
  """

  passed_slice_indices: frozenset[int]
  failed_slice_indices: frozenset[int]
  results: Mapping[int, _T]
  errors: Mapping[int, jax.errors.JaxRuntimeError]


def run_preflight(
    probe_fn: Callable[[Sequence[jax.Device]], _T],
    evaluate_fn: Callable[[Mapping[int, _T]], tuple[Set[int], Set[int]]],
    *,
    slice_to_devices: Mapping[int, Sequence[jax.Device]] | None = None,
) -> PreflightResult[_T]:
  """Runs `probe_fn` concurrently on each slice and evaluates the results.

  Each slice executes in its own thread with its first device set as the
  thread-local default device and the thread-local JAX mesh cleared. Slice-down
  `jax.errors.JaxRuntimeError` failures (per
  `elastic.is_error_due_to_slice_down`) are recorded in `errors` and included in
  `failed_slice_indices`; all other exceptions are re-raised.

  Args:
    probe_fn: Callable receiving a slice's device sequence and returning an
      arbitrary per-slice measurement.
    evaluate_fn: Callable receiving the mapping from completed slice index to
      `probe_fn` output and returning `(passed_slice_indices,
      failed_slice_indices)` partitioning the completed slice indices. Not
      called when every slice fails with a slice-down error.
    slice_to_devices: Mapping from slice index to its devices. Defaults to
      `elastic.get_slice_to_devices(jax.devices())`.

  Returns:
    A `PreflightResult` with passing and failing slice indices, per-slice
    probe outputs, and caught slice-down errors.

  Raises:
    ValueError: If `slice_to_devices` is empty, contains an empty device list,
      or `evaluate_fn` does not partition the completed slice indices cleanly.
  """
  if slice_to_devices is None:
    slice_to_devices = elastic.get_slice_to_devices(jax.devices())
  if not slice_to_devices:
    raise ValueError("slice_to_devices must contain at least one slice.")
  for slice_index, devices in slice_to_devices.items():
    if not devices:
      raise ValueError(f"Slice {slice_index} must contain at least one device.")

  fatal_error = threading.Event()
  lock = threading.Lock()
  results: dict[int, _T] = {}
  errors: dict[int, jax.errors.JaxRuntimeError] = {}

  def _run_slice(slice_index: int, devices: Sequence[jax.Device]) -> None:
    if fatal_error.is_set():
      return
    try:
      with jax.default_device(devices[0]), jax.set_mesh(None):
        value = probe_fn(devices)
    except jax.errors.JaxRuntimeError as error:
      if not elastic.is_error_due_to_slice_down(error, log_traceback=False):
        fatal_error.set()
        raise
      _logger.warning(
          "Preflight slice %d failed with slice-down error: %s",
          slice_index,
          error,
      )
      with lock:
        errors[slice_index] = error
      return
    except BaseException:
      fatal_error.set()
      raise
    with lock:
      results[slice_index] = value

  with concurrent.futures.ThreadPoolExecutor(
      max_workers=len(slice_to_devices)
  ) as executor:
    futures = [
        executor.submit(_run_slice, slice_index, devices)
        for slice_index, devices in slice_to_devices.items()
    ]
    for future in futures:
      future.result()

  ordered_results = {i: results[i] for i in slice_to_devices if i in results}
  ordered_errors = {i: errors[i] for i in slice_to_devices if i in errors}
  if ordered_results:
    raw_passed, raw_failed = evaluate_fn(
        types.MappingProxyType(ordered_results)
    )
    passed = frozenset(raw_passed)
    evaluated_failed = frozenset(raw_failed)
    if not passed.isdisjoint(evaluated_failed):
      raise ValueError(
          "evaluate_fn returned overlapping passed and failed slice indices:"
          f" {sorted(passed & evaluated_failed)}."
      )
    if passed | evaluated_failed != ordered_results.keys():
      raise ValueError(
          "evaluate_fn must classify every completed slice index exactly once;"
          f" expected {sorted(ordered_results)}, got passed={sorted(passed)},"
          f" failed={sorted(evaluated_failed)}."
      )
  else:
    passed = frozenset()
    evaluated_failed = frozenset()

  return PreflightResult(
      passed_slice_indices=passed,
      failed_slice_indices=evaluated_failed | ordered_errors.keys(),
      results=types.MappingProxyType(ordered_results),
      errors=types.MappingProxyType(ordered_errors),
  )


def run_step_time_preflight(
    make_step: Callable[[Sequence[jax.Device]], Callable[[], Any]],
    *,
    slice_to_devices: Mapping[int, Sequence[jax.Device]] | None = None,
    num_steps: int = 10,
    warmup_steps: int = 1,
    max_step_time_ratio: float = 1.15,
) -> PreflightResult[tuple[float, ...]]:
  """Times synchronized per-slice steps and fails slices slower than median.

  Each slice executes `warmup_steps` unmeasured calls, synchronizes on a barrier
  so timed steps overlap, and records `num_steps - warmup_steps` wall-clock
  durations in seconds using `jax.block_until_ready` and `time.perf_counter`. A
  slice fails if its median timed step exceeds
  `cross_slice_median * max_step_time_ratio` or if it hits a slice-down error.

  Args:
    make_step: Callable receiving a slice's device sequence and returning a
      zero-argument callable that executes one step on that slice.
    slice_to_devices: Mapping from slice index to its devices. Defaults to
      `elastic.get_slice_to_devices(jax.devices())`.
    num_steps: Total steps executed per slice, including warmup.
    warmup_steps: Leading unmeasured steps executed before the timing barrier.
    max_step_time_ratio: Maximum allowed ratio of a slice's median timed step to
      the cross-slice median step time. Must be finite and `>= 1.0`.

  Returns:
    A `PreflightResult` whose `results` map each completed slice index to its
    tuple of timed step durations in seconds.

  Raises:
    ValueError: If any argument is outside its valid domain.
  """
  if num_steps < 1:
    raise ValueError(f"num_steps must be at least 1, got {num_steps}.")
  if warmup_steps < 0 or warmup_steps >= num_steps:
    raise ValueError(
        f"warmup_steps must be in [0, {num_steps}), got {warmup_steps}."
    )
  if not math.isfinite(max_step_time_ratio) or max_step_time_ratio < 1.0:
    raise ValueError(
        "max_step_time_ratio must be finite and >= 1.0, got"
        f" {max_step_time_ratio}."
    )
  resolved = (
      elastic.get_slice_to_devices(jax.devices())
      if slice_to_devices is None
      else slice_to_devices
  )
  start_barrier = threading.Barrier(max(len(resolved), 1))
  fatal_error = threading.Event()

  def _probe(devices: Sequence[jax.Device]) -> tuple[float, ...]:
    try:
      step_fn = make_step(devices)
      for _ in range(warmup_steps):
        if fatal_error.is_set():
          return ()
        jax.block_until_ready(step_fn())
      try:
        start_barrier.wait()
      except threading.BrokenBarrierError:
        if fatal_error.is_set():
          return ()
      step_times = []
      for _ in range(num_steps - warmup_steps):
        if fatal_error.is_set():
          return ()
        start_time = time.perf_counter()
        jax.block_until_ready(step_fn())
        step_times.append(time.perf_counter() - start_time)
      return tuple(step_times)
    except jax.errors.JaxRuntimeError as error:
      if not elastic.is_error_due_to_slice_down(error, log_traceback=False):
        fatal_error.set()
      start_barrier.abort()
      raise
    except BaseException:
      fatal_error.set()
      start_barrier.abort()
      raise

  def _evaluate(
      results: Mapping[int, tuple[float, ...]],
  ) -> tuple[frozenset[int], frozenset[int]]:
    medians = {
        slice_index: statistics.median(times)
        for slice_index, times in results.items()
    }
    median_step = statistics.median(medians.values())
    threshold = median_step * max_step_time_ratio
    passed = frozenset(
        idx for idx, value in medians.items() if value <= threshold
    )
    failed = frozenset(
        idx for idx, value in medians.items() if value > threshold
    )
    _logger.info(
        "Step-time preflight: passed=%s, failed=%s, median=%.6fs,"
        " threshold=%.6fs.",
        sorted(passed),
        sorted(failed),
        median_step,
        threshold,
    )
    return passed, failed

  return run_preflight(_probe, _evaluate, slice_to_devices=resolved)
