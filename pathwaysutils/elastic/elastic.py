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
"""Elasticity manager.

This class provides a utility for elastic training. It provides a decorator that
retries a function in case of `jax.errors.JaxRuntimeError` caused by slice down
events. It also provides a utility for waiting for slices to become active.
"""

from abc import ABC, abstractmethod
import collections
from collections.abc import Callable, Mapping, Sequence, Set
import concurrent.futures
import logging
import time

import jax
import jax.numpy as jnp
import numpy as np
from pathwaysutils import lru_cache
from pathwaysutils.debug import timing


_logger = logging.getLogger(__name__)

_SIMPLE_EXECUTION_TEST_VALUE = 100
_PROBE_INPUT = np.int32(_SIMPLE_EXECUTION_TEST_VALUE - 1)
_PROBE_CACHE_MAXSIZE = 1024
_MAX_PROBE_WORKERS = 32
_SLICE_HEALTH_AXIS = "_pathways_slice_health_axis"
_ELASTIC_DOWN_ERROR_TYPES = frozenset([
    "DATA_LOSS",
])
_ELASTIC_DOWN_ADDITIONAL_ERROR_TYPES = frozenset([
    "DEADLINE_EXCEEDED",
    "NOT_FOUND",
    "INTERNAL",
])


def _slice_health_psum(x: jax.Array) -> jax.Array:
  """Adds 1 per device and reduces across the slice to force live compute."""
  return jax.lax.psum(x + jnp.int32(1), _SLICE_HEALTH_AXIS)


@lru_cache.lru_cache(maxsize=_PROBE_CACHE_MAXSIZE)
def _build_slice_probe(
    devices: tuple[jax.Device, ...],
) -> Callable[..., jax.Array]:
  """Builds and caches a scalar psum probe for a slice device tuple."""
  mesh = jax.sharding.Mesh(np.array(devices), (_SLICE_HEALTH_AXIS,))
  replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
  mapped = jax.shard_map(
      _slice_health_psum,
      mesh=mesh,
      in_specs=jax.sharding.PartitionSpec(),
      out_specs=jax.sharding.PartitionSpec(),
      check_vma=False,
  )
  return jax.jit(mapped, in_shardings=replicated, out_shardings=replicated)


class SliceHealthChecker(ABC):
  """Base class for slice health checkers.

  Implementations must provide `dispatch` and `validate` methods.
  `dispatch` starts the health check operations, and `validate` waits for them
  and returns the active slice indices.
  """

  def __init__(self, slice_to_devices: Mapping[int, Sequence[jax.Device]]):
    self.slice_to_devices = slice_to_devices

  @abstractmethod
  def dispatch(self) -> None:
    """Dispatches the JAX operations in the background."""

  @abstractmethod
  def validate(self) -> Set[int]:
    """Blocks on results and returns the set of active slice indices.

    Returns:
      Set of active slice indices.
    """


class DefaultSliceHealthChecker(SliceHealthChecker):
  """Default implementation that checks each slice with a cached psum probe.

  It dispatches a cached static `shard_map` scalar sum (`x + 1` followed by
  `psum` across all devices in each slice) in parallel and prefetches one
  replicated scalar shard per slice asynchronously before reading values.
  """

  def _simple_execution(self, devices: Sequence[jax.Device]) -> jax.Array:
    if not devices:
      raise ValueError("No devices")

    # Clear any caller-thread mesh context so shard_map does not raise if a user
    # mesh is active on the calling thread.
    with jax.set_mesh(None):
      return _build_slice_probe(tuple(devices))(_PROBE_INPUT)

  def _is_slice_down_error(
      self, stage: str, slice_index: int, error: jax.errors.JaxRuntimeError
  ) -> bool:
    _logger.debug(
        "Caught JaxRuntimeError in %s for slice_index=%s: %s",
        stage,
        slice_index,
        error,
    )
    return is_error_due_to_slice_down(error, log_traceback=False)

  def _dispatch_slice(
      self, slice_index: int, devices: Sequence[jax.Device]
  ) -> tuple[int, jax.Array | None]:
    try:
      return slice_index, self._simple_execution(devices)
    except jax.errors.JaxRuntimeError as error:
      if not self._is_slice_down_error("dispatch", slice_index, error):
        raise
      return slice_index, None

  def dispatch(self) -> None:
    if not self.slice_to_devices:
      self.results = {}
      return
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(len(self.slice_to_devices), _MAX_PROBE_WORKERS)
    ) as executor:
      dispatched = list(
          executor.map(
              lambda item: self._dispatch_slice(*item),
              self.slice_to_devices.items(),
          )
      )
    self.results = {
        slice_index: result
        for slice_index, result in dispatched
        if result is not None
    }

  def validate(self) -> Set[int]:
    pending = []
    for slice_index, x in self.results.items():
      try:
        scalar = x.addressable_data(0) if isinstance(x, jax.Array) else x
        if isinstance(scalar, jax.Array):
          scalar.copy_to_host_async()
        pending.append((slice_index, scalar))
      except jax.errors.JaxRuntimeError as error:
        if not self._is_slice_down_error("prefetch", slice_index, error):
          raise

    active_slice_indices = set()
    for slice_index, scalar in pending:
      expected = (
          len(self.slice_to_devices[slice_index]) * _SIMPLE_EXECUTION_TEST_VALUE
      )
      try:
        actual = int(scalar)
        if actual == expected:
          active_slice_indices.add(slice_index)
        else:
          msg = (
              f"Error with _simple_execution for slice_index={slice_index}. "
              f"Expected: {expected!r}, Actual: {actual!r}"
          )
          _logger.error("%s", msg)
          raise ValueError(msg)
      except jax.errors.JaxRuntimeError as error:
        if not self._is_slice_down_error("validate", slice_index, error):
          raise
    return frozenset(active_slice_indices)


def get_slice_to_devices(
    devices: Sequence[jax.Device],
) -> Mapping[int, Sequence[jax.Device]]:
  """Returns the mapping from slice index to devices."""
  slice_to_devices = collections.defaultdict(list)
  for d in devices:
    slice_to_devices[d.slice_index].append(d)
  return dict(slice_to_devices)


@timing.timeit
def get_active_slice_indices(
    slice_to_devices: Mapping[int, Sequence[jax.Device]] | None = None,
    checker: SliceHealthChecker | None = None,
) -> Set[int]:
  """Returns the set of active slices indices.

  Args:
    slice_to_devices: A mapping from slice index to devices. If None,
      `get_slice_to_devices(jax.devices())` is used to gather all available
      devices and group them by slice.
    checker: A SliceHealthChecker instance. If None, DefaultSliceHealthChecker
      is used.

  Returns:
    A set of integers representing the indices of the active slices.
  """
  if slice_to_devices is None:
    _logger.debug("slice_to_devices is None. Getting from jax.devices().")
    slice_to_devices = get_slice_to_devices(tuple(jax.devices()))

  if checker is None:
    checker = DefaultSliceHealthChecker(slice_to_devices)

  _logger.debug(
      "Getting active slice indices for slices: %s",
      sorted(list(slice_to_devices.keys())),
  )

  checker.dispatch()
  return checker.validate()


def wait_for_slices(
    slice_count: int | None = None,
    poll_interval: float | int = 10,
    timeout: float | int | None = None,
    slice_to_devices: Mapping[int, Sequence[jax.Device]] | None = None,
    checker: SliceHealthChecker | None = None,
) -> Set[int]:
  """Waits until after at least `slice_count` slices become active.

  Args:
    slice_count: The number of slices to wait for. If None, defaults to the
      total number of slices.
    poll_interval: The minimum number of seconds to wait between availability
      checks. If the check takes longer than this, the next check will start
      immediately after the current check completes. Defaults to 10 seconds.
    timeout: The maximum number of seconds to wait. If None, there is no
      timeout.
    slice_to_devices: A mapping from slice index to devices. If None,
      `get_slice_to_devices(jax.devices())` is used.
    checker: A SliceHealthChecker instance to use for checking health.

  Returns:
    The active slice indices

  Raises:
    TimeoutError: If the timeout is reached before the slices become
      active.
  """
  if poll_interval < 0:
    raise ValueError(f"poll_interval must be non-negative, got {poll_interval}")
  if timeout is not None and timeout < 0:
    raise ValueError(f"timeout must be non-negative, got {timeout}")
  if slice_to_devices is None:
    _logger.debug("slice_to_devices is None. Getting from jax.devices().")
    slice_to_devices = get_slice_to_devices(jax.devices())

  if slice_count is None:
    _logger.debug("slice_count is None. Using len(slice_to_devices).")
    slice_count = len(slice_to_devices)

  _logger.info(
      "Waiting for %s slices. Poll interval: %s, Timeout: %s",
      slice_count,
      poll_interval,
      timeout,
  )
  start_time = time.time()

  while True:
    check_start_time = time.time()

    _logger.debug("Checking active slices...")
    active_slice_indices = get_active_slice_indices(slice_to_devices, checker)
    if len(active_slice_indices) >= slice_count:
      _logger.info(
          "Sufficient slices active: %s >= %s. Active indices: %s",
          len(active_slice_indices),
          slice_count,
          active_slice_indices,
      )
      return active_slice_indices

    _logger.info(
        "%s slices active. Wanting at least %s. Active indices: %s",
        len(active_slice_indices),
        slice_count,
        active_slice_indices,
    )

    time_to_sleep = max(0, poll_interval - (time.time() - check_start_time))

    if timeout is not None:
      elapsed_time = time.time() - start_time
      if elapsed_time + time_to_sleep >= timeout:
        raise TimeoutError(
            f"Timed out waiting for {slice_count} slices. Only"
            f" {len(active_slice_indices)} active after"
            f" {elapsed_time:.2f} seconds."
            f" Next check would occur after the timeout of {timeout}"
            " seconds."
        )

    if time_to_sleep > 0:
      _logger.debug("Sleeping for %.2f seconds.", time_to_sleep)

      time.sleep(time_to_sleep)


def is_error_due_to_slice_down(
    error: Exception, log_traceback: bool = True
) -> bool:
  """Returns True if the error is due to slice down.

  The error types that are considered due to slice down are
  jax.errors.JaxRuntimeError with the following error kind in the message:
  - DATA_LOSS
  - DEADLINE_EXCEEDED
  - NOT_FOUND
  - INTERNAL

  Args:
    error: The error to check.
    log_traceback: If True, log the traceback of the error.
  """
  error_due_to_slice_down = False
  traceback_logging_level = logging.DEBUG

  if isinstance(error, jax.errors.JaxRuntimeError):
    _logger.debug("Checking if JaxRuntimeError is due to slice down: %s", error)
    if any(
        error_type in str(error) for error_type in _ELASTIC_DOWN_ERROR_TYPES
    ):
      _logger.debug(
          "Caught an error due to slice down (matched"
          " _ELASTIC_DOWN_ERROR_TYPES)"
      )

      error_due_to_slice_down = True

    elif any(
        error_type in str(error)
        for error_type in _ELASTIC_DOWN_ADDITIONAL_ERROR_TYPES
    ):
      _logger.warning(
          "Caught an error that may or may not be due to slice down (matched"
          " _ELASTIC_DOWN_ADDITIONAL_ERROR_TYPES). This error will be treated"
          " as due to slice down."
      )
      traceback_logging_level = logging.WARNING

      error_due_to_slice_down = True

  if not error_due_to_slice_down and log_traceback:
    _logger.log(traceback_logging_level, "Error details:", exc_info=True)

  return error_due_to_slice_down
