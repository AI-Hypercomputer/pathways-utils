# Copyright 2025 Google LLC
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

from collections.abc import Callable, Mapping, Sequence, Set
import functools
import logging
import threading
from typing import Any, TypeAlias, TypeVar
import warnings

import jax
from pathwaysutils.elastic import elastic


_logger = logging.getLogger(__name__)


class ElasticRuntimeError(RuntimeError):
  """Error raised when elasticity cannot continue."""


class ScaleUpSignalError(Exception):
  """Signals that the workload is ready to scale up.

  This exception should be raised by user code when it detects that new hardware
  is available and it wants to restart computation to make use of it.
  Raising this exception will interrupt the current computation and cause the
  elasticity manager to retry it with an updated slice configuration that
  includes the new hardware.
  """


_F = TypeVar("_F", bound=Callable[..., Any])
RetryPolicy: TypeAlias = Callable[[int, Exception], bool]


def _group_replicas(
    healthy_slices: Set[int],
    previous_replicas: tuple[tuple[int, ...], ...],
    num_slices_per_replica: int,
) -> tuple[tuple[tuple[int, ...], ...], frozenset[int]]:
  """Partitions healthy slices into disjoint replicas of size `num_slices_per_replica`."""
  healthy = set(healthy_slices)
  intact: list[tuple[int, ...]] = []
  claimed: set[int] = set()
  for replica in previous_replicas:
    if (
        len(replica) == num_slices_per_replica
        and all(s in healthy and s not in claimed for s in replica)
    ):
      intact.append(replica)
      claimed.update(replica)

  remaining = sorted(healthy - claimed)
  usable_count = (
      len(remaining) // num_slices_per_replica
  ) * num_slices_per_replica
  formed = [
      tuple(remaining[i : i + num_slices_per_replica])
      for i in range(0, usable_count, num_slices_per_replica)
  ]
  spares = frozenset(remaining[usable_count:])
  replicas = tuple(sorted((*intact, *formed), key=lambda r: r[0]))
  return replicas, spares


def _elastic_event_cleanup() -> None:
  """Stops any ongoing JAX profiler trace."""
  try:
    _logger.info("Cleaning up any ongoing traces")
    jax.profiler.stop_trace()
  except (RuntimeError, ValueError):
    _logger.info("No ongoing traces to clean up")
  except Exception:
    _logger.exception("Error cleaning up ongoing traces")
    raise


class ElasticRetryLimit:
  """A retry callback that limits the number of attempts."""

  def __init__(self, max_attempts: int):
    if max_attempts <= 0:
      raise ValueError("max_attempts must be positive.")
    self.max_attempts = max_attempts

  def __call__(self, attempt: int, error: Exception) -> bool:
    del error  # Unused
    return attempt < self.max_attempts


class Manager:
  """Utility class for elastic training.

  Attributes:
    slice_to_devices: A mapping from slice index to a sequence of `jax.Device`
      objects for that slice.
    all_slice_indices: A set of all possible slice indices in the allocation.
    active_slice_indices: A set of indices of the slices currently participating
      in the JAX computation mesh.
    inactive_slice_indices: A set of indices of the slices in the allocation
      that are not currently participating in the JAX computation mesh (e.g.
      because they are down or have not joined yet).
    available_inactive_slices: A set of indices of the inactive slices that
      have been detected as up and healthy by the background monitor thread,
      but have not yet been joined to the active JAX computation mesh.
  """

  slice_to_devices: Mapping[int, Sequence[jax.Device]]
  all_slice_indices: Set[int]
  active_slice_indices: Set[int]
  inactive_slice_indices: Set[int]
  available_inactive_slices: Set[int]
  _num_slices_per_replica: int
  _lock: threading.Lock
  _state_version: int
  _active_replicas: tuple[tuple[int, ...], ...]
  _active_slice_indices: frozenset[int]
  _available_inactive_slices: frozenset[int]
  _stop_event: threading.Event | None
  _monitor_thread: threading.Thread | None

  def __init__(
      self,
      devices: Sequence[jax.Device] | None = None,
      *,
      num_slices_per_replica: int = 1,
  ) -> None:
    """Initializes the manager.

    Args:
      devices: The devices to use. If None, jax.devices() is used.
      num_slices_per_replica: Number of whole slices grouped into each replica.
        Must be a positive integer.
    """
    if (
        isinstance(num_slices_per_replica, bool)
        or not isinstance(num_slices_per_replica, int)
        or num_slices_per_replica < 1
    ):
      raise ValueError("num_slices_per_replica must be a positive integer.")
    if devices is None:
      devices = jax.devices()
    self.slice_to_devices = elastic.get_slice_to_devices(devices)
    if 0 < len(self.slice_to_devices) < num_slices_per_replica:
      raise ValueError(
          f"Total slice count ({len(self.slice_to_devices)}) is smaller than"
          f" num_slices_per_replica ({num_slices_per_replica})."
      )
    if num_slices_per_replica > 1 and self.slice_to_devices:
      slice_sizes = {len(devs) for devs in self.slice_to_devices.values()}
      if len(slice_sizes) > 1:
        raise ValueError(
            "All slices must have the same number of devices when"
            " num_slices_per_replica > 1."
        )

    self._num_slices_per_replica = num_slices_per_replica
    self._lock = threading.Lock()
    self._state_version = 0
    self.all_slice_indices = frozenset(self.slice_to_devices.keys())

    self._active_replicas = ()
    self._active_slice_indices = frozenset()
    self.inactive_slice_indices = self.all_slice_indices
    self._available_inactive_slices = frozenset()

    healthy_slices = elastic.get_active_slice_indices(
        slice_to_devices=self.slice_to_devices
    )
    self._set_healthy_slices(healthy_slices)

    self._stop_event = None
    self._monitor_thread = None

  def _set_healthy_slices(self, healthy_slices: Set[int]) -> None:
    """Groups healthy slices into replicas and publishes state atomically."""
    with self._lock:
      replicas, spares = _group_replicas(
          healthy_slices, self._active_replicas, self._num_slices_per_replica
      )
      self._active_replicas = replicas
      self._active_slice_indices = frozenset(
          slice_index for replica in replicas for slice_index in replica
      )
      self.inactive_slice_indices = (
          self.all_slice_indices - self._active_slice_indices
      )
      self._available_inactive_slices = spares
      self._state_version += 1

  def start_monitoring(self, poll_interval: float | int = 10) -> None:
    """Starts the background monitor thread.

    Args:
      poll_interval: The number of seconds to wait between activity checks.
    """
    if self._monitor_thread is not None and self._monitor_thread.is_alive():
      _logger.warning("Monitor thread is already running.")
      return

    self._stop_event = threading.Event()
    self._monitor_thread = threading.Thread(
        target=self._monitor_new_slices,
        args=(self._stop_event, poll_interval),
        daemon=True,
    )
    self._monitor_thread.start()
    _logger.info("Elastic monitor thread started with interval %s.", poll_interval)

  def close(self) -> None:
    """Stops the background monitor thread."""
    if self._stop_event is not None:
      self._stop_event.set()
    if self._monitor_thread is not None:
      _logger.info("Closing manager, waiting for monitor thread to stop...")
      try:
        self._monitor_thread.join(timeout=5)
        if self._monitor_thread.is_alive():
          _logger.warning(
              "Elastic monitor thread failed to stop within 5s timeout."
          )
      except RuntimeError as e:
        if "cannot join thread" in str(e):
          pass
        else:
          raise
      finally:
        self._monitor_thread = None
        self._stop_event = None

  @property
  def num_slices_per_replica(self) -> int:
    """The number of whole slices grouped into each replica."""
    return self._num_slices_per_replica

  @functools.cached_property
  def total_slice_count(self) -> int:
    """The total number of slices."""
    return len(self.slice_to_devices)

  @property
  def total_replica_count(self) -> int:
    """The total number of complete replicas in the allocation."""
    return self.total_slice_count // self._num_slices_per_replica

  @property
  def active_replicas(self) -> tuple[tuple[int, ...], ...]:
    """The indices of active slices grouped into disjoint replicas."""
    with self._lock:
      return self._active_replicas

  @property
  def active_replica_count(self) -> int:
    """The number of active replicas."""
    return len(self.active_replicas)

  @property
  def default_device(self) -> jax.Device:
    """The device that should be set to the default device.

    This will be the first device of the first replica in `active_replicas`.
    """
    replicas = self.active_replicas
    if not replicas:
      raise ValueError("No active slices")
    return self.slice_to_devices[replicas[0][0]][0]

  @property
  def active_slice_indices(self) -> frozenset[int]:
    """The indices of active slices."""
    with self._lock:
      return self._active_slice_indices

  @active_slice_indices.setter
  def active_slice_indices(self, value: Set[int]) -> None:
    normalized = frozenset(value)
    with self._lock:
      replicas, spares = _group_replicas(
          normalized, self._active_replicas, self._num_slices_per_replica
      )
      if spares:
        raise ValueError(
            f"active_slice_indices length ({len(normalized)}) must be divisible"
            f" by num_slices_per_replica ({self._num_slices_per_replica})."
        )
      self._active_replicas = replicas
      self._active_slice_indices = normalized
      self.inactive_slice_indices = (
          self.all_slice_indices - self._active_slice_indices
      )
      self._available_inactive_slices = frozenset(
          self._available_inactive_slices - self._active_slice_indices
      )
      self._state_version += 1

  @property
  def active_slice_count(self) -> int:
    """The number of active slices."""
    return len(self.active_slice_indices)

  @property
  def available_inactive_slices(self) -> frozenset[int]:
    """The indices of healthy inactive slices outside the active mesh."""
    with self._lock:
      return self._available_inactive_slices

  @available_inactive_slices.setter
  def available_inactive_slices(self, value: Set[int]) -> None:
    with self._lock:
      self._available_inactive_slices = frozenset(value)
      self._state_version += 1

  @property
  def available_replica_count(self) -> int:
    """The number of complete replicas available among inactive slices."""
    return len(self.available_inactive_slices) // self._num_slices_per_replica

  @property
  def can_scale_up(self) -> bool:
    """Whether enough healthy inactive slices are available to add a replica."""
    return self.available_replica_count > 0

  @property
  def spare_slice_indices(self) -> frozenset[int]:
    """The trailing healthy inactive slices that cannot form a full replica."""
    avail = self.available_inactive_slices
    k = self._num_slices_per_replica
    return frozenset(sorted(avail)[(len(avail) // k) * k :])

  @property
  def active_devices(self) -> list[jax.Device]:
    """The devices belonging to the active slices, ordered by active replica."""
    replicas = self.active_replicas
    return [
        device
        for replica in replicas
        for slice_index in replica
        for device in self.slice_to_devices[slice_index]
    ]

  def scale_by_active_slices(self, x: int | float) -> int | float:
    """Scale x by the number of active slices."""
    if isinstance(x, int):
      quotient, remainder = divmod(
          x * self.active_slice_count, self.total_slice_count
      )
      if remainder:
        raise ValueError(
            f"Cannot scale {x=} by active slices because it will result in a "
            f"remainder of {remainder=}."
        )
      return quotient
    elif isinstance(x, float):
      return x * self.active_slice_count / self.total_slice_count
    else:
      raise ValueError(f"Unsupported type: {type(x)=}")

  def scale_by_active_replicas(self, x: int | float) -> int | float:
    """Scales `x` by `active_replica_count / total_replica_count`."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
      raise ValueError(f"Unsupported type: {type(x)=}")
    total = self.total_replica_count
    if total == 0:
      raise ValueError("Cannot scale when total_replica_count is 0.")
    active = self.active_replica_count
    if isinstance(x, int):
      quotient, remainder = divmod(x * active, total)
      if remainder:
        raise ValueError(
            f"Cannot scale {x=} by active replicas because it results in a"
            f" remainder of {remainder=}."
        )
      return quotient
    return x * active / total

  def _check_inactive_slices(self) -> None:
    """Checks inactive slices and updates available_inactive_slices."""
    with self._lock:
      version = self._state_version
      inactive = self.inactive_slice_indices
      if not inactive:
        _logger.debug("No inactive slices to check.")
        if self._available_inactive_slices:
          self._available_inactive_slices = frozenset()
        return
      inactive_slice_to_devices = {
          i: self.slice_to_devices[i] for i in inactive
      }

    _logger.debug("Now checking inactive slices %s", inactive)
    found_slices = elastic.get_active_slice_indices(
        inactive_slice_to_devices
    )

    _logger.debug(
        "Found available and inactive slices %s", found_slices
    )

    with self._lock:
      if version != self._state_version:
        return
      updated = frozenset(found_slices - self._active_slice_indices)
      if updated != self._available_inactive_slices:
        _logger.info(
            "Newly available but inactive slices %s", updated
        )
        self._available_inactive_slices = updated

  def _monitor_new_slices(
      self, stop_event: threading.Event, poll_interval: float | int
  ) -> None:
    """Monitors for new slices and updates available_inactive_slices."""
    _logger.info("Elastic monitor thread started.")
    try:
      while not stop_event.wait(poll_interval):
        try:
          self._check_inactive_slices()
        except Exception:  # pylint: disable=broad-exception-caught
          _logger.exception("Error in monitor thread loop")
    except BaseException as e:
      _logger.critical(
          "Catastrophic error in monitor thread, thread is dying!",
          exc_info=True,
      )
      raise
    finally:
      _logger.info("Elastic monitor thread stopped.")

  def elastic_retry(
      self,
      # TODO: b/523384843 - Remove max_retries parameter.
      max_retries: int | None = None,
      minimum_slice_count: int | None = None,
      poll_interval: float | int = 10,
      timeout: float | None = None,
      pre_callback: Callable[..., Any] | None = None,
      on_elastic_event_callback: Callable[..., Any] | None = None,
      retry_policy: RetryPolicy | None = None,
      minimum_replica_count: int | None = None,
  ) -> Callable[[_F], _F]:
    """Retries a function with elasticity fault tolerance.

    This decorator wraps a function to automatically retry execution in case of
    `jax.errors.JaxRuntimeError` caused by slice down events. It waits for
    `minimum_slice_count` active slices before each attempt.

    If `minimum_slice_count` is not met, the function will wait until at least
    `minimum_slice_count` slices are active before execution. If
    `minimum_slice_count` is None, it defaults to the total number of slices
    (i.e., it waits for all slices to be active).

    When `minimum_slice_count` is less than the total number of slices, a
    background thread will monitor for newly joined inactive slices and populate
    `self.available_inactive_slices`. User code can check this set (e.g. at step
    boundaries) and raise a `ScaleUpSignalError` to gracefully interrupt the
    current execution and trigger a retry with the expanded hardware.

    On an elastic event the arrays of the failed attempt are not deleted
    explicitly; JAX frees them once the attempt has unwound and nothing
    references them anymore. The wrapped function and the callbacks must not
    keep references to them, or the memory stays allocated during the next
    attempt.

    Each attempt also makes `self.default_device` the process-wide default
    device, so work on other threads avoids slices that are down. The previous
    value is restored when the wrapped function exits.

    Often, the function will dispatch JAX operations and wait for them to
    complete while creating a log message. If using Python logging, it is
    recommended to set `logging.raiseExceptions=True` to ensure that the
    `jax.errors.JaxRuntimeError` is not silently ignored within the logging
    call.

    Args:
      max_retries: The maximum number of times to retry the function.
        Deprecated: Use `retry_policy` instead.
        TODO: b/523384843 - Remove max_retries parameter.
      minimum_slice_count: The minimum number of slices required to run the
        function. If None, defaults to the total number of slices.
      poll_interval: The number of seconds to wait between activity checks.
        Defaults to 10 seconds.
      timeout: The maximum number of seconds to wait for slices to become active
        before each retry attempt. If None, there is no timeout.
      pre_callback: A callback to call before the function is attempted.
      on_elastic_event_callback: A callback to call after an elastic failure
        occurs.
      retry_policy: A policy (callable) to determine if a retry should be
        attempted. It accepts the attempt number (1-indexed) and the exception
        that triggered the retry. If it returns False, no more retries are
        attempted. If neither `retry_policy` nor `max_retries` is specified, it
        defaults to unlimited retries.
      minimum_replica_count: The minimum number of complete replicas required to
        run the function. Mutually exclusive with `minimum_slice_count`. If both
        are None, defaults to `total_replica_count`.

    Returns:
      A decorator that retries the wrapped function.

    Raises:
      ElasticRuntimeError: If all retry attempts fail.
      Exception: Any other exception raised by the wrapped function that is not
        due to a slice down event.
    """
    if minimum_slice_count is not None and minimum_replica_count is not None:
      raise ValueError(
          "Cannot specify both minimum_slice_count and minimum_replica_count."
      )
    if minimum_replica_count is not None:
      if (
          isinstance(minimum_replica_count, bool)
          or not isinstance(minimum_replica_count, int)
          or minimum_replica_count < 1
      ):
        raise ValueError("minimum_replica_count must be positive.")
      if minimum_replica_count > self.total_replica_count:
        raise ValueError(
            f"minimum_replica_count ({minimum_replica_count}) exceeds"
            f" total_replica_count ({self.total_replica_count})."
        )
      target_slice_count = minimum_replica_count * self._num_slices_per_replica
    elif minimum_slice_count is not None:
      if self._num_slices_per_replica > 1:
        raise ValueError(
            "Use minimum_replica_count instead of minimum_slice_count when"
            " num_slices_per_replica > 1."
        )
      target_slice_count = minimum_slice_count
    else:
      target_slice_count = (
          self.total_replica_count * self._num_slices_per_replica
      )

    if max_retries is not None:
      warnings.warn(
          "`max_retries` is deprecated. Please use `retry_policy` instead.",
          DeprecationWarning,
          stacklevel=2,
      )
      if retry_policy is not None:
        raise ValueError("Cannot specify both max_retries and retry_policy.")
      if max_retries <= 0:
        raise ValueError("max_retries must be positive.")
      retry_policy = ElasticRetryLimit(max_retries)
    elif retry_policy is None:
      # Default to unlimited retries if neither parameter is supplied.
      retry_policy = lambda attempt, error: True

    def decorator(func: _F) -> _F:
      @functools.wraps(func)
      def wrapper(*args: Any, **kwargs: Any) -> Any:
        self.start_monitoring(poll_interval)

        def attempt_execution(attempt: int) -> Any:
          _logger.info("Elastic attempt %d", attempt)
          healthy_slices = elastic.wait_for_slices(
              slice_count=target_slice_count,
              slice_to_devices=self.slice_to_devices,
              poll_interval=poll_interval,
              timeout=timeout,
          )
          self._set_healthy_slices(healthy_slices)
          # Set both defaults to a device of an active slice. The process-wide
          # default covers threads that libraries run work on, which do not see
          # thread-local defaults. The thread-local default covers this thread,
          # because a thread-local default set by the caller takes precedence
          # over the process-wide default.
          default_device = self.default_device
          jax.config.update("jax_default_device", default_device)
          with jax.default_device(default_device):
            if pre_callback is not None:
              pre_callback()
            return func(*args, **kwargs)

        def handle_scale_up_error(attempt: int, error: ScaleUpSignalError) -> None:
          _logger.info("Scale up requested.")
          _elastic_event_cleanup()
          # Reset available_inactive_slices before retry callback and next attempt.
          self.available_inactive_slices = frozenset()

          if on_elastic_event_callback is not None:
            on_elastic_event_callback()

          if not retry_policy(attempt, error):
            _logger.info("Retry policy rejected retry after ScaleUpSignalError.")
            raise ElasticRuntimeError(
                f"Elastic attempt {attempt} failed."
            ) from error

        def handle_slice_down_error(
            attempt: int, error: jax.errors.JaxRuntimeError
        ) -> None:
          if not elastic.is_error_due_to_slice_down(error):
            raise

          _logger.exception("Elastic event detected")
          _elastic_event_cleanup()
          # Reset available_inactive_slices on slice-down failure before retry.
          self.available_inactive_slices = frozenset()

          if on_elastic_event_callback is not None:
            on_elastic_event_callback()

          if not retry_policy(attempt, error):
            _logger.info(
                "Retry policy rejected retry after jax.errors.JaxRuntimeError."
            )
            raise ElasticRuntimeError(
                f"Elastic attempt {attempt} failed."
            ) from error

        # Restored when the elastic run ends. If the caller set a thread-local
        # default device, this reads that instead of the process-wide default,
        # so the restore overwrites the process-wide default with it.
        previous_default_device = jax.config.jax_default_device
        try:
          attempt = 1
          while True:
            try:
              return attempt_execution(attempt)
            except ScaleUpSignalError as error:
              handle_scale_up_error(attempt, error)
            except jax.errors.JaxRuntimeError as error:
              handle_slice_down_error(attempt, error)
            attempt += 1
        finally:
          jax.config.update("jax_default_device", previous_default_device)
          self.close()

      return wrapper  # pyrefly: ignore[bad-return]

    return decorator

  def pause_resume(
      self,
      max_retries: int,
      poll_interval: float | int = 10,
      timeout: float | None = None,
      pre_callback: Callable[..., Any] | None = None,
      on_elastic_event_callback: Callable[..., Any] | None = None,
  ) -> Callable[[_F], _F]:
    """Retries a function with pause/resume fault tolerance.

    DEPRECATED: Use `elastic_retry` instead.

    Args:
      max_retries: The maximum number of times to retry the function.
      poll_interval: The number of seconds to wait between activity checks.
        Defaults to 10 seconds.
      timeout: The maximum number of seconds to wait for slices to become active
        before each retry attempt. If None, there is no timeout.
      pre_callback: A callback to call before the function is attempted.
      on_elastic_event_callback: A callback to call after an elastic failure
        occurs.

    Returns:
      A decorator that retries the wrapped function.
    """
    warnings.warn(
        "`pause_resume` is deprecated. Please use `elastic_retry` instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    if max_retries <= 0:
      raise ValueError("max_retries must be positive.")
    return self.elastic_retry(
        minimum_slice_count=None,
        poll_interval=poll_interval,
        timeout=timeout,
        pre_callback=pre_callback,
        on_elastic_event_callback=on_elastic_event_callback,
        retry_policy=ElasticRetryLimit(max_retries),
    )

  def replica_resize(
      self,
      max_resizes: int,
      poll_interval: float = 10,
      pre_callback: Callable[..., Any] | None = None,
      on_elastic_event_callback: Callable[..., Any] | None = None,
  ) -> Callable[[_F], _F]:
    """Retries a function with replica/resize fault tolerance.

    DEPRECATED: Use `elastic_retry` instead.

    Args:
      max_resizes: The maximum number of times to retry the function after
        resizing the replica count.
      poll_interval: The number of seconds to wait between active slice checks.
        Defaults to 10 seconds.
      pre_callback: A callback to call before the function is attempted.
      on_elastic_event_callback: A callback to call after an elastic failure
        occurs.

    Returns:
      A decorator that retries the wrapped function.
    """
    warnings.warn(
        "`replica_resize` is deprecated. Please use `elastic_retry` instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    if max_resizes <= 0:
      raise ValueError("max_resizes must be positive.")
    return self.elastic_retry(
        minimum_replica_count=1,
        poll_interval=poll_interval,
        pre_callback=pre_callback,
        on_elastic_event_callback=on_elastic_event_callback,
        retry_policy=ElasticRetryLimit(max_resizes),
    )
