"""Metrics collector for Shared Pathways Service."""

import atexit
import dataclasses
import logging
import threading
import time
from typing import Any, Dict
import uuid

try:
  # pylint: disable=g-import-not-at-top
  from google.api_core import exceptions
  from google.cloud import monitoring_v3
except ImportError:
  pass

_logger = logging.getLogger(__name__)


METRIC_PREFIX = "custom.googleapis.com/shared_pathways_service/"

_METRIC_NUM_ACTIVE_USERS = "num_active_users"
_METRIC_CAPACITY_IN_USE = "capacity_in_use"
_METRIC_ASSIGNMENT_TIME = "assignment_time"
_METRIC_NUM_SUCCESSFUL_REQS = "num_successful_reqs"
_METRIC_NUM_USERS_WAITING = "num_users_waiting"
_METRIC_REQUESTED_CAPACITY = "requested_capacity"
_METRIC_DESCRIPTORS = [
    {
        "name": _METRIC_NUM_ACTIVE_USERS,
        "description": "Number of active users at any given time",
        "value_type": "INT64",
        "unit": "1",
    },
    {
        "name": _METRIC_CAPACITY_IN_USE,
        "description": "Number of chips that are actively running workloads",
        "value_type": "INT64",
        "unit": "chips",
        "display_name": "Capacity (chips) in use",
    },
    {
        "name": _METRIC_ASSIGNMENT_TIME,
        "description": "Time to assign slice(s) to an incoming client",
        "value_type": "DOUBLE",
        "unit": "s",
        "display_name": "Capacity assignment time",
    },
    {
        "name": _METRIC_NUM_SUCCESSFUL_REQS,
        "description": (
            "Number of user requests that got capacity assignment successfully"
        ),
        "value_type": "INT64",
        "unit": "1",
        "display_name": "Successful capacity assignment requests",
    },
    {
        "name": _METRIC_NUM_USERS_WAITING,
        "description": "Number of users waiting for capacity",
        "value_type": "INT64",
        "unit": "1",
        "display_name": "Users waiting",
    },
    {
        "name": _METRIC_REQUESTED_CAPACITY,
        "description": "Number of chips requested by an incoming client",
        "value_type": "INT64",
        "unit": "chips",
        "display_name": "Requested capacity (chips)",
    },
]

# Maximum number of times to try sending a metric point before dropping it.
_MAX_SEND_ATTEMPTS = 3

# Maximum time in seconds to wait for the background flusher thread to stop.
_FLUSHER_JOIN_TIMEOUT_S = 5


@dataclasses.dataclass
class _BufferedPoint:
  """A metric point waiting to be sent to Cloud Monitoring.

  Attributes:
    value: The value of the point.
    value_type: The `TypedValue` field to set, for example "int64_value".
    metric_labels: The labels to attach to the point.
    attempts: The number of failed attempts to send the point so far.
  """

  value: Any
  value_type: str
  metric_labels: Dict[str, str] | None
  attempts: int = 0


def _is_retryable_error(error: Exception) -> bool:
  """Returns whether a failed Cloud Monitoring write may succeed if retried."""
  return isinstance(
      error,
      (
          exceptions.DeadlineExceeded,
          exceptions.InternalServerError,
          exceptions.ResourceExhausted,
          exceptions.ServiceUnavailable,
      ),
  )


class MetricsCollector:
  """Collects usage metrics for Shared Pathways Service and reports to Cloud Monitoring."""

  def __init__(
      self,
      project_id: str,
      cluster_name: str,
      job_name: str | None = None,
  ):
    self.project_id = project_id
    self.cluster_name = cluster_name
    self.job_name = job_name
    self.client = monitoring_v3.MetricServiceClient()
    self.project_name = f"projects/{self.project_id}"
    self._lock = threading.Lock()
    # Serializes flushes so that a point being sent, which may be put back in
    # the buffer after a failure, is never skipped or overtaken by another
    # flush. Held for all of `_shutdown()`.
    self._flush_lock = threading.Lock()
    self._buffer: Dict[str, list[_BufferedPoint]] = {}
    self._last_sent_time: Dict[str, float] = {}
    self._instance_id = str(uuid.uuid4())
    self._stop_event = threading.Event()
    # Guarded by `self._lock`, so that a point is either buffered before
    # `close()` drains the buffer or dropped.
    self._closed = False
    self._drained_event = threading.Event()
    for descriptor in _METRIC_DESCRIPTORS:
      self._create_metric_descriptor(**descriptor)
    self._flusher_thread = threading.Thread(
        target=self._flush_loop, daemon=True
    )
    self._flusher_thread.start()
    atexit.register(self.close)
    _logger.info("Metrics collection initialized.")

  def _create_time_series_object(
      self,
      metric_type: str,
      value: Any,
      value_type: str,
      metric_labels: Dict[str, str] | None = None,
      resource_type: str = "global",
      resource_labels: Dict[str, str] | None = None,
  ) -> Any:
    """Creates a TimeSeries object for a single metric."""
    # Using Any for return type to avoid failing when monitoring_v3 is not
    # available.
    series = monitoring_v3.TimeSeries()
    series.metric.type = METRIC_PREFIX + metric_type
    series.resource.type = resource_type
    if resource_labels:
      series.resource.labels.update(resource_labels)
    if metric_labels:
      series.metric.labels.update(metric_labels)

    now = time.time()
    seconds = int(now)
    nanos = int((now - seconds) * 10**9)

    point = monitoring_v3.Point(
        interval=monitoring_v3.TimeInterval(
            end_time={"seconds": seconds, "nanos": nanos}
        ),
        value=monitoring_v3.TypedValue(**{value_type: value}),
    )
    series.points.append(point)
    return series

  def _flush_loop(self):
    """Runs continuously to flush the metrics buffer until stopped."""
    while not self._stop_event.is_set():
      self.flush()
      self._stop_event.wait(1)

  def flush(self):
    """Sends any eligible buffered metrics to Cloud Monitoring."""
    with self._flush_lock:
      self._flush_locked()

  def _flush_locked(self):
    """Implements `flush()`. The caller must hold `self._flush_lock`."""
    with self._lock:
      now = time.monotonic()
      eligible_metrics = []
      for metric_type, queue in list(self._buffer.items()):
        if not queue:
          del self._buffer[metric_type]
          continue
        last_time = self._last_sent_time.get(metric_type)
        # Add a slight cushion (10.5s) to prevent sub-second drift errors.
        if last_time is None or now - last_time >= 10.5:
          eligible_metrics.append(metric_type)

    for metric_type in eligible_metrics:
      with self._lock:
        queue = self._buffer[metric_type]
        point = queue.pop(0)
        self._last_sent_time[metric_type] = now
        if not queue:
          del self._buffer[metric_type]
      if self._transmit(
          metric_type, point.value, point.value_type, point.metric_labels
      ):
        continue
      point.attempts += 1
      if point.attempts >= _MAX_SEND_ATTEMPTS:
        _logger.warning(
            "Dropping metric %s after %d failed attempts.",
            metric_type,
            point.attempts,
        )
        continue
      # Put the point back at the front of its queue so that it is retried
      # before any newer points of the same metric. The retry waits for the
      # next sampling window, which also spaces out the attempts.
      with self._lock:
        self._buffer.setdefault(metric_type, []).insert(0, point)

  def close(self) -> None:
    """Stops background flushing and sends all buffered metrics.

    Blocks until every buffered point is sent or dropped. Cloud Monitoring
    accepts at most one point per time series every 10 seconds, so this can
    take about 10.5 seconds for each point still queued for a metric. Metrics
    recorded after this call are dropped.

    This is safe to call more than once. If it is never called, it runs when
    the interpreter exits.
    """
    with self._lock:
      already_closed = self._closed
      self._closed = True
    if already_closed:
      self._drained_event.wait()
      return
    try:
      atexit.unregister(self.close)
      self._stop_event.set()
      if self._flusher_thread is not threading.current_thread():
        self._flusher_thread.join(timeout=_FLUSHER_JOIN_TIMEOUT_S)
        if self._flusher_thread.is_alive():
          _logger.warning(
              "Metrics flusher thread did not stop within %s seconds.",
              _FLUSHER_JOIN_TIMEOUT_S,
          )
      self._shutdown()
    finally:
      self._drained_event.set()

  def _shutdown(self):
    """Synchronously drains the final state of the queue before exiting."""
    self._stop_event.set()
    # Holding the flush lock waits for any flush in progress on the flusher
    # thread, so that a point it puts back after a failure is still drained
    # here, and keeps that thread from flushing until the drain is done.
    with self._flush_lock:
      self._drain_locked()

  def _drain_locked(self):
    """Implements `_shutdown()`. The caller must hold `self._flush_lock`."""
    while True:
      with self._lock:
        if not any(self._buffer.values()):
          break
        # Wait for the window to open for at least one item
        now = time.monotonic()
        waits = []
        for metric_type, queue in self._buffer.items():
          if queue:
            last_time = self._last_sent_time.get(metric_type)
            wait_needed = (
                0.0 if last_time is None else max(0.0, 10.5 - (now - last_time))
            )
            waits.append(wait_needed)
        min_wait = min(waits)
      if min_wait > 0:
        _logger.info(
            "Waiting %.1fs for Cloud Monitoring sampling window...", min_wait
        )
        time.sleep(min_wait)
      self._flush_locked()

  def _send_metric(
      self,
      metric_type: str,
      value: Any,
      value_type: str,
      metric_labels: Dict[str, str] | None = None,
  ):
    """Queues a single metric in the buffer, or drops it if closed."""
    default_labels = {"client_instance_id": self._instance_id}
    default_labels["cluster_name"] = self.cluster_name
    if self.job_name:
      default_labels["job_name"] = self.job_name
    if metric_labels:
      default_labels.update(metric_labels)
    _logger.info(
        "Buffering metric %s: %s",
        metric_type,
        (value, value_type, default_labels),
    )
    with self._lock:
      closed = self._closed
      if not closed:
        self._buffer.setdefault(metric_type, []).append(
            _BufferedPoint(value, value_type, default_labels)
        )
    if closed:
      _logger.warning(
          "Metrics collector is closed. Dropping metric %s: %s",
          metric_type,
          value,
      )
      return
    _logger.info(
        "Successfully buffered metric %s: %s",
        metric_type,
        (value, value_type, default_labels),
    )

  def _transmit(
      self,
      metric_type: str,
      value: Any,
      value_type: str,
      metric_labels: Dict[str, str] | None = None,
  ) -> bool:
    """Physically transmits a TimeSeries to Cloud Monitoring.

    Args:
      metric_type: The metric name, without `METRIC_PREFIX`.
      value: The value of the point.
      value_type: The `TypedValue` field to set, for example "int64_value".
      metric_labels: The labels to attach to the point.

    Returns:
      False if the write failed with an error that may go away on retry, and
      True otherwise, including when the write failed permanently.
    """
    series = self._create_time_series_object(
        metric_type, value, value_type, metric_labels
    )
    try:
      self.client.create_time_series(
          name=self.project_name, time_series=[series]
      )
      _logger.info("Sent metric %s: %s", metric_type, value)
    except exceptions.GoogleAPICallError as e:
      _logger.warning("Failed to send metric %s: %s", metric_type, e)
      return not _is_retryable_error(e)
    return True

  def _create_metric_descriptor(
      self,
      name: str,
      description: str,
      value_type: str,
      unit: str,
      metric_kind: str = "GAUGE",
      display_name: str | None = None,
  ):
    """Creates a metric descriptor if not already present."""
    metric_type = METRIC_PREFIX + name
    display_name = display_name or name
    descriptor_name = (
        f"projects/{self.project_id}/metricDescriptors/{metric_type}"
    )
    try:
      self.client.get_metric_descriptor(name=descriptor_name)
      _logger.debug("Metric descriptor %s already exists.", metric_type)
      return
    except exceptions.NotFound:
      pass

    try:
      self.client.create_metric_descriptor(
          name=f"projects/{self.project_id}",
          metric_descriptor={  # pyrefly: ignore[bad-argument-type]
              "type": metric_type,
              "metric_kind": metric_kind,
              "value_type": value_type,
              "description": description,
              "display_name": display_name,
              "unit": unit,
              "labels": [
                  {
                      "key": "client_instance_id",
                      "value_type": "STRING",
                      "description": "Unique execution identifier",
                  },
                  {
                      "key": "cluster_name",
                      "value_type": "STRING",
                      "description": "GKE cluster name",
                  },
                  {
                      "key": "job_name",
                      "value_type": "STRING",
                      "description": "Pathways proxy job name",
                  },
              ],
          },
      )
      _logger.info("Created metric descriptor: %s", metric_type)
    except exceptions.AlreadyExists:
      _logger.debug("Metric descriptor %s already exists.", metric_type)

  def record_active_user(self, is_active: bool):
    """Records the number of active users (1 for active, 0 for inactive)."""
    self._send_metric(
        _METRIC_NUM_ACTIVE_USERS, 1 if is_active else 0, "int64_value"
    )

  def record_capacity_in_use(self, chips: int):
    """Records the number of chips in use."""
    self._send_metric(_METRIC_CAPACITY_IN_USE, chips, "int64_value")

  def record_requested_capacity(self, chips: int):
    """Records the number of chips requested by the client."""
    self._send_metric(_METRIC_REQUESTED_CAPACITY, chips, "int64_value")

  def record_assignment_time(self, duration_seconds: float):
    """Records the time taken to assign slices."""
    self._send_metric(_METRIC_ASSIGNMENT_TIME, duration_seconds, "double_value")

  def record_successful_request(self):
    """Records a successful request."""
    self._send_metric(_METRIC_NUM_SUCCESSFUL_REQS, 1, "int64_value")

  def record_user_waiting(self, is_waiting: bool):
    """Records a user waiting for capacity."""
    self._send_metric(
        _METRIC_NUM_USERS_WAITING, 1 if is_waiting else 0, "int64_value"
    )


class SafeMetricsCollector:
  """Wrapper for MetricsCollector that safely absorbs calls when metrics are disabled."""

  def __init__(self, collector: MetricsCollector | None):
    self._collector = collector

  def __getattr__(self, name: str):
    if self._collector is None:
      return lambda *args, **kwargs: None
    return getattr(self._collector, name)
