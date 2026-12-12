"""Unit tests for the MetricsCollector class."""

import threading
from unittest import mock
from absl.testing import absltest
from pathwaysutils.experimental.shared_pathways_service import metrics_collector


class MetricsCollectorTest(absltest.TestCase):

  @mock.patch(
      "pathwaysutils.experimental.shared_pathways_service.metrics_collector.monitoring_v3.MetricServiceClient"
  )
  def test_record_active_user(self, mock_client_class):
    mock_client = mock.Mock()
    mock_client_class.return_value = mock_client

    collector = metrics_collector.MetricsCollector(
        "gcp_project", "gke_cluster", "proxy_job"
    )

    collector.record_active_user(True)
    collector.flush()

    mock_client.create_time_series.assert_called_once()
    _, kwargs = mock_client.create_time_series.call_args
    self.assertEqual(kwargs["name"], "projects/gcp_project")
    time_series = kwargs["time_series"][0]
    self.assertEqual(
        time_series.metric.type,
        "custom.googleapis.com/shared_pathways_service/num_active_users",
    )
    self.assertEqual(time_series.points[0].value.int64_value, 1)
    self.assertEqual(
        time_series.metric.labels["cluster_name"], "gke_cluster"
    )
    self.assertEqual(time_series.metric.labels["job_name"], "proxy_job")

  @mock.patch(
      "pathwaysutils.experimental.shared_pathways_service.metrics_collector.monitoring_v3.MetricServiceClient"
  )
  def test_record_capacity_in_use(self, mock_client_class):
    mock_client = mock.Mock()
    mock_client_class.return_value = mock_client

    collector = metrics_collector.MetricsCollector("gcp_project", "gke_cluster")
    collector.record_capacity_in_use(8)
    collector.flush()

    mock_client.create_time_series.assert_called_once()
    _, kwargs = mock_client.create_time_series.call_args
    time_series = kwargs["time_series"][0]
    self.assertEqual(
        time_series.metric.type,
        "custom.googleapis.com/shared_pathways_service/capacity_in_use",
    )
    self.assertEqual(time_series.points[0].value.int64_value, 8)

  @mock.patch(
      "pathwaysutils.experimental.shared_pathways_service.metrics_collector.monitoring_v3.MetricServiceClient"
  )
  def test_record_assignment_time(self, mock_client_class):
    mock_client = mock.Mock()
    mock_client_class.return_value = mock_client

    collector = metrics_collector.MetricsCollector("gcp_project", "gke_cluster")
    collector.record_assignment_time(12.5)
    collector.flush()

    mock_client.create_time_series.assert_called_once()
    _, kwargs = mock_client.create_time_series.call_args
    time_series = kwargs["time_series"][0]
    self.assertEqual(
        time_series.metric.type,
        "custom.googleapis.com/shared_pathways_service/assignment_time",
    )
    self.assertEqual(time_series.points[0].value.double_value, 12.5)

  @mock.patch(
      "pathwaysutils.experimental.shared_pathways_service.metrics_collector.monitoring_v3.MetricServiceClient"
  )
  def test_record_successful_request(self, mock_client_class):
    mock_client = mock.Mock()
    mock_client_class.return_value = mock_client

    collector = metrics_collector.MetricsCollector("gcp_project", "gke_cluster")
    collector.record_successful_request()
    collector.flush()

    mock_client.create_time_series.assert_called_once()
    _, kwargs = mock_client.create_time_series.call_args
    time_series = kwargs["time_series"][0]
    self.assertEqual(
        time_series.metric.type,
        "custom.googleapis.com/shared_pathways_service/num_successful_reqs",
    )
    self.assertEqual(time_series.points[0].value.int64_value, 1)

  @mock.patch(
      "pathwaysutils.experimental.shared_pathways_service.metrics_collector.monitoring_v3.MetricServiceClient"
  )
  def test_record_user_waiting(self, mock_client_class):
    mock_client = mock.Mock()
    mock_client_class.return_value = mock_client

    collector = metrics_collector.MetricsCollector("gcp_project", "gke_cluster")
    collector.record_user_waiting(True)
    collector.flush()

    mock_client.create_time_series.assert_called_once()
    _, kwargs = mock_client.create_time_series.call_args
    time_series = kwargs["time_series"][0]
    self.assertEqual(
        time_series.metric.type,
        "custom.googleapis.com/shared_pathways_service/num_users_waiting",
    )
    self.assertEqual(time_series.points[0].value.int64_value, 1)

  @mock.patch(
      "pathwaysutils.experimental.shared_pathways_service.metrics_collector.monitoring_v3.MetricServiceClient"
  )
  def test_record_requested_capacity(self, mock_client_class):
    mock_client = mock.Mock()
    mock_client_class.return_value = mock_client

    collector = metrics_collector.MetricsCollector("gcp_project", "gke_cluster")
    collector.record_requested_capacity(64)
    collector.flush()

    mock_client.create_time_series.assert_called_once()
    _, kwargs = mock_client.create_time_series.call_args
    time_series = kwargs["time_series"][0]
    self.assertEqual(
        time_series.metric.type,
        "custom.googleapis.com/shared_pathways_service/requested_capacity",
    )
    self.assertEqual(time_series.points[0].value.int64_value, 64)

  @mock.patch(
      "pathwaysutils.experimental.shared_pathways_service.metrics_collector.monitoring_v3.MetricServiceClient"
  )
  def test_initialize_descriptors(self, mock_client_class):
    mock_client = mock.Mock()
    mock_client.get_metric_descriptor.side_effect = (
        metrics_collector.exceptions.NotFound("not found")
    )
    mock_client_class.return_value = mock_client

    _ = metrics_collector.MetricsCollector("gcp_project", "gke_cluster")

    self.assertEqual(mock_client.create_metric_descriptor.call_count, 6)

    # Verify units for each descriptor
    calls = mock_client.create_metric_descriptor.call_args_list

    call_args = [c.kwargs["metric_descriptor"] for c in calls]

    def find_descriptor(name):
      for desc in call_args:
        if desc["type"].endswith(f"/{name}"):
          return desc
      return None

    self.assertEqual(find_descriptor("num_active_users")["unit"], "1")
    self.assertEqual(find_descriptor("capacity_in_use")["unit"], "chips")
    self.assertEqual(find_descriptor("assignment_time")["unit"], "s")
    self.assertEqual(find_descriptor("num_successful_reqs")["unit"], "1")
    self.assertEqual(find_descriptor("num_users_waiting")["unit"], "1")
    self.assertEqual(find_descriptor("requested_capacity")["unit"], "chips")

  @mock.patch(
      "pathwaysutils.experimental.shared_pathways_service.metrics_collector.monitoring_v3.MetricServiceClient"
  )
  def test_initialize_descriptors_already_exists(self, mock_client_class):
    mock_client = mock.Mock()
    # By default, get_metric_descriptor returns a mock without raising,
    # meaning the metric already exists.
    mock_client_class.return_value = mock_client

    _ = metrics_collector.MetricsCollector("gcp_project", "gke_cluster")

    self.assertEqual(mock_client.get_metric_descriptor.call_count, 6)
    self.assertEqual(mock_client.create_metric_descriptor.call_count, 0)

  @mock.patch(
      "pathwaysutils.experimental.shared_pathways_service.metrics_collector.monitoring_v3.MetricServiceClient"
  )
  def test_buffer_queue_and_throttle(self, mock_client_class):
    mock_client = mock.Mock()
    mock_client_class.return_value = mock_client

    collector = metrics_collector.MetricsCollector("gcp_project", "gke_cluster")

    # Send 2 states back-to-back
    collector.record_user_waiting(True)
    collector.record_user_waiting(False)

    # Queue should hold both
    self.assertLen(collector._buffer["num_users_waiting"], 2)

    # First flush sends [0]
    collector.flush()
    self.assertEqual(mock_client.create_time_series.call_count, 1)
    self.assertLen(collector._buffer["num_users_waiting"], 1)

    # Immediate second flush should do NOTHING due to 10.5s limit
    collector.flush()
    self.assertEqual(mock_client.create_time_series.call_count, 1)
    self.assertLen(collector._buffer["num_users_waiting"], 1)

    # Shift time forward by 11s and flush -> sends remaining [1]
    with mock.patch(
        "time.monotonic",
        return_value=collector._last_sent_time["num_users_waiting"] + 11.0,
    ):
      collector.flush()

    self.assertEqual(mock_client.create_time_series.call_count, 2)
    self.assertNotIn("num_users_waiting", collector._buffer)

  @mock.patch(
      "pathwaysutils.experimental.shared_pathways_service.metrics_collector.monitoring_v3.MetricServiceClient"
  )
  def test_shutdown_exhausts_queue(self, mock_client_class):
    mock_client = mock.Mock()
    mock_client_class.return_value = mock_client
    collector = metrics_collector.MetricsCollector("gcp_project", "gke_cluster")
    collector.record_capacity_in_use(16)
    collector.record_capacity_in_use(0)

    current_time = [1000.0]

    def mock_sleep_func(seconds):
      current_time[0] += seconds

    def mock_time_func():
      return current_time[0]

    with mock.patch("time.sleep", side_effect=mock_sleep_func) as mock_sleep:
      with mock.patch("time.monotonic", side_effect=mock_time_func):
        collector._shutdown()

    self.assertEqual(mock_client.create_time_series.call_count, 2)
    mock_sleep.assert_called()

  def _create_collector_without_flusher(self, mock_client_class):
    """Creates a collector whose background flusher thread is stopped."""
    mock_client = mock.Mock()
    mock_client_class.return_value = mock_client
    collector = metrics_collector.MetricsCollector("gcp_project", "gke_cluster")
    collector._stop_event.set()
    collector._flusher_thread.join()
    return collector, mock_client

  def _flush_after_sampling_window(self, collector, metric_type):
    """Flushes as if the Cloud Monitoring sampling window has passed."""
    with mock.patch(
        "time.monotonic",
        return_value=collector._last_sent_time[metric_type] + 11.0,
    ):
      collector.flush()

  @mock.patch(
      "pathwaysutils.experimental.shared_pathways_service.metrics_collector.monitoring_v3.MetricServiceClient"
  )
  def test_flush_retries_point_after_transient_error(self, mock_client_class):
    collector, mock_client = self._create_collector_without_flusher(
        mock_client_class
    )
    mock_client.create_time_series.side_effect = [
        metrics_collector.exceptions.ServiceUnavailable("unavailable"),
        None,
    ]
    collector.record_capacity_in_use(16)
    collector.record_capacity_in_use(0)

    collector.flush()

    # The failed point goes back to the front of the queue.
    queue = collector._buffer["capacity_in_use"]
    self.assertEqual([point.value for point in queue], [16, 0])
    self.assertEqual(queue[0].attempts, 1)

    self._flush_after_sampling_window(collector, "capacity_in_use")

    self.assertEqual(mock_client.create_time_series.call_count, 2)
    _, kwargs = mock_client.create_time_series.call_args
    self.assertEqual(
        kwargs["time_series"][0].points[0].value.int64_value, 16
    )
    self.assertEqual(
        [point.value for point in collector._buffer["capacity_in_use"]], [0]
    )

  @mock.patch(
      "pathwaysutils.experimental.shared_pathways_service.metrics_collector.monitoring_v3.MetricServiceClient"
  )
  def test_flush_drops_point_after_permanent_error(self, mock_client_class):
    collector, mock_client = self._create_collector_without_flusher(
        mock_client_class
    )
    mock_client.create_time_series.side_effect = (
        metrics_collector.exceptions.InvalidArgument("written too frequently")
    )
    collector.record_capacity_in_use(16)

    collector.flush()

    mock_client.create_time_series.assert_called_once()
    self.assertNotIn("capacity_in_use", collector._buffer)

  @mock.patch(
      "pathwaysutils.experimental.shared_pathways_service.metrics_collector.monitoring_v3.MetricServiceClient"
  )
  def test_flush_drops_point_after_max_attempts(self, mock_client_class):
    collector, mock_client = self._create_collector_without_flusher(
        mock_client_class
    )
    mock_client.create_time_series.side_effect = (
        metrics_collector.exceptions.ServiceUnavailable("unavailable")
    )
    collector.record_capacity_in_use(16)

    collector.flush()
    for _ in range(metrics_collector._MAX_SEND_ATTEMPTS - 1):
      self._flush_after_sampling_window(collector, "capacity_in_use")

    self.assertEqual(
        mock_client.create_time_series.call_count,
        metrics_collector._MAX_SEND_ATTEMPTS,
    )
    self.assertNotIn("capacity_in_use", collector._buffer)

  @mock.patch(
      "pathwaysutils.experimental.shared_pathways_service.metrics_collector.monitoring_v3.MetricServiceClient"
  )
  def test_shutdown_retries_transient_errors(self, mock_client_class):
    collector, mock_client = self._create_collector_without_flusher(
        mock_client_class
    )
    mock_client.create_time_series.side_effect = [
        metrics_collector.exceptions.DeadlineExceeded("deadline"),
        None,
    ]
    collector.record_capacity_in_use(0)

    current_time = [1000.0]

    def mock_sleep_func(seconds):
      current_time[0] += seconds

    with mock.patch("time.sleep", side_effect=mock_sleep_func):
      with mock.patch("time.monotonic", side_effect=lambda: current_time[0]):
        collector._shutdown()

    self.assertEqual(mock_client.create_time_series.call_count, 2)
    self.assertNotIn("capacity_in_use", collector._buffer)

  @mock.patch(
      "pathwaysutils.experimental.shared_pathways_service.metrics_collector.monitoring_v3.MetricServiceClient"
  )
  def test_shutdown_drains_retry_from_flush_in_progress(
      self, mock_client_class
  ):
    collector, mock_client = self._create_collector_without_flusher(
        mock_client_class
    )
    first_send_started = threading.Event()
    release_first_send = threading.Event()

    def create_time_series(**kwargs):
      del kwargs
      if not first_send_started.is_set():
        first_send_started.set()
        release_first_send.wait()
        raise metrics_collector.exceptions.DeadlineExceeded("deadline")

    mock_client.create_time_series.side_effect = create_time_series
    collector.record_capacity_in_use(0)

    # Signals when `_shutdown()` starts waiting for the flush lock.
    real_flush_lock = collector._flush_lock
    shutdown_waiting = threading.Event()

    class SignalingLock:

      def __enter__(self):
        if threading.current_thread() is shutdown_thread:
          shutdown_waiting.set()
        return real_flush_lock.__enter__()

      def __exit__(self, *args):
        return real_flush_lock.__exit__(*args)

    collector._flush_lock = SignalingLock()
    flush_thread = threading.Thread(target=collector.flush)
    shutdown_thread = threading.Thread(target=collector._shutdown)
    current_time = [1000.0]

    def mock_sleep_func(seconds):
      current_time[0] += seconds

    with mock.patch("time.sleep", side_effect=mock_sleep_func):
      with mock.patch("time.monotonic", side_effect=lambda: current_time[0]):
        # A flush on another thread is sending the only point when shutdown
        # starts. Its send then fails and the point goes back in the buffer.
        flush_thread.start()
        first_send_started.wait()
        shutdown_thread.start()
        shutdown_waiting.wait()
        release_first_send.set()
        flush_thread.join()
        shutdown_thread.join()

    self.assertEqual(mock_client.create_time_series.call_count, 2)
    self.assertNotIn("capacity_in_use", collector._buffer)

  @mock.patch.object(metrics_collector.atexit, "unregister", autospec=True)
  @mock.patch.object(metrics_collector.atexit, "register", autospec=True)
  @mock.patch(
      "pathwaysutils.experimental.shared_pathways_service.metrics_collector.monitoring_v3.MetricServiceClient"
  )
  def test_close_stops_flusher_drains_queue_and_unregisters_atexit(
      self, mock_client_class, mock_register, mock_unregister
  ):
    mock_client = mock.Mock()
    mock_client_class.return_value = mock_client
    collector = metrics_collector.MetricsCollector("gcp_project", "gke_cluster")
    mock_register.assert_called_once_with(collector.close)
    collector.record_capacity_in_use(16)
    collector.record_capacity_in_use(0)

    current_time = [1000.0]

    def mock_sleep_func(seconds):
      current_time[0] += seconds

    with mock.patch("time.sleep", side_effect=mock_sleep_func):
      with mock.patch("time.monotonic", side_effect=lambda: current_time[0]):
        collector.close()

    self.assertFalse(collector._flusher_thread.is_alive())
    self.assertEqual(mock_client.create_time_series.call_count, 2)
    _, kwargs = mock_client.create_time_series.call_args
    self.assertEqual(kwargs["time_series"][0].points[0].value.int64_value, 0)
    mock_unregister.assert_called_once_with(collector.close)

  @mock.patch.object(metrics_collector.atexit, "unregister", autospec=True)
  @mock.patch(
      "pathwaysutils.experimental.shared_pathways_service.metrics_collector.monitoring_v3.MetricServiceClient"
  )
  def test_close_is_idempotent(self, mock_client_class, mock_unregister):
    mock_client_class.return_value = mock.Mock()
    collector = metrics_collector.MetricsCollector("gcp_project", "gke_cluster")

    collector.close()
    collector.close()

    mock_unregister.assert_called_once_with(collector.close)

  @mock.patch(
      "pathwaysutils.experimental.shared_pathways_service.metrics_collector.monitoring_v3.MetricServiceClient"
  )
  def test_record_after_close_is_dropped(self, mock_client_class):
    mock_client = mock.Mock()
    mock_client_class.return_value = mock_client
    collector = metrics_collector.MetricsCollector("gcp_project", "gke_cluster")
    collector.close()

    collector.record_active_user(True)

    self.assertEmpty(collector._buffer)
    mock_client.create_time_series.assert_not_called()

  @mock.patch(
      "pathwaysutils.experimental.shared_pathways_service.metrics_collector.monitoring_v3.MetricServiceClient"
  )
  def test_record_during_close_is_sent_or_dropped(self, mock_client_class):
    mock_client = mock.Mock()
    mock_client_class.return_value = mock_client
    collector = metrics_collector.MetricsCollector("gcp_project", "gke_cluster")
    record_thread = threading.Thread(
        target=collector.record_capacity_in_use, args=(0,)
    )
    close_thread = threading.Thread(target=collector.close)

    # Start both while holding the buffer lock, so that they race for it.
    with collector._lock:
      record_thread.start()
      close_thread.start()
    record_thread.join()
    close_thread.join()

    # The point was either buffered before the drain and sent, or dropped.
    # Either way, nothing is left in the buffer.
    self.assertEmpty(collector._buffer)
    self.assertLessEqual(mock_client.create_time_series.call_count, 1)

  @mock.patch(
      "pathwaysutils.experimental.shared_pathways_service.metrics_collector.monitoring_v3.MetricServiceClient"
  )
  def test_concurrent_close_waits_for_drain(self, mock_client_class):
    collector, _ = self._create_collector_without_flusher(mock_client_class)
    collector.record_capacity_in_use(8)
    entered_shutdown = threading.Event()
    release_shutdown = threading.Event()
    second_close_done = threading.Event()

    def blocking_shutdown():
      entered_shutdown.set()
      release_shutdown.wait(timeout=5)
      collector._buffer.clear()

    with mock.patch.object(
        collector, "_shutdown", side_effect=blocking_shutdown
    ):
      first = threading.Thread(target=collector.close)
      second = threading.Thread(
          target=lambda: (collector.close(), second_close_done.set())
      )
      first.start()
      self.assertTrue(entered_shutdown.wait(timeout=5))
      second.start()
      self.assertFalse(second_close_done.wait(timeout=0.05))
      release_shutdown.set()
      first.join(timeout=5)
      second.join(timeout=5)

    self.assertTrue(second_close_done.is_set())
    self.assertEmpty(collector._buffer)

  @mock.patch(
      "pathwaysutils.experimental.shared_pathways_service.metrics_collector.monitoring_v3.MetricServiceClient"
  )
  def test_flush_preserves_other_metrics_on_unexpected_error(
      self, mock_client_class
  ):
    collector, mock_client = self._create_collector_without_flusher(
        mock_client_class
    )
    mock_client.create_time_series.side_effect = RuntimeError("boom")
    collector.record_capacity_in_use(16)
    collector.record_active_user(True)

    with self.assertRaisesRegex(RuntimeError, "boom"):
      collector.flush()

    self.assertEqual(
        [point.value for point in collector._buffer["num_active_users"]], [1]
    )
    self.assertNotIn("num_active_users", collector._last_sent_time)

  @mock.patch(
      "pathwaysutils.experimental.shared_pathways_service.metrics_collector.monitoring_v3.MetricServiceClient"
  )
  def test_drain_waits_for_shortest_remaining_window(self, mock_client_class):
    collector, _ = self._create_collector_without_flusher(mock_client_class)
    collector.record_capacity_in_use(16)
    collector.record_active_user(True)
    collector._last_sent_time["capacity_in_use"] = 10.0
    collector._last_sent_time["num_active_users"] = 20.0
    current_time = [20.0]
    sleeps = []

    def mock_sleep_func(seconds):
      sleeps.append(seconds)
      current_time[0] += seconds

    with mock.patch("time.sleep", side_effect=mock_sleep_func):
      with mock.patch("time.monotonic", side_effect=lambda: current_time[0]):
        collector._shutdown()

    self.assertEqual(sleeps, [0.5, 10.0])

  @mock.patch(
      "pathwaysutils.experimental.shared_pathways_service.metrics_collector.monitoring_v3.MetricServiceClient"
  )
  def test_drain_does_not_sleep_for_never_sent_metric(self, mock_client_class):
    collector, mock_client = self._create_collector_without_flusher(
        mock_client_class
    )
    collector.record_capacity_in_use(16)

    with mock.patch("time.sleep") as mock_sleep:
      with mock.patch("time.monotonic", return_value=2.0):
        collector._shutdown()

    mock_sleep.assert_not_called()
    mock_client.create_time_series.assert_called_once()

  @mock.patch(
      "pathwaysutils.experimental.shared_pathways_service.metrics_collector.monitoring_v3.MetricServiceClient"
  )
  def test_rate_limit_uses_monotonic_clock(self, mock_client_class):
    collector, mock_client = self._create_collector_without_flusher(
        mock_client_class
    )
    wall_time = [100.0]
    monotonic_time = [0.0]
    collector.record_capacity_in_use(16)
    collector.record_capacity_in_use(0)

    with (
        mock.patch("time.time", side_effect=lambda: wall_time[0]),
        mock.patch("time.monotonic", side_effect=lambda: monotonic_time[0]),
        mock.patch("time.sleep") as mock_sleep,
    ):
      collector.flush()
      # Monotonic timestamp 0.0 still engages the sampling window.
      collector.flush()
      self.assertEqual(mock_client.create_time_series.call_count, 1)

      wall_time[0] = 40.0
      monotonic_time[0] = 10.5
      collector._shutdown()

    mock_sleep.assert_not_called()
    self.assertEqual(mock_client.create_time_series.call_count, 2)
    _, kwargs = mock_client.create_time_series.call_args
    self.assertEqual(
        kwargs["time_series"][0].points[0].interval.end_time.timestamp(), 40.0
    )


if __name__ == "__main__":
  absltest.main()
