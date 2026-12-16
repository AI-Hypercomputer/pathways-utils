"""Module for connecting to a Pathways server for interactive supercomputing."""

import atexit
from collections.abc import Iterable, Iterator, Mapping, Sequence
import contextlib
import dataclasses
import gc
import json
import logging
import os
import random
import signal
import string
import subprocess
import sys
import threading
import time
from typing import Any
import warnings

import jax
import jax.extend.backend as jax_backend
import pathwaysutils
from pathwaysutils import tpu_utils
from pathwaysutils.experimental.shared_pathways_service import gke_utils
from pathwaysutils.experimental.shared_pathways_service import metrics_collector
from pathwaysutils.experimental.shared_pathways_service import validators


_CLEANUP_SIGNALS = [signal.SIGTERM, signal.SIGINT]
if hasattr(signal, "SIGHUP"):  # SIGHUP is not available on Windows.
  _CLEANUP_SIGNALS.append(signal.SIGHUP)

PROXY_FILEPATH = os.path.join(
    os.path.dirname(__file__), "yamls/pw-proxy.yaml"
)
# TODO(b/459935429): Hardcoding the port and using hostNetwork: true in the
# proxy YAML limits us to one proxy server pod per node. Consider alternative
# networking configurations to allow multiple proxies per node if needed.
PROXY_SERVER_PORT = 29_000

# Maximum time in seconds to wait for the placement thread to stop during
# cleanup, after its log stream has been terminated.
_PLACEMENT_THREAD_JOIN_TIMEOUT_S = 5

_JAX_PLATFORMS_KEY = "jax_platforms"
_JAX_PLATFORM_PROXY = "proxy"
_JAX_BACKEND_TARGET_KEY = "jax_backend_target"
_JAX_BACKEND_TARGET_HOSTNAME = "grpc://127.0.0.1"
DEFAULT_PROXY_IMAGE = (
    "us-docker.pkg.dev/cloud-tpu-v2-images/cloud-pathways/proxy_server:latest"
)

_logger = logging.getLogger(__name__)


@dataclasses.dataclass
class ProxyOptions:
  """Configuration options for the Pathways proxy.

  Attributes:
    use_insecure_credentials: Whether to use insecure gRPC credentials for the
      proxy server.
    xla_flags: A list of XLA flags to pass to the proxy server.
    sidecar: Whether to use the worker sidecar or not.
    metrics_regex: RE2 regular expression that selects the Pathways metrics
      that the proxy server exports, or None to not export metrics.
    metrics_endpoint: Optional OTLP endpoint of the collector that the proxy
      server exports the metrics to.
  """
  use_insecure_credentials: bool = False
  xla_flags: list[str] = dataclasses.field(default_factory=list)
  sidecar: bool = False
  metrics_regex: str | None = None
  metrics_endpoint: str | None = None

  def __post_init__(self):
    validators.validate_metrics_options(
        self.metrics_regex, self.metrics_endpoint
    )

  @classmethod
  def from_list(cls, options: Iterable[str] | None) -> "ProxyOptions":
    """Creates a ProxyOptions object from a list of 'key:value' strings."""
    use_insecure = False
    use_sidecar = False
    xla_flags = []
    for option in options or []:
      if ":" in option:
        key, value = option.split(":", 1)
        key_strip = key.strip().lower()
        if key_strip == "use_insecure_credentials":
          use_insecure = value.strip().lower() == "true"
        elif key_strip == "sidecar":
          use_sidecar = value.strip().lower() == "true"
        elif key_strip == "xla_flags":
          val_strip = value.strip()
          if (
              val_strip
              and val_strip.startswith(('"', "'"))
              and val_strip.endswith(val_strip[0])
          ):
            val_to_split = val_strip[1:-1]
          else:
            val_to_split = val_strip
          xla_flags = val_to_split.split()

    if xla_flags:
      validators.validate_xla_flags(xla_flags)

    return cls(
        use_insecure_credentials=use_insecure,
        xla_flags=xla_flags,
        sidecar=use_sidecar,
    )


def _yaml_quote(value: str) -> str:
  """Returns `value` as a double-quoted YAML scalar on a single line.

  JSON strings are valid YAML double-quoted scalars. With `ensure_ascii`,
  `json.dumps` escapes all control and non-ASCII characters (e.g., carriage
  returns), so the value can't break the line or the document structure.
  Callers must pass ASCII values (see `validators.validate_metrics_options`):
  `json.dumps` escapes code points above U+FFFF as UTF-16 surrogate pairs,
  which YAML parsers don't combine.

  Args:
    value: The string to quote.
  """
  return json.dumps(value, ensure_ascii=True)


def _metrics_env_str(metrics_endpoint: str | None) -> str:
  """Returns the proxy container env entries for exporting metrics.

  Mirrors `PathwaysJobSet.with_metrics`: identifies the metrics source through
  `OTEL_SERVICE_NAME` and `OTEL_RESOURCE_ATTRIBUTES`, and optionally sets the
  collector endpoint through `OTEL_EXPORTER_OTLP_ENDPOINT`.

  Args:
    metrics_endpoint: Optional OTLP endpoint of the collector.
  """
  # Kubernetes expands $(K8S_POD_NAME) and $(K8S_POD_UID) only in the variables
  # after them, so OTEL_RESOURCE_ATTRIBUTES comes after them.
  env_str = (
      "        - name: OTEL_SERVICE_NAME\n"
      "          value: pathways-proxy\n"
      "        - name: K8S_POD_NAME\n"
      "          valueFrom:\n"
      "            fieldRef:\n"
      "              fieldPath: metadata.name\n"
      "        - name: K8S_POD_UID\n"
      "          valueFrom:\n"
      "            fieldRef:\n"
      "              fieldPath: metadata.uid\n"
      "        - name: OTEL_RESOURCE_ATTRIBUTES\n"
      "          value:"
      ' "k8s.pod.name=$(K8S_POD_NAME),k8s.pod.uid=$(K8S_POD_UID)"\n'
  )
  if metrics_endpoint is not None:
    env_str += (
        "        - name: OTEL_EXPORTER_OTLP_ENDPOINT\n"
        f"          value: {_yaml_quote(metrics_endpoint)}\n"
    )
  return env_str


def _deploy_pathways_proxy_server(
    *,
    pathways_service: str,
    proxy_job_name: str,
    expected_instances: Mapping[Any, Any],
    gcs_scratch_location: str,
    proxy_server_image: str,
    proxy_options: ProxyOptions | None = None,
) -> None:
  """Deploys the Pathways proxy pods to the GKE cluster.

  Args:
    pathways_service: The service name and port of the Pathways head.
    proxy_job_name: The name to use for the deployed proxy.
    expected_instances: A dictionary mapping instance types to the number of
      instances.
    gcs_scratch_location: The Google Cloud Storage location to use.
    proxy_server_image: The image to use for the proxy server.
    proxy_options: Configuration options for the Pathways proxy. If not
      provided, no extra options will be used.

  Raises:
    subprocess.CalledProcessError: If the kubectl command fails.
  """
  try:
    with open(PROXY_FILEPATH, "r") as f:
      yaml_template = f.read()
  except OSError as err:
    raise ValueError("Could not read file: " + PROXY_FILEPATH) from err

  pathways_head_hostname, pathways_head_port = pathways_service.split(":")

  # Take the first instance type and count since we only support a single
  # instance type for now.
  instance_type, count = next(iter(expected_instances.items()))
  instances_str = ",".join(instance_type for _ in range(count))

  proxy_options = proxy_options or ProxyOptions()

  proxy_env_str = ""
  if proxy_options.use_insecure_credentials:
    proxy_env_str = (
        '        - name: IFRT_PROXY_USE_INSECURE_GRPC_CREDENTIALS\n'
        '          value: "true"\n'
    )

  proxy_args_str = ""
  if proxy_options.xla_flags:
    proxy_args_str = "\n".join(
        f"        - {flag}" for flag in proxy_options.xla_flags
    )
    proxy_args_str = "\n" + proxy_args_str

  if proxy_options.sidecar:
    proxy_args_str += "\n        - --sidecar_name=external"

  # Validate again: the fields may have changed since __post_init__, and
  # _yaml_quote needs ASCII values.
  validators.validate_metrics_options(
      proxy_options.metrics_regex, proxy_options.metrics_endpoint
  )
  if proxy_options.metrics_regex is not None:
    proxy_args_str += "\n        - " + _yaml_quote(
        f"--metrics_regex={proxy_options.metrics_regex}"
    )
    proxy_env_str += _metrics_env_str(proxy_options.metrics_endpoint)

  escaped_proxy_server_image = (
      proxy_server_image.replace("\\", "\\\\")
      .replace('"', '\\"')
      .replace("\n", "\\n")
  )

  template = string.Template(yaml_template)
  substituted_yaml = template.substitute(
      PROXY_JOB_NAME=proxy_job_name,
      PROXY_SERVER_PORT=PROXY_SERVER_PORT,
      PATHWAYS_HEAD_HOSTNAME=pathways_head_hostname,
      PATHWAYS_HEAD_PORT=pathways_head_port,
      EXPECTED_INSTANCES=instances_str,
      GCS_SCRATCH_LOCATION=gcs_scratch_location,
      PROXY_SERVER_IMAGE=f'"{escaped_proxy_server_image}"',
      PROXY_ENV=proxy_env_str,
      PROXY_ARGS=proxy_args_str,
  )

  _logger.info("Deploying Pathways proxy: %s", proxy_job_name)
  gke_utils.deploy_gke_yaml(substituted_yaml, action="create")

  _logger.info("Successfully deployed Pathways proxy.")


def _wait_for_placement(
    log_process: subprocess.Popen[str],
    num_slices: int,
    metrics_collector_inst: Any = None,
    start_time: float | None = None,
    total_chips: int = 0,
    placement_complete: threading.Event | None = None,
) -> None:
  """Waits for the placement to be complete by checking proxy logs.

  Args:
    log_process: The process streaming the proxy pod logs.
    num_slices: The number of slices to wait for.
    metrics_collector_inst: The metrics collector to report placement to.
    start_time: The time at which the capacity request started.
    total_chips: The total number of chips requested.
    placement_complete: If given, set once all slices are placed and the
      placement metrics are recorded.

  Raises:
    RuntimeError: If the log streaming process has no stdout.
  """
  _logger.info("Streaming proxy logs until the placement is complete...")
  keywords = [
      "placement",
      "Signaling to RM",
      "Transition slice",
      "FAILED_PRECONDITION",
  ]
  end_phrase = "unplaced -> placed"
  placement_count = 0

  if not log_process.stdout:
    _logger.error("Log streaming process stdout is empty. Terminating.")
    log_process.terminate()
    _, stderr = log_process.communicate()
    raise RuntimeError(
        "Failed to stream proxy logs: stdout not available.\n"
        f"STDERR: {stderr}"
    )

  for line in log_process.stdout:
    line_lower = line.lower()
    if any(keyword.lower() in line_lower for keyword in keywords):
      _logger.info("Proxy log: %s", line.strip())

    if end_phrase.lower() in line_lower:
      placement_count += 1
      if placement_count < num_slices:
        _logger.info(
            "TPU slice %d/%d placed!",
            placement_count,
            num_slices,
        )
      else:
        _logger.info("TPU placement for %d slice(s) complete!", num_slices)
        metrics_collector_inst.record_user_waiting(False)
        metrics_collector_inst.record_active_user(True)
        metrics_collector_inst.record_capacity_in_use(total_chips)
        if start_time:
          duration = time.time() - start_time
          metrics_collector_inst.record_assignment_time(duration)
          metrics_collector_inst.record_successful_request()
        if placement_complete is not None:
          placement_complete.set()
        break


def _restore_env_var(key: str, original_value: str | None) -> None:
  """Restores an environment variable to its original value or unsets it."""
  if original_value is None:
    _logger.info("Unsetting environment variable: %s", key)
    os.environ.pop(key, None)
  else:
    _logger.info(
        "Restoring environment variable '%s' to '%s'", key, original_value
    )
    os.environ[key] = original_value


class _ISCPathways:
  """Class for managing TPUs for interactive supercomputing.

  Attributes:
    cluster: The name of the GKE cluster.
    project: The GCP project ID.
    region: The GCP region.
    bucket: The Google Cloud Storage bucket to use.
    pathways_service: The service name and port of the Pathways head pod.
    expected_tpu_instances: A dictionary mapping TPU machine types to the number
      of instances.
    proxy_job_name: The name to use for the deployed proxy.
    proxy_pod_name: The name of the proxy pod, assigned during deployment.
    proxy_server_image: The image to use for the proxy server.
    proxy_options: Configuration options for the Pathways proxy.
    proxy_ready_timeout: The maximum time in seconds to wait for the proxy pod
      to become ready.
    metrics_collector: The metrics collector instance if enabled.
    start_time: The start time of the TPU assignment.
    total_chips: The total number of TPU chips expected across all instances.
    placement_complete: Set once all TPU slices are placed.
  """

  def __init__(
      self,
      *,
      cluster: str,
      project: str,
      region: str,
      gcs_bucket: str,
      pathways_service: str,
      expected_tpu_instances: Mapping[Any, Any],
      proxy_job_name: str,
      proxy_server_image: str,
      proxy_options: ProxyOptions | None = None,
      collect_service_metrics: bool = False,
      proxy_ready_timeout: int = gke_utils.DEFAULT_POD_READY_TIMEOUT_S,
  ):
    """Initializes the TPU manager."""
    self.cluster = cluster
    self.project = project
    self.region = region
    self.bucket = gcs_bucket
    self.pathways_service = pathways_service
    self.expected_tpu_instances = expected_tpu_instances
    self._proxy_job_name = proxy_job_name
    self.proxy_pod_name: str = ""
    self._port_forward_process = None
    self._log_process = None
    self._placement_thread: threading.Thread | None = None
    self._proxy_port = None
    self.proxy_server_image = proxy_server_image
    self.proxy_options = proxy_options or ProxyOptions()
    self.proxy_ready_timeout = proxy_ready_timeout
    self._old_jax_platforms = None
    if collect_service_metrics:
      raw_collector = metrics_collector.MetricsCollector(
          self.project, self.cluster, self._proxy_job_name
      )
      self.metrics_collector = metrics_collector.SafeMetricsCollector(
          raw_collector
      )
    else:
      self.metrics_collector = metrics_collector.SafeMetricsCollector(None)

    self.start_time = None
    self._old_jax_backend_target = None
    self._old_jax_platforms_config = None
    self._old_jax_backend_target_config = None
    self.total_chips = self._get_total_chips()
    self._proxy_deployed = False
    self.placement_complete = threading.Event()
    self._cleaned_up = False
    self._cleanup_lock = threading.Lock()
    self._original_signal_handlers: dict[signal.Signals, Any] = {}

  def _register_signal_handlers(self) -> None:
    """Registers signal handlers to ensure cleanup on termination."""
    if threading.current_thread() is not threading.main_thread():
      # Python only allows signal handlers to be registered in the main thread.
      return

    def _handle_signal(signum, frame):
      del frame
      _logger.warning(
          "Received signal %d. Triggering Pathways proxy cleanup...", signum
      )
      self._cleanup()
      if signum == signal.SIGINT:
        raise KeyboardInterrupt()
      sys.exit(128 + signum)

    for sig in _CLEANUP_SIGNALS:
      try:
        self._original_signal_handlers[sig] = signal.signal(sig, _handle_signal)
      except (ValueError, OSError) as e:
        _logger.debug("Could not register handler for signal %s: %s", sig, e)

  def _restore_signal_handlers(self) -> None:
    """Restores original signal handlers.

    Signal handlers are global process state. If the handlers aren't restored,
    the new behavior (triggering Pathways cleanup and exiting) persists for the
    remainder of the process's life, even after the _ISCPathways context has
    finished.
    """
    if threading.current_thread() is not threading.main_thread():
      # Only restore signal handlers in the main thread because this is the
      # thread that registered them.
      return

    for sig, original_handler in self._original_signal_handlers.items():
      try:
        signal.signal(sig, original_handler)
      except (ValueError, OSError) as e:
        _logger.debug("Could not restore handler for signal %s: %s", sig, e)
    self._original_signal_handlers.clear()

  def __repr__(self):
    return (
        f"_ISCPathways(cluster='{self.cluster}', project='{self.project}', "
        f"region='{self.region}', bucket='{self.bucket}', "
        f"pathways_service='{self.pathways_service}', "
        f"expected_tpu_instances={self.expected_tpu_instances}, "
        f"_proxy_job_name='{self._proxy_job_name}', "
        f"proxy_options={self.proxy_options})"
    )

  def _get_total_chips(self) -> int:
    """Calculates total chips from expected_tpu_instances."""
    total_chips = 0
    for tpu_type, count in self.expected_tpu_instances.items():
      _, topology = tpu_type.split(":", 1)
      total_chips += tpu_utils.parse_topology(topology) * count
    return total_chips

  @property
  def proxy_job_name(self) -> str:
    """The name of the GKE job that runs this session's Pathways proxy."""
    return self._proxy_job_name

  @property
  def proxy_port(self) -> int | None:
    """The local port forwarded to the proxy, or None if not connected."""
    return self._proxy_port

  @property
  def backend_target(self) -> str | None:
    """The JAX backend target (`grpc://127.0.0.1:<port>`), or None."""
    if self._proxy_port is None:
      return None
    return f"{_JAX_BACKEND_TARGET_HOSTNAME}:{self._proxy_port}"

  def is_alive(self) -> bool:
    """Returns True if the session is connected and port forwarding is running.

    Long-lived callers that keep one session open across many workloads can use
    this to detect a dropped port-forward (e.g. after the proxy pod restarts)
    and reconnect.
    """
    return (
        self._port_forward_process is not None
        and self._port_forward_process.poll() is None
    )

  def __enter__(self):
    """Enters the context manager, ensuring cluster exists."""
    atexit.register(self._cleanup)
    self._register_signal_handlers()

    self.metrics_collector.record_requested_capacity(self.total_chips)

    self._old_jax_platforms = os.environ.get(_JAX_PLATFORMS_KEY.upper())
    self._old_jax_backend_target = os.environ.get(
        _JAX_BACKEND_TARGET_KEY.upper()
    )
    self._old_jax_platforms_config = getattr(
        jax.config, _JAX_PLATFORMS_KEY, None
    )
    self._old_jax_backend_target_config = getattr(
        jax.config, _JAX_BACKEND_TARGET_KEY, None
    )

    try:
      self.start_time = time.time()
      _deploy_pathways_proxy_server(
          pathways_service=self.pathways_service,
          proxy_job_name=self._proxy_job_name,
          expected_instances=self.expected_tpu_instances,
          gcs_scratch_location=self.bucket,
          proxy_server_image=self.proxy_server_image,
          proxy_options=self.proxy_options,
      )
      self._proxy_deployed = True
      self.metrics_collector.record_user_waiting(True)
      cloud_logging_link = gke_utils.get_log_link(
          cluster=self.cluster,
          project=self.project,
          job_name=self._proxy_job_name,
      )
      _logger.info("View proxy logs in Cloud Logging: %s", cloud_logging_link)

      self.proxy_pod_name = gke_utils.wait_for_pod(
          self._proxy_job_name, timeout=self.proxy_ready_timeout
      )

      self._proxy_port, self._port_forward_process = (
          gke_utils.start_port_forwarding(
              f"pod/{self.proxy_pod_name}",
              PROXY_SERVER_PORT,
          )
      )
      gke_utils.wait_for_port_forwarding(
          self._port_forward_process, self._proxy_port
      )

      # Update the JAX backend to use the proxy.
      jax_backend_target = f"{_JAX_BACKEND_TARGET_HOSTNAME}:{self._proxy_port}"
      # Update the JAX config for the inline mode of Shared Pathways Service.
      jax.config.update(_JAX_PLATFORMS_KEY, _JAX_PLATFORM_PROXY)
      jax.config.update(_JAX_BACKEND_TARGET_KEY, jax_backend_target)
      # Update the environment variables for the CLI mode of Shared Pathways
      # Service.
      os.environ[_JAX_PLATFORMS_KEY.upper()] = _JAX_PLATFORM_PROXY
      os.environ[_JAX_BACKEND_TARGET_KEY.upper()] = jax_backend_target

      pathwaysutils.initialize()
      _logger.info(
          "Interactive supercomputing proxy client ready for cluster '%s'.",
          self.cluster,
      )
      return self
    except BaseException as e:
      _logger.exception("Error setting up Pathways proxy: %r", e)
      # If any part of setup fails after deployment, cleanup.
      self._cleanup()
      raise

  def __exit__(self, exc_type, exc_value, traceback):
    """Exits the context manager."""
    _logger.info("Exiting ISCPathways context.")
    self._cleanup()

  def _cleanup(self) -> None:
    """Cleans up resources created by the ISCPathways context."""
    with self._cleanup_lock:
      # Ensure that cleanup logic only runs once, even if triggered by
      # multiple events (like a signal and a normal context exit).
      if self._cleaned_up:
        return
      self._cleaned_up = True

      atexit.unregister(self._cleanup)
      self._restore_signal_handlers()

      # Clear JAX caches and run garbage collection.
      _logger.info("Starting Pathways proxy cleanup.")
      jax_backend.clear_backends()
      jax.clear_caches()
      gc.collect()
      _logger.info("Cleared JAX caches and ran garbage collection.")

      # Terminate the port forwarding process.
      if self._port_forward_process:
        _logger.info(
            "Terminating port forwarding process (PID %s)...",
            getattr(self._port_forward_process, "pid", "unknown"),
        )
        try:
          gke_utils.terminate_process(
              self._port_forward_process, process_name="Port forwarding"
          )
        finally:
          self._port_forward_process = None

      # Terminate the log streaming process.
      if self._log_process:
        _logger.info(
            "Terminating log streaming process (PID %s)...",
            getattr(self._log_process, "pid", "unknown"),
        )
        try:
          gke_utils.terminate_process(
              self._log_process, process_name="Log streaming"
          )
        finally:
          self._log_process = None

      # Ending the log stream stops `_wait_for_placement`. Wait for it so that
      # it cannot record placement metrics after the final ones below.
      if (
          self._placement_thread is not None
          and self._placement_thread is not threading.current_thread()
      ):
        self._placement_thread.join(timeout=_PLACEMENT_THREAD_JOIN_TIMEOUT_S)
      self._record_final_metrics()

      # Delete the proxy GKE job.
      if self._proxy_job_name and self._proxy_deployed:
        _logger.info("Deleting Pathways proxy...")
        try:
          gke_utils.delete_gke_resource("job", self._proxy_job_name)
          _logger.info("Pathways proxy GKE job deletion complete.")
        except Exception as e:  # pylint: disable=broad-exception-caught
          _logger.exception(
              "Failed to delete Pathways proxy GKE job: %r", e
          )

      # Restore JAX variables.
      _logger.info("Restoring JAX env and config variables...")
      _restore_env_var(_JAX_PLATFORMS_KEY.upper(), self._old_jax_platforms)
      _restore_env_var(
          _JAX_BACKEND_TARGET_KEY.upper(), self._old_jax_backend_target
      )
      jax.config.update(_JAX_PLATFORMS_KEY, self._old_jax_platforms_config)
      jax.config.update(
          _JAX_BACKEND_TARGET_KEY, self._old_jax_backend_target_config
      )
      _logger.info("JAX variables restored.")

      # Send the buffered metrics last, since this can wait for the Cloud
      # Monitoring sampling window and should not delay releasing resources.
      self.metrics_collector.close()

  def _record_final_metrics(self) -> None:
    """Records the metric values for the end of this session.

    Gauges keep their last value until the time series goes stale, so reset
    the ones that this session set to a non-zero value.
    """
    if self.placement_complete.is_set():
      self.metrics_collector.record_active_user(False)
      self.metrics_collector.record_capacity_in_use(0)
    elif self._proxy_deployed:
      # The user was waiting for capacity and never got it.
      self.metrics_collector.record_user_waiting(False)


def _get_username() -> str:
  """Gets the username from the environment.

  If the username contains an underscore, splits on '_' and uses the first
  portion.

  Returns:
    The sanitized username, or 'user' if unavailable.
  """
  username = os.environ.get("USER", "user")
  if "_" in username:
    username = username.split("_")[0]
  return username or "user"


@contextlib.contextmanager
def connect(
    *,
    cluster: str,
    project: str,
    region: str,
    gcs_bucket: str,
    pathways_service: str,
    expected_tpu_instances: Mapping[str, int],
    proxy_job_name: str | None = None,
    proxy_server_image: str | None = None,
    proxy_options: Sequence[str] | None = None,
    collect_service_metrics: bool = False,
    proxy_ready_timeout: int = gke_utils.DEFAULT_POD_READY_TIMEOUT_S,
    metrics_regex: str | None = None,
    metrics_endpoint: str | None = None,
) -> Iterator["_ISCPathways"]:
  """Connects to a Pathways server if the cluster exists. If not, creates it.

  Args:
    cluster: The name of the GKE cluster.
    project: The GCP project ID.
    region: The GCP region.
    gcs_bucket: The Google Cloud Storage bucket to use for scratch space.
    pathways_service: The service name and port of the Pathways head pod.
    expected_tpu_instances: A dictionary mapping TPU machine types to the number
      of instances. For example: {"tpuv6e:2x2": 2}
    proxy_job_name: The name to use for the deployed proxy. If not provided, a
      random name will be generated.
    proxy_server_image: (Deprecated) The proxy server image to use. If not
      provided, it will be auto-detected from the Pathways service. If the given
      proxy image is incompatible with the Pathways service, it will be
      replaced with the compatible proxy image.
    proxy_options: Configuration options for the Pathways proxy. If not
      provided, no extra options will be used.
    collect_service_metrics: Whether to collect usage metrics for Shared
      Pathways Service.
    proxy_ready_timeout: The maximum time in seconds to wait for the proxy pod
      to become ready. This includes the time the cluster autoscaler needs to
      add a node when no existing node has room for the proxy pod.
    metrics_regex: If set, the proxy exports the Pathways metrics whose public
      names (e.g., `pathways_pipe_message_latency_milliseconds`) contain a
      match of this RE2 regular expression (e.g.,
      `"compilation|chip_seconds|errors"`, or `"."` for all of them) over
      OTLP/gRPC, like `PathwaysJobSet.with_metrics`. By default, it pushes them
      to the Google-Built OpenTelemetry Collector at
      `http://opentelemetry-collector.opentelemetry.svc.cluster.local:4317`,
      which writes them to Cloud Monitoring. Also sets `OTEL_SERVICE_NAME` and
      `OTEL_RESOURCE_ATTRIBUTES` on the proxy to identify where the metrics
      come from. Requires Pathways images built on or after 2026-12-04.
    metrics_endpoint: Optional OTLP endpoint of another collector, an
      `http://` or `https://` URL (e.g.,
      `"http://my-collector.monitoring:4317"`). Sets
      `OTEL_EXPORTER_OTLP_ENDPOINT` on the proxy. Requires `metrics_regex`.

  Yields:
    The Pathways manager.
  """
  if proxy_server_image is not None:
    warnings.warn(
        "`proxy_server_image` is deprecated and will be removed in a future"
        " release. The proxy server image is automatically detected from the"
        " Pathways service.",
        DeprecationWarning,
        stacklevel=2,
    )
  _logger.info("Validating Pathways service and TPU instances...")
  validators.validate_pathways_service(pathways_service)
  validators.validate_tpu_instances(expected_tpu_instances)
  validators.validate_proxy_options(proxy_options)
  validators.validate_metrics_options(metrics_regex, metrics_endpoint)
  gke_utils.ensure_cluster_credentials(
      cluster=cluster, project=project, location=region
  )

  server_image, sidecar_image = gke_utils.get_pathways_service_images(
      pathways_service
  )
  compatible_proxy_image = gke_utils.get_compatible_proxy_server_image(
      server_image
  )
  _logger.info(
      "Auto-detected compatible proxy server image: %s", compatible_proxy_image
  )
  if proxy_server_image and proxy_server_image != compatible_proxy_image:
    _logger.warning(
        "The provided proxy image '%s' is incompatible with the service"
        " '%s'. Replacing it with the compatible proxy image '%s'.",
        proxy_server_image,
        pathways_service,
        compatible_proxy_image,
    )
  proxy_server_image = compatible_proxy_image

  proxy_options_obj = dataclasses.replace(
      ProxyOptions.from_list(proxy_options),
      metrics_regex=metrics_regex,
      metrics_endpoint=metrics_endpoint,
  )
  if sidecar_image:
    jobset_name = gke_utils.extract_jobset_name(pathways_service)
    _, sidecar_versions = gke_utils.get_sidecar_versions(
        jobset_name, sidecar_image=sidecar_image
    )
    _logger.info(
        "\n%s",
        validators.format_sidecar_versions(
            pathways_service, sidecar_image, sidecar_versions
        ),
    )
    if proxy_options_obj.sidecar:
      validators.validate_sidecar_image_versions(
          sidecar_image, sidecar_versions=sidecar_versions
      )
  _logger.info("Validation complete.")

  if not proxy_job_name:
    username = _get_username()
    random_suffix = "".join(
        random.choices(string.ascii_lowercase + string.digits, k=5)
    )
    proxy_job_name = f"isc-proxy-{username}-{random_suffix}"

  _logger.info("Starting ISCPathways context.")
  with _ISCPathways(
      cluster=cluster,
      project=project,
      region=region,
      gcs_bucket=gcs_bucket,
      pathways_service=pathways_service,
      expected_tpu_instances=expected_tpu_instances,
      proxy_job_name=proxy_job_name,
      proxy_server_image=proxy_server_image,
      proxy_options=proxy_options_obj,
      collect_service_metrics=collect_service_metrics,
      proxy_ready_timeout=proxy_ready_timeout,
  ) as t:
    if t.proxy_pod_name:
      num_slices = sum(t.expected_tpu_instances.values())
      t._log_process = gke_utils.stream_pod_logs(t.proxy_pod_name)
      placement_thread = threading.Thread(
          target=_wait_for_placement,
          args=(
              t._log_process,
              num_slices,
              t.metrics_collector,
              t.start_time,
              t.total_chips,
              t.placement_complete,
          ),
          daemon=True,
      )
      placement_thread.start()
      t._placement_thread = placement_thread  # pylint: disable=protected-access
    else:
      _logger.warning(
          "proxy_pod_name not set on _ISCPathways instance, skipping background"
          " _wait_for_placement."
      )
    yield t

