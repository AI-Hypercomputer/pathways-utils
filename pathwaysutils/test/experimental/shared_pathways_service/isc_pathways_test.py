"""Tests for the ISCPathways class.
"""
import dataclasses
import io
import os
import signal
import subprocess
import threading
from typing import Any
from unittest import mock

from absl import flags
from absl.testing import absltest
from absl.testing import parameterized
from pathwaysutils.experimental.shared_pathways_service import isc_pathways
from pathwaysutils.experimental.shared_pathways_service import validators
import yaml


class ISCPathwaysTest(parameterized.TestCase):
  """Tests for the ISCPathways class."""

  def setUp(self):
    super().setUp()
    self.mock_stream_pod_logs = self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "stream_pod_logs", autospec=True
        )
    )
    # By default, pretend the kube config does not already point at the
    # cluster so that credentials are fetched.
    self.mock_is_current_kube_context = self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "_is_current_kube_context", autospec=True
        )
    )
    self.mock_is_current_kube_context.return_value = False

  def test_wait_for_placement_success(self):
    """Tests that _wait_for_placement correctly processes logs."""
    mock_process = mock.create_autospec(subprocess.Popen, instance=True)
    mock_process.stdout = io.StringIO(
        "Some log\nPlacement info\nTransition slice\nSignaling to RM\nunplaced"
        " -> placed\n"
    )
    mock_metrics_collector = mock.Mock()
    placement_complete = threading.Event()

    isc_pathways._wait_for_placement(
        mock_process,
        num_slices=1,
        metrics_collector_inst=mock_metrics_collector,
        placement_complete=placement_complete,
    )

    mock_metrics_collector.record_active_user.assert_called_once_with(True)
    mock_metrics_collector.record_user_waiting.assert_called_once_with(False)
    self.assertTrue(placement_complete.is_set())

  def test_wait_for_placement_empty_stdout_raises(self):
    """Tests that _wait_for_placement terminates and raises if stdout is None."""
    mock_process = mock.create_autospec(subprocess.Popen, instance=True)
    mock_process.stdout = None
    mock_process.communicate.return_value = ("", "error details")

    with self.assertRaises(RuntimeError):
      isc_pathways._wait_for_placement(
          mock_process,
          num_slices=1,
          metrics_collector_inst=mock.Mock(),
      )
    mock_process.terminate.assert_called_once()

  def test_wait_for_placement_reports_metrics(self):
    """Tests that _wait_for_placement reports metrics on success."""
    mock_process = mock.create_autospec(subprocess.Popen, instance=True)
    mock_process.stdout = io.StringIO("Some log\nunplaced -> placed\n")

    mock_metrics_collector = mock.Mock()
    start_time = 100.0

    with mock.patch("time.time", return_value=150.0):
      isc_pathways._wait_for_placement(
          mock_process,
          num_slices=1,
          metrics_collector_inst=mock_metrics_collector,
          start_time=start_time,
      )

    mock_metrics_collector.record_assignment_time.assert_called_once_with(50.0)
    mock_metrics_collector.record_successful_request.assert_called_once()

  def test_deploy_pathways_proxy_server_success(self):
    mock_deploy_gke_yaml = self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "deploy_gke_yaml", autospec=True
        )
    )
    pathways_service = "test-service:8080"
    proxy_name = "test-proxy"
    expected_instances = {"tpuv6e:2x2": 2}
    gcs_bucket = "test-bucket"

    isc_pathways._deploy_pathways_proxy_server(
        pathways_service=pathways_service,
        proxy_job_name=proxy_name,
        expected_instances=expected_instances,
        gcs_scratch_location=gcs_bucket,
        proxy_server_image="test-image:latest",
        proxy_options=isc_pathways.ProxyOptions(use_insecure_credentials=False),
    )

    mock_deploy_gke_yaml.assert_called_once_with(mock.ANY, action="create")
    substituted_yaml = mock_deploy_gke_yaml.call_args[0][0]
    self.assertIn("name: test-proxy", substituted_yaml)
    self.assertIn(
        "--resource_manager_address=test-service:8080", substituted_yaml
    )
    self.assertIn("--gcs_scratch_location=test-bucket", substituted_yaml)
    self.assertIn(
        "--virtual_instances=tpuv6e:2x2,tpuv6e:2x2", substituted_yaml
    )
    self.assertIn('image: "test-image:latest"', substituted_yaml)
    # Extract the env section and check that it doesn't contain any - name:
    # entries.
    env_section = substituted_yaml.split("env:\n")[1].split("ports:")[0]
    self.assertNotIn("- name:", env_section)

  def test_deploy_pathways_proxy_server_image_escaping(self):
    mock_deploy_gke_yaml = self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "deploy_gke_yaml", autospec=True
        )
    )
    pathways_service = "test-service:8080"
    proxy_name = "test-proxy"
    expected_instances = {"tpuv6e:2x2": 1}
    gcs_bucket = "test-bucket"
    malicious_image = 'gcr.io/image:latest"\n- command: [pwn]\\\n'

    isc_pathways._deploy_pathways_proxy_server(
        pathways_service=pathways_service,
        proxy_job_name=proxy_name,
        expected_instances=expected_instances,
        gcs_scratch_location=gcs_bucket,
        proxy_server_image=malicious_image,
        proxy_options=isc_pathways.ProxyOptions(use_insecure_credentials=False),
    )

    mock_deploy_gke_yaml.assert_called_once_with(mock.ANY, action="create")
    substituted_yaml = mock_deploy_gke_yaml.call_args[0][0]
    self.assertIn(
        'image: "gcr.io/image:latest\\"\\n- command: [pwn]\\\\\\n"',
        substituted_yaml,
    )


  def test_deploy_pathways_proxy_server_with_insecure_credentials_success(self):
    mock_deploy_gke_yaml = self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "deploy_gke_yaml", autospec=True
        )
    )
    pathways_service = "test-service:8080"
    proxy_name = "test-proxy"
    expected_instances = {"tpuv6e:2x2": 2}
    gcs_bucket = "test-bucket"

    isc_pathways._deploy_pathways_proxy_server(
        pathways_service=pathways_service,
        proxy_job_name=proxy_name,
        expected_instances=expected_instances,
        gcs_scratch_location=gcs_bucket,
        proxy_server_image="test-image:latest",
        proxy_options=isc_pathways.ProxyOptions(use_insecure_credentials=True),
    )

    mock_deploy_gke_yaml.assert_called_once_with(mock.ANY, action="create")
    substituted_yaml = mock_deploy_gke_yaml.call_args[0][0]
    self.assertIn("env:", substituted_yaml)
    self.assertIn(
        "- name: IFRT_PROXY_USE_INSECURE_GRPC_CREDENTIALS", substituted_yaml
    )
    self.assertIn('value: "true"', substituted_yaml)

  def test_deploy_pathways_proxy_server_with_xla_flags_success(self):
    mock_deploy_gke_yaml = self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "deploy_gke_yaml", autospec=True
        )
    )
    pathways_service = "test-service:8080"
    proxy_name = "test-proxy"
    expected_instances = {"tpuv6e:2x2": 1}
    gcs_bucket = "test-bucket"
    isc_pathways._deploy_pathways_proxy_server(
        pathways_service=pathways_service,
        proxy_job_name=proxy_name,
        expected_instances=expected_instances,
        gcs_scratch_location=gcs_bucket,
        proxy_server_image="test-image:latest",
        proxy_options=isc_pathways.ProxyOptions(
            xla_flags=["--xla_flag1", "--xla_flag2"]
        ),
    )
    mock_deploy_gke_yaml.assert_called_once_with(mock.ANY, action="create")
    substituted_yaml = mock_deploy_gke_yaml.call_args[0][0]
    self.assertIn("- --xla_flag1", substituted_yaml)
    self.assertIn("- --xla_flag2", substituted_yaml)

  def test_deploy_pathways_proxy_server_with_sidecar_success(self):
    mock_deploy_gke_yaml = self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "deploy_gke_yaml", autospec=True
        )
    )
    pathways_service = "test-service:8080"
    proxy_name = "test-proxy"
    expected_instances = {"tpuv6e:2x2": 1}
    gcs_bucket = "test-bucket"
    isc_pathways._deploy_pathways_proxy_server(
        pathways_service=pathways_service,
        proxy_job_name=proxy_name,
        expected_instances=expected_instances,
        gcs_scratch_location=gcs_bucket,
        proxy_server_image="test-image:latest",
        proxy_options=isc_pathways.ProxyOptions(sidecar=True),
    )
    mock_deploy_gke_yaml.assert_called_once_with(mock.ANY, action="create")
    substituted_yaml = mock_deploy_gke_yaml.call_args[0][0]
    self.assertIn("- --sidecar_name=external", substituted_yaml)

  def _deploy_and_get_proxy_container(
      self, proxy_options: isc_pathways.ProxyOptions
  ) -> dict[str, Any]:
    """Deploys the proxy and returns the parsed proxy container spec."""
    mock_deploy_gke_yaml = self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "deploy_gke_yaml", autospec=True
        )
    )
    isc_pathways._deploy_pathways_proxy_server(
        pathways_service="test-service:8080",
        proxy_job_name="test-proxy",
        expected_instances={"tpuv6e:2x2": 1},
        gcs_scratch_location="test-bucket",
        proxy_server_image="test-image:latest",
        proxy_options=proxy_options,
    )
    mock_deploy_gke_yaml.assert_called_once_with(mock.ANY, action="create")
    job = yaml.safe_load(mock_deploy_gke_yaml.call_args[0][0])
    (container,) = job["spec"]["template"]["spec"]["containers"]
    return container

  def test_deploy_pathways_proxy_server_without_metrics(self):
    container = self._deploy_and_get_proxy_container(
        isc_pathways.ProxyOptions()
    )

    self.assertFalse(
        any(arg.startswith("--metrics_regex") for arg in container["args"])
    )
    self.assertIsNone(container["env"])

  def test_deploy_pathways_proxy_server_with_metrics(self):
    container = self._deploy_and_get_proxy_container(
        isc_pathways.ProxyOptions(
            use_insecure_credentials=True,
            metrics_regex='compilation|errors: "#x"',
        )
    )

    self.assertEqual(
        container["args"][-1], '--metrics_regex=compilation|errors: "#x"'
    )
    self.assertEqual(
        container["env"],
        [
            {
                "name": "IFRT_PROXY_USE_INSECURE_GRPC_CREDENTIALS",
                "value": "true",
            },
            {"name": "OTEL_SERVICE_NAME", "value": "pathways-proxy"},
            {
                "name": "K8S_POD_NAME",
                "valueFrom": {"fieldRef": {"fieldPath": "metadata.name"}},
            },
            {
                "name": "K8S_POD_UID",
                "valueFrom": {"fieldRef": {"fieldPath": "metadata.uid"}},
            },
            {
                "name": "OTEL_RESOURCE_ATTRIBUTES",
                "value": (
                    "k8s.pod.name=$(K8S_POD_NAME),k8s.pod.uid=$(K8S_POD_UID)"
                ),
            },
        ],
    )

  def test_deploy_pathways_proxy_server_with_metrics_endpoint(self):
    container = self._deploy_and_get_proxy_container(
        isc_pathways.ProxyOptions(
            metrics_regex=".",
            metrics_endpoint="http://my-collector.monitoring:4317",
        )
    )

    self.assertEqual(container["args"][-1], "--metrics_regex=.")
    self.assertEqual(
        [var["name"] for var in container["env"]],
        [
            "OTEL_SERVICE_NAME",
            "K8S_POD_NAME",
            "K8S_POD_UID",
            "OTEL_RESOURCE_ATTRIBUTES",
            "OTEL_EXPORTER_OTLP_ENDPOINT",
        ],
    )
    self.assertEqual(
        container["env"][-1]["value"], "http://my-collector.monitoring:4317"
    )

  @parameterized.named_parameters(
      ("document_markers", "a --- b ... c"),
      ("yaml_indicators", "a: b # c |- ${PROXY_JOB_NAME} $(X) 'e' \"f\" \\g"),
      ("escaped_control_characters", "a\\r\\n\\x00b"),
  )
  def test_deploy_pathways_proxy_server_with_metrics_regex_special_characters(
      self, metrics_regex
  ):
    mock_deploy_gke_yaml = self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "deploy_gke_yaml", autospec=True
        )
    )
    isc_pathways._deploy_pathways_proxy_server(
        pathways_service="test-service:8080",
        proxy_job_name="test-proxy",
        expected_instances={"tpuv6e:2x2": 1},
        gcs_scratch_location="test-bucket",
        proxy_server_image="test-image:latest",
        proxy_options=isc_pathways.ProxyOptions(metrics_regex=metrics_regex),
    )
    substituted_yaml = mock_deploy_gke_yaml.call_args[0][0]

    # The value stays on one line and the manifest stays a single document.
    (job,) = list(yaml.safe_load_all(substituted_yaml))
    (container,) = job["spec"]["template"]["spec"]["containers"]
    self.assertEqual(
        container["args"][-1], f"--metrics_regex={metrics_regex}"
    )
    self.assertEqual(job["metadata"]["name"], "test-proxy")
    self.assertNotIn("\r", substituted_yaml)
    self.assertNotIn("\n---", substituted_yaml)

  @parameterized.named_parameters(
      ("carriage_return", "a\rb"),
      ("control_characters", "a\x00\x1b\x7fb"),
      ("document_boundary", "a\n---\nkind: Pod\n...\nb"),
      ("crlf_document_boundary", "a\r\n---\r\nb"),
      ("line_separator", "a\u2028b"),
      ("next_line", "a\x85b"),
      ("non_bmp", "a\U0001f600b"),
  )
  def test_proxy_options_rejects_non_printable_ascii_metrics_regex(
      self, metrics_regex
  ):
    with self.assertRaisesRegex(
        ValueError, "metrics_regex must only contain printable ASCII characters"
    ):
      isc_pathways.ProxyOptions(metrics_regex=metrics_regex)

  @parameterized.named_parameters(
      dict(
          testcase_name="invalid_regex",
          metrics_regex="a\n---\nkind: Pod",
          metrics_endpoint=None,
          expected_regex=(
              "metrics_regex must only contain printable ASCII characters"
          ),
      ),
      dict(
          testcase_name="endpoint_without_regex",
          metrics_regex=None,
          metrics_endpoint="http://collector:4317",
          expected_regex="metrics_endpoint requires metrics_regex to be set",
      ),
  )
  def test_deploy_pathways_proxy_server_validates_changed_metrics_options(
      self, metrics_regex, metrics_endpoint, expected_regex
  ):
    mock_deploy_gke_yaml = self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "deploy_gke_yaml", autospec=True
        )
    )
    proxy_options = isc_pathways.ProxyOptions(metrics_regex=".")
    proxy_options.metrics_regex = metrics_regex
    proxy_options.metrics_endpoint = metrics_endpoint

    with self.assertRaisesRegex(ValueError, expected_regex):
      isc_pathways._deploy_pathways_proxy_server(
          pathways_service="test-service:8080",
          proxy_job_name="test-proxy",
          expected_instances={"tpuv6e:2x2": 1},
          gcs_scratch_location="test-bucket",
          proxy_server_image="test-image:latest",
          proxy_options=proxy_options,
      )
    mock_deploy_gke_yaml.assert_not_called()

  def test_proxy_options_validates_metrics_options(self):
    with self.assertRaisesRegex(ValueError, "metrics_regex must not be empty"):
      isc_pathways.ProxyOptions(metrics_regex="")
    with self.assertRaisesRegex(
        ValueError, "metrics_endpoint requires metrics_regex"
    ):
      isc_pathways.ProxyOptions(metrics_endpoint="http://collector:4317")
    with self.assertRaisesRegex(
        ValueError, "metrics_endpoint must be an http:// or https:// URL"
    ):
      dataclasses.replace(
          isc_pathways.ProxyOptions(metrics_regex="."),
          metrics_endpoint="http://collector:4317\r\n---",
      )

  def test_proxy_options_from_list(self):
    """Tests ProxyOptions.from_list with varied input formats."""
    # Standard valid input
    self.assertTrue(
        isc_pathways.ProxyOptions.from_list(
            ["use_insecure_credentials:true"]
        ).use_insecure_credentials
    )
    # Case sensitivity and whitespace
    self.assertTrue(
        isc_pathways.ProxyOptions.from_list(
            [" USE_INSECURE_CREDENTIALS : True "]
        ).use_insecure_credentials
    )
    # Valid false
    self.assertFalse(
        isc_pathways.ProxyOptions.from_list(
            ["use_insecure_credentials:false"]
        ).use_insecure_credentials
    )
    # Empty and None
    self.assertFalse(
        isc_pathways.ProxyOptions.from_list([]).use_insecure_credentials
    )
    self.assertFalse(
        isc_pathways.ProxyOptions.from_list(None).use_insecure_credentials
    )
    # Invalid formats and unknown keys
    self.assertFalse(
        isc_pathways.ProxyOptions.from_list(
            ["invalid_format", "unknown_key:value"]
        ).use_insecure_credentials
    )
    # Invalid value for known key
    self.assertFalse(
        isc_pathways.ProxyOptions.from_list(
            ["use_insecure_credentials:maybe"]
        ).use_insecure_credentials
    )

  def test_proxy_options_from_list_with_sidecar(self):
    """Tests ProxyOptions.from_list parsing the sidecar option."""
    self.assertTrue(
        isc_pathways.ProxyOptions.from_list(["sidecar:true"]).sidecar
    )
    self.assertTrue(
        isc_pathways.ProxyOptions.from_list([" SIDECAR : True "]).sidecar
    )
    self.assertFalse(
        isc_pathways.ProxyOptions.from_list(["sidecar:false"]).sidecar
    )
    self.assertFalse(
        isc_pathways.ProxyOptions.from_list([]).sidecar
    )
    self.assertFalse(
        isc_pathways.ProxyOptions.from_list(None).sidecar
    )

  @parameterized.named_parameters(
      (
          "standard_valid",
          ['xla_flags:"--xla_flag1 --xla_flag2"'],
          ["--xla_flag1", "--xla_flag2"],
      ),
      ("single_flag", ['xla_flags:"--xla_flag1"'], ["--xla_flag1"]),
      (
          "no_quotes",
          ["xla_flags:--xla_flag1 --xla_flag2"],
          ["--xla_flag1", "--xla_flag2"],
      ),
  )
  def test_proxy_options_from_list_with_xla_flags(
      self, input_list, expected_flags
  ):
    options = isc_pathways.ProxyOptions.from_list(input_list)
    self.assertEqual(options.xla_flags, expected_flags)

  def test_proxy_options_from_list_with_xla_flags_failure(self):
    with self.assertRaisesRegex(
        flags.ValidationError, "must start with '--xla_'"
    ):
      isc_pathways.ProxyOptions.from_list(["xla_flags:--not_xla_flag"])

  def test_deploy_pathways_proxy_server_failure(self):
    mock_deploy_gke_yaml = self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "deploy_gke_yaml", autospec=True
        )
    )

    mock_deploy_gke_yaml.side_effect = subprocess.CalledProcessError(
        returncode=1, cmd="kubectl", stderr="error"
    )

    with self.assertRaises(subprocess.CalledProcessError):
      isc_pathways._deploy_pathways_proxy_server(
          pathways_service="service:1234",
          proxy_job_name="proxy",
          expected_instances={"tpuv6e:2x2": 1},
          gcs_scratch_location="bucket",
          proxy_server_image="test-image:latest",
      )

  def test_deploy_pathways_proxy_server_file_not_found(self):
    """Tests ValueError when PROXY_FILEPATH is not found.

    Ensures that _deploy_pathways_proxy_server raises a ValueError if the
    PROXY_FILEPATH cannot be read.
    """
    mock_open = self.enter_context(
        mock.patch("builtins.open", autospec=True)
    )
    mock_open.side_effect = OSError("File not found")

    with self.assertRaisesRegex(ValueError, "Could not read file:"):
      isc_pathways._deploy_pathways_proxy_server(
          pathways_service="service:1234",
          proxy_job_name="proxy",
          expected_instances={"tpuv6e:2x2": 1},
          gcs_scratch_location="bucket",
          proxy_server_image="test-image:latest",
      )

    # Ensure open was called with the expected file path.
    mock_open.assert_called_once_with(isc_pathways.PROXY_FILEPATH, "r")

  def test_isc_pathways_pod_wait_failure_raises_error(self):
    """Tests ISCPathways raises an error if pods do not become ready."""
    # Arrange
    mock_deploy = self.enter_context(
        mock.patch.object(
            isc_pathways, "_deploy_pathways_proxy_server",
            autospec=True,
        )
    )
    mock_run = self.enter_context(mock.patch("subprocess.run", autospec=True))
    self.enter_context(
        mock.patch("urllib.parse.quote", return_value="encoded_filter")
    )
    mock_check_pod_ready = self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils,
            "check_pod_ready",
            autospec=True,
            side_effect=RuntimeError(
                "Pod did not become ready within 60 seconds: pod/test-pod-123."
            ),
        )
    )
    # Simulate 'kubectl get' returning a pod, the pod not becoming ready, then
    # 'kubectl delete' succeeding.
    mock_get_pods_result = subprocess.CompletedProcess(
        args=["kubectl", "get", "pods"],
        returncode=0,
        stdout="pod/test-pod-123\n",
    )
    mock_delete_result = subprocess.CompletedProcess(
        args=["kubectl", "delete"],
        returncode=0,
    )
    mock_run.side_effect = [
        # First call for 'get'
        mock_get_pods_result,
        # Second call for 'delete'
        mock_delete_result,
    ]

    # Act & Assert
    with self.assertRaises(RuntimeError) as context:
      with isc_pathways._ISCPathways(
          cluster="test-cluster",
          project="test-project",
          region="test-region",
          gcs_bucket="test-bucket",
          pathways_service="test-service:1234",
          expected_tpu_instances={"tpuv5:4x4x4": 1},
          proxy_job_name="test-proxy",
          proxy_server_image="test-image:latest",
      ):
        self.fail(
            "ISCPathways context should not be entered because we expect "
            "a RuntimeError to be raised."
        )

    self.assertIn("Pod did not become ready", str(context.exception))
    mock_deploy.assert_called_once()
    mock_check_pod_ready.assert_called_once_with(
        "test-pod-123",
        timeout=isc_pathways.gke_utils.DEFAULT_POD_READY_TIMEOUT_S,
    )

    # Check that subprocess.run was called for get and delete.
    self.assertEqual(mock_run.call_count, 2)
    self.assertIn("get", mock_run.call_args_list[0][0][0])
    self.assertIn("delete", mock_run.call_args_list[1][0][0])

  def test_isc_pathways(self):
    """Tests the full lifecycle of ISCPathways."""
    # Arrange
    self.enter_context(
        mock.patch(
            "pathwaysutils.experimental.shared_pathways_service.gke_utils.socket.create_connection",
            autospec=True,
        )
    )
    mock_pick_unused_port = self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils.portpicker, "pick_unused_port", autospec=True
        )
    )
    mock_deploy = self.enter_context(
        mock.patch.object(
            isc_pathways, "_deploy_pathways_proxy_server",
            autospec=True,
        )
    )
    mock_run = self.enter_context(mock.patch("subprocess.run", autospec=True))
    mock_popen = self.enter_context(
        mock.patch("subprocess.Popen", autospec=True)
    )
    mock_random = self.enter_context(
        mock.patch(
            "pathwaysutils.experimental.shared_pathways_service.isc_pathways.random",
            autospec=True,
        )
    )
    self.enter_context(
        mock.patch.dict(
            os.environ,
            {
                "USER": "testuser",
                "JAX_PLATFORMS": "original_platform",
                "JAX_BACKEND_TARGET": "original_target",
            },
        )
    )
    # Mock jax.config
    mock_jax_config = self.enter_context(
        mock.patch(
            "pathwaysutils.experimental.shared_pathways_service.isc_pathways.jax.config"
        )
    )
    mock_jax_config.jax_platforms = "original_platform_config"
    mock_jax_config.jax_backend_target = "original_target_config"
    mock_jax_config_update = mock_jax_config.update
    mock_clear_backends = self.enter_context(
        mock.patch(
            "pathwaysutils.experimental.shared_pathways_service.isc_pathways.jax_backend.clear_backends",
            autospec=True,
        )
    )
    mock_clear_caches = self.enter_context(
        mock.patch(
            "pathwaysutils.experimental.shared_pathways_service.isc_pathways.jax.clear_caches",
            autospec=True,
        )
    )
    mock_gc_collect = self.enter_context(
        mock.patch(
            "pathwaysutils.experimental.shared_pathways_service.isc_pathways.gc.collect",
            autospec=True,
        )
    )
    mock_metrics_collector = self.enter_context(
        mock.patch.object(
            isc_pathways.metrics_collector, "MetricsCollector", autospec=True
        )
    )
    mock_collector_instance = mock_metrics_collector.return_value
    mock_random.choices.return_value = list("abcde")
    mock_random.randint.return_value = 29005

    # Mock for 'kubectl delete'
    mock_success_result = subprocess.CompletedProcess(
        args=["kubectl"],
        returncode=0,
        stdout="",
    )

    # Mock for 'kubectl get pods'
    mock_get_pods_result = subprocess.CompletedProcess(
        args=["kubectl", "get", "pods"],
        returncode=0,
        stdout="pod/test-pod-123\n",
    )

    mock_run.side_effect = [
        mock_get_pods_result,  # For 'get_pod_from_job'
        mock_success_result,  # For 'kubectl delete job' in __exit__
    ]
    self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils,
            "check_pod_ready",
            autospec=True,
            return_value="test-pod-123",
        )
    )

    mock_pick_unused_port.return_value = 29007

    mock_process = mock_popen.return_value
    mock_process.stdout = io.StringIO(
        f"Forwarding from 127.0.0.1:{mock_pick_unused_port.return_value} ->"
        " 8080\n"
    )
    proxy_job_name = "test-proxy"

    # Act
    with isc_pathways._ISCPathways(
        cluster="test-cluster",
        project="test-project",
        region="test-region",
        gcs_bucket="test-bucket",
        pathways_service="test-service:1234",
        expected_tpu_instances={"tpuv5:4x4x4": 1},
        proxy_job_name=proxy_job_name,
        proxy_server_image="test-image:latest",
        proxy_options=isc_pathways.ProxyOptions(use_insecure_credentials=False),
        collect_service_metrics=True,
    ):
      # Assertions inside the context
      self.assertEqual(
          os.environ["JAX_PLATFORMS"],
          isc_pathways._JAX_PLATFORM_PROXY,
      )
      self.assertEqual(
          os.environ["JAX_BACKEND_TARGET"], "grpc://127.0.0.1:29007",
      )

      expected_jax_calls = [
          mock.call("jax_platforms", "proxy"),
          mock.call("jax_backend_target", "grpc://127.0.0.1:29007"),
      ]
      mock_jax_config_update.assert_has_calls(
          expected_jax_calls, any_order=True
      )
      self.assertEqual(
          os.environ.get("JAX_PLATFORMS"),
          isc_pathways._JAX_PLATFORM_PROXY,
      )
      self.assertEqual(
          os.environ.get("JAX_BACKEND_TARGET"),
          f"{isc_pathways._JAX_BACKEND_TARGET_HOSTNAME}:{mock_pick_unused_port.return_value}",
      )

    # Assertions outside the context (cleanup)
    self.assertEqual(
        os.environ.get("JAX_PLATFORMS"), "original_platform"
    )
    self.assertEqual(
        os.environ.get("JAX_BACKEND_TARGET"), "original_target"
    )

    restoration_calls = [
        mock.call("jax_platforms", "original_platform_config"),
        mock.call("jax_backend_target", "original_target_config"),
    ]
    mock_jax_config_update.assert_has_calls(restoration_calls, any_order=True)

    mock_clear_backends.assert_called_once()
    mock_deploy.assert_called_once()
    mock_clear_caches.assert_called_once()
    mock_gc_collect.assert_called_once()
    mock_metrics_collector.assert_called_once_with(
        "test-project", "test-cluster", "test-proxy"
    )
    mock_collector_instance.record_active_user.assert_not_called()
    mock_collector_instance.record_requested_capacity.assert_called_once_with(
        64
    )
    # The proxy was deployed but placement never completed, so the user stops
    # waiting when the session ends.
    mock_collector_instance.record_user_waiting.assert_has_calls(
        [mock.call(True), mock.call(False)]
    )
    mock_collector_instance.close.assert_called_once()
    mock_run.assert_called_with(
        [
            "kubectl",
            "delete",
            "job",
            "-n",
            "default",
            "--ignore-not-found",
            "--",
            proxy_job_name,
        ],
        check=True,
        capture_output=True,
        text=True,
    )

  def test_connect_skips_credentials_when_kube_config_matches(self):
    """Tests that connect skips fetching credentials for the active context."""
    self.mock_is_current_kube_context.return_value = True
    mock_fetch_creds = self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "fetch_cluster_credentials", autospec=True
        )
    )
    mock_get_images = self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "get_pathways_service_images", autospec=True
        )
    )
    mock_get_images.return_value = (
        "us-docker.pkg.dev/cloud-tpu-v2-images/cloud-pathways/server:latest",
        None,
    )
    mock_isc_pathways = self.enter_context(
        mock.patch.object(isc_pathways, "_ISCPathways", autospec=True)
    )
    self.enter_context(mock.patch("threading.Thread", autospec=True))

    mock_manager_instance = (
        mock_isc_pathways.return_value.__enter__.return_value
    )
    mock_manager_instance.proxy_pod_name = "test-pod-123"
    mock_manager_instance.expected_tpu_instances = {"tpuv6e:2x2": 1}

    with isc_pathways.connect(
        cluster="test-cluster",
        project="test-project",
        region="test-region",
        gcs_bucket="test-bucket",
        pathways_service="test-service-pathways-head:1234",
        expected_tpu_instances={"tpuv6e:2x2": 1},
    ):
      pass

    self.mock_is_current_kube_context.assert_called_once_with(
        cluster="test-cluster", project="test-project", location="test-region"
    )
    mock_fetch_creds.assert_not_called()

  def test_connect_passes_proxy_ready_timeout(self):
    """Tests that connect passes the proxy readiness timeout to the manager."""
    self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "fetch_cluster_credentials", autospec=True
        )
    )
    mock_get_images = self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "get_pathways_service_images", autospec=True
        )
    )
    mock_get_images.return_value = (
        "us-docker.pkg.dev/cloud-tpu-v2-images/cloud-pathways/server:latest",
        None,
    )
    mock_isc_pathways = self.enter_context(
        mock.patch.object(isc_pathways, "_ISCPathways", autospec=True)
    )
    self.enter_context(mock.patch("threading.Thread", autospec=True))
    mock_manager_instance = (
        mock_isc_pathways.return_value.__enter__.return_value
    )
    mock_manager_instance.proxy_pod_name = "test-pod-123"
    mock_manager_instance.expected_tpu_instances = {"tpuv6e:2x2": 1}

    with isc_pathways.connect(
        cluster="test-cluster",
        project="test-project",
        region="test-region",
        gcs_bucket="test-bucket",
        pathways_service="test-service-pathways-head:1234",
        expected_tpu_instances={"tpuv6e:2x2": 1},
        proxy_ready_timeout=900,
    ):
      pass

    self.assertEqual(
        mock_isc_pathways.call_args.kwargs["proxy_ready_timeout"], 900
    )

  def test_connect_success(self):
    """Tests that connect calls the dependencies and yields the manager."""
    # Arrange
    self.enter_context(mock.patch.dict(os.environ, {"USER": "testuser"}))
    mock_random = self.enter_context(
        mock.patch(
            "pathwaysutils.experimental.shared_pathways_service.isc_pathways.random",
            autospec=True,
        )
    )
    mock_random.choices.return_value = list("abcde")
    expected_proxy_job_name = "isc-proxy-testuser-abcde"
    mock_validate_tpu = self.enter_context(
        mock.patch.object(
            isc_pathways.validators, "validate_tpu_instances", autospec=True
        )
    )
    mock_fetch_creds = self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "fetch_cluster_credentials", autospec=True
        )
    )
    mock_get_images = self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "get_pathways_service_images", autospec=True
        )
    )
    mock_get_images.return_value = (
        "us-docker.pkg.dev/cloud-tpu-v2-images/cloud-pathways/server:latest",
        None,
    )
    mock_isc_pathways = self.enter_context(
        mock.patch.object(isc_pathways, "_ISCPathways", autospec=True)
    )
    mock_thread = self.enter_context(
        mock.patch("threading.Thread", autospec=True)
    )

    cluster = "test-cluster"
    project = "test-project"
    region = "test-region"
    bucket = "test-bucket"
    pathways_service = "test-service-pathways-head:1234"
    expected_instances = {"tpuv5:4x4x4": 1}

    mock_manager_instance = (
        mock_isc_pathways.return_value.__enter__.return_value
    )
    mock_manager_instance.proxy_pod_name = "test-pod-123"
    mock_manager_instance.expected_tpu_instances = expected_instances
    mock_manager_instance.metrics_collector = mock.Mock()
    mock_manager_instance.start_time = 100.0

    # Act
    with isc_pathways.connect(
        cluster=cluster,
        project=project,
        region=region,
        gcs_bucket=bucket,
        pathways_service=pathways_service,
        expected_tpu_instances=expected_instances,
    ) as tm:
      # Assert
      mock_validate_tpu.assert_called_once_with(expected_instances)
      mock_fetch_creds.assert_called_once_with(
          cluster_name=cluster, project_id=project, location=region
      )
      mock_isc_pathways.assert_called_once_with(
          cluster=cluster,
          project=project,
          region=region,
          gcs_bucket=bucket,
          pathways_service=pathways_service,
          expected_tpu_instances=expected_instances,
          proxy_job_name=expected_proxy_job_name,
          proxy_server_image=isc_pathways.DEFAULT_PROXY_IMAGE,
          proxy_options=isc_pathways.ProxyOptions(),
          collect_service_metrics=False,
          proxy_ready_timeout=(
              isc_pathways.gke_utils.DEFAULT_POD_READY_TIMEOUT_S
          ),
      )
      self.assertIs(tm, mock_manager_instance)

      # Verify log process captured and thread start
      self.mock_stream_pod_logs.assert_called_once_with("test-pod-123")
      self.assertIs(
          mock_manager_instance._log_process,
          self.mock_stream_pod_logs.return_value,
      )
      mock_thread.assert_called_once_with(
          target=isc_pathways._wait_for_placement,
          args=(
              self.mock_stream_pod_logs.return_value,
              1,
              mock_manager_instance.metrics_collector,
              mock_manager_instance.start_time,
              mock_manager_instance.total_chips,
              mock_manager_instance.placement_complete,
          ),
          daemon=True,
      )
      mock_thread.return_value.start.assert_called_once()

  def test_connect_with_non_existent_cluster_raises_error(self):
    """Tests that connect raises an error if the cluster doesn't exist."""
    mock_fetch_creds = self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "fetch_cluster_credentials", autospec=True
        )
    )
    mock_fetch_creds.side_effect = subprocess.CalledProcessError(
        returncode=1, cmd="gcloud", stderr="cluster not found"
    )
    with self.assertRaises(subprocess.CalledProcessError):
      with isc_pathways.connect(
          cluster="non-existent-cluster",
          project="test-project",
          region="test-zone",
          gcs_bucket="test-bucket",
          pathways_service="test-service:1234",
          expected_tpu_instances={"tpuv6e:2x2": 1},
      ):
        self.fail("ISCPathways context should not be entered.")

  def test_connect_with_tpuv3_raises_error(self):
    """Tests that connect raises an error for tpuv3 configurations."""
    with self.assertRaisesRegex(
        ValueError,
        "Unrecognized instance format: tpuv3:4x4.",
    ):
      with isc_pathways.connect(
          cluster="test-cluster",
          project="test-project",
          region="test-zone",
          gcs_bucket="test-bucket",
          pathways_service="test-service:1234",
          expected_tpu_instances={
              "tpuv3:4x4": 1
          },
      ):
        self.fail("ISCPathways context should not be entered.")

  def test_connect_passes_collect_service_metrics(self):
    """Tests that connect passes collect_service_metrics to _ISCPathways."""
    self.enter_context(mock.patch.dict(os.environ, {"USER": "testuser"}))
    self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "fetch_cluster_credentials", autospec=True
        )
    )
    mock_get_images = self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "get_pathways_service_images", autospec=True
        )
    )
    mock_get_images.return_value = (
        "us-docker.pkg.dev/cloud-tpu-v2-images/cloud-pathways/server:latest",
        None,
    )
    mock_isc_pathways = self.enter_context(
        mock.patch.object(isc_pathways, "_ISCPathways", autospec=True)
    )
    self.enter_context(mock.patch("threading.Thread", autospec=True))
    self.enter_context(
        mock.patch.object(
            isc_pathways.validators, "validate_tpu_instances", autospec=True
        )
    )

    mock_manager_instance = (
        mock_isc_pathways.return_value.__enter__.return_value
    )
    mock_manager_instance.proxy_pod_name = "test-pod-123"
    mock_manager_instance.expected_tpu_instances = {"tpuv6e:2x2": 1}

    with isc_pathways.connect(
        cluster="test-cluster",
        project="test-project",
        region="test-region",
        gcs_bucket="test-bucket",
        pathways_service="test-service-pathways-head:1234",
        expected_tpu_instances={"tpuv6e:2x2": 1},
        collect_service_metrics=True,
    ):
      pass

    mock_isc_pathways.assert_called_once()
    _, kwargs = mock_isc_pathways.call_args
    self.assertTrue(kwargs["collect_service_metrics"])

  def test_connect_passes_metrics_options(self):
    """Tests that connect passes the metrics options in the proxy options."""
    self.enter_context(mock.patch.dict(os.environ, {"USER": "testuser"}))
    self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "fetch_cluster_credentials", autospec=True
        )
    )
    mock_get_images = self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "get_pathways_service_images", autospec=True
        )
    )
    mock_get_images.return_value = (
        "us-docker.pkg.dev/cloud-tpu-v2-images/cloud-pathways/server:latest",
        None,
    )
    mock_isc_pathways = self.enter_context(
        mock.patch.object(isc_pathways, "_ISCPathways", autospec=True)
    )
    self.enter_context(mock.patch("threading.Thread", autospec=True))
    mock_manager_instance = (
        mock_isc_pathways.return_value.__enter__.return_value
    )
    mock_manager_instance.proxy_pod_name = "test-pod-123"
    mock_manager_instance.expected_tpu_instances = {"tpuv6e:2x2": 1}

    with isc_pathways.connect(
        cluster="test-cluster",
        project="test-project",
        region="test-region",
        gcs_bucket="test-bucket",
        pathways_service="test-service-pathways-head:1234",
        expected_tpu_instances={"tpuv6e:2x2": 1},
        proxy_options=["sidecar:true"],
        metrics_regex=".",
        metrics_endpoint="http://my-collector.monitoring:4317",
    ):
      pass

    self.assertEqual(
        mock_isc_pathways.call_args.kwargs["proxy_options"],
        isc_pathways.ProxyOptions(
            sidecar=True,
            metrics_regex=".",
            metrics_endpoint="http://my-collector.monitoring:4317",
        ),
    )

  def test_connect_with_invalid_metrics_options_raises_error(self):
    """Tests that connect validates the metrics options before deploying."""
    mock_fetch_creds = self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "fetch_cluster_credentials", autospec=True
        )
    )

    with self.assertRaisesRegex(
        ValueError, "metrics_endpoint requires metrics_regex"
    ):
      with isc_pathways.connect(
          cluster="test-cluster",
          project="test-project",
          region="test-region",
          gcs_bucket="test-bucket",
          pathways_service="test-service:1234",
          expected_tpu_instances={"tpuv6e:2x2": 1},
          metrics_endpoint="http://my-collector.monitoring:4317",
      ):
        self.fail("ISCPathways context should not be entered.")
    mock_fetch_creds.assert_not_called()

  def test_connect_with_sidecar_validation_success(self):
    self.enter_context(mock.patch.dict(os.environ, {"USER": "testuser"}))
    self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "fetch_cluster_credentials", autospec=True
        )
    )
    sidecar_img = "us-docker.pkg.dev/.../sidecar:20260423-python_3.12-jax_0.10.0"
    mock_get_images = self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "get_pathways_service_images", autospec=True
        )
    )
    mock_get_images.return_value = (
        "us-docker.pkg.dev/cloud-tpu-v2-images/cloud-pathways/server:latest",
        sidecar_img,
    )
    expected_versions = validators.SidecarVersions(
        python_version="3.12", jax_version="0.10.0", jaxlib_version="0.10.0"
    )
    mock_get_sidecar_versions = self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils,
            "get_sidecar_versions",
            autospec=True,
            return_value=(sidecar_img, expected_versions),
        )
    )
    mock_validate_versions = self.enter_context(
        mock.patch.object(
            isc_pathways.validators,
            "validate_sidecar_image_versions",
            autospec=True,
        )
    )
    mock_isc_pathways = self.enter_context(
        mock.patch.object(isc_pathways, "_ISCPathways", autospec=True)
    )
    self.enter_context(mock.patch("threading.Thread", autospec=True))

    mock_manager_instance = (
        mock_isc_pathways.return_value.__enter__.return_value
    )
    mock_manager_instance.proxy_pod_name = "test-pod-123"
    mock_manager_instance.expected_tpu_instances = {"tpuv6e:2x2": 1}

    with self.assertLogs(isc_pathways._logger, level="INFO") as log_cm:
      with isc_pathways.connect(
          cluster="test-cluster",
          project="test-project",
          region="test-region",
          gcs_bucket="test-bucket",
          pathways_service="test-service-pathways-head:1234",
          expected_tpu_instances={"tpuv6e:2x2": 1},
          proxy_options=["sidecar:true"],
      ):
        pass

    self.assertTrue(
        any(
            "Colocated Python sidecar found for Pathways service" in msg
            and "JAX: 0.10.0" in msg
            for msg in log_cm.output
        )
    )
    mock_get_images.assert_called_once_with(
        "test-service-pathways-head:1234"
    )
    mock_get_sidecar_versions.assert_called_once_with(
        "test-service", sidecar_image=sidecar_img
    )
    mock_validate_versions.assert_called_once_with(
        sidecar_img, sidecar_versions=expected_versions
    )

  def test_connect_logs_sidecar_versions_by_default_when_sidecar_image_present(
      self,
  ):
    self.enter_context(mock.patch.dict(os.environ, {"USER": "testuser"}))
    self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "fetch_cluster_credentials", autospec=True
        )
    )
    sidecar_img = "us-docker.pkg.dev/.../sidecar:20260423-python_3.12-jax_0.10.0"
    mock_get_images = self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "get_pathways_service_images", autospec=True
        )
    )
    mock_get_images.return_value = (
        "us-docker.pkg.dev/cloud-tpu-v2-images/cloud-pathways/server:latest",
        sidecar_img,
    )
    expected_versions = validators.SidecarVersions(
        python_version="3.12", jax_version="0.10.0", jaxlib_version="0.10.0"
    )
    mock_get_sidecar_versions = self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils,
            "get_sidecar_versions",
            autospec=True,
            return_value=(sidecar_img, expected_versions),
        )
    )
    mock_validate_versions = self.enter_context(
        mock.patch.object(
            isc_pathways.validators,
            "validate_sidecar_image_versions",
            autospec=True,
        )
    )
    mock_isc_pathways = self.enter_context(
        mock.patch.object(isc_pathways, "_ISCPathways", autospec=True)
    )
    self.enter_context(mock.patch("threading.Thread", autospec=True))

    mock_manager_instance = (
        mock_isc_pathways.return_value.__enter__.return_value
    )
    mock_manager_instance.proxy_pod_name = "test-pod-123"
    mock_manager_instance.expected_tpu_instances = {"tpuv6e:2x2": 1}

    with self.assertLogs(isc_pathways._logger, level="INFO") as log_cm:
      with isc_pathways.connect(
          cluster="test-cluster",
          project="test-project",
          region="test-region",
          gcs_bucket="test-bucket",
          pathways_service="test-service-pathways-head:1234",
          expected_tpu_instances={"tpuv6e:2x2": 1},
      ):
        pass

    self.assertTrue(
        any(
            "Colocated Python sidecar found for Pathways service" in msg
            and "JAX: 0.10.0" in msg
            for msg in log_cm.output
        )
    )
    mock_get_images.assert_called_once_with(
        "test-service-pathways-head:1234"
    )
    mock_get_sidecar_versions.assert_called_once_with(
        "test-service", sidecar_image=sidecar_img
    )
    mock_validate_versions.assert_not_called()

  def test_connect_with_sidecar_validation_mismatch_raises_error(self):
    self.enter_context(mock.patch.dict(os.environ, {"USER": "testuser"}))
    self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "fetch_cluster_credentials", autospec=True
        )
    )
    sidecar_img = "us-docker.pkg.dev/.../sidecar:20260423-python_3.12-jax_0.10.0"
    mock_get_images = self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "get_pathways_service_images", autospec=True
        )
    )
    mock_get_images.return_value = (
        "us-docker.pkg.dev/cloud-tpu-v2-images/cloud-pathways/server:latest",
        sidecar_img,
    )
    expected_versions = validators.SidecarVersions(
        python_version="3.12", jax_version="0.10.0", jaxlib_version="0.10.0"
    )
    mock_get_sidecar_versions = self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils,
            "get_sidecar_versions",
            autospec=True,
            return_value=(sidecar_img, expected_versions),
        )
    )
    mock_validate_versions = self.enter_context(
        mock.patch.object(
            isc_pathways.validators,
            "validate_sidecar_image_versions",
            autospec=True,
            side_effect=ValueError("Python version mismatch"),
        )
    )

    with self.assertRaisesRegex(ValueError, "Python version mismatch"):
      with isc_pathways.connect(
          cluster="test-cluster",
          project="test-project",
          region="test-region",
          gcs_bucket="test-bucket",
          pathways_service="test-service-pathways-head:1234",
          expected_tpu_instances={"tpuv6e:2x2": 1},
          proxy_options=["sidecar:true"],
      ):
        pass

    mock_get_images.assert_called_once_with(
        "test-service-pathways-head:1234"
    )
    mock_get_sidecar_versions.assert_called_once_with(
        "test-service", sidecar_image=sidecar_img
    )
    mock_validate_versions.assert_called_once_with(
        sidecar_img, sidecar_versions=expected_versions
    )

  @parameterized.named_parameters(
      ("no_underscore", "testuser", "testuser"),
      ("single_underscore", "test_user", "test"),
      ("multiple_underscores", "akshu_google_com", "akshu"),
      ("trailing_underscore", "user_", "user"),
  )
  def test_get_username(self, env_user, expected_username):
    with mock.patch.dict(os.environ, {"USER": env_user}):
      self.assertEqual(isc_pathways._get_username(), expected_username)

  def test_get_username_unset_returns_default(self):
    with mock.patch.dict(os.environ, clear=True):
      self.assertEqual(isc_pathways._get_username(), "user")

  def test_get_username_empty_returns_default(self):
    with mock.patch.dict(os.environ, {"USER": ""}):
      self.assertEqual(isc_pathways._get_username(), "user")

  def test_connect_with_underscore_username(self):
    """Tests that connect uses the portion before '_' for proxy job name."""
    self.enter_context(
        mock.patch.dict(os.environ, {"USER": "akshu_google_com"})
    )
    mock_random = self.enter_context(
        mock.patch(
            "pathwaysutils.experimental.shared_pathways_service.isc_pathways.random",
            autospec=True,
        )
    )
    mock_random.choices.return_value = list("abcde")
    expected_proxy_job_name = "isc-proxy-akshu-abcde"
    self.enter_context(
        mock.patch.object(
            isc_pathways.validators, "validate_tpu_instances", autospec=True
        )
    )
    self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "fetch_cluster_credentials", autospec=True
        )
    )
    mock_get_images = self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "get_pathways_service_images", autospec=True
        )
    )
    mock_get_images.return_value = (
        "us-docker.pkg.dev/cloud-tpu-v2-images/cloud-pathways/server:latest",
        None,
    )
    mock_isc_pathways = self.enter_context(
        mock.patch.object(isc_pathways, "_ISCPathways", autospec=True)
    )
    self.enter_context(mock.patch("threading.Thread", autospec=True))

    mock_manager_instance = (
        mock_isc_pathways.return_value.__enter__.return_value
    )
    mock_manager_instance.proxy_pod_name = "test-pod-123"
    mock_manager_instance.expected_tpu_instances = {"tpuv6e:2x2": 1}

    with isc_pathways.connect(
        cluster="test-cluster",
        project="test-project",
        region="test-region",
        gcs_bucket="test-bucket",
        pathways_service="test-service-pathways-head:1234",
        expected_tpu_instances={"tpuv6e:2x2": 1},
    ):
      pass

    mock_isc_pathways.assert_called_once()
    _, kwargs = mock_isc_pathways.call_args
    self.assertEqual(kwargs["proxy_job_name"], expected_proxy_job_name)

  def test_connect_with_explicit_proxy_job_name(self):
    """Tests that connect uses explicitly provided proxy_job_name."""
    self.enter_context(mock.patch.dict(os.environ, {"USER": "testuser"}))
    self.enter_context(
        mock.patch.object(
            isc_pathways.validators, "validate_tpu_instances", autospec=True
        )
    )
    self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "fetch_cluster_credentials", autospec=True
        )
    )
    mock_get_images = self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "get_pathways_service_images", autospec=True
        )
    )
    mock_get_images.return_value = (
        "us-docker.pkg.dev/cloud-tpu-v2-images/cloud-pathways/server:latest",
        None,
    )
    mock_isc_pathways = self.enter_context(
        mock.patch.object(isc_pathways, "_ISCPathways", autospec=True)
    )
    self.enter_context(mock.patch("threading.Thread", autospec=True))

    mock_manager_instance = (
        mock_isc_pathways.return_value.__enter__.return_value
    )
    mock_manager_instance.proxy_pod_name = "test-pod-123"
    mock_manager_instance.expected_tpu_instances = {"tpuv6e:2x2": 1}

    with isc_pathways.connect(
        cluster="test-cluster",
        project="test-project",
        region="test-region",
        gcs_bucket="test-bucket",
        pathways_service="test-service-pathways-head:1234",
        expected_tpu_instances={"tpuv6e:2x2": 1},
        proxy_job_name="custom-proxy-job",
    ):
      pass

    mock_isc_pathways.assert_called_once()
    _, kwargs = mock_isc_pathways.call_args
    self.assertEqual(kwargs["proxy_job_name"], "custom-proxy-job")

  def test_cleanup_idempotent(self):
    manager = isc_pathways._ISCPathways(
        cluster="test-cluster",
        project="test-project",
        region="test-region",
        gcs_bucket="test-bucket",
        pathways_service="test-service:1234",
        expected_tpu_instances={"tpuv6e:2x2": 1},
        proxy_job_name="test-proxy",
        proxy_server_image="test-image",
    )
    manager._proxy_deployed = True
    mock_delete = self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "delete_gke_resource", autospec=True
        )
    )
    manager._cleanup()
    mock_delete.assert_called_once_with("job", "test-proxy")
    # Second cleanup should be a no-op
    manager._cleanup()
    mock_delete.assert_called_once_with("job", "test-proxy")

  def test_enter_deploy_failure_does_not_delete_existing_proxy_job(self):
    manager = isc_pathways._ISCPathways(
        cluster="test-cluster",
        project="test-project",
        region="test-region",
        gcs_bucket="test-bucket",
        pathways_service="test-service:1234",
        expected_tpu_instances={"tpuv6e:2x2": 1},
        proxy_job_name="existing-proxy",
        proxy_server_image="test-image",
    )
    self.enter_context(
        mock.patch.object(
            isc_pathways,
            "_deploy_pathways_proxy_server",
            side_effect=subprocess.CalledProcessError(
                returncode=1,
                cmd=["kubectl", "create"],
                stderr=(
                    "Error from server (AlreadyExists): jobs.batch"
                    ' "existing-proxy" already exists'
                ),
            ),
        )
    )
    mock_delete = self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "delete_gke_resource", autospec=True
        )
    )

    with self.assertRaises(subprocess.CalledProcessError):
      manager.__enter__()

    mock_delete.assert_not_called()

  def test_enter_deploy_success_cleanup_deletes_proxy_job(self):
    manager = isc_pathways._ISCPathways(
        cluster="test-cluster",
        project="test-project",
        region="test-region",
        gcs_bucket="test-bucket",
        pathways_service="test-service:1234",
        expected_tpu_instances={"tpuv6e:2x2": 1},
        proxy_job_name="test-proxy",
        proxy_server_image="test-image",
    )
    self.enter_context(
        mock.patch.object(
            isc_pathways, "_deploy_pathways_proxy_server", autospec=True
        )
    )
    self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "get_log_link", return_value="http://log"
        )
    )
    self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "wait_for_pod", return_value="test-proxy-pod"
        )
    )
    self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils,
            "start_port_forwarding",
            return_value=(12345, mock.MagicMock()),
        )
    )
    self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "wait_for_port_forwarding", autospec=True
        )
    )
    self.enter_context(
        mock.patch.object(
            isc_pathways.pathwaysutils, "initialize", autospec=True
        )
    )
    mock_delete = self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "delete_gke_resource", autospec=True
        )
    )

    manager.__enter__()
    self.assertTrue(manager._proxy_deployed)
    manager._cleanup()
    mock_delete.assert_called_once_with("job", "test-proxy")

  def test_enter_base_exception_triggers_cleanup(self):
    manager = isc_pathways._ISCPathways(
        cluster="test-cluster",
        project="test-project",
        region="test-region",
        gcs_bucket="test-bucket",
        pathways_service="test-service:1234",
        expected_tpu_instances={"tpuv6e:2x2": 1},
        proxy_job_name="test-proxy",
        proxy_server_image="test-image",
    )
    self.enter_context(
        mock.patch.object(
            isc_pathways,
            "_deploy_pathways_proxy_server",
            side_effect=KeyboardInterrupt(),
        )
    )
    mock_cleanup = self.enter_context(
        mock.patch.object(manager, "_cleanup", wraps=manager._cleanup)
    )

    with self.assertRaises(KeyboardInterrupt):
      manager.__enter__()

    mock_cleanup.assert_called_once()

  def test_signal_handler_triggers_cleanup_and_exits(self):
    manager = isc_pathways._ISCPathways(
        cluster="test-cluster",
        project="test-project",
        region="test-region",
        gcs_bucket="test-bucket",
        pathways_service="test-service:1234",
        expected_tpu_instances={"tpuv6e:2x2": 1},
        proxy_job_name="test-proxy",
        proxy_server_image="test-image",
    )
    mock_cleanup = self.enter_context(
        mock.patch.object(manager, "_cleanup", autospec=True)
    )

    manager._register_signal_handlers()
    try:
      self.assertIn(signal.SIGTERM, manager._original_signal_handlers)
      sigterm_handler = signal.getsignal(signal.SIGTERM)
      self.assertTrue(callable(sigterm_handler))
      assert callable(sigterm_handler)
      with mock.patch("sys.exit") as mock_exit:
        sigterm_handler(signal.SIGTERM, None)
        mock_cleanup.assert_called_once()
        mock_exit.assert_called_once_with(128 + signal.SIGTERM)
    finally:
      manager._restore_signal_handlers()

  def test_signal_handler_sigint_raises_keyboard_interrupt(self):
    manager = isc_pathways._ISCPathways(
        cluster="test-cluster",
        project="test-project",
        region="test-region",
        gcs_bucket="test-bucket",
        pathways_service="test-service:1234",
        expected_tpu_instances={"tpuv6e:2x2": 1},
        proxy_job_name="test-proxy",
        proxy_server_image="test-image",
    )
    mock_cleanup = self.enter_context(
        mock.patch.object(manager, "_cleanup", autospec=True)
    )

    manager._register_signal_handlers()
    try:
      self.assertIn(signal.SIGINT, manager._original_signal_handlers)
      sigint_handler = signal.getsignal(signal.SIGINT)
      self.assertTrue(callable(sigint_handler))
      assert callable(sigint_handler)
      with self.assertRaises(KeyboardInterrupt):
        sigint_handler(signal.SIGINT, None)
      mock_cleanup.assert_called_once()
    finally:
      manager._restore_signal_handlers()

  def test_enter_port_forward_interrupted_triggers_cleanup(self):
    manager = isc_pathways._ISCPathways(
        cluster="test-cluster",
        project="test-project",
        region="test-region",
        gcs_bucket="test-bucket",
        pathways_service="test-service:1234",
        expected_tpu_instances={"tpuv6e:2x2": 1},
        proxy_job_name="test-proxy",
        proxy_server_image="test-image",
    )
    self.enter_context(
        mock.patch.object(
            isc_pathways,
            "_deploy_pathways_proxy_server",
            autospec=True,
        )
    )
    self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils,
            "wait_for_pod",
            return_value="test-pod-123",
            autospec=True,
        )
    )
    mock_pf_proc = mock.create_autospec(subprocess.Popen, instance=True)
    self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils,
            "start_port_forwarding",
            return_value=(29007, mock_pf_proc),
            autospec=True,
        )
    )
    self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils,
            "wait_for_port_forwarding",
            side_effect=KeyboardInterrupt(),
            autospec=True,
        )
    )
    mock_delete = self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "delete_gke_resource", autospec=True
        )
    )
    mock_terminate = self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "terminate_process", autospec=True
        )
    )
    with self.assertRaises(KeyboardInterrupt):
      manager.__enter__()
    mock_delete.assert_called_once_with("job", "test-proxy")
    mock_terminate.assert_called_once_with(
        mock_pf_proc, process_name="Port forwarding"
    )

  def test_cleanup_terminates_port_forward_and_log_processes(self):
    manager = isc_pathways._ISCPathways(
        cluster="test-cluster",
        project="test-project",
        region="test-region",
        gcs_bucket="test-bucket",
        pathways_service="test-service:1234",
        expected_tpu_instances={"tpuv6e:2x2": 1},
        proxy_job_name="test-proxy",
        proxy_server_image="test-image",
    )
    manager._proxy_deployed = True
    mock_pf_proc = mock.create_autospec(subprocess.Popen, instance=True)
    mock_log_proc = mock.create_autospec(subprocess.Popen, instance=True)
    manager._port_forward_process = mock_pf_proc
    manager._log_process = mock_log_proc

    mock_terminate = self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "terminate_process", autospec=True
        )
    )
    self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "delete_gke_resource", autospec=True
        )
    )

    manager._cleanup()

    mock_terminate.assert_has_calls([
        mock.call(mock_pf_proc, process_name="Port forwarding"),
        mock.call(mock_log_proc, process_name="Log streaming"),
    ])
    self.assertIsNone(manager._port_forward_process)
    self.assertIsNone(manager._log_process)

  def test_public_accessors_before_and_after_connect(self):
    manager = isc_pathways._ISCPathways(
        cluster="test-cluster",
        project="test-project",
        region="test-region",
        gcs_bucket="test-bucket",
        pathways_service="test-service:1234",
        expected_tpu_instances={"tpuv6e:2x2": 1},
        proxy_job_name="test-proxy",
        proxy_server_image="test-image",
    )
    self.assertEqual(manager.proxy_job_name, "test-proxy")
    self.assertIsNone(manager.proxy_port)
    self.assertIsNone(manager.backend_target)
    self.assertFalse(manager.is_alive())

    mock_pf_proc = mock.create_autospec(subprocess.Popen, instance=True)
    mock_pf_proc.poll.return_value = None
    manager._proxy_port = 29005
    manager._port_forward_process = mock_pf_proc
    self.assertEqual(manager.proxy_port, 29005)
    self.assertEqual(manager.backend_target, "grpc://127.0.0.1:29005")
    self.assertTrue(manager.is_alive())

  def test_is_alive_false_after_port_forward_exits(self):
    manager = isc_pathways._ISCPathways(
        cluster="test-cluster",
        project="test-project",
        region="test-region",
        gcs_bucket="test-bucket",
        pathways_service="test-service:1234",
        expected_tpu_instances={"tpuv6e:2x2": 1},
        proxy_job_name="test-proxy",
        proxy_server_image="test-image",
    )
    mock_pf_proc = mock.create_autospec(subprocess.Popen, instance=True)
    mock_pf_proc.poll.return_value = 1
    manager._port_forward_process = mock_pf_proc
    self.assertFalse(manager.is_alive())

  def _create_manager_with_mock_metrics(self):
    """Creates an _ISCPathways whose metrics collector is a mock."""
    manager = isc_pathways._ISCPathways(
        cluster="test-cluster",
        project="test-project",
        region="test-region",
        gcs_bucket="test-bucket",
        pathways_service="test-service:1234",
        expected_tpu_instances={"tpuv6e:2x2": 1},
        proxy_job_name="test-proxy",
        proxy_server_image="test-image",
    )
    manager.metrics_collector = mock.Mock()
    self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "delete_gke_resource", autospec=True
        )
    )
    return manager

  def test_cleanup_after_placement_resets_usage_metrics_and_closes(self):
    manager = self._create_manager_with_mock_metrics()
    manager._proxy_deployed = True
    manager.placement_complete.set()

    manager._cleanup()

    collector = manager.metrics_collector
    collector.record_active_user.assert_called_once_with(False)
    collector.record_capacity_in_use.assert_called_once_with(0)
    collector.record_user_waiting.assert_not_called()
    collector.close.assert_called_once()

  def test_cleanup_before_placement_resets_waiting_metric_and_closes(self):
    manager = self._create_manager_with_mock_metrics()
    manager._proxy_deployed = True

    manager._cleanup()

    collector = manager.metrics_collector
    collector.record_user_waiting.assert_called_once_with(False)
    collector.record_active_user.assert_not_called()
    collector.record_capacity_in_use.assert_not_called()
    collector.close.assert_called_once()

  def test_cleanup_without_deployed_proxy_only_closes_metrics(self):
    manager = self._create_manager_with_mock_metrics()

    manager._cleanup()

    collector = manager.metrics_collector
    collector.record_user_waiting.assert_not_called()
    collector.record_active_user.assert_not_called()
    collector.record_capacity_in_use.assert_not_called()
    collector.close.assert_called_once()

  def test_cleanup_records_final_metrics_after_placement_thread_stops(self):
    manager = self._create_manager_with_mock_metrics()
    manager._proxy_deployed = True
    manager._log_process = mock.create_autospec(
        subprocess.Popen, instance=True
    )
    log_terminated = threading.Event()

    def finish_placement():
      # Placement completes while cleanup is ending the log stream.
      log_terminated.wait()
      manager.placement_complete.set()

    manager._placement_thread = threading.Thread(target=finish_placement)
    manager._placement_thread.start()
    self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils,
            "terminate_process",
            autospec=True,
            side_effect=lambda *args, **kwargs: log_terminated.set(),
        )
    )

    manager._cleanup()

    collector = manager.metrics_collector
    collector.record_active_user.assert_called_once_with(False)
    collector.record_capacity_in_use.assert_called_once_with(0)
    collector.record_user_waiting.assert_not_called()

  def test_cleanup_twice_closes_metrics_once(self):
    manager = self._create_manager_with_mock_metrics()
    manager._proxy_deployed = True
    manager.placement_complete.set()

    manager._cleanup()
    manager._cleanup()

    manager.metrics_collector.record_active_user.assert_called_once_with(False)
    manager.metrics_collector.close.assert_called_once()

  def test_connect_auto_detect_proxy_image_success(self):
    """Tests that connect auto-detects compatible proxy image when not provided."""
    self.enter_context(mock.patch.dict(os.environ, {"USER": "testuser"}))
    self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "fetch_cluster_credentials", autospec=True
        )
    )
    mock_get_images = self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "get_pathways_service_images", autospec=True
        )
    )
    mock_get_images.return_value = (
        "us-docker.pkg.dev/cloud-tpu-v2-images/cloud-pathways/server:jax-0.12.0",
        None,
    )
    mock_isc_pathways = self.enter_context(
        mock.patch.object(isc_pathways, "_ISCPathways", autospec=True)
    )
    self.enter_context(mock.patch("threading.Thread", autospec=True))

    with isc_pathways.connect(
        cluster="test-cluster",
        project="test-project",
        region="test-region",
        gcs_bucket="test-bucket",
        pathways_service="test-service-pathways-head:1234",
        expected_tpu_instances={"tpuv6e:2x2": 1},
    ):
      pass

    mock_isc_pathways.assert_called_once()
    _, kwargs = mock_isc_pathways.call_args
    self.assertEqual(
        kwargs["proxy_server_image"],
        "us-docker.pkg.dev/cloud-tpu-v2-images/cloud-pathways/proxy_server:jax-0.12.0",
    )

  def test_connect_incompatible_proxy_image_replaced_with_warning(self):
    """Tests that an incompatible proxy image is replaced with compatible one and logs a warning."""
    self.enter_context(mock.patch.dict(os.environ, {"USER": "testuser"}))
    self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "fetch_cluster_credentials", autospec=True
        )
    )
    mock_get_images = self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "get_pathways_service_images", autospec=True
        )
    )
    mock_get_images.return_value = (
        "us-docker.pkg.dev/cloud-tpu-v2-images/cloud-pathways/server:jax-0.12.0",
        None,
    )
    mock_isc_pathways = self.enter_context(
        mock.patch.object(isc_pathways, "_ISCPathways", autospec=True)
    )
    self.enter_context(mock.patch("threading.Thread", autospec=True))

    with self.assertLogs(isc_pathways._logger, level="WARNING") as log_cm:
      with isc_pathways.connect(
          cluster="test-cluster",
          project="test-project",
          region="test-region",
          gcs_bucket="test-bucket",
          pathways_service="test-service-pathways-head:1234",
          expected_tpu_instances={"tpuv6e:2x2": 1},
          proxy_server_image="us-docker.pkg.dev/cloud-tpu-v2-images/cloud-pathways/proxy_server:latest",
      ):
        pass

    self.assertTrue(any("incompatible" in msg for msg in log_cm.output))
    mock_isc_pathways.assert_called_once()
    _, kwargs = mock_isc_pathways.call_args
    self.assertEqual(
        kwargs["proxy_server_image"],
        "us-docker.pkg.dev/cloud-tpu-v2-images/cloud-pathways/proxy_server:jax-0.12.0",
    )

  def test_connect_compatible_proxy_image_no_warning(self):
    """Tests that a compatible proxy image is used without replacement warning."""
    self.enter_context(mock.patch.dict(os.environ, {"USER": "testuser"}))
    self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "fetch_cluster_credentials", autospec=True
        )
    )
    mock_get_images = self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "get_pathways_service_images", autospec=True
        )
    )
    mock_get_images.return_value = (
        "us-docker.pkg.dev/cloud-tpu-v2-images/cloud-pathways/server:jax-0.12.0",
        None,
    )
    mock_isc_pathways = self.enter_context(
        mock.patch.object(isc_pathways, "_ISCPathways", autospec=True)
    )
    self.enter_context(mock.patch("threading.Thread", autospec=True))

    with isc_pathways.connect(
        cluster="test-cluster",
        project="test-project",
        region="test-region",
        gcs_bucket="test-bucket",
        pathways_service="test-service-pathways-head:1234",
        expected_tpu_instances={"tpuv6e:2x2": 1},
        proxy_server_image="us-docker.pkg.dev/cloud-tpu-v2-images/cloud-pathways/proxy_server:jax-0.12.0",
    ):
      pass

    mock_isc_pathways.assert_called_once()
    _, kwargs = mock_isc_pathways.call_args
    self.assertEqual(
        kwargs["proxy_server_image"],
        "us-docker.pkg.dev/cloud-tpu-v2-images/cloud-pathways/proxy_server:jax-0.12.0",
    )

  def test_connect_autodetect_fails_fallback_to_default(self):
    """Tests that connect raises an error when auto-detection fails."""
    self.enter_context(mock.patch.dict(os.environ, {"USER": "testuser"}))
    self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "fetch_cluster_credentials", autospec=True
        )
    )
    mock_get_images = self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "get_pathways_service_images", autospec=True
        )
    )
    mock_get_images.side_effect = RuntimeError("Failed to get server image")

    with self.assertRaises(RuntimeError):
      with isc_pathways.connect(
          cluster="test-cluster",
          project="test-project",
          region="test-region",
          gcs_bucket="test-bucket",
          pathways_service="test-service-pathways-head:1234",
          expected_tpu_instances={"tpuv6e:2x2": 1},
      ):
        pass

  def test_connect_proxy_server_image_deprecation_warning(self):
    """Tests that passing proxy_server_image emits a DeprecationWarning."""
    self.enter_context(mock.patch.dict(os.environ, {"USER": "testuser"}))
    self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "fetch_cluster_credentials", autospec=True
        )
    )
    mock_get_images = self.enter_context(
        mock.patch.object(
            isc_pathways.gke_utils, "get_pathways_service_images", autospec=True
        )
    )
    mock_get_images.return_value = (
        "us-docker.pkg.dev/cloud-tpu-v2-images/cloud-pathways/server:jax-0.12.0",
        None,
    )
    self.enter_context(
        mock.patch.object(isc_pathways, "_ISCPathways", autospec=True)
    )
    self.enter_context(mock.patch("threading.Thread", autospec=True))

    with self.assertWarns(DeprecationWarning):
      with isc_pathways.connect(
          cluster="test-cluster",
          project="test-project",
          region="test-region",
          gcs_bucket="test-bucket",
          pathways_service="test-service-pathways-head:1234",
          expected_tpu_instances={"tpuv6e:2x2": 1},
          proxy_server_image="us-docker.pkg.dev/cloud-tpu-v2-images/cloud-pathways/proxy_server:jax-0.12.0",
      ):
        pass

  def test_get_total_chips_supports_twisted_topology(self):
    manager = isc_pathways._ISCPathways(
        cluster="test-cluster",
        project="test-project",
        region="test-region",
        gcs_bucket="test-bucket",
        pathways_service="test-service-pathways-head:1234",
        expected_tpu_instances={"tpu7x:4x4x8_twisted": 2},
        proxy_job_name="test-proxy",
        proxy_server_image="test-image:latest",
    )
    self.assertEqual(manager.total_chips, 256)


if __name__ == "__main__":
  absltest.main()
