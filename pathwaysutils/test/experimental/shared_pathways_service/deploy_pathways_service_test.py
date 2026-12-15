"""Unit tests for the deploy_pathways_service script."""

import datetime
from unittest import mock
from absl import flags
from absl.testing import absltest
from absl.testing import flagsaver
from absl.testing import parameterized
from pathwaysutils.experimental.shared_pathways_service import deploy_pathways_service
from pathwaysutils.experimental.shared_pathways_service import gke_utils


class DeployPathwaysServiceTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="v5p",
          tpu_type="v5p",
          expected_machine_type="ct5p-hightpu-4t",
      ),
      dict(
          testcase_name="v5e",
          tpu_type="v5e",
          expected_machine_type="ct5lp-hightpu-4t",
      ),
      dict(
          testcase_name="v6e",
          tpu_type="v6e",
          expected_machine_type="ct6e-standard-4t",
      ),
      dict(
          testcase_name="tpu7x",
          tpu_type="tpu7x",
          expected_machine_type="tpu7x-standard-4t",
      ),
  )
  def test_get_tpu_config_valid(self, tpu_type, expected_machine_type):
    config = deploy_pathways_service.get_tpu_config(tpu_type)
    self.assertEqual(config.machine_type, expected_machine_type)

  @parameterized.named_parameters(
      dict(
          testcase_name="invalid_tpu_type",
          tpu_type="invalid",
      ),
      dict(
          testcase_name="empty_tpu_type",
          tpu_type="",
      ),
      dict(
          testcase_name="whitespace_tpu_type",
          tpu_type="  ",
      ),
      dict(
          testcase_name="v5_tpu_type",
          tpu_type="v5",
      ),
  )
  def test_get_tpu_config_invalid(self, tpu_type):
    with self.assertRaises(ValueError):
      deploy_pathways_service.get_tpu_config(tpu_type)

  def test_calculate_vms_per_slice_valid(self):
    vms = deploy_pathways_service.calculate_vms_per_slice("4x8", 4)
    self.assertEqual(vms, 8)
    twisted_vms = deploy_pathways_service.calculate_vms_per_slice(
        "4x4x8_twisted", 4
    )
    self.assertEqual(twisted_vms, 32)

  def test_validate_topology_flag(self):
    self.assertTrue(deploy_pathways_service._validate_topology("4x8"))
    self.assertTrue(deploy_pathways_service._validate_topology("4x4x8_twisted"))
    self.assertTrue(
        deploy_pathways_service._validate_topology("4x4x8_untwisted")
    )
    self.assertFalse(deploy_pathways_service._validate_topology("4x8_twisted"))
    self.assertFalse(deploy_pathways_service._validate_topology("4"))

  def test_run_deployment_twisted_topology_dry_run(self):
    captured_config = {}

    def capture_yaml_dump(config, *args, **kwargs):
      del args, kwargs
      captured_config.update(config)
      return ""

    with mock.patch.object(
        deploy_pathways_service.yaml, "dump", side_effect=capture_yaml_dump
    ):
      deploy_pathways_service.run_deployment(
          tpu_type="tpu7x",
          topology="4x4x8_twisted",
          num_slices=1,
          jobset_name="test-jobset",
          gcs_bucket="gs://test-bucket",
          server_image="server-image",
          sidecar_image=None,
          dry_run=True,
      )

    head_job = next(
        j
        for j in captured_config["spec"]["replicatedJobs"]
        if j["name"] == "pathways-head"
    )
    rm_args = head_job["template"]["spec"]["template"]["spec"]["containers"][0][
        "args"
    ]
    self.assertIn("--instance_type=tpu7x:4x4x8_twisted", rm_args)

    worker_job = next(
        j
        for j in captured_config["spec"]["replicatedJobs"]
        if j["name"] == "pathways-worker"
    )
    self.assertEqual(worker_job["template"]["spec"]["completions"], 32)
    worker_pod_template = worker_job["template"]["spec"]["template"]
    self.assertEqual(
        worker_pod_template["metadata"]["annotations"],
        {"cloud.google.com/gke-tpu-slice-topology": "4x4x8_twisted"},
    )
    self.assertEqual(
        worker_pod_template["spec"]["nodeSelector"],
        {"cloud.google.com/gke-tpu-accelerator": "tpu7x"},
    )

  def test_calculate_vms_per_slice_invalid_format(self):
    with self.assertRaises(ValueError):
      deploy_pathways_service.calculate_vms_per_slice("4x8x", 4)

  def _dry_run_containers(self, **kwargs):
    """Runs a dry-run deployment and returns its Pathways containers by name."""
    captured_config = {}

    def capture_yaml_dump(config, *args, **unused_kwargs):
      del args, unused_kwargs
      captured_config.update(config)
      return ""

    with mock.patch.object(
        deploy_pathways_service.yaml, "dump", side_effect=capture_yaml_dump
    ):
      deploy_pathways_service.run_deployment(
          tpu_type="v5e",
          topology="2x2",
          num_slices=2,
          jobset_name="test-jobset",
          gcs_bucket="gs://test-bucket",
          server_image="server-image",
          sidecar_image=None,
          dry_run=True,
          **kwargs,
      )
    containers = {}
    for job in captured_config["spec"]["replicatedJobs"]:
      pod_spec = job["template"]["spec"]["template"]["spec"]
      for container in pod_spec.get("containers", []) + pod_spec.get(
          "initContainers", []
      ):
        if container["name"].startswith("pathways-"):
          containers[container["name"]] = container
    return containers

  def test_run_deployment_without_metrics_regex_exports_no_metrics(self):
    containers = self._dry_run_containers()

    self.assertCountEqual(containers, ["pathways-rm", "pathways-worker"])
    for container in containers.values():
      self.assertEmpty([
          arg
          for arg in container.get("args") or []
          if arg.startswith("--metrics_regex")
      ])
      self.assertEmpty([
          var
          for var in container.get("env") or []
          if var["name"].startswith("OTEL_")
      ])

  def test_run_deployment_with_metrics_regex_exports_metrics(self):
    containers = self._dry_run_containers(metrics_regex="compilation|errors")

    self.assertCountEqual(containers, ["pathways-rm", "pathways-worker"])
    for name, container in containers.items():
      self.assertEqual(
          [
              arg
              for arg in container["args"]
              if arg.startswith("--metrics_regex")
          ],
          ["--metrics_regex=compilation|errors"],
      )
      env = {var["name"]: var for var in container["env"]}
      self.assertEqual(env["OTEL_SERVICE_NAME"]["value"], name)
      self.assertEqual(
          env["OTEL_RESOURCE_ATTRIBUTES"]["value"],
          "k8s.pod.name=$(K8S_POD_NAME),k8s.pod.uid=$(K8S_POD_UID)",
      )
      self.assertNotIn("OTEL_EXPORTER_OTLP_ENDPOINT", env)

  def test_run_deployment_with_metrics_endpoint(self):
    containers = self._dry_run_containers(
        metrics_regex=".", metrics_endpoint="http://my-collector.monitoring:4317"
    )

    for container in containers.values():
      env = {var["name"]: var for var in container["env"]}
      self.assertEqual(
          env["OTEL_EXPORTER_OTLP_ENDPOINT"]["value"],
          "http://my-collector.monitoring:4317",
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="endpoint_without_regex",
          metrics_regex=None,
          metrics_endpoint="http://my-collector.monitoring:4317",
          expected_regex="metrics_endpoint requires metrics_regex",
      ),
      dict(
          testcase_name="empty_regex",
          metrics_regex="",
          metrics_endpoint=None,
          expected_regex="metrics_regex must not be empty",
      ),
      dict(
          testcase_name="non_http_endpoint",
          metrics_regex=".",
          metrics_endpoint="my-collector.monitoring:4317",
          expected_regex="endpoint must be an http:// or https:// URL",
      ),
  )
  def test_run_deployment_invalid_metrics_options_raises(
      self, metrics_regex, metrics_endpoint, expected_regex
  ):
    mock_deploy = mock.MagicMock()

    with self.assertRaisesRegex(ValueError, expected_regex):
      deploy_pathways_service.run_deployment(
          tpu_type="v5e",
          topology="2x2",
          num_slices=1,
          jobset_name="test-jobset",
          gcs_bucket="gs://test-bucket",
          server_image="server-image",
          sidecar_image=None,
          dry_run=False,
          deploy_func=mock_deploy,
          metrics_regex=metrics_regex,
          metrics_endpoint=metrics_endpoint,
      )
    mock_deploy.assert_not_called()

  @mock.patch.object(deploy_pathways_service, "run_deployment", autospec=True)
  def test_main_passes_metrics_flags(self, mock_run_deployment):
    with flagsaver.as_parsed(
        metrics_regex=".",
        metrics_endpoint="http://my-collector.monitoring:4317",
    ):
      deploy_pathways_service.main(["deploy_pathways_service"])

    kwargs = mock_run_deployment.call_args.kwargs
    self.assertEqual(kwargs["metrics_regex"], ".")
    self.assertEqual(
        kwargs["metrics_endpoint"], "http://my-collector.monitoring:4317"
    )

  @mock.patch.object(deploy_pathways_service, "run_deployment", autospec=True)
  def test_main_exports_no_metrics_by_default(self, mock_run_deployment):
    deploy_pathways_service.main(["deploy_pathways_service"])

    kwargs = mock_run_deployment.call_args.kwargs
    self.assertIsNone(kwargs["metrics_regex"])
    self.assertIsNone(kwargs["metrics_endpoint"])

  def test_calculate_vms_per_slice_not_divisible(self):
    with self.assertRaises(ValueError):
      deploy_pathways_service.calculate_vms_per_slice("4x8", 5)

  @mock.patch.object(gke_utils, "get_current_cluster_and_project")
  @mock.patch("pathwaysutils.experimental.shared_pathways_service.deploy_pathways_service.jobset.PathwaysJobSet")
  def test_run_deployment(self, mock_jobset_cls, mock_detect):
    mock_detect.return_value = ("test-cluster", "test-project")
    mock_jobset = mock_jobset_cls.return_value
    mock_jobset.to_dict.return_value = {"metadata": {"name": "test-jobset"}}

    mock_deploy = mock.MagicMock()

    deploy_pathways_service.run_deployment(
        tpu_type="v5e",
        topology="4x8",
        num_slices=2,
        jobset_name="test-jobset",
        gcs_bucket="test-bucket",
        server_image="custom-server-image",
        sidecar_image="custom-sidecar-image",
        dry_run=False,
        deploy_func=mock_deploy,
    )

    # Verify PathwaysJobSet was instantiated correctly
    mock_jobset_cls.assert_called_once_with(
        name="test-jobset",
        namespace="default",
        pathways_dir="test-bucket",
        tpu_type="v5e",
        topology="4x8",
        num_slices=2,
        shared_pathways_service=True,
        max_restarts=30,
        max_slice_restarts=1000000,
        pathways_rm_and_worker_image="custom-server-image",
        annotations={},
        head_pod_spec_kwargs=None,
        worker_pod_spec_kwargs=None,
    )

    # Verify colocated python was added with correct image, SHM path, and
    # verbose logging env vars.
    mock_jobset.add_colocated_python.assert_called_once_with(
        image="custom-sidecar-image",
        shm_mount_path="/tmp/sidecar_dir",
        env=deploy_pathways_service._SIDECAR_DEBUG_ENV,
    )
    self.assertEqual(
        deploy_pathways_service._SIDECAR_DEBUG_ENV["LOGLEVEL"], "DEBUG"
    )

    # Verify deploy_func was called with the dict
    mock_deploy.assert_called_once_with({"metadata": {"name": "test-jobset"}})

  @parameterized.named_parameters(
      dict(testcase_name="none", sidecar_image=None),
      dict(testcase_name="empty", sidecar_image=""),
  )
  @mock.patch.object(gke_utils, "get_current_cluster_and_project")
  def test_run_deployment_without_sidecar_image_omits_sidecar(
      self, mock_detect, sidecar_image
  ):
    mock_detect.return_value = ("test-cluster", "test-project")
    mock_deploy = mock.MagicMock()

    deploy_pathways_service.run_deployment(
        tpu_type="v5e",
        topology="4x8",
        num_slices=2,
        jobset_name="test-jobset",
        gcs_bucket="gs://test-bucket",
        server_image="server-image",
        sidecar_image=sidecar_image,
        dry_run=False,
        deploy_func=mock_deploy,
    )

    mock_deploy.assert_called_once()
    jobset_config = mock_deploy.call_args.args[0]
    worker_job = next(
        j
        for j in jobset_config["spec"]["replicatedJobs"]
        if j["name"] == "pathways-worker"
    )
    worker_pod_spec = worker_job["template"]["spec"]["template"]["spec"]
    containers = worker_pod_spec.get("containers", []) + worker_pod_spec.get(
        "initContainers", []
    )
    self.assertNotIn(
        "colocated-python-sidecar", [c["name"] for c in containers]
    )
    worker_container = next(
        c for c in containers if c["name"] == "pathways-worker"
    )
    self.assertEmpty([
        arg
        for arg in worker_container.get("args", [])
        if arg.startswith("--cloud_pathways_sidecar_shm_directory")
    ])

  @mock.patch.object(deploy_pathways_service, "run_deployment", autospec=True)
  def test_main_deploys_without_sidecar_by_default(self, mock_run_deployment):
    deploy_pathways_service.main(["deploy_pathways_service"])

    mock_run_deployment.assert_called_once()
    self.assertIsNone(mock_run_deployment.call_args.kwargs["sidecar_image"])

  @mock.patch.object(deploy_pathways_service, "run_deployment", autospec=True)
  def test_main_passes_annotations(self, mock_run_deployment):
    with flagsaver.as_parsed(
        annotations=[
            (
                "example.com/owners="
                "group:team-a@example.com,user:someone@example.com"
            ),
            "example.com/team=pathways",
        ]
    ):
      deploy_pathways_service.main(["deploy_pathways_service"])

    mock_run_deployment.assert_called_once()
    self.assertEqual(
        mock_run_deployment.call_args.kwargs["annotations"],
        {
            "example.com/owners": (
                "group:team-a@example.com,user:someone@example.com"
            ),
            "example.com/team": "pathways",
        },
    )

  @mock.patch.object(deploy_pathways_service, "run_deployment", autospec=True)
  def test_main_invalid_annotation_raises(self, mock_run_deployment):
    with flagsaver.as_parsed(annotations=["no-equals-sign"]):
      with self.assertRaisesRegex(ValueError, "KEY=VALUE"):
        deploy_pathways_service.main(["deploy_pathways_service"])
    mock_run_deployment.assert_not_called()

  @parameterized.named_parameters(
      dict(testcase_name="empty", annotations=[], expected={}),
      dict(
          testcase_name="prefixed_key",
          annotations=["example.com/owners=group:a@x.com"],
          expected={"example.com/owners": "group:a@x.com"},
      ),
      dict(
          testcase_name="unprefixed_key",
          annotations=["owner=me"],
          expected={"owner": "me"},
      ),
      dict(
          testcase_name="value_with_equals_and_commas",
          annotations=["example.com/k=a=b,c=d"],
          expected={"example.com/k": "a=b,c=d"},
      ),
      dict(
          testcase_name="empty_value",
          annotations=["example.com/k="],
          expected={"example.com/k": ""},
      ),
      dict(
          testcase_name="multiple",
          annotations=["example.com/a=1", "example.com/b=2"],
          expected={"example.com/a": "1", "example.com/b": "2"},
      ),
  )
  def test_parse_annotations_valid(self, annotations, expected):
    self.assertEqual(
        deploy_pathways_service.parse_annotations(annotations), expected
    )

  @parameterized.named_parameters(
      dict(testcase_name="missing_equals", annotation="example.com/k"),
      dict(testcase_name="empty_key", annotation="=value"),
      dict(testcase_name="empty_name", annotation="example.com/=value"),
      dict(testcase_name="invalid_name_char", annotation="example.com/a b=v"),
      dict(testcase_name="name_too_long", annotation=f"{'a' * 64}=v"),
      dict(testcase_name="uppercase_prefix", annotation="Example.com/k=v"),
      dict(testcase_name="empty_prefix", annotation="/k=v"),
      dict(testcase_name="prefix_too_long", annotation=f"{'a' * 254}/k=v"),
      dict(testcase_name="leading_space_in_key", annotation=" example.com/k=v"),
      dict(testcase_name="space_before_equals", annotation="example.com/k =v"),
  )
  def test_parse_annotations_invalid(self, annotation):
    with self.assertRaises(ValueError):
      deploy_pathways_service.parse_annotations([annotation])

  def test_parse_annotations_duplicate_key_raises(self):
    with self.assertRaisesRegex(ValueError, "more than once"):
      deploy_pathways_service.parse_annotations(
          ["example.com/k=1", "example.com/k=2"]
      )

  def _run_dry_run_deployment(self, **kwargs):
    captured_config = {}

    def capture_yaml_dump(config, *args, **unused_kwargs):
      del args, unused_kwargs
      captured_config.update(config)
      return ""

    with mock.patch.object(
        deploy_pathways_service.yaml, "dump", side_effect=capture_yaml_dump
    ):
      deploy_pathways_service.run_deployment(
          tpu_type="v5e",
          topology="4x8",
          num_slices=2,
          jobset_name="test-jobset",
          gcs_bucket="gs://test-bucket",
          server_image="server-image",
          sidecar_image=None,
          dry_run=True,
          **kwargs,
      )
    return captured_config

  def test_run_deployment_sets_annotations(self):
    annotations = {
        "example.com/owners": "group:a@x.com,group:b@x.com",
        "example.com/team": "pathways",
    }

    captured_config = self._run_dry_run_deployment(annotations=annotations)

    self.assertEqual(captured_config["metadata"]["annotations"], annotations)

  @parameterized.named_parameters(
      dict(testcase_name="default", kwargs={}),
      dict(testcase_name="none", kwargs=dict(annotations=None)),
      dict(testcase_name="empty", kwargs=dict(annotations={})),
  )
  def test_run_deployment_no_annotations_omits_annotations(self, kwargs):
    captured_config = self._run_dry_run_deployment(**kwargs)

    self.assertNotIn("annotations", captured_config["metadata"])

  @mock.patch.object(gke_utils, "get_current_cluster_and_project")
  def test_run_deployment_worker_backoff_limit(self, mock_detect):
    mock_detect.return_value = ("test-cluster", "test-project")
    captured_config = {}

    def capture_deploy(config):
      nonlocal captured_config
      captured_config = config

    deploy_pathways_service.run_deployment(
        tpu_type="v5e",
        topology="4x8",
        num_slices=2,
        jobset_name="test-jobset",
        gcs_bucket="gs://test-bucket",
        server_image=(
            "us-docker.pkg.dev/test-project/test-repo/server:test-tag"
        ),
        sidecar_image=(
            "us-docker.pkg.dev/test-project/test-repo/sidecar:test-tag"
        ),
        dry_run=False,
        deploy_func=capture_deploy,
    )

    replicated_jobs = captured_config["spec"]["replicatedJobs"]
    worker_job = next(
        j for j in replicated_jobs if j["name"] == "pathways-worker"
    )
    worker_backoff = worker_job["template"]["spec"]["backoffLimit"]

    # Verify worker backoff limit is set to a large value
    self.assertGreaterEqual(worker_backoff, 1000000)

  @mock.patch.object(gke_utils, "get_current_cluster_and_project")
  def test_run_deployment_max_restarts(self, mock_detect):
    mock_detect.return_value = ("test-cluster", "test-project")
    captured_config = {}

    def capture_deploy(config):
      nonlocal captured_config
      captured_config = config

    deploy_pathways_service.run_deployment(
        tpu_type="v5e",
        topology="4x8",
        num_slices=2,
        jobset_name="test-jobset",
        gcs_bucket="gs://test-bucket",
        server_image=(
            "us-docker.pkg.dev/test-project/test-repo/server:test-tag"
        ),
        sidecar_image=(
            "us-docker.pkg.dev/test-project/test-repo/sidecar:test-tag"
        ),
        dry_run=False,
        deploy_func=capture_deploy,
        max_restarts=3,
    )

    self.assertEqual(
        captured_config["spec"]["failurePolicy"],
        {"restartStrategy": "Recreate", "maxRestarts": 3},
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="key_value",
          spec="cpu-user-pool=true:NoSchedule",
          expected=dict(
              key="cpu-user-pool",
              operator="Equal",
              value="true",
              effect="NoSchedule",
          ),
      ),
      dict(
          testcase_name="key_only",
          spec="dedicated:NoExecute",
          expected=dict(
              key="dedicated", operator="Exists", value=None, effect="NoExecute"
          ),
      ),
  )
  def test_parse_toleration_valid(self, spec, expected):
    toleration = deploy_pathways_service.parse_toleration(spec)
    self.assertEqual(toleration.key, expected["key"])
    self.assertEqual(toleration.operator, expected["operator"])
    self.assertEqual(toleration.value, expected["value"])
    self.assertEqual(toleration.effect, expected["effect"])

  @parameterized.named_parameters(
      dict(testcase_name="no_effect", spec="key=value"),
      dict(testcase_name="empty_effect", spec="key=value:"),
      dict(testcase_name="empty_key", spec="=value:NoSchedule"),
      dict(testcase_name="empty", spec=""),
      dict(testcase_name="misspelled_effect", spec="key=value:NoShedule"),
  )
  def test_parse_toleration_invalid(self, spec):
    with self.assertRaises(ValueError):
      deploy_pathways_service.parse_toleration(spec)

  def test_parse_node_selector_valid(self):
    self.assertEqual(
        deploy_pathways_service.parse_node_selector([
            "cloud.google.com/gke-nodepool=cpu-user-pool",
            "workload=cpu-user",
        ]),
        {
            "cloud.google.com/gke-nodepool": "cpu-user-pool",
            "workload": "cpu-user",
        },
    )

  @parameterized.named_parameters(
      dict(testcase_name="no_value", spec="cpu-user-pool"),
      dict(testcase_name="empty_key", spec="=cpu-user-pool"),
  )
  def test_parse_node_selector_invalid(self, spec):
    with self.assertRaises(ValueError):
      deploy_pathways_service.parse_node_selector([spec])

  def test_build_head_pod_spec_kwargs_defaults_return_none(self):
    self.assertIsNone(
        deploy_pathways_service.build_head_pod_spec_kwargs([], [])
    )

  @mock.patch.object(gke_utils, "get_current_cluster_and_project")
  def test_run_deployment_head_node_selector_and_tolerations(self, mock_detect):
    mock_detect.return_value = ("test-cluster", "test-project")
    mock_deploy = mock.MagicMock()

    deploy_pathways_service.run_deployment(
        tpu_type="v5e",
        topology="4x8",
        num_slices=2,
        jobset_name="test-jobset",
        gcs_bucket="gs://test-bucket",
        server_image="server-image",
        sidecar_image=None,
        dry_run=False,
        deploy_func=mock_deploy,
        head_node_selector=["cloud.google.com/gke-nodepool=cpu-user-pool"],
        head_tolerations=["cpu-user-pool=true:NoSchedule"],
    )

    jobset_config = mock_deploy.call_args.args[0]
    head_job = next(
        j
        for j in jobset_config["spec"]["replicatedJobs"]
        if j["name"] == "pathways-head"
    )
    head_pod_spec = head_job["template"]["spec"]["template"]["spec"]
    self.assertEqual(
        head_pod_spec["nodeSelector"],
        {"cloud.google.com/gke-nodepool": "cpu-user-pool"},
    )
    self.assertEqual(
        head_pod_spec["tolerations"],
        [{
            "key": "cpu-user-pool",
            "operator": "Equal",
            "value": "true",
            "effect": "NoSchedule",
        }],
    )

  @mock.patch.object(gke_utils, "get_current_cluster_and_project")
  def test_run_deployment_default_head_node_selector(self, mock_detect):
    mock_detect.return_value = ("test-cluster", "test-project")
    mock_deploy = mock.MagicMock()

    deploy_pathways_service.run_deployment(
        tpu_type="v5e",
        topology="4x8",
        num_slices=2,
        jobset_name="test-jobset",
        gcs_bucket="gs://test-bucket",
        server_image="server-image",
        sidecar_image=None,
        dry_run=False,
        deploy_func=mock_deploy,
    )

    jobset_config = mock_deploy.call_args.args[0]
    head_job = next(
        j
        for j in jobset_config["spec"]["replicatedJobs"]
        if j["name"] == "pathways-head"
    )
    head_pod_spec = head_job["template"]["spec"]["template"]["spec"]
    self.assertEqual(
        head_pod_spec["nodeSelector"],
        {"cloud.google.com/gke-nodepool": "cpu-np"},
    )
    self.assertNotIn("tolerations", head_pod_spec)

  @mock.patch.object(gke_utils, "get_current_cluster_and_project")
  def test_run_deployment_worker_tmp_host_path(self, mock_detect):
    mock_detect.return_value = ("test-cluster", "test-project")
    mock_deploy = mock.MagicMock()

    deploy_pathways_service.run_deployment(
        tpu_type="v5e",
        topology="4x8",
        num_slices=2,
        jobset_name="test-jobset",
        gcs_bucket="gs://test-bucket",
        server_image="server-image",
        sidecar_image=None,
        dry_run=False,
        deploy_func=mock_deploy,
        worker_tmp_host_path="/tmp/workspace",
    )

    jobset_config = mock_deploy.call_args.args[0]
    worker_job = next(
        j
        for j in jobset_config["spec"]["replicatedJobs"]
        if j["name"] == "pathways-worker"
    )
    worker_pod_spec = worker_job["template"]["spec"]["template"]["spec"]
    shared_tmp = [
        v for v in worker_pod_spec["volumes"] if v["name"] == "shared-tmp"
    ]
    self.assertEqual(
        shared_tmp,
        [{
            "name": "shared-tmp",
            "hostPath": {"path": "/tmp/workspace", "type": "DirectoryOrCreate"},
        }],
    )
    worker_container = next(
        c
        for c in worker_pod_spec["containers"]
        if c["name"] == "pathways-worker"
    )
    self.assertIn(
        {"name": "shared-tmp", "mountPath": "/tmp"},
        worker_container["volumeMounts"],
    )

  @parameterized.named_parameters(
      dict(testcase_name="default", path="/tmp"),
      dict(testcase_name="trailing_slash", path="/tmp/"),
      dict(testcase_name="empty", path=""),
  )
  def test_build_worker_pod_spec_kwargs_default_returns_none(self, path):
    self.assertIsNone(
        deploy_pathways_service.build_worker_pod_spec_kwargs(path)
    )

  def test_build_worker_pod_spec_kwargs_normalizes_path(self):
    kwargs = deploy_pathways_service.build_worker_pod_spec_kwargs(
        "/tmp/workspace/"
    )
    assert kwargs is not None
    self.assertEqual(kwargs["volumes"][0].host_path.path, "/tmp/workspace")

  def test_build_worker_pod_spec_kwargs_relative_path_raises(self):
    with self.assertRaises(ValueError):
      deploy_pathways_service.build_worker_pod_spec_kwargs("tmp/workspace")

  @mock.patch.object(deploy_pathways_service, "run_deployment", autospec=True)
  def test_main_passes_head_and_worker_flags(self, mock_run_deployment):
    with flagsaver.as_parsed(
        head_node_selector=(
            "cloud.google.com/gke-nodepool=cpu-user-pool,workload=cpu-user"
        ),
        head_tolerations="cpu-user-pool=true:NoSchedule,dedicated:NoExecute",
        worker_tmp_host_path="/tmp/workspace",
    ):
      deploy_pathways_service.main(["deploy_pathways_service"])

    kwargs = mock_run_deployment.call_args.kwargs
    self.assertEqual(
        kwargs["head_node_selector"],
        ["cloud.google.com/gke-nodepool=cpu-user-pool", "workload=cpu-user"],
    )
    self.assertEqual(
        kwargs["head_tolerations"],
        ["cpu-user-pool=true:NoSchedule", "dedicated:NoExecute"],
    )
    self.assertEqual(kwargs["worker_tmp_host_path"], "/tmp/workspace")

  def test_run_deployment_colocated_python_sidecar(self):
    captured_config = {}

    def capture_yaml_dump(config, *args, **kwargs):
      del args, kwargs
      captured_config.update(config)
      return ""

    with mock.patch.object(
        deploy_pathways_service.yaml, "dump", side_effect=capture_yaml_dump
    ):
      deploy_pathways_service.run_deployment(
          tpu_type="v5e",
          topology="4x8",
          num_slices=2,
          jobset_name="test-jobset",
          gcs_bucket="gs://test-bucket",
          server_image=(
              "us-docker.pkg.dev/test-project/test-repo/server:test-tag"
          ),
          sidecar_image=(
              "us-docker.pkg.dev/test-project/test-repo/sidecar:test-tag"
          ),
          dry_run=True,
      )

    worker_job = next(
        j
        for j in captured_config["spec"]["replicatedJobs"]
        if j["name"] == "pathways-worker"
    )
    worker_pod_spec = worker_job["template"]["spec"]["template"]["spec"]
    containers = {c["name"]: c for c in worker_pod_spec["containers"]}
    init_containers = {c["name"]: c for c in worker_pod_spec["initContainers"]}
    # The sidecar runs as a native sidecar so it starts before pathways-worker.
    self.assertNotIn("colocated-python-sidecar", containers)
    self.assertIn("colocated-python-sidecar", init_containers)
    self.assertEqual(
        containers["pathways-worker"]["image"],
        "us-docker.pkg.dev/test-project/test-repo/server:test-tag",
    )
    self.assertIn(
        "--cloud_pathways_sidecar_shm_directory=/tmp/sidecar_dir",
        containers["pathways-worker"]["args"],
    )
    sidecar_env = {
        e["name"]: e["value"]
        for e in init_containers["colocated-python-sidecar"]["env"]
    }
    self.assertEqual(
        sidecar_env["CLOUD_PATHWAYS_SIDECAR_SHM_DIRECTORY"], "/tmp/sidecar_dir"
    )
    self.assertEqual(sidecar_env["LOGLEVEL"], "DEBUG")

  @mock.patch.object(gke_utils, "get_log_link")
  @mock.patch.object(gke_utils, "get_current_cluster_and_project")
  def test_run_deployment_cloud_logging_link(
      self, mock_detect, mock_get_log_link
  ):
    mock_detect.return_value = ("test-cluster", "test-project")
    mock_get_log_link.return_value = (
        "https://console.cloud.google.com/logs/query;dummy"
    )
    mock_deploy = mock.MagicMock()

    deploy_pathways_service.run_deployment(
        tpu_type="v5e",
        topology="4x8",
        num_slices=2,
        jobset_name="test-jobset",
        gcs_bucket="gs://test-bucket",
        server_image="server-image",
        sidecar_image="sidecar-image",
        dry_run=False,
        deploy_func=mock_deploy,
    )

    mock_detect.assert_called_once()
    mock_get_log_link.assert_called_once()
    _, kwargs = mock_get_log_link.call_args
    self.assertEqual(kwargs["cluster"], "test-cluster")
    self.assertEqual(kwargs["project"], "test-project")
    self.assertEqual(kwargs["job_name"], "test-jobset")
    start_time = datetime.datetime.fromisoformat(
        kwargs["start_time"].replace("Z", "+00:00")
    )
    end_time = datetime.datetime.fromisoformat(
        kwargs["end_time"].replace("Z", "+00:00")
    )
    self.assertEqual(end_time - start_time, gke_utils.LOG_LINK_WINDOW)

  @parameterized.named_parameters(
      dict(testcase_name="neither", cluster=None, project=None),
      dict(testcase_name="no_cluster", cluster=None, project="test-project"),
      dict(testcase_name="no_project", cluster="test-cluster", project=None),
  )
  @mock.patch.object(gke_utils, "get_log_link")
  @mock.patch.object(gke_utils, "get_current_cluster_and_project")
  def test_run_deployment_missing_cluster_or_project_raises(
      self, mock_detect, mock_get_log_link, cluster, project
  ):
    mock_detect.return_value = (cluster, project)
    mock_deploy = mock.MagicMock()

    with self.assertRaises(ValueError):
      deploy_pathways_service.run_deployment(
          tpu_type="v5e",
          topology="4x8",
          num_slices=2,
          jobset_name="test-jobset",
          gcs_bucket="gs://test-bucket",
          server_image="server-image",
          sidecar_image="sidecar-image",
          dry_run=False,
          deploy_func=mock_deploy,
      )

    mock_detect.assert_called_once()
    mock_get_log_link.assert_not_called()
    mock_deploy.assert_not_called()

  @mock.patch.object(gke_utils, "get_log_link")
  def test_run_deployment_dry_run_no_log_link(self, mock_get_log_link):
    mock_deploy = mock.MagicMock()

    deploy_pathways_service.run_deployment(
        tpu_type="v5e",
        topology="4x8",
        num_slices=2,
        jobset_name="test-jobset",
        gcs_bucket="gs://test-bucket",
        server_image="server-image",
        sidecar_image="sidecar-image",
        dry_run=True,
        deploy_func=mock_deploy,
    )

    mock_get_log_link.assert_not_called()
    mock_deploy.assert_not_called()

  @mock.patch.object(deploy_pathways_service.config, "load_kube_config")
  def test_deploy_jobset_raises_on_config_exception(self, mock_load_kube):
    mock_load_kube.side_effect = deploy_pathways_service.config.ConfigException(
        "No local config"
    )
    dummy_yaml = {"metadata": {"name": "test-jobset", "namespace": "default"}}
    with self.assertRaises(deploy_pathways_service.config.ConfigException):
      deploy_pathways_service.deploy_jobset(dummy_yaml)

  @mock.patch.object(deploy_pathways_service.client, "CustomObjectsApi")
  @mock.patch.object(deploy_pathways_service.config, "load_kube_config")
  def test_deploy_jobset_raises_on_api_exception(
      self, mock_load_kube, mock_api_cls
  ):
    del mock_load_kube
    mock_api_cls.return_value.create_namespaced_custom_object.side_effect = (
        deploy_pathways_service.client.rest.ApiException(
            status=500, reason="Internal Server Error"
        )
    )
    dummy_yaml = {"metadata": {"name": "test-jobset", "namespace": "default"}}
    with self.assertRaises(deploy_pathways_service.client.rest.ApiException):
      deploy_pathways_service.deploy_jobset(dummy_yaml)

  @mock.patch.object(deploy_pathways_service, "run_deployment")
  def test_main_flag_conflict_raises_value_error(self, mock_run):
    with flagsaver.as_parsed(
        jax_version="0.12.0", server_image="custom-image"
    ):
      with self.assertRaisesRegex(
          ValueError, "Cannot provide both --jax_version and --server_image"
      ):
        deploy_pathways_service.main([])
    mock_run.assert_not_called()


if __name__ == "__main__":
  FLAGS = flags.FLAGS
  FLAGS.jobset_name = "dummy"
  FLAGS.jax_version = "dummy"
  FLAGS.tpu_type = "v5e"
  FLAGS.topology = "4x8"
  FLAGS.num_slices = 2
  FLAGS.gcs_bucket = "dummy"
  absltest.main()
