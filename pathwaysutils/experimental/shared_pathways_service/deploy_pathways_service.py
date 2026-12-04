"""Deploys Pathways service to a Kubernetes cluster using a JobSet template."""

from collections.abc import Callable, Sequence
import dataclasses
import datetime
import logging
import math
from typing import Any
from absl import app
from absl import flags
from kubernetes import client
from kubernetes import config
from pathwaysutils.experimental.gke import jobset
from pathwaysutils.experimental.shared_pathways_service import gke_utils
import yaml

_logger = logging.getLogger(__name__)

# Flag definitions
FLAGS = flags.FLAGS
_JOBSET_NAME = flags.DEFINE_string(
    "jobset_name", "pathways-service", "Name of the JobSet"
)
_JAX_VERSION = flags.DEFINE_string(
    "jax_version", "0.12.0", "JAX version (e.g., 0.12.0)"
)
_SERVER_IMAGE = flags.DEFINE_string(
    "server_image", None, "Full path to the server Docker image"
)
_SIDECAR_IMAGE = flags.DEFINE_string(
    "sidecar_image",
    None,
    "Full path to the colocated Python sidecar Docker image. If not set, the"
    " service is deployed without the sidecar.",
)
_TPU_TYPE = flags.DEFINE_enum(
    "tpu_type", "v6e", ["v5e", "v5p", "v6e", "tpu7x"], "TPU type"
)
_TOPOLOGY = flags.DEFINE_string(
    "topology", "2x2", "TPU topology (e.g., 4x8, 2x2x2)"
)
_NUM_SLICES = flags.DEFINE_integer(
    "num_slices", 2, "Number of TPU slices"
)
_GCS_BUCKET = flags.DEFINE_string(
    "gcs_bucket",
    "gs://pathways-test-bucket",
    "GCS bucket name for scratch space",
)
_DRY_RUN = flags.DEFINE_boolean(
    "dry_run",
    False,
    "If true, only print the generated YAML without deploying.",
)
_MAX_RESTARTS = flags.DEFINE_integer(
    "max_restarts",
    30,
    "Maximum number of times the JobSet is recreated after any of its Jobs"
    " fails before the JobSet is marked failed. This is a lifetime limit"
    " across all failure causes. In practice restarts come from the Pathways"
    " head (a crash, or an eviction such as a GKE node upgrade), since worker"
    " Jobs have an effectively unlimited backoff limit.",
    lower_bound=0,
)
_HEAD_NODE_POOL = flags.DEFINE_string(
    "head_node_pool",
    "cpu-np",
    "GKE node pool for the Pathways head (resource manager) pod. Use this"
    " when the cluster's CPU node pool is not named 'cpu-np'.",
)
_HEAD_TOLERATIONS = flags.DEFINE_list(
    "head_tolerations",
    [],
    "Comma-separated tolerations for the Pathways head pod, each in the form"
    " 'key[=value]:Effect' (e.g. 'cpu-user-pool=true:NoSchedule'). Use this"
    " when --head_node_pool is tainted.",
)
_DEFAULT_HEAD_NODE_POOL = "cpu-np"
_WORKER_TMP_HOST_PATH = flags.DEFINE_string(
    "worker_tmp_host_path",
    "/tmp",
    "Host path backing the workers' 'shared-tmp' volume (mounted at /tmp in"
    " the containers). Use this when the cluster restricts hostPath volumes,"
    " e.g. '/tmp/workspace'.",
)
_DEFAULT_WORKER_TMP_HOST_PATH = "/tmp"
_SHARED_TMP_VOLUME_NAME = "shared-tmp"
_SIDECAR_SHM_DIR = "/tmp/sidecar_dir"
# These make the colocated Python sidecar logs as verbose as possible so that
# issues in the sidecar (e.g. array (de)serialization during checkpointing) can
# be debugged from the container logs.
_SIDECAR_DEBUG_ENV = {
    # Disable Python stdout/stderr buffering so logs are emitted immediately
    # and are not lost if the container crashes.
    "PYTHONUNBUFFERED": "1",
    # Python logging level for the sidecar.
    "LOGLEVEL": "DEBUG",
    # glog (C++) logging: emit INFO and above (0 = INFO) and enable VLOG(n)
    # messages for n <= 5.
    "GLOG_minloglevel": "0",
    "GLOG_v": "5",
    # TSL/XLA (C++) logging used by JAX: emit INFO and above and enable VLOG(n)
    # messages for n <= 5.
    "TF_CPP_MIN_LOG_LEVEL": "0",
    "TF_CPP_MIN_VLOG_LEVEL": "5",
    # TPU runtime (libtpu) logging: emit INFO and above.
    "TPU_MIN_LOG_LEVEL": "0",
    # Per-module verbose logging (level 5) for the array serialization modules
    # used when transferring/checkpointing arrays via the sidecar.
    "GLOG_vmodule": "jax_array_handlers=5,type_handlers=5,tensorstore_utils=5",
}


@dataclasses.dataclass(frozen=True)
class TPUConfig:
  """Holds configuration details for a specific TPU type."""
  machine_type: str
  chips_per_vm: int
  accelerator_label: str
  instance_prefix: str


def _validate_topology(topology):
  """Validates the topology flag format."""
  try:
    dims = topology.split("x")
    if not (2 <= len(dims) <= 3):
      return False
    for dim in dims:
      if not dim.isdigit():
        return False
      if int(dim) <= 0:
        return False
    return True
  except ValueError:
    return False


flags.register_validator(
    "topology",
    _validate_topology,
    message=(
        "--topology must be in the format like 'AxB' or 'AxBxC', where A, B, C"
        " are positive integers."
    ),
)


def get_tpu_config(tpu_type: str) -> TPUConfig:
  """Returns a TPUConfig object containing TPU configuration details."""
  tpu_configs = {
      "v5e": TPUConfig(
          machine_type="ct5lp-hightpu-4t",
          chips_per_vm=4,
          accelerator_label="tpu-v5-lite-podslice",
          instance_prefix="tpuv5e",
      ),
      "v5p": TPUConfig(
          machine_type="ct5p-hightpu-4t",
          chips_per_vm=4,
          accelerator_label="tpu-v5p-slice",
          instance_prefix="tpuv5",
      ),
      "v6e": TPUConfig(
          machine_type="ct6e-standard-4t",
          chips_per_vm=4,
          accelerator_label="tpu-v6e-slice",
          instance_prefix="tpuv6e",
      ),
      "tpu7x": TPUConfig(
          machine_type="tpu7x-standard-4t",
          chips_per_vm=4,
          accelerator_label="tpu7x",
          instance_prefix="tpu7x",
      ),
  }
  if tpu_type not in tpu_configs:
    raise ValueError(
        f"Unsupported TPU type: {tpu_type}. Supported types are:"
        f" {list(tpu_configs.keys())}"
    )
  return tpu_configs[tpu_type]


def calculate_vms_per_slice(topology: str, chips_per_vm: int) -> int:
  """Calculates the number of VMs per slice based on the topology."""
  try:
    dims = [int(d) for d in topology.split("x")]
    total_chips = math.prod(dims)
    if total_chips % chips_per_vm != 0:
      raise ValueError(
          f"Total chips ({total_chips}) in topology {topology} is not divisible"
          f" by chips_per_vm ({chips_per_vm})"
      )
    return total_chips // chips_per_vm
  except ValueError as e:
    raise ValueError(
        f"Invalid topology format: {topology}. Expected format like 'AxB' or"
        f" 'AxBxC'. {e}"
    ) from e


def parse_toleration(spec: str) -> client.V1Toleration:
  """Parses a 'key[=value]:Effect' string into a V1Toleration."""
  key_value, sep, effect = spec.strip().rpartition(":")
  if not sep or not key_value or not effect:
    raise ValueError(
        f"Invalid toleration {spec!r}. Expected 'key[=value]:Effect'."
    )
  key, has_value, value = key_value.partition("=")
  if not key:
    raise ValueError(f"Invalid toleration {spec!r}: empty key.")
  if has_value:
    return client.V1Toleration(
        key=key, operator="Equal", value=value, effect=effect
    )
  return client.V1Toleration(key=key, operator="Exists", effect=effect)


def build_head_pod_spec_kwargs(
    head_node_pool: str, head_tolerations: Sequence[str]
) -> dict[str, Any] | None:
  """Returns head pod spec overrides, or None to keep the defaults."""
  kwargs = {}
  if head_node_pool and head_node_pool != _DEFAULT_HEAD_NODE_POOL:
    kwargs["node_selector"] = {jobset.GKE_NODEPOOL_KEY: head_node_pool}
  if head_tolerations:
    kwargs["tolerations"] = [parse_toleration(t) for t in head_tolerations]
  return kwargs or None


def build_worker_pod_spec_kwargs(
    worker_tmp_host_path: str,
) -> dict[str, Any] | None:
  """Returns worker pod spec overrides, or None to keep the defaults."""
  if (
      not worker_tmp_host_path
      or worker_tmp_host_path == _DEFAULT_WORKER_TMP_HOST_PATH
  ):
    return None
  # PathwaysJobSet merges volumes by name, so this replaces the default
  # 'shared-tmp' hostPath volume while keeping its /tmp mount.
  return {
      "volumes": [
          client.V1Volume(
              name=_SHARED_TMP_VOLUME_NAME,
              host_path=client.V1HostPathVolumeSource(
                  path=worker_tmp_host_path, type="DirectoryOrCreate"
              ),
          )
      ]
  }


def deploy_jobset(jobset_yaml: dict[str, Any]) -> None:
  """Deploys the JobSet to the current Kubernetes cluster."""
  try:
    config.load_kube_config()
    api = client.CustomObjectsApi()
    api.create_namespaced_custom_object(
        group="jobset.x-k8s.io",
        version="v1alpha2",
        namespace=jobset_yaml["metadata"]["namespace"],
        body=jobset_yaml,
        plural="jobsets",
    )
    _logger.info(
        "JobSet '%s' created successfully.", jobset_yaml["metadata"]["name"]
    )
  except client.rest.ApiException:
    _logger.exception("Error creating JobSet")
    raise
  except config.ConfigException:
    _logger.exception("Error loading Kubernetes configuration")
    raise


def _add_sidecar(pw_jobset: jobset.PathwaysJobSet, sidecar_image: str) -> None:
  """Adds the colocated Python sidecar to the workers."""
  pw_jobset.add_colocated_python(
      image=sidecar_image,
      shm_mount_path=_SIDECAR_SHM_DIR,
      env=_SIDECAR_DEBUG_ENV,
  )


def run_deployment(
    *,
    tpu_type,
    topology,
    num_slices,
    jobset_name,
    gcs_bucket,
    server_image,
    sidecar_image: str | None,
    dry_run,
    deploy_func: Callable[[dict[str, Any]], None] = deploy_jobset,
    max_restarts: int = 30,
    head_node_pool: str = _DEFAULT_HEAD_NODE_POOL,
    head_tolerations: Sequence[str] = (),
    worker_tmp_host_path: str = _DEFAULT_WORKER_TMP_HOST_PATH,
) -> None:
  """Executes the deployment logic."""
  head_pod_spec_kwargs = build_head_pod_spec_kwargs(
      head_node_pool, head_tolerations
  )
  extra_jobset_kwargs = {}
  if head_pod_spec_kwargs:
    extra_jobset_kwargs["head_pod_spec_kwargs"] = head_pod_spec_kwargs
  worker_pod_spec_kwargs = build_worker_pod_spec_kwargs(worker_tmp_host_path)
  if worker_pod_spec_kwargs:
    extra_jobset_kwargs["worker_pod_spec_kwargs"] = worker_pod_spec_kwargs
  # Use PathwaysJobSet builder instead of YAML template.
  pw_jobset = jobset.PathwaysJobSet(
      name=jobset_name,
      namespace="default",
      pathways_dir=gcs_bucket,
      tpu_type=tpu_type,
      topology=topology,
      num_slices=num_slices,
      shared_pathways_service=True,
      max_restarts=max_restarts,
      # TODO(b/496958026): Remove this once go/sps-worker-pod-stability is
      # implemented
      max_slice_restarts=1000000,
      pathways_rm_and_worker_image=(
          server_image or jobset.DEFAULT_PATHWAYS_RM_AND_WORKER_IMAGE
      ),
      **extra_jobset_kwargs,
  )

  if sidecar_image:
    _add_sidecar(pw_jobset, sidecar_image)
  else:
    _logger.info(
        "No sidecar image is set. Deploying the service without the colocated"
        " Python sidecar."
    )

  jobset_config = pw_jobset.to_dict()

  _logger.info("--- Generated JobSet YAML ---")
  _logger.info("\n%s", yaml.dump(jobset_config))

  if not dry_run:
    _logger.info("Deploying JobSet...")
    cluster, project = gke_utils.get_current_cluster_and_project()
    if not cluster or not project:
      raise ValueError(
          "Cluster or project could not be determined from kubeconfig. Run"
          " 'gcloud container clusters get-credentials ... && kubectl config"
          " set-context --current --namespace=default' OR 'kubectl config"
          " set-context --current --user=... --cluster=...'"
          " first."
      )
    now = datetime.datetime.now(datetime.timezone.utc)
    start_time = now.isoformat(timespec="milliseconds").replace("+00:00", "Z")
    end_time = (now + gke_utils.LOG_LINK_WINDOW).isoformat(
        timespec="milliseconds"
    ).replace("+00:00", "Z")
    cloud_logging_link = gke_utils.get_log_link(
        cluster=cluster,
        project=project,
        job_name=jobset_name,
        start_time=start_time,
        end_time=end_time,
    )
    _logger.info(
        "View SPS deployment logs in Cloud Logging: %s", cloud_logging_link
    )

    deploy_func(jobset_config)
  else:
    _logger.info("Dry run mode, not deploying.")


def main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError("Too many command-line arguments.")

  logging.getLogger().setLevel(logging.INFO)

  try:
    if (
        flags.FLAGS["jax_version"].present
        and flags.FLAGS["server_image"].present
    ):
      raise ValueError("Cannot provide both --jax_version and --server_image")

    if _SERVER_IMAGE.value:
      server_image = _SERVER_IMAGE.value
    else:
      server_image = (
          "us-docker.pkg.dev/cloud-tpu-v2-images/cloud-pathways/"
          f"server:jax-{_JAX_VERSION.value}"
      )

    run_deployment(
        tpu_type=_TPU_TYPE.value,
        topology=_TOPOLOGY.value,
        num_slices=_NUM_SLICES.value,
        jobset_name=_JOBSET_NAME.value,
        gcs_bucket=_GCS_BUCKET.value,
        server_image=server_image,
        sidecar_image=_SIDECAR_IMAGE.value,
        dry_run=_DRY_RUN.value,
        max_restarts=_MAX_RESTARTS.value,
        head_node_pool=_HEAD_NODE_POOL.value,
        head_tolerations=_HEAD_TOLERATIONS.value,
        worker_tmp_host_path=_WORKER_TMP_HOST_PATH.value,
    )
  except ValueError as e:
    _logger.exception("Error: %s", e)
    raise


if __name__ == "__main__":
  app.run(main)
