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
"""Pathways JobSet generator and builder (with Worker Job Config)."""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import json
import logging
import posixpath
import time
from typing import Any, Mapping, Sequence

from pathwaysutils import tpu_utils
import yaml

try:
  import kubernetes
except ImportError as e:
  raise ImportError(
      "GKE utilities require `kubernetes`. "
      "Please install pathwaysutils with GKE support:\n\n"
      "    pip install 'pathwaysutils[gke]'\n"
  ) from e

from kubernetes import client
from kubernetes import config as k8s_config

_logger = logging.getLogger(__name__)

# Core constants.
PATHWAYS_HEAD_JOB_NAME = "pathways-head"
PATHWAYS_WORKER_JOB_NAME = "pathways-worker"

DEFAULT_PATHWAYS_RM_AND_WORKER_IMAGE = (
    "us-docker.pkg.dev/cloud-tpu-v2-images/cloud-pathways/server"
)
DEFAULT_PATHWAYS_PROXY_IMAGE = (
    "us-docker.pkg.dev/cloud-tpu-v2-images/cloud-pathways/proxy_server"
)

PATHWAYS_PROXY_PORT = 29000
PATHWAYS_RM_PORT = 29001
PATHWAYS_WORKER_PORT = 29005

GKE_NODEPOOL_KEY = "cloud.google.com/gke-nodepool"
GKE_TPU_ACCELERATOR_KEY = "cloud.google.com/gke-tpu-accelerator"
GKE_TPU_TOPOLOGY_KEY = "cloud.google.com/gke-tpu-topology"
GKE_TPU_SLICE_TOPOLOGY_ANNOTATION = "cloud.google.com/gke-tpu-slice-topology"
EXCLUSIVE_TOPOLOGY_ANNOTATION = "alpha.jobset.sigs.k8s.io/exclusive-topology"
CUSTOM_LIBTPU_VOLUME_NAME = "custom-libtpu"

MACHINE_TYPE_TO_TPU_VERSION_MAP = {
    "tpu7x-standard-4t": "tpu7x",
    "tpu7x": "tpu7x",
    "ct6e-standard-4t": "tpuv6e",
    "v6e": "tpuv6e",
    "ct6e-standard-8t": "tpuv6e1t",
    "ct5p-hightpu-4t": "tpuv5",
    "v5p": "tpuv5",
    "ct5lp-hightpu-4t": "tpuv5e",
    "v5e": "tpuv5e",
    "ct5lp-hightpu-8t": "tpuv5e1t",
    "ct4p-hightpu-4t": "tpuv4",
    "v4": "tpuv4",
}

MACHINE_TYPE_TO_GKE_ACCELERATOR_TYPE_MAP = {
    "tpu7x-standard-4t": "tpu7x",
    "tpu7x": "tpu7x",
    "ct6e-standard-4t": "tpu-v6e-slice",
    "v6e": "tpu-v6e-slice",
    "ct6e-standard-8t": "tpu-v6e-slice",
    "ct5p-hightpu-4t": "tpu-v5p-slice",
    "v5p": "tpu-v5p-slice",
    "ct5lp-hightpu-4t": "tpu-v5-lite-podslice",
    "v5e": "tpu-v5-lite-podslice",
    "ct5lp-hightpu-8t": "tpu-v5-lite-podslice",
    "ct4p-hightpu-4t": "tpu-v4-podslice",
    "v4": "tpu-v4-podslice",
}


@dataclasses.dataclass
class _WorkerJob:
  replicas: int
  template: client.V1JobTemplateSpec
  instance_type: str | None = None
  name: str | None = None
  overridden_env: frozenset[str] = frozenset()


def _worker_job_names(worker_jobs: Sequence[_WorkerJob]) -> list[str]:
  """Returns the replicatedJob names for worker_jobs."""
  if len(worker_jobs) == 1:
    return [PATHWAYS_WORKER_JOB_NAME]
  return [
      job.name if job.name is not None else f"{PATHWAYS_WORKER_JOB_NAME}-{i}"
      for i, job in enumerate(worker_jobs)
  ]


def _parse_worker_topology(
    tpu_type: str,
    topology: str,
    num_slices: int,
    dynamic_slicing: bool | None = None,
) -> tuple[str, str, str, int, int, bool]:
  """Validates worker slice settings and returns TPU, topology, and VM sizing."""
  if num_slices <= 0:
    raise ValueError(f"num_slices ({num_slices}) must be positive")
  tpu_version = MACHINE_TYPE_TO_TPU_VERSION_MAP.get(tpu_type.lower())
  if not tpu_version:
    raise ValueError(f"Unsupported TPU type: {tpu_type}")
  gke_accel_type = MACHINE_TYPE_TO_GKE_ACCELERATOR_TYPE_MAP[tpu_type.lower()]

  dims, suffix = tpu_utils.parse_topology_dimensions(topology)
  if suffix is not None and tpu_version != "tpu7x":
    raise ValueError(
        f"Topology suffix {suffix!r} is only supported for tpu7x, got"
        f" {tpu_type!r}"
    )
  is_twisted = suffix == tpu_utils.TWISTED_SUFFIX
  use_dynamic_slicing = (
      is_twisted if dynamic_slicing is None else dynamic_slicing
  )
  if is_twisted and not use_dynamic_slicing:
    raise ValueError(
        f"Twisted topology {topology!r} requires dynamic_slicing=True on GKE"
    )
  if use_dynamic_slicing and tpu_version != "tpu7x":
    raise ValueError(
        f"dynamic_slicing=True is only supported for tpu7x, got {tpu_type!r}"
    )
  dims_str = "x".join(str(d) for d in dims)
  normalized_topology = f"{dims_str}_{suffix}" if suffix else dims_str
  # TODO(b/592266103): Remove gke_topology once GKE supports the explicit
  # `_untwisted` suffix and use normalized_topology directly.
  gke_topology = (
      f"{dims_str}_{tpu_utils.TWISTED_SUFFIX}" if is_twisted else dims_str
  )

  total_chips = tpu_utils.parse_topology(normalized_topology)
  chips_per_vm = 8 if tpu_type.lower().endswith("8t") else 4
  if total_chips < chips_per_vm:
    num_vms = 1
  elif total_chips % chips_per_vm != 0:
    raise ValueError(
        f"Total chips ({total_chips}) for topology {topology!r} must be"
        f" divisible by chips_per_vm ({chips_per_vm}) for {tpu_type!r}"
    )
  else:
    num_vms = total_chips // chips_per_vm

  return (
      f"{tpu_version}:{normalized_topology}",
      gke_topology,
      gke_accel_type,
      num_vms,
      chips_per_vm,
      use_dynamic_slicing,
  )


def _format_image(image: str, default_tag: str) -> str:
  """Appends default_tag if image does not already specify a tag or digest."""
  if "@" in image:
    return image
  last_slash = image.rfind("/")
  if ":" in image[last_slash + 1:]:
    return image
  return f"{image}:{default_tag}"


def _deserialize_dict(
    api_client: Any, data_dict: Mapping[str, Any], klass: Any
) -> Any:
  """Deserializes a dictionary into a Kubernetes client model instance."""
  raw = json.dumps(data_dict)
  if "content_type" in inspect.signature(api_client.deserialize).parameters:
    return api_client.deserialize(raw, klass, "application/json")

  class FakeResponse:

    def __init__(self, data):
      self.data = data

  return api_client.deserialize(FakeResponse(raw), klass)


def _make_env_var(
    name: str, value: str | client.V1EnvVarSource
) -> client.V1EnvVar:
  """Returns an environment variable with a literal value or a value source."""
  if isinstance(value, client.V1EnvVarSource):
    return client.V1EnvVar(name=name, value_from=value)
  return client.V1EnvVar(name=name, value=value)


def _apply_container_kwargs(
    container: client.V1Container,
    container_kwargs: Mapping[str, Any] | None,
) -> None:
  """Applies caller-provided `client.V1Container` fields to a container.

  `args` and `volume_mounts` are appended to the container's defaults. `env` is
  a mapping of environment variable names to values, either strings or
  `client.V1EnvVarSource`s (e.g., a `field_ref` or `secret_key_ref`); each one
  replaces the default variable with the same name or is added after the
  defaults. Any other field replaces the default, with a warning if the
  container already sets that field.

  Args:
    container: Container to update in place.
    container_kwargs: `client.V1Container` fields to apply.

  Raises:
    ValueError: `container_kwargs` sets `name` or `image`, or a field that
      `client.V1Container` does not have.
    TypeError: `env` is not a mapping, or one of its values is neither a string
      nor a `client.V1EnvVarSource`.
  """
  if not container_kwargs:
    return
  kwargs = dict(container_kwargs)
  for field in ("name", "image"):
    if field in kwargs:
      raise ValueError(
          f"Cannot set {field!r} of the {container.name} container with"
          " container kwargs."
      )
  unknown = sorted(set(kwargs) - set(client.V1Container.openapi_types))
  if unknown:
    raise ValueError(
        f"Unknown client.V1Container fields for {container.name}: {unknown}"
    )

  extra_args = kwargs.pop("args", None)
  if extra_args:
    container.args = list(container.args or []) + list(extra_args)
  extra_volume_mounts = kwargs.pop("volume_mounts", None)
  if extra_volume_mounts:
    container.volume_mounts = list(container.volume_mounts or []) + list(
        extra_volume_mounts
    )

  env = kwargs.pop("env", None) or {}
  if not isinstance(env, Mapping):
    raise TypeError(
        f"env of the {container.name} container must be a mapping of names to"
        f" values, got {type(env).__name__}."
    )
  env = dict(env)
  for var_name, value in env.items():
    if not isinstance(value, (str, client.V1EnvVarSource)):
      raise TypeError(
          f"Environment variable {var_name} of the {container.name} container"
          " must be a str or client.V1EnvVarSource, got"
          f" {type(value).__name__}."
      )
  if env:
    merged_env = []
    for var in container.env or []:
      if var.name in env:
        value = env.pop(var.name)
        _logger.debug(
            "Overriding environment variable %s of %s with %s",
            var.name,
            container.name,
            value,
        )
        merged_env.append(_make_env_var(var.name, value))
      else:
        merged_env.append(var)
    merged_env.extend(_make_env_var(k, v) for k, v in env.items())
    container.env = merged_env

  for field, value in kwargs.items():
    existing = getattr(container, field)
    if existing is not None and existing != value:
      _logger.warning(
          "Replacing the default %s of the %s container.",
          field,
          container.name,
      )
    setattr(container, field, value)


def _merge_pod_spec_kwargs(
    defaults: Mapping[str, Any],
    pod_spec_kwargs: Mapping[str, Any] | None,
    pod_name: str,
) -> dict[str, Any]:
  """Merges caller-provided `client.V1PodSpec` fields into the defaults.

  `volumes` are merged by name: a volume replaces the default volume with the
  same name (with a warning if they differ) or is added after the defaults, so
  that required volumes such as `shared-tmp` are kept. Any other field replaces
  the default.

  Args:
    defaults: Default `client.V1PodSpec` fields.
    pod_spec_kwargs: `client.V1PodSpec` fields to apply.
    pod_name: Name of the pod, for log messages.

  Returns:
    The merged `client.V1PodSpec` fields.
  """
  merged = dict(defaults)
  if not pod_spec_kwargs:
    return merged
  overrides = dict(pod_spec_kwargs)
  extra_volumes = overrides.pop("volumes", None)
  merged.update(overrides)
  if extra_volumes:
    volumes = {v.name: v for v in merged.get("volumes") or []}
    for volume in extra_volumes:
      if volume.name in volumes and volumes[volume.name] != volume:
        _logger.warning(
            "Replacing the default %s volume of the %s pod.",
            volume.name,
            pod_name,
        )
      volumes[volume.name] = volume
    merged["volumes"] = list(volumes.values())
  return merged


def _build_rm_container(
    pathways_dir: str,
    num_slices: int,
    instance_type: str,
    rm_image: str,
    rm_container_kwargs: Mapping[str, Any] | None,
) -> client.V1Container:
  """Builds the `pathways-rm` container.

  Args:
    pathways_dir: GCS path for Pathways scratch space.
    num_slices: Number of slices.
    instance_type: TPU instance type (e.g., "tpuv5:2x2").
    rm_image: Docker image for the Resource Manager, including the tag.
    rm_container_kwargs: Optional `client.V1Container` fields for the container;
      see `PathwaysJobSet.__init__`.

  Returns:
    The `pathways-rm` container.
  """
  rm_args = [
      f"--server_port={PATHWAYS_RM_PORT}",
      f"--gcs_scratch_location={pathways_dir}",
      "--node_type=resource_manager",
      f"--instance_count={num_slices}",
      f"--instance_type={instance_type}",
  ]
  rm_env = [
      client.V1EnvVar(
          name="REPLICATED_JOB_NAME",
          value_from=client.V1EnvVarSource(
              field_ref=client.V1ObjectFieldSelector(
                  field_path="metadata.annotations['jobset.sigs.k8s.io/replicatedjob-name']"
              )
          ),
      ),
      client.V1EnvVar(
          name="JOBSET_NAME",
          value_from=client.V1EnvVarSource(
              field_ref=client.V1ObjectFieldSelector(
                  field_path=(
                      "metadata.annotations['jobset.sigs.k8s.io/jobset-name']"
                  )
              )
          ),
      ),
      client.V1EnvVar(
          name="HOST_ADDRESS",
          value_from=client.V1EnvVarSource(
              field_ref=client.V1ObjectFieldSelector(
                  field_path=(
                      "metadata.labels['jobset.sigs.k8s.io/coordinator']"
                  )
              )
          ),
      ),
      client.V1EnvVar(name="TPU_SKIP_MDS_QUERY", value="true"),
  ]
  rm_container = client.V1Container(
      name="pathways-rm",
      image=rm_image,
      image_pull_policy="Always",
      args=rm_args,
      env=rm_env,
      ports=[
          client.V1ContainerPort(
              container_port=PATHWAYS_RM_PORT, protocol="TCP"
          ),
          client.V1ContainerPort(container_port=29002, protocol="TCP"),
      ],
      readiness_probe=client.V1Probe(
          tcp_socket=client.V1TCPSocketAction(port=PATHWAYS_RM_PORT),
          period_seconds=1,
      ),
      resources=client.V1ResourceRequirements(
          limits={"cpu": "8", "memory": "32G"}
      ),
  )
  _apply_container_kwargs(rm_container, rm_container_kwargs)
  return rm_container


def _build_proxy_container(
    pathways_dir: str,
    elastic_slices: int,
    proxy_image: str,
    proxy_container_kwargs: Mapping[str, Any] | None,
) -> client.V1Container:
  """Builds the `pathways-proxy` container.

  Args:
    pathways_dir: GCS path for Pathways scratch space.
    elastic_slices: Number of elastic slices.
    proxy_image: Docker image for the Proxy, including the tag.
    proxy_container_kwargs: Optional `client.V1Container` fields for the
      container; see `PathwaysJobSet.__init__`.

  Returns:
    The `pathways-proxy` container.
  """
  proxy_args = [
      f"--server_port={PATHWAYS_PROXY_PORT}",
      f"--resource_manager_address=$(PATHWAYS_HEAD):{PATHWAYS_RM_PORT}",
      f"--gcs_scratch_location={pathways_dir}",
  ]
  if elastic_slices > 0:
    proxy_args.append(f"--num_elastic_instances={elastic_slices}")

  proxy_env = [
      client.V1EnvVar(
          name="PATHWAYS_HEAD",
          value_from=client.V1EnvVarSource(
              field_ref=client.V1ObjectFieldSelector(
                  field_path=(
                      "metadata.labels['jobset.sigs.k8s.io/coordinator']"
                  )
              )
          ),
      ),
      client.V1EnvVar(
          name="IFRT_PROXY_USE_INSECURE_GRPC_CREDENTIALS",
          value="true",
      ),
  ]
  proxy_container = client.V1Container(
      name="pathways-proxy",
      image=proxy_image,
      image_pull_policy="Always",
      args=proxy_args,
      env=proxy_env,
      ports=[
          client.V1ContainerPort(
              container_port=PATHWAYS_PROXY_PORT, protocol="TCP"
          )
      ],
      readiness_probe=client.V1Probe(
          tcp_socket=client.V1TCPSocketAction(port=PATHWAYS_PROXY_PORT),
          period_seconds=1,
      ),
      resources=client.V1ResourceRequirements(
          limits={"cpu": "16", "memory": "100G"}
      ),
  )
  _apply_container_kwargs(proxy_container, proxy_container_kwargs)
  return proxy_container


class PathwaysJobSet:
  """JobSet configuration generator for Pathways."""

  def __init__(
      self,
      name: str,
      namespace: str,
      pathways_dir: str,
      tpu_type: str,
      topology: str,
      num_slices: int,
      max_restarts: int = 0,
      max_slice_restarts: int = 1_000_000,
      termination_grace_period_seconds: int | None = None,
      pathways_version: str = "latest",
      jobset_api_version: str = "v1alpha2",
      elastic_slices: int = 0,
      labels: Mapping[str, str] | None = None,
      annotations: Mapping[str, str] | None = None,
      shared_pathways_service: bool = False,
      pathways_rm_and_worker_image: str = DEFAULT_PATHWAYS_RM_AND_WORKER_IMAGE,
      pathways_proxy_image: str = DEFAULT_PATHWAYS_PROXY_IMAGE,
      head_pod_spec_kwargs: Mapping[str, Any] | None = None,
      worker_pod_spec_kwargs: Mapping[str, Any] | None = None,
      rm_container_kwargs: Mapping[str, Any] | None = None,
      proxy_container_kwargs: Mapping[str, Any] | None = None,
      worker_container_kwargs: Mapping[str, Any] | None = None,
      dynamic_slicing: bool | None = None,
  ):
    """Initializes the instance.

    Args:
      name: Name of the JobSet.
      namespace: Namespace of the JobSet.
      pathways_dir: GCS path for Pathways scratch space.
      tpu_type: TPU type (e.g., "v5e").
      topology: TPU topology (e.g., "2x2" or "4x4x8_twisted").
      num_slices: Number of slices.
      max_restarts: Maximum number of restarts for the JobSet.
      max_slice_restarts: Maximum number of slice restarts (defaults to
        1_000_000 in headless and SPS mode).
      termination_grace_period_seconds: Optional termination grace period.
      pathways_version: Version tag for Pathways images.
      jobset_api_version: API version of JobSet.
      elastic_slices: Number of elastic slices.
      labels: Optional labels for the JobSet.
      annotations: Optional annotations for the JobSet.
      shared_pathways_service: Whether to run only RM for Shared Pathways
        Service.
      pathways_rm_and_worker_image: Base Docker image for Resource Manager and
        Worker containers.
      pathways_proxy_image: Base Docker image for Proxy container.
      head_pod_spec_kwargs: Optional keyword arguments passed to
        `client.V1PodSpec` for the head pod (e.g., `node_selector`,
        `priority_class_name`, `host_network`, `dns_policy`). `volumes` are
        merged with the default volumes by name; other fields replace the
        defaults.
      worker_pod_spec_kwargs: Optional keyword arguments passed to
        `client.V1PodSpec` for the worker pods (e.g., `priority_class_name`,
        `host_network`, `dns_policy`, `volumes`). `volumes` are merged with the
        default volumes by name, so the default `shared-tmp` volume is kept
        unless a volume with the same name replaces it; other fields replace the
        defaults.
      rm_container_kwargs: Optional `client.V1Container` fields for the
        `pathways-rm` container. `args` and `volume_mounts` are appended to the
        defaults. `env` maps environment variable names to values (strings or
        `client.V1EnvVarSource`s), which replace the default variables with the
        same name or are added. Other fields (e.g., `resources`) replace the
        defaults, with a warning if the container sets them by default. `name`
        and `image` cannot be set.
      proxy_container_kwargs: Same as `rm_container_kwargs`, for the
        `pathways-proxy` container. Not allowed with `shared_pathways_service`,
        which runs no proxy.
      worker_container_kwargs: Same as `rm_container_kwargs`, for the
        `pathways-worker` container.
      dynamic_slicing: Whether to configure worker pods for GKE Dynamic Slicing
        (`cloud.google.com/gke-tpu-slice-topology` pod annotation without a
        static `cloud.google.com/gke-tpu-topology` node selector or single
        nodepool `exclusive-topology` constraint). Only supported for `tpu7x`.
        Defaults to `True` for `_twisted` topologies and `False` otherwise.

    Raises:
      ValueError: An argument is invalid.
    """
    if shared_pathways_service and proxy_container_kwargs:
      raise ValueError(
          "proxy_container_kwargs cannot be used with"
          " shared_pathways_service=True, which runs no proxy."
      )
    self._shared_pathways_service = shared_pathways_service
    self._pathways_rm_and_worker_image = pathways_rm_and_worker_image
    self._pathways_proxy_image = pathways_proxy_image
    self._dynamic_slicing = dynamic_slicing

    self._name = name
    self._namespace = namespace
    self._pathways_dir = pathways_dir
    self._jobset_api_version = jobset_api_version
    self._max_restarts = max_restarts
    self._max_slice_restarts = max_slice_restarts
    self._labels = dict(labels) if labels else {}
    self._annotations = dict(annotations) if annotations else {}

    (
        instance_type,
        gke_topology,
        gke_accel_type,
        num_vms,
        chips_per_vm,
        use_dynamic_slicing,
    ) = _parse_worker_topology(
        tpu_type, topology, num_slices, dynamic_slicing=dynamic_slicing
    )
    if elastic_slices < 0:
      raise ValueError(f"elastic_slices ({elastic_slices}) cannot be negative")
    if elastic_slices > num_slices:
      raise ValueError(
          f"elastic_slices ({elastic_slices}) cannot be greater than "
          f"num_slices ({num_slices})"
      )
    image_tag = pathways_version
    self._image_tag = image_tag

    # Build head template.
    self._head_job_template = self._build_head_job_template(
        pathways_dir=pathways_dir,
        num_slices=num_slices,
        instance_type=instance_type,
        image_tag=image_tag,
        elastic_slices=elastic_slices,
        shared_pathways_service=shared_pathways_service,
        pathways_rm_and_worker_image=pathways_rm_and_worker_image,
        pathways_proxy_image=pathways_proxy_image,
        head_pod_spec_kwargs=head_pod_spec_kwargs,
        rm_container_kwargs=rm_container_kwargs,
        proxy_container_kwargs=proxy_container_kwargs,
    )

    worker_kwargs = (
        dict(worker_pod_spec_kwargs) if worker_pod_spec_kwargs else {}
    )
    if termination_grace_period_seconds is not None:
      worker_kwargs.setdefault(
          "termination_grace_period_seconds", termination_grace_period_seconds
      )
    self._worker_pod_spec_kwargs = worker_kwargs
    self._worker_container_kwargs = (
        dict(worker_container_kwargs) if worker_container_kwargs else None
    )

    # Build worker template.
    self._worker_job_template = self._build_worker_job_template(
        pathways_dir=pathways_dir,
        num_vms=num_vms,
        chips_per_vm=chips_per_vm,
        gke_accel_type=gke_accel_type,
        topology=gke_topology,
        image_tag=image_tag,
        max_slice_restarts=max_slice_restarts,
        pathways_rm_and_worker_image=pathways_rm_and_worker_image,
        worker_pod_spec_kwargs=worker_kwargs,
        worker_container_kwargs=worker_container_kwargs,
        dynamic_slicing=use_dynamic_slicing,
    )
    self._worker_jobs = [
        _WorkerJob(
            replicas=num_slices,
            template=self._worker_job_template,
            instance_type=instance_type,
            overridden_env=frozenset(
                (worker_container_kwargs or {}).get("env") or ()
            ),
        )
    ]

    self._success_policy = None

  @property
  def head_job_template(self) -> client.V1JobTemplateSpec:
    return self._head_job_template

  @property
  def worker_job_template(self) -> client.V1JobTemplateSpec:
    return self._worker_job_template

  @property
  def worker_job_templates(self) -> tuple[client.V1JobTemplateSpec, ...]:
    return tuple(job.template for job in self._worker_jobs)

  @property
  def pathways_rm_and_worker_image(self) -> str:
    return self._pathways_rm_and_worker_image

  @property
  def pathways_proxy_image(self) -> str:
    return self._pathways_proxy_image

  def _build_head_job_template(
      self,
      pathways_dir: str,
      num_slices: int,
      instance_type: str,
      image_tag: str,
      elastic_slices: int,
      shared_pathways_service: bool,
      pathways_rm_and_worker_image: str,
      pathways_proxy_image: str,
      head_pod_spec_kwargs: Mapping[str, Any] | None = None,
      rm_container_kwargs: Mapping[str, Any] | None = None,
      proxy_container_kwargs: Mapping[str, Any] | None = None,
  ) -> client.V1JobTemplateSpec:
    """Builds the head job template for the JobSet.

    Args:
      pathways_dir: GCS path for Pathways scratch space.
      num_slices: Number of slices.
      instance_type: TPU instance type (e.g., "tpuv5:2x2").
      image_tag: Version tag for Pathways images.
      elastic_slices: Number of elastic slices.
      shared_pathways_service: Whether to run only RM for Shared Pathways
        Service.
      pathways_rm_and_worker_image: Base Docker image for Resource Manager.
      pathways_proxy_image: Base Docker image for Proxy container.
      head_pod_spec_kwargs: Optional keyword arguments passed to
        `client.V1PodSpec` for the head pod.
      rm_container_kwargs: Optional `client.V1Container` fields for the
        `pathways-rm` container; see `__init__`.
      proxy_container_kwargs: Optional `client.V1Container` fields for the
        `pathways-proxy` container; see `__init__`.

    Returns:
      The head job template.
    """
    containers = [
        _build_rm_container(
            pathways_dir=pathways_dir,
            num_slices=num_slices,
            instance_type=instance_type,
            rm_image=_format_image(pathways_rm_and_worker_image, image_tag),
            rm_container_kwargs=rm_container_kwargs,
        )
    ]
    if not shared_pathways_service:
      containers.append(
          _build_proxy_container(
              pathways_dir=pathways_dir,
              elastic_slices=elastic_slices,
              proxy_image=_format_image(pathways_proxy_image, image_tag),
              proxy_container_kwargs=proxy_container_kwargs,
          )
      )

    pod_spec_kwargs = _merge_pod_spec_kwargs(
        {
            "containers": containers,
            "restart_policy": "Never",
            "node_selector": {GKE_NODEPOOL_KEY: "cpu-np"},
        },
        head_pod_spec_kwargs,
        PATHWAYS_HEAD_JOB_NAME,
    )

    head_pod_spec = client.V1PodSpec(**pod_spec_kwargs)

    job_annotations = {
        "alpha.jobset.sigs.k8s.io/exclusive-topology": "kubernetes.io/hostname"
    }

    head_job_template = client.V1JobTemplateSpec(
        metadata=client.V1ObjectMeta(annotations=job_annotations),
        spec=client.V1JobSpec(
            backoff_limit=0,
            completion_mode="Indexed",
            completions=1,
            parallelism=1,
            template=client.V1PodTemplateSpec(
                metadata=client.V1ObjectMeta(
                    annotations=job_annotations, labels={}
                ),
                spec=head_pod_spec,
            ),
        ),
    )
    return head_job_template

  def _build_worker_job_template(
      self,
      pathways_dir: str,
      num_vms: int,
      chips_per_vm: int,
      gke_accel_type: str,
      topology: str,
      image_tag: str,
      max_slice_restarts: int,
      pathways_rm_and_worker_image: str,
      worker_pod_spec_kwargs: Mapping[str, Any] | None = None,
      worker_container_kwargs: Mapping[str, Any] | None = None,
      job_name: str = PATHWAYS_WORKER_JOB_NAME,
      dynamic_slicing: bool = False,
  ) -> client.V1JobTemplateSpec:
    """Builds the worker job template for the JobSet."""
    worker_image = _format_image(pathways_rm_and_worker_image, image_tag)

    args = [
        f"--resource_manager_address=$(PATHWAYS_HEAD):{PATHWAYS_RM_PORT}",
        f"--server_port={PATHWAYS_WORKER_PORT}",
        f"--gcs_scratch_location={pathways_dir}",
    ]
    worker_env = [
        client.V1EnvVar(name="TPU_MIN_LOG_LEVEL", value="0"),
        client.V1EnvVar(name="TF_CPP_MIN_LOG_LEVEL", value="0"),
        client.V1EnvVar(name="XCLOUD_ENVIRONMENT", value="GCP"),
        client.V1EnvVar(name="MEGASCALE_GRPC_ENABLE_XOR_TRACER", value="false"),
        client.V1EnvVar(name="MEGASCALE_PORT", value="8080"),
        client.V1EnvVar(
            name="MEGASCALE_NUM_SLICES",
            value_from=client.V1EnvVarSource(
                field_ref=client.V1ObjectFieldSelector(
                    field_path="metadata.labels['jobset.sigs.k8s.io/replicatedjob-replicas']"
                )
            ),
        ),
        client.V1EnvVar(
            name="JOBSET_NAME",
            value_from=client.V1EnvVarSource(
                field_ref=client.V1ObjectFieldSelector(
                    field_path=(
                        "metadata.annotations['jobset.sigs.k8s.io/jobset-name']"
                    )
                )
            ),
        ),
        client.V1EnvVar(
            name="REPLICATED_JOB_NAME",
            value_from=client.V1EnvVarSource(
                field_ref=client.V1ObjectFieldSelector(
                    field_path="metadata.annotations['jobset.sigs.k8s.io/replicatedjob-name']"
                )
            ),
        ),
        client.V1EnvVar(
            name="MEGASCALE_SLICE_ID",
            value_from=client.V1EnvVarSource(
                field_ref=client.V1ObjectFieldSelector(
                    field_path="metadata.labels['jobset.sigs.k8s.io/job-index']"
                )
            ),
        ),
        client.V1EnvVar(
            name="PATHWAYS_HEAD",
            value_from=client.V1EnvVarSource(
                field_ref=client.V1ObjectFieldSelector(
                    field_path=(
                        "metadata.labels['jobset.sigs.k8s.io/coordinator']"
                    )
                )
            ),
        ),
        client.V1EnvVar(
            name="MEGASCALE_COORDINATOR_ADDRESS",
            value_from=client.V1EnvVarSource(
                field_ref=client.V1ObjectFieldSelector(
                    field_path=(
                        "metadata.labels['jobset.sigs.k8s.io/coordinator']"
                    )
                )
            ),
        ),
    ]

    worker_container = client.V1Container(
        name="pathways-worker",
        image=worker_image,
        image_pull_policy="Always",
        args=args,
        env=worker_env,
        ports=[
            client.V1ContainerPort(
                container_port=PATHWAYS_WORKER_PORT, protocol="TCP"
            ),
            client.V1ContainerPort(container_port=29006, protocol="TCP"),
            client.V1ContainerPort(container_port=8471, protocol="TCP"),
            client.V1ContainerPort(container_port=8080, protocol="TCP"),
        ],
        volume_mounts=[
            client.V1VolumeMount(name="shared-tmp", mount_path="/tmp")
        ],
        resources=client.V1ResourceRequirements(
            limits={"google.com/tpu": str(chips_per_vm)}
        ),
    )
    _apply_container_kwargs(worker_container, worker_container_kwargs)

    if dynamic_slicing:
      node_selector = {
          GKE_TPU_ACCELERATOR_KEY: gke_accel_type,
      }
      pod_annotations = {
          GKE_TPU_SLICE_TOPOLOGY_ANNOTATION: topology,
      }
    else:
      node_selector = {
          GKE_TPU_ACCELERATOR_KEY: gke_accel_type,
          GKE_TPU_TOPOLOGY_KEY: topology,
      }
      pod_annotations = {
          EXCLUSIVE_TOPOLOGY_ANNOTATION: GKE_NODEPOOL_KEY,
      }

    backoff_limit = num_vms * max_slice_restarts

    pod_spec_kwargs = _merge_pod_spec_kwargs(
        {
            "containers": [worker_container],
            "node_selector": node_selector,
            "volumes": [
                client.V1Volume(
                    name="shared-tmp",
                    host_path=client.V1HostPathVolumeSource(
                        path="/tmp", type="DirectoryOrCreate"
                    ),
                )
            ],
            "restart_policy": "OnFailure",
        },
        worker_pod_spec_kwargs,
        job_name,
    )

    worker_pod_spec = client.V1PodSpec(**pod_spec_kwargs)

    worker_job_template = client.V1JobTemplateSpec(
        metadata=client.V1ObjectMeta(),
        spec=client.V1JobSpec(
            backoff_limit=backoff_limit,
            completion_mode="Indexed",
            completions=num_vms,
            parallelism=num_vms,
            template=client.V1PodTemplateSpec(
                metadata=client.V1ObjectMeta(annotations=pod_annotations),
                spec=worker_pod_spec,
            ),
        ),
    )
    return worker_job_template

  def add_worker_topology(
      self,
      tpu_type: str,
      topology: str,
      num_slices: int,
      *,
      name: str | None = None,
      worker_pod_spec_kwargs: Mapping[str, Any] | None = None,
      worker_container_kwargs: Mapping[str, Any] | None = None,
      dynamic_slicing: bool | None = None,
  ) -> "PathwaysJobSet":
    """Adds an additional worker TPU slice topology as a replicatedJob.

    Call before worker mutators such as `add_gcsfuse`, `add_external_sidecar`,
    `with_custom_libtpu`, or `with_metrics` so they apply across all worker
    templates.

    Args:
      tpu_type: TPU type (e.g., "v5e" or "ct5lp-hightpu-8t").
      topology: TPU topology (e.g., "2x4" or "4x4x8_twisted").
      num_slices: Number of slices for this topology.
      name: Optional `replicatedJob` name. Defaults to `pathways-worker-<index>`
        when multiple worker topologies are present.
      worker_pod_spec_kwargs: Optional `client.V1PodSpec` overrides merged onto
        the `worker_pod_spec_kwargs` passed to `__init__`.
      worker_container_kwargs: Optional `client.V1Container` overrides applied
        after the `worker_container_kwargs` passed to `__init__`.
      dynamic_slicing: Optional override for whether this worker job uses GKE
        Dynamic Slicing (only supported for `tpu7x`); defaults to the
        `dynamic_slicing` value passed to `__init__` for `tpu7x` workers (or
        `True` for `_twisted` topologies when unset).

    Returns:
      The `PathwaysJobSet` instance for chaining.

    Raises:
      ValueError: If called on an imported JobSet or an argument is invalid.
    """
    if any(job.instance_type is None for job in self._worker_jobs):
      raise ValueError(
          "add_worker_topology cannot be called on an imported JobSet."
      )
    if name is not None and (
        not name.strip() or name in (PATHWAYS_HEAD_JOB_NAME, "head", "worker")
    ):
      raise ValueError(f"Invalid worker job name: {name!r}")

    tpu_version = MACHINE_TYPE_TO_TPU_VERSION_MAP.get(tpu_type.lower())
    effective_dynamic_slicing = (
        self._dynamic_slicing
        if dynamic_slicing is None and tpu_version == "tpu7x"
        else dynamic_slicing
    )
    (
        instance_type,
        gke_topology,
        gke_accel_type,
        num_vms,
        chips_per_vm,
        use_dynamic_slicing,
    ) = _parse_worker_topology(
        tpu_type,
        topology,
        num_slices,
        dynamic_slicing=effective_dynamic_slicing,
    )
    job_name = (
        name
        if name is not None
        else f"{PATHWAYS_WORKER_JOB_NAME}-{len(self._worker_jobs)}"
    )
    existing_names = [
        job.name if job.name is not None else f"{PATHWAYS_WORKER_JOB_NAME}-{i}"
        for i, job in enumerate(self._worker_jobs)
    ]
    if job_name in existing_names:
      raise ValueError(f"Duplicate worker job name: {job_name!r}")

    merged_pod_kwargs = _merge_pod_spec_kwargs(
        self._worker_pod_spec_kwargs, worker_pod_spec_kwargs, job_name
    )
    worker_template = self._build_worker_job_template(
        pathways_dir=self._pathways_dir,
        num_vms=num_vms,
        chips_per_vm=chips_per_vm,
        gke_accel_type=gke_accel_type,
        topology=gke_topology,
        image_tag=self._image_tag,
        max_slice_restarts=self._max_slice_restarts,
        pathways_rm_and_worker_image=self._pathways_rm_and_worker_image,
        worker_pod_spec_kwargs=merged_pod_kwargs,
        worker_container_kwargs=self._worker_container_kwargs,
        job_name=job_name,
        dynamic_slicing=use_dynamic_slicing,
    )
    if worker_container_kwargs:
      _apply_container_kwargs(
          worker_template.spec.template.spec.containers[0],
          worker_container_kwargs,
      )

    overridden_env = frozenset({
        *((self._worker_container_kwargs or {}).get("env") or ()),
        *((worker_container_kwargs or {}).get("env") or ()),
    })
    self._worker_jobs.append(
        _WorkerJob(
            replicas=num_slices,
            template=worker_template,
            instance_type=instance_type,
            name=name,
            overridden_env=overridden_env,
        )
    )
    self._sync_multi_topology_config()
    return self

  def _sync_multi_topology_config(self) -> None:
    """Updates RM expected_instances and worker MegaScale slice env vars."""
    expected_instances: list[str] = []
    for job in self._worker_jobs:
      expected_instances.extend([f"{job.instance_type}"] * job.replicas)
    expected = ",".join(expected_instances)
    head_spec = self._head_job_template.spec.template.spec
    for container in head_spec.containers + (head_spec.init_containers or []):
      if container.name == "pathways-rm":
        new_args = []
        inserted = False
        for arg in container.args:
          if arg.startswith((
              "--instance_count=",
              "--instance_type=",
              "--expected_instances=",
          )):
            if not inserted:
              new_args.append(f"--expected_instances={expected}")
              inserted = True
          else:
            new_args.append(arg)
        container.args = new_args

    total_slices = sum(job.replicas for job in self._worker_jobs)
    slice_offset = 0
    for job in self._worker_jobs:
      for container in job.template.spec.template.spec.containers:
        if container.name == "pathways-worker":
          for i, env_var in enumerate(container.env):
            if (
                env_var.name == "MEGASCALE_NUM_SLICES"
                and "MEGASCALE_NUM_SLICES" not in job.overridden_env
            ):
              container.env[i] = client.V1EnvVar(
                  name="MEGASCALE_NUM_SLICES", value=str(total_slices)
              )
            elif (
                env_var.name == "MEGASCALE_SLICE_ID"
                and "MEGASCALE_SLICE_ID" not in job.overridden_env
                and job.replicas == 1
            ):
              container.env[i] = client.V1EnvVar(
                  name="MEGASCALE_SLICE_ID", value=str(slice_offset)
              )
      slice_offset += job.replicas

  def _filter_matching_containers(
      self,
      containers_param: str | Sequence[str],
      all_containers: list[client.V1Container],
  ) -> list[client.V1Container]:
    """Filters containers matching the containers_param selection."""
    if containers_param == "all":
      return all_containers
    if containers_param == "worker":
      return [c for c in all_containers if c.name == "pathways-worker"]

    filter_names = (
        [containers_param]
        if isinstance(containers_param, str)
        else set(containers_param)
    )
    return [c for c in all_containers if c.name in filter_names]

  def _enable_gcsfuse_annotations(
      self, job_template: client.V1JobTemplateSpec
  ) -> None:
    """Enables gke-gcsfuse/volumes annotation on job and pod metadata."""
    job_metadata = job_template.metadata or client.V1ObjectMeta()
    job_annotations = job_metadata.annotations or {}
    job_annotations["gke-gcsfuse/volumes"] = "true"
    job_metadata.annotations = job_annotations
    job_template.metadata = job_metadata

    pod_metadata = job_template.spec.template.metadata or client.V1ObjectMeta()
    pod_annotations = pod_metadata.annotations or {}
    pod_annotations["gke-gcsfuse/volumes"] = "true"
    pod_metadata.annotations = pod_annotations
    job_template.spec.template.metadata = pod_metadata

  def _add_volume_to_pod_spec(
      self, pod_spec: client.V1PodSpec, volume: client.V1Volume
  ) -> None:
    """Appends volume to pod_spec if not already present."""
    volumes = pod_spec.volumes or []
    if not any(v.name == volume.name for v in volumes):
      volumes.append(volume)
      pod_spec.volumes = volumes

  def add_user_workload(
      self,
      image: str,
      command: Sequence[str] | str,
      name: str = "user-workload",
      **container_kwargs: Any,
  ) -> "PathwaysJobSet":
    """Adds a user workload container to the head pod.

    Args:
      image: Docker image for the user workload.
      command: Command to execute in the container (string or sequence of
        strings).
      name: Container name for the user workload (default: 'user-workload').
      **container_kwargs: Optional `client.V1Container` fields (e.g., `env`,
        `resources`, `volume_mounts`), merged like `rm_container_kwargs` of
        `__init__`. `env` maps names to values, which replace the default JAX
        environment variables with the same name or are added.

    Returns:
      The PathwaysJobSet instance for chaining.
    """
    pod_spec = self._head_job_template.spec.template.spec

    cmd = ["sh", "-c", command] if isinstance(command, str) else list(command)

    default_env = {
        "JAX_PLATFORMS": "proxy",
        "JAX_BACKEND_TARGET": f"grpc://localhost:{PATHWAYS_PROXY_PORT}",
        "IFRT_PROXY_USE_INSECURE_GRPC_CREDENTIALS": "true",
    }
    user_container = client.V1Container(
        name=name,
        image=image,
        image_pull_policy="Always",
        command=cmd,
        env=[client.V1EnvVar(name=k, value=v) for k, v in default_env.items()],
    )
    _apply_container_kwargs(user_container, container_kwargs)

    init_containers = list(pod_spec.init_containers or [])
    containers = []
    for c in pod_spec.containers:
      if c.name in ("pathways-rm", "pathways-proxy"):
        c.restart_policy = "Always"  # pyrefly: ignore[missing-attribute]
        init_containers.append(c)
      elif c.name != name:
        containers.append(c)
    containers.append(user_container)
    pod_spec.init_containers = init_containers
    pod_spec.containers = containers

    if not self._shared_pathways_service:
      self._success_policy = {
          "operator": "All",
          "targetReplicatedJobs": [PATHWAYS_HEAD_JOB_NAME],
      }

    return self

  def add_external_sidecar(
      self,
      image: str,
      shm_mount_path: str = "/tmp/shared-memory",
      shm_size_limit: str | None = None,
      name: str = "external",
      **container_kwargs: Any,
  ) -> "PathwaysJobSet":
    """Adds an external sidecar to the worker pods.

    The sidecar runs as a native sidecar (an init container with
    `restartPolicy: Always`), so Kubernetes starts it before `pathways-worker`,
    which connects to it during placement initialization, and stops it when
    `pathways-worker` exits. The sidecar and the `pathways-worker` container
    share a memory-backed volume mounted at `shm_mount_path`, and
    `pathways-worker` is started with
    `--cloud_pathways_sidecar_shm_directory=<shm_mount_path>` so that large
    tensors are transferred through shared host memory. When `pathways-proxy`
    is present in the head pod, `--sidecar_name=external` is also appended to
    its arguments unless `--sidecar_name` is already specified.

    Args:
      image: Docker image for the external sidecar.
      shm_mount_path: Mount path of the shared memory volume in both the sidecar
        and the `pathways-worker` container.
      shm_size_limit: Optional size limit of the shared memory volume (e.g.,
        "16Gi"). If `None`, no `sizeLimit` is set: the memory-backed volume can
        grow up to the pod's memory limit (or the node's allocatable memory if
        the pod has no limit), and data written to it counts toward the pod's
        memory usage.
      name: Name prefix for the sidecar container, formatted as `<name>-sidecar`
        (default: 'external').
      **container_kwargs: Optional `client.V1Container` fields for the sidecar
        (e.g., `env`, `resources`, `volume_mounts`), merged like
        `rm_container_kwargs` of `__init__`. `env` maps names to values, which
        replace the default sidecar environment variables with the same name or
        are added. `volume_mounts` are appended to the default `shared-tmp` and
        shared memory mounts.

    Returns:
      The PathwaysJobSet instance for chaining.
    """
    for worker_template in self.worker_job_templates:
      self._add_sidecar_to_pod_spec(
          worker_template.spec.template.spec,
          image=image,
          shm_mount_path=shm_mount_path,
          shm_size_limit=shm_size_limit,
          name=name,
          container_kwargs=container_kwargs,
      )
    self._enable_sidecar_on_proxy()
    return self

  def _enable_sidecar_on_proxy(self) -> None:
    """Enables external sidecar support on `pathways-proxy` when present."""
    head_pod_spec = self._head_job_template.spec.template.spec
    all_containers = (head_pod_spec.containers or []) + (
        head_pod_spec.init_containers or []
    )
    for container in all_containers:
      if container.name == "pathways-proxy":
        args = list(container.args or [])
        if not any(
            a == "--sidecar_name" or a.startswith("--sidecar_name=")
            for a in args
        ):
          args.append("--sidecar_name=external")
          container.args = args

  def _add_sidecar_to_pod_spec(
      self,
      pod_spec: client.V1PodSpec,
      image: str,
      shm_mount_path: str,
      shm_size_limit: str | None,
      name: str,
      container_kwargs: Mapping[str, Any],
  ) -> None:
    """Adds an external sidecar container and shared memory to pod_spec."""

    # Add shared memory volume if not exists.
    volumes = pod_spec.volumes or []
    shm_volume_name = "shared-memory"
    shm_exists = any(v.name == shm_volume_name for v in volumes)
    if not shm_exists:
      volumes.append(
          client.V1Volume(
              name=shm_volume_name,
              empty_dir=client.V1EmptyDirVolumeSource(
                  medium="Memory", size_limit=shm_size_limit
              ),
          )
      )
      pod_spec.volumes = volumes

    # Add external sidecar container.
    sidecar_container = client.V1Container(
        name=f"{name}-sidecar",
        image=image,
        image_pull_policy="Always",
        env=[
            client.V1EnvVar(name="GRPC_SERVER_ADDRESS", value="0.0.0.0:50051"),
            client.V1EnvVar(
                name="CLOUD_PATHWAYS_SIDECAR_SHM_DIRECTORY",
                value=shm_mount_path,
            ),
        ],
        ports=[client.V1ContainerPort(container_port=50051)],
        volume_mounts=[
            client.V1VolumeMount(name="shared-tmp", mount_path="/tmp"),
            client.V1VolumeMount(
                name=shm_volume_name, mount_path=shm_mount_path
            ),
        ],
    )
    _apply_container_kwargs(sidecar_container, container_kwargs)
    # Run the sidecar as a native sidecar so that it is started before, and
    # stopped after, pathways-worker.
    sidecar_container.restart_policy = "Always"  # pyrefly: ignore[missing-attribute]

    sidecar_name = f"{name}-sidecar"
    init_containers = [
        c for c in (pod_spec.init_containers or []) if c.name != sidecar_name
    ]
    init_containers.append(sidecar_container)
    pod_spec.init_containers = init_containers

    # Add volume mount and shared memory flag to pathways-worker.
    for container in pod_spec.containers:
      if container.name == "pathways-worker":
        # The Pathways worker only enables shared memory transfers to the
        # sidecar when this flag is set.
        args = container.args or []
        if not any(
            a.startswith("--cloud_pathways_sidecar_shm_directory=")
            for a in args
        ):
          args.append(
              f"--cloud_pathways_sidecar_shm_directory={shm_mount_path}"
          )
        container.args = args
        volume_mounts = container.volume_mounts or []
        existing_shm_mount = next(
            (vm for vm in volume_mounts if vm.name == shm_volume_name), None
        )
        if existing_shm_mount is not None:
          if existing_shm_mount.mount_path != shm_mount_path:
            raise ValueError(
                f"Conflicting shm_mount_path {shm_mount_path!r};"
                f" {shm_volume_name!r} is already mounted at"
                f" {existing_shm_mount.mount_path!r}."
            )
        else:
          volume_mounts.append(
              client.V1VolumeMount(
                  name=shm_volume_name, mount_path=shm_mount_path
              )
          )
          container.volume_mounts = volume_mounts
        # Add env var for shm dir.
        worker_env = container.env or []
        if not any(
            e.name == "CLOUD_PATHWAYS_SIDECAR_SHM_DIRECTORY" for e in worker_env
        ):
          worker_env.append(
              client.V1EnvVar(
                  name="CLOUD_PATHWAYS_SIDECAR_SHM_DIRECTORY",
                  value=shm_mount_path,
              )
          )
          container.env = worker_env
        break

  def add_colocated_python(
      self,
      image: str,
      shm_mount_path: str = "/tmp/shared-memory",
      shm_size_limit: str | None = None,
      **container_kwargs: Any,
  ) -> "PathwaysJobSet":
    """Adds colocated python sidecar to the worker pods.

    Args:
      image: Docker image for the colocated python sidecar.
      shm_mount_path: Mount path of the shared memory volume in both the sidecar
        and the `pathways-worker` container.
      shm_size_limit: Optional size limit of the shared memory volume (e.g.,
        "16Gi"). If `None`, no `sizeLimit` is set.
      **container_kwargs: Optional `client.V1Container` fields for the sidecar
        (e.g., `env`, `resources`, `volume_mounts`), forwarded to
        `add_external_sidecar`.

    Returns:
      The PathwaysJobSet instance for chaining.
    """
    return self.add_external_sidecar(
        image=image,
        shm_mount_path=shm_mount_path,
        shm_size_limit=shm_size_limit,
        name="colocated-python",
        **container_kwargs,
    )

  def add_gcsfuse(
      self,
      containers: str | Sequence[str],
      mount_path: str,
      bucket: str,
      read_only: bool = False,
      mount_options: str = "implicit-dirs",
  ) -> "PathwaysJobSet":
    """Adds GCSFuse mount to specified containers."""
    bucket_hash = int(hashlib.md5(bucket.encode()).hexdigest(), 16) % (10**8)
    volume_name = f"gcsfuse-{bucket_hash}"
    volume_attributes = {"bucketName": bucket}
    if mount_options:
      volume_attributes["mountOptions"] = mount_options
    volume = client.V1Volume(
        name=volume_name,
        csi=client.V1CSIVolumeSource(
            driver="gcsfuse.csi.storage.gke.io",
            volume_attributes=volume_attributes,
        ),
    )
    volume_mount = client.V1VolumeMount(
        name=volume_name,
        mount_path=mount_path,
        read_only=read_only,
    )

    for job_template in (self._head_job_template, *self.worker_job_templates):
      pod_spec = job_template.spec.template.spec
      all_containers = (pod_spec.containers or []) + (
          pod_spec.init_containers or []
      )

      matching = self._filter_matching_containers(containers, all_containers)
      if not matching:
        continue

      self._enable_gcsfuse_annotations(job_template)
      self._add_volume_to_pod_spec(pod_spec, volume)

      for container in matching:
        volume_mounts = [
            vm
            for vm in (container.volume_mounts or [])
            if vm.mount_path != mount_path
        ]
        volume_mounts.append(volume_mount)
        container.volume_mounts = volume_mounts

    return self

  def with_custom_libtpu(
      self,
      libtpu_path: str,
      containers: str | Sequence[str] = "all",
  ) -> "PathwaysJobSet":
    """Overrides `TPU_LIBRARY_PATH` in the selected Pathways containers.

    Args:
      libtpu_path: Absolute container path to `libtpu.so`.
      containers: Target container selector (e.g. `"all"` or `"worker"`).

    Returns:
      Self for method chaining.

    Raises:
      ValueError: If `libtpu_path` is not a valid absolute file path.
    """
    stripped = libtpu_path.strip()
    if not stripped.startswith("/") or stripped.endswith("/"):
      raise ValueError(
          "libtpu_path must be an absolute container file path (got"
          f" {libtpu_path!r})."
      )
    path = posixpath.normpath(stripped)

    target_containers: str | Sequence[str] = (
        ("pathways-rm", "pathways-proxy", "pathways-worker")
        if containers == "all"
        else containers
    )

    for job_template in (self._head_job_template, *self.worker_job_templates):
      pod_spec = job_template.spec.template.spec
      all_containers = (pod_spec.containers or []) + (
          pod_spec.init_containers or []
      )
      matching = self._filter_matching_containers(
          target_containers, all_containers
      )
      if not matching:
        continue

      for container in matching:
        env = list(container.env or [])
        new_env_var = client.V1EnvVar(name="TPU_LIBRARY_PATH", value=path)
        for i, existing_env in enumerate(env):
          if existing_env.name == "TPU_LIBRARY_PATH":
            env[i] = new_env_var
            break
        else:
          env.append(new_env_var)
        container.env = env

    return self

  def with_metrics(
      self,
      metrics_regex: str,
      endpoint: str | None = None,
      containers: str | Sequence[str] = "all",
  ) -> "PathwaysJobSet":
    """Exports Pathways metrics to an OpenTelemetry collector.

    Sets `--metrics_regex` on the selected Pathways containers, which then push
    the Pathways metrics whose public names (e.g.,
    `pathways_pipe_message_latency_milliseconds`) contain a match of the RE2
    regular expression over OTLP/gRPC. By default, they push them to the
    Google-Built OpenTelemetry Collector at
    `http://opentelemetry-collector.opentelemetry.svc.cluster.local:4317`, which
    writes them to Cloud Monitoring. Also sets environment variables that
    identify where the metrics come from: `OTEL_SERVICE_NAME` to the container
    name, and `OTEL_RESOURCE_ATTRIBUTES` to the pod name and UID, through
    `K8S_POD_NAME` and `K8S_POD_UID`. Replaces previous values of the flag and
    of these variables. Requires Pathways images built on or after 2026-12-04
    (e.g., `latest`, or a dated tag from `20261204` on).

    Args:
      metrics_regex: RE2 regular expression that selects the metrics to export
        (e.g., `"compilation|chip_seconds|errors"`, or `"."` for all of them).
      endpoint: Optional OTLP endpoint of another collector, an `http://` or
        `https://` URL (e.g., `"http://my-collector.monitoring:4317"`). Sets
        `OTEL_EXPORTER_OTLP_ENDPOINT`.
      containers: Target container selector (e.g. `"all"` or `"worker"`).

    Returns:
      Self for method chaining.

    Raises:
      ValueError: If `metrics_regex` is empty or `endpoint` is not an `http://`
        or `https://` URL.
    """
    if not metrics_regex:
      raise ValueError("metrics_regex must not be empty.")
    if endpoint is not None and not endpoint.lower().startswith(
        ("http://", "https://")
    ):
      raise ValueError(
          f"endpoint must be an http:// or https:// URL (got {endpoint!r})."
      )

    target_containers: str | Sequence[str] = (
        ("pathways-rm", "pathways-proxy", "pathways-worker")
        if containers == "all"
        else containers
    )

    for job_template in (self._head_job_template, *self.worker_job_templates):
      pod_spec = job_template.spec.template.spec
      all_containers = (pod_spec.containers or []) + (
          pod_spec.init_containers or []
      )
      for container in self._filter_matching_containers(
          target_containers, all_containers
      ):
        container.args = [
            arg
            for arg in container.args or []
            if not arg.startswith("--metrics_regex=")
        ] + [f"--metrics_regex={metrics_regex}"]

        # Kubernetes expands $(K8S_POD_NAME) and $(K8S_POD_UID) only in the
        # variables after them, so these are appended in this order.
        metrics_env = [
            client.V1EnvVar(name="OTEL_SERVICE_NAME", value=container.name),
            client.V1EnvVar(
                name="K8S_POD_NAME",
                value_from=client.V1EnvVarSource(
                    field_ref=client.V1ObjectFieldSelector(
                        field_path="metadata.name"
                    )
                ),
            ),
            client.V1EnvVar(
                name="K8S_POD_UID",
                value_from=client.V1EnvVarSource(
                    field_ref=client.V1ObjectFieldSelector(
                        field_path="metadata.uid"
                    )
                ),
            ),
            client.V1EnvVar(
                name="OTEL_RESOURCE_ATTRIBUTES",
                value="k8s.pod.name=$(K8S_POD_NAME),k8s.pod.uid=$(K8S_POD_UID)",
            ),
        ]
        if endpoint is not None:
          metrics_env.append(
              client.V1EnvVar(
                  name="OTEL_EXPORTER_OTLP_ENDPOINT", value=endpoint
              )
          )
        metrics_env_names = {var.name for var in metrics_env}
        container.env = [
            var
            for var in container.env or []
            if var.name not in metrics_env_names
        ] + metrics_env

    return self

  def _compile_config(self) -> dict[str, Any]:
    """Compiles the JobSet configuration into a dictionary."""
    job_names = _worker_job_names(self._worker_jobs)
    with client.ApiClient() as api_client:
      serialized_head = api_client.sanitize_for_serialization(
          self._head_job_template
      )
      worker_jobs = [
          {
              "name": job_name,
              "replicas": job.replicas,
              "template": api_client.sanitize_for_serialization(job.template),
          }
          for job_name, job in zip(job_names, self._worker_jobs)
      ]

    head_job = {
        "name": PATHWAYS_HEAD_JOB_NAME,
        "replicas": 1,
        "template": serialized_head,
    }

    coordinator = {
        "replicatedJob": PATHWAYS_HEAD_JOB_NAME,
    }

    failure_policy: dict[str, Any] = {
        "restartStrategy": "Recreate",
    }
    if self._max_restarts > 0:
      failure_policy["maxRestarts"] = self._max_restarts

    jobset_config = {
        "apiVersion": f"jobset.x-k8s.io/{self._jobset_api_version}",
        "kind": "JobSet",
        "metadata": {
            "name": self._name,
            "namespace": self._namespace,
        },
        "spec": {
            "startupPolicy": {"startupPolicyOrder": "InOrder"},
            "failurePolicy": failure_policy,
            "network": {
                "enableDNSHostnames": True,
                "publishNotReadyAddresses": True,
            },
            "coordinator": coordinator,
            "replicatedJobs": [head_job, *worker_jobs],
        },
    }
    if self._labels:
      jobset_config["metadata"]["labels"] = self._labels  # pyrefly: ignore[bad-assignment]
    if self._annotations:
      jobset_config["metadata"]["annotations"] = self._annotations  # pyrefly: ignore[bad-assignment]
    if self._success_policy:
      jobset_config["spec"]["successPolicy"] = self._success_policy  # pyrefly: ignore[bad-assignment]

    return jobset_config

  def to_dict(self) -> dict[str, Any]:
    """Returns the JobSet configuration as a dictionary."""
    return self._compile_config()

  def export_yaml(self, filepath: str) -> None:
    """Exports the JobSet configuration to a YAML file."""
    with open(filepath, "w") as f:
      yaml.dump(self.to_dict(), f, default_flow_style=False)

  @classmethod
  def import_yaml(cls, filepath: str) -> "PathwaysJobSet":
    """Imports a JobSet configuration from a YAML file."""
    with open(filepath, "r") as f:
      config = yaml.safe_load(f)

    cls._validate_config(config)

    instance = cls.__new__(cls)
    instance._name = config["metadata"]["name"]
    instance._namespace = config["metadata"].get("namespace", "default")
    api_version_parts = config.get("apiVersion", "").split("/")
    instance._jobset_api_version = (
        api_version_parts[-1] if len(api_version_parts) > 1 else "v1alpha2"
    )
    instance._max_restarts = (
        config["spec"].get("failurePolicy", {}).get("maxRestarts", 0)
    )
    instance._labels = config["metadata"].get("labels", {})
    instance._annotations = config["metadata"].get("annotations", {})

    # Extract replicated jobs and deserialize.
    head_job_template: client.V1JobTemplateSpec | None = None
    worker_jobs: list[_WorkerJob] = []

    with client.ApiClient() as api_client:
      for job in config["spec"]["replicatedJobs"]:
        if job["name"] == PATHWAYS_HEAD_JOB_NAME:
          head_job_template = _deserialize_dict(
              api_client, job["template"], client.V1JobTemplateSpec
          )
        else:
          worker_jobs.append(
              _WorkerJob(
                  replicas=job["replicas"],
                  template=_deserialize_dict(
                      api_client, job["template"], client.V1JobTemplateSpec
                  ),
                  name=job["name"],
              )
          )

    if head_job_template is None:
      raise ValueError(f"Missing head job ({PATHWAYS_HEAD_JOB_NAME}) in config")
    if not worker_jobs:
      raise ValueError(
          f"Missing worker job ({PATHWAYS_WORKER_JOB_NAME}) in config"
      )

    instance._head_job_template = head_job_template
    instance._worker_job_template = worker_jobs[0].template
    instance._worker_jobs = worker_jobs

    rm_image = DEFAULT_PATHWAYS_RM_AND_WORKER_IMAGE
    proxy_image = DEFAULT_PATHWAYS_PROXY_IMAGE
    has_proxy = False
    if (
        head_job_template.spec
        and head_job_template.spec.template
        and head_job_template.spec.template.spec
    ):
      pod_spec = head_job_template.spec.template.spec
      all_containers = (pod_spec.containers or []) + (
          pod_spec.init_containers or []
      )
      for c in all_containers:
        if c.name == "pathways-rm" and c.image:
          rm_image = c.image
        elif c.name == "pathways-proxy":
          has_proxy = True
          if c.image:
            proxy_image = c.image
    instance._shared_pathways_service = not has_proxy
    instance._pathways_rm_and_worker_image = rm_image
    instance._pathways_proxy_image = proxy_image
    instance._dynamic_slicing = None

    instance._success_policy = config["spec"].get("successPolicy")
    return instance

  @classmethod
  def _validate_config(cls, config: dict[str, Any]) -> None:
    """Validates that the config is a valid Pathways JobSet."""
    if config.get("kind") != "JobSet":
      raise ValueError("Resource kind is not JobSet")
    job_names = [
        j["name"] for j in config.get("spec", {}).get("replicatedJobs", [])
    ]
    if PATHWAYS_HEAD_JOB_NAME not in job_names:
      raise ValueError(
          f"Missing head replicated job ('{PATHWAYS_HEAD_JOB_NAME}')"
      )
    if "worker" in job_names or len(job_names) < 2:
      raise ValueError(
          f"Missing worker replicated job ('{PATHWAYS_WORKER_JOB_NAME}')"
      )

  def apply(
      self, recreate: bool = False, field_manager: str = "pathwaysutils"
  ) -> None:
    """Applies the JobSet to the GKE cluster."""

    try:
      k8s_config.load_kube_config()
    except Exception:  # pylint: disable=broad-except
      try:
        k8s_config.load_incluster_config()
      except Exception as e:
        raise RuntimeError("Failed to load Kubernetes configuration") from e

    api = client.CustomObjectsApi()
    group = "jobset.x-k8s.io"
    version = self._jobset_api_version
    plural = "jobsets"

    exists = False
    try:
      api.get_namespaced_custom_object(
          group, version, self._namespace, plural, self._name
      )
      exists = True
    except client.rest.ApiException as e:
      if e.status != 404:
        raise

    if exists:
      if recreate:
        _logger.info(
            "JobSet %s already exists. Deleting it first...", self._name
        )
        api.delete_namespaced_custom_object(
            group, version, self._namespace, plural, self._name
        )

        # Poll for deletion.
        max_retries = 30
        for i in range(max_retries):
          try:
            api.get_namespaced_custom_object(
                group, version, self._namespace, plural, self._name
            )
            _logger.info(
                "Waiting for JobSet %s to be deleted... (%d/%d)",
                self._name,
                i + 1,
                max_retries,
            )
            time.sleep(2)
          except client.rest.ApiException as e:
            if e.status == 404:
              _logger.info("JobSet %s deleted.", self._name)
              break
            raise
        else:
          raise RuntimeError(
              f"Timeout waiting for JobSet {self._name} to be deleted"
          )
      else:
        raise RuntimeError(
            f"JobSet {self._name} already exists. Use recreate=True to"
            " overwrite."
        )

    _logger.info("Creating JobSet %s...", self._name)
    api.create_namespaced_custom_object(
        group=group,
        version=version,
        namespace=self._namespace,
        plural=plural,
        body=self.to_dict(),
        field_manager=field_manager,
    )
    _logger.info("JobSet %s created successfully.", self._name)
