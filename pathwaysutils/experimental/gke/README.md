# PathwaysJobSet Builder

`PathwaysJobSet` generates and deploys Kubernetes `JobSet` resources (`jobset.x-k8s.io`) for running distributed Pathways workloads on Google Kubernetes Engine (GKE) without requiring custom controllers.

## Installation

```bash
pip install 'pathwaysutils[gke]'
```

## Quickstart

```python
from pathwaysutils.experimental.gke import jobset

pw_jobset = jobset.PathwaysJobSet(
    name="my-workload",
    namespace="default",
    pathways_dir="gs://my-bucket/pathways-scratch",
    tpu_type="v5e",
    topology="2x4",
    num_slices=1,
)

# Export to YAML or deploy directly to the active cluster
pw_jobset.export_yaml("jobset.yaml")
pw_jobset.apply(recreate=True)
```

## Features

### Elasticity & Multislice
Scale across multiple TPU slices with dynamic resilience:

```python
pw_jobset = jobset.PathwaysJobSet(
    name="elastic-v6e",
    namespace="default",
    pathways_dir="gs://my-bucket/scratch",
    tpu_type="v6e",
    topology="4x4",
    num_slices=4,
    elastic_slices=2,  # Configures Pathways Proxy for dynamic slice recovery
)
```

### GKE Dynamic Slicing & Twisted Torus Topologies
On `tpu7x`, 3D twisted torus topologies (`<shape>_twisted`, such as
`4x4x8_twisted`) automatically configure worker pods for GKE Dynamic Slicing
with the `cloud.google.com/gke-tpu-slice-topology` pod annotation. Pass
`dynamic_slicing=True` to use GKE Dynamic Slicing with untwisted `tpu7x`
topologies:

```python
pw_jobset = jobset.PathwaysJobSet(
    name="twisted-tpu7x",
    namespace="default",
    pathways_dir="gs://my-bucket/scratch",
    tpu_type="tpu7x",
    topology="4x4x8_twisted",
    num_slices=1,
)
```

### Heterogeneous Multi-Topology Slices
Combine multiple TPU slice topologies as separate worker `replicatedJobs`
within a single `JobSet`. Call `add_worker_topology` before worker mutators
(`add_colocated_python`, `add_gcsfuse`, `with_custom_libtpu`, or
`with_metrics`) so they apply across all worker templates:

```python
pw_jobset = (
    jobset.PathwaysJobSet(
        name="heterogeneous-v5e",
        namespace="default",
        pathways_dir="gs://my-bucket/scratch",
        tpu_type="v5e",
        topology="4x8",
        num_slices=1,
    )
    .add_worker_topology(
        tpu_type="ct5lp-hightpu-8t",
        topology="2x4",
        num_slices=1,
    )
)
```

### In-Pod User Workload
Run training or inference directly in the head pod alongside the Resource Manager and Proxy sidecars:

```python
pw_jobset.add_user_workload(
    image="us-docker.pkg.dev/my-project/images/my-trainer:latest",
    command="python3 train.py --batch_size=32",
    env={"LOG_LEVEL": "INFO"},
)
```

### Colocated Python Sidecar
Inject a sidecar container onto worker pods sharing memory with
`pathways-worker` for zero-copy tensor transfers:

```python
pw_jobset.add_colocated_python(
    image="us-docker.pkg.dev/my-project/images/worker-sidecar:latest",
    shm_mount_path="/tmp/shared-memory",
    shm_size_limit="16Gi",
)
```

### GCSFuse Cloud Storage Mounts
Mount GCS buckets to head, worker, or all containers:

```python
pw_jobset.add_gcsfuse(
    containers="all",
    mount_path="/data",
    bucket="my-data-bucket",
    read_only=True,
)
```

### Custom `libtpu.so` Runtime Override
Set `TPU_LIBRARY_PATH` across the Pathways containers (`pathways-rm`,
`pathways-proxy`, and `pathways-worker` when `containers="all"`) without
injecting it into user or sidecar containers:

```python
pw_jobset.with_custom_libtpu(
    libtpu_path="/data/libtpu/libtpu.so",
    containers="all",
)
```

### Pathways Metrics
Push the Pathways metrics whose public names match an RE2 regular expression
from the Pathways containers to an OpenTelemetry collector over OTLP/gRPC. By
default, they go to the Google-Built OpenTelemetry Collector at
`opentelemetry-collector.opentelemetry.svc.cluster.local:4317`, which writes
them to Cloud Monitoring; pass `endpoint` for another collector. Requires
Pathways images built on or after 2026-12-04 (e.g., `latest`, or a dated tag
from `20261204` on):

```python
pw_jobset.with_metrics(metrics_regex="compilation|chip_seconds|errors")
```

### Container & Pod Spec Overrides
Customize arguments, environment variables, resources, or volumes on any container or pod:

```python
pw_jobset = jobset.PathwaysJobSet(
    ...,
    rm_container_kwargs={"args": ["--v=1"]},
    proxy_container_kwargs={"env": {"XLA_FLAGS": "--xla_dump_to=/tmp"}},
    worker_container_kwargs={"args": ["--stderrthreshold=0"]},
    worker_pod_spec_kwargs={"priority_class_name": "high-priority"},
)
```

## Serialization & Round-Tripping

Convert between Python objects, YAML files, and dictionaries:

```python
# Save and load JobSet configurations
pw_jobset.export_yaml("jobset.yaml")
loaded_jobset = jobset.PathwaysJobSet.import_yaml("jobset.yaml")

# Inspect raw Kubernetes resource dictionary
config_dict = pw_jobset.to_dict()
```
