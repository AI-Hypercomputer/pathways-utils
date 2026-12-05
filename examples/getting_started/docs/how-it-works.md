# How it works

This page explains what runs where, and why. The README has the steps.

## Settings

`.env` holds these settings as bare `KEY=VALUE` lines. The scripts stop on
other lines, except comments and blank lines. Your shell can't override them:
a script that finds one in its environment with another value says that it
ignores it, as in `SPOT=false ./scripts/setup.sh`.

| Setting | Default | What it sets |
| --- | --- | --- |
| `PROJECT` | Required | Your Google Cloud project |
| `BUCKET` | Required | A new bucket that only this sample uses, as `gs://NAME` |
| `REGION` | `us-south1` | Where the cluster, the bucket and the image repository go |
| `ZONE` | `us-south1-a` | The zone of the TPU slices and the CPU nodes: a zone of `REGION` that offers TPU v5e and `n4-standard-64` machines. Set it before the first deploy: the blueprint pins the system and CPU node pools to it, and a later change fails |
| `CLUSTER` | `pathways-sample` | The cluster, which also names the service accounts: 20 characters at most |
| `REPO` | `pathways-sample` | The Artifact Registry repository for the image |
| `PATHWAYS_TAG` | `jax-0.12.0.1` | The Pathways images, and the sample's jax version |
| `SPOT` | `true` | Spot capacity for the TPU slices. `false` uses on demand capacity, which needs TPU v5 Lite PodSlice chips quota and costs more |
| `AUTHORIZED_CIDR` | Your public IP, as IP/32 | The one address range that can reach the API server's IP endpoint |

## What setup creates

`setup.sh` runs these steps in order, and skips what already exists:

1. **Preflight, APIs, quota and zone.** `scripts/check.sh` checks your tools,
   sign in, permissions, bucket and public IP. Setup then turns on the APIs,
   and `check.sh` checks quota and zone, which need the Compute Engine API.
   `check.sh` changes nothing, and also runs alone.
2. **Repository and bucket.** The image repository and the bucket get the
   label `pathways-sample`. The preflight stops on a bucket without it,
   because the sample's service accounts get admin access to the bucket.
3. **Image.** Built in Cloud Build from the `Dockerfile` by
   `cloudbuild/image.yaml`, as the service account `CLUSTER-build`. Its tag
   holds the jax version and a hash of the code, so GKE's `IfNotPresent` pulls
   can't run a stale image.
4. **Data.** `pw/data.py`, run in Cloud Build by `cloudbuild/data.yaml`, writes
   lm1b to `$BUCKET/tfds`, the vocabulary to `$BUCKET/vocab` and the packed
   rows to `$BUCKET/packed`. On the cluster, Kueue would make this CPU only job
   wait for a whole TPU slice. Only training reads the data: `hello`, `bench`
   and `connect.sh` don't.
5. **Cluster.** `cluster.yaml`, deployed with [Cluster Toolkit](https://docs.cloud.google.com/cluster-toolkit/docs/overview):
   a VPC network with Cloud NAT, GKE with Kueue and JobSet, a system node pool
   of two `n2-standard-8` nodes, the CPU node pool `cpu-np` (`n4-standard-64`)
   for Pathways heads, two node service accounts, and two Spot TPU v5e node
   pools, one per slice. [Kueue](https://kueue.sigs.k8s.io/) queues each job
   until its TPU quota is free, and [JobSet](https://jobset.sigs.k8s.io/) runs
   the job's pods as one unit. Cluster Toolkit v1.107.0 fixes the machine type
   of `cpu-np`, so the sample can't pick a smaller one. The Terraform state
   goes in `.deploy/CLUSTER`. A
   rerun skips the deploy only if the last one succeeded with the same
   `cluster.yaml` and settings, and every node pool is RUNNING. With
   `AUTHORIZED_CIDR` unset, your public IP counts as a setting.
6. **Node grants and credentials.** On every run, both node service accounts
   get read access to the repository, and `storage.admin` on the bucket,
   because the Pathways compilation cache needs `storage.buckets.update`. Then
   `.kube/config` gets credentials for the cluster's DNS endpoint.

The quota check counts only what setup creates next. For a new cluster, that's
16 TPU v5e chips, 16 N2 CPUs, 64 N4 CPUs, and 80 CPUs in an all regions CPU
quota if your project has one. On a rerun, it's 8 chips per TPU pool that
isn't RUNNING, the system nodes if their pool isn't RUNNING, and a head node if
none is up. The preflight checks the all regions quota only when the Compute
Engine API lists it. It can't check the N4 quota, which the Quotas page names
CPUs per VM family, with the dimension `vm_family` N4.

## Access

Editor can't grant roles or create the cluster roles that Kueue and JobSet
install, so with Editor, you need the four extra roles that the README lists.
The builds run as `CLUSTER-build`, with `artifactregistry.writer` on the
repository and `storage.admin` on the bucket. A build that runs as your own
service account needs your own logs bucket: `$BUCKET/cloudbuild/logs`.

The nodes run as `CLUSTER-gke-np-sa` on the TPU hosts, and as
`CLUSTER-gke-wl-sa` on the system and CPU nodes. On the project, both have
only `container.defaultNodeServiceAccount`, which GKE needs for logs and
metrics. Your jobs act as these accounts: `gcluster` runs TPU and Pathways pods
with `hostNetwork: true`, which bypasses Workload Identity, and runs the
Pathways head's job container privileged. Treat their roles as your code's.

When setup deploys the cluster and cleanup deletes it, Terraform reaches the API
server through its IP endpoint. That endpoint accepts one range,
`AUTHORIZED_CIDR` or your public IP as IP/32 found with `dig`. Before Terraform
runs, the scripts set the endpoint's list to that one range. `0.0.0.0/0` opens
it to any address: IAM still applies, but use it only for a cluster that you
delete within hours. Everything else, `kubectl` and `gcluster` jobs included,
uses the DNS endpoint, a `*.gke.goog` name that checks IAM instead of your IP.

## Commands and jobs

The scripts run `kubectl` and `gcluster job` with `KUBECONFIG=.kube/config`,
the sample's own kubeconfig, and print them that way. They download gcluster
into `.tools/` and check it against a pinned checksum. To list and cancel jobs:

```shell
KUBECONFIG=.kube/config kubectl get jobsets
KUBECONFIG=.kube/config .tools/v1.107.0/gcluster job cancel JOB \
  --project PROJECT --cluster CLUSTER --location REGION
```

`run.sh` streams one container: `workload-container`, your program, in the
pod of McJAX process 0 or in the Pathways head pod. The head pod also runs
`pathways-proxy` and `pathways-rm`, the resource manager, and each TPU host of
a Pathways job runs a pod with `pathways-worker`. To read another log, list the
pods, then name the pod and the container:

```shell
KUBECONFIG=.kube/config kubectl get pods
KUBECONFIG=.kube/config kubectl logs POD -c CONTAINER
```

## run.sh settings

Set these before `run.sh`, as in `SLICES=2 ./scripts/run.sh pathways train`.

| Variable | Default | What it does |
| --- | --- | --- |
| `SLICES` | `1` | TPU slices for the job: `1` or `2`. `connect.sh` takes it too |
| `CONFIG` | `gemma3_270m` | `train`: one of the Flax example's configs at the pinned commit, such as `tiny` or `small`, without `.py` |
| `STEPS` | `200` | `train`: the training steps |
| `PROFILE` | `0` | `train`: `1` traces steps 10 to 29 to `$BUCKET/profiles`, so it needs 30 steps or more |
| `TRACE_HOSTS` | `2` | `train`: how many TPU hosts the Pathways profiler traces |
| `SLICE_AXIS` | `data` | `train` on two slices: `data` keeps a copy of the model on each slice, and `fsdp` keeps the trainer's own mesh |
| `RESTARTS` | `0` | Restarts after a failure. Without checkpoints, a restart starts over |

With `SLICE_AXIS=fsdp`, every parameter is sharded over all 16 chips, so the
parameter gathers and gradient reductions of each step cross the data center
network (DCN) between the slices, which is much slower than the interconnect
within a slice (ICI). To see the cost, compare the time from
`Finished training step 19` to `[199] train_accuracy` with the default.

## Runtimes

McJAX, or multi controller JAX, runs one Python process per TPU host, and
`jax.distributed.initialize()` joins them. Under Pathways, your one process
sends its programs to the Pathways proxy. The resource manager compiles and
schedules them, and a Pathways worker on each TPU host runs them. In a batch
job, your container runs in the head pod with the proxy and resource manager.

On Pathways, `pathwaysutils.initialize()` in `pw/init.py` sets up the Pathways
profiler, registers the `proxy` backend for JAX before 0.12, and turns off
JAX's own compilation cache, because Pathways caches compiled programs in your
bucket. From JAX 0.12, the backend is built in, so `JAX_PLATFORMS=proxy` and
`JAX_BACKEND_TARGET` are enough to reach Pathways, and the sample keeps the
call for the profiler. With older JAX, a job that skips the call fails, as
[Troubleshooting](troubleshooting.md) shows.

In our runs, McJAX `hello` started about 35 seconds after submit, and McJAX
training reached step 0 after about 2 minutes. With the CPU node up, the
Pathways trainer started after about 15 seconds and reached step 0 after about
1.5 minutes. Steps 0 and 1 each compiled in 30 to 50 seconds, on both
runtimes. On Pathways, the compiled programs go to `$BUCKET/pathways`, the
Pathways compilation cache.

## The packed data

The example's input pipeline tokenizes and packs lm1b on the fly, in Grain
worker processes. Under McJAX, each TPU host runs its share. Under Pathways,
your one process runs all of it on the head node, where each step took about
five times as long as on McJAX in our runs.

Setup runs the example's pipeline once instead, through `pw/packed.py`, and
saves 51,200 rows of 1,024 tokens, enough for 200 steps on two slices. On one
slice, both runtimes read the same 128 rows per step, in the same order, and
each McJAX process loads half of them. Configs other than `gemma3_270m` use
the example's own pipeline.

At scale, the [porting guide](https://docs.cloud.google.com/ai-hypercomputer/docs/workloads/pathways-on-cloud/porting-jax-workloads#data-loading)
recommends running the input pipeline next to the TPUs with colocated Python.
To measure the example's pipeline on the head node:

```shell
./scripts/run.sh pathways train --packed= --data_workers=-1
```

## The profile

`PROFILE=1` writes to `$BUCKET/profiles/<job>`, since the Pathways profiler
takes only `gs://` paths. Without `pathwaysutils.initialize()`, the profile
holds only your process. XProf serves it on http://localhost:8791 and listens
on every network interface, so stop it with Ctrl+C when you're done. If you
run the sample on a Compute Engine VM, open the page through an SSH tunnel:
`gcloud compute ssh VM --zone ZONE -- -L 8791:localhost:8791`.

In the Trace Viewer, select every host: your process is `<head node>`, the
proxy `client.<head node>`, the resource manager `server-<head node>`, and each
traced TPU host a `server-<TPU node>` entry. Each train step is one block in a
chip's XLA Modules row, and our Pathways profile held exactly the 20 traced
steps.

Until step 20, the trainer logs the loss at every step, so the chips sit idle
between steps while Python waits for the loss: about 25 ms on Pathways, longer
than on McJAX, because the loss travels to the head node. From step 20, the
steps run back to back on both runtimes, with gaps of about 0.1 ms on Pathways.
Profile runs are slower, so compare speed on runs without `PROFILE=1`.

## The sample's code

These modules in `pw/` change the example's behavior at runtime, without
editing it. Only `pw/init.py` is needed to move from McJAX to Pathways.
Without `pw/observe.py`, the trainer's own profile fails on Pathways and logs
the error, and training goes on. Without `pw/packed.py`, training on Pathways
is slower.

| File | What it does | Why |
| --- | --- | --- |
| `pw/init.py` | Picks Pathways or McJAX | The runtime choice, the same for any JAX program |
| `pw/multislice.py` | Extends `jax.make_mesh` to several slices, and adds the `data` axis | `jax.make_mesh` doesn't build meshes that span slices |
| `pw/packed.py` | Serves the training batches from the packed rows | The example's input pipeline is slow on the head node |
| `pw/observe.py` | Points the trainer's profiler at `gs://` | The Pathways profiler accepts only `gs://` paths |
| `pw/patches.py` | Fixes two bugs in the example's sampler | The text sampling at the last step fails under the trainer's mesh |

`./scripts/test.sh` runs the unit tests in `tests/` on 8 CPU devices, with no
cluster and no `.env`, and passes its arguments to pytest.

## Costs

Until cleanup, you pay for the two Spot TPU v5e slices, whether jobs run or
not, and for the GKE cluster fee, two `n2-standard-8` system nodes, the boot
disks of the nodes (200 GB on each system node, 100 GB on each TPU host), and
a Cloud NAT gateway with two static IPs. Each Pathways job, `connect.sh`
included, keeps an `n4-standard-64` node up until a few minutes after it ends,
so check for [running jobs](#commands-and-jobs) before you step away.

In our runs, setup's Cloud Build runs took about 5 minutes on 8 vCPUs for the
image, and about 25 minutes on 32 vCPUs for the data. Artifact Registry keeps
the images until cleanup. Your bucket keeps the data, the compilation cache,
your profiles and the build logs, and Cloud Storage bills deleted objects for
7 days under its default soft delete policy. The blueprint pauses GKE node
upgrades for the life of the cluster, so delete it when you're done. See
[Cloud TPU pricing](https://cloud.google.com/tpu/pricing),
[GKE pricing](https://cloud.google.com/kubernetes-engine/pricing),
[VM pricing](https://cloud.google.com/compute/vm-instance-pricing) and
[disk pricing](https://cloud.google.com/compute/disks-image-pricing).

## Versions

`PATHWAYS_TAG` picks the Pathways images and the sample's jax version, so the
client matches the server. The images come from
`us-docker.pkg.dev/cloud-tpu-v2-images/cloud-pathways`, tagged by jax version.
The image installs the exact packages in `requirements.lock`, checked
against their hashes. After you change the tag, run `./scripts/lock.sh`, which
resolves the lock again in Cloud Build with `cloudbuild/lock.yaml`, then
`./scripts/setup.sh`, which builds the new image. `lock.sh` needs the bucket
and the build account that setup creates. In a new project, run setup first:
it stops before the image and asks for `lock.sh`.

`FLAX_COMMIT`, in `scripts/common.sh`, pins both the Flax library and the
Gemma example, which `scripts/fetch_model.sh` downloads into `model/`. uv
can't check the hashes of a git checkout, so the image installs Flax from that
commit, outside the lock. The default `.venv` of `connect.sh` and `test.sh`
reinstalls itself when the tag, `FLAX_COMMIT` or `requirements.txt` changes.
We tested the sample with these versions:

| Component | Version |
| --- | --- |
| Pathways images | `jax-0.12.0.1` |
| jax | 0.12.0.1 |
| Flax library and Gemma example | Commit `4c4412413a50ee1edf60922433899f84f636eba5` |
| `pathwaysutils` | 0.1.14 |
| Cluster Toolkit (gcluster) | v1.107.0 |
| Terraform | 1.14.8 and 1.17.0. gcluster warns that it recommends 1.12.2 |
| GKE | 1.35, REGULAR channel |
| Python | 3.12 |
| Your machine | Linux x86_64: a workstation, and a Debian 12 VM |
