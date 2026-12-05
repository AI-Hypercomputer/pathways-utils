# Pathways getting started: one JAX trainer, two runtimes

This sample runs one JAX trainer on Cloud TPU, without editing its code. The
cluster has two TPU slices, each 8 TPU v5e chips on 2 VMs called hosts. The
trainer runs first on McJAX, JAX's default runtime, where each host runs its
own copy of your program. Then it runs on Pathways, where one Python process on
a CPU machine, the head node, drives every chip. Last, you move the Pathways
run to both slices, and drive the TPUs from your own machine.

The trainer is the [Flax Gemma example](https://github.com/google/flax/tree/4c4412413a50ee1edf60922433899f84f636eba5/examples/gemma),
downloaded at a pinned commit. It trains from scratch on
[lm1b](https://www.tensorflow.org/datasets/catalog/lm1b), with no Gemma
weights. [`pw/init.py`](pw/init.py) picks the runtime. Simplified, it reads:

```python
# Pathways jobs set JAX_PLATFORMS=proxy and JAX_BACKEND_TARGET. There, this
# call sets up the Pathways profiler. Elsewhere, it does nothing.
pathwaysutils.initialize()
if not pathwaysutils.is_pathways_backend_used():
  jax.distributed.initialize()  # McJAX: join the other TPU hosts.
```

## Before you start

- A Google Cloud project with billing, ideally a new one for this sample. Your
  account needs Owner, or Editor plus Project IAM Admin, Service Account Admin,
  Kubernetes Engine Admin and Artifact Registry Administrator.
- Quota in your region for 16 TPU v5e chips, 16 N2 CPUs for the system nodes
  and 64 N4 CPUs for the Pathways head node. If your project has an all
  regions CPU quota, it needs 80 CPUs there. The preflight can't read the N4
  quota, so setup doesn't stop when it's short. Check it on the Cloud
  console's [Quotas page](https://console.cloud.google.com/iam-admin/quotas),
  where it's named CPUs per VM family, with the dimension `vm_family` N4. The
  TPUs use Spot capacity by default, which costs less, but a zone can run out
  of it. Spot TPU v5e quota is named Preemptible TPU v5 Lite PodSlice chips.
  The defaults use `us-south1-a`.
- A Linux machine with bash 4.4 or newer. On macOS, use a Linux VM: the
  scripts download gcluster for Linux only. Install these tools:
  [`gcloud`](https://cloud.google.com/sdk/docs/install) with
  [`kubectl` and `gke-gcloud-auth-plugin`](https://cloud.google.com/kubernetes-engine/docs/how-to/cluster-access-for-kubectl#install_kubectl),
  [Terraform](https://developer.hashicorp.com/terraform/install),
  [`uv`](https://docs.astral.sh/uv/getting-started/installation/), `git`,
  `curl`, `unzip` and `dig` (`dnsutils` on Debian and Ubuntu). Sign in with
  `gcloud auth login` and `gcloud auth application-default login`, with the
  same account. Then run
  `gcloud auth configure-docker gcr.io,us-south1-docker.pkg.dev`, with your
  region in place of `us-south1`. Docker itself isn't needed.
- Cost: the two Spot TPU v5e slices bill from cluster creation to cleanup,
  whether jobs run or not. [Costs](docs/how-it-works.md#costs) lists the rest.

## Quickstart

Clone [`pathways-utils`](https://github.com/AI-Hypercomputer/pathways-utils),
open its `examples/getting_started` folder, and run these commands in order.
After the first one, set `PROJECT` and a new bucket name, `BUCKET`, in `.env`.
Each script prints the cloud commands that do the work, so you can reuse them
in your own project.

```shell
cp .env.example .env
./scripts/setup.sh                        # About 50 minutes
./scripts/run.sh mcjax hello
./scripts/run.sh pathways hello
./scripts/run.sh mcjax train
./scripts/run.sh pathways train
SLICES=2 ./scripts/run.sh pathways train
./scripts/connect.sh                      # Runs until Ctrl+C
./scripts/cleanup.sh                      # Keeps the bucket
```

## Set up

`./scripts/setup.sh` runs once. Its preflight, `./scripts/check.sh`, prints
what to fix before anything bills. Then setup builds the image (about 5
minutes) and the data (about 25), and creates the cluster last (about 20),
because TPU slices bill from the moment they exist. It skips what exists, so
rerun it after a failure. It keeps the cluster's Terraform state in `.deploy/`,
which cleanup needs, so run every script from this folder.
[What setup creates](docs/how-it-works.md#what-setup-creates) lists each step.

When a zone runs out of Spot capacity, a TPU pool can end in ERROR. Setup then
does the rest, and jobs on one slice can run until a rerun adds the other
slice.

The data step runs [`pw/data.py`](pw/data.py) on a Cloud Build machine. Its
last lines show the packed rows that training reads, and lm1b in your bucket:

```
data | packed 51200 rows of 1024 tokens in 17.8 min -> gs://.../packed/lm1b-1024.npz
data | copied 11 files in 0.1 min -> gs://.../tfds/lm1b/1.1.0
```

## Run

`./scripts/run.sh RUNTIME PROGRAM [ARGS...]` runs `hello`, `train` or `bench`
on `mcjax` or `pathways`, and passes `ARGS` to the Python program. It submits
the job with `gcluster`, the Cluster Toolkit CLI, which the scripts download.
It waits for your program to start, with a status line every minute, then
streams the program's output and exits with its exit code. Ctrl+C stops
watching, not the job, and prints the cancel command.
[run.sh settings](docs/how-it-works.md#runsh-settings) lists the environment
variables that change the job, such as `SLICES` and `PROFILE`.

### Hello

`./scripts/run.sh mcjax hello` and `./scripts/run.sh pathways hello` run
[`pw/hello.py`](pw/hello.py), which logs what its process sees and sums an
array with one row on each chip. McJAX runs one process per host, and `run.sh`
shows process 0, which addresses its own host's 4 chips. Pathways runs one
process for all 8 chips, on the head node:

```
runtime | mcjax: process 0 of 2 sees 8 devices, 4 of them local
hello | mcjax: sum over 8 devices = 8192 (expected 8192)
runtime | pathways: process 0 of 1 sees 8 devices, 8 of them local
hello | pathways: sum over 8 devices = 8192 (expected 8192)
```

The code is the same. `gcluster job submit --pathways` adds a head pod, sets
`JAX_PLATFORMS=proxy` and `JAX_BACKEND_TARGET` in your container, and runs a
Pathways worker on each host. Next to your container, the head pod runs the
Pathways proxy, which takes your program's work, and the resource manager,
which compiles and schedules it on the workers. The first Pathways job starts
later, because the CPU node pool scales up from zero for its head: in our
runs, 1 to 2 minutes after submit, against about 35 seconds for McJAX. After
your program returns, the job logs `IFRT proxy server disconnected` and a
stack trace: both are harmless.

### Train

`./scripts/run.sh mcjax train` and `./scripts/run.sh pathways train` run the
example's trainer through [`pw/main.py`](pw/main.py). It trains the
`gemma3_270m` config, 123M parameters with lm1b's vocabulary, for 200 steps of
128 rows of 1,024 tokens. The example's input pipeline is slow on the head
node, so setup packed the rows in advance, and both runtimes read the same
rows ([why](docs/how-it-works.md#the-packed-data)):

```
Finished training step 0. Batch size: 128, Loss: 11.05695, LR: 0.00000
...
[199] train_accuracy=0.18612897396087646, train_loss=6.425919532775879
```

Steps 0 and 1 compile for 30 to 50 seconds each, so the log pauses there. In
our runs, a train job took 4 to 5 minutes from submit to exit, the training
losses were nearly the same under both runtimes (6.426 on McJAX and 6.424 on
Pathways at step 199), and each train step took about 160 ms on the TPUs.

`PROFILE=1 ./scripts/run.sh pathways train` also traces steps 10 to 29, and
prints the commands that download the profile and open it in
[XProf](https://github.com/openxla/xprof). One Pathways profile holds your
process, the Pathways proxy, the resource manager and the TPU hosts it traces,
2 by default. A McJAX process profiles only its own host.
[The profile](docs/how-it-works.md#the-profile) shows what to look for.

### Two slices

`SLICES=2 ./scripts/run.sh pathways train` runs the trainer on both slices,
still as one process, which now addresses 16 chips. It needs both TPU node
pools RUNNING: if setup reported a pool in ERROR, run `./scripts/setup.sh`
again first. `jax.make_mesh` doesn't build meshes that span slices, so
[`pw/multislice.py`](pw/multislice.py) builds the trainer's mesh, with a
`data` axis across the slices:

```
runtime | pathways: process 0 of 1 sees 16 devices, 16 of them local
...
mesh | 2 slices: {'data': 2, 'fsdp': 8, 'tensor': 1} split as [1, 8, 1] within each slice x [2, 1, 1] across slices
...
Finished training step 0. Batch size: 256, Loss: 11.05806, LR: 0.00000
```

Each slice keeps a copy of the model, sharded over its own 8 chips, so mostly
gradients cross the data center network between the slices. Each chip still
takes 16 rows per step, so a step now trains on 256 rows, and the losses
differ from the run on one slice. `SLICES=2 ./scripts/run.sh mcjax train` runs
the same job as four processes, two per slice, and reached nearly the same
losses in our runs.

## Connect from your machine

`./scripts/connect.sh` starts a Pathways head with no program of its own.
While the head starts, it creates `.venv` with the image's jax version, on
first use and after a change of `PATHWAYS_TAG`. When the head is ready, it
prints the commands for a second terminal, and forwards the head's port to
`localhost:29000`:

```shell
JAX_PLATFORMS=proxy JAX_BACKEND_TARGET=grpc://127.0.0.1:29000 .venv/bin/python -m pw.hello
JAX_PLATFORMS=proxy JAX_BACKEND_TARGET=grpc://127.0.0.1:29000 .venv/bin/python -m pw.bench
```

`pw.hello` logs the same 8 devices and `process 0 of 1` as the batch job. In a
notebook, use a kernel with the jax version of `.venv`, and set the same two
environment variables before you import JAX. Until you press Ctrl+C in the
first terminal, or close it, the head's `n4-standard-64` node bills and its
job holds a TPU slice. Then the script stops the forward and cancels the job.

Only your Python process moves: the Pathways head and workers stay in the
cluster. Each call that waits for a result is then a round trip. `pw.bench`
times a small call two ways: when each call waits for its result
(`sync_ms_per_call`), and when only the last one does (`async_ms_per_call`).
From a VM in the cluster's region, it logged:

```
bench | runtime=pathways | target=one_device | devices=1 | calls=200 | sync_ms_per_call=6.640 | async_ms_per_call=0.311
```

From a workstation in another region, a call that waits took about 25 ms, and
on the head node, with `./scripts/run.sh pathways bench`, about 2 ms. So let
JAX send work ahead, and read values back only when you need them.

## Clean up

`./scripts/cleanup.sh` removes the sample's service accounts from the bucket's
IAM policy, then deletes the cluster, its network and its service accounts, in
about 10 minutes. Then it deletes the build service account and `.kube/config`.
It deletes the image repository if setup created it for this cluster. In a
repository that setup didn't create, it deletes only the sample's images. Run
it where you ran setup: the cluster's Terraform state is in `.deploy/`.

Cleanup keeps your bucket, with the data, the Pathways compilation cache and
your profiles, and prints the command that deletes it. If a step fails,
cleanup goes on with the others and exits 1: fix the cause, then run it again.
Pathways leaves nothing else behind: its head and workers ran as pods on the
cluster.

## What's in this folder

```
├── .env.example   Your settings, copied to .env
├── scripts/       Setup, run, connect, cleanup, the preflight and helpers
├── pw/            The sample's Python code
├── tests/         Unit tests, on CPU devices
├── cluster.yaml   The cluster: GKE, two TPU v5e slices, a CPU node pool
├── Dockerfile     One image for both runtimes
├── cloudbuild/    The image, data and lock builds, which run in Cloud Build
├── docs/          How it works, and troubleshooting
├── AGENTS.md      Instructions for AI coding agents in this folder
└── .agents/       A skill that walks you through the sample with your agent
```

## Learn more

- [How it works](docs/how-it-works.md)
- [Troubleshooting](docs/troubleshooting.md)
- [Learn with a coding agent](.agents/README.md)
- [Pathways on Google Cloud](https://docs.cloud.google.com/ai-hypercomputer/docs/workloads/pathways-on-cloud/pathways-intro)
- [Porting JAX workloads to Pathways](https://docs.cloud.google.com/ai-hypercomputer/docs/workloads/pathways-on-cloud/porting-jax-workloads)
