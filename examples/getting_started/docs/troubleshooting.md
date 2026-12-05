# Troubleshooting

Find what you see in the first column. The preflight, `./scripts/check.sh`,
catches most setup problems before anything bills: fix what it prints, then
run setup again.

## Setup

| You see | Why | Do this |
| --- | --- | --- |
| `The scripts need bash 4.4 or newer`, or `gcluster has no bundle for ...` | The scripts run on Linux with bash 4.4 or newer. macOS ships bash 3.2, and the scripts download gcluster for Linux only | Run the sample from a Linux machine or VM |
| `ZONE must be a zone of REGION` | `ZONE` isn't in `REGION`, for example when `.env` sets `REGION` but not `ZONE`, which keeps its default | Set both `REGION` and `ZONE` in `.env` |
| `it exists without the label pathways-sample`, under `Bucket` | `BUCKET` names a bucket that setup didn't create | Use a new bucket name, or label a bucket that only this sample uses, with the command that the preflight prints |
| `your public IP can't be found: dig is missing, or it failed` | With `AUTHORIZED_CIDR` unset, setup and cleanup find your public IP with `dig` | Install `dig` (`dnsutils` on Debian and Ubuntu), or set `AUTHORIZED_CIDR` in `.env` |
| The preflight says `your account lacks: ...` | Your roles don't cover what setup creates | Ask a project owner for Owner, or for Editor with Project IAM Admin, Service Account Admin, Kubernetes Engine Admin and Artifact Registry Administrator |
| The preflight says `the account of your application default credentials lacks: ...` | Terraform runs as the account of your application default credentials, which can differ from your `gcloud` account | Run `gcloud auth application-default login` again, with an account that has the roles |
| A `FIX` on a quota line, such as `PREEMPTIBLE_TPU_LITE_PODSLICE_V5 quota: ... free, the two slices need 16 TPU v5e chips`, or the same for `N2_CPUS` or `CPUS_ALL_REGIONS` | Your project lacks quota for what setup creates next. On a rerun, the preflight counts only what's missing, such as 8 chips for a slice in ERROR | Request more with the link that the line prints, then run `./scripts/setup.sh` again |
| `N4 CPUs quota not checked` | N4 machines count against the quota CPUs per VM family, which the Compute Engine API doesn't list | On the Cloud console's [Quotas page](https://console.cloud.google.com/iam-admin/quotas), find CPUs per VM family with `vm_family` N4 and your region. If fewer than 64 are free, request more |
| `Pick a zone that offers ct5lp-hightpu-4t and n4-standard-64.`, or `Invalid machine type "n4-standard-64" in zone ...` | `ZONE` lacks TPU v5e or N4 machines | Set `ZONE` to a zone of `REGION` that offers both, which the command below lists. If the cluster exists, run `./scripts/cleanup.sh` before you change `ZONE`, then `./scripts/setup.sh` |
| `requirements.lock pins another jax version than PATHWAYS_TAG` | `PATHWAYS_TAG` changed | `./scripts/lock.sh`, then `./scripts/setup.sh` |
| `The number of members in the policy (1,501) is larger than the maximum allowed size 1,500` | The project's IAM policy is full, so setup can't give the two node service accounts their project role | Use a new project |
| `The deploy failed: its error is above.` | Terraform failed for a reason other than a node pool that didn't start. Its error, above the message, names the cause | Fix it, with this table's rows for quota, the zone, the IAM policy or a timeout, then run `./scripts/setup.sh` again: it deploys again |
| `Setup is done, except for a node pool`, with a TPU pool in `ERROR` | A slice couldn't start. Read the reason with the command below: `GCE_STOCKOUT` means the zone had no Spot capacity for that slice at that moment, and a quota error means you need more TPU quota | If one TPU pool is RUNNING, jobs on one slice can run now, but `SLICES=2` needs both. Run `./scripts/setup.sh` again later: it updates the cluster for several minutes, then recreates the pool in ERROR. The running slice bills in the meantime, so run `./scripts/cleanup.sh` if you won't use it soon. With `SPOT=false` in `.env`, a rerun recreates both TPU pools, the running one included, with on demand capacity, which needs TPU v5 Lite PodSlice chips quota and costs more |
| While setup runs again, `gcluster` or `kubectl` can't connect to the cluster | Setup's update of the cluster keeps the API server unreachable for about 10 minutes | Wait for setup to finish. It took 12 minutes in our run |
| Setup or cleanup times out connecting to the cluster | Terraform reaches the API server's IP endpoint from one address range only, and your network sends traffic from several public IPs | Set `AUTHORIZED_CIDR` to your network's range in `.env`, and run the script again. It sets the endpoint's list to that range before Terraform runs |

List the zones that offer both machine types:

```shell
gcloud compute machine-types list --project PROJECT \
  --filter="name=(ct5lp-hightpu-4t n4-standard-64)" --format="value(zone)" \
  | sort | uniq -d
```

Read why a node pool is in error, where `POOL` is its name:

```shell
gcloud container node-pools describe POOL --cluster CLUSTER --region REGION \
  --project PROJECT --format='yaml(status,conditions)'
```

## Jobs

| You see | Why | Do this |
| --- | --- | --- |
| `IFRT proxy server disconnected: CANCELLED` and a C++ stack trace at the end of a Pathways job | Pathways logs them after your program returns | Nothing: they're harmless, and `run.sh` exits with your program's exit code |
| `No image for this code yet` | The image tag carries a hash of the code, and nothing was built for this code | `./scripts/setup.sh` after every edit to the code: it builds the new image and skips the rest |
| `The data isn't ready, so training can't start. Missing: ...`, from `run.sh ... train` | Training reads the vocabulary, lm1b and, with the default config, the packed rows from your bucket. Setup's data step writes them, and it didn't finish | `./scripts/setup.sh`, which prepares the data and skips what exists. `hello` and `bench` don't need the data |
| `SLICES=2 needs both TPU node pools RUNNING`, or `SLICES=1 needs a TPU node pool RUNNING` | A TPU pool is in ERROR, most often after a Spot stockout | Run `./scripts/setup.sh` again. While one pool is RUNNING, jobs with `SLICES=1` can run |
| `Some required prerequisites are missing ... Docker Credentials` | `gcluster job submit` checks for credentials for `gcr.io` and your registry, even when the image exists | `gcloud auth configure-docker gcr.io,REGION-docker.pkg.dev` |
| `The job ... ended (Failed) before its program started` | The job's pods failed before your program ran | Read the reason in `KUBECONFIG=.kube/config kubectl get events`, then run the job again |
| `run.sh` keeps printing that the job is `waiting for Kueue to admit it` | Other jobs hold the slices it needs, often a forgotten `connect.sh` | List the jobs and cancel the ones you don't need, as [Commands and jobs](how-it-works.md#commands-and-jobs) shows |
| `run.sh` keeps printing `pod ... is Pending` with a scheduling message | No node can start for the pod. For a Pathways head, the cause can be a short N4 or all regions CPU quota, which Kueue doesn't check. A TPU pool that isn't RUNNING also blocks TPU pods | Read the reason in `KUBECONFIG=.kube/config kubectl get events`. A head node needs 64 N4 CPUs: check CPUs per VM family, with `vm_family` N4, on the Cloud console's Quotas page. For a TPU pool in ERROR, run `./scripts/setup.sh` again |
| A Pathways job keeps waiting, and `KUBECONFIG=.kube/config kubectl get events` shows `GCE out of resources` or `Exceeded the PodsReady timeout` | The zone has no `n4-standard-64` capacity for the head's node right now, and Kueue requeues a job that waits 30 minutes | Wait: the job starts when a node is free. A running `connect.sh` holds a node, so stop it if you don't need it. For the next cluster, pick a zone with more N4 capacity |
| A Pathways job stops logging and doesn't end, and `KUBECONFIG=.kube/config kubectl get pods` shows its workers in `CrashLoopBackOff` | A Spot preemption took its TPU workers | Press Ctrl+C, run the cancel command that `run.sh` prints, then run the job again |
| `403 ... gke-np-sa does not have storage.objects.get` | TPU pods reach Cloud Storage as the node pool's account | `./scripts/setup.sh`, which runs the node grants again |
| The resource manager's log, in the head pod's `pathways-rm` container, shows `Persistent compilation cache cannot initialize storage "gcs": PERMISSION_DENIED` | The node accounts can't use the bucket, so Pathways runs without its compilation cache | `./scripts/setup.sh`, which runs the node grants again |
| `RuntimeError: Unable to initialize backend 'proxy': Backend 'proxy' is not in the list of known backends` | JAX older than 0.12, without `pathwaysutils.initialize()` | Call it before any other JAX call, or use a `jax-0.12` image tag or newer. Don't take the error's hint to set `JAX_PLATFORMS=''`: the job then runs on the head node's CPU, and nothing fails |
| `Incompatible types for broadcasting: input type=bool[8@fsdp,34]` at the last step | The sampler bug that `pw/patches.py` fixes | Keep `patches.apply()` in `pw/main.py` |
| `Path must be a GCS path, got ...`, maybe inside `Could not start profiling: ...` | A profile to a local directory on Pathways: the Pathways profiler accepts only `gs://` paths | Use `PROFILE=1`, which writes to `$BUCKET/profiles` |
| `The cancel failed.`, from `connect.sh` | `connect.sh` couldn't cancel the job of its Pathways head | Check whether the job still exists, and cancel it, as [Commands and jobs](how-it-works.md#commands-and-jobs) shows. Its CPU node bills until the job is gone |
| `kubectl` or `gcluster` gets `HTTP 431`, or can't reach `*.gke.goog` | A proxy on your network blocks the API server's DNS endpoint | Use the IP endpoint: set its list to your IP with the command below, then run `KUBECONFIG=.kube/config gcloud container clusters get-credentials CLUSTER --region REGION --project PROJECT` |

Set the list of the API server's IP endpoint to your IP, as `CIDR`:

```shell
gcloud container clusters update CLUSTER --region REGION --project PROJECT \
  --enable-master-authorized-networks --master-authorized-networks CIDR
```

## Cleanup

| You see | Why | Do this |
| --- | --- | --- |
| `cleanup.sh: some steps failed, see above.`, after `Couldn't check ...`, `Couldn't delete ...` or `The destroy failed, so the cluster may still exist, and bill.` | A step failed for a reason other than a missing resource, such as a missing permission. Cleanup went on with the other steps | Fix the cause in the error above, then run `./scripts/cleanup.sh` again: it skips what is gone. If the destroy keeps failing, delete the cluster as below |
| `The cluster ... exists, but its Terraform state, .deploy/CLUSTER, isn't here` | Cleanup deletes the cluster with Terraform, whose state is in the folder where you ran setup | Run `cleanup.sh` in that folder. If the folder is gone, delete the cluster as below |
| `Kept ... and its images: setup.sh created it for the cluster ...` | Setup created `REPO` for another cluster, whose name its label holds. Two clusters can share the default `REPO`, or you changed `CLUSTER` since setup | If you changed `CLUSTER`, set it back and run `./scripts/cleanup.sh` again. Otherwise, the other cluster's cleanup deletes the repository |

If `cleanup.sh` still fails, delete the cluster yourself, which stops the TPU
billing:

```shell
gcloud container clusters delete CLUSTER --region REGION --project PROJECT
```

Then delete what the deployment created around it, all named after the
cluster: the router with its Cloud NAT, the two NAT IP addresses, the firewall
rules, the subnet, the network and the two node service accounts. These
commands list them, in the order to delete them. Delete each with the `delete`
command of the same group, such as
`gcloud compute routers delete NAME --region REGION --project PROJECT`:

```shell
gcloud compute routers list --project PROJECT --filter="name~^CLUSTER-"
gcloud compute addresses list --project PROJECT --filter="name~^CLUSTER-"
gcloud compute firewall-rules list --project PROJECT --filter="name~^CLUSTER-"
gcloud compute networks subnets list --project PROJECT --filter="name~^CLUSTER-"
gcloud compute networks list --project PROJECT --filter="name~^CLUSTER-"
gcloud iam service-accounts list --project PROJECT --filter="email~^CLUSTER-gke"
```

Delete `.deploy/CLUSTER`, whose Terraform state no longer matches. Last, run
`./scripts/cleanup.sh` again: it deletes the build service account and the
images.
