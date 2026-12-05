# Phase 1: Setup

## What you will learn

What the sample needs in Google Cloud, what `setup.sh` creates, and from what
moment it bills.

## Safety

- `./scripts/check.sh` creates nothing. It needs `.env` first.
- Don't ask to run `./scripts/setup.sh` until `.env` holds confirmed values
  and `./scripts/check.sh` ends without a `FIX` line. Then show the command
  and the list under "What setup creates", and run it only after an explicit
  yes to that command. A general "go ahead" is not a yes.
- Ask before you write any value into `.env`. Never print tokens or the
  output of `gcloud auth print-access-token`.

## Step 1: Prerequisites

From `README.md`, section Before you start. Confirm each item with the
developer:

- A Google Cloud project with billing, ideally a new one. Roles: Owner, or
  Editor plus Project IAM Admin, Service Account Admin, Kubernetes Engine
  Admin and Artifact Registry Administrator.
- Quota in the region: 16 TPU v5e chips (Spot quota is named Preemptible TPU
  v5 Lite PodSlice chips), 16 N2 CPUs, 64 N4 CPUs, and 80 CPUs in an all
  regions CPU quota if the project has one. The preflight can't read the N4
  quota. The developer checks it on the Cloud console's Quotas page, named
  CPUs per VM family, with the dimension `vm_family` N4.
- A Linux machine with bash 4.4 or newer. On macOS, a Linux VM.
- Tools: `gcloud` with `kubectl` and `gke-gcloud-auth-plugin`, Terraform,
  `uv`, `git`, `curl`, `unzip` and `dig` (`dnsutils` on Debian and Ubuntu).
  Docker itself isn't needed.
- Sign in, with the same account for the first two. Replace `us-south1` with
  the region if it changes. These commands open a browser and use the
  developer's own account, so ask the developer to run them in their own
  terminal:

```shell
gcloud auth login
gcloud auth application-default login
gcloud auth configure-docker gcr.io,us-south1-docker.pkg.dev
```

## Step 2: Settings

The developer copies the template, then sets `PROJECT` and a new bucket name,
`BUCKET`, in `.env`:

```shell
cp .env.example .env
```

Explain from `.env.example` and `docs/how-it-works.md`, section Settings:

- Each line is a bare `KEY=VALUE`, with no quotes, no spaces and no comment
  after the value.
- `BUCKET` must be a new bucket that only this sample uses, as `gs://NAME`.
  The sample gives its service accounts admin access to it. Bucket names are
  global, so suggest the project ID in the name.
- `ZONE` must be set before the first deploy, and must be a zone of `REGION`.
  The defaults are `us-south1` and `us-south1-a`. A changed `REGION` needs a
  matching `ZONE` (`docs/troubleshooting.md`, row
  `ZONE must be a zone of REGION`).

Offer to write `PROJECT` and `BUCKET` for the developer. Write them only after
they confirm the exact values.

## Step 3: Preflight

Concept: the preflight checks tools, sign in, permissions, the bucket and
your public IP, then quota and zone. It reads the public IP because
Terraform reaches the cluster's API server through an endpoint that accepts
one address range, `AUTHORIZED_CIDR` or that IP as IP/32
(`docs/how-it-works.md`, section Access). It changes nothing.

```shell
./scripts/check.sh
```

What to expect: one line per check under headings such as `Tools`,
`Sign in` and `Bucket`, each marked `ok`, `FIX` or `note`. It ends with
`check.sh: all set.` or with a count of items to fix (source:
`scripts/check.sh`).

- In a new project, the Compute Engine API is off. The quota and zone section
  then prints one `note` that they weren't checked, and stops there. That is
  expected: setup turns the API on and checks quota and zone before anything
  bills.
- Once the API is on, a `note` says that the N4 CPUs quota isn't checked,
  until a head node exists.
- Either way, remind the developer to check the N4 quota by hand.

Check the real output: list each `FIX` line to the developer with its hint,
and match it to `docs/troubleshooting.md`, Setup table. Fix every `FIX` and
run `check.sh` again before you ask about setup.

## Step 4: Setup

Before you ask for consent, tell the developer what `setup.sh` creates, from
`docs/how-it-works.md`, section What setup creates:

1. Runs the first part of the preflight, turns on the APIs, then runs the
   quota and zone checks. It stops on a `FIX`.
2. An Artifact Registry repository and the bucket, labeled `pathways-sample`.
3. A build service account, `CLUSTER-build`, and the image, built in Cloud
   Build (about 5 minutes).
4. The data: lm1b, the vocabulary and the packed rows, written to the bucket
   by a Cloud Build run (about 25 minutes).
5. The cluster, last (about 20 minutes): a VPC network with Cloud NAT, GKE
   with Kueue and JobSet, two `n2-standard-8` system nodes, the CPU node pool
   `cpu-np` for Pathways heads, two node service accounts, and two Spot TPU
   v5e node pools, one per slice. Kueue queues each job until its TPU quota
   is free. JobSet runs the job's pods as one unit.
6. Node grants on the bucket and the repository, and `.kube/config`.

What bills, from `docs/how-it-works.md`, section Costs:

- From cluster creation to cleanup: the two Spot TPU slices, whether jobs run
  or not, the GKE cluster fee, the two system nodes, the boot disks of the
  nodes, and a Cloud NAT gateway with two static IPs.
- The Cloud Build runs, while they run.
- Artifact Registry keeps the images until cleanup.
- The bucket keeps the data, the compilation cache, profiles and build logs
  after cleanup too. Cloud Storage bills deleted objects for 7 days under its
  default soft delete policy.
- Later, each Pathways job brings up an `n4-standard-64` head node, which
  bills until a few minutes after the job ends.

The docs give no prices: point to the pricing pages listed in that section.

Then ask: "Run `./scripts/setup.sh` now? It takes about 50 minutes and starts
the billing above." Run it only after a yes.

```shell
./scripts/setup.sh                        # About 50 minutes
```

Setup takes longer than most shell tools wait. Follow the long commands
gotcha in `SKILL.md`: by default, the developer runs it in their own
terminal. Setup prints each cloud command it runs, so the developer can reuse
them. It skips what exists, so a rerun after a failure is safe, but it still
needs a new yes.

## Expected output

The data step's last lines, from `README.md`, section Set up:

```
data | packed 51200 rows of 1024 tokens in 17.8 min -> gs://.../packed/lm1b-1024.npz
data | copied 11 files in 0.1 min -> gs://.../tfds/lm1b/1.1.0
```

At the end, setup prints `Setup is done:` with a summary line per step and
`Next: ./scripts/run.sh mcjax hello` (source: `scripts/setup.sh`).

## Check the real output

- The two `data |` lines show 51200 packed rows and 11 copied files. The
  minutes can differ.
- `Setup is done:` without `except for a node pool`. If it says
  `Setup is done, except for a node pool`, a TPU pool is in ERROR, most often
  a Spot stockout. Jobs on one slice can run if one pool is RUNNING. The
  running slice bills in the meantime.

## If it fails

- Any preflight `FIX`: `docs/troubleshooting.md`, Setup table, the row that
  starts with the same words.
- `Setup is done, except for a node pool`: Setup table, row
  `Setup is done, except for a node pool`. Explain the options and ask before
  any rerun of setup.
- `The deploy failed: its error is above.`: Setup table, row of the same
  name. Read the Terraform error above it first.
- `requirements.lock pins another jax version than PATHWAYS_TAG`: Setup table.
  The fix runs `./scripts/lock.sh`, a Cloud Build run that bills, then
  setup. Ask for each one separately.

## Check questions

1. From what moment do the TPU slices bill, and what stops it? Expected: from
   cluster creation, whether jobs run or not, until `./scripts/cleanup.sh`.
2. Why must every script run from this folder? Expected: `.deploy/` holds the
   cluster's Terraform state, which cleanup needs.

## Recap

The cluster is ready. Nothing yet differs between McJAX and Pathways: both
use the same image, the same data and the same slices.
