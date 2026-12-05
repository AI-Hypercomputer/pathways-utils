# Phase 7: Cleanup

## What you will learn

What cleanup deletes, what it keeps, and how to confirm that the billing
stopped.

## Safety

`./scripts/cleanup.sh` deletes the cluster and what setup created around it.
Show the command and the list below, and run it only after an explicit yes.
Run it from the folder where setup ran, because the cluster's Terraform state
is in `.deploy/`. Never delete the bucket without a separate, explicit yes.

## Before cleanup

If `.kube/config` exists, check for running jobs, which cleanup deletes with
the cluster:

```shell
KUBECONFIG=.kube/config kubectl get jobsets
```

If a `connect.sh` still runs, ask the developer to stop it with Ctrl+C first.
If `.kube/config` is missing but `.deploy/` exists, setup stopped after the
deploy began, and a cluster may exist and bill. Cleanup still applies: run it
from this folder.

## What cleanup deletes and keeps

From `README.md`, section Clean up:

- Removes the sample's service accounts from the bucket's IAM policy.
- Deletes the cluster, its network and its service accounts, in about 10
  minutes. This stops the TPU billing.
- Deletes the build service account and `.kube/config`.
- Deletes the image repository if setup created it for this cluster. In a
  repository that setup didn't create, it deletes only the sample's images.
- Keeps the bucket, with the data, the Pathways compilation cache and the
  profiles, and prints the command that deletes it.

The bucket keeps billing for storage. Cloud Storage also bills deleted
objects for 7 days under its default soft delete policy
(`docs/how-it-works.md`, section Costs). Tell the developer, and let them
decide about the bucket.

## Run

Ask: "Run `./scripts/cleanup.sh` now? It takes about 10 minutes, deletes the
cluster, its network and service accounts, and keeps the bucket." After a
yes:

```shell
./scripts/cleanup.sh                      # Keeps the bucket
```

Cleanup can take longer than your shell tool waits. Follow the long commands
gotcha in `SKILL.md`: by default, the developer runs it in their own
terminal. If it stops halfway, run it again after a new yes: it skips what is
gone.

## Check the real output

- Cleanup prints each command it runs. Steps that find nothing say
  `Skipped ...: not found.` (source: `scripts/cleanup.sh`).
- If a step fails, cleanup goes on with the others and exits 1. The end of
  the output then says `cleanup.sh: some steps failed, see above.`
- The bucket deletion command at the end is printed, not run. Run it only if
  the developer asks for it in so many words.

## If it fails

- `cleanup.sh: some steps failed, see above.`: `docs/troubleshooting.md`,
  Cleanup table, first row. Fix the cause shown above it, then ask before
  a rerun. Cleanup skips what is gone.
- The message that the cluster exists but its Terraform state isn't here:
  Cleanup table, row that starts with `The cluster ... exists`. Run cleanup
  in the folder where setup ran.
- `Kept ... and its images`: Cleanup table, row that starts with the same
  words.
- If cleanup keeps failing, the manual deletion steps at the end of
  `docs/troubleshooting.md` stop the TPU billing. Walk through them with the
  developer, one command and one yes at a time.

## Check questions

1. What keeps billing after cleanup succeeds? Expected: the bucket's storage,
   and deleted objects for 7 days under the default soft delete policy.
2. Why must cleanup run in the same folder as setup? Expected: it deletes the
   cluster with Terraform, whose state is in `.deploy/`.

## Recap of the whole sample

McJAX ran one process per TPU host. Pathways ran one process on a CPU head
node for every chip, then for two slices, then from the developer's machine.
The trainer's code didn't change. Only `pw/init.py` picks the runtime.
