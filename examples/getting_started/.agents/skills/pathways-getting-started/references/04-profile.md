# Phase 4: Profile a Pathways run

## What you will learn

How one Pathways profile covers the whole job, and how to read it in XProf.

## Safety

`PROFILE=1 ./scripts/run.sh pathways train` is a Pathways train job: one slice
that already bills, plus an `n4-standard-64` head node until a few minutes
after it ends. It also writes the profile to your bucket. Ask for a yes
first. Downloading the profile reads from the bucket. Ask before that too.

## Concept: one profile for the job

`PROFILE=1` traces steps 10 to 29 and writes to `$BUCKET/profiles/<job>`,
because the Pathways profiler takes only `gs://` paths. One Pathways profile
holds your process, the Pathways proxy, the resource manager and the TPU
hosts it traces, 2 by default (`TRACE_HOSTS`). A McJAX process profiles only
its own host. Sources: `README.md`, section Train, and
`docs/how-it-works.md`, sections The profile and run.sh settings.

## Run

Ask: "Run `PROFILE=1 ./scripts/run.sh pathways train`? It is a Pathways train
job on one slice that already bills, plus an `n4-standard-64` head node. A
train job takes 4 to 5 minutes, and profile runs are slower." Make sure no
other Pathways job, such as `connect.sh`, is running. After a yes:

```shell
PROFILE=1 ./scripts/run.sh pathways train
```

`PROFILE=1` needs 30 steps or more, which the default 200 steps cover.

## Expected output

The same training lines as the train phase. After the program exits with
code 0, `run.sh` prints two commands: one that copies the profile from the
bucket into `traces/`, and one that serves it with XProf on
http://localhost:8791 (source: `scripts/run.sh`). Use the commands that
`run.sh` printed, since they hold the job name. Show them to the developer
and ask before you run them.

## Open it in XProf

- XProf listens on every network interface. Tell the developer to stop it
  with Ctrl+C when they're done.
- XProf runs until stopped. Let the developer run it in their own terminal,
  or follow the long commands gotcha in `SKILL.md`.
- On a Compute Engine VM, open the page through an SSH tunnel:

```shell
gcloud compute ssh VM --zone ZONE -- -L 8791:localhost:8791
```

## Check the real output

Guide the developer through the Trace Viewer, from `docs/how-it-works.md`,
section The profile:

- Select every host. Your process is `<head node>`, the proxy
  `client.<head node>`, the resource manager `server-<head node>`, and each
  traced TPU host a `server-<TPU node>` entry.
- Each train step is one block in a chip's XLA Modules row. An XLA module is
  a program that `jax.jit` compiled, as in the hello phase. The docs' profile
  held exactly the 20 traced steps. Ask the developer to count them.
- Until step 20, the trainer logs the loss at every step, so the chips sit
  idle between steps while Python waits for the loss: about 25 ms on
  Pathways, because the loss travels to the head node. From step 20, the
  steps run back to back, with gaps of about 0.1 ms on Pathways. Ask the
  developer to find both kinds of gap.
- Profile runs are slower. Compare speed on runs without `PROFILE=1`.

## If it fails

- `Path must be a GCS path, got ...`: `docs/troubleshooting.md`, Jobs table,
  row of the same name. Use `PROFILE=1`, which writes to the bucket.
- The profile holds only your process: `pathwaysutils.initialize()` didn't
  run. `docs/how-it-works.md`, section The profile.

## Check questions

1. What does one Pathways profile hold that a McJAX profile doesn't?
   Expected: your process, the proxy, the resource manager and the traced TPU
   hosts. A McJAX process profiles only its own host.
2. Why are the gaps between steps longer before step 20? Expected: the
   trainer waits for the loss at every step, and the loss travels to the head
   node.

## Recap

Changed: one profile shows the whole Pathways job, from your process to the
TPU hosts. Unchanged: each train step is still one XLA program on the chips.
