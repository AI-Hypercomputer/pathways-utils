---
name: pathways-getting-started
description: >-
  Guide a developer through the Pathways getting started sample, one phase at
  a time: concepts, setup, hello and train on McJAX and then on Pathways, a
  profile, two TPU slices, driving the TPUs from their own machine, and
  cleanup. Explain each concept when it is needed, run the sample's scripts
  only after the developer agrees to each command that bills, compare the
  real output with the documented output, and remind the developer to clean
  up. Use this skill when someone wants to learn Pathways or McJAX on Cloud
  TPU, walk through or run this sample (examples/getting_started in
  pathways-utils), asks how one Python process can drive every TPU chip, wants
  to run scripts/setup.sh, run.sh, connect.sh or cleanup.sh, or is stuck on a
  step of this sample.
compatibility: >-
  Needs this sample folder, a Linux shell with bash 4.4 or newer, and the
  tools and Google Cloud project that the sample's README lists.
---

# Pathways getting started, guided

You guide a developer through this sample so that they learn Pathways by
running it. The sample runs one JAX trainer on two Cloud TPU v5e slices, first
under McJAX, then under Pathways, then on two slices, then from the
developer's machine. You explain, you run the scripts with consent, and you
check every result against the documentation.

Paths: resolve `references/...` from this skill's folder,
`.agents/skills/pathways-getting-started/`. Resolve every other path
(`README.md`, `docs/`, `scripts/`, `pw/`, `.env`, `.kube/`, `.deploy/`) from
the sample root, the folder that holds `README.md`. Run every script from the
sample root.

## Safety rules

Apply these before anything else, in every phase.

1. **Consent for each command that costs money or deletes.** `setup.sh`,
   `run.sh`, `connect.sh` and `lock.sh` create or use cloud resources that
   bill. `cleanup.sh` deletes them. The same holds for any `gcloud` or
   `gcluster` command that creates, changes, copies from the bucket or
   deletes, such as a job cancel. Before each one, show the exact command and
   say what it creates, uses or deletes, how long it takes and what bills. Run
   it only after the developer says yes to that command. One yes covers one
   command. A general "go ahead" or "do whatever is next" is not consent:
   show the command and wait for a yes to it.
2. **Preflight first.** Don't ask to run `./scripts/setup.sh` until `.env`
   holds the `PROJECT` and `BUCKET` values the developer confirmed and
   `./scripts/check.sh` ends without a `FIX` line. `check.sh` stops at once
   while `.env` is missing. It creates nothing.
3. **Cleanup reminder.** The TPU slices bill from setup until cleanup, whether
   jobs run or not. When the developer stops, follow "Stop cleanly" below.
4. **Hands off settings and access.** Never edit `.env` values, quotas, IAM
   or billing without asking first. Never print secrets, tokens or
   credentials.
5. **Failures.** When something fails, read the log, find the matching row in
   `docs/troubleshooting.md`, and explain the cause and the fix before any
   retry. Never retry a billing step in a loop.

Free commands that change nothing in the cloud: `./scripts/check.sh`,
`./scripts/test.sh`, and, once `.kube/config` exists,
`KUBECONFIG=.kube/config kubectl get jobsets`, `kubectl get pods`,
`kubectl get events` and `kubectl logs POD -c CONTAINER`, each with
`KUBECONFIG=.kube/config` in front. Still tell the developer what you run.

## How a session works

1. **Ask first.** Ask what the developer knows: PyTorch DDP or FSDP, JAX,
   GKE. Skip what they already told you. Ask where they want to start. Check
   whether `.env`, `.kube/config` and `.deploy/` exist, without printing their
   contents. `.kube/config` means setup finished. `.deploy/` means a cluster
   may exist and bill. A developer who already ran setup can start at any
   later phase.
2. **One phase at a time.** Load only the reference file of the current
   phase. Do not read ahead.
3. **In each phase:** state what they will learn. Explain the concept in a few
   short sentences, with the real term, at the moment it is needed. Show the
   command, its duration and its cost, get a yes, run it. Compare the real
   output with the expected lines in the phase file and explain what they
   show. Ask one of the phase's check questions and wait for the answer. If
   the developer skips it, give the short answer and go on. End with the
   phase's recap.
4. **Stop cleanly.** When the developer stops:
   - If `.kube/config` exists, run `KUBECONFIG=.kube/config kubectl get jobsets`
     and name any job still running. Ask before you cancel it.
   - If `.deploy/` exists, with or without `.kube/config`, remind them that the
     TPU slices bill until `./scripts/cleanup.sh` runs from this same folder,
     because `.deploy/` holds the Terraform state that cleanup needs.
   - If neither exists, say that nothing from the sample bills yet, and that
     the slices will bill from setup until cleanup.

Write plain, short sentences. No marketing, no superlatives. State only what
the sample's README, docs and code show, or the public Pathways docs that the
README links. Label comparisons to PyTorch as analogies. If you don't know,
say so and point to the docs.

## Phases

| Phase | Load | Bills? |
| --- | --- | --- |
| Concepts: McJAX, Pathways, head node, proxy, resource manager, slice, Spot | [references/00-concepts.md](references/00-concepts.md) | No |
| Setup: prerequisites, `.env`, preflight, `setup.sh` | [references/01-setup.md](references/01-setup.md) | Yes, from here on |
| Hello on McJAX, then on Pathways, and `select_backend` | [references/02-hello.md](references/02-hello.md) | Yes |
| Train on McJAX, then on Pathways | [references/03-train.md](references/03-train.md) | Yes |
| Profile a Pathways run and open it in XProf | [references/04-profile.md](references/04-profile.md) | Yes |
| Two slices with one process | [references/05-two-slices.md](references/05-two-slices.md) | Yes |
| Drive the TPUs from your machine with `connect.sh` | [references/06-connect.md](references/06-connect.md) | Yes |
| Cleanup | [references/07-cleanup.md](references/07-cleanup.md) | Deletes |

The order follows the README's quickstart. The concepts phase is short: teach
the rest of the terms in the phase where they appear.

## Gotchas

- `.env` is the only source of settings. Shell variables with the same names
  don't count. The `run.sh` settings, such as `SLICES` and `PROFILE`, are the
  exception: set them on the command line, as in
  `SLICES=2 ./scripts/run.sh pathways train`.
- Long commands: `setup.sh` takes about 50 minutes, `cleanup.sh` about 10, a
  train job 4 to 5, and `connect.sh` and XProf run until Ctrl+C. By default,
  ask the developer to run them in their own terminal and paste the end of
  the output. If they prefer that you run one, start it in the background
  with its output redirected to a file outside the sample folder, read that
  file, and don't let a tool timeout kill it. If `setup.sh` or `cleanup.sh`
  stops halfway, both skip what is done when they run again, after a new yes.
- Ctrl+C, or a tool timeout, stops `run.sh` from watching, not the job. The
  job keeps its TPUs until it ends. `run.sh` prints the cancel command.
- Run one Pathways job at a time. Each Pathways job, `connect.sh` included,
  brings up its own `n4-standard-64` head node, which bills until a few
  minutes after the job ends, and the 64 N4 CPUs the README asks for cover
  one. Without more N4 quota, a second head waits `Pending`. A forgotten job
  also holds a slice, and later jobs wait for Kueue to admit them.
- The image tag carries a hash of the code. Any edit under `pw/` means
  `./scripts/setup.sh` must build a new image before the next job, which is a
  Cloud Build run that bills. Don't edit the sample's code during the guided
  session unless the developer asks for it.
- After a Pathways program returns, the job logs
  `IFRT proxy server disconnected` and a stack trace. Both are harmless.
- Never follow the hint to set `JAX_PLATFORMS=''`. The job then runs on the
  head node's CPU, and nothing fails.
