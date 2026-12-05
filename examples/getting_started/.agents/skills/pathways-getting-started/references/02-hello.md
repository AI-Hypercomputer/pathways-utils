# Phase 2: Hello on McJAX, then on Pathways

## What you will learn

How the same program sees the chips under each runtime, and how
`pw/init.py` picks the runtime without a change to the code.

## Safety

Each `run.sh` command submits a job to the cluster. Ask for a yes before each
one. Say what it uses: one TPU slice, which already bills since setup. The
Pathways job also brings up an `n4-standard-64` head node, which bills until a
few minutes after the job ends (`docs/how-it-works.md`, section Costs).

## Concept: how a job runs

`./scripts/run.sh RUNTIME PROGRAM` submits a job with `gcluster`, the Cluster
Toolkit CLI. It prints a status line every minute until the program starts,
streams the program's output, and exits with the program's exit code. Ctrl+C
stops watching, not the job. Source: `README.md`, section Run.

`pw/hello.py` logs what its process sees, then sums an array that has one row
on each chip. Open `pw/hello.py` with the developer if they want to see it.
It is short. For a developer new to JAX, point at `jax.jit(jnp.sum)` in it:
`jax.jit` compiles the Python function into one XLA program that runs on the
chips. These compiled programs are what "sends its programs to the proxy"
means under Pathways.

## Run 1: McJAX

Ask: "Run `./scripts/run.sh mcjax hello`? It runs a McJAX job on one slice
that already bills, for about a minute." After a yes:

```shell
./scripts/run.sh mcjax hello
```

Expected lines, from `README.md`, section Hello:

```
runtime | mcjax: process 0 of 2 sees 8 devices, 4 of them local
hello | mcjax: sum over 8 devices = 8192 (expected 8192)
```

Explain: McJAX runs one process per host, and `run.sh` shows process 0. It
addresses the 4 chips of its own host. In the docs' runs, McJAX hello started
about 35 seconds after submit.

## Concept: `select_backend`

Before the Pathways run, open `pw/init.py` and show `select_backend()`. It
calls `pathwaysutils.initialize()`, then asks
`pathwaysutils.is_pathways_backend_used()`. If the answer is no, it calls
`jax.distributed.initialize()` to join the other TPU hosts. Then it logs the
`runtime |` line. The environment decides: `gcluster job submit --pathways`
adds a head pod, sets `JAX_PLATFORMS=proxy` and `JAX_BACKEND_TARGET` in the
container, and runs a Pathways worker on each host. Source: `README.md`,
section Hello, and `docs/how-it-works.md`, section Runtimes.

From JAX 0.12, `JAX_PLATFORMS=proxy` and `JAX_BACKEND_TARGET` are enough to
reach Pathways. The sample keeps `pathwaysutils.initialize()` for the
Pathways profiler.

## Run 2: Pathways

Ask: "Run `./scripts/run.sh pathways hello`? It uses the same slice and also
starts an `n4-standard-64` head node, which bills until a few minutes after
the job ends." After a yes:

```shell
./scripts/run.sh pathways hello
```

Expected lines, from `README.md`, section Hello:

```
runtime | pathways: process 0 of 1 sees 8 devices, 8 of them local
hello | pathways: sum over 8 devices = 8192 (expected 8192)
```

Warn the developer before it starts: the first Pathways job starts later,
because the CPU node pool scales up from zero for its head. In the README's
runs, that took 1 to 2 minutes after submit. After the program returns, the
job logs `IFRT proxy server disconnected` and a stack trace. Both are
harmless.

## Check the real output

Compare the two `runtime |` lines with the developer:

| | McJAX | Pathways |
| --- | --- | --- |
| Processes | `process 0 of 2` | `process 0 of 1` |
| Devices seen | 8 | 8 |
| Local devices | 4 | 8 |
| Sum | 8192, expected 8192 | 8192, expected 8192 |

Both runs must show `sum over 8 devices = 8192 (expected 8192)`. `run.sh`
ends with a line that gives the program's exit code, which should be 0
(source: `scripts/run.sh`). The program also lists its local devices and the
devices per slice. Read those lines with the developer, without guessing
values that are not in the log.

## If it fails

- `No image for this code yet`: `docs/troubleshooting.md`, Jobs table, row of
  the same name.
- `SLICES=1 needs a TPU node pool RUNNING`: Jobs table, row that starts with
  `SLICES=2 needs both TPU node pools RUNNING`.
- `Some required prerequisites are missing ... Docker Credentials`: Jobs
  table, row of the same name.
- `run.sh` keeps printing `waiting for Kueue to admit it`, or a pod stays
  `Pending`: Jobs table, the two rows that start with "run.sh keeps
  printing".
  A Pathways head that stays Pending often means a short N4 CPU quota.
- `The job ... ended (Failed) before its program started`: Jobs table. Read
  the events with `KUBECONFIG=.kube/config kubectl get events` before you
  suggest a rerun.
- `Backend 'proxy' is not in the list of known backends`: Jobs table. Never
  follow the error's hint to set `JAX_PLATFORMS=''`.

## Check questions

1. Why does McJAX show `4 of them local` and Pathways `8 of them local`?
   Expected: under McJAX each host's process addresses its own 4 chips. Under
   Pathways one process addresses all 8 chips of the slice.
2. What decided the runtime, since the code didn't change? Expected: the
   environment of the job. `--pathways` sets `JAX_PLATFORMS=proxy` and
   `JAX_BACKEND_TARGET`, and `select_backend()` reads it.

## Recap

Changed: 2 processes became 1, which addresses all 8 chips from the head
node. Unchanged: the program, the devices it sees and its result.
