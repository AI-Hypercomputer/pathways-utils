# Phase 6: Drive the TPUs from your machine

## What you will learn

That under Pathways your Python process can run on your own machine while
the head and workers stay in the cluster, and what that costs in latency.

## Safety

`./scripts/connect.sh` starts a Pathways head with no program of its own and
runs until Ctrl+C. Until then, the head's `n4-standard-64` node bills and its
job holds a TPU slice, which blocks other jobs. Ask for a yes first, and check
that no other Pathways job runs: each Pathways job needs its own head node,
and the README's quota covers one. Ctrl+C, or closing its terminal, stops the
forward and cancels the job.

Because Ctrl+C is the stop, the developer should run `connect.sh` in their
own terminal. If you run it in the background yourself, stop it with Ctrl+C
or a TERM signal, never with `kill -9`, which skips the cancel. Then confirm
that the job is gone with `KUBECONFIG=.kube/config kubectl get jobsets`.

## Concept: only your process moves

`connect.sh` submits a headless Pathways job, creates `.venv` with the image's
jax version while the head starts, then forwards the head's port to
`localhost:29000`. Your Python process connects there with the same two
environment variables that a batch job gets. Only your Python process moves.
Each call that waits for a result is then a round trip. Source: `README.md`,
section Connect from your machine.

## Run

In the developer's first terminal:

```shell
./scripts/connect.sh                      # Runs until Ctrl+C
```

When the head is ready, it prints these commands for a second terminal, in
this folder. Run each after a yes. They use the slice that `connect.sh`
holds.

```shell
JAX_PLATFORMS=proxy JAX_BACKEND_TARGET=grpc://127.0.0.1:29000 .venv/bin/python -m pw.hello
JAX_PLATFORMS=proxy JAX_BACKEND_TARGET=grpc://127.0.0.1:29000 .venv/bin/python -m pw.bench
```

## Expected output

`pw.hello` logs the same 8 devices and `process 0 of 1` as the batch job.

`pw.bench` times a small call two ways: when each call waits for its result
(`sync_ms_per_call`), and when only the last one does
(`async_ms_per_call`). It logs two `bench |` lines, one with
`target=one_device` and one with `target=all_devices` (source: `pw/bench.py`).
From a VM in the cluster's region, the README logged the `one_device` line:

```
bench | runtime=pathways | target=one_device | devices=1 | calls=200 | sync_ms_per_call=6.640 | async_ms_per_call=0.311
```

From a workstation in another region, a call that waits took about 25 ms.
On the head node, with `./scripts/run.sh pathways bench`, about 2 ms.

## Check the real output

- `pw.hello`: `process 0 of 1` and 8 devices, as in the hello phase.
- `pw.bench`: compare the `sync_ms_per_call` and `async_ms_per_call` of the
  developer's `target=one_device` line with the README's line and with where
  the developer's machine is. Show the `target=all_devices` line too, without
  a baseline: the README quotes none. Don't predict a value. Explain the
  lesson from the README: let JAX send work ahead, and read values back only
  when you need them.
- Optional: `./scripts/run.sh pathways bench` on the head node gives the
  third number. It starts a second Pathways job, which needs its own
  `n4-standard-64` head node. So first ask the developer to stop
  `connect.sh` with Ctrl+C, and confirm with
  `KUBECONFIG=.kube/config kubectl get jobsets` that no `proxy-` job is left.
  Then ask for a separate yes.

## Notebooks

In a notebook, use a kernel with the jax version of `.venv`, and set the same
two environment variables before you import JAX. Source: `README.md`.

## When the developer is done

Ask them to press Ctrl+C in the first terminal. Then check
`KUBECONFIG=.kube/config kubectl get jobsets` for a leftover `proxy-` job.

## If it fails

- `The cancel failed.`: `docs/troubleshooting.md`, Jobs table, row of the
  same name. The CPU node bills until the job is gone.
- `HTTP 431`, or `*.gke.goog` unreachable: Jobs table, row that starts with
  `kubectl` or `gcluster` gets `HTTP 431`.
- Later jobs wait for Kueue: a forgotten `connect.sh` holds a slice. Jobs
  table, Kueue row.

## Check questions

1. With `connect.sh`, what runs on your machine and what stays in the
   cluster? Expected: only your Python process moves. The Pathways head and
   workers stay in the cluster.
2. Why is `async_ms_per_call` smaller than `sync_ms_per_call`? Expected:
   when only the last call waits, JAX sends the calls ahead and the round
   trips don't add up.

## Recap

Changed: your process runs on your machine, and each call that waits pays a
round trip. Unchanged: the program and the chips it sees.
