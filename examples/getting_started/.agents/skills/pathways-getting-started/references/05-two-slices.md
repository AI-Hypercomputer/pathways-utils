# Phase 5: Two slices with one process

## What you will learn

How one Pathways process drives 16 chips on two slices, and which mesh axis
crosses the network between the slices.

## Safety

`SLICES=2` uses both slices, which already bill, plus the Pathways head node
until a few minutes after the job ends. It needs both TPU node pools RUNNING
and no other job holding a slice, `connect.sh` included. Ask for a yes before
the run. If a pool is in ERROR, the fix is a rerun of `./scripts/setup.sh`,
which needs its own yes.

## Concept: meshes

A JAX mesh is a grid of devices with named axes. An array is sharded by
naming which of its dimensions split along which mesh axis. `pw/hello.py`
shows the simplest case: a mesh with one axis, `devices`, and an array with
one row on each device. The trainer's own mesh has two axes, `fsdp` and
`tensor`. Source: `pw/hello.py`, and the docstring of `pw/multislice.py`.

## Concept: slices, ICI and DCN

Chips within a slice talk over the interconnect within the slice (ICI).
Between slices, traffic crosses the data center network (DCN), which is much
slower. `jax.make_mesh` doesn't build meshes that span slices, so
`pw/multislice.py` builds the trainer's mesh, with a `data` axis across the
slices. Each slice keeps a copy of the model, sharded over its own 8 chips,
so mostly gradients cross the DCN. Sources: `README.md`, section Two slices,
and `docs/how-it-works.md`, section run.sh settings.

For a developer who knows PyTorch FSDP, present this as an analogy, not a
claim from the docs:

- The default mesh, `data` 2 across the slices and `fsdp` 8 within each,
  resembles HSDP (`ShardingStrategy.HYBRID_SHARD`): the model is sharded
  within a group of devices, here one slice, and replicated across the
  groups, here the two slices.
- `SLICE_AXIS=fsdp` resembles plain FSDP (`FULL_SHARD`) over all 16 chips:
  every parameter is sharded over both slices.
- `tensor` is 1, so the run uses no tensor parallelism.

## Run

Ask: "Run `SLICES=2 ./scripts/run.sh pathways train`? It uses both slices,
which already bill, and an `n4-standard-64` head node. The docs give no
duration for it. A train job on one slice took 4 to 5 minutes." After a yes:

```shell
SLICES=2 ./scripts/run.sh pathways train
```

## Expected output

From `README.md`, section Two slices:

```
runtime | pathways: process 0 of 1 sees 16 devices, 16 of them local
...
mesh | 2 slices: {'data': 2, 'fsdp': 8, 'tensor': 1} split as [1, 8, 1] within each slice x [2, 1, 1] across slices
...
Finished training step 0. Batch size: 256, Loss: 11.05806, LR: 0.00000
```

## Check the real output

- Still `process 0 of 1`, now with 16 devices, all local.
- The `mesh |` line: `data` is 2 across the slices, `fsdp` is 8 within each.
- `Batch size: 256`: each chip still takes 16 rows per step, so a step trains
  on 256 rows. The losses differ from the run on one slice. That is expected.

## Optional experiments

Each one is another job that bills. Ask for a yes before each.

- `SLICES=2 ./scripts/run.sh mcjax train` runs the same job as four
  processes, two per slice. It reached nearly the same losses as Pathways
  in the README's runs.
- The `fsdp` slice axis: put `SLICE_AXIS=fsdp` in front of
  `SLICES=2 ./scripts/run.sh pathways train`. Keep `SLICES=2`: the setting
  applies only to training on two slices. Every parameter is then sharded
  over all 16 chips, and the parameter gathers and gradient reductions of
  each step cross the DCN. To see the cost, compare the time from
  `Finished training step 19` to `[199] train_accuracy` with the default.
  Source: `docs/how-it-works.md`, section run.sh settings.

## If it fails

- `SLICES=2 needs both TPU node pools RUNNING`: `docs/troubleshooting.md`,
  Jobs table, row of the same name. A rerun of setup recreates the pool in
  ERROR. Explain that it updates the cluster for several minutes, and ask
  first.
- The job waits for Kueue: another job may hold a slice. Jobs table, the row
  about `waiting for Kueue to admit it`.

## Check questions

1. How many processes drive the 16 chips under Pathways, and how many under
   McJAX? Expected: 1 under Pathways, 4 under McJAX.
2. With the default `data` axis, what mostly crosses the network between the
   slices, and why? Expected: gradients, because each slice keeps a full copy
   of the model sharded over its own chips.

## Recap

Changed: one process now addresses 16 chips on two slices, and the mesh gains
a `data` axis across the slices. Unchanged: the trainer and its code.
