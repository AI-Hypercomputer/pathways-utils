# Phase 3: Train on McJAX, then on Pathways

## What you will learn

That a real trainer, the Flax Gemma example, runs on both runtimes without
edits, and how to compare the two runs.

## Safety

Each train job takes 4 to 5 minutes from submit to exit and uses one slice,
which already bills. The Pathways job also brings up an `n4-standard-64` head
node, which bills until a few minutes after it ends. Ask for a yes before
each command, and run one command per yes.

## Concept: the trainer, the packed data and the files in `pw/`

`pw/main.py` runs the Flax Gemma example's trainer, downloaded at a pinned
commit. It trains the `gemma3_270m` config, 123M parameters with lm1b's
vocabulary, from scratch, for 200 steps of 128 rows of 1,024 tokens. Source:
`README.md`, section Train.

The example's input pipeline is slow on the head node. Under Pathways, one
process would run all of it, and each step took about five times as long as
on McJAX in the docs' runs. So setup packed the rows in advance, and both
runtimes read the same rows in the same order. At scale, the porting guide
that the docs link recommends running the input pipeline next to the TPUs
with colocated Python. Source: `docs/how-it-works.md`, section The packed
data.

The modules in `pw/` change the example's behavior at runtime without editing
it. Only `pw/init.py` is needed to move from McJAX to Pathways. `pw/packed.py`
serves the packed rows, and without it training on Pathways is slower.
Source: `docs/how-it-works.md`, section The sample's code, which has the full
table if the developer asks.

## Run 1: McJAX

Tell the developer first: steps 0 and 1 compile for 30 to 50 seconds each, so
the log pauses there. The job is still working.

Ask: "Run `./scripts/run.sh mcjax train`? It trains for 4 to 5 minutes on one
slice that already bills." After a yes:

```shell
./scripts/run.sh mcjax train
```

Check its output against "Expected output" below before you go on. Note its
step 0 loss and its `[199]` line for the comparison.

## Run 2: Pathways

Ask: "Run `./scripts/run.sh pathways train`? It trains for 4 to 5 minutes on
the same slice, and brings up an `n4-standard-64` head node that bills until
a few minutes after the job ends." After a yes:

```shell
./scripts/run.sh pathways train
```

## Expected output

The same lines for both runs, from `README.md`, section Train:

```
Finished training step 0. Batch size: 128, Loss: 11.05695, LR: 0.00000
...
[199] train_accuracy=0.18612897396087646, train_loss=6.425919532775879
```

## Check the real output

- `Finished training step 0` shows `Batch size: 128`.
- The run reaches `[199]` and `run.sh` reports exit code 0.
- After both runs, compare their losses. The README reports that the
  training losses were nearly the same under both runtimes in its runs. If the
  developer's values differ from the README or from each other, show both
  values and say so. Don't invent a cause.
- The README reports about 160 ms per train step on the TPUs in its runs.
  Don't claim a speed the log doesn't show.

## If it fails

- `The data isn't ready, so training can't start`: `docs/troubleshooting.md`,
  Jobs table, row of the same name. The fix is a rerun of
  `./scripts/setup.sh`, after a yes.
- `403 ... gke-np-sa does not have storage.objects.get`: Jobs table, row of
  the same name.
- `Incompatible types for broadcasting` at the last step: Jobs table. It
  means `patches.apply()` was removed from `pw/main.py`.
- A Pathways job stops logging and workers show `CrashLoopBackOff`: Jobs
  table, Spot preemption row. Ask before the cancel, then before a rerun.
- `Persistent compilation cache cannot initialize storage`: Jobs table. Read
  it in the head pod's `pathways-rm` container, as
  `docs/how-it-works.md`, section Commands and jobs, shows.

## Check questions

1. Why does the sample pack the training data in advance? Expected: under
   Pathways one process on the head node would run the whole input pipeline,
   which is slow there. Packed rows let both runtimes read the same rows.
2. Which file in `pw/` is needed to move from McJAX to Pathways, and what does
   `pw/packed.py` add? Expected: only `pw/init.py`. `pw/packed.py` serves the
   packed rows, so Pathways training isn't slowed by the input pipeline.

## Recap

Changed: one process on the head node drives the training, instead of one per
host. Unchanged: the trainer, the model, the rows and, in the README's runs,
the losses.
