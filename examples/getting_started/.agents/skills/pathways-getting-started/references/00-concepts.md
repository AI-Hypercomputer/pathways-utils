# Phase 0: Concepts

Nothing in this phase runs or bills. Keep it to five minutes. Teach only the
terms below, and teach the others in the phase where they appear.

## What you will learn

The two runtimes the sample compares, McJAX and Pathways, and the parts of
the cluster they run on.

## The concepts

Adapt the depth to what the developer told you they know. Use the real terms.

**Chip, host, slice.** The cluster has two TPU slices. Each slice is 8 TPU
v5e chips on 2 VMs called hosts, so each host has 4 chips. Source: `README.md`,
first paragraph.

**McJAX.** Multi controller JAX, JAX's default runtime. Each TPU host runs its
own copy of your Python program, and `jax.distributed.initialize()` joins the
copies. A McJAX process addresses only the chips of its own host. Source:
`docs/how-it-works.md`, section Runtimes.

**Pathways.** One Python process, on a CPU machine called the head node,
drives every chip. Your process sends its programs to the Pathways proxy. The
resource manager compiles and schedules them, and a Pathways worker on each
TPU host runs them. In a batch job, your container runs in the head pod next
to the proxy and the resource manager. Source: `docs/how-it-works.md`, section
Runtimes, and `README.md`, section Hello.

**Same code.** The sample does not edit the trainer. `pw/init.py` picks the
runtime from the environment that the job starts in. Simplified, it reads
(from `README.md`):

```python
# Pathways jobs set JAX_PLATFORMS=proxy and JAX_BACKEND_TARGET. There, this
# call sets up the Pathways profiler. Elsewhere, it does nothing.
pathwaysutils.initialize()
if not pathwaysutils.is_pathways_backend_used():
  jax.distributed.initialize()  # McJAX: join the other TPU hosts.
```

The job submission decides the runtime: `gcluster job submit --pathways` sets
`JAX_PLATFORMS=proxy` and `JAX_BACKEND_TARGET` in the container.

**Spot.** The TPUs use Spot capacity by default. It costs less, but a zone can
run out of it, and a Spot preemption can take a job's TPU workers. Source:
`README.md`, Before you start, and `docs/troubleshooting.md`, Jobs table.

A picture of one slice under each runtime. It follows the sentences of
`docs/how-it-works.md`, section Runtimes, and nothing more:

```mermaid
flowchart LR
  subgraph McJAX
    A[host 1: your program, 4 chips]
    B[host 2: your program, 4 chips]
    A <-->|joined by jax.distributed.initialize| B
  end
  subgraph Pathways
    subgraph H[head pod, on the CPU head node]
      P[your program] -->|sends its programs| X[Pathways proxy]
      X --> R[resource manager]
    end
    R -->|compiles and schedules| W1[host 1: Pathways worker, 4 chips]
    R -->|compiles and schedules| W2[host 2: Pathways worker, 4 chips]
  end
```

## If the developer knows PyTorch

Present these as analogies, not as claims from the sample's docs. Keep them
short and return to the sample's terms.

- McJAX resembles a `torchrun` launch: each worker process runs a copy of the
  script and joins a process group at start, as `jax.distributed.initialize()`
  does here. The difference: McJAX runs one process per host, which drives
  that host's 4 chips, where `torchrun` usually starts one process per GPU.
- If the developer asks for a PyTorch counterpart of Pathways, say that the
  sample's docs give none, and describe Pathways in its own terms.
- The trainer shards its model over a mesh with an `fsdp` axis. The two
  slices phase explains meshes and compares them with FSDP and HSDP.

## Check questions

Ask one, and wait for the answer. If the developer skips it, give the short
answer and go on.

1. Under McJAX on one slice, how many copies of the program run, and how many
   chips does each address? Expected: 2 copies, 4 chips each.
2. Under Pathways, where does the Python program run, and what runs on the TPU
   hosts? Expected: on the head node, a CPU machine. Each TPU host runs a
   Pathways worker.

## Recap

McJAX: one process per TPU host. Pathways: one process on a CPU head node for
every chip. The program's code is the same.

Next: go back to `SKILL.md` and load the setup phase, or the phase the
developer chose.
