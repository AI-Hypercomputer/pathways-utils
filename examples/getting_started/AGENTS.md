# Instructions for AI agents

This folder is the Pathways getting started sample. It runs one JAX trainer
on two Cloud TPU v5e slices under McJAX, then under Pathways. `README.md` has
the steps.

## Guided learning

When a developer wants to learn Pathways or walk through this sample, use the
skill in `.agents/skills/pathways-getting-started/SKILL.md`. `.agents/README.md`
explains how agents find it.

## Safety

- `scripts/setup.sh`, `scripts/run.sh`, `scripts/connect.sh` and
  `scripts/lock.sh` create or use cloud resources that bill.
  `scripts/cleanup.sh` deletes them. Show the exact command and what it
  creates, uses or deletes, and run it only after the developer says yes. One
  yes covers one command, and a general "go ahead" is not a yes.
- Before the first setup, `.env` must hold the developer's `PROJECT` and
  `BUCKET`, and `./scripts/check.sh` must end without a `FIX` line. It
  creates nothing.
- The TPU slices bill from setup until cleanup, whether jobs run or not. If
  `.deploy/` exists, remind the developer to run `./scripts/cleanup.sh` from
  this folder when they stop. `.deploy/` holds the Terraform state that
  cleanup needs.
- Run one Pathways job at a time, `connect.sh` included. Each one brings up
  its own `n4-standard-64` head node, and the README's quota covers one.
- Never edit `.env` values, quotas, IAM or billing without asking. Never
  print secrets or tokens.
- When a command fails, match its output to `docs/troubleshooting.md` and
  explain the fix before any retry. Don't retry billing steps in a loop.

## Tests

`./scripts/test.sh` runs the unit tests in `tests/` on 8 CPU devices, with no
cluster and no `.env`. It creates `.venv` with uv on first use, and passes
its arguments to pytest, as in `./scripts/test.sh -k multislice`. It bills
nothing. Run it after any change to `pw/` or `tests/`.

## Code style

- Run every script from this folder. The scripts start with
  `set -euo pipefail`, share their helpers through `scripts/common.sh`, and
  print the cloud commands they run, so a developer can reuse them. Keep
  that.
- Shell: bash 4.4 or newer, two space indentation, variables as
  `"${name}"`, and a comment above each function that gives its arguments and
  what it does.
- Python: two space indentation, absl for flags and logging, and the module
  docstring says what the module does and why.
- The image tag carries a hash of the code. After an edit under `pw/`, jobs
  stop with `No image for this code yet` until `./scripts/setup.sh` builds a
  new image, which bills.

## Source of truth

`README.md`, `docs/how-it-works.md` and `docs/troubleshooting.md` are the
source of truth for commands, expected output, costs and fixes. If the skill
and the docs disagree, follow the docs. When you change behavior, update the
docs in the same change, and quote only output that a real run printed.
