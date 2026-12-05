# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Points the trainer's own profiler at a directory that works.

The example's trainer profiles a few steps with
clu.periodic_actions.Profile(logdir=workdir) on process 0, and its workdir is a
local path. On Pathways, pathwaysutils.initialize() replaces
jax.profiler.start_trace with a version that also traces the Pathways
components and accepts only gs:// paths, so the stock profile fails there.
configure() points the profile at a gs:// directory, or turns it off.
"""

import functools
from typing import Any

from absl import logging
from clu import periodic_actions
import jax
import jax.numpy as jnp

# Mode "gcs" traces steps 10 to 29. Before step 20, the trainer waits for each
# step to log its loss, so the chips sit idle between steps. From step 20 on, it
# doesn't wait, and the steps run back to back. The trace shows both.
PROFILE_FIRST_STEP = 10
PROFILE_NUM_STEPS = 20

_STOCK_PROFILE = periodic_actions.Profile


class _NoProfile:
  """A Profile that does nothing: the trainer constructs it and calls it."""

  def __init__(self, *args: Any, **kwargs: Any):
    del args, kwargs  # Unused.

  def __call__(self, *args: Any, **kwargs: Any) -> None:
    del args, kwargs  # Unused.


@jax.jit
def _square(x: jax.Array) -> jax.Array:
  return x * x


def _wait_for_the_chips() -> None:
  """Returns when the chips have run the computations sent so far."""
  # A chip runs computations in the order it gets them, so this small one ends
  # after the train steps sent before it.
  _square(jnp.zeros(())).block_until_ready()


class _ProfileSteps:
  """The trainer's Profile, with a trace that holds every step it covers.

  The trainer calls the Profile after it sends each step. From step 20 on, it
  doesn't wait for the chips, so they can be several steps behind when the
  Profile stops the trace. This waits for them first.
  """

  def __init__(self, profile: periodic_actions.Profile):
    self._profile = profile

  def __call__(self, step: int, t: float | None = None) -> bool:
    if step == PROFILE_FIRST_STEP + PROFILE_NUM_STEPS - 1:
      # The Profile stops the trace in this call.
      _wait_for_the_chips()
    return self._profile(step, t)


def configure(
    mode: str,
    profile_dir: str | None,
    *,
    pathways: bool,
    hosts: int = 1,
) -> None:
  """Sets up the trainer's own profiler.

  Call it after pw.init.select_backend(), because pathwaysutils.initialize()
  replaces jax.profiler.start_trace. A second call replaces what the first one
  set up.

  Args:
    mode: "off" for no profile, "gcs" for a profile in profile_dir of
      PROFILE_NUM_STEPS steps from PROFILE_FIRST_STEP, or "stock" to leave the
      trainer's profiler as it is.
    profile_dir: A gs:// directory, for mode "gcs".
    pathways: Whether the job runs on Pathways.
    hosts: On Pathways, how many TPU hosts to trace.

  Raises:
    ValueError: If mode is "gcs" and profile_dir isn't a gs:// path, or if mode
      is unknown.
  """
  # Takes out the partial that an earlier call wrapped start_trace in.
  start_trace = jax.profiler.start_trace
  while isinstance(start_trace, functools.partial):
    start_trace = start_trace.func
  jax.profiler.start_trace = start_trace

  if mode == "stock":
    periodic_actions.Profile = _STOCK_PROFILE
    logging.info("profiler | the trainer's own, to its local workdir")
    return

  if mode == "off":
    periodic_actions.Profile = _NoProfile
    logging.info("profiler | off")
    return

  if mode != "gcs":
    raise ValueError(f"Unknown profiler mode: {mode!r}")
  if not (profile_dir or "").startswith("gs://"):
    raise ValueError(
        f"The gcs profiler needs a gs:// directory, got {profile_dir!r}"
    )

  def profile_to_gcs(*args: Any, **kwargs: Any) -> _ProfileSteps:
    # Overrides the trainer's own logdir and steps. The Profile starts the trace
    # when the trainer calls it after step first_profile, which has finished by
    # then, because the trainer waits for each step before step 20. Without a
    # minimum duration, it stops the trace num_profile_steps calls later.
    kwargs.update(
        logdir=profile_dir,
        first_profile=PROFILE_FIRST_STEP - 1,
        num_profile_steps=PROFILE_NUM_STEPS,
        profile_duration_ms=None,
        every_secs=None,  # By default, clu starts a new trace every hour.
    )
    return _ProfileSteps(_STOCK_PROFILE(*args, **kwargs))

  periodic_actions.Profile = profile_to_gcs
  if pathways and hosts > 1:
    # This is the Pathways start_trace, which pathwaysutils.initialize()
    # installed. It traces one TPU host unless told otherwise.
    jax.profiler.start_trace = functools.partial(
        start_trace, max_num_hosts=hosts
    )
  logging.info(
      "profiler | steps %d to %d -> %s (TPU hosts traced: %d)",
      PROFILE_FIRST_STEP,
      PROFILE_FIRST_STEP + PROFILE_NUM_STEPS - 1,
      profile_dir,
      hosts if pathways else 1,
  )
