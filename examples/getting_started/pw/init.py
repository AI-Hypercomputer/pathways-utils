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

"""Picks the JAX runtime: Pathways, or McJAX with one process per TPU host.

The same program runs on both, and the environment the job starts in decides
the runtime. `gcluster job submit --pathways` sets JAX_PLATFORMS=proxy and
points JAX_BACKEND_TARGET at the Pathways proxy. Without --pathways, the job
runs one copy of the program on every TPU host.
"""

from absl import logging
import jax
import pathwaysutils


def runtime_name(pathways: bool) -> str:
  """Returns the name of the runtime in the sample's logs."""
  return "pathways" if pathways else "mcjax"


def select_backend() -> bool:
  """Initializes the runtime and returns True if it is Pathways."""
  # On Pathways, this sets up the Pathways profiler, registers the proxy backend
  # (needed before JAX 0.12) and turns off JAX's own compilation cache, because
  # Pathways caches compiled programs in your bucket. Elsewhere, it does
  # nothing.
  pathwaysutils.initialize()
  # The check returns None when JAX_PLATFORMS is unset, as on McJAX.
  pathways = bool(pathwaysutils.is_pathways_backend_used())
  if not pathways and not jax.distributed.is_initialized():
    try:
      # McJAX: join the other TPU hosts, which GKE describes in TPU_WORKER_*.
      jax.distributed.initialize()
    except ValueError:
      logging.warning("No other TPU hosts found: running as a single process.")

  logging.info(
      "runtime | %s: process %d of %d sees %d devices, %d of them local",
      runtime_name(pathways),
      jax.process_index(),
      jax.process_count(),
      jax.device_count(),
      jax.local_device_count(),
  )
  return pathways
