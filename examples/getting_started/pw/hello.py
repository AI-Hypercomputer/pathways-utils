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

"""Runs the same program on McJAX and on Pathways.

The program logs what its process sees, then sums an array that is sharded
over every chip:

  ./scripts/run.sh mcjax hello     # One process per TPU host.
  ./scripts/run.sh pathways hello  # One process drives every chip in the job.
"""

import collections
from collections.abc import Sequence

from absl import app
from absl import logging
import jax
import jax.numpy as jnp
import numpy as np
from pw import init
from pw import multislice


def ones_over_devices() -> jax.Array:
  """Returns a (devices, 1024) array of ones that has one row on each device."""
  num_devices = jax.device_count()
  # Auto: the compiler picks the shardings of intermediate values, the classic
  # jit behavior.
  mesh = multislice.make_mesh(
      (num_devices,), ("devices",), axis_types=(jax.sharding.AxisType.Auto,)
  )
  sharding = jax.sharding.NamedSharding(mesh, jax.P("devices"))
  ones = np.ones((num_devices, 1024), np.float32)
  return jax.make_array_from_callback(ones.shape, sharding, lambda i: ones[i])


def sum_over_devices() -> float:
  """Sums the array of ones_over_devices(), one row on each device."""
  return float(jax.jit(jnp.sum)(ones_over_devices()))


def main(argv: Sequence[str]) -> None:
  del argv  # Unused.
  runtime = init.runtime_name(init.select_backend())

  logging.info(
      "hello | %s process %d of %d addresses %d of %d devices:",
      runtime,
      jax.process_index(),
      jax.process_count(),
      jax.local_device_count(),
      jax.device_count(),
  )
  for device in jax.local_devices():
    logging.info("hello |   %r", device)
  slices = collections.Counter(multislice.slice_index(d) for d in jax.devices())
  logging.info("hello | devices per slice: %s", dict(sorted(slices.items())))

  num_devices = jax.device_count()
  logging.info(
      "hello | %s: sum over %d devices = %.0f (expected %d)",
      runtime,
      num_devices,
      sum_over_devices(),
      num_devices * 1024,
  )


if __name__ == "__main__":
  app.run(main)
