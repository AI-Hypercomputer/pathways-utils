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

"""Measures how long a small jitted call takes from this process to the chips.

It reports two numbers for each target:

  sync: waits for each call before it sends the next one, like a training
    loop that logs the loss at every step.
  async: sends every call, then waits once at the end, which is what JAX does
    when your code doesn't wait for results.

Run it in a batch job (./scripts/run.sh pathways bench) and from your machine
(scripts/connect.sh) to see where the time goes.
"""

from collections.abc import Callable, Sequence
import time

from absl import app
from absl import flags
from absl import logging
import jax
import numpy as np
from pw import init
from pw import multislice

_CALLS = flags.DEFINE_integer(
    "calls", 200, "Calls per measurement.", lower_bound=1
)


def measure(
    fn: Callable[[jax.Array], jax.Array], x: jax.Array, calls: int
) -> tuple[float, float]:
  """Times calls of `fn`.

  Args:
    fn: A jitted function whose output can be its next input.
    x: The first input.
    calls: Calls per measurement.

  Returns:
    The milliseconds per call when each call waits for its result, and when
    only the last call does.
  """
  x = fn(x).block_until_ready()  # Compiles outside the timed loops.
  start = time.perf_counter()
  for _ in range(calls):
    x = fn(x).block_until_ready()
  sync = (time.perf_counter() - start) / calls
  start = time.perf_counter()
  for _ in range(calls):
    x = fn(x)
  x.block_until_ready()
  asynchronous = (time.perf_counter() - start) / calls
  return sync * 1e3, asynchronous * 1e3


def main(argv: Sequence[str]) -> None:
  del argv  # Unused.
  runtime = init.runtime_name(init.select_backend())

  add_one = jax.jit(lambda a: a + 1)
  # A device of this process: under McJAX, the other hosts' devices aren't
  # addressable.
  one_device = jax.device_put(
      np.zeros((8,), np.float32), jax.local_devices()[0]
  )
  num_devices = jax.device_count()
  # Auto: the compiler picks the shardings of intermediate values, the classic
  # jit behavior.
  mesh = multislice.make_mesh(
      (num_devices,), ("devices",), axis_types=(jax.sharding.AxisType.Auto,)
  )
  zeros = np.zeros((num_devices, 8), np.float32)
  all_devices = jax.make_array_from_callback(
      zeros.shape,
      jax.sharding.NamedSharding(mesh, jax.P("devices")),
      lambda i: zeros[i],
  )

  for target, devices, x in (
      ("one_device", 1, one_device),
      ("all_devices", num_devices, all_devices),
  ):
    sync_ms, async_ms = measure(add_one, x, _CALLS.value)
    if jax.process_index() == 0:
      logging.info(
          "bench | runtime=%s | target=%s | devices=%d | calls=%d |"
          " sync_ms_per_call=%.3f | async_ms_per_call=%.3f",
          runtime,
          target,
          devices,
          _CALLS.value,
          sync_ms,
          async_ms,
      )


if __name__ == "__main__":
  app.run(main)
