# Copyright 2025 Google LLC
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
"""Pathways JAX abstractions.

This introduces an abstrction layer some JAX APIs that have changed over
`pathwaysutils`'s compatibility window.
"""


from collections.abc import Sequence
import jax


def _concatenate_from_shards(
    arrays: Sequence[Sequence[jax.Array]],
    sharded_dim_idxs: Sequence[int],
    mesh_axis_sizes: Sequence[int],
    mesh_axis_idx: int,
    mesh_axis_sections: Sequence[int],
    out_shardings: Sequence[jax.sharding.NamedSharding],
    donate: bool = False,
) -> list[jax.Array]:
  """Concatenates submesh arrays via single-device shard assembly.

  Compatibility fallback for JAX < 0.10.0 when
  `jaxlib._pathways._concatenate_by_mesh_axis` is unavailable.
  `jax.make_array_from_single_device_arrays` reuses input shard buffers without
  exposing donation, so `donate` does not imperatively delete inputs (which
  could invalidate aliased buffers).

  Args:
    arrays: Per-output-array sequences of submesh replica arrays.
    sharded_dim_idxs: Concatenated dimension index per output array, or -1 when
      replicated along the concatenated mesh axis.
    mesh_axis_sizes: Unused; kept for signature parity with JAX >= 0.10.0.
    mesh_axis_idx: Unused; kept for signature parity with JAX >= 0.10.0.
    mesh_axis_sections: Unused; kept for signature parity with JAX >= 0.10.0.
    out_shardings: Target `NamedSharding` on the concatenated mesh per output.
    donate: Accepted for signature parity; inputs are not imperatively deleted.

  Returns:
    Assembled `jax.Array`s on the concatenated mesh.
  """
  del mesh_axis_sizes, mesh_axis_idx, mesh_axis_sections, donate
  results = []
  for replicas, dim, sharding in zip(
      arrays, sharded_dim_idxs, out_shardings, strict=True
  ):
    shape = list(replicas[0].shape)
    if dim >= 0:
      shape[dim] = sum(replica.shape[dim] for replica in replicas)
    shards = []
    for replica in replicas:
      shards.extend(shard.data for shard in replica.addressable_shards)
    results.append(
        jax.make_array_from_single_device_arrays(
            tuple(shape), sharding, shards, dtype=replicas[0].dtype
        )
    )
  return results


import functools


class _FakeJaxFunction:
  """An object that raises an ImportError for __getattr__ and __call__.

  This is used to provide a placeholder for JAX functions that are not
  available in older versions of JAX, raising a helpful error message if they
  are inadvertently used.
  """

  def __init__(self, name, version):
    self.__name__ = name
    self.version = version
    self.error_message = (
        f"Function {self.__name__} does not exist until JAX {self.version}. "
        f"The current version of JAX is {jax.__version__}. "
        "Using this function results in this runtime error."
    )

  def __getattr__(self, name):
    raise ImportError(self.error_message)

  def __call__(self, *args, **kwargs):
    raise ImportError(self.error_message)


try:
  # jax>=0.8.0
  from jaxlib import _pathways  # pylint: disable=g-import-not-at-top

  split_by_mesh_axis = _pathways._split_by_mesh_axis
  del _pathways

except (ImportError, AttributeError):
  # jax<0.8.0

  split_by_mesh_axis = _FakeJaxFunction(
      "jax.jaxlib._pathways._split_by_mesh_axis",
      "0.8.0",
  )


try:
  # jax>=0.8.3
  # The import may fail if the JAX version is not new enough.
  from jaxlib import _pathways as jaxlib_pathways  # pylint: disable=g-import-not-at-top

  transfer_to_shardings = jaxlib_pathways._transfer_to_shardings

  del jaxlib_pathways

except (ImportError, AttributeError):
  # jax<0.8.3
  transfer_to_shardings = _FakeJaxFunction(
      "jax.jaxlib._pathways._transfer_to_shardings",
      "0.8.3",
  )


try:
  # jax>=0.10.0
  # The import may fail if the JAX version is not new enough.
  from jaxlib import _pathways  # pylint: disable=g-import-not-at-top

  concatenate_by_mesh_axis = _pathways._concatenate_by_mesh_axis

  del _pathways

except (ImportError, AttributeError):
  # jax<0.10.0
  concatenate_by_mesh_axis = _concatenate_from_shards


@functools.lru_cache(maxsize=1)
def ifrt_reshard_available() -> bool:
  """Checks if transfer_to_shardings is available."""
  try:
    import jax  # pylint: disable=g-import-not-at-top

    transfer_to_shardings(
        [jax.numpy.array([0])],
        [jax.sharding.make_single_device_sharding(jax.devices()[0])],
    )

  except (ImportError, NameError, jax.errors.JaxRuntimeError):
    return False
  else:
    return True
  finally:
    del jax


del _FakeJaxFunction
del functools
