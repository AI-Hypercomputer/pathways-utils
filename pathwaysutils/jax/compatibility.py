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
"""Compatibility implementations for older JAX versions."""

from collections.abc import Sequence

import jax


def concatenate_by_mesh_axis(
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
