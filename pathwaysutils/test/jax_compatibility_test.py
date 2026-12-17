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
"""Tests for old-JAX compatibility implementations in pathwaysutils.jax.compatibility."""

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import numpy as np
from pathwaysutils import jax as pw_jax
from pathwaysutils.experimental import concatenate_by_mesh_axis
from pathwaysutils.jax import compatibility as jax_compatibility

try:
  jax.config.update("jax_num_cpu_devices", 4)
except RuntimeError:
  pass

P = jax.sharding.PartitionSpec
Mesh = jax.sharding.Mesh
NamedSharding = jax.sharding.NamedSharding


class JaxCompatibilityTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if len(jax.devices()) < 4:
      self.skipTest("Test requires at least 4 devices")
    self.devices = np.array(jax.devices()[:4]).reshape(2, 2)
    self.mesh = Mesh(self.devices, ("x", "y"))

  def _make_submesh_arrays(
      self,
      expected: np.ndarray,
      mesh_axis: str,
      spec: jax.sharding.PartitionSpec,
  ) -> list[jax.Array]:
    if mesh_axis == "x":
      submeshes = [
          Mesh(self.devices[0:1, :], ("x", "y")),
          Mesh(self.devices[1:2, :], ("x", "y")),
      ]
      if "x" in spec:
        slices = [expected[:2, :], expected[2:, :]]
      else:
        slices = [expected, expected]
    else:
      submeshes = [
          Mesh(self.devices[:, 0:1], ("x", "y")),
          Mesh(self.devices[:, 1:2], ("x", "y")),
      ]
      if "y" in spec:
        slices = [expected[:, :2], expected[:, 2:]]
      else:
        slices = [expected, expected]
    return [
        jax.device_put(data, NamedSharding(submesh, spec))
        for data, submesh in zip(slices, submeshes, strict=True)
    ]

  @parameterized.named_parameters(
      ("replicated_x", "x", P()),
      ("sharded_x", "x", P("x", None)),
      ("replicated_y", "y", P()),
      ("sharded_y", "y", P(None, "y")),
  )
  def test_concatenate_by_mesh_axis_compatibility(
      self, mesh_axis: str, sharding_spec: jax.sharding.PartitionSpec
  ):
    expected = np.arange(16, dtype=np.float32).reshape(4, 4)
    submesh_arrays = self._make_submesh_arrays(
        expected, mesh_axis, sharding_spec
    )
    with mock.patch.object(
        pw_jax,
        "concatenate_by_mesh_axis",
        jax_compatibility.concatenate_by_mesh_axis,
    ):
      concatenated = concatenate_by_mesh_axis.concatenate_by_mesh_axis(
          submesh_arrays, mesh_axis=mesh_axis
      )

    self.assertEqual(concatenated.shape, expected.shape)
    self.assertEqual(concatenated.dtype, expected.dtype)
    self.assertEqual(concatenated.sharding.mesh, self.mesh)
    np.testing.assert_array_equal(concatenated, expected)

  def test_concatenate_by_mesh_axis_compatibility_pytree_mixed_shardings(self):
    expected_sharded = np.arange(16, dtype=np.int32).reshape(4, 4)
    expected_replicated = np.arange(8, dtype=np.float32).reshape(2, 4)
    sharded_parts = self._make_submesh_arrays(
        expected_sharded, "x", P("x", None)
    )
    replicated_parts = self._make_submesh_arrays(expected_replicated, "x", P())
    trees = [
        {"sharded": sharded_parts[0], "replicated": replicated_parts[0]},
        {"sharded": sharded_parts[1], "replicated": replicated_parts[1]},
    ]
    with mock.patch.object(
        pw_jax,
        "concatenate_by_mesh_axis",
        jax_compatibility.concatenate_by_mesh_axis,
    ):
      result = concatenate_by_mesh_axis.concatenate_by_mesh_axis(
          trees, mesh_axis="x"
      )

    self.assertEqual(result["sharded"].sharding.mesh, self.mesh)
    self.assertEqual(result["replicated"].sharding.mesh, self.mesh)
    np.testing.assert_array_equal(result["sharded"], expected_sharded)
    np.testing.assert_array_equal(result["replicated"], expected_replicated)


if __name__ == "__main__":
  absltest.main()
