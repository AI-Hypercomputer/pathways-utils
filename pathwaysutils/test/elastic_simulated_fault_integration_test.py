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
"""Integration test for elasticity logic using DeviceLossSimulator.

Simulates device loss and recovery to test slice health checks and fault
handling without cordoning or deleting physical pods.
"""

import os

os.environ["XLA_FLAGS"] = (
    os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=6"
)

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
from pathwaysutils.elastic import elastic
from pathwaysutils.elastic import manager
from pathwaysutils.test import mock_fault_injection


class ElasticSimulatedFaultIntegrationTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.simulator = mock_fault_injection.DeviceLossSimulator()
    self.simulator.start()
    self.devices = tuple(jax.devices())
    # Each "slice" is made up of one device to simulate multislice failures in
    # single host tests.
    self.slice_to_devices = {i: [dev] for i, dev in enumerate(self.devices)}

  def tearDown(self):
    self.simulator.stop()
    super().tearDown()

  @parameterized.parameters(0, 1)
  def test_simulated_slice_loss_and_recovery(self, target_slice: int):
    """Verifies elasticity slice health detection under simulated faults."""
    all_slices = set(self.slice_to_devices.keys())

    # 1. All slices active initially
    active_slices = elastic.get_active_slice_indices(self.slice_to_devices)
    self.assertEqual(active_slices, all_slices)

    # 2. Simulate loss of target slice
    self.simulator.mark_slice_lost(target_slice, self.slice_to_devices)

    active_after_loss = elastic.get_active_slice_indices(self.slice_to_devices)
    self.assertNotIn(target_slice, active_after_loss)
    self.assertEqual(active_after_loss, all_slices - {target_slice})

    # 3. Simulate recovery of target slice
    self.simulator.mark_slice_connected(target_slice, self.slice_to_devices)

    active_after_recovery = elastic.get_active_slice_indices(
        self.slice_to_devices
    )
    self.assertEqual(active_after_recovery, all_slices)

  def _create_array(self, device_indices: tuple[int, ...]) -> jax.Array:
    if len(device_indices) == 1:
      return jax.device_put(
          jnp.array([1.0, 2.0]), self.devices[device_indices[0]]
      )
    target_devices = [self.devices[i] for i in device_indices]
    mesh = Mesh(np.array(target_devices), ("devices",))
    sharding = NamedSharding(mesh, P("devices"))
    return jax.device_put(jnp.array([1.0, 2.0]), sharding)

  @parameterized.named_parameters(
      dict(
          testcase_name="single_device_on_lost_device",
          device_indices=(0,),
      ),
      dict(
          testcase_name="multi_device_including_lost_device",
          device_indices=(0, 1),
      ),
  )
  def test_array_loss_on_device_failure(self, device_indices: tuple[int, ...]):
    """Verifies arrays residing on failed devices raise slice-down errors."""
    arr = self._create_array(device_indices)

    self.simulator.mark_device_lost(self.devices[0])

    with self.assertRaises(jax.errors.JaxRuntimeError) as ctx:
      _ = arr.block_until_ready()
    self.assertTrue(elastic.is_error_due_to_slice_down(ctx.exception))

  @parameterized.named_parameters(
      dict(
          testcase_name="single_device_on_healthy_device",
          device_indices=(1,),
      ),
      dict(
          testcase_name="multi_device_excluding_lost_device",
          device_indices=(1, 2),
      ),
  )
  def test_array_accessible_on_healthy_devices(
      self, device_indices: tuple[int, ...]
  ):
    """Verifies arrays on healthy devices remain accessible when other devices fail."""
    arr = self._create_array(device_indices)

    self.simulator.mark_device_lost(self.devices[0])

    _ = arr.block_until_ready()
    np.testing.assert_array_equal(np.asarray(arr), [1.0, 2.0])

  def _make_synthetic_manager(
      self, num_slices: int, num_slices_per_replica: int
  ) -> manager.Manager:
    elastic_manager = manager.Manager(
        devices=[], num_slices_per_replica=num_slices_per_replica
    )
    elastic_manager.slice_to_devices = {
        i: [self.devices[i]] for i in range(num_slices)
    }
    elastic_manager.all_slice_indices = frozenset(range(num_slices))
    return elastic_manager

  def test_manager_multi_slice_scale_down_re_pair_and_scale_up(self):
    elastic_manager = self._make_synthetic_manager(
        num_slices=6, num_slices_per_replica=2
    )
    self.addCleanup(elastic_manager.close)
    seen_replicas = []

    @elastic_manager.elastic_retry(
        minimum_replica_count=1,
        poll_interval=60,
        retry_policy=manager.ElasticRetryLimit(4),
    )
    def run():
      seen_replicas.append(elastic_manager.active_replicas)
      if len(seen_replicas) == 1:
        arr = self._create_array((0, 1))
        self.simulator.mark_slice_lost(1, elastic_manager.slice_to_devices)
        arr.block_until_ready()
      elif len(seen_replicas) == 2:
        self.assertEqual(elastic_manager.spare_slice_indices, frozenset({0}))
        self.assertEqual(elastic_manager.default_device, self.devices[2])
        for _ in range(2):
          elastic_manager._check_inactive_slices()
          self.assertFalse(elastic_manager.can_scale_up)
        arr = self._create_array((2, 3))
        self.simulator.mark_slice_lost(3, elastic_manager.slice_to_devices)
        arr.block_until_ready()
      elif len(seen_replicas) == 3:
        self.assertEqual(
            elastic_manager.active_devices,
            [self.devices[i] for i in (0, 2, 4, 5)],
        )
        self.assertEqual(elastic_manager.spare_slice_indices, frozenset())
        self.simulator.mark_slice_connected(1, elastic_manager.slice_to_devices)
        elastic_manager._check_inactive_slices()
        self.assertFalse(elastic_manager.can_scale_up)
        self.simulator.mark_slice_connected(3, elastic_manager.slice_to_devices)
        elastic_manager._check_inactive_slices()
        self.assertTrue(elastic_manager.can_scale_up)
        raise manager.ScaleUpSignalError("scale up")
      return "ok"

    self.assertEqual(run(), "ok")
    self.assertEqual(
        seen_replicas,
        [
            ((0, 1), (2, 3), (4, 5)),
            ((2, 3), (4, 5)),
            ((0, 2), (4, 5)),
            ((0, 2), (1, 3), (4, 5)),
        ],
    )

  def test_manager_multi_slice_4_to_2_to_4_and_cross_replica_failure(self):
    elastic_manager = self._make_synthetic_manager(
        num_slices=4, num_slices_per_replica=2
    )
    self.addCleanup(elastic_manager.close)
    seen_replicas = []

    @elastic_manager.elastic_retry(
        minimum_replica_count=1,
        poll_interval=60,
        retry_policy=manager.ElasticRetryLimit(4),
    )
    def run():
      seen_replicas.append(elastic_manager.active_replicas)
      if len(seen_replicas) == 1:
        arr = self._create_array((0, 1))
        self.simulator.mark_slice_lost(1, elastic_manager.slice_to_devices)
        arr.block_until_ready()
      elif len(seen_replicas) == 2:
        self.assertEqual(elastic_manager.spare_slice_indices, frozenset({0}))
        self.assertFalse(elastic_manager.can_scale_up)
        self.simulator.mark_slice_connected(1, elastic_manager.slice_to_devices)
        elastic_manager._check_inactive_slices()
        self.assertEqual(
            elastic_manager.available_inactive_slices, frozenset({0, 1})
        )
        self.assertEqual(elastic_manager.available_replica_count, 1)
        self.assertTrue(elastic_manager.can_scale_up)
        raise manager.ScaleUpSignalError("scale up")
      elif len(seen_replicas) == 3:
        arr = self._create_array((1, 2))
        self.simulator.mark_slice_lost(1, elastic_manager.slice_to_devices)
        self.simulator.mark_slice_lost(2, elastic_manager.slice_to_devices)
        arr.block_until_ready()
      self.assertEqual(elastic_manager.spare_slice_indices, frozenset())
      return "ok"

    self.assertEqual(run(), "ok")
    self.assertEqual(
        seen_replicas,
        [((0, 1), (2, 3)), ((2, 3),), ((0, 1), (2, 3)), ((0, 3),)],
    )


if __name__ == "__main__":
  absltest.main()
