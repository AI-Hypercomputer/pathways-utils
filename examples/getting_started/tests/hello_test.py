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

"""pw.hello's computation sums one row from each device."""

from absl.testing import absltest
import jax
from pw import hello

jax.config.update("jax_platforms", "cpu")
jax.config.update("jax_num_cpu_devices", 8)


class OnesOverDevicesTest(absltest.TestCase):

  def test_each_device_holds_one_row(self):
    x = hello.ones_over_devices()
    self.assertEqual(x.shape, (8, 1024))
    self.assertLen(x.addressable_shards, 8)
    self.assertLen({shard.device for shard in x.addressable_shards}, 8)
    for shard in x.addressable_shards:
      self.assertEqual(shard.data.shape, (1, 1024))

  def test_the_sum_adds_every_row(self):
    self.assertEqual(hello.sum_over_devices(), 8 * 1024)


if __name__ == "__main__":
  absltest.main()
