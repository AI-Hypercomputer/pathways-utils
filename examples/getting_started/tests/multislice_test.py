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

"""Meshes that span slices, and the trainer's data axis across slices."""

import dataclasses
import os
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental import mesh_utils
import numpy as np
import pw
from pw import multislice
import train_cfg  # Flax Gemma example.
import transformer_cfg  # Flax Gemma example.

jax.config.update("jax_platforms", "cpu")
jax.config.update("jax_num_cpu_devices", 8)

_AUTO = jax.sharding.AxisType.Auto
_EXPLICIT = jax.sharding.AxisType.Explicit
# The axis types to ask for, and the ones the mesh gets: jax.make_mesh's
# default, Explicit, and Auto, which pw.hello and pw.bench ask for.
_AXIS_TYPES = (
    ("default_axis_types", None, (_EXPLICIT,) * 2),
    ("auto_axis_types", (_AUTO,) * 2, (_AUTO,) * 2),
)


def _two_slices(device: jax.Device) -> int:
  """Puts devices 0 to 3 on slice 0 and devices 4 to 7 on slice 1."""
  return device.id // 4


def _reshape_devices(mesh_shape, dcn_mesh_shape, devices, **kwargs):
  """Stands in for create_hybrid_device_mesh, which needs TPU slices."""
  del kwargs  # Unused.
  shape = [i * d for i, d in zip(mesh_shape, dcn_mesh_shape)]
  return np.array(devices).reshape(shape)


def _tiny_config() -> train_cfg.TrainConfig:
  return pw.load_config(os.path.join(pw.MODEL_DIR, "configs", "tiny.py"))


def _trainers_sharding() -> transformer_cfg.ShardingConfig:
  """Calls ShardingConfig.fsdp_tp_sharding as the trainer does."""
  return transformer_cfg.ShardingConfig.fsdp_tp_sharding(
      fsdp_axis_name="fsdp", tensor_parallel_axis_name="tensor"
  )


class MakeMeshTest(parameterized.TestCase):

  def _use_two_slices(self) -> mock.MagicMock:
    self.enter_context(
        mock.patch.object(multislice, "slice_index", _two_slices)
    )
    return self.enter_context(
        mock.patch.object(
            mesh_utils,
            "create_hybrid_device_mesh",
            autospec=True,
            side_effect=_reshape_devices,
        )
    )

  @parameterized.named_parameters(*_AXIS_TYPES)
  def test_one_slice_builds_the_mesh_jax_builds(
      self, axis_types, expected_types
  ):
    mesh = multislice.make_mesh(
        (4, 2), ("fsdp", "tensor"), axis_types=axis_types
    )
    stock = jax.make_mesh((4, 2), ("fsdp", "tensor"), axis_types=axis_types)
    self.assertEqual(mesh.shape, stock.shape)
    self.assertEqual(mesh.axis_types, expected_types)
    self.assertEqual(stock.axis_types, expected_types)
    np.testing.assert_array_equal(mesh.devices, stock.devices)

  @parameterized.named_parameters(
      ("first_axis", (8, 1), [4, 1], [2, 1]),
      ("second_axis", (1, 8), [1, 4], [1, 2]),
      ("first_divisible_axis", (2, 4), [1, 4], [2, 1]),
  )
  def test_two_slices_split_the_first_divisible_axis(self, sizes, ici, dcn):
    hybrid = self._use_two_slices()
    mesh = multislice.make_mesh(sizes, ("a", "b"))
    hybrid.assert_called_once()
    self.assertEqual(list(hybrid.call_args.args[0]), ici)
    self.assertEqual(list(hybrid.call_args.args[1]), dcn)
    self.assertEqual(mesh.devices.shape, sizes)

  @parameterized.named_parameters(*_AXIS_TYPES)
  def test_two_slices_keep_the_axis_types(self, axis_types, expected_types):
    self._use_two_slices()
    mesh = multislice.make_mesh((8, 1), ("a", "b"), axis_types=axis_types)
    self.assertEqual(mesh.axis_types, expected_types)

  @parameterized.named_parameters(
      ("tpu_v5_lite", "TPU v5 lite", True),
      ("tpu_v5e", "TPU v5e", True),
      ("tpu_v6_lite", "TPU v6 lite", False),
      ("cpu", "cpu", False),
  )
  def test_two_slices_split_physical_axes_where_jax_make_mesh_does(
      self, device_kind, allowed
  ):
    hybrid = self.enter_context(
        mock.patch.object(
            mesh_utils,
            "create_hybrid_device_mesh",
            autospec=True,
            return_value=np.array(jax.devices()).reshape(8, 1),
        )
    )
    # Two slices of TPUs, with the only two attributes that make_mesh reads.
    tpus = [
        mock.Mock(
            spec=["slice_index", "device_kind"],
            slice_index=i // 4,
            device_kind=device_kind,
        )
        for i in range(8)
    ]
    multislice.make_mesh((8, 1), ("a", "b"), devices=tpus)
    self.assertIs(hybrid.call_args.kwargs["allow_split_physical_axes"], allowed)

  def test_two_slices_need_an_axis_that_divides_evenly(self):
    self._use_two_slices()
    with self.assertRaisesRegex(ValueError, "divides evenly over 2 slices"):
      multislice.make_mesh((1, 1), ("a", "b"))

  def test_apply_replaces_jax_make_mesh(self):
    self.enter_context(mock.patch.object(jax, "make_mesh", jax.make_mesh))
    multislice.apply()
    self.assertIs(jax.make_mesh, multislice.make_mesh)


class AddDataAxisTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    # Restore the example's functions after each test, and forget the copies
    # that add_data_axis() saves.
    for owner, name in (
        (train_cfg.TrainConfig, "get_mesh_shape"),
        (transformer_cfg.ShardingConfig, "fsdp_tp_sharding"),
    ):
      self.enter_context(mock.patch.object(owner, name, vars(owner)[name]))
    self.enter_context(
        mock.patch.dict(
            multislice._stock_trainer_functions,  # pylint: disable=protected-access
            clear=True,
        )
    )
    self.enter_context(
        mock.patch.object(multislice, "num_slices", return_value=2)
    )

  def test_the_mesh_gets_one_data_entry_per_slice(self):
    multislice.add_data_axis()
    config = _tiny_config().replace(**multislice.DATA_AXIS_OVERRIDES)
    self.assertEqual(config.get_mesh_shape(16), (2, 8, 1))

  def test_a_mesh_without_the_data_axis_keeps_its_shape(self):
    multislice.add_data_axis()
    self.assertEqual(_tiny_config().get_mesh_shape(16), (16, 1))

  def test_the_batch_of_every_activation_spans_data_and_fsdp(self):
    multislice.add_data_axis()
    sharding = _trainers_sharding()
    batch = ("data", "fsdp")
    self.assertEqual(sharding.act_btd, jax.P(batch, None, "tensor"))
    self.assertEqual(sharding.act_btf, jax.P(batch, None, "tensor"))
    self.assertEqual(sharding.act_btnh, jax.P(batch, None, "tensor", None))
    self.assertEqual(
        sharding.act_sbtnh, jax.P(None, batch, None, "tensor", None)
    )
    self.assertEqual(sharding.fsdp_axis_name, batch)

  def test_the_parameters_keep_the_examples_sharding(self):
    stock = _trainers_sharding()
    multislice.add_data_axis()
    activations = ("act_btd", "act_btf", "act_btnh", "act_sbtnh")
    self.assertEqual(
        dataclasses.replace(
            _trainers_sharding(),
            fsdp_axis_name=stock.fsdp_axis_name,
            **{name: getattr(stock, name) for name in activations},
        ),
        stock,
    )

  def test_sampling_keeps_the_examples_sharding(self):
    stock = transformer_cfg.ShardingConfig.fsdp_tp_sharding(is_sampling=True)
    multislice.add_data_axis()
    self.assertEqual(
        transformer_cfg.ShardingConfig.fsdp_tp_sharding(is_sampling=True),
        stock,
    )

  def test_a_second_call_changes_nothing(self):
    multislice.add_data_axis()
    multislice.add_data_axis()
    config = _tiny_config().replace(**multislice.DATA_AXIS_OVERRIDES)
    self.assertEqual(config.get_mesh_shape(16), (2, 8, 1))
    self.assertEqual(_trainers_sharding().fsdp_axis_name, ("data", "fsdp"))


if __name__ == "__main__":
  absltest.main()
