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

"""Meshes that span slices, for the sample's programs and the trainer.

jax.make_mesh doesn't build meshes that span slices. Its error asks for
jax.experimental.mesh_utils.create_hybrid_device_mesh, and on TPU v5e it fails
before that, with an AssertionError that lists every device. make_mesh() takes
the same arguments: on several slices, the first mesh axis that divides evenly
is split across the slices, over the data center network, and the other axes
stay inside each slice, over ICI. apply() puts it in place of jax.make_mesh for
the example's trainer, which builds its own mesh.

Which axis crosses the slices decides what crosses the data center network at
every step. The trainer's own mesh is ('fsdp', 'tensor'), so on its own, every
parameter gather and gradient reduction crosses slices. add_data_axis() and
DATA_AXIS_OVERRIDES add a leading 'data' axis instead: each slice keeps a full
copy of the model, sharded over its own chips, and mostly gradients cross the
slices. pw/main.py uses them unless --slice_axis=fsdp.
"""

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import typing
from typing import Any

from absl import logging
import jax
from jax.experimental import mesh_utils

if typing.TYPE_CHECKING:
  import train_cfg  # Flax Gemma example.
  import transformer_cfg  # Flax Gemma example.

_STOCK_MAKE_MESH = jax.make_mesh
# The device kinds on which jax.make_mesh allows a split of the physical axes:
# TPU v5e. These are the values of the private mesh_utils._TPU_V5_LITE and
# mesh_utils._TPU_V5E.
_SPLIT_PHYSICAL_AXES_DEVICE_KINDS = ("TPU v5 lite", "TPU v5e")

# The trainer's config values that go with add_data_axis().
DATA_AXIS_OVERRIDES: Mapping[str, tuple[str, ...]] = {
    "mesh_axes": ("data", "fsdp", "tensor"),
    "data_sharding": ("data", "fsdp"),
}

# The example's functions that add_data_axis() replaces, saved when it does.
_stock_trainer_functions: dict[str, Callable[..., Any]] = {}


def slice_index(device: jax.Device) -> int:
  """Returns the slice of a device, 0 for devices that don't have one."""
  return getattr(device, "slice_index", 0)


def num_slices() -> int:
  """Returns how many slices the job's devices span."""
  return len({slice_index(d) for d in jax.devices()})


def make_mesh(
    axis_sizes: Sequence[int],
    axis_names: Sequence[str],
    axis_types: tuple[jax.sharding.AxisType, ...] | None = None,
    *,
    devices: Sequence[jax.Device] | None = None,
) -> jax.sharding.Mesh:
  """Builds a mesh like jax.make_mesh does, on one slice or on several.

  Args:
    axis_sizes: The size of each mesh axis.
    axis_names: The name of each mesh axis.
    axis_types: The type of each mesh axis. jax.make_mesh's default, Explicit,
      when None.
    devices: The devices of the mesh. All devices when None.

  Returns:
    A mesh whose first evenly divisible axis spans the slices.

  Raises:
    ValueError: If no axis divides evenly over the slices.
  """
  devices = list(jax.devices() if devices is None else devices)
  slice_count = len({slice_index(d) for d in devices})
  if slice_count == 1:
    return _STOCK_MAKE_MESH(axis_sizes, axis_names, axis_types, devices=devices)
  dcn = [1] * len(axis_sizes)
  for i, size in enumerate(axis_sizes):
    if size % slice_count == 0:
      dcn[i] = slice_count
      break
  else:
    raise ValueError(
        f"No mesh axis of {tuple(axis_sizes)} divides evenly over"
        f" {slice_count} slices."
    )
  ici = [size // d for size, d in zip(axis_sizes, dcn)]
  logging.info(
      "mesh | %d slices: %s split as %s within each slice x %s across slices",
      slice_count,
      dict(zip(axis_names, axis_sizes)),
      ici,
      dcn,
  )
  if axis_types is None:
    axis_types = (jax.sharding.AxisType.Explicit,) * len(axis_sizes)
  device_mesh = mesh_utils.create_hybrid_device_mesh(
      ici,
      dcn,
      devices=devices,
      # Splits physical axes where jax.make_mesh does.
      allow_split_physical_axes=(
          devices[0].device_kind in _SPLIT_PHYSICAL_AXES_DEVICE_KINDS
      ),
  )
  return jax.sharding.Mesh(device_mesh, axis_names, axis_types=axis_types)


def apply() -> None:
  """Makes jax.make_mesh build meshes that span slices."""
  jax.make_mesh = make_mesh


def _get_mesh_shape(
    self: "train_cfg.TrainConfig", num_devices: int
) -> tuple[int, ...]:
  """Returns the mesh shape, with one 'data' entry per slice in front."""
  stock = _stock_trainer_functions["get_mesh_shape"]
  if self.mesh_axes[0] != "data":  # A config without DATA_AXIS_OVERRIDES.
    return stock(self, num_devices)
  slice_count = num_slices()
  return (slice_count, *stock(self, num_devices // slice_count))


def _fsdp_tp_sharding(
    is_sampling: bool = False,
    fsdp_axis_name: str = "fsdp",
    tensor_parallel_axis_name: str = "tp",
) -> "transformer_cfg.ShardingConfig":
  """Returns the example's sharding, with the batch split over 'data' too."""
  config = _stock_trainer_functions["fsdp_tp_sharding"](
      is_sampling=is_sampling,
      fsdp_axis_name=fsdp_axis_name,
      tensor_parallel_axis_name=tensor_parallel_axis_name,
  )
  if is_sampling:  # The example's sampling sharding doesn't split the batch.
    return config
  batch, tp = ("data", fsdp_axis_name), tensor_parallel_axis_name
  return dataclasses.replace(
      config,
      act_btd=jax.P(batch, None, tp),
      act_btf=jax.P(batch, None, tp),
      act_btnh=jax.P(batch, None, tp, None),
      act_sbtnh=jax.P(None, batch, None, tp, None),
      # With a single key and value head, the model takes the batch axes of
      # their activations from this name, so it must name the batch axes. The
      # small kernel of that head is then sharded over both axes too.
      fsdp_axis_name=batch,
  )


def add_data_axis() -> None:
  """Gives the trainer one copy of the model per slice.

  Use it on several slices, with DATA_AXIS_OVERRIDES in the trainer's config:
  the mesh becomes ('data', 'fsdp', 'tensor'), with one 'data' entry per slice.
  The parameters keep the trainer's 'fsdp' sharding, so each slice holds a
  sharded copy of them. The batch dimension of the data and of every activation
  is split over ('data', 'fsdp'). The example hard codes 'fsdp' for both, so
  this replaces two of its functions. Calling it again changes nothing.
  """
  # Imported here so that pw.hello and pw.bench run without the model.
  # pylint: disable=g-import-not-at-top,import-outside-toplevel
  import train_cfg  # Flax Gemma example.
  import transformer_cfg  # Flax Gemma example.
  # pylint: enable=g-import-not-at-top,import-outside-toplevel

  train_config = train_cfg.TrainConfig
  if train_config.get_mesh_shape is not _get_mesh_shape:
    _stock_trainer_functions["get_mesh_shape"] = train_config.get_mesh_shape
    train_config.get_mesh_shape = _get_mesh_shape
  sharding_config = transformer_cfg.ShardingConfig
  if sharding_config.fsdp_tp_sharding is not _fsdp_tp_sharding:
    _stock_trainer_functions["fsdp_tp_sharding"] = (
        sharding_config.fsdp_tp_sharding
    )
    sharding_config.fsdp_tp_sharding = staticmethod(_fsdp_tp_sharding)
