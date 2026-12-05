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

"""Canaries for the two sampler bugs that pw/patches.py fixes.

Without the fixes, the sampler of the pinned Flax Gemma example fails under the
trainer's mesh, on CPU devices too. If a test here fails, the pinned example
(or JAX) no longer has the bug, so drop the matching patch.
"""

# The canaries call and restore a private function of the example's sampler.
# pylint: disable=protected-access

from unittest import mock

from absl.testing import absltest
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from pw import patches
import sampler  # Flax Gemma example.
import transformer  # Flax Gemma example.
import transformer_cfg  # Flax Gemma example.

jax.config.update("jax_platforms", "cpu")
jax.config.update("jax_num_cpu_devices", 8)


class _Vocab:
  """The SentencePiece calls of the sampler, over 128 token ids."""

  def pad_id(self) -> int:
    return 0

  def eos_id(self) -> int:
    return 1

  def bos_id(self) -> int:
    return 2

  def EncodeAsIds(self, text: str) -> list[int]:  # pylint: disable=invalid-name
    return [3 + ord(c) % 120 for c in text]

  def DecodeIds(self, ids: list[int]) -> str:  # pylint: disable=invalid-name
    return "".join(chr(ord("a") + i % 26) for i in ids)


def _trainers_mesh() -> jax.sharding.Mesh:
  """The trainer's mesh on 8 devices, with tensor parallelism."""
  return jax.make_mesh(
      (4, 2),
      ("fsdp", "tensor"),
      axis_types=(jax.sharding.AxisType.Explicit,) * 2,
  )


def _sample_as_the_trainer_does() -> None:
  """Samples text with a tiny model under the trainer's mesh and sharding."""
  mesh = _trainers_mesh()
  config = transformer_cfg.TransformerConfig.from_dict(
      num_layers=2,
      num_embed=128,
      embed_dim=64,
      hidden_dim=128,
      num_heads=4,
      head_dim=16,
      num_kv_heads=1,
      final_logit_softcap=None,
      use_post_attn_norm=False,
      use_post_ffw_norm=False,
      attention_types=(transformer_cfg.AttentionType.GLOBAL,) * 2,
      dtype=jnp.float32,
      shd_config=transformer_cfg.ShardingConfig.fsdp_tp_sharding(
          fsdp_axis_name="fsdp", tensor_parallel_axis_name="tensor"
      ),
  )
  with jax.set_mesh(mesh):
    model = transformer.Transformer(config, rngs=nnx.Rngs(params=0))
    sampler.Sampler(vocab=_Vocab(), cache_size=32)(
        ["Paris is a", "Flax is a", "abc"],
        total_generation_steps=4,
        echo=True,
        transformer=nnx.view(model, deterministic=True),
        data_sharding=jax.sharding.NamedSharding(mesh, jax.P("fsdp")),
    )


class SamplerCanaryTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    # Restore the sampler's functions after each test.
    self.enter_context(
        mock.patch.object(
            sampler,
            "_compute_attention_masks",
            sampler._compute_attention_masks,
        )
    )
    self.enter_context(
        mock.patch.object(
            sampler.Sampler,
            "init_sample_state",
            sampler.Sampler.init_sample_state,
        )
    )

  def test_the_attention_mask_loses_the_batch_sharding(self):
    """patches.compute_attention_masks fixes this bug."""
    mesh = jax.make_mesh(
        (8,), ("fsdp",), axis_types=(jax.sharding.AxisType.Explicit,)
    )
    mask = jax.device_put(
        np.ones((8, 5), bool), jax.sharding.NamedSharding(mesh, jax.P("fsdp"))
    )
    with jax.set_mesh(mesh):
      with self.assertRaisesRegex(
          ValueError, r"Incompatible types for broadcasting: input type=bool\["
      ):
        sampler._compute_attention_masks(3, 8, mask)

  def test_the_sampler_fails_on_the_attention_mask(self):
    """patches.compute_attention_masks fixes this bug."""
    with self.assertRaisesRegex(
        ValueError, r"Incompatible types for broadcasting: input type=bool\["
    ):
      _sample_as_the_trainer_does()

  def test_with_the_mask_fixed_the_sampler_fails_on_the_logits(self):
    """patches.init_sample_state fixes this bug."""
    sampler._compute_attention_masks = patches.compute_attention_masks
    with self.assertRaisesRegex(
        ValueError, r"Incompatible types for broadcasting: input type=float32\["
    ):
      _sample_as_the_trainer_does()


if __name__ == "__main__":
  absltest.main()
