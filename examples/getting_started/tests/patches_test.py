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

"""The sampler fixes let the example's sampler run under the trainer's mesh."""

# The fixes replace a private function of the example's sampler.
# pylint: disable=protected-access

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from pw import multislice
from pw import patches
import sampler  # Flax Gemma example.
import train_cfg  # Flax Gemma example.
import transformer  # Flax Gemma example.
import transformer_cfg  # Flax Gemma example.

jax.config.update("jax_platforms", "cpu")
jax.config.update("jax_num_cpu_devices", 8)

_STOCK_COMPUTE_ATTENTION_MASKS = sampler._compute_attention_masks
_PROMPTS = ("Paris is a", "Flax is a", "abc")


def _explicit_mesh(sizes, names) -> jax.sharding.Mesh:
  return jax.make_mesh(
      sizes, names, axis_types=(jax.sharding.AxisType.Explicit,) * len(sizes)
  )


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


def _sample(mesh: jax.sharding.Mesh, batch_axes) -> sampler.SamplerOutput:
  """Samples _PROMPTS as the trainer does, with a tiny model.

  The model takes its sharding from ShardingConfig.fsdp_tp_sharding, as the
  trainer's does, so multislice.add_data_axis() changes it too.

  Args:
    mesh: The trainer's mesh.
    batch_axes: The mesh axes of the batch: the config's data_sharding.

  Returns:
    The sampler's output.
  """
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
    return sampler.Sampler(vocab=_Vocab(), cache_size=32)(
        list(_PROMPTS),
        total_generation_steps=4,
        echo=True,
        transformer=nnx.view(model, deterministic=True),
        data_sharding=jax.sharding.NamedSharding(mesh, jax.P(batch_axes)),
    )


class ComputeAttentionMasksTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("first_step", 0, 8, 5),
      ("prompt_shorter_than_the_cache", 3, 8, 5),
      ("time_step_past_the_prompt", 6, 8, 5),
      ("prompt_longer_than_the_cache", 9, 4, 6),
  )
  def test_matches_the_sampler_without_sharding(
      self, time_step, seq_len, prompt_len
  ):
    mask = jnp.asarray(np.random.default_rng(0).random((2, prompt_len)) > 0.5)
    np.testing.assert_array_equal(
        patches.compute_attention_masks(time_step, seq_len, mask),
        _STOCK_COMPUTE_ATTENTION_MASKS(time_step, seq_len, mask),
    )

  def test_keeps_the_batch_sharding_of_the_trainers_mesh(self):
    mesh = _explicit_mesh((8,), ("fsdp",))
    mask = jax.device_put(
        np.ones((8, 5), bool), jax.sharding.NamedSharding(mesh, jax.P("fsdp"))
    )
    with jax.set_mesh(mesh):
      masks = patches.compute_attention_masks(3, 8, mask)
    self.assertEqual(masks.shape, (8, 1, 8))
    self.assertEqual(masks.sharding.spec, jax.P("fsdp", None, None))


class SamplerTest(absltest.TestCase):
  """Runs the example's sampler with both fixes, as the trainer does."""

  def setUp(self):
    super().setUp()
    # Restore what the fixes and add_data_axis() replace after each test.
    for owner, name in (
        (sampler, "_compute_attention_masks"),
        (sampler.Sampler, "init_sample_state"),
        (train_cfg.TrainConfig, "get_mesh_shape"),
        (transformer_cfg.ShardingConfig, "fsdp_tp_sharding"),
    ):
      self.enter_context(mock.patch.object(owner, name, vars(owner)[name]))
    self.enter_context(
        mock.patch.dict(multislice._stock_trainer_functions, clear=True)
    )
    patches.apply()

  def test_samples_under_the_mesh_of_one_slice(self):
    # The trainer's mesh, with tensor parallelism.
    output = _sample(_explicit_mesh((4, 2), ("fsdp", "tensor")), "fsdp")
    self.assertLen(output.text, len(_PROMPTS))

  def test_samples_under_the_mesh_with_a_data_axis(self):
    # The mesh of two slices of four devices, with tensor parallelism.
    multislice.add_data_axis()
    axes = multislice.DATA_AXIS_OVERRIDES
    output = _sample(
        _explicit_mesh((2, 2, 2), axes["mesh_axes"]), axes["data_sharding"]
    )
    self.assertLen(output.text, len(_PROMPTS))


class ApplyTest(absltest.TestCase):

  def test_installs_both_fixes(self):
    self.enter_context(
        mock.patch.object(
            sampler, "_compute_attention_masks", _STOCK_COMPUTE_ATTENTION_MASKS
        )
    )
    self.enter_context(
        mock.patch.object(
            sampler.Sampler,
            "init_sample_state",
            sampler.Sampler.init_sample_state,
        )
    )
    patches.apply()
    self.assertIs(
        sampler._compute_attention_masks, patches.compute_attention_masks
    )
    self.assertIs(sampler.Sampler.init_sample_state, patches.init_sample_state)


if __name__ == "__main__":
  absltest.main()
