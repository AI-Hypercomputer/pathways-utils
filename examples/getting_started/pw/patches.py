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
#
# compute_attention_masks is adapted from examples/gemma/sampler.py in
# https://github.com/google/flax at commit
# 4c4412413a50ee1edf60922433899f84f636eba5. Copyright 2024 The Flax Authors.
# Licensed under the Apache License, Version 2.0.

"""Runtime fixes for two bugs in the example's sampler.

The trainer samples text at every evaluation, and pw/main.py evaluates at the
last step unless --eval_every says otherwise. Under the trainer's mesh, whose
axes are Explicit with the batch sharded over 'fsdp', the sampler fails twice.
The bugs aren't specific to Pathways: tests/sampler_canary_test.py reproduces
both on CPU devices. Fixing them at runtime keeps the example unchanged.
"""

from typing import Any

import jax
import jax.numpy as jnp
import sampler  # Flax Gemma example.

_STOCK_INIT_SAMPLE_STATE = sampler.Sampler.init_sample_state


def compute_attention_masks(
    time_step: jax.Array, seq_len: int, input_mask: jax.Array
) -> jax.Array:
  """Computes the sampler's attention mask and keeps the batch sharding.

  This is the sampler's _compute_attention_masks with one line changed. The
  sampler pads the input mask with `jnp.zeros(...).at[:, :n].set(mask)`. Under
  the trainer's mesh, the zeros are replicated and the mask is sharded, and the
  update fails with "Incompatible types for broadcasting: input
  type=bool[8@fsdp,34] and requested type=bool[8,34]". jnp.pad pads the
  unsharded axis and keeps the batch sharding.

  Args:
    time_step: The current decoding step.
    seq_len: The length of the cache.
    input_mask: The prompt's padding mask, of shape (batch, length).

  Returns:
    The attention mask, of shape (batch, 1, seq_len).
  """
  batch_size = input_mask.shape[0]
  batch_time_step = jnp.full((batch_size, 1), time_step, dtype=jnp.uint32)
  causal_padding = jnp.greater(
      jnp.expand_dims(jnp.arange(seq_len), 0), batch_time_step
  )
  max_seq_len = min(input_mask.shape[-1], seq_len)
  input_mask = jax.lax.dynamic_slice(
      input_mask,
      (0, jnp.maximum(time_step - seq_len + 1, 0)),
      (batch_size, max_seq_len),
  )
  # The changed line.
  input_mask = jnp.pad(input_mask, ((0, 0), (0, seq_len - max_seq_len)))
  causal_padding = jnp.logical_or(causal_padding, input_mask)
  attention_mask = causal_padding[:, jnp.newaxis, :].astype(jnp.bool_)
  return ~attention_mask


def init_sample_state(
    self: sampler.Sampler,
    *args: Any,
    data_sharding: jax.sharding.NamedSharding | None = None,
    **kwargs: Any,
) -> Any:
  """Initializes the sampling state, sharding its logits buffer like the logits.

  The sampler keeps each step's logits in a buffer that is sharded over the
  batch only. The model gives its logits the sharding act_btd of its sharding
  config, which also shards the vocabulary axis over 'tensor'. Writing them
  into the buffer fails with the same "Incompatible types for broadcasting"
  error as the mask. return_logits=False doesn't avoid it, because the sampler
  asserts that the buffer exists either way.

  Args:
    self: The sampler.
    *args: Positional arguments of Sampler.init_sample_state.
    data_sharding: The sharding of the batch, which the sampler passes by
      keyword.
    **kwargs: The other keyword arguments of Sampler.init_sample_state.

  Returns:
    The sampling state.
  """
  state = _STOCK_INIT_SAMPLE_STATE(
      self, *args, data_sharding=data_sharding, **kwargs
  )
  if data_sharding is None:
    return state
  sharding = jax.sharding.NamedSharding(
      data_sharding.mesh, self.transformer.shd_config.act_btd
  )
  return state.replace(
      logits_buffer=jax.device_put(state.logits_buffer, sharding)
  )


def apply() -> None:
  """Installs both fixes in the example's sampler."""
  sampler._compute_attention_masks = (  # pylint: disable=protected-access
      compute_attention_masks
  )
  sampler.Sampler.init_sample_state = init_sample_state
