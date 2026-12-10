import unittest
from types import SimpleNamespace

import torch
from transformers import PretrainedConfig
from transformers.cache_utils import StaticCache

from qwen_tts.inference.talker_cache import with_growing_cache


class CpuTalkerGraph:
    """Exercise the graph wrapper with actual cache layers and CPU writes."""

    def __init__(self, model, config, device, dtype, max_seq_len):
        self.model = model
        self.device = device
        self.dtype = dtype
        self.max_seq_len = max_seq_len
        self.static_cache = StaticCache(config, max_cache_len=max_seq_len)

    def capture(self, prefill_len, num_warmup):
        if not self.static_cache.is_initialized:
            self.static_cache.early_initialization(1, 2, 2, self.dtype, torch.device(self.device))
        # The CUDA warm-up writes into its position before replay.
        entry = torch.full((1, 2, 1, 2), -999.0, dtype=self.dtype, device=self.device)
        self.run(entry, prefill_len)

    def prefill_kv(self, past_key_values):
        for index in range(len(self.static_cache.layers)):
            keys, values = past_key_values[index]
            length = keys.shape[-2]
            self.static_cache.update(keys, values, index, {"cache_position": torch.arange(length)})
        return length

    def set_generation_state(self, attention_mask, rope_deltas):
        self.attention_mask = attention_mask
        self.rope_deltas = rope_deltas

    def run(self, input_embeds, position):
        self.static_cache.update(input_embeds, -input_embeds, 0, {"cache_position": torch.tensor([position])})


class GrowingTalkerCacheTest(unittest.TestCase):
    def test_promotion_preserves_request_state_and_short_cache_shares_storage(self):
        config = PretrainedConfig(num_hidden_layers=1, num_attention_heads=2, hidden_size=4,
                                  attn_implementation="sdpa")
        model = SimpleNamespace(config=config)
        graph = CpuTalkerGraph(model, config, device="cpu", dtype=torch.float32, max_seq_len=2048)
        cache = with_growing_cache(graph)

        # Leave the final slot for a decode step so growth copies both prefill
        # and generated entries.
        keys = torch.arange(2 * 255 * 2, dtype=torch.float32).reshape(1, 2, 255, 2)
        values = -keys - 5
        self.assertEqual(cache.prefill_kv([(keys, values)]), 255)
        self.assertEqual(cache.static_cache.layers[0].max_cache_len, 256)
        short_graph = cache._active
        short_layer = cache.static_cache.layers[0]
        mask = torch.ones(1, 255, dtype=torch.bool)
        mask[:, :2] = False
        rope_deltas = torch.tensor([[-2]])
        cache.set_generation_state(mask, rope_deltas)

        last_short_token = torch.full((1, 2, 1, 2), 115.0)
        first_long_token = torch.full_like(last_short_token, 212.0)
        cache.run(last_short_token, 255)
        cache.run(first_long_token, 256)

        self.assertIs(cache.attention_mask, mask)
        torch.testing.assert_close(cache.rope_deltas, rope_deltas)
        long_layer = cache.static_cache.layers[0]
        self.assertEqual(long_layer.max_cache_len, 512)
        self.assertEqual(long_layer.keys.untyped_storage().data_ptr(), long_layer.values.untyped_storage().data_ptr())
        self.assertEqual(long_layer.values.storage_offset(), long_layer.keys.numel())
        expected_keys = torch.cat((keys, last_short_token, first_long_token), dim=2)
        expected_values = torch.cat((values, -last_short_token, -first_long_token), dim=2)
        torch.testing.assert_close(long_layer.keys[:, :, :257], expected_keys)
        torch.testing.assert_close(long_layer.values[:, :, :257], expected_values)

        new_keys = torch.full_like(keys, 58.0)
        self.assertEqual(cache.prefill_kv([(new_keys, -new_keys)]), 255)
        self.assertIs(cache._active, short_graph)
        self.assertIs(cache.static_cache.layers[0], short_layer)
        for short, long in ((short_layer.keys, long_layer.keys), (short_layer.values, long_layer.values)):
            self.assertEqual(short.untyped_storage().data_ptr(), long.untyped_storage().data_ptr())
        torch.testing.assert_close(long_layer.keys[:, :, :255], new_keys)
        # A shared-prefix request must leave positions outside that prefix intact.
        torch.testing.assert_close(long_layer.keys[:, :, 256:257], first_long_token)

        cache.set_generation_state(None, torch.zeros_like(rope_deltas))
        cache.run(last_short_token, 255)
        cache.run(first_long_token, 256)
        self.assertIs(cache.static_cache.layers[0], long_layer)
        self.assertIsNone(cache.attention_mask)
        torch.testing.assert_close(cache.rope_deltas, torch.zeros_like(rope_deltas))
        torch.testing.assert_close(long_layer.keys[:, :, :255], new_keys)

    def test_larger_growth_copies_prefix_and_retires_old_graphs(self):
        config = PretrainedConfig(num_hidden_layers=1, num_attention_heads=2, hidden_size=4,
                                  attn_implementation="sdpa")
        model = SimpleNamespace(config=config)
        cache = with_growing_cache(CpuTalkerGraph(model, config, "cpu", torch.float32, 2048))
        keys = torch.arange(2 * 1025 * 2, dtype=torch.float32).reshape(1, 2, 1025, 2)
        cache.prefill_kv([(keys[:, :, :511], -keys[:, :, :511])])
        mask = torch.tensor([[False, True]])
        rope_deltas = torch.tensor([[-4]])
        cache.set_generation_state(mask, rope_deltas)

        for position in range(511, 1025):
            cache.run(keys[:, :, position:position + 1], position)
            if position in (512, 1024):
                layer = cache.static_cache.layers[0]
                expected = keys[:, :, :position + 1]
                self.assertEqual(layer.max_cache_len, 2 * position)
                self.assertEqual(set(cache._graphs), {2 * position})
                torch.testing.assert_close(layer.keys[:, :, :position + 1], expected)
                torch.testing.assert_close(layer.values[:, :, :position + 1], -expected)
                self.assertIs(cache.attention_mask, mask)
                torch.testing.assert_close(cache.rope_deltas, rope_deltas)
