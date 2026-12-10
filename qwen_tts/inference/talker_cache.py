"""Use the smallest CUDA graph cache that can hold the active sequence."""

import torch
from transformers.cache_utils import StaticLayer


def with_growing_cache(graph):
    """Keep the backend's original graph for unsupported cache layouts."""
    if (graph.max_seq_len <= 256 or graph.model.config._attn_implementation != "sdpa"
            or not all(type(layer) is StaticLayer for layer in graph.static_cache.layers)):
        return graph
    return GrowingTalkerCache(graph)


class GrowingTalkerCache:
    def __init__(self, template):
        self.max_seq_len = template.max_seq_len
        self._model = template.model
        self._device = template.device
        self._dtype = template.dtype
        self._graph_type = type(template)
        config = self._model.config
        self._num_heads = getattr(config, "num_key_value_heads", config.num_attention_heads)
        self._head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self._graphs = {}
        self._bank = None
        self._active = template
        self._attention_mask = None

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_active"), name)

    def _select(self, position, num_warmup=3, *, preserve_prefix=False):
        capacity = min(self.max_seq_len, max(256, 1 << position.bit_length()))
        graph = self._graphs.get(capacity)
        if graph is None:
            graph = self._graph_type(self._model, self._model.config, device=self._device,
                                     dtype=self._dtype, max_seq_len=capacity)
            self._bind_cache(graph, position if preserve_prefix else 0)
            # Warm-up writes at position, outside any migrated prefix.
            graph.capture(min(position, capacity - 1), num_warmup)
            self._graphs[capacity] = graph
        self._active = graph
        return graph

    def _bind_cache(self, graph, prefix_length):
        layers = graph.static_cache.layers
        capacity = graph.max_seq_len
        if self._bank is None or capacity > self._bank.size(-2):
            # Reserve the 512-slot bank up front while capturing the faster
            # 256-slot shape. Its first promotion keeps the short graph alive
            # so a later short request can reuse it without another capture.
            # A single allocation lets larger promotions release the old bank.
            storage_length = max(capacity, min(512, self.max_seq_len))
            bank = torch.zeros((len(layers), 2, 1, self._num_heads, storage_length, self._head_dim),
                               dtype=self._dtype, device=self._device)
            if prefix_length:
                bank[..., :prefix_length, :].copy_(self._bank[..., :prefix_length, :])
            self._bank = bank
            if self._graphs:
                # Drop the old graph pools before capture allocates another.
                # The prefix copy was enqueued before the old storage was freed.
                self._graphs.clear()
                self._active = graph

        for layer, entries in zip(layers, self._bank[..., :capacity, :]):
            layer.keys, layer.values = entries.unbind(0)
            layer.max_batch_size, layer.num_heads, _, layer.head_dim = layer.keys.shape
            layer.dtype, layer.device = layer.keys.dtype, layer.keys.device
            torch._dynamo.mark_static_address(layer.keys)
            torch._dynamo.mark_static_address(layer.values)
            layer.is_initialized = True

    def capture(self, prefill_len=100, num_warmup=3):
        self._select(prefill_len, num_warmup)

    def prefill_kv(self, past_key_values):
        prefill_len = past_key_values[0][0].shape[2]
        return self._select(prefill_len).prefill_kv(past_key_values)

    def set_generation_state(self, attention_mask, rope_deltas):
        self._attention_mask = attention_mask
        self._active.set_generation_state(attention_mask, rope_deltas)

    def run(self, input_embeds, position):
        if position == self._active.max_seq_len:
            rope_deltas = self._active.rope_deltas
            graph = self._select(position, preserve_prefix=True)
            graph.set_generation_state(self._attention_mask, rope_deltas)
        return self._active.run(input_embeds, position)

    def reset(self, prefill_len):
        self._select(prefill_len).reset(prefill_len)
