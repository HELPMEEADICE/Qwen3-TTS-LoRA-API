"""Use the smallest CUDA graph cache that can hold the active sequence."""

from copy import copy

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
        self._graphs = {}
        self._backing = None
        self._active = template
        self._attention_mask = None

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_active"), name)

    def _select(self, position, num_warmup=3):
        capacity = min(self.max_seq_len, max(256, 1 << position.bit_length()))
        if capacity in self._graphs:
            return self._graphs[capacity]

        graph = self._graph_type(self._model, self._model.config, device=self._device,
                                 dtype=self._dtype, max_seq_len=capacity)
        backing = self._backing
        if backing is not None and capacity < backing.max_seq_len:
            # Reuse the backing storage after growth. Capture gets its own mask
            # and positions, while layer updates address the same prefix slots.
            layers = []
            for layer in backing.static_cache.layers:
                view = copy(layer)
                view.max_cache_len = capacity
                view.keys = layer.keys[:, :, :capacity]
                view.values = layer.values[:, :, :capacity]
                layers.append(view)
            graph.static_cache.layers = layers

        graph.capture(min(position, capacity - 1), num_warmup)
        return graph

    def _activate(self, graph):
        grew = self._backing is not None and graph.max_seq_len > self._backing.max_seq_len
        if self._backing is None or grew:
            # The old captured graphs refer to the previous allocation. Rebuild
            # their smaller views on demand so two KV banks cannot stay resident.
            self._backing = graph
            self._graphs.clear()
        self._graphs[graph.max_seq_len] = graph
        self._active = graph
        if grew:
            # Release the previous CUDA graph's unused allocator segments at
            # the growth boundary, instead of leaving them reserved indefinitely.
            with torch.cuda.device(self._device):
                torch.cuda.empty_cache()

    def capture(self, prefill_len=100, num_warmup=3):
        self._activate(self._select(prefill_len, num_warmup))

    def prefill_kv(self, past_key_values):
        prefill_len = past_key_values[0][0].shape[2]
        graph = self._select(prefill_len)
        result = graph.prefill_kv(past_key_values)
        self._activate(graph)
        return result

    def set_generation_state(self, attention_mask, rope_deltas):
        self._attention_mask = attention_mask
        self._active.set_generation_state(attention_mask, rope_deltas)

    def run(self, input_embeds, position):
        if position == self._active.max_seq_len:
            previous = self._active
            graph = self._select(position)
            if graph.max_seq_len > self._backing.max_seq_len:
                graph.prefill_kv(previous.static_cache)
            graph.set_generation_state(self._attention_mask, previous.rope_deltas)
            del previous
            self._activate(graph)
        return self._active.run(input_embeds, position)

    def reset(self, prefill_len):
        graph = self._select(prefill_len)
        graph.reset(prefill_len)
        self._activate(graph)
