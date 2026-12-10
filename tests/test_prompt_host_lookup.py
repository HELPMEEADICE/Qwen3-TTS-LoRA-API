import unittest
from types import SimpleNamespace

import torch

from qwen_tts.core.models.modeling_qwen3_tts import _PromptTextEmbedding
from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel


class PromptHostLookupTest(unittest.TestCase):
    def test_prompt_ids_follow_embedding_lookup_device(self):
        embedding = _PromptTextEmbedding(4, 3)
        talker = SimpleNamespace(get_text_embeddings=lambda: embedding)
        # The meta device detects an unexpected input transfer without a GPU.
        model = SimpleNamespace(device=torch.device("meta"), talker=talker)
        processor = lambda **_: {"input_ids": torch.tensor([3, 1])}
        wrapper = Qwen3TTSModel(model, processor)

        self.assertTrue(wrapper._tokenize_texts(["test"])[0].is_meta)

        embedding.host_lookup_target = torch.device("cpu")
        ids, = wrapper._tokenize_texts(["test"])
        self.assertEqual(ids.device.type, "cpu")
        torch.testing.assert_close(ids, torch.tensor([[3, 1]]))
        torch.testing.assert_close(embedding(ids), embedding.weight[ids])
