from __future__ import annotations

import base64
from threading import Event
import unittest

from fastapi.testclient import TestClient

from streaming_lora_service.app.models import ContinuousAudioStep, ContinuousText
from streaming_lora_service.app.qwen_compat_ws import QwenRealtimeProtocolAdapter
from streaming_lora_service.app.runtime_session import CONTINUOUS_TEXT_LIMIT, stable_phrase_length
from streaming_lora_service.app.server import create_app
from streaming_lora_service.tests.test_server_smoke import FakeService


class ContinuousService(FakeService):
    supports_continuous_input = True

    def __init__(self) -> None:
        super().__init__()
        self.step_entered = Event()
        self.release_step = Event()
        self.snapshots: list[ContinuousText] = []
        self.starts = 0

    def create_protocol_adapter(self):
        return QwenRealtimeProtocolAdapter(
            voice_registry=self.voice_registry, continuous_synthesize_callback=self.open_continuous
        )

    def open_continuous(self, session):
        self.starts += 1

        def advance(source):
            if source is not None:
                self.snapshots.append(source)
                return ContinuousAudioStep(
                    audio_bytes=b"\x01\x00",
                    needs_input=not source.finished,
                    finish_reason="eos" if source.finished else None,
                )
            raise AssertionError("Called a step while waiting for input")

        return advance


class BlockingContinuousService(ContinuousService):
    def open_continuous(self, session):
        advance = super().open_continuous(session)

        def blocking_advance(source):
            if not self.snapshots:
                self.step_entered.set()
                if not self.release_step.wait(3):
                    raise RuntimeError("WebSocket did not handle the append during inference")
            return advance(source)

        return blocking_advance


class ContinuousRealtimeTests(unittest.TestCase):
    def connect_continuous(self, client):
        connection = client.websocket_connect("/api-ws/v1/realtime")
        ws = connection.__enter__()
        self.addCleanup(connection.__exit__, None, None, None)
        created = ws.receive_json()["session"]
        self.assertIs(created["capabilities"]["continuous_text_to_audio"], True)
        ws.send_json({
            "type": "session.update",
            "session": {"model": created["model"], "voice": created["voice"], "continuous": True},
        })
        self.assertTrue(ws.receive_json()["session"]["continuous"])
        return ws

    def test_http_health_advertises_continuous_text_to_audio(self):
        client = TestClient(create_app(service=ContinuousService()))
        self.assertIs(client.get("/healthz").json()["capabilities"]["continuous_text_to_audio"], True)

    def read_through(self, ws, event_type):
        events = []
        while True:
            event = ws.receive_json()
            events.append(event)
            if event["type"] == event_type:
                return events
            self.assertNotEqual(event["type"], "error", event)

    def test_append_is_received_while_pcm_is_being_generated_and_eof_flushes_tail(self):
        service = BlockingContinuousService()
        ws = self.connect_continuous(TestClient(create_app(service=service)))
        self.addCleanup(service.release_step.set)
        ws.send_json({"type": "input_text_buffer.append", "text": "先试一下，"})
        initial = self.read_through(ws, "response.content_part.added")
        response_id = initial[-1]["response_id"]
        self.assertTrue(service.step_entered.wait(2))

        ws.send_json({"type": "input_text_buffer.append", "text": "数值是 3."})
        ws.send_json({"type": "input_text_buffer.append", "text": "14 kg。Open"})
        committed = ws.receive_json()
        self.assertEqual(committed["type"], "input_text_buffer.committed")
        self.assertEqual(committed["text"], "数值是 3.14 kg。")
        service.release_step.set()
        first_pcm = ws.receive_json()
        self.assertEqual(first_pcm["type"], "response.audio.delta")
        self.assertEqual(first_pcm["response_id"], response_id)
        self.assertEqual(base64.b64decode(first_pcm["delta"]), b"\x01\x00")

        ws.send_json({"type": "input_text_buffer.append", "text": "AI"})
        ws.send_json({"type": "session.finish"})
        final = self.read_through(ws, "session.finished")
        self.assertEqual([e["text"] for e in final if e["type"] == "input_text_buffer.committed"], ["OpenAI"])
        response = next(e["response"] for e in final if e["type"] == "response.done")
        self.assertEqual(response["id"], response_id)
        self.assertEqual(response["usage"]["characters"], len("先试一下，数值是 3.14 kg。OpenAI"))
        self.assertEqual(service.starts, 1)
        self.assertEqual(service.snapshots[-1], ContinuousText("先试一下，数值是 3.14 kg。OpenAI", True))

    def test_clear_and_rejected_append_leave_accepted_prefix_and_voice_intact(self):
        service = ContinuousService()
        ws = self.connect_continuous(TestClient(create_app(service=service)))
        ws.send_json({"type": "input_text_buffer.append", "text": "你好呀。待清空"})
        self.read_through(ws, "response.audio.delta")
        ws.send_json({"type": "input_text_buffer.clear"})
        self.assertEqual(ws.receive_json()["type"], "input_text_buffer.cleared")
        ws.send_json({"type": "input_text_buffer.append", "text": "x" * CONTINUOUS_TEXT_LIMIT})
        self.assertIn("exceeds", ws.receive_json()["error"]["message"])
        ws.send_json({"type": "session.update", "session": {
            "model": service.public_model_alias, "voice": service.default_voice_alias,
        }})
        self.assertIn("fixed", ws.receive_json()["error"]["message"])
        ws.send_json({"type": "input_text_buffer.append", "text": "新尾部"})
        ws.send_json({"type": "session.finish"})
        self.read_through(ws, "session.finished")
        self.assertEqual(service.snapshots, [ContinuousText("你好呀。", False), ContinuousText("你好呀。新尾部", True)])

    def test_fallback_word_boundary_retains_partial_english_and_number_unit(self):
        boundary = lambda text: stable_phrase_length(text, word_boundary_threshold=5)
        self.assertEqual(boundary("The weight is 3.14 kg"), len("The weight "))
        self.assertEqual(boundary("The weight is 3.14 kg today"), len("The weight is 3.14 kg "))
        self.assertEqual(boundary("Temperature is 3."), len("Temperature "))
        self.assertEqual(boundary("Dr. "), 0)
        self.assertEqual(boundary("你好，世界"), len("你好，"))
        self.assertEqual(boundary("金额是１，２３４"), 0)

    def test_legacy_backend_rejects_continuous_instead_of_splitting_the_response(self):
        service = FakeService()
        adapter = service.create_protocol_adapter()
        adapter.open_connection(service.build_initial_session_options())
        events = adapter.handle_event({
            "type": "session.update",
            "session": {"model": service.public_model_alias, "voice": service.default_voice_alias, "continuous": True},
        })
        self.assertEqual(events[0]["type"], "error")
        self.assertIn("requires the native backend", events[0]["error"]["message"])
