from __future__ import annotations

import base64
from itertools import count
import re
from typing import Any, Callable, Iterable, Iterator

from .models import ContinuousAdvance, ContinuousAudioStep, ContinuousText, PublicVoiceProfile, SessionOptions, SynthesizedAudio
from .runtime_session import RuntimeSession, RuntimeSessionError, stable_phrase_length
from .voice_registry import VoiceRegistry, VoiceRegistryError


class QwenRealtimeProtocolAdapter:
    def __init__(
        self,
        voice_registry: VoiceRegistry,
        *,
        session_factory: Callable[[str, SessionOptions], RuntimeSession] | None = None,
        synthesize_callback: Callable[[RuntimeSession, str], SynthesizedAudio] | None = None,
        stream_synthesize_callback: Callable[[RuntimeSession, str], Iterable[bytes]] | None = None,
        continuous_synthesize_callback: Callable[[RuntimeSession], ContinuousAdvance] | None = None,
        audio_chunker: Callable[[SynthesizedAudio], list[bytes]] | None = None,
        audio_chunk_duration_ms: int = 320,
        auto_commit_chars: int = 80,
        supported_response_formats: tuple[str, ...] = ("pcm",),
        supported_sample_rates: tuple[int, ...] = (24000,),
    ) -> None:
        self.voice_registry = voice_registry
        self._session_factory = session_factory or RuntimeSession
        self._synthesize_callback = synthesize_callback
        self._stream_synthesize_callback = stream_synthesize_callback
        self._continuous_synthesize_callback = continuous_synthesize_callback
        self._continuous_response: tuple[str, str] | None = None
        self._audio_chunker = audio_chunker
        self._audio_chunk_duration_ms = audio_chunk_duration_ms
        self._auto_commit_chars = auto_commit_chars
        self._supported_response_formats = tuple(item.lower() for item in supported_response_formats)
        self._supported_sample_rates = tuple(int(item) for item in supported_sample_rates)
        self._session: RuntimeSession | None = None
        self._session_counter = count(1)
        self._response_counter = count(1)
        self._item_counter = count(1)
        self._punctuation_pattern = re.compile(r"[。！？!?；;\n]$")

    @property
    def current_session(self) -> RuntimeSession | None:
        return self._session

    def open_connection(self, default_options: SessionOptions) -> list[dict[str, Any]]:
        profile = self.voice_registry.resolve(default_options.voice, model=default_options.model)
        if self._session is None:
            session_id = self._next_id("sess", self._session_counter)
            self._session = self._session_factory(session_id, default_options)
        payload = self._session_payload(default_options, profile, self._session.session_id)
        return [
            {
                "event_id": self._next_id("event", self._response_counter),
                "type": "session.created",
                "session": payload,
            }
        ]

    def handle_event(self, event: dict[str, Any]) -> list[dict[str, Any]]:
        return list(self.iter_events(event))

    def iter_events(self, event: dict[str, Any]) -> Iterator[dict[str, Any]]:
        try:
            event_type = event.get("type")
            if not event_type:
                yield self._error("invalid_value", "Missing field: type")
                return

            if event_type == "session.update":
                yield from self._handle_session_update(event)
                return
            if self._session is None:
                yield self._error("invalid_state", "Session has not been initialized")
                return
            if event_type == "input_text_buffer.append":
                text = event.get("text", "")
                if not isinstance(text, str):
                    raise ValueError("text must be a string")
                self._session.append_text(text)
                if self._session.options.continuous:
                    boundary = stable_phrase_length(
                        self._session.state.pending_text_tail,
                        word_boundary_threshold=self._auto_commit_chars,
                    )
                    if boundary:
                        yield from self._iter_commit_events(boundary)
                elif self._session.options.mode == "server_commit" and self._should_auto_commit():
                    yield from self._iter_commit_events()
                return
            if event_type == "input_text_buffer.commit":
                yield from self._iter_commit_events()
                return
            if event_type == "input_text_buffer.clear":
                self._session.clear_pending_text()
                yield {
                    "event_id": self._next_id("event", self._response_counter),
                    "type": "input_text_buffer.cleared",
                }
                return
            if event_type == "session.finish":
                yield from self._iter_finish_events()
                return
            yield self._error("invalid_value", f"Unsupported event type: {event_type}")
        except (RuntimeSessionError, VoiceRegistryError, ValueError) as exc:
            yield self._error("invalid_value", str(exc))

    def _handle_session_update(self, event: dict[str, Any]) -> list[dict[str, Any]]:
        try:
            options = SessionOptions.from_session_update(event.get("session", {}))
            profile = self.voice_registry.resolve(options.voice, model=options.model)
            self._validate_realtime_audio_contract(options)
            if options.continuous and self._continuous_synthesize_callback is None:
                raise ValueError("Continuous input requires the native backend")
            if self._session and (options.continuous or self._session.options.continuous):
                if self._session.state.raw_text_buffer or self._session.state.finished:
                    raise ValueError("Session options are fixed after continuous input begins")
        except Exception as exc:  # pragma: no cover - converted to protocol error response
            return [self._error("invalid_value", str(exc))]

        had_session = self._session is not None
        if self._session is not None:
            session_id = self._session.session_id
        else:
            session_id = self._next_id("sess", self._session_counter)
        self._session = self._session_factory(session_id, options)

        payload = self._session_payload(options, profile, session_id)
        events: list[dict[str, Any]] = []
        if not had_session and event.get("_emit_created", True):
            events.append({"event_id": self._next_id("event", self._response_counter), "type": "session.created", "session": payload})
        events.append({"event_id": self._next_id("event", self._response_counter), "type": "session.updated", "session": payload})
        return events

    def _iter_commit_events(self, length: int | None = None) -> Iterator[dict[str, Any]]:
        assert self._session is not None
        yield from self._iter_generation_events(self._session.commit(length))

    def _iter_generation_events(self, committed_text: str) -> Iterator[dict[str, Any]]:
        assert self._session is not None
        existing_response = self._continuous_response
        if existing_response is None:
            response = (self._next_id("resp", self._response_counter), self._next_id("item", self._item_counter))
            if self._session.options.continuous:
                self._continuous_response = response
        else:
            response = existing_response
        yield {
            "event_id": self._next_id("event", self._response_counter),
            "type": "input_text_buffer.committed",
            "item_id": response[1],
            "text": committed_text,
        }
        if existing_response is None:
            yield from self._iter_response_start(response)
        if self._session.options.continuous:
            return

        if self._stream_synthesize_callback is not None:
            chunks = self._stream_synthesize_callback(self._session, committed_text)
        elif self._synthesize_callback is not None:
            synthesized = self._synthesize_callback(self._session, committed_text)
            chunk_size_bytes = self._chunk_size_bytes(synthesized.sample_rate, synthesized.channels)
            chunks = self._audio_chunker(synthesized) if self._audio_chunker is not None else self._chunk_audio(
                synthesized.audio_bytes, chunk_size_bytes
            )
        else:
            chunks = ()
        for chunk in chunks:
            if chunk:
                yield self._audio_delta(response, chunk)
        yield from self._iter_response_done(response, len(committed_text))

    def _iter_response_start(self, response: tuple[str, str]) -> Iterator[dict[str, Any]]:
        assert self._session is not None
        response_id, item_id = response
        yield {
            "event_id": self._next_id("event", self._response_counter),
            "type": "response.created",
            "response": {
                "id": response_id,
                "object": "realtime.response",
                "conversation_id": "",
                "status": "in_progress",
                "modalities": ["audio"],
                "voice": self._session.options.voice,
                "output": [],
            },
        }

        yield {
            "event_id": self._next_id("event", self._response_counter),
            "type": "response.output_item.added",
            "response_id": response_id,
            "output_index": 0,
            "item": {
                "id": item_id,
                "object": "realtime.item",
                "type": "message",
                "status": "in_progress",
                "role": "assistant",
                "content": [],
            },
        }
        yield {
            "event_id": self._next_id("event", self._response_counter),
            "type": "response.content_part.added",
            "response_id": response_id,
            "item_id": item_id,
            "output_index": 0,
            "content_index": 0,
            "part": {"type": "audio", "text": ""},
        }

    def _audio_delta(self, response: tuple[str, str], chunk: bytes) -> dict[str, Any]:
        response_id, item_id = response
        return {
            "event_id": self._next_id("event", self._response_counter),
            "type": "response.audio.delta",
            "response_id": response_id,
            "item_id": item_id,
            "output_index": 0,
            "content_index": 0,
            "delta": base64.b64encode(chunk).decode("ascii"),
        }

    def _iter_response_done(
        self, response: tuple[str, str], characters: int, *, status: str = "completed"
    ) -> Iterator[dict[str, Any]]:
        assert self._session is not None
        response_id, item_id = response
        yield {
            "event_id": self._next_id("event", self._response_counter),
            "type": "response.audio.done",
            "response_id": response_id,
            "item_id": item_id,
            "output_index": 0,
            "content_index": 0,
        }
        yield {
            "event_id": self._next_id("event", self._response_counter),
            "type": "response.content_part.done",
            "response_id": response_id,
            "item_id": item_id,
            "output_index": 0,
            "content_index": 0,
            "part": {"type": "audio", "text": ""},
        }
        yield {
            "event_id": self._next_id("event", self._response_counter),
            "type": "response.output_item.done",
            "response_id": response_id,
            "output_index": 0,
            "item": {
                "id": item_id,
                "object": "realtime.item",
                "type": "message",
                "status": status,
                "role": "assistant",
                "content": [{"type": "audio", "text": ""}],
            },
        }
        yield {
            "event_id": self._next_id("event", self._response_counter),
            "type": "response.done",
            "response": {
                "id": response_id,
                "object": "realtime.response",
                "conversation_id": "",
                "status": status,
                "modalities": ["audio"],
                "voice": self._session.options.voice,
                "output": [
                    {
                        "id": item_id,
                        "object": "realtime.item",
                        "type": "message",
                        "status": status,
                        "role": "assistant",
                        "content": [{"type": "audio", "text": ""}],
                    }
                ],
                "usage": {"characters": characters},
            },
        }

    def _iter_finish_events(self) -> Iterator[dict[str, Any]]:
        assert self._session is not None
        final_chunk = self._session.finish()
        if final_chunk:
            yield from self._iter_generation_events(final_chunk)
        if self._continuous_response is None:
            yield self._session_finished_event()

    @property
    def continuous(self) -> bool:
        return self._session is not None and self._session.options.continuous

    def continuous_input(self) -> ContinuousText | None:
        if self._continuous_response is None:
            return None
        assert self._session is not None
        return self._session.continuous_text()

    def open_continuous_synthesis(self) -> ContinuousAdvance:
        assert self._session is not None and self._continuous_synthesize_callback is not None
        return self._continuous_synthesize_callback(self._session)

    def iter_continuous_audio_events(self, step: ContinuousAudioStep) -> Iterator[dict[str, Any]]:
        assert self._session is not None and self._continuous_response is not None
        response = self._continuous_response
        if step.audio_bytes:
            yield self._audio_delta(response, step.audio_bytes)
        if step.finish_reason is None:
            return

        unsuccessful = step.finish_reason not in {"eos", "empty"}
        if step.finish_reason == "length":
            yield self._error("generation_limit", "Continuous synthesis reached its codec step limit")
        elif step.finish_reason == "timeout":
            yield self._error("input_timeout", "Continuous input timed out")
        elif unsuccessful:
            yield self._error("generation_failed", "Continuous synthesis did not finish")
        yield from self._iter_response_done(
            response,
            len(self._session.state.committed_text),
            status="incomplete" if unsuccessful else "completed",
        )
        yield self._session_finished_event()

    def _session_finished_event(self) -> dict[str, Any]:
        return {
            "event_id": self._next_id("event", self._response_counter),
            "type": "session.finished",
        }

    def _session_payload(
        self,
        options: SessionOptions,
        profile: PublicVoiceProfile,
        session_id: str,
    ) -> dict[str, Any]:
        return {
            "object": "realtime.session",
            "id": session_id,
            "model": options.model,
            "voice": profile.voice_alias,
            "language_type": options.language_type,
            "mode": options.mode,
            "response_format": options.response_format,
            "sample_rate": options.sample_rate,
            "instructions": options.instructions,
            "optimize_instructions": options.optimize_instructions,
            "capabilities": {"continuous_text_to_audio": self._continuous_synthesize_callback is not None},
            **({"continuous": True} if options.continuous else {}),
        }

    def _should_auto_commit(self) -> bool:
        assert self._session is not None
        pending = self._session.state.pending_text_tail
        if not pending:
            return False
        return bool(self._punctuation_pattern.search(pending)) or len(pending) >= self._auto_commit_chars

    def _chunk_size_bytes(self, sample_rate: int, channels: int) -> int:
        samples_per_chunk = max(1, int(sample_rate * self._audio_chunk_duration_ms / 1000.0))
        return samples_per_chunk * max(1, channels) * 2

    def _validate_realtime_audio_contract(self, options: SessionOptions) -> None:
        if options.response_format not in self._supported_response_formats:
            supported = ", ".join(self._supported_response_formats)
            raise ValueError(
                "Realtime websocket currently only supports "
                f"response_format in ({supported}); got {options.response_format!r}"
            )
        if options.sample_rate not in self._supported_sample_rates:
            supported = ", ".join(str(item) for item in self._supported_sample_rates)
            raise ValueError(
                "Realtime websocket currently only supports "
                f"sample_rate in ({supported}); got {options.sample_rate}"
            )

    @staticmethod
    def _chunk_audio(audio_bytes: bytes, chunk_size_bytes: int) -> list[bytes]:
        if not audio_bytes:
            return []
        return [audio_bytes[idx : idx + chunk_size_bytes] for idx in range(0, len(audio_bytes), chunk_size_bytes)]

    @staticmethod
    def _next_id(prefix: str, counter: count) -> str:
        return f"{prefix}_{next(counter):04d}"

    @staticmethod
    def _error(code: str, message: str) -> dict[str, Any]:
        return {
            "event_id": "event_error",
            "type": "error",
            "error": {
                "code": code,
                "message": message,
            },
        }
