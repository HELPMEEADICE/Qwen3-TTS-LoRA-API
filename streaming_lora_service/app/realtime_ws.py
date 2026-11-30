from __future__ import annotations

import asyncio
import logging

from fastapi import WebSocket, WebSocketDisconnect
from starlette.concurrency import run_in_threadpool

from .models import ContinuousAdvance, ContinuousAudioStep, ContinuousText, SessionOptions
from .qwen_compat_ws import QwenRealtimeProtocolAdapter


logger = logging.getLogger(__name__)
CONTINUOUS_INPUT_TIMEOUT_SECONDS = 60


async def serve_realtime(
    websocket: WebSocket,
    adapter: QwenRealtimeProtocolAdapter,
    options: SessionOptions,
    *,
    offload_legacy: bool = False,
) -> None:
    await websocket.accept()
    receive = None
    inference: asyncio.Task[ContinuousAudioStep] | None = None
    advance: ContinuousAdvance | None = None
    submitted: ContinuousText | None = None
    runnable = False
    try:
        for event in adapter.open_connection(options):
            await websocket.send_json(event)
        receive = asyncio.create_task(websocket.receive_json())
        while True:
            if inference is None:
                source = adapter.continuous_input()
                update = source if source != submitted else None
                if update is not None or runnable:
                    if advance is None:
                        advance = adapter.open_continuous_synthesis()
                    inference = asyncio.create_task(run_in_threadpool(advance, update))
                    submitted = source

            tasks = [receive] if inference is None else [receive, inference]
            timeout = CONTINUOUS_INPUT_TIMEOUT_SECONDS if adapter.continuous and inference is None else None
            ready, _ = await asyncio.wait(tasks, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
            if not ready:
                if advance is not None:
                    for event in adapter.iter_continuous_audio_events(ContinuousAudioStep(finish_reason="timeout")):
                        await websocket.send_json(event)
                await websocket.close(code=1008, reason="Continuous input timed out")
                return

            if receive in ready:
                event = receive.result()  # Respect a disconnect even if a codec step just finished.
                events = adapter.iter_events(event)
                while True:
                    if offload_legacy and not adapter.continuous and event.get("type") != "session.update":
                        response_event = await run_in_threadpool(next, events, None)
                    else:
                        response_event = next(events, None)
                    if response_event is None:
                        break
                    await websocket.send_json(response_event)
                    if adapter.continuous and response_event["type"] == "session.finished":
                        await websocket.close()
                        return
                    await asyncio.sleep(0)
                receive = asyncio.create_task(websocket.receive_json())

            if inference is not None and inference in ready:
                try:
                    step = inference.result()
                except Exception:
                    logger.exception("Continuous TTS inference failed")
                    step = ContinuousAudioStep(finish_reason="error")
                inference = None
                runnable = not step.needs_input and step.finish_reason is None
                for event in adapter.iter_continuous_audio_events(step):
                    await websocket.send_json(event)
                if step.finish_reason is not None:
                    await websocket.close()
                    return
    except WebSocketDisconnect:
        return
    finally:
        if receive is not None:
            receive.cancel()
            await asyncio.gather(receive, return_exceptions=True)
        # At most one model step is in flight. Let it finish before dropping its KV/decoder state.
        if inference is not None:
            await asyncio.gather(inference, return_exceptions=True)
