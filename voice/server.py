"""Voice front end for the support agent: a WebSocket server plus a small browser page.

    pip install -e ".[agent,providers,voice,speech]"
    export VOICE_MODEL=anthropic:claude-sonnet-5-5         # or ollama:qwen2.5:7b, openai:<model>
    export VOICE_STT=whisper:small                         # or http://localhost:8000/transcribe
    uvicorn voice.server:app --port 8080
    # open http://localhost:8080/?customer=<customer_unique_id> and press Start

Protocol on /ws?customer=<id>:
  browser -> server  binary: 16 kHz mono PCM16 microphone audio
  server  -> browser JSON events: speech_started, speech_ended, transcript, reply, audio (followed by one
                     binary message with the audio), stop_audio (barge-in: drop queued audio), turn_done
"""
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

from agent.graph import build_graph, start_session
from agent.mcp_bridge import mcp_tools
from voice.session import VoiceSession


def make_stt():
    spec = os.environ.get("VOICE_STT", "whisper:small")
    if spec.startswith("http"):
        from voice.speech import HttpSTT
        return HttpSTT(spec)
    from voice.speech import WhisperSTT
    return WhisperSTT(spec.split(":", 1)[1] if ":" in spec else "small")


def make_tts():
    from voice.speech import EdgeTTS
    return EdgeTTS()


def make_model():
    from langchain.chat_models import init_chat_model
    return init_chat_model(os.environ.get("VOICE_MODEL", "anthropic:claude-sonnet-5-5"), temperature=0)


def create_app(model_factory=make_model, stt_factory=make_stt, tts_factory=make_tts, mcp_target=None) -> FastAPI:
    """Factories are injectable so tests can run the whole server with stand-in models."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with mcp_tools(mcp_target) as (client, tools):
            app.state.client, app.state.tools = client, tools
            app.state.model, app.state.stt, app.state.tts = model_factory(), stt_factory(), tts_factory()
            yield

    app = FastAPI(title="commerce-ops voice", lifespan=lifespan)

    @app.get("/")
    async def page():
        return HTMLResponse((Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8"))

    @app.websocket("/ws")
    async def ws(websocket: WebSocket, customer: str):
        await websocket.accept()
        st = websocket.app.state
        try:
            scope, summary = await start_session(st.client, customer)
        except ValueError as e:
            await websocket.send_text(json.dumps({"type": "error", "message": str(e)}))
            await websocket.close()
            return

        async def send(event: dict, audio: bytes | None) -> None:
            await websocket.send_text(json.dumps(event, ensure_ascii=False))
            if audio is not None:
                await websocket.send_bytes(audio)

        session = VoiceSession(graph=build_graph(st.model, st.tools, scope, summary), stt=st.stt, tts=st.tts, send=send)
        await send({"type": "ready", "orders": len(scope.order_ids)}, None)
        try:
            while True:
                msg = await websocket.receive()
                if msg.get("bytes"):
                    await session.on_audio(msg["bytes"])
                elif msg.get("type") == "websocket.disconnect":
                    break
        except WebSocketDisconnect:
            pass
        finally:
            await session.close()

    return app


app = create_app()  # models load at startup (lifespan), not at import
