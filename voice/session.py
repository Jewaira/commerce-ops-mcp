"""One phone-like conversation: audio in -> VAD -> speech-to-text -> agent -> text-to-speech -> audio out.

- Barge-in: if the customer starts talking while the agent is thinking or speaking, the agent stops at once
  (the turn is cancelled and the browser is told to drop queued audio).
- Sentence streaming: the reply is spoken sentence by sentence, so the first sentence plays while the
  rest are still being synthesized.
- Every turn records where the time went: speech-to-text, agent, first audio.
"""
import asyncio
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable

from langchain_core.messages import HumanMessage

from voice.audio import VAD
from voice.speech import STT, TTS, detect_lang, sentences

Send = Callable[[dict, bytes | None], Awaitable[None]]  # (json event, optional binary audio)


@dataclass
class TurnMetrics:
    stt_ms: float = 0
    agent_ms: float = 0
    first_audio_ms: float = 0   # end of the customer's speech -> first audio sent
    total_ms: float = 0
    interrupted: bool = False


@dataclass
class VoiceSession:
    graph: object                # compiled agent graph (agent.graph.build_graph)
    stt: STT
    tts: TTS
    send: Send
    vad: VAD = field(default_factory=VAD)
    history: list = field(default_factory=list)
    metrics: list[TurnMetrics] = field(default_factory=list)
    _turn: asyncio.Task | None = None

    @property
    def busy(self) -> bool:
        return self._turn is not None and not self._turn.done()

    async def on_audio(self, pcm: bytes) -> None:
        for kind, utt in self.vad.feed(pcm):
            if kind == "start":
                await self.send({"type": "speech_started"}, None)
                if self.busy:  # barge-in
                    self._turn.cancel()
                    await self.send({"type": "stop_audio"}, None)
            elif kind == "end":
                await self.send({"type": "speech_ended", "seconds": round(len(utt) / 32000, 2)}, None)
                self._turn = asyncio.create_task(self._run_turn(utt, time.perf_counter()))

    async def _run_turn(self, utt: bytes, t_end: float) -> None:
        m = TurnMetrics()
        self.metrics.append(m)
        try:
            t0 = time.perf_counter()
            text, lang = await self.stt.transcribe(utt)
            m.stt_ms = (time.perf_counter() - t0) * 1000
            if not text.strip():
                await self.send({"type": "transcript", "text": "", "note": "nothing recognised"}, None)
                return
            await self.send({"type": "transcript", "text": text, "lang": lang}, None)

            t1 = time.perf_counter()
            self.history.append(HumanMessage(text))
            state = await self.graph.ainvoke({"messages": self.history}, {"recursion_limit": 25})
            self.history = state["messages"]
            reply = self.history[-1].content
            if isinstance(reply, list):
                reply = " ".join(b.get("text", "") for b in reply if isinstance(b, dict))
            m.agent_ms = (time.perf_counter() - t1) * 1000
            out_lang = detect_lang(reply)
            await self.send({"type": "reply", "text": reply, "lang": out_lang}, None)

            for i, sentence in enumerate(sentences(reply)):
                audio, mime = await self.tts.synthesize(sentence, out_lang)
                if i == 0:
                    m.first_audio_ms = (time.perf_counter() - t_end) * 1000
                await self.send({"type": "audio", "mime": mime, "index": i, "text": sentence}, audio)
            m.total_ms = (time.perf_counter() - t_end) * 1000
            await self.send({"type": "turn_done", "metrics": vars(m)}, None)
        except asyncio.CancelledError:
            m.interrupted = True
            m.total_ms = (time.perf_counter() - t_end) * 1000
            raise

    async def close(self) -> None:
        if self.busy:
            self._turn.cancel()
