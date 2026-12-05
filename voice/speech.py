"""Speech-to-text and text-to-speech backends, behind two small interfaces so they can be swapped.

STT: Whisper (local, via faster-whisper), or any HTTP endpoint that takes a WAV file and returns JSON
     {"text": ...} (for example the Hindi NeMo service in Jewaira/speech2text-fastapi).
TTS: Microsoft Edge neural voices (free, needs internet), with Hindi, Indian English and Brazilian Portuguese.
Stub versions are used in tests.
"""
import asyncio
import re
from typing import Protocol

import numpy as np

from voice.audio import RATE, float_to_pcm, pcm_to_float, wav_bytes

DEVANAGARI = re.compile(r"[ऀ-ॿ]")
PT = re.compile(r"\b(você|seu|sua|pedido|não|está|entrega|obrigad[oa]|olá)\b", re.I)


def detect_lang(text: str) -> str:
    """'hi' if mostly Devanagari, 'pt' if it reads as Portuguese, else 'en'."""
    letters = re.sub(r"[\W\d_]", "", text)
    if letters and len(DEVANAGARI.findall(text)) / len(letters) > 0.3:
        return "hi"
    return "pt" if len(PT.findall(text)) >= 2 else "en"


def sentences(text: str) -> list[str]:
    """Split a reply into sentences so the first one can be spoken while the rest are synthesized."""
    parts = re.split(r"(?<=[.!?।])\s+", text.strip())
    return [p for p in parts if p.strip()]


class STT(Protocol):
    async def transcribe(self, pcm: bytes) -> tuple[str, str]: ...  # (text, language)


class TTS(Protocol):
    async def synthesize(self, text: str, lang: str) -> tuple[bytes, str]: ...  # (audio, mime type)


# ------------------------------------------------------------------ real backends
class WhisperSTT:
    """Local Whisper via faster-whisper. `small` handles Hindi and English reasonably on CPU."""

    def __init__(self, size: str = "small", device: str = "auto", compute_type: str = "int8"):
        from faster_whisper import WhisperModel
        self.model = WhisperModel(size, device=device, compute_type=compute_type)

    async def transcribe(self, pcm: bytes) -> tuple[str, str]:
        def run():
            segments, info = self.model.transcribe(pcm_to_float(pcm), beam_size=1, vad_filter=False)
            return " ".join(s.text.strip() for s in segments).strip(), info.language
        return await asyncio.to_thread(run)


class HttpSTT:
    """Any service that accepts a WAV upload (field 'file') and returns {"text": ..., "language"?: ...}."""

    def __init__(self, url: str, language: str | None = None):
        self.url, self.language = url, language

    async def transcribe(self, pcm: bytes) -> tuple[str, str]:
        import httpx
        async with httpx.AsyncClient(timeout=30) as c:
            r = await c.post(self.url, files={"file": ("speech.wav", wav_bytes(pcm), "audio/wav")})
            r.raise_for_status()
            data = r.json()
        text = data.get("text", "")
        return text, data.get("language") or self.language or detect_lang(text)


class EdgeTTS:
    """Microsoft Edge neural voices via edge-tts. Returns MP3."""
    VOICES = {"hi": "hi-IN-SwaraNeural", "en": "en-IN-NeerjaNeural", "pt": "pt-BR-FranciscaNeural"}

    async def synthesize(self, text: str, lang: str) -> tuple[bytes, str]:
        import edge_tts
        audio = bytearray()
        async for chunk in edge_tts.Communicate(text, self.VOICES.get(lang, self.VOICES["en"])).stream():
            if chunk["type"] == "audio":
                audio.extend(chunk["data"])
        return bytes(audio), "audio/mpeg"


# ------------------------------------------------------------------ stand-ins for tests
class StubSTT:
    """Returns queued transcripts in order, one per utterance (tests drive the conversation this way)."""

    def __init__(self, transcripts: list[str], delay: float = 0.0):
        self.queue, self.delay, self.heard = list(transcripts), delay, []

    async def transcribe(self, pcm: bytes) -> tuple[str, str]:
        await asyncio.sleep(self.delay)
        self.heard.append(len(pcm))
        text = self.queue.pop(0) if self.queue else ""
        return text, detect_lang(text)


class StubTTS:
    """A soft tone, 60 ms per word, as WAV. Records what it was asked to say and in which language."""

    def __init__(self, delay: float = 0.0):
        self.delay, self.spoken = delay, []

    async def synthesize(self, text: str, lang: str) -> tuple[bytes, str]:
        await asyncio.sleep(self.delay)
        self.spoken.append((text, lang))
        n = int(RATE * 0.06 * max(1, len(text.split())))
        tone = 0.1 * np.sin(2 * np.pi * 440 * np.arange(n) / RATE)
        return wav_bytes(float_to_pcm(tone)), "audio/wav"
