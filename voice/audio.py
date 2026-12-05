"""Audio helpers and voice activity detection (VAD).

The browser sends 16 kHz, 16-bit mono PCM. The VAD decides when the customer starts and stops talking,
using frame energy against an adaptive noise floor. No model needed, so it runs anywhere and is easy to test.
"""
import io
import wave
from dataclasses import dataclass, field

import numpy as np

RATE = 16000
FRAME_MS = 20
FRAME_BYTES = RATE * FRAME_MS // 1000 * 2  # 640 bytes per 20 ms frame


def pcm_to_float(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0


def float_to_pcm(x: np.ndarray) -> bytes:
    return (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()


def wav_bytes(pcm: bytes, rate: int = RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


@dataclass
class VAD:
    """Energy VAD with hysteresis.

    speech starts after `start_ms` of frames above threshold, and ends after `end_ms` of frames below it.
    The threshold follows the background noise level, so a noisy room doesn't count as speech.
    """
    start_ms: int = 160
    end_ms: int = 600
    noise_cap: float = 0.02        # the background estimate never goes above this, so speech can't become "noise"
    max_utterance_ms: int = 15000  # force an end, so a noisy room can never leave it stuck "in speech"
    min_threshold: float = 0.010   # RMS floor (about -40 dBFS)
    ratio: float = 3.0             # speech must be this many times louder than the noise floor

    noise: float = 0.003
    _frames: int = 0
    in_speech: bool = False
    _above: int = 0
    _below: int = 0
    _buf: bytearray = field(default_factory=bytearray)
    _utt: bytearray = field(default_factory=bytearray)
    _pre: list = field(default_factory=list)  # frames just before speech started, so the first word isn't cut

    def feed(self, pcm: bytes) -> list[tuple[str, bytes | None]]:
        """Feed audio. Returns events: ("start", None) and ("end", utterance_pcm)."""
        self._buf.extend(pcm)
        events = []
        while len(self._buf) >= FRAME_BYTES:
            frame = bytes(self._buf[:FRAME_BYTES])
            del self._buf[:FRAME_BYTES]
            events += self._frame(frame)
        return events

    def _frame(self, frame: bytes) -> list:
        rms = float(np.sqrt(np.mean(pcm_to_float(frame) ** 2)))
        self._frames += 1
        if self._frames == 1:  # start from the room's level right away (capped), whether or not someone is talking
            self.noise = min(rms, self.noise_cap)
        loud = rms > max(self.min_threshold, self.noise * self.ratio)
        if not self.in_speech and not loud:  # keep learning the background level while nobody is talking
            self.noise = min(self.noise_cap, 0.95 * self.noise + 0.05 * rms)
        out = []
        if not self.in_speech:
            self._pre = (self._pre + [frame])[-(self.start_ms // FRAME_MS + 5):]
            self._above = self._above + 1 if loud else 0
            if self._above * FRAME_MS >= self.start_ms:
                self.in_speech, self._below = True, 0
                self._utt = bytearray(b"".join(self._pre))
                out.append(("start", None))
        else:
            self._utt.extend(frame)
            self._below = 0 if loud else self._below + 1
            too_long = len(self._utt) // FRAME_BYTES * FRAME_MS >= self.max_utterance_ms
            if self._below * FRAME_MS >= self.end_ms or too_long:
                self.in_speech, self._above = False, 0
                out.append(("end", bytes(self._utt)))
                self._utt, self._pre = bytearray(), []
        return out


def synth_speech(seconds: float, amp: float = 0.3, seed: int = 0) -> bytes:
    """Speech-like test signal: noise shaped by a syllable-rate envelope (for tests, no microphone needed)."""
    rng = np.random.default_rng(seed)
    n = int(RATE * seconds)
    t = np.arange(n) / RATE
    env = 0.6 + 0.4 * np.abs(np.sin(2 * np.pi * 4 * t))
    return float_to_pcm(amp * env * rng.standard_normal(n).clip(-3, 3) / 3)


def synth_silence(seconds: float, amp: float = 0.002, seed: int = 1) -> bytes:
    rng = np.random.default_rng(seed)
    return float_to_pcm(amp * rng.standard_normal(int(RATE * seconds)))
