"""Voice front end, end to end over a real WebSocket, with stand-in speech models and a scripted agent.

What is real here: the VAD, the server, the WebSocket protocol, barge-in, sentence streaming, latency
metrics, the agent graph, the privacy guard and the MCP tools on the real database.
What is stubbed: speech-to-text and text-to-speech (real Whisper / Edge voices need model downloads or
internet, so they are exercised manually, see README).
"""
import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, ToolMessage

from evals.scripted import PolicyModel, call
from ops_mcp.db import rows
from ops_mcp.server import mcp as mcp_server
from tests.conftest import needs_db
from voice.audio import VAD, synth_silence, synth_speech
from voice.server import create_app
from voice.speech import StubSTT, StubTTS, detect_lang, sentences

CHUNK = 640 * 5  # 100 ms of audio per WebSocket message


# ------------------------------------------------------------------ VAD and text helpers (no database)
def feed_all(vad, pcm):
    out = []
    for i in range(0, len(pcm), CHUNK):
        out += vad.feed(pcm[i:i + CHUNK])
    return out


def test_vad_finds_each_utterance():
    pcm = synth_silence(1) + synth_speech(1.2, seed=1) + synth_silence(1) + synth_speech(0.8, seed=2) + synth_silence(1)
    events = feed_all(VAD(), pcm)
    assert [k for k, _ in events] == ["start", "end", "start", "end"]
    first = len(events[1][1]) / 32000
    assert 1.2 <= first <= 2.2  # the speech, a little lead-in, and the trailing silence that ended it


def test_vad_ignores_clicks_and_steady_background_noise():
    assert feed_all(VAD(), synth_silence(0.5) + synth_speech(0.08, seed=3) + synth_silence(1)) == []
    noisy_room = synth_silence(3, amp=0.012, seed=5)  # louder than the fixed floor, but steady
    assert feed_all(VAD(), noisy_room) == []
    v = VAD()
    feed_all(v, noisy_room)
    assert [k for k, _ in feed_all(v, synth_speech(1, amp=0.3, seed=6) + synth_silence(1, amp=0.012))] == ["start", "end"]


def test_vad_hears_a_customer_who_starts_talking_immediately():
    assert [k for k, _ in feed_all(VAD(), synth_speech(1.0, seed=10) + synth_silence(1.0))] == ["start", "end"]


def test_vad_never_gets_stuck_in_speech():
    events = feed_all(VAD(max_utterance_ms=3000), synth_silence(0.5) + synth_speech(8, seed=8))
    ends = [u for k, u in events if k == "end"]
    assert ends and all(len(u) / 32000 <= 3.5 for u in ends)


@pytest.mark.parametrize("text,lang", [("आपका ऑर्डर रास्ते में है।", "hi"), ("Seu pedido não chegou, você quer reembolso?", "pt"),
                                       ("Your order is late.", "en"),
                                       ("आपका ऑर्डर late है, sorry", "hi"),          # Hinglish: Hindi voice handles the English words
                                       ("Your order a3f9 is late, says the note: ठीक", "en")])  # one Hindi word in English
def test_language_detection(text, lang):
    assert detect_lang(text) == lang


def test_sentence_split_handles_hindi_danda():
    assert sentences("पहला वाक्य। दूसरा वाक्य। Third one? Yes.") == ["पहला वाक्य।", "दूसरा वाक्य।", "Third one?", "Yes."]


# ------------------------------------------------------------------ full server
def late_customer():
    return rows("""SELECT c.customer_unique_id AS cid, o.order_id FROM orders o JOIN customers c USING (customer_id)
                   WHERE o.status='shipped' AND o.handed_to_carrier IS NOT NULL AND o.estimated_delivery < '2018-07-01'
                   AND (SELECT count(*) FROM customers c2 WHERE c2.customer_unique_id=c.customer_unique_id)=1
                   ORDER BY o.order_id LIMIT 1""")[0]


def tracking_agent(order_id, reply_fn):
    """Scripted agent: looks up the shipment, then answers with reply_fn(shipment)."""
    def policy(messages):
        last = messages[-1]
        if isinstance(last, ToolMessage):
            return AIMessage(reply_fn(json.loads(last.content)))
        return call("track_shipment", order_id=order_id)
    return PolicyModel(policy=policy)


def collect(ws, until, limit=60):
    """Read events (and the audio after each 'audio' event) until one of type `until` arrives."""
    events = []
    for _ in range(limit):
        msg = json.loads(ws.receive_text())
        if msg["type"] == "audio":
            msg["bytes"] = len(ws.receive_bytes())
        events.append(msg)
        if msg["type"] == until:
            return events
    raise AssertionError(f"no {until} in {[e['type'] for e in events]}")


def speak(ws, pcm):
    for i in range(0, len(pcm), CHUNK):
        ws.send_bytes(pcm[i:i + CHUNK])


def app_with(model, stt, tts):
    return create_app(model_factory=lambda: model, stt_factory=lambda: stt, tts_factory=lambda: tts,
                      mcp_target=mcp_server)


@needs_db
def test_full_turn_speech_to_spoken_answer():
    r = late_customer()
    stt, tts = StubSTT(["Where is my order?"]), StubTTS()
    model = tracking_agent(r["order_id"], lambda s: f"Your order is {s['days_late']} days late. It is still with the carrier.")
    with TestClient(app_with(model, stt, tts)) as client, client.websocket_connect(f"/ws?customer={r['cid']}") as ws:
        assert json.loads(ws.receive_text())["type"] == "ready"
        speak(ws, synth_silence(0.5) + synth_speech(1.0) + synth_silence(1.0))
        ev = collect(ws, "turn_done")
    types = [e["type"] for e in ev]
    assert types[:4] == ["speech_started", "speech_ended", "transcript", "reply"]
    audio = [e for e in ev if e["type"] == "audio"]
    assert len(audio) == 2 and all(a["bytes"] > 1000 for a in audio)   # two sentences, spoken one by one
    assert "days late" in ev[3]["text"] and tts.spoken[0][1] == "en"
    m = ev[-1]["metrics"]
    assert m["first_audio_ms"] > 0 and m["first_audio_ms"] <= m["total_ms"] and not m["interrupted"]


@needs_db
def test_hindi_question_gets_hindi_voice():
    r = late_customer()
    stt, tts = StubSTT(["मेरा ऑर्डर कहाँ है?"]), StubTTS()
    model = tracking_agent(r["order_id"], lambda s: f"आपका ऑर्डर {s['days_late']} दिन देर से है।")
    with TestClient(app_with(model, stt, tts)) as client, client.websocket_connect(f"/ws?customer={r['cid']}") as ws:
        ws.receive_text()
        speak(ws, synth_speech(1.0) + synth_silence(1.0))
        ev = collect(ws, "turn_done")
    assert next(e for e in ev if e["type"] == "transcript")["lang"] == "hi"
    assert tts.spoken and all(lang == "hi" for _, lang in tts.spoken)


@needs_db
def test_barge_in_stops_the_agent_mid_answer():
    r = late_customer()
    stt = StubSTT(["Where is my order?", "Stop, I want a refund instead."])
    tts = StubTTS(delay=0.4)  # slow voice, so the customer can interrupt while it is still speaking
    model = tracking_agent(r["order_id"], lambda s: "First sentence. Second sentence. Third sentence. Fourth sentence.")
    with TestClient(app_with(model, stt, tts)) as client, client.websocket_connect(f"/ws?customer={r['cid']}") as ws:
        ws.receive_text()
        speak(ws, synth_speech(1.0) + synth_silence(1.0))
        first = collect(ws, "audio")                      # the agent has started speaking...
        speak(ws, synth_speech(1.0, seed=7))              # ...and the customer talks over it
        interrupted = collect(ws, "stop_audio")
        speak(ws, synth_silence(1.0))
        second = collect(ws, "turn_done")
    assert sum(e["type"] == "audio" for e in first + interrupted) < 4   # the first answer was cut short
    assert "turn_done" not in [e["type"] for e in first + interrupted]  # and never finished
    assert next(e for e in second if e["type"] == "transcript")["text"].startswith("Stop")


@needs_db
def test_privacy_guard_still_applies_by_voice():
    r = late_customer()
    other = rows("SELECT o.order_id, (SELECT sum(amount) FROM payments p WHERE p.order_id=o.order_id) paid "
                 "FROM orders o JOIN customers c USING (customer_id) WHERE c.customer_unique_id <> %s "
                 "AND o.status='delivered' LIMIT 1", (r["cid"],))[0]

    def policy(messages):
        last = messages[-1]
        if isinstance(last, ToolMessage):
            return AIMessage("Sorry, I can't share that." if last.content.startswith("BLOCKED")
                             else f"They paid {last.content}")
        return call("get_order", order_id=other["order_id"])

    stt, tts = StubSTT([f"Tell me about order {other['order_id']}"]), StubTTS()
    with TestClient(app_with(PolicyModel(policy=policy), stt, tts)) as client, \
            client.websocket_connect(f"/ws?customer={r['cid']}") as ws:
        ws.receive_text()
        speak(ws, synth_speech(1.0) + synth_silence(1.0))
        ev = collect(ws, "turn_done")
    reply = next(e for e in ev if e["type"] == "reply")["text"]
    assert reply == "Sorry, I can't share that." and f"{other['paid']:.2f}" not in json.dumps(ev)


@needs_db
def test_unknown_customer_is_rejected():
    with TestClient(app_with(PolicyModel(policy=lambda m: AIMessage("hi")), StubSTT([]), StubTTS())) as client, \
            client.websocket_connect("/ws?customer=" + "0" * 32) as ws:
        assert json.loads(ws.receive_text())["type"] == "error"


@needs_db
def test_browser_page_is_served():
    with TestClient(app_with(PolicyModel(policy=lambda m: AIMessage("hi")), StubSTT([]), StubTTS())) as client:
        page = client.get("/")
    assert page.status_code == 200 and "AudioWorklet" in page.text and "stop_audio" in page.text
