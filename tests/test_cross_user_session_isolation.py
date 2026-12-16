"""Cross-session isolation for the voice reception conversation.

Two Gradio sessions that can both open the reception UI must not read, extend,
or erase each other's recognized speech, assistant replies, or model context.
"""

import asyncio
import base64
import os
import subprocess
import sys
import uuid
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gradio.route_utils import Request
from gradio.state_holder import StateHolder

from src.app import VoiceReceptionApp, create_ui
from src.llm.ollama_client import OllamaClient


SHORT_SAMPLES = 4000
LONG_SAMPLES = 24000
MEDIUM_SAMPLES = 8000
SAMPLE_RATE = 16000


class LengthRecognizer:
    """Stand-in for Vosk. Maps the sample count the pipeline already decoded."""

    def __init__(self):
        self.by_length = {}

    def recognize(self, audio_data):
        length = len(np.asarray(audio_data))
        try:
            return self.by_length[length]
        except KeyError as exc:
            raise AssertionError(f"no transcript registered for {length} samples") from exc


class RecordingChat:
    """Records messages OllamaClient submits and returns a per-caller reply.

    The reply token does not contain the caller text, so a leaked reply can be
    distinguished from leaked recognized speech.
    """

    def __init__(self):
        self.requests = []
        self.reply_for = {}

    def record(self, messages, stream):
        snapshot = []
        for message in messages or []:
            if isinstance(message, dict):
                role = message.get("role")
                content = message.get("content")
            else:
                role = getattr(message, "role", None)
                content = getattr(message, "content", None)
            snapshot.append({"role": role, "content": content})
        self.requests.append(snapshot)

        user_content = str(snapshot[-1]["content"]) if snapshot else ""
        reply = "unmapped-reply"
        for transcript, token in self.reply_for.items():
            if transcript and transcript in user_content:
                reply = token
                break
        if stream:

            def chunks():
                yield {"message": {"content": reply}}

            return chunks()
        return {"message": {"content": reply}}


def _token():
    return uuid.uuid4().hex


def _write_wav(path, n_samples):
    time_axis = np.linspace(0, n_samples / SAMPLE_RATE, n_samples, endpoint=False)
    samples = (0.2 * np.sin(2 * np.pi * 440 * time_axis) * 32767).astype(np.int16)
    sf.write(path, samples, SAMPLE_RATE)


def _write_webm(path, duration_seconds):
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={duration_seconds}",
            "-c:a",
            "libopus",
            "-b:a",
            "32k",
            str(path),
        ],
        check=True,
        capture_output=True,
    )


def _audio_payload(path):
    return {
        "path": str(path),
        "orig_name": Path(path).name,
        "meta": {"_type": "gradio.FileData"},
    }


def _find_handler(demo, predicate):
    matches = [fn for fn in demo.fns.values() if predicate(fn)]
    assert len(matches) == 1, f"expected one handler, found {len(matches)}"
    return matches[0]


def _build_app(recognizer, chat):
    app = VoiceReceptionApp({})
    app.stt = recognizer
    app.llm = OllamaClient(model="reception-test", base_url="http://127.0.0.1:9")
    app.tts = None

    def keep_doubles():
        return True, "ready"

    app.initialize = keep_doubles
    demo, _theme = create_ui(app)
    holder = StateHolder()
    holder.set_blocks(demo)
    upload = _find_handler(
        demo,
        lambda fn: len(fn.inputs) == 1
        and fn.inputs[0].__class__.__name__ == "Audio"
        and len(fn.outputs) == 4,
    )
    push_to_talk = _find_handler(
        demo,
        lambda fn: len(fn.inputs) == 1
        and fn.inputs[0].__class__.__name__ == "Textbox"
        and len(fn.outputs) == 4,
    )
    clear = _find_handler(
        demo,
        lambda fn: len(fn.inputs) == 0 and len(fn.outputs) == 6,
    )
    return demo, holder, upload, push_to_talk, clear, chat


def _returned_text(data):
    parts = []
    for item in data or []:
        if isinstance(item, str):
            parts.append(item)
    return "\n".join(parts)


def _message_text(messages):
    return "\n".join(str(message.get("content", "")) for message in messages)


async def _invoke(demo, holder, handler, session_hash, inputs):
    state = holder[session_hash]
    request = Request(session_hash=session_hash)
    iterator = None
    last_data = None
    for _step in range(30):
        result = await demo.process_api(
            handler,
            inputs if iterator is None else [],
            state=state,
            request=request,
            iterator=iterator,
            session_hash=session_hash,
            explicit_call=True,
        )
        if result["is_generating"]:
            last_data = result["data"]
            iterator = result["iterator"]
            continue
        if last_data is None:
            last_data = result["data"]
        break
    else:
        raise AssertionError("handler did not finish")
    return last_data


def _run(coro):
    return asyncio.run(coro)


@pytest.fixture
def reception(monkeypatch, tmp_path):
    recognizer = LengthRecognizer()
    chat = RecordingChat()

    def record_chat(_client, model="", messages=None, stream=False, **kwargs):
        return chat.record(messages, stream)

    monkeypatch.setattr("ollama.Client.chat", record_chat)
    demo, holder, upload, push_to_talk, clear, chat = _build_app(recognizer, chat)
    return {
        "demo": demo,
        "holder": holder,
        "upload": upload,
        "push_to_talk": push_to_talk,
        "clear": clear,
        "recognizer": recognizer,
        "chat": chat,
        "tmp": tmp_path,
    }


def _register(reception, n_samples, transcript, reply):
    reception["recognizer"].by_length[n_samples] = transcript
    reception["chat"].reply_for[transcript] = reply


def _upload(reception, session_hash, n_samples):
    path = reception["tmp"] / f"{session_hash}-{n_samples}.wav"
    _write_wav(path, n_samples)
    return _run(
        _invoke(
            reception["demo"],
            reception["holder"],
            reception["upload"],
            session_hash,
            [_audio_payload(path)],
        )
    )


def _push_to_talk(reception, session_hash, duration_seconds):
    path = reception["tmp"] / f"{session_hash}-{duration_seconds}.webm"
    _write_webm(path, duration_seconds)
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return _run(
        _invoke(
            reception["demo"],
            reception["holder"],
            reception["push_to_talk"],
            session_hash,
            [encoded],
        )
    )


def test_upload_response_hides_other_sessions_transcript(reception):
    victim_secret = _token()
    victim_reply = _token()
    attacker_secret = _token()
    attacker_reply = _token()
    _register(reception, SHORT_SAMPLES, victim_secret, victim_reply)
    _register(reception, LONG_SAMPLES, attacker_secret, attacker_reply)

    victim_text = _returned_text(_upload(reception, "victim-session", SHORT_SAMPLES))
    assert victim_secret in victim_text
    assert victim_reply in victim_text

    attacker_text = _returned_text(_upload(reception, "attacker-session", LONG_SAMPLES))
    assert attacker_secret in attacker_text
    leaked = [
        token
        for token in (victim_secret, victim_reply)
        if token in attacker_text
    ]
    assert leaked == []


def test_upload_model_context_hides_other_sessions_turns(reception):
    victim_secret = _token()
    victim_reply = _token()
    attacker_secret = _token()
    attacker_reply = _token()
    _register(reception, SHORT_SAMPLES, victim_secret, victim_reply)
    _register(reception, LONG_SAMPLES, attacker_secret, attacker_reply)

    before = len(reception["chat"].requests)
    _upload(reception, "victim-session", SHORT_SAMPLES)
    _upload(reception, "attacker-session", LONG_SAMPLES)
    attacker_request = _message_text(reception["chat"].requests[-1])
    assert len(reception["chat"].requests) > before
    assert attacker_secret in attacker_request
    leaked = [
        token
        for token in (victim_secret, victim_reply)
        if token in attacker_request
    ]
    assert leaked == []


def test_push_to_talk_response_hides_other_sessions_transcript(reception):
    victim_secret = _token()
    victim_reply = _token()
    attacker_secret = _token()
    attacker_reply = _token()
    _register(reception, SHORT_SAMPLES, victim_secret, victim_reply)
    _register(reception, LONG_SAMPLES, attacker_secret, attacker_reply)

    victim_text = _returned_text(_push_to_talk(reception, "victim-session", 0.25))
    assert victim_secret in victim_text
    assert victim_reply in victim_text

    attacker_text = _returned_text(_push_to_talk(reception, "attacker-session", 1.5))
    assert attacker_secret in attacker_text
    leaked = [
        token
        for token in (victim_secret, victim_reply)
        if token in attacker_text
    ]
    assert leaked == []


def test_push_to_talk_model_context_hides_other_sessions_turns(reception):
    victim_secret = _token()
    victim_reply = _token()
    attacker_secret = _token()
    attacker_reply = _token()
    _register(reception, SHORT_SAMPLES, victim_secret, victim_reply)
    _register(reception, LONG_SAMPLES, attacker_secret, attacker_reply)

    _push_to_talk(reception, "victim-session", 0.25)
    _push_to_talk(reception, "attacker-session", 1.5)
    attacker_request = _message_text(reception["chat"].requests[-1])
    assert attacker_secret in attacker_request
    leaked = [
        token
        for token in (victim_secret, victim_reply)
        if token in attacker_request
    ]
    assert leaked == []


def test_other_session_cannot_plant_model_context(reception):
    victim_secret = _token()
    victim_reply = _token()
    planted_secret = _token()
    planted_reply = _token()
    follow_secret = _token()
    follow_reply = _token()
    _register(reception, SHORT_SAMPLES, victim_secret, victim_reply)
    _register(reception, LONG_SAMPLES, planted_secret, planted_reply)
    _register(reception, MEDIUM_SAMPLES, follow_secret, follow_reply)

    _upload(reception, "victim-session", SHORT_SAMPLES)
    _upload(reception, "attacker-session", LONG_SAMPLES)
    follow_text = _returned_text(_upload(reception, "victim-session", MEDIUM_SAMPLES))
    follow_request = _message_text(reception["chat"].requests[-1])

    assert victim_secret in follow_request
    assert follow_secret in follow_request
    planted = [
        token
        for token in (planted_secret, planted_reply)
        if token in follow_request or token in follow_text
    ]
    assert planted == []


def test_clear_from_other_session_keeps_caller_history(reception):
    victim_secret = _token()
    victim_reply = _token()
    follow_secret = _token()
    follow_reply = _token()
    _register(reception, SHORT_SAMPLES, victim_secret, victim_reply)
    _register(reception, MEDIUM_SAMPLES, follow_secret, follow_reply)

    first_text = _returned_text(_upload(reception, "victim-session", SHORT_SAMPLES))
    assert victim_secret in first_text

    cleared = _run(
        _invoke(
            reception["demo"],
            reception["holder"],
            reception["clear"],
            "attacker-session",
            [],
        )
    )
    assert _returned_text(cleared) == "" or victim_secret not in _returned_text(cleared)

    follow_text = _returned_text(_upload(reception, "victim-session", MEDIUM_SAMPLES))
    follow_request = _message_text(reception["chat"].requests[-1])
    assert follow_secret in follow_request
    assert victim_secret in follow_request
    assert victim_reply in follow_request
    assert victim_secret in follow_text
    assert victim_reply in follow_text
