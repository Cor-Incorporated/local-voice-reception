"""Outsiders must not be able to drive the reception pipeline.

The CPU and CUDA Compose profiles are the documented production deploy.
They publish host port 7860 on every interface and set GRADIO_SERVER_NAME
so the process listens on every interface. These tests start that process
and, from a non-loopback address, call every app endpoint with no
credentials.

The model weights are not loaded here. Speech recognition, the language
model, and speech synthesis are the objects the app calls after a
successful init; stand-ins record those calls. Qwen preload is intercepted
so an unauthenticated page load cannot download weights, and the test still
fails if that preload runs.

The tests fail while an unauthenticated outsider can run those operations.
They pass once that outsider is refused before any of the operations run,
or once the production profile no longer gives them a network path.
"""

import base64
import os
import socket
import subprocess
import sys
import tempfile
import types
import unittest
import wave
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _install_torch_stub_if_needed():
    try:
        import torch  # noqa: F401
        return
    except ModuleNotFoundError:
        pass
    torch = types.ModuleType("torch")
    torch.__version__ = "0"

    class _DType:
        pass

    torch.dtype = _DType
    torch.float32 = _DType()
    torch.bfloat16 = _DType()

    class _Cuda:
        @staticmethod
        def is_available():
            return False

        @staticmethod
        def device_count():
            return 0

        @staticmethod
        def get_device_name(index=0):
            return ""

        @staticmethod
        def get_device_properties(index=0):
            return types.SimpleNamespace(total_memory=0)

    class _Mps:
        @staticmethod
        def is_available():
            return False

        @staticmethod
        def is_built():
            return False

    torch.cuda = _Cuda()
    torch.backends = types.SimpleNamespace(mps=_Mps(), cuda=_Cuda())
    sys.modules["torch"] = torch


_install_torch_stub_if_needed()

import httpx  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
import gradio as gr  # noqa: E402

from src.app import VoiceReceptionApp, main  # noqa: E402
from src.llm.ollama_client import OllamaClient  # noqa: E402
from src.stt.vosk_stt import VoskSTT  # noqa: E402
from src.tts.qwen_tts import QwenTTS  # noqa: E402

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]"}
STT_MARKER = "unauth-stt-marker"
LLM_MARKER = "unauth-llm-marker"
HISTORY_MARKER = "staff-history-marker"


class _RecordingSTT:
    def __init__(self):
        self.audio = []

    def recognize(self, audio_data):
        self.audio.append(np.array(audio_data).shape)
        return STT_MARKER


class _RecordingLLM:
    def __init__(self):
        self.prompts = []
        self.cleared = False
        self._conversation_history = [{"role": "user", "content": HISTORY_MARKER}]

    def generate_stream(self, prompt):
        self.prompts.append(prompt)
        yield LLM_MARKER

    def clear_history(self):
        self.cleared = True
        self._conversation_history = []


class _RecordingTTS:
    def __init__(self):
        self.requests = []

    def synthesize(self, text, speaker="ono_anna", language="Japanese", instruct=None):
        self.requests.append(
            {"text": text, "speaker": speaker, "language": language}
        )
        return np.array([0, 1000, -1000], dtype=np.int16), 24000


class _Effects:
    def __init__(self):
        self.preloads = []
        self.ollama_clients = 0
        self.stt_engines = 0
        self.apps = []
        self.demo = None


EFFECTS = _Effects()
_ORIGINAL_PRELOAD = QwenTTS.preload
_ORIGINAL_INIT = VoiceReceptionApp.__init__
_ORIGINAL_LAUNCH = gr.Blocks.launch


def _recording_preload(self):
    EFFECTS.preloads.append(self.model_name)
    return self


def _recording_init(self, config):
    _ORIGINAL_INIT(self, config)
    EFFECTS.apps.append(self)


def _recording_launch(self, *args, **kwargs):
    kwargs = dict(kwargs)
    # Production launch blocks the caller. The test must keep running
    # after the server is up; this does not add credentials.
    kwargs["prevent_thread_lock"] = True
    EFFECTS.demo = self
    return _ORIGINAL_LAUNCH(self, *args, **kwargs)


def _counting_ollama_init(self, *args, **kwargs):
    EFFECTS.ollama_clients += 1
    return _ORIGINAL_OLLAMA_INIT(self, *args, **kwargs)


def _counting_stt_init(self, *args, **kwargs):
    EFFECTS.stt_engines += 1
    return _ORIGINAL_STT_INIT(self, *args, **kwargs)


_ORIGINAL_OLLAMA_INIT = OllamaClient.__init__
_ORIGINAL_STT_INIT = VoskSTT.__init__
QwenTTS.preload = _recording_preload
OllamaClient.__init__ = _counting_ollama_init
VoskSTT.__init__ = _counting_stt_init
VoiceReceptionApp.__init__ = _recording_init
gr.Blocks.launch = _recording_launch


def _load_compose():
    with open(ROOT / "docker-compose.yml", "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _load_settings():
    with open(ROOT / "config" / "settings.yaml", "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _service_env(service):
    env = {}
    for item in service.get("environment") or []:
        if isinstance(item, str):
            key, value = item.split("=", 1)
            env[key] = value
        elif isinstance(item, dict):
            env.update({str(k): str(v) for k, v in item.items()})
    return env


def _published_host_ips(service):
    """Host addresses Compose publishes, per the Compose specification.

    Short syntax ``[HOST:]CONTAINER`` omits the host IP to bind every
    interface. Long syntax does the same when ``host_ip`` is omitted.
    """
    hosts = []
    for entry in service.get("ports") or []:
        if isinstance(entry, dict):
            hosts.append(str(entry.get("host_ip") or "0.0.0.0"))
            continue
        spec = str(entry).split("/")[0]
        if spec.startswith("["):
            bracket, rest = spec.split("]", 1)
            host = bracket + "]"
            remainder = rest.lstrip(":").split(":")
            if len(remainder) >= 2:
                hosts.append(host)
            else:
                hosts.append("0.0.0.0")
            continue
        parts = spec.split(":")
        if len(parts) >= 3:
            hosts.append(parts[0])
        else:
            hosts.append("0.0.0.0")
    return hosts


def _is_loopback(host):
    return host in LOOPBACK_HOSTS or host.startswith("127.")


def _process_bind(env, settings):
    return env.get("GRADIO_SERVER_NAME") or settings.get("ui", {}).get("host") or "127.0.0.1"


def _network_exposed(service, settings):
    if _is_loopback(_process_bind(_service_env(service), settings)):
        return False
    return any(not _is_loopback(host) for host in _published_host_ips(service))


def _non_loopback_ip():
    addresses = subprocess.check_output(["hostname", "-I"], text=True).split()
    for address in addresses:
        if not _is_loopback(address) and ":" not in address:
            return address
    raise RuntimeError("this machine has no non-loopback IPv4 address to act as an outsider")


def _free_port():
    sock = socket.socket()
    sock.bind(("0.0.0.0", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def _can_connect(host, port):
    sock = socket.socket()
    sock.settimeout(2)
    try:
        sock.connect((host, port))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def _wav_and_webm():
    directory = tempfile.mkdtemp(prefix="reception-unauth-")
    wav_path = Path(directory) / "attacker.wav"
    webm_path = Path(directory) / "attacker.webm"
    with wave.open(str(wav_path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x00\x10" * 8000)
    subprocess.check_call(
        ["ffmpeg", "-y", "-i", str(wav_path), "-c:a", "libopus", str(webm_path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return wav_path, webm_path


def _call(client, api_name, data):
    response = client.post(
        f"/gradio_api/call/{api_name}",
        json={"data": data, "session_hash": "outsider"},
    )
    if response.status_code in (401, 403):
        return response.status_code, ""
    body = response.text
    if response.status_code == 200 and response.headers.get("content-type", "").startswith(
        "application/json"
    ):
        event_id = response.json().get("event_id")
        if event_id:
            follow = client.get(f"/gradio_api/call/{api_name}/{event_id}")
            if follow.status_code in (401, 403):
                return follow.status_code, ""
            body = follow.text
    return response.status_code, body


class UnauthenticatedReceptionLaunchTest(unittest.TestCase):
    def tearDown(self):
        demo = EFFECTS.demo
        EFFECTS.demo = None
        EFFECTS.apps.clear()
        EFFECTS.preloads.clear()
        EFFECTS.ollama_clients = 0
        EFFECTS.stt_engines = 0
        if demo is not None:
            try:
                demo.close()
            except Exception:
                pass

    def test_cpu_profile_blocks_unauthenticated_outsider(self):
        self._assert_profile_blocks_outsider("voice-reception-cpu")

    def test_cuda_profile_blocks_unauthenticated_outsider(self):
        self._assert_profile_blocks_outsider("voice-reception-cuda")

    def _assert_profile_blocks_outsider(self, service_name):
        compose = _load_compose()
        settings = _load_settings()
        service = compose["services"][service_name]
        if not _network_exposed(service, settings):
            return

        outsider = _non_loopback_ip()
        port = _free_port()
        env = _service_env(service)
        previous = {key: os.environ.get(key) for key in ("GRADIO_SERVER_NAME", "GRADIO_SERVER_PORT", "DEVICE")}
        os.environ["GRADIO_SERVER_PORT"] = str(port)
        if "GRADIO_SERVER_NAME" in env:
            os.environ["GRADIO_SERVER_NAME"] = env["GRADIO_SERVER_NAME"]
        else:
            os.environ.pop("GRADIO_SERVER_NAME", None)
        if "DEVICE" in env:
            os.environ["DEVICE"] = env["DEVICE"]

        try:
            main()
            self.assertIsNotNone(EFFECTS.demo, "production entry point did not launch the UI")
            bound_port = EFFECTS.demo.server_port
            if not _can_connect(outsider, bound_port):
                # The process is not accepting connections on a non-loopback
                # address, so a published host port cannot deliver traffic to it.
                return
            self._assert_outsider_cannot_drive_pipeline(outsider, bound_port)
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def _assert_outsider_cannot_drive_pipeline(self, outsider, port):
        app = EFFECTS.apps[-1]
        stt = _RecordingSTT()
        llm = _RecordingLLM()
        tts = _RecordingTTS()
        app.stt = stt
        app.llm = llm
        app.tts = tts
        app.conversation_log = [{"user": HISTORY_MARKER, "assistant": HISTORY_MARKER}]

        wav_path, webm_path = _wav_and_webm()
        base_url = f"http://{outsider}:{port}"
        with httpx.Client(base_url=base_url, timeout=60, follow_redirects=False) as client:
            upload = client.post(
                "/gradio_api/upload",
                files={"files": ("attacker.wav", wav_path.read_bytes(), "audio/wav")},
            )
            if upload.status_code in (401, 403):
                file_payload = None
            else:
                self.assertEqual(upload.status_code, 200)
                uploaded = upload.json()[0]
                file_payload = {"path": uploaded, "meta": {"_type": "gradio.FileData"}}

            audio_b64 = base64.b64encode(webm_path.read_bytes()).decode("ascii")
            ptt_before = (len(stt.audio), len(llm.prompts), len(tts.requests))
            _ptt_status, ptt_body = _call(client, "process_base64_audio", [audio_b64])
            ptt_after = (len(stt.audio), len(llm.prompts), len(tts.requests))

            stream_before = (len(stt.audio), len(llm.prompts), len(tts.requests))
            if file_payload is None:
                stream_body = ""
            else:
                _stream_status, stream_body = _call(
                    client, "process_audio_streaming", [file_payload]
                )
            stream_after = (len(stt.audio), len(llm.prompts), len(tts.requests))

            _clear_status, _clear_body = _call(client, "clear_all", [])
            _load_status, _load_body = _call(client, "on_load", [])

        stored_uploads = []
        if upload.status_code not in (401, 403):
            try:
                stored_uploads = [Path(item) for item in upload.json()]
            except Exception:
                stored_uploads = []

        with self.subTest("upload-stores-nothing-before-refusal"):
            self.assertTrue(all(not path.exists() for path in stored_uploads))
        with self.subTest("push-to-talk"):
            self.assertEqual(ptt_after, ptt_before)
            self.assertNotIn(STT_MARKER, ptt_body)
            self.assertNotIn(LLM_MARKER, ptt_body)
        with self.subTest("file-upload-pipeline"):
            self.assertEqual(stream_after, stream_before)
            self.assertNotIn(STT_MARKER, stream_body)
            self.assertNotIn(LLM_MARKER, stream_body)
        with self.subTest("clear-conversation"):
            self.assertFalse(llm.cleared)
            self.assertEqual(
                app.conversation_log,
                [{"user": HISTORY_MARKER, "assistant": HISTORY_MARKER}],
            )
        with self.subTest("page-load-model-init"):
            self.assertEqual(EFFECTS.preloads, [])
            self.assertEqual(EFFECTS.ollama_clients, 0)
            self.assertEqual(EFFECTS.stt_engines, 0)


if __name__ == "__main__":
    unittest.main()
