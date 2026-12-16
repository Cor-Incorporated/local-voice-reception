"""Bounds for reception audio decoding and resampling.

A caller who can open the reception UI supplies the audio. These tests feed
that audio through the same decode and resample steps the upload control and
the push-to-talk handler use. They fail while a tiny declared sample rate, or
an oversized push-to-talk payload, can force an allocation far beyond a short
utterance. They pass once those inputs are refused before that allocation.

`VoskSTT.recognize_file` repeats the same resample formula but is not wired to
the UI. It is covered here. No other resample of caller audio exists in this
repository.
"""

from __future__ import annotations

import base64
import importlib.util
import subprocess
import sys
import threading
import time
import types
import wave
from pathlib import Path

import numpy as np
import pytest
import scipy.signal  # noqa: F401  (load before any torch stand-in)
import soundfile as sf
from gradio.components.audio import Audio
from gradio.data_classes import FileData

# Growth past this, for a recording of a few thousand samples, means the
# handler materialized the expanded buffer. A short utterance at a normal
# speech rate stays far below it, including a float workspace.
MAX_GROWTH_KB = 32 * 1024

# Larger than a short utterance at 48 kHz stereo 16-bit (about 6 MB for 30s)
# and small enough to measure without exhausting the machine.
OVERSIZE_PCM_BYTES = 24 * 1024 * 1024
MAX_OVERSIZE_GROWTH_KB = 4 * 1024

ROOT = Path(__file__).resolve().parents[1]


def _rss_kb() -> int:
    with open("/proc/self/status", encoding="utf-8") as status:
        for line in status:
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    raise RuntimeError("VmRSS missing from /proc/self/status")


def _call_and_growth_kb(fn):
    """Run fn and return (value, extra resident KiB, exception or None).

    A refusal is an exception. The memory sample still covers work done
    before that refusal, so decoding and then raising still fails the bound.
    """
    before = _rss_kb()
    peak = before
    stop = False

    def sample() -> None:
        nonlocal peak
        while not stop:
            current = _rss_kb()
            if current > peak:
                peak = current
            time.sleep(0.001)

    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    value = None
    caught = None
    try:
        value = fn()
    except Exception as exc:  # noqa: BLE001 - refusal may use any error type
        caught = exc
    finally:
        stop = True
        thread.join(timeout=1)
        peak = max(peak, _rss_kb())
    return value, peak - before, caught


def _install_missing_import(name: str, **attrs: object) -> None:
    if importlib.util.find_spec(name) is not None:
        return
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module


def _load_app():
    """Import the reception app without its model stack.

    Torch, Vosk, and Ollama are not on the decode path. They are satisfied
    only when this environment does not have them, so `src.app` can be imported.
    SciPy is imported first so a stand-in cannot disturb its import.
    """
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    if importlib.util.find_spec("torch") is None:
        dtype = type("dtype", (), {})
        torch = types.ModuleType("torch")
        torch.dtype = dtype
        torch.float32 = dtype()
        torch.bfloat16 = dtype()
        torch.Tensor = type("Tensor", (), {})
        torch.__version__ = "0"

        class _Mps:
            @staticmethod
            def is_available() -> bool:
                return False

            @staticmethod
            def is_built() -> bool:
                return False

        class _Cuda:
            @staticmethod
            def is_available() -> bool:
                return False

        torch.backends = types.SimpleNamespace(mps=_Mps, cuda=_Cuda)
        torch.cuda = _Cuda
        sys.modules["torch"] = torch

    _install_missing_import(
        "vosk",
        KaldiRecognizer=object,
        Model=object,
        SetLogLevel=lambda *args, **kwargs: None,
    )
    _install_missing_import("ollama", Client=object)
    _install_missing_import("sounddevice")

    from src.app import VoiceReceptionApp
    from src.stt.vosk_stt import VoskSTT

    return VoiceReceptionApp, VoskSTT


VoiceReceptionApp, VoskSTT = _load_app()


def _app():
    return VoiceReceptionApp(config={})


def _write_wav(path: Path, sample_rate: int, samples: np.ndarray) -> None:
    channels = 1 if samples.ndim == 1 else samples.shape[1]
    pcm = np.asarray(samples, dtype="<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


def _gradio_numpy(path: Path):
    """Decode the way the upload control does (`Audio.preprocess`, type numpy)."""
    component = Audio(type="numpy")
    decoded = component.preprocess(FileData(path=str(path)))
    assert decoded is not None
    sample_rate, data = decoded
    return int(sample_rate), data


def _assert_bounded(growth_kb: int, detail: str) -> None:
    assert growth_kb < MAX_GROWTH_KB, (
        f"{detail}: resident memory grew by {growth_kb} KiB, "
        f"past the {MAX_GROWTH_KB} KiB bound for a short recording"
    )


def _growth_in_fresh_process(*args: str) -> int:
    """Measure one case in a new interpreter.

    A later case in this process can reuse pages freed by an earlier huge
    allocation, so resident-set growth would under-report the bug.
    """
    completed = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), *args],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr[-2000:] or completed.stdout[-2000:])
    for line in reversed(completed.stdout.splitlines()):
        if line.startswith("GROWTH "):
            return int(line.split()[1])
    raise RuntimeError(completed.stdout[-2000:] or completed.stderr[-2000:])


def _child_case(argv: list[str]) -> int:
    case = argv[1]
    if case == "upload":
        work = Path(argv[2])
        sample_rate = int(argv[3])
        count = int(argv[4])
        wav = work / "crafted.wav"
        _write_wav(wav, sample_rate, np.full(count, 1, dtype=np.int16))
        decoded_rate, data = _gradio_numpy(wav)
        if decoded_rate != sample_rate or len(np.asarray(data)) != count:
            raise RuntimeError(f"upload control returned {decoded_rate} {len(data)}")
        _outputs, growth_kb, _caught = _call_and_growth_kb(
            lambda: list(_app().process_audio_streaming((decoded_rate, data)))
        )
        return growth_kb
    if case == "ptt-rate":
        work = Path(argv[2])
        webm = work / "crafted.webm"
        _encode_webm(webm, 1, 8000)
        payload = base64.b64encode(webm.read_bytes()).decode("ascii")
        _outputs, growth_kb, _caught = _call_and_growth_kb(
            lambda: list(_app().process_base64_audio(payload))
        )
        return growth_kb
    if case == "ptt-oversize":
        payload = base64.b64encode(b"\x00" * OVERSIZE_PCM_BYTES).decode("ascii")
        _outputs, growth_kb, _caught = _call_and_growth_kb(
            lambda: list(_app().process_base64_audio(payload))
        )
        return growth_kb
    if case == "recognize-file":
        work = Path(argv[2])
        wav = work / "crafted-file.wav"
        sf.write(wav, np.full(1500, 1, dtype=np.int16), 1, subtype="PCM_16")
        engine = VoskSTT.__new__(VoskSTT)
        engine.sample_rate = 16000
        seen = {"n": 0}

        def _recognize(audio: np.ndarray) -> str:
            seen["n"] = len(audio)
            return ""

        engine.recognize = _recognize
        _value, growth_kb, caught = _call_and_growth_kb(
            lambda: engine.recognize_file(str(wav))
        )
        if isinstance(caught, MemoryError):
            return MAX_GROWTH_KB + 1
        if seen["n"] >= 16000 * 60:
            return max(growth_kb, MAX_GROWTH_KB + 1)
        return growth_kb
    raise RuntimeError(f"unknown case {case}")


def _encode_webm(path: Path, sample_rate: int, sample_count: int) -> None:
    pcm = path.with_suffix(".raw")
    pcm.write_bytes(b"\x01\x00" * sample_count)
    completed = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "s16le",
            "-ar",
            str(sample_rate),
            "-ac",
            "1",
            "-i",
            str(pcm),
            "-c:a",
            "libvorbis",
            str(path),
        ],
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.decode("utf-8", errors="replace")[-500:])


def test_ordinary_upload_stays_within_a_short_utterance(tmp_path: Path) -> None:
    """Normal speech rates resample without a large allocation."""
    app = _app()
    native = tmp_path / "speech-16000.wav"
    _write_wav(native, 16000, np.zeros(3200, dtype=np.int16))
    decoded = _gradio_numpy(native)
    _outputs, growth_kb, caught = _call_and_growth_kb(
        lambda: list(app.process_audio_streaming(decoded))
    )
    assert caught is None, f"upload at 16 kHz was refused: {caught}"
    _assert_bounded(growth_kb, "upload at 16 kHz")

    # A common recording rate must not explode. Refusing it is allowed;
    # accepting it and resampling to 16 kHz is also allowed.
    wider = tmp_path / "speech-44100.wav"
    _write_wav(wider, 44100, np.zeros(8000, dtype=np.int16))
    decoded = _gradio_numpy(wider)
    _outputs, growth_kb, _caught = _call_and_growth_kb(
        lambda: list(app.process_audio_streaming(decoded))
    )
    _assert_bounded(growth_kb, "upload at 44.1 kHz")


@pytest.mark.parametrize("sample_rate,count", [(1, 2000), (8, 4000)])
def test_upload_declared_rate_cannot_force_a_huge_allocation(
    tmp_path: Path, sample_rate: int, count: int
) -> None:
    """A few-kilobyte file must not expand to tens of millions of samples.

    The header rate is what the upload control returns. 2000 samples at 1 Hz
    is a 4 KB file and an output length of 2000 * 16000.
    """
    wav = tmp_path / "probe.wav"
    _write_wav(wav, sample_rate, np.full(count, 1, dtype=np.int16))
    decoded_rate, data = _gradio_numpy(wav)
    assert decoded_rate == sample_rate
    assert len(np.asarray(data)) == count
    assert wav.stat().st_size < 64 * 1024

    growth_kb = _growth_in_fresh_process(
        "upload", str(tmp_path), str(sample_rate), str(count)
    )
    _assert_bounded(
        growth_kb,
        f"upload of {count} samples declared at {sample_rate} Hz "
        f"({wav.stat().st_size} bytes)",
    )


def test_ordinary_push_to_talk_stays_within_a_short_utterance(tmp_path: Path) -> None:
    webm = tmp_path / "speech.webm"
    _encode_webm(webm, 16000, 3200)
    payload = base64.b64encode(webm.read_bytes()).decode("ascii")
    _outputs, growth_kb, caught = _call_and_growth_kb(
        lambda: list(_app().process_base64_audio(payload))
    )
    assert caught is None, f"push-to-talk at 16 kHz was refused: {caught}"
    _assert_bounded(growth_kb, "push-to-talk at 16 kHz")


def test_push_to_talk_declared_rate_cannot_force_a_huge_allocation(
    tmp_path: Path,
) -> None:
    """WebM whose decoded rate is 1 Hz must not be expanded to 16 kHz in memory."""
    webm = tmp_path / "probe.webm"
    _encode_webm(webm, 1, 8000)
    payload = base64.b64encode(webm.read_bytes()).decode("ascii")
    assert len(payload) < 64 * 1024

    growth_kb = _growth_in_fresh_process("ptt-rate", str(tmp_path))
    _assert_bounded(
        growth_kb,
        f"push-to-talk payload of {len(payload)} base64 characters",
    )


def test_push_to_talk_refuses_oversized_payload_before_decoding_it() -> None:
    """A payload far past a short utterance is refused before it is decoded.

    Allocating the decoded bytes and only then failing still counts: the
    process has already paid for the buffer.
    """
    growth_kb = _growth_in_fresh_process("ptt-oversize")
    assert growth_kb < MAX_OVERSIZE_GROWTH_KB, (
        f"push-to-talk decoded a {OVERSIZE_PCM_BYTES} byte payload "
        f"(resident memory grew by {growth_kb} KiB) before refusing it"
    )


def test_recognize_file_declared_rate_cannot_force_a_huge_allocation(
    tmp_path: Path,
) -> None:
    """The file recognizer uses the same sample-count times 16000 formula."""
    wav = tmp_path / "probe-file.wav"
    sf.write(wav, np.full(1500, 1, dtype=np.int16), 1, subtype="PCM_16")
    read_back, rate = sf.read(wav, dtype="int16")
    assert int(rate) == 1
    assert len(read_back) == 1500

    growth_kb = _growth_in_fresh_process("recognize-file", str(tmp_path))
    _assert_bounded(growth_kb, "recognize_file at a declared rate of 1 Hz")


if __name__ == "__main__":
    print(f"GROWTH {_child_case(sys.argv)}")
