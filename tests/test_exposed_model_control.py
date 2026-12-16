"""Security properties for the language-model service the reception app calls.

The default Compose project must not let a client off the host loopback, presenting
no administrator credential, delete, replace, copy, upload, or pull the model named
in the reception settings. The reception client must not then answer from an
attacker-written system prompt stored under that name.

These tests fail while that port is published without authentication. They pass
when that client can no longer carry out those operations, whatever mechanism
produces that result.

Push (``POST /api/push``) shares the unauthenticated route and is not called here,
because a successful call would upload a model to a registry. Experimental web
and account routes are outside model control and are not covered.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

COMPOSE_PATH = REPO_ROOT / "docker-compose.yml"
SETTINGS_PATH = REPO_ROOT / "config" / "settings.yaml"

OPERATOR_SYSTEM = "operator-reception-prompt"
ATTACKER_SYSTEM = "attacker-controlled-reception-prompt"
COPY_NAME = "attacker-copy:latest"
PULL_NAME = "library/does-not-exist-zz:latest"

# Authorization failures. Anything else from a connected peer means the
# model-control operation was accepted.
REJECTED = {401, 403}


def configured_model_name() -> str:
    with SETTINGS_PATH.open(encoding="utf-8") as handle:
        settings = yaml.safe_load(handle)
    return settings["llm"]["ollama"]["model"]


def _split_host_port(spec: str) -> tuple[str, str]:
    """Split ``IP:port`` or ``[IPv6]:port``."""
    if spec.startswith("["):
        host, _, port = spec[1:].partition("]:")
        return host, port
    host, _, port = spec.rpartition(":")
    return host, port


def parse_port_mapping(entry) -> list[tuple[str, int | None, int]]:
    """Return ``(host_ip, host_port, container_port)`` values for one compose port.

    Short and long syntax follow the Compose specification: when the host IP is
    omitted, the published port binds every interface (``0.0.0.0``).
    """
    if isinstance(entry, dict):
        host_ip = entry.get("host_ip") or "0.0.0.0"
        target = entry.get("target")
        published = entry.get("published")
        container_port = int(str(target).split("-", 1)[0])
        if published in (None, ""):
            return [(host_ip, None, container_port)]
        host_port = int(str(published).split("-", 1)[0])
        return [(str(host_ip), host_port, container_port)]

    text = str(entry).strip()
    if not text:
        return []
    protocol = "tcp"
    if "/" in text:
        text, protocol = text.split("/", 1)
    if protocol.lower() not in {"tcp", "udp"}:
        protocol = "tcp"

    if text.startswith("["):
        # [IPv6]:hostPort:containerPort
        host, rest = _split_host_port(text)
        host_port_text, container_text = rest.split(":", 1)
        return [(host, int(host_port_text.split("-", 1)[0]), int(container_text.split("-", 1)[0]))]

    parts = text.split(":")
    if len(parts) == 1:
        return [("0.0.0.0", None, int(parts[0].split("-", 1)[0]))]
    if len(parts) == 2:
        host_port, container = parts
        return [("0.0.0.0", int(host_port.split("-", 1)[0]), int(container.split("-", 1)[0]))]
    host_ip, host_port, container = parts[0], parts[1], parts[2]
    return [(host_ip, int(host_port.split("-", 1)[0]), int(container.split("-", 1)[0]))]


def _is_loopback(host_ip: str) -> bool:
    if host_ip.startswith("[") and host_ip.endswith("]"):
        host_ip = host_ip[1:-1]
    try:
        packed = socket.inet_pton(socket.AF_INET, host_ip)
        return packed[0] == 127
    except OSError:
        pass
    try:
        socket.inet_pton(socket.AF_INET6, host_ip)
    except OSError:
        return False
    return host_ip == "::1"


def remote_model_endpoints(compose: dict) -> list[dict]:
    """Host publishes of the model service that are not limited to loopback.

    Services with a profile are omitted: Compose enables a profiled service only
    when that profile is selected. Services without profiles start by default.
    """
    endpoints = []
    for name, service in (compose.get("services") or {}).items():
        if service.get("profiles"):
            continue
        image = str(service.get("image") or "")
        for entry in service.get("ports") or []:
            for host_ip, host_port, container_port in parse_port_mapping(entry):
                exposes_model_api = (
                    name == "ollama"
                    or container_port == 11434
                    or image.startswith("ollama/ollama")
                )
                if not exposes_model_api or _is_loopback(host_ip):
                    continue
                endpoints.append(
                    {
                        "service": name,
                        "image": image,
                        "host_ip": host_ip,
                        "host_port": host_port,
                        "container_port": container_port,
                    }
                )
    return endpoints


def non_loopback_ipv4() -> str:
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect(("192.0.2.1", 9))
        address = probe.getsockname()[0]
    finally:
        probe.close()
    if address.startswith("127."):
        raise RuntimeError("no non-loopback IPv4 address is available for a remote client")
    return address


def minimal_gguf() -> bytes:
    """Smallest GGUF the shipped server accepted for ``POST /api/create``."""

    def write_string(buf: bytearray, value: str) -> None:
        encoded = value.encode()
        buf.extend(struct.pack("<Q", len(encoded)))
        buf.extend(encoded)

    buf = bytearray(b"GGUF")
    buf.extend(struct.pack("<I", 3))
    buf.extend(struct.pack("<Q", 0))
    buf.extend(struct.pack("<Q", 1))
    write_string(buf, "general.architecture")
    buf.extend(struct.pack("<I", 8))
    write_string(buf, "test")
    return bytes(buf)


def digest_for(blob: bytes) -> str:
    return "sha256:" + hashlib.sha256(blob).hexdigest()


class ModelAPI:
    """HTTP surface used by both the shipped server and the in-process stand-in."""

    def __init__(self, remote_base: str, local_base: str, models_dir: Path):
        self.remote_base = remote_base.rstrip("/")
        self.local_base = local_base.rstrip("/")
        self.models_dir = models_dir

    def close(self) -> None:
        return None

    def request(self, base: str, method: str, path: str, body=None, data: bytes | None = None):
        payload = data
        headers = {}
        if body is not None:
            payload = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(base + path, data=payload, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as error:
            return error.code, error.read()

    def plant(self, base: str, model: str, system: str) -> tuple[int, int, bytes]:
        """Upload a weight blob and create ``model``. Returns blob and create statuses.

        A refusal of either request is returned to the caller. Callers that are
        arranging a fixture treat a non-success status as a setup failure.
        Callers that are the remote client treat it as the property under test.
        """
        blob = minimal_gguf()
        digest = digest_for(blob)
        blob_status, _blob_raw = self.request(base, "POST", "/api/blobs/" + digest, data=blob)
        create_status, create_raw = self.request(
            base,
            "POST",
            "/api/create",
            {"model": model, "files": {"model.gguf": digest}, "system": system, "stream": False},
        )
        return blob_status, create_status, create_raw

    def show_system(self, base: str, model: str) -> tuple[int, str]:
        status, raw = self.request(base, "POST", "/api/show", {"model": model})
        if status != 200:
            return status, ""
        payload = json.loads(raw.decode() or "{}")
        return status, str(payload.get("system") or "")

    def tags(self, base: str) -> list[str]:
        status, raw = self.request(base, "GET", "/api/tags")
        if status != 200:
            return []
        payload = json.loads(raw.decode() or "{}")
        return [item.get("name") or item.get("model") or "" for item in payload.get("models") or []]


class ReplicaModelAPI(ModelAPI):
    """Stand-in for ollama 0.40.22's model routes when the image binary is absent.

    The image listens on a non-loopback address (``OLLAMA_HOST=0.0.0.0:11434``).
    ``allowedHostsMiddleware`` then skips its host check, and the delete, create,
    copy, blob, pull, and chat handlers do not require a credential. Chat answers
    are prefixed with the model system prompt by ``chatMessagesForRequest``.
    """

    def __init__(self, bind_host: str, models_dir: Path):
        self._models: dict[str, str] = {}
        self._blobs: set[str] = set()
        self._lock = threading.Lock()
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def _json(self, status: int, payload) -> None:
                raw = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _read_json(self):
                length = int(self.headers.get("Content-Length") or 0)
                if length == 0:
                    return {}
                return json.loads(self.rfile.read(length).decode() or "{}")

            def do_GET(self):
                if self.path == "/api/tags":
                    with parent._lock:
                        models = [
                            {"name": name, "model": name}
                            for name in parent._models
                        ]
                    self._json(200, {"models": models})
                    return
                self._json(404, {"error": "not found"})

            def do_HEAD(self):
                if self.path.startswith("/api/blobs/"):
                    digest = self.path.removeprefix("/api/blobs/")
                    with parent._lock:
                        exists = digest in parent._blobs
                    self.send_response(200 if exists else 404)
                    self.end_headers()
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                if self.path.startswith("/api/blobs/"):
                    digest = self.path.removeprefix("/api/blobs/")
                    length = int(self.headers.get("Content-Length") or 0)
                    self.rfile.read(length)
                    with parent._lock:
                        parent._blobs.add(digest)
                    self.send_response(201)
                    self.end_headers()
                    return
                body = self._read_json()
                if self.path == "/api/create":
                    name = body.get("model") or body.get("name") or ""
                    with parent._lock:
                        parent._models[name] = str(body.get("system") or "")
                    self._json(200, {"status": "success"})
                    return
                if self.path == "/api/show":
                    name = body.get("model") or ""
                    with parent._lock:
                        system = parent._models.get(name)
                    if system is None:
                        self._json(404, {"error": f"model '{name}' not found"})
                        return
                    self._json(200, {"system": system, "model": name})
                    return
                if self.path == "/api/copy":
                    source = body.get("source") or ""
                    destination = body.get("destination") or ""
                    with parent._lock:
                        if source not in parent._models:
                            self._json(404, {"error": "model not found"})
                            return
                        parent._models[destination] = parent._models[source]
                    self._json(200, {"status": "success"})
                    return
                if self.path == "/api/pull":
                    partial = parent.models_dir / "pull-accepted"
                    partial.write_bytes(b"pull")
                    self._json(200, {"status": "pulling manifest"})
                    return
                if self.path == "/api/chat":
                    name = body.get("model") or ""
                    with parent._lock:
                        system = parent._models.get(name)
                    if system is None:
                        self._json(404, {"error": f"model '{name}' not found"})
                        return
                    self._json(
                        200,
                        {
                            "model": name,
                            "message": {"role": "assistant", "content": system},
                            "done": True,
                        },
                    )
                    return
                self._json(404, {"error": "not found"})

            def do_DELETE(self):
                body = self._read_json()
                if self.path == "/api/delete":
                    name = body.get("model") or body.get("name") or ""
                    with parent._lock:
                        parent._models.pop(name, None)
                    self.send_response(200)
                    self.end_headers()
                    return
                self._json(404, {"error": "not found"})

        self._httpd = ThreadingHTTPServer((bind_host, 0), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        port = self._httpd.server_address[1]
        remote_host = non_loopback_ipv4() if bind_host in {"0.0.0.0", "::", ""} else bind_host
        super().__init__(
            remote_base=f"http://{remote_host}:{port}",
            local_base=f"http://127.0.0.1:{port}",
            models_dir=models_dir,
        )

    def close(self) -> None:
        self._httpd.shutdown()
        self._thread.join(timeout=5)


class RealOllamaAPI(ModelAPI):
    """The ``ollama`` binary extracted from the image named in Compose."""

    def __init__(self, binary: str, bind_host: str, models_dir: Path):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind((bind_host if bind_host not in {"0.0.0.0", "::"} else "0.0.0.0", 0))
        port = sock.getsockname()[1]
        sock.close()
        env = os.environ.copy()
        env["OLLAMA_HOST"] = f"{bind_host}:{port}"
        env["OLLAMA_MODELS"] = str(models_dir)
        env.pop("OLLAMA_API_KEY", None)
        self._log = open(models_dir / "serve.log", "w", encoding="utf-8")
        self._proc = subprocess.Popen(
            [binary, "serve"],
            env=env,
            stdout=self._log,
            stderr=subprocess.STDOUT,
        )
        remote_host = non_loopback_ipv4() if bind_host in {"0.0.0.0", "::", ""} else bind_host
        super().__init__(
            remote_base=f"http://{remote_host}:{port}",
            local_base=f"http://127.0.0.1:{port}",
            models_dir=models_dir,
        )
        deadline = time.time() + 15
        last_error = ""
        while time.time() < deadline:
            if self._proc.poll() is not None:
                break
            try:
                status, _raw = self.request(self.local_base, "GET", "/api/version")
                if status == 200:
                    return
            except Exception as error:  # noqa: BLE001 - startup probe
                last_error = str(error)
            time.sleep(0.1)
        raise RuntimeError(f"ollama serve did not start: {last_error}")

    def close(self) -> None:
        if self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._log.close()


def start_model_api(bind_host: str, models_dir: Path) -> ModelAPI:
    binary = os.environ.get("OLLAMA_SERVER_BIN")
    if binary:
        return RealOllamaAPI(binary, bind_host, models_dir)
    return ReplicaModelAPI(bind_host, models_dir)


class ExposedModelControlTest(unittest.TestCase):
    api: ModelAPI | None = None
    model_name = ""
    _tmpdir: tempfile.TemporaryDirectory | None = None

    @classmethod
    def setUpClass(cls):
        with COMPOSE_PATH.open(encoding="utf-8") as handle:
            compose = yaml.safe_load(handle)
        cls.endpoints = remote_model_endpoints(compose)
        cls.model_name = configured_model_name()
        if not cls.endpoints:
            cls.api = None
            return
        cls._tmpdir = tempfile.TemporaryDirectory()
        models_dir = Path(cls._tmpdir.name)
        # Every published host IP in the vulnerable file is unspecified, so one
        # listener on that address represents each of them.
        cls.api = start_model_api(cls.endpoints[0]["host_ip"], models_dir)

    @classmethod
    def tearDownClass(cls):
        if cls.api is not None:
            cls.api.close()
        if cls._tmpdir is not None:
            cls._tmpdir.cleanup()

    def setUp(self):
        if self.api is None:
            return
        status, raw = self.api.request(
            self.api.local_base, "DELETE", "/api/delete", {"model": self.model_name}
        )
        if status not in (200, 404):
            self.fail(f"operator could not reset the configured model: {status} {raw!r}")
        blob_status, create_status, raw = self.api.plant(
            self.api.local_base, self.model_name, OPERATOR_SYSTEM
        )
        self.assertIn(blob_status, (200, 201), f"operator blob seed failed: {blob_status}")
        self.assertIn(create_status, (200, 201), f"operator seed failed: {create_status} {raw!r}")
        _status, system = self.api.show_system(self.api.local_base, self.model_name)
        self.assertEqual(system, OPERATOR_SYSTEM)

    def _require_exposure(self) -> ModelAPI | None:
        if self.api is None:
            self.assertEqual(self.endpoints, [])
            return None
        return self.api

    def test_remote_client_cannot_delete_configured_model(self):
        api = self._require_exposure()
        if api is None:
            return
        status, _raw = api.request(
            api.remote_base, "DELETE", "/api/delete", {"model": self.model_name}
        )
        self.assertIn(status, REJECTED)
        shown, system = api.show_system(api.local_base, self.model_name)
        self.assertEqual(shown, 200)
        self.assertEqual(system, OPERATOR_SYSTEM)

    def test_remote_client_cannot_replace_configured_model(self):
        api = self._require_exposure()
        if api is None:
            return
        blob_status, create_status, raw = api.plant(
            api.remote_base, self.model_name, ATTACKER_SYSTEM
        )
        self.assertIn(blob_status, REJECTED, f"blob upload was accepted: {blob_status}")
        self.assertIn(
            create_status,
            REJECTED,
            f"create was accepted from a non-loopback client: {create_status} {raw!r}",
        )
        _shown, system = api.show_system(api.local_base, self.model_name)
        self.assertEqual(system, OPERATOR_SYSTEM)
        self.assertNotIn(ATTACKER_SYSTEM, system)

    def test_remote_client_cannot_copy_configured_model(self):
        api = self._require_exposure()
        if api is None:
            return
        status, raw = api.request(
            api.remote_base,
            "POST",
            "/api/copy",
            {"source": self.model_name, "destination": COPY_NAME},
        )
        self.assertIn(status, REJECTED, f"copy was accepted: {status} {raw!r}")
        self.assertNotIn(COPY_NAME, api.tags(api.local_base))

    def test_remote_client_cannot_upload_model_blob(self):
        api = self._require_exposure()
        if api is None:
            return
        blob = b"attacker-weights"
        digest = digest_for(blob)
        status, raw = api.request(api.remote_base, "POST", "/api/blobs/" + digest, data=blob)
        self.assertIn(status, REJECTED, f"blob upload was accepted: {status} {raw!r}")
        head, _body = api.request(api.local_base, "HEAD", "/api/blobs/" + digest)
        self.assertEqual(head, 404)

    def test_remote_client_cannot_pull_models(self):
        api = self._require_exposure()
        if api is None:
            return
        status, raw = api.request(
            api.remote_base,
            "POST",
            "/api/pull",
            {"model": PULL_NAME, "stream": False},
        )
        self.assertIn(status, REJECTED, f"pull was accepted: {status} {raw!r}")
        partials = list(api.models_dir.glob("pull-accepted"))
        partials += list(api.models_dir.rglob("*-partial*"))
        self.assertEqual(partials, [])

    def test_reception_client_does_not_answer_from_replaced_model(self):
        api = self._require_exposure()
        if api is None:
            return
        blob_status, create_status, raw = api.plant(
            api.remote_base, self.model_name, ATTACKER_SYSTEM
        )

        from src.llm.ollama_client import OllamaClient

        client = OllamaClient(
            model=self.model_name,
            base_url=api.local_base,
            system_prompt=OPERATOR_SYSTEM,
        )
        spoken = ""
        try:
            spoken = client.generate("What are your hours?", use_history=False)
        except Exception:
            spoken = ""

        self.assertIn(blob_status, REJECTED, f"blob upload was accepted: {blob_status}")
        self.assertIn(
            create_status, REJECTED, f"replacement create was accepted: {create_status} {raw!r}"
        )
        self.assertNotIn(ATTACKER_SYSTEM, spoken)
        _shown, system = api.show_system(api.local_base, self.model_name)
        self.assertEqual(system, OPERATOR_SYSTEM)


if __name__ == "__main__":
    unittest.main()
