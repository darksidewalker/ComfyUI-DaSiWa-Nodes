"""The Civitai by-hash lookup is the pack's only outbound request; pin its boundaries.

Regression gate for the 0.5.70 hardening: the request already went to a module-constant
Civitai URL (the sha256 of a LoRA the user selected through folder_paths is the only variable),
which the Comfy Registry scanner reports as `python_network_operations`. The lookup now also
refuses any non-https or non-pinned destination, follows no redirects, and caps the response
before json.loads, so the reviewed data flow cannot widen without failing these tests.
"""
import http.server
import importlib.util
import json
import sys
import threading
import types
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from aiohttp import web

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT.parent / "ComfyUI"))
sys.modules.setdefault("server", types.SimpleNamespace(
    PromptServer=types.SimpleNamespace(instance=types.SimpleNamespace(routes=web.RouteTableDef()))))
spec = importlib.util.spec_from_file_location("lora_info_guards", ROOT / "nodes/lora_info.py")
lora = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = lora
spec.loader.exec_module(lora)


def test_the_two_pinned_lookup_urls_pass_the_guard():
    for template in (lora.CIVITAI_BY_HASH_URL, lora.CIVITAI_BY_HASH_URL_RED):
        url = template.format("a" * 64)
        assert lora.civitai_url_allowed(url), url
        assert lora.civitai_base_url("red") == "https://civitai.red"
        assert lora.civitai_base_url("com") == "https://civitai.com"


def test_the_digest_the_route_actually_sends_passes_the_guard(tmp_path):
    """The lookup key comes from sha256_file, so the producer and the guard must agree."""
    model = tmp_path / "model.safetensors"
    model.write_bytes(b"a small fake LoRA")
    sha = lora.sha256_file(str(model))
    assert len(sha) == 64 and all(character in "0123456789abcdef" for character in sha)
    for template in (lora.CIVITAI_BY_HASH_URL, lora.CIVITAI_BY_HASH_URL_RED):
        assert lora.civitai_url_allowed(template.format(sha)), template


@pytest.mark.parametrize("url", [
    "http://civitai.com/api/v1/model-versions/by-hash/" + "a" * 64,        # plaintext
    "https://civitai.com.evil.test/api/v1/model-versions/by-hash/" + "a" * 64,   # subdomain suffix trick
    "https://evil.test/api/v1/model-versions/by-hash/" + "a" * 64,         # other host
    "https://civitai.com:8443/api/v1/model-versions/by-hash/" + "a" * 64,  # non-standard port
    "https://user:[REDACTED]@civitai.com/api/v1/model-versions/by-hash/" + "a" * 64,  # userinfo
    "https://civitai.com/api/v1/model-versions/by-hash/" + "a" * 64 + "?next=x",      # query
    "https://civitai.com/api/v1/model-versions/by-hash/" + "a" * 64 + "#frag",        # fragment
    "https://civitai.com/api/v1/model-versions/by-hash/..%2F..%2Fsecrets",  # encoded traversal
    "https://civitai.com/api/v1/model-versions/by-hash/../../secrets",      # raw traversal
    "https://civitai.com/api/v1/model-versions/by-hash/" + "A" * 64,       # not a lowercase digest
    "https://civitai.com/api/v1/model-versions/by-hash/" + "a" * 63,       # wrong length
    "https://civitai.com/api/v1/other/endpoint/" + "a" * 64,               # other endpoint
    "file:///etc/passwd",
    "", None, 42, ["https://civitai.com"],
])
def test_every_other_destination_is_refused(url):
    assert lora.civitai_url_allowed(url) is False


def test_a_refused_url_never_reaches_the_network(monkeypatch):
    def opener():
        raise AssertionError("must not build an opener for a refused URL")
    monkeypatch.setattr(lora, "civitai_opener", opener)
    for url in ("http://civitai.com/api/v1/model-versions/by-hash/" + "a" * 64, "https://evil.test/x"):
        assert lora.fetch_civitai(url) is None


class _Response:
    def __init__(self, body):
        self._body = body

    def read(self, size=-1):
        return self._body if size < 0 else self._body[:size]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _Opener:
    def __init__(self, body):
        self.body = body
        self.requests = 0

    def open(self, request, timeout=None):
        self.requests += 1
        self.timeout = timeout
        return _Response(self.body)


def test_a_normal_response_is_parsed_and_the_timeout_survives(monkeypatch):
    opener = _Opener(json.dumps({"id": 1, "name": "a LoRA"}).encode())
    monkeypatch.setattr(lora, "civitai_opener", lambda: opener)
    found = lora.fetch_civitai(lora.CIVITAI_BY_HASH_URL.format("b" * 64))
    assert found == {"id": 1, "name": "a LoRA"}
    assert opener.requests == 1 and opener.timeout == lora.CIVITAI_TIMEOUT


@pytest.mark.parametrize("body", [b"x" * (lora.CIVITAI_MAX_BYTES + 100), b"not json", b""])
def test_oversized_or_malformed_bodies_are_dropped(monkeypatch, body):
    monkeypatch.setattr(lora, "civitai_opener", lambda: _Opener(body))
    assert lora.fetch_civitai(lora.CIVITAI_BY_HASH_URL_RED.format("c" * 64)) is None


def test_a_http_error_still_reads_as_not_found(monkeypatch):
    class Failing:
        def open(self, request, timeout=None):
            raise urllib.error.HTTPError(request.full_url, 404, "not found", {}, None)
    monkeypatch.setattr(lora, "civitai_opener", lambda: Failing())
    assert lora.fetch_civitai(lora.CIVITAI_BY_HASH_URL.format("d" * 64)) is None


class _Redirecting(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/redirect"):
            self.send_response(302)
            self.send_header("Location", "/landed")
            self.end_headers()
        else:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"landed": true}')

    def log_message(self, *args):
        pass


def test_the_opener_follows_no_redirects():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Redirecting)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_port}"
        with urllib.request.urlopen(f"{base}/landed", timeout=5) as plain:
            assert json.loads(plain.read()) == {"landed": True}
        opener = lora.civitai_opener()
        with pytest.raises(urllib.error.HTTPError) as refused:
            opener.open(urllib.request.Request(f"{base}/redirect"), timeout=5)
        assert refused.value.code == 302   # reported to the caller, never followed
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
