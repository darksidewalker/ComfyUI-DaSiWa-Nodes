"""Issue #107: Forge leaves a model loaded when the setting, or a server on another machine, says so."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from nodes import llm_backends as backends

REMOTE, HERE = "http://192.0.2.7:11434", "http://127.0.0.1:11434"


@pytest.mark.parametrize("policy,here,remote", [
    (None, False, True), ("local", False, True), ("always", False, False), ("never", True, True), ("typo", False, True),
])
def test_the_setting_decides_per_server(policy, here, remote):
    for address, kept in ((HERE, here), (REMOTE, remote)):
        found = backends.backends({"ollama_url": address, "openai_url": address, "unload_after": policy})
        assert (found["ollama"].keep_loaded, found["openai"].keep_loaded) == (kept, kept)
        assert not getattr(found["local"], "keep_loaded", False)


def test_a_kept_model_gets_no_unload_and_no_keep_alive(monkeypatch):
    sent = []

    def stream(url, payload, *args, **kwargs):
        sent.append(payload)
        yield json.dumps({"message": {"content": "ok"}, "done": True})

    monkeypatch.setattr(backends, "_stream_lines", stream)
    monkeypatch.setattr(backends, "_http", lambda *a, **k: pytest.fail("asked the server to unload"))
    monkeypatch.setattr(backends.urlrequest, "urlopen", lambda *a, **k: pytest.fail("asked the server to unload"))
    found = backends.backends({"ollama_url": REMOTE, "openai_url": REMOTE})
    assert found["ollama"].chat("m", "s", "u", [], {}, 4096, 5, keep_alive="60s")[0] == "ok"
    assert "keep_alive" not in sent[0]
    assert found["ollama"].unload("m") is False and found["openai"].unload("m") is False
    # The workflow nodes build their own server and keep their cache_mode.
    backends.Ollama(REMOTE).chat("m", "s", "u", [], {}, 4096, 5)
    assert sent[1]["keep_alive"] == 0
