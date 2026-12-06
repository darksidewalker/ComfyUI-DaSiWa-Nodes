"""Where an LLM backend URL may come from — the answer to the Registry's SSRF question.

The pack calls out to LLM servers (`nodes/llm_backends.py`, `nodes/llm_runtime.py`). This gate
pins the reviewed rule: an endpoint is operator configuration — `DASIWA_LLM_*` environment
variables or the local user's comfy.settings.json — never a value a workflow graph supplies,
and the local GGUF runtime talks only to its loopback constant. `_workflow_url` is the validator
both sources pass through.
"""
import importlib.util
import os
import sys
import types
from pathlib import Path

import pytest
from aiohttp import web

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT.parent / "ComfyUI"))
sys.modules.setdefault("server", types.SimpleNamespace(
    PromptServer=types.SimpleNamespace(instance=types.SimpleNamespace(routes=web.RouteTableDef()))))


def load(dotted):
    """Import a pack module as part of the `nodes` package (the pack ships no __init__.py)."""
    if "nodes" not in sys.modules:
        package = types.ModuleType("nodes")
        package.__path__ = [str(ROOT / "nodes")]
        sys.modules["nodes"] = package
    return importlib.import_module(dotted)


llm = load("nodes.llm_backends")
runtime = load("nodes.llm_runtime")
real_comfy_settings = llm.comfy_settings


@pytest.fixture(autouse=True)
def _no_operator_configuration(monkeypatch):
    for name in ("DASIWA_LLM_OLLAMA_URL", "DASIWA_LLM_OPENAI_URL", "DASIWA_LLM_OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(llm, "comfy_settings", lambda: {})


def test_the_default_endpoint_is_loopback_ollama():
    settings = llm.workflow_server_settings()
    assert settings["ollama_url"] == "http://127.0.0.1:11434"
    assert settings["openai_url"] == "" and settings["openai_api_key"] == ""
    assert llm.DEFAULT_OLLAMA == "http://127.0.0.1:11434"
    assert runtime.OLLAMA_CHAT_URL == "http://127.0.0.1:11434/api/chat", "the GGUF runtime stays local"


def test_environment_configuration_wins_and_pairs_key_with_url(monkeypatch):
    monkeypatch.setenv("DASIWA_LLM_OPENAI_URL", "https://llm.example.test/v1")
    monkeypatch.setenv("DASIWA_LLM_OPENAI_API_KEY", "a key")
    settings = llm.workflow_server_settings()
    assert settings["openai_url"] == "https://llm.example.test/v1"
    assert settings["openai_api_key"] == "a key"


def test_a_key_never_travels_without_its_configured_url(monkeypatch):
    """An env key alone must not attach to a URL from another source."""
    monkeypatch.setattr(llm, "comfy_settings", lambda: {
        "openai_url": "http://127.0.0.1:1234/v1", "openai_api_key": "saved key", "ollama_url": ""})
    monkeypatch.setenv("DASIWA_LLM_OPENAI_API_KEY", "env key only")
    settings = llm.workflow_server_settings()
    assert settings["openai_url"] == "http://127.0.0.1:1234/v1"
    assert settings["openai_api_key"] == "saved key"


def test_multi_user_installations_ignore_the_saved_single_user_file(monkeypatch):
    import comfy.cli_args
    monkeypatch.setattr(comfy.cli_args.args, "multi_user", True, raising=False)
    monkeypatch.setattr(llm, "comfy_settings", lambda: {
        "openai_url": "http://127.0.0.1:1234/v1", "openai_api_key": "saved key", "ollama_url": ""})
    settings = llm.workflow_server_settings()
    assert settings["openai_url"] == "" and settings["openai_api_key"] == ""


@pytest.mark.parametrize("url", [
    "http://127.0.0.1:11434", "https://llm.example.test/v1", "http://[::1]:11434",
    "http://127.0.0.1:11434/",                       # trailing slash normalised
])
def test_the_validator_accepts_plain_http_endpoints(url):
    assert llm._workflow_url(url).rstrip("/") == url.rstrip("/")


@pytest.mark.parametrize("url", [
    "http://user:[REDACTED]@127.0.0.1:11434",  # credentials in the URL
    "http://127.0.0.1:11434/?key=secret",                        # query
    "http://127.0.0.1:11434#frag",                               # fragment
    "file:///etc/passwd",
    "gopher://127.0.0.1:11434/_fetch",
    "127.0.0.1:11434",                                           # scheme-less
    "http://",                                                   # no host
    "http://127.0.0.1:99999",                                    # port out of range
    "http://127.0.0.1:11434 /chat",                              # whitespace
    "http://127.0.0.1:11434/\nx",                                # control character
])
def test_the_validator_rejects_everything_else(url):
    with pytest.raises(llm.ForgeError):
        llm._workflow_url(url)


def test_the_saved_single_user_file_is_read_from_the_local_user_directory(tmp_path, monkeypatch):
    """comfy_settings() reads ComfyUI's own settings file, not a path from the graph."""
    import folder_paths
    monkeypatch.setattr(folder_paths, "get_user_directory", lambda: str(tmp_path))
    settings_file = tmp_path / "default" / "comfy.settings.json"
    settings_file.parent.mkdir(parents=True)
    settings_file.write_text('{"DaSiWa.H3Forge.OpenAIURL": "http://127.0.0.1:8080/v1", '
                             '"DaSiWa.H3Forge.OpenAIKey": "local key"}', encoding="utf-8")
    assert real_comfy_settings() == {
        "openai_url": "http://127.0.0.1:8080/v1", "openai_api_key": "local key", "ollama_url": ""}


@pytest.mark.parametrize("url,expected", [
    ("http://127.0.0.1:11434", True), ("http://localhost:11434", True), ("http://[::1]:11434", True),
    ("http://192.168.0.9:11434", False), ("http://api.openai.com", False),
])
def test_loopback_detection_used_by_the_forge_nodes(url, expected):
    assert llm._is_this_machine(url) is expected
