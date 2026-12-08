"""Node-pack logging must never die on a Windows code page.

Measured 2026-12-08 on a de-DE Windows host (SCARYMACHINE, cp1252 console):
ComfyUI's ``app/logger.py`` replaces ``sys.stdout`` with a ``LogInterceptor``
wrapper that inherits the original code page, so the pack's previous
reconfigure of ``sys.__stdout__`` alone left ``print()`` on cp1252 and the
emoji startup banner raised ``UnicodeEncodeError`` — killing the whole
node-pack import ("Cannot import ... 'charmap' codec can't encode
character '\U0001f408'"). The fix reconfigures the live streams and keeps a
print fallback for streams that cannot be reconfigured at all.
"""
import importlib.util
import sys
from pathlib import Path

HELPER = Path(__file__).resolve().parents[1] / "nodes" / "helper_logging.py"


def _load_fresh():
    """Import nodes/helper_logging.py fresh (module-level stream setup runs)."""
    name = "dasiwa_helper_logging_under_test"
    sys.modules.pop(name, None)
    spec = importlib.util.spec_from_file_location(name, HELPER)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(name, None)
    return module


class _ReconfigurableStream:
    def __init__(self):
        self.reconfigured = []

    def reconfigure(self, **kwargs):
        self.reconfigured.append(kwargs)


class _StubbornCp1252Stream:
    """No reconfigure support; writes raise on non-cp1252 characters, like a
    real cp1252 TextIOWrapper under a host that ignored the reconfigure."""

    encoding = "cp1252"

    def __init__(self):
        self.written = []

    def write(self, data):
        data.encode(self.encoding)  # raises UnicodeEncodeError on the emoji
        self.written.append(data)


def test_live_and_original_streams_both_reconfigured(monkeypatch):
    live, original = _ReconfigurableStream(), _ReconfigurableStream()
    monkeypatch.setattr(sys, "stdout", live)
    monkeypatch.setattr(sys, "__stdout__", original)
    monkeypatch.setattr(sys, "stderr", _ReconfigurableStream())
    monkeypatch.setattr(sys, "__stderr__", _ReconfigurableStream())
    _load_fresh()
    # The bug: only sys.__stdout__ was reconfigured; print() uses sys.stdout.
    assert live.reconfigured == [{"encoding": "utf-8", "errors": "replace"}]
    assert original.reconfigured == [{"encoding": "utf-8", "errors": "replace"}]


def test_logging_survives_a_stream_that_cannot_be_reconfigured(monkeypatch):
    stubborn = _StubbornCp1252Stream()
    monkeypatch.setattr(sys, "stdout", stubborn)
    monkeypatch.setattr(sys, "__stdout__", stubborn)
    monkeypatch.setattr(sys, "stderr", _StubbornCp1252Stream())
    monkeypatch.setattr(sys, "__stderr__", _StubbornCp1252Stream())
    module = _load_fresh()  # must not raise despite the failed reconfigure
    module.log_dasiwa("Nodes", "Loaded 44 nodes. \U0001f408")  # must not raise
    written = "".join(stubborn.written)
    assert written and "\U0001f408" not in written
    assert "?" in written  # replaced, message otherwise intact
    assert "Loaded 44 nodes" in written


def test_startup_summary_prints_on_a_cp1252_console(monkeypatch):
    stubborn = _StubbornCp1252Stream()
    monkeypatch.setattr(sys, "stdout", stubborn)
    monkeypatch.setattr(sys, "__stdout__", stubborn)
    monkeypatch.setattr(sys, "stderr", _StubbornCp1252Stream())
    monkeypatch.setattr(sys, "__stderr__", _StubbornCp1252Stream())
    module = _load_fresh()
    module.log_startup_summary(44)  # the exact call that killed the import
    assert any("44" in w for w in stubborn.written)
