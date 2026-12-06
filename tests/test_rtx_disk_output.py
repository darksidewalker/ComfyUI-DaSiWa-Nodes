"""Disk output tier of the RTX Upscaler & Refiner (issue #86).

No CUDA, no SDK and no multi-GiB allocation: the RAM budget and the mmap helper are
monkeypatched, so these tests only pin the allocation *policy* and its messages.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

COMFY = str(Path(__file__).resolve().parents[2] / "ComfyUI")
sys.path.append(COMFY)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nodes"))
import nodes_rtx_upscaler_refiner as rtx
# The pack's nodes/ is a namespace package: ComfyUI's own nodes.py must not stay on sys.path
# for later test modules.
sys.path.remove(COMFY)


CPU = torch.device("cpu")


@pytest.fixture
def tight_ram(monkeypatch, tmp_path):
    """Force the RAM tier to fail for the tiny probe shape used below."""
    directory = tmp_path / "temp"
    directory.mkdir()
    monkeypatch.setattr(rtx, "available_ram_bytes", lambda: 0)
    monkeypatch.setattr(rtx, "_memory_management", SimpleNamespace(), raising=False)
    monkeypatch.setattr(rtx, "_model_management", None, raising=False)
    monkeypatch.setattr(rtx, "_temporary_output_directory", lambda: str(directory))
    return str(directory)


def _mmap_recorder(monkeypatch):
    calls = []
    def allocate(shape, dtype, directory, force_mmap=False):
        calls.append((directory, force_mmap))
        return torch.zeros(shape, dtype=dtype), f"{directory}/probe.mmap"
    monkeypatch.setattr(rtx, "allocate_cpu_output", allocate)
    return calls


def test_off_is_the_default_and_names_the_real_budget(tight_ram, monkeypatch):
    _mmap_recorder(monkeypatch)
    forbidden = lambda *a, **kw: pytest.fail("disk_output=off must not touch the disk")
    monkeypatch.setattr(rtx, "allocate_cpu_output", forbidden)
    with pytest.raises(RuntimeError) as error:
        rtx._allocate_output_tensor((1, 8, 8, 3), torch.float32, CPU, auto_unload_models=False)
    message = str(error.value)
    # The reporter's ask: the numbers they can act on, not "sufficient temp disk space".
    assert "requires" in message and "GiB" in message
    assert tight_ram in message and "usable there" in message
    assert "disk_output" in message


def test_auto_falls_back_to_disk_backed_output(tight_ram, monkeypatch):
    calls = _mmap_recorder(monkeypatch)
    logs = []
    monkeypatch.setattr(rtx, "log_dasiwa", lambda source, message: logs.append(message))
    out, path = rtx._allocate_output_tensor((1, 8, 8, 3), torch.float32, CPU, auto_unload_models=False, disk_output="auto")
    assert out.shape == (1, 8, 8, 3) and path.endswith(".mmap")
    assert calls == [(tight_ram, True)]
    assert any("disk-backed" in line for line in logs)


def test_always_without_the_legacy_switch(tight_ram, monkeypatch):
    calls = _mmap_recorder(monkeypatch)
    _, path = rtx._allocate_output_tensor((1, 8, 8, 3), torch.float32, CPU, auto_unload_models=False, disk_output="always")
    assert path.endswith(".mmap") and calls == [(tight_ram, True)]


def test_legacy_use_mmap_wins_so_saved_graphs_do_not_move(tight_ram, monkeypatch):
    calls = _mmap_recorder(monkeypatch)
    # A graph that only has use_mmap=true (and no disk_output at all) keeps the old chain.
    out, path = rtx._allocate_output_tensor((1, 8, 8, 3), torch.float32, CPU, auto_unload_models=False, allow_mmap=True)
    assert path.endswith(".mmap") and calls == [(tight_ram, True)]
    # The legacy switch also outranks a newer, milder policy.
    calls.clear()
    _, path = rtx._allocate_output_tensor((1, 8, 8, 3), torch.float32, CPU, auto_unload_models=False, allow_mmap=True, disk_output="off")
    assert path.endswith(".mmap") and calls == [(tight_ram, True)]


def test_unknown_policy_is_refused(tight_ram, monkeypatch):
    _mmap_recorder(monkeypatch)
    with pytest.raises(ValueError, match="disk_output"):
        rtx._allocate_output_tensor((1, 8, 8, 3), torch.float32, CPU, auto_unload_models=False, disk_output="maybe")


def test_input_is_appended_last_with_off_default():
    schema = rtx.DaSiWa_RTX_UpscalerRefiner.INPUT_TYPES()
    optional = list(schema["optional"])
    assert optional[-1] == "disk_output", optional
    kinds, options = schema["optional"]["disk_output"]
    assert kinds == ["off", "auto", "always"] and options["default"] == "off"
    # The removed-by-the-contributor switch stays: old workflows must keep loading.
    assert "use_mmap" in schema["optional"]
    signature = rtx.DaSiWa_RTX_UpscalerRefiner().execute.__defaults__
    assert signature[-1] == "off", signature
