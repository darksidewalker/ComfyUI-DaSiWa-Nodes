"""GGUF worker CUDA DLL discovery; no model, GPU or ComfyUI required."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nodes import gguf_worker


def test_nvidia_bin_dirs_finds_cu_layouts(tmp_path):
    sp = tmp_path / "site-packages"
    (sp / "nvidia" / "cu13" / "bin" / "x86_64").mkdir(parents=True)
    (sp / "nvidia" / "cu12" / "bin").mkdir(parents=True)
    dirs = gguf_worker._nvidia_bin_dirs([str(sp)])
    assert str(sp / "nvidia" / "cu13" / "bin" / "x86_64") in dirs
    assert str(sp / "nvidia" / "cu12" / "bin") in dirs


def test_nvidia_bin_dirs_ignores_missing_and_non_dirs(tmp_path):
    sp = tmp_path / "site-packages"
    (sp / "nvidia" / "cu13" / "bin").mkdir(parents=True)
    (sp / "nvidia" / "cu13" / "bin" / "loose.dll").write_text("x")  # a file, not a dir
    dirs = gguf_worker._nvidia_bin_dirs([str(sp)])
    assert str(sp / "nvidia" / "cu13" / "bin") in dirs
    assert all(os.path.isdir(d) for d in dirs)


def test_cuda_dll_dirs_empty_off_windows(monkeypatch):
    monkeypatch.setattr(gguf_worker.sys, "platform", "linux")
    assert gguf_worker._cuda_dll_dirs() == []
