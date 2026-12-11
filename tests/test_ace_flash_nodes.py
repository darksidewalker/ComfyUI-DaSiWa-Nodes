"""DaSiWa_AceMusicFlashLoader / DaSiWa_AceMusicFlashGenerate (nodes/nodes_ace_flash.py).

Run: <venv>/bin/python -m pytest tests/test_ace_flash_nodes.py

The generator is exercised with a stub bundle (fake LM, DiT and decoder) so the
streaming window geometry and the AUDIO shape are proven without the weights.
"""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Load through the pack's namespace package so the module's relative imports resolve.
import nodes.nodes_ace_flash as flash  # noqa: E402


def test_relative_folder_without_root_names_the_env_var(tmp_path, monkeypatch):
    monkeypatch.delenv("ACE_MUSIC_MODELS_ROOT", raising=False)
    with pytest.raises(RuntimeError) as error:
        flash.resolve_models_dir("ace-music-flash")
    assert "ACE_MUSIC_MODELS_ROOT" in str(error.value)


def test_missing_components_are_named(tmp_path, monkeypatch):
    monkeypatch.setenv("ACE_MUSIC_MODELS_ROOT", str(tmp_path))
    with pytest.raises(RuntimeError) as error:
        flash.load_bundle("ace-music-flash")
    message = str(error.value)
    assert "lm/config.json" in message and "dit/weights.safetensors" in message


def test_window_geometry_mirrors_the_reference_timeline():
    # timeline.py: the first window is CONTEXT frames; later windows overlap CONTEXT and add HOP.
    assert flash._windows(768) == [(0, 256, 0, 0, False), (0, 768, 256, 16, True)]
    assert flash._windows(1280) == [
        (0, 256, 0, 0, False),
        (0, 768, 256, 16, False),
        (512, 1280, 256, 16, True),
    ]
    # A short song still gets the short first window, then one overlapping finisher.
    assert flash._windows(300) == [(0, 256, 0, 0, False), (0, 300, 256, 16, True)]


class _LM:
    def __init__(self, tokens):
        self.tokens = tokens
        self.options = None

    def run(self, job, emit):
        self.options = job["options"]
        job["state"]["music_tokens"] = self.tokens
        return {"status": "complete", "music_frames": len(self.tokens)}


class _DiT:
    def __init__(self):
        self.calls = []

    def prepare_condition(self, condition):
        return {}

    def generate(self, tokens, condition, reference, **kwargs):
        self.calls.append((len(tokens), reference.shape[0], kwargs["redo"], kwargs["steps"]))
        return torch.zeros(len(tokens), 128), {}


class _Decoder:
    def decode(self, latent, *, start_sample=0):
        return torch.zeros(latent.shape[0] * 48, 2)  # 1920 samples per 512-frame hop equivalent


def _bundle(tokens):
    return {"lm": _LM(tokens), "dit": _DiT(), "decoder": _Decoder(), "device": torch.device("cpu")}


def test_generates_stereo_audio_with_overlapping_windows():
    (audio,) = flash.DaSiWa_AceMusicFlashGenerate().generate(
        _bundle(list(range(1280))), "Warm jazz piano", "", 0.0, 42, False, True
    )
    assert audio["sample_rate"] == 48000
    assert audio["waveform"].shape[0] == 2
    # Three windows for 1280 tokens: 256 + 768 + 768 frames, each decoded in full by the stub.
    assert audio["waveform"].shape[1] == (256 + 768 + 768) * 48


def test_seed_and_options_reach_the_language_model():
    lm = _LM([1, 2, 3])
    bundle = _bundle([1, 2, 3])
    bundle["lm"] = lm
    flash.DaSiWa_AceMusicFlashGenerate().generate(bundle, "x", "lyrics", 120.0, -1, True, False)
    assert lm.options["caption"] == "x"
    assert lm.options["abc"] is True
    assert lm.options["duration"] == 120.0
    assert 0 <= lm.options["seed"] < 2**53  # -1 rolled a fresh seed


def test_blank_caption_and_long_duration_are_rejected():
    node = flash.DaSiWa_AceMusicFlashGenerate()
    bundle = _bundle([1])
    with pytest.raises(RuntimeError):
        node.generate(bundle, "   ", "", 0.0, 1, False, True)
    with pytest.raises(RuntimeError):
        node.generate(bundle, "x", "", 900.0, 1, False, True)


def test_load_from_checkpoint_unpacks_the_bundle(tmp_path, monkeypatch):
    # A real tiny bundle through the real safetensors: the unpack must read the
    # component configs from the handle metadata (no safe_open keyword needed).
    import json

    from safetensors.torch import save_file

    ckpt = tmp_path / "ace_music_v1_flash.safetensors"
    configs = {
        "lm/config.json": '{"layers": 24}',
        "dit/config.json": "{}",
        "decoder/config.json": "{}",
    }
    save_file(
        {
            "lm.model.embed": torch.zeros(2),
            "lm.loop.embed": torch.zeros(2),
            "dit.weights": torch.zeros(2),
            "decoder.weights": torch.zeros(2),
            "drafter.weights": torch.zeros(2),
        },
        str(ckpt),
        metadata={"configs": json.dumps(configs)},
    )
    monkeypatch.setattr(flash, "_bundle_at", lambda path: {"path": path})
    bundle = flash.load_from_checkpoint(ckpt)
    cache = ckpt.with_suffix(".extracted")
    assert bundle["path"] == cache
    assert (cache / "lm" / "model.safetensors").is_file()
    assert (cache / "lm" / "loop" / "weights.safetensors").is_file()
    assert (cache / "dit" / "weights.safetensors").is_file()
    assert (cache / "decoder" / "weights.safetensors").is_file()
    assert (cache / "drafter" / "model.safetensors").is_file()
    assert (cache / "lm" / "config.json").read_text() == '{"layers": 24}'
    # The cache is reused: a second call does not re-read the checkpoint.
    calls = []
    monkeypatch.setattr(flash, "_bundle_at", lambda path: calls.append(path) or {"path": path})
    ckpt.unlink()
    assert flash.load_from_checkpoint(ckpt)["path"] == cache
    assert calls == [cache]


def test_bundle_builds_the_lm_with_a_precision_name(tmp_path, monkeypatch):
    # _bundle_at used to hand the LM a torch dtype object; its contract is a
    # precision name resolved through SAMPLES (KeyError: torch.bfloat16 before).
    from nodes.ace_flash.lm_runtime import SAMPLES

    seen = {}

    class _Any:
        def __init__(self, folder, device=None, dtype=None, **kwargs):
            seen[Path(folder).name] = (device, dtype)

    monkeypatch.setattr(flash, "AceMusicFlashTransformersLM", _Any)
    monkeypatch.setattr(flash, "AceMusicFlashDiT", _Any)
    monkeypatch.setattr(flash, "AceMusicFlashAudioDecoder", _Any)
    bundle = flash._bundle_at(tmp_path)
    device, dtype = seen["lm"]
    assert dtype in SAMPLES
    assert (dtype == "bfloat16") == (device.type == "cuda")
    assert bundle["path"] == tmp_path
