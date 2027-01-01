"""Upstream-anchor degradation protection: anchor chain, hold/drop, keystone, masks.

No model or running ComfyUI required; ClipStore is replaced by a fake with the
same parent_id / inspect / load_range surface.
"""
import os
import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
_comfyui_env = os.environ.get("COMFYUI_PATH")
COMFYUI = Path(_comfyui_env) if _comfyui_env else next(
    (p for p in (Path("/data/GitHub/deas-environment/ComfyUI"), ROOT.parent / "ComfyUI") if p.exists()),
    ROOT.parent / "ComfyUI",
)
sys.path.insert(0, str(COMFYUI))
# comfy_aimdo / comfy_kitchen are GPU-only pip packages; stub them only if absent.
import importlib.util  # noqa: E402

if importlib.util.find_spec("comfy_aimdo") is None:
    _aimdo = types.ModuleType("comfy_aimdo")
    _aimdo.__path__ = []
    sys.modules.setdefault("comfy_aimdo", _aimdo)
    for _name in ("comfy_aimdo.host_buffer", "comfy_aimdo.model_vbar", "comfy_aimdo.vram_buffer",
                  "comfy_aimdo.storage", "comfy_aimdo.torch"):
        sys.modules.setdefault(_name, types.ModuleType(_name))
if importlib.util.find_spec("comfy_kitchen") is None:
    _ck = types.ModuleType("comfy_kitchen")
    _ck.registry = types.SimpleNamespace(disable=lambda *a: None)
    _ck.list_backends = lambda: {}
    _ckt = types.ModuleType("comfy_kitchen.tensor")
    for _name in ("QuantizedTensor", "QuantizedLayout", "TensorCoreFP8Layout", "TensorCoreNVFP4Layout",
                  "TensorCoreConvRotW4A4Layout", "TensorWiseINT8Layout", "AsymW4A8Int8Layout"):
        setattr(_ckt, _name, type(_name, (), {}))
    for _name in ("register_layout_op", "register_layout_class", "get_layout_class"):
        setattr(_ckt, _name, lambda *a, **k: None)
    _ck.tensor = _ckt
    sys.modules.setdefault("comfy_kitchen", _ck)
    sys.modules.setdefault("comfy_kitchen.tensor", _ckt)
from comfy.nested_tensor import NestedTensor  # noqa: E402
import comfy.cli_args  # noqa: E402

comfy.cli_args.args.cpu = True

_package = types.ModuleType("_hp_nodes")
_package.__path__ = [str(ROOT / "nodes")]
sys.modules[_package.__name__] = _package

from _hp_nodes.h3_continuity.core import parse_settings  # noqa: E402
from _hp_nodes.h3_continuity.vendor.continuation_nodes import (  # noqa: E402
    audio_t_at_frame_boundary,
    video_latent_t,
)
from _hp_nodes.h3_protection import anchor as anchor_mod  # noqa: E402
from _hp_nodes.h3_protection import protection as protection_mod  # noqa: E402
from _hp_nodes.h3_protection.attention import parse_blocks  # noqa: E402


class FakeStore:
    """parents: clip -> parent_id; frames: clip -> frame count."""

    def __init__(self, parents, frames):
        self.parents, self.frames = parents, frames

    def metadata(self, session, clip, ready=False):
        parent = self.parents[clip]
        return {"parent_id": parent, "frames": self.frames[clip],
                "extension_frames": self.frames[clip] - self.frames[parent] if parent else 0}

    def inspect(self, session, clip, ready=True):
        return {**self.metadata(session, clip), "width": 32, "height": 32,
                "mode_family": "fl2va", "mode": "FL2VA"}

    def load_range(self, session, clip, video_start, video_end, audio_start, audio_end):
        return {"samples": NestedTensor((
            torch.full((1, 24, video_end - video_start, 2, 2), float(video_start)),
            torch.full((1, 32, 2, audio_end - audio_start), float(audio_start))))}


# Chain: c1 (39 frames, T=12) -> c2 (73, T=22) -> c3 (124, T=37). Frame counts are cumulative.
STORE = FakeStore({"c1": "", "c2": "c1", "c3": "c2"}, {"c1": 39, "c2": 73, "c3": 124})


def target():
    # 39-frame window (T=12), audio for 39 frames = 65 tokens.
    video = torch.zeros((1, 24, 12, 2, 2))
    audio = torch.zeros((1, 32, 2, audio_t_at_frame_boundary(39)))
    return {"samples": NestedTensor((video, audio))}


def context(**overrides):
    base = {"degradation_protection": True, "operation": "continue", "session": "s",
            "source_id": "c3", "anchor_id": "c1", "overlap_frames": 39,
            "extension_frames": 119}
    base.update(overrides)
    return base


@pytest.fixture
def protect(monkeypatch):
    monkeypatch.setattr(protection_mod, "ClipStore", lambda: STORE)
    return protection_mod.DaSiWaH3AnchorProtection()


def test_anchor_chain_walks_to_root():
    assert anchor_mod.anchor_chain(STORE, "s", "c3") == ["c3", "c2", "c1"]
    assert anchor_mod.resolve_anchor(STORE, "s", "c3") == "c1"
    assert anchor_mod.resolve_anchor(STORE, "s", "c3", "c2") == "c2"
    with pytest.raises(ValueError, match="ancestor"):
        anchor_mod.resolve_anchor(STORE, "s", "c3", "nope")


def test_parse_settings_degradation_defaults_and_validation():
    settings = parse_settings({"version": 3, "source_id": "c3", "overlap_frames": 39})
    assert settings["degradation_protection"] is False and settings["anchor_id"] == ""
    settings = parse_settings({"version": 3, "source_id": "c3", "overlap_frames": 39,
                               "degradation_protection": True, "anchor_id": "c1"})
    assert settings["degradation_protection"] is True and settings["anchor_id"] == "c1"
    assert parse_settings({"version": 3, "source_id": "c3"})["overlap_frames"] == 22
    protected = parse_settings({"version": 3, "source_id": "c3", "degradation_protection": True})
    assert protected["overlap_frames"] == 39 and protected["tail_guide"] is True
    for key in ("degradation_protection", "tail_guide"):
        with pytest.raises(ValueError, match="true or false"):
            parse_settings({"version": 3, "source_id": "c3", key: "yes"})
    with pytest.raises(ValueError):
        parse_settings({"version": 3, "source_id": "c3", "anchor_id": "bad id"})


def test_protect_holds_drop_and_keystones(protect):
    out = protect.protect(target(), context(), drop_last=17, context_noise=1.0,
                          context_noise_fade="linear")[0]
    video, audio = out["samples"].tensors
    # Held 22 frames = 7 tokens from the source tail (start token 25); drop_last 17 frees 7..11.
    assert torch.all(video[:, :, 1:7] == 25.0)
    assert torch.all(video[:, :, 7:] == 0.0)
    # Keystone: anchor token 0 (filled 0.0) replaces the held copy at latent 0.
    assert out["dasiwa_keystone_slots"] == [0]
    assert out["dasiwa_held_tokens"] == list(range(7))
    assert out["dasiwa_anchor_id"] == "c1"
    # Audio held fully: target audio is exactly the 65-token overlap (start 142).
    assert torch.all(audio == 142.0)
    mask_video, mask_audio = out["noise_mask"].tensors
    assert torch.all(mask_video[:, :, 0] == 0.0)  # keystone stays clean
    assert torch.all(mask_video[:, :, 1] == 1.0)  # first noisy held token, full strength
    assert torch.all(mask_video[:, :, 6] == 0.0)  # fades to 0 at the join
    assert torch.all(mask_video[:, :, 7:] == 1.0)
    assert torch.all(mask_audio == 0.0)


def test_protect_drop_zero_holds_whole_overlap(protect):
    out = protect.protect(target(), context(), drop_last=0, context_noise=0.0)[0]
    video = out["samples"].tensors[0]
    assert torch.all(video[:, :, 1:] == 25.0)
    assert out["dasiwa_held_tokens"] == list(range(12))


def test_first_continuation_is_protected(protect):
    out = protect.protect(target(), context(source_id="c1", anchor_id="c1"))[0]
    assert out["dasiwa_held_tokens"] == list(range(7))
    assert torch.all(out["noise_mask"].tensors[0][:, :, 6] == 0.0)


def test_later_anchor_uses_its_own_first_frame(protect):
    # c2 starts at latent 12; the next single-frame latent is 15.
    out = protect.protect(target(), context(anchor_id="c2"))[0]
    assert torch.all(out["samples"].tensors[0][:, :, 0] == 15.0)
    assert anchor_mod.anchor_token(STORE.inspect("s", "c1")) == 0
    assert anchor_mod.anchor_token({"parent_id": "c1", "segment_start_frame": 39, "frames": 73}) == 15


def test_capstone_is_carried_beside_the_target(protect):
    out = protect.protect(target(), context(), placement="keystone front + capstone back")[0]
    assert torch.all(out["dasiwa_keystone_back"] == 10.0)  # c1, T=12: last single-frame latent
    assert out["dasiwa_keystone_back"].shape[2] == 1
    assert torch.all(out["samples"].tensors[0][:, :, 7:] == 0.0)  # no visible frame replaced
    assert "dasiwa_keystone_back" not in protect.protect(target(), context())[0]


def test_capstone_wrapper_adds_and_removes_one_locked_latent():
    import comfy.utils
    from _hp_nodes.h3_protection.attention import CAPSTONE_STEP, _capstone_wrapper
    parts = [torch.rand(1, 24, 12, 2, 2), torch.rand(1, 32, 2, 65)]
    x, shapes = comfy.utils.pack_latents(parts)
    sigmas = torch.linspace(1, 0, 9)
    seen = []

    def model(xx, t, **c):
        video = comfy.utils.unpack_latents(xx, c["latent_shapes"])[0]
        seen.append((video, c.get("denoise_mask")))
        return xx * 2

    wrapper = _capstone_wrapper(torch.full((1, 24, 1, 2, 2), 7.0), None)
    for step in (CAPSTONE_STEP - 1, CAPSTONE_STEP):
        out = wrapper(model, {"input": x, "timestep": sigmas[step:step + 1], "c": {
            "latent_shapes": shapes, "transformer_options": {"sample_sigmas": sigmas}}})
        assert torch.equal(out, x * 2)
    assert seen[0][0].shape[2] == 12 and seen[0][1] is None
    video, mask = seen[1]
    assert torch.all(video[:, :, -1] == 7.0)
    assert torch.all(mask[:, :, -1] == 0.0) and torch.all(mask[:, :, :-1] == 1.0)


def test_late_keystone_shows_the_chain_frame_first(protect):
    import comfy.utils
    from _hp_nodes.h3_protection.attention import _late_keystone_wrapper
    chain = protect.protect(target(), context())[0]["dasiwa_chain_latent0"]
    assert chain.shape[2] == 1 and torch.all(chain == 25.0)
    x, shapes = comfy.utils.pack_latents([torch.zeros(1, 24, 12, 2, 2), torch.zeros(1, 32, 2, 65)])
    sigmas = torch.linspace(1, 0, 9)
    seen = []

    def model(xx, t, **c):
        seen.append(comfy.utils.unpack_latents(xx, c["latent_shapes"])[0][0, 0, :2, 0, 0].tolist())
        return xx

    wrapper = _late_keystone_wrapper(chain, 2, None)
    for step in (0, 1, 2):
        wrapper(model, {"input": x, "timestep": sigmas[step:step + 1], "c": {
            "latent_shapes": shapes, "transformer_options": {"sample_sigmas": sigmas}}})
    assert seen == [[25.0, 0.0], [25.0, 0.0], [0.0, 0.0]]
    assert torch.all(x == 0)  # the sampler's own latent keeps the keystone


def test_protect_passthrough_when_off_or_new_take(protect):
    lat = target()
    assert protect.protect(lat, context(degradation_protection=False))[0] is lat
    assert protect.protect(lat, context(operation="new"))[0] is lat
    assert protect.protect(lat, {})[0] is lat


def test_protect_rejects_off_grid_drop(protect):
    with pytest.raises(ValueError, match="17n\\+5"):
        protect.protect(target(), context(), drop_last=20)  # 39 - 20 = 19 is off the grid


def test_short_overlap_lowers_drop_last_and_keeps_a_clean_join(protect):
    assert protect.protect(target(), context(), drop_last=51)[0]["dasiwa_held_tokens"] == list(range(7))
    for overlap in (22, 5):
        lat = {"samples": NestedTensor((
            torch.zeros((1, 24, video_latent_t(overlap), 2, 2)),
            torch.zeros((1, 32, 2, audio_t_at_frame_boundary(124) - audio_t_at_frame_boundary(124 - overlap)))))}
        mask = protect.protect(lat, context(overlap_frames=overlap))[0]["noise_mask"].tensors[0]
        assert torch.all(mask[:, :, -1] == 0.0), overlap


def test_parse_blocks_lighting_preset():
    assert parse_blocks("31-33, 36-44, 47") == [31, 32, 33, *range(36, 45), 47]
    assert parse_blocks(" 31 - 33 ,47") == [31, 32, 33, 47]
    assert video_latent_t(39) == 12  # fixture geometry pin


def test_anti_drift_switch_sets_the_measured_values_for_continuations_only():
    from _hp_nodes.h3_continuity.core import anti_drift_settings
    new = {"operation": "new", "overlap_frames": 22}
    assert anti_drift_settings(new) is new
    on = anti_drift_settings({"operation": "continue", "overlap_frames": 22, "tail_guide": True, "degradation_protection": False})
    assert (on["degradation_protection"], on["tail_guide"], on["overlap_frames"]) == (True, False, 39)
    assert anti_drift_settings({"operation": "continue", "overlap_frames": 56})["overlap_frames"] == 56
