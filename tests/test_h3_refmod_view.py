"""A RefMod shows the text encoder what the native node shows it; clips are cut to the new video."""
import importlib
import json
import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "ComfyUI"))
import comfy.cli_args
comfy.cli_args.args.cpu = True

package = types.ModuleType("dasiwa_view_test_nodes")
package.__path__ = [str(ROOT / "nodes")]
sys.modules[package.__name__] = package
load = lambda name: importlib.import_module(f"{package.__name__}.{name}")
guide_module, view, fmt, export, mimic = map(load, (
    "nodes_minimax_h3_director_guide", "refmod_view", "helper_refmod_format", "refmod_export", "nodes_mimic"))


class Clip:
    def tokenize(self, text, **kwargs):
        self.items = kwargs["minimax_ref_items"]
        return text

    def encode_from_tokens_scheduled(self, tokens):
        return [[torch.zeros(1, 2, 8), {}]]


class VAE:
    """Encodes to zeros of the right shape and decodes to a picture nobody stored."""
    decodes = 0

    def encode(self, pixels):
        t = 1 if pixels.shape[0] == 1 else (pixels.shape[0] - 5) // 17 * 5 + 2
        return torch.zeros(1, 24, t, pixels.shape[1] // 16, pixels.shape[2] // 16)

    def decode(self, latent):
        self.decodes += 1
        t = latent.shape[2]
        return torch.full((1 if t == 1 else view.latent_frames(t), latent.shape[3] * 16, latent.shape[4] * 16, 3), 0.5)


@pytest.fixture
def root(monkeypatch, tmp_path):
    for module in (fmt, export, mimic):
        monkeypatch.setattr(module, "refmods_roots", lambda: [str(tmp_path)])
    return tmp_path


def blocks(name, strength=1.0):
    return [{**meta, "name": name, "strength": strength, "latent": latent * strength} for latent, meta in fmt.load_refmods(name)]


def present(items, length=124):
    clip, vae = Clip(), VAE()
    positive, _ = guide_module.MiniMaxH3DirectorGuide()._apply_native(clip, vae, dict(
        mode="REF2VA", resolved_prompt="<Picture 1>", width=32, height=32, length=length, ref_image_size="max", minimax_ref_items=items))
    return clip.items, positive[0][1]["minimax_refs"], vae


def picture(height, width):
    return torch.randint(0, 256, (1, height, width, 3)).float() / 255


@pytest.mark.parametrize("size", [(64, 96), (70, 101)])
def test_a_saved_picture_is_bit_identical_to_the_native_reference(root, size):
    source = picture(*size)
    native = Clip()
    guide_module._native_node("MiniMaxH3ReferenceToVideo").execute(
        clip=native, prompt="", width=32, height=32, length=5, ref_image_size="max", vae=VAE(), ref_images={"ref_image_1": source})
    latent = VAE().encode(native.items[0]["data"])
    export.dasiwa_save_bundle([(latent, {"kind": "image", "_view": view.encode_picture(source, latent)})], [], "face")
    items, _, vae = present(blocks("face"))
    assert torch.equal(items[0]["data"], native.items[0]["data"])
    assert vae.decodes == 0


def test_a_much_larger_source_is_stored_at_the_native_size():
    source, latent = picture(640, 640), torch.zeros(1, 24, 1, 4, 4)
    data = view.encode_picture(source, latent)
    shown, native = view.native_view(data, "image", latent, 12), view._native_size(source, latent)
    assert data.numel() < 20_000 and shown.shape == (1, 64, 64, 3)
    assert float((shown - native).abs().max()) <= 0.5 / 255 + 1e-6


def test_old_files_and_weaker_strength_still_decode(root):
    latent = torch.zeros(1, 24, 1, 4, 4)
    export.dasiwa_save_bundle([(latent, {"kind": "image"})], [], "old")
    export.dasiwa_save_bundle([(latent, {"kind": "image", "_view": view.encode_picture(picture(64, 64), latent)})], [], "new")
    broken = blocks("new")
    broken[0]["_view"] = torch.zeros(8, dtype=torch.uint8)
    for items in (blocks("old"), blocks("new", 0.5), broken):
        shown, _, vae = present(items)
        assert vae.decodes == 1 and float(shown[0]["data"].mean()) == 0.5


def test_saving_a_loaded_refmod_again_keeps_the_picture_and_clean_metadata(root):
    latent = torch.zeros(1, 24, 1, 4, 4)
    data = view.encode_picture(picture(64, 64), latent)
    export.dasiwa_save_bundle([(latent, {"kind": "image", "description": "a"}), (latent, {"kind": "image", "_view": data})], [], "one")
    export.dasiwa_save_bundle(fmt.load_refmods("one"), [], "two")
    (_, first), (_, second) = fmt.load_refmods("two")
    assert first["_view"] is None and torch.equal(second["_view"], data)
    saved = fmt.read_refmod_meta(str(root / "two"))
    assert not {"_view", "_concept"} & set(json.dumps(saved["members"][1]).split('"'))


@pytest.fixture
def movement(root, monkeypatch):
    frames = torch.linspace(0.1, 0.8, 124)[:, None, None, None].expand(-1, 64, 96, 3)
    monkeypatch.setattr(export, "dasiwa_capture", lambda kwargs: [{"latent": VAE().encode(kwargs["ref_videos"]["ref_video_1"])}])
    monkeypatch.setattr(guide_module, "_h3_vae_kind", lambda vae: "video")
    saved, _ = mimic.save_mimic(frames, VAE(), "walk", "walks", "Full")
    monkeypatch.setattr(guide_module, "_h3_vae_kind", lambda vae: "unknown")
    return saved


def test_a_mimic_shows_its_stored_figures(movement):
    items, refs, vae = present(blocks(movement))
    assert vae.decodes == 0
    assert items[0]["data"].shape == (11, 64, 96, 3) and items[0]["timestamps"] == [n / 2 for n in range(11)]
    wanted = torch.linspace(0.1, 0.8, 124)[::12]
    assert float((items[0]["data"].mean((1, 2, 3)) - wanted).abs().max()) < 0.02
    assert refs[0]["latent_t"] == 37


@pytest.mark.parametrize("length,latents,shown", [(56, 17, 5), (5, 2, 1), (124, 37, 11), (243, 37, 11)])
def test_a_movement_is_cut_to_the_new_video(movement, length, latents, shown):
    items, refs, _ = present(blocks(movement), length)
    assert refs[0]["latent_t"] == refs[0]["latent"].shape[2] == latents
    assert items[0]["data"].shape[0] == shown


def test_stills_stacked_as_video_stay_whole(root):
    for concept, latent_t in (("identity", 12), ("motion", 20)):
        export.dasiwa_save_bundle([(torch.zeros(1, 24, latent_t, 2, 2), {"kind": "video"})], [], concept, concept_type=concept)
        monkey = blocks(concept)
        assert view.cut_to_length(monkey[0]["latent"], 5).shape[2] == (2 if latent_t == 12 else 20)
        if latent_t == 12:
            assert present(monkey, 5)[1][0]["latent_t"] == 12


@pytest.mark.parametrize("size,native", [("Full", (128, 96)), ("1024", (64, 64))])
def test_picture_size_shrinks_the_reference_and_stays_exact(root, monkeypatch, size, native):
    from PIL import Image
    monkeypatch.setitem(export.PICTURE_SIZES, "1024", 64)
    monkeypatch.setattr(export, "dasiwa_input_root", lambda: str(root))
    monkeypatch.setattr(guide_module, "_h3_vae_kind", lambda vae: "video")
    shape = (128, 96) if size == "Full" else (128, 128)
    Image.fromarray((picture(*shape)[0].numpy() * 255).round().astype("uint8")).save(root / "p.png")
    items = {"items": [{"type": "image", "value": "p.png"}]}
    refs, _ = export.dasiwa_export_refs(json.dumps(items), VAE(), None, size)
    export.dasiwa_save_bundle(refs, [], "sized")
    shown = view.native_view(fmt.load_refmods("sized")[0][1]["_view"], "image", refs[0][0], 12)
    assert shown.shape[1:3] == native and refs[0][0].shape[3:] == (native[0] // 16, native[1] // 16)
    small = export.dasiwa_fit_picture(export_source(root), export.PICTURE_SIZES[size])
    assert torch.equal(shown, view._native_size(small, refs[0][0]))
    with pytest.raises(ValueError, match="picture size"):
        export.dasiwa_export_refs(json.dumps(items), VAE(), None, "64")


def export_source(root):
    return load("helper_minimax_h3_director").load_image("p.png", str(root))
