"""Inpaint Crop Prep / Composite: masks that touch the picture border (nodes/nodes_inpaint.py).

Bug: the mask blur padded the mask with zeros, so a mask touching the picture edge
fell to mask_min in the outermost int(3*sigma) pixels, the bbox stopped short of the
edge, and the extreme border was never regenerated (grow_px could not compensate).

Run: <venv>/bin/python -m pytest tests/test_inpaint_border_mask.py
"""
import importlib.util
from pathlib import Path

import torch
import torch.nn.functional as F

spec = importlib.util.spec_from_file_location(
    "dasiwa_nodes_inpaint", Path(__file__).resolve().parents[1] / "nodes" / "nodes_inpaint.py")
inpaint = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inpaint)

Prep = inpaint.DaSiWa_InpaintCropPrep
Composite = inpaint.DaSiWa_InpaintComposite

SIZE = 256
THICK = 32
REGEN = torch.tensor([1.0, 0.0, 1.0])  # magenta = "the inpainter regenerated this pixel"


def _scene():
    ys, xs = torch.meshgrid(
        torch.linspace(0.05, 0.95, SIZE), torch.linspace(0.05, 0.95, SIZE), indexing="ij")
    return torch.stack([xs, ys, xs * ys], dim=-1).unsqueeze(0)  # [1,H,W,3]


def _border_mask(size=SIZE, thick=THICK):
    mask = torch.zeros(size, size)
    mask[:thick, :] = 1
    mask[-thick:, :] = 1
    mask[:, :thick] = 1
    mask[:, -thick:] = 1
    return mask


def _alpha_map(mask, grow_px, mask_blur, target=SIZE):
    """Blend weight the composite will apply at every pixel of the original image."""
    _, crop_mask, bx, by, bw, bh = Prep().execute(
        _scene(), mask, target, target, mask_blur, 0.01, 1.0, grow_px, True)
    if crop_mask.shape != (bh, bw):
        crop_mask = F.interpolate(
            crop_mask.unsqueeze(0).unsqueeze(0), size=(bh, bw),
            mode="bilinear", align_corners=False).squeeze(0).squeeze(0)
    full = torch.zeros_like(mask)
    full[by:by + bh, bx:bx + bw] = crop_mask
    return full, (bx, by, bw, bh)


def _composite_border(grow_px, mask_blur):
    """Composite result when the inpainter returns a flat magenta crop."""
    crop_img, crop_mask, bx, by, bw, bh = Prep().execute(
        _scene(), _border_mask(), SIZE, SIZE, mask_blur, 0.01, 1.0, grow_px, True)
    regen = REGEN.expand_as(crop_img).clone()
    return Composite().execute(_scene(), regen, crop_mask, bx, by, bw, bh, "None")[0]


def test_border_mask_bbox_reaches_the_picture_edge():
    for grow in (0, 16, 32):
        _, (bx, by, bw, bh) = _alpha_map(_border_mask(), grow, 4.0)
        assert (bx, by) == (0, 0), f"grow={grow}: bbox starts at {(bx, by)}, border is outside the crop"
        assert (bw, bh) == (SIZE, SIZE), f"grow={grow}: bbox {(bw, bh)} stops short of the border"


def test_picture_border_is_never_weaker_than_the_interior_mask_edge():
    """A border must behave like any other mask step, not like a zero-padded void."""
    mask = _border_mask()
    for blur in (0.0, 4.0, 8.0, 16.0, 32.0):
        for grow in (0, 32, 64):
            alpha, _ = _alpha_map(mask, grow, blur)
            border = alpha[0, SIZE // 2].item()      # outermost row, inside the ring
            interior = alpha[THICK, SIZE // 2].item()  # the ring's inner (feathered) edge
            assert border >= interior - 1e-3, (
                f"blur={blur} grow={grow}: border alpha {border:.3f} < interior mask edge "
                f"{interior:.3f}, so the picture border keeps the original pixels")
            if blur <= 8.0:
                assert border > 0.99, f"blur={blur} grow={grow}: border alpha {border:.3f}"


def test_extreme_border_is_really_regenerated():
    for blur in (0.0, 4.0, 8.0):
        for grow in (0, 32, 64):
            out = _composite_border(grow, blur)[0]
            band = torch.cat([
                out[:4, :, :].reshape(-1, 3),
                out[-4:, :, :].reshape(-1, 3),
                out[:, :4, :].reshape(-1, 3),
                out[:, -4:, :].reshape(-1, 3),
            ], dim=0)
            drift = (band - REGEN).abs().sum(-1).max().item()
            assert drift < 0.05, (
                f"blur={blur} grow={grow}: the outermost border kept the original "
                f"(max drift {drift:.3f} from the regenerated colour)")


def test_blur_only_changes_the_mask_at_the_picture_border():
    """Interior blur stays bit-identical; only the border row changes."""
    sigma = 4.0
    radius = max(1, int(sigma * 3))
    kernel_1d = torch.exp(
        -(torch.arange(radius * 2 + 1, dtype=torch.float32) - radius).pow(2) / (2 * sigma ** 2)
    ).unsqueeze(0)
    kernel_1d /= kernel_1d.sum()

    def zero_padded(t):  # the previous implementation
        nchw = t.unsqueeze(0).unsqueeze(0)
        out = F.conv2d(nchw, kernel_1d.unsqueeze(0).unsqueeze(0), padding=(radius, 0), groups=1)
        return F.conv2d(out, kernel_1d.unsqueeze(0).unsqueeze(0).transpose(2, 3),
                        padding=(0, radius), groups=1).squeeze(0).squeeze(0)

    mask = torch.ones(SIZE, SIZE)  # a mask covering the whole picture
    new = inpaint._gaussian_blur_2d(mask.unsqueeze(0).unsqueeze(0), sigma).squeeze(0).squeeze(0)
    old = zero_padded(mask)
    inner = slice(radius, SIZE - radius)
    assert torch.equal(new[inner, inner], old[inner, inner])
    assert new[0].mean() > 0.99, "replicate padding must keep a full mask at the border"
    assert old[0].mean() < 0.6, "the old zero padding eroded the mask at the border"


def test_interior_mask_is_untouched_by_the_fix():
    interior = torch.zeros(SIZE, SIZE)
    interior[100:150, 100:150] = 1
    alpha, _ = _alpha_map(interior, 32, 4.0)
    assert alpha[110:140, 110:140].min() > 0.99
    assert alpha[0:5, 0:5].max() <= 0.02


def test_batched_mask_blends_instead_of_crashing():
    """A [B,H,W] MASK in crop space used to crash the composite (batch dim read as height)."""
    mask = torch.zeros(2, THICK, THICK)
    mask[:, : THICK // 2, : THICK // 2] = 1.0  # first plane only
    image = _scene()
    out = Composite().execute(image, REGEN.expand(1, THICK, THICK, 3).clone(),
                              mask, 0, 0, THICK, THICK, "None")[0][0]
    assert (out[5: THICK // 2, 5: THICK // 2] - REGEN).abs().sum(-1).max() < 0.05
    assert (out[SIZE - 5, SIZE - 5] - image[0][SIZE - 5, SIZE - 5]).abs().sum() < 1e-6
