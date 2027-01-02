"""The pictures behind a saved reference, as the text encoder should see them.

H3 takes a reference twice: the text encoder looks at its pixels and the video model gets its latent. A RefMod keeps the
latent. Since 0.6.3 it may also hold the pixels as bytes, `ref_<n>_view`: the source picture (lossless WebP), or a clip
(MP4). Without them the pixels are decoded from the latent, which changes them a little. Readers fetch tensors by name,
so older versions and other packs ignore the addition.
"""
import io

import numpy as np
import torch

VIEW_TENSOR = "{}_view"


def _native_size(picture, latent):
    from comfy_extras.nodes_minimax_h3 import _resize
    return _resize(picture, latent.shape[4] * 16, latent.shape[3] * 16, "disabled")


def encode_picture(source, latent):
    """One picture [1, H, W, 3] in 0..1 -> bytes that `native_view` turns into what the native node shows. A source much
    larger than its latent (over 2048 px short edge) is stored at the native size instead, rounded to 8 bits."""
    from PIL import Image
    large = source.shape[1] * source.shape[2] > 1.5 * 256 * latent.shape[3] * latent.shape[4]
    picture = _native_size(source, latent) if large else source
    array = (picture[0, ..., :3] * 255.0).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
    buffer = io.BytesIO()
    try:
        Image.fromarray(array).save(buffer, format="WEBP", lossless=True, quality=50, method=3)
    except (KeyError, OSError, ValueError):  # a Pillow without WebP, or a side over 16383 px
        buffer = io.BytesIO()
        Image.fromarray(array).save(buffer, format="PNG")
    return torch.frombuffer(bytearray(buffer.getvalue()), dtype=torch.uint8).clone()


def _clip_frames(data, step, limit):
    import av
    frames = []
    with av.open(io.BytesIO(data)) as container:
        for index, frame in enumerate(container.decode(video=0)):
            if index >= limit:
                break
            if index % step == 0:
                frames.append(frame.to_ndarray(format="rgb24"))
    return np.stack(frames)


def native_view(view, kind, latent, step):
    """Stored bytes -> the frames the native node shows the text encoder: every `step`th, at the latent's size."""
    from PIL import Image
    data = view.cpu().numpy().tobytes()
    if kind == "video":
        count = latent_frames(latent.shape[2])
        array = _clip_frames(data, step, count)
        if array.shape[0] != len(range(0, count, step)):
            raise ValueError("the stored clip is shorter than its latent")
    else:
        with Image.open(io.BytesIO(data)) as picture:
            array = np.array(picture.convert("RGB"))[None]
    return _native_size(torch.from_numpy(array).float() / 255.0, latent)


def latent_frames(latent_t):
    """Frames of a clip latent on H3's 17k + 5 grid, or 0 when it is none (several stills stacked along time)."""
    return (latent_t - 2) // 5 * 17 + 5 if latent_t >= 2 and (latent_t - 2) % 5 == 0 else 0


def cut_to_length(latent, length):
    """The part of a clip latent the native node would use for a video of `length` frames.

    H3 encodes a clip in independent blocks of 17 frames, so the first latents of a long clip are bit for bit the latents
    of the clip cut first and encoded then.
    """
    frames = latent_frames(latent.shape[2])
    if not frames or frames <= length or length < 5:
        return latent
    return latent[:, :, :(length - 5) // 17 * 5 + 2]
