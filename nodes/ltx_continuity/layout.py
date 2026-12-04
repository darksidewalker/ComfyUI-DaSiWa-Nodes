"""Pure LTX 2.x timeline math shared by the continuity nodes, store and tests.

Pixel frames are 8k+1 (the VAE's first latent frame is one pixel frame, every later one eight).
The pinned overlap is also 8k+1 pixel frames = (overlap-1)/8+1 latent frames of the source tail.
"""
from __future__ import annotations

TIME_SCALE = 8
LATENT_CHANNELS = 128
MIN_OVERLAP = 9


def is_pixel_frames(frames) -> bool:
    return type(frames) is int and frames >= 1 and (frames - 1) % TIME_SCALE == 0


def pixel_to_latent_frames(frames: int) -> int:
    if not is_pixel_frames(frames):
        raise ValueError(f"LTX frame counts are 8k+1, got {frames}.")
    return (frames - 1) // TIME_SCALE + 1


def latent_to_pixel_frames(latent_frames: int) -> int:
    if type(latent_frames) is not int or latent_frames < 1:
        raise ValueError("A latent needs at least one frame.")
    return (latent_frames - 1) * TIME_SCALE + 1


def validate_overlap(overlap_frames: int, source_frames: int | None = None, target_frames: int | None = None) -> int:
    """Return the number of pinned latent frames for an overlap in pixel frames."""
    if not is_pixel_frames(overlap_frames) or overlap_frames < MIN_OVERLAP:
        raise ValueError(f"Overlap must be 8k+1 pixel frames of at least {MIN_OVERLAP}, got {overlap_frames}.")
    latent = pixel_to_latent_frames(overlap_frames)
    if source_frames is not None and latent > pixel_to_latent_frames(source_frames):
        raise ValueError(f"Overlap of {overlap_frames} frames exceeds the {source_frames}-frame source.")
    if target_frames is not None and latent_to_pixel_frames(latent) >= target_frames:
        raise ValueError(f"The new window ({target_frames} frames) must be longer than the {overlap_frames}-frame overlap.")
    return latent


def audio_overlap_steps(overlap_frames: int, target_frames: int, target_audio_steps: int) -> int:
    """Audio latent steps covering the same time as the overlap in a window of `target_frames`."""
    if target_audio_steps < 1:
        raise ValueError("The audio latent is empty.")
    return max(1, min(target_audio_steps - 1, round(overlap_frames / target_frames * target_audio_steps)))


def appended_frames(source_frames: int, window_frames: int, overlap_frames: int) -> int:
    """Pixel frames of the cumulative clip: the whole source, then the window minus the pinned overlap."""
    s = pixel_to_latent_frames(source_frames)
    w = pixel_to_latent_frames(window_frames)
    o = validate_overlap(overlap_frames, source_frames, window_frames)
    return latent_to_pixel_frames(s + w - o)
