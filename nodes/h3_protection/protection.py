"""DaSiWa H3 Anchor Protection: masked tail hold + upstream keystone graft.

Sits between MiniMaxH3DirectorGuide and the sampler. The fresh zero target
DirectorGuide builds gets the previous clip's tail copied in and masked
(``noise_mask`` — SamplerCustomAdvanced reads it), the last ``drop_last``
frames stay free, the anchor clip's frame 0 is grafted into latent 0, and
held frames get a context-noise ramp so H3 reads them instead of copying
them. Only token slices are loaded from ClipStore (``load_range``), so this
works for schema-1 full checkpoints and schema-2 segment deltas alike.

Pass-through when degradation protection is off or on a new take. The companion
DaSiWaH3KeystoneAttention node then re-splits attention on the lighting
blocks using the metadata written here, and shows the model the capstone.
"""
import logging

import torch
from comfy.nested_tensor import NestedTensor

from ..h3_continuity.core import ClipStore
from ..h3_continuity.vendor.continuation_nodes import (
    audio_t_at_frame_boundary,
    validate_h3_av_window,
    video_latent_t,
)
from .anchor import anchor_token, resolve_anchor

PLACEMENTS = ["keystone front", "keystone front + capstone back"]
FADES = ["linear", "ease"]
MIN_HELD = 22  # fewer held frames leave no clean carried latent once context noise is on
log = logging.getLogger(__name__)


def _noise_weight(index, count, fade):
    """Ramp for held token ``index`` of ``count``: full at the start, clean at the join."""
    if count <= 1:
        return 0.0
    pos = index / (count - 1)
    return (1.0 - pos) if fade == "linear" else (1.0 - pos) ** 2


class DaSiWaH3AnchorProtection:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT", {"tooltip": "Fresh continuation target from MiniMaxH3 Director Guide."}),
                "context": ("DF_H3_CONTINUITY_CONTEXT", {"forceInput": True}),
                "drop_last": ("INT", {"default": 17, "min": 0, "max": 68, "step": 17,
                                      "tooltip": "Frames at the end of the held overlap left free for the model "
                                                 "to remake (17n). Lowered when fewer than 22 held frames would stay."}),
                "context_noise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                            "tooltip": "Noise on the first held frame, fading to 0 at the join. 0 = off."}),
                "context_noise_fade": (FADES, {"default": "linear"}),
            },
            "optional": {
                "placement": (PLACEMENTS, {"default": PLACEMENTS[0],
                                           "tooltip": "keystone front: anchor frame 0 into latent 0. "
                                                      "keystone front + capstone back: also show the model the "
                                                      "anchor's last single-frame latent behind the clip, from step 5 on. "
                                                      "Needs MiniMaxH3 Keystone Attention."}),
            },
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("av_latent",)
    FUNCTION = "protect"
    CATEGORY = "DaSiWa/MiniMax H3"

    def protect(self, latent, context, drop_last=17, context_noise=1.0,
                context_noise_fade="linear", placement=None):
        if (not isinstance(context, dict) or not context.get("degradation_protection")
                or context.get("operation") != "continue" or context.get("disabled")):
            return (latent,)
        placement = placement or PLACEMENTS[0]
        session, source_id = context["session"], context["source_id"]
        store = ClipStore()
        anchor_id = context.get("anchor_id") or resolve_anchor(
            store, session, source_id, context.get("anchor_id") or None)
        overlap, drop_last = int(context["overlap_frames"]), int(drop_last)
        if drop_last < 0 or drop_last % 17:
            raise ValueError(f"drop_last {drop_last} must be a multiple of 17: overlap - drop_last "
                             "must stay on the 17n+5 grid.")
        usable = min(drop_last, max(0, overlap - MIN_HELD))
        if usable != drop_last:
            log.warning("[DaSiWa H3 Anchor Protection] drop_last %d lowered to %d: overlap %d is too short",
                        drop_last, usable, overlap)
            drop_last = usable
        held_frames = overlap - drop_last
        video, audio, _ = validate_h3_av_window(latent, name="protection target")
        source = store.inspect(session, source_id)
        if (video.shape[4] * 16, video.shape[3] * 16) != (source["width"], source["height"]):
            raise ValueError("Protection target canvas differs from the source clip.")
        overlap_video_t = video_latent_t(overlap)
        held_video_t = video_latent_t(held_frames)
        source_video_end = video_latent_t(source["frames"])
        audio_start = audio_t_at_frame_boundary(source["frames"] - overlap)
        audio_end = audio_t_at_frame_boundary(source["frames"])
        tail = store.load_range(session, source_id, source_video_end - overlap_video_t,
                                source_video_end, audio_start, audio_end)
        tail_video, tail_audio = tail["samples"].tensors
        if tail_video.shape[2] != overlap_video_t or tail_audio.shape[-1] != audio_end - audio_start:
            raise ValueError("Source tail slice does not match the overlap.")
        if audio_end - audio_start > audio.shape[-1]:
            raise ValueError("Target audio is shorter than the held overlap.")

        new_video = video.clone()
        new_video[:, :, :held_video_t] = tail_video[:, :, :held_video_t].to(
            device=video.device, dtype=video.dtype)
        new_audio = audio.clone()
        new_audio[..., :audio_end - audio_start] = tail_audio[..., :audio_end - audio_start].to(
            device=audio.device, dtype=audio.dtype)

        # Keystone: the anchor's first frame into latent 0 (it replaces the held copy there).
        anchor = store.inspect(session, anchor_id)
        if (anchor["width"], anchor["height"]) != (source["width"], source["height"]):
            raise ValueError("Anchor canvas differs from the source clip.")
        key_token = anchor_token(anchor)
        key = store.load_range(session, anchor_id, key_token, key_token + 1, 0, 1)
        key_video = key["samples"].tensors[0]
        if key_video.shape[3:] != video.shape[3:]:
            raise ValueError("Anchor latent shape differs from the target.")
        new_video[:, :, 0:1] = key_video[:, :, 0:1].to(device=video.device, dtype=video.dtype)
        capstone = None
        if placement == "keystone front + capstone back":
            # Never written into the target: that would replace a visible frame.
            cap_token = (video_latent_t(anchor["frames"]) - 1) // 5 * 5
            capstone = store.load_range(session, anchor_id, cap_token, cap_token + 1, 0, 1)["samples"].tensors[0]

        video_mask = torch.ones_like(video, dtype=torch.float32)
        audio_mask = torch.ones_like(audio, dtype=torch.float32)
        video_mask[:, :, :held_video_t] = 0.0
        audio_mask[..., :audio_end - audio_start] = 0.0
        if context_noise > 0 and held_video_t > 1:
            noisy = held_video_t - 1  # token 0 stays clean (keystone)
            for idx, token in enumerate(range(1, held_video_t)):
                video_mask[:, :, token] = float(context_noise) * _noise_weight(
                    idx, noisy, context_noise_fade)

        out = {k: v for k, v in latent.items() if k not in ("samples", "noise_mask")}
        out["samples"] = NestedTensor((new_video, new_audio))
        out["noise_mask"] = NestedTensor((video_mask, audio_mask))
        out["dasiwa_protection"] = True
        out["dasiwa_keystone_slots"] = [0]
        out["dasiwa_chain_latent0"] = tail_video[:, :, 0:1].clone()  # what the keystone replaced
        if capstone is not None:
            out["dasiwa_keystone_back"] = capstone
        out["dasiwa_held_tokens"] = list(range(held_video_t))
        out["dasiwa_held_map"] = {"dst": 0, "src": source_video_end - overlap_video_t, "n": held_video_t}
        out["dasiwa_anchor_id"] = anchor_id
        return (out,)


NODE_CLASS_MAPPINGS = {"DaSiWaH3AnchorProtection": DaSiWaH3AnchorProtection}
NODE_DISPLAY_NAME_MAPPINGS = {"DaSiWaH3AnchorProtection": "MiniMaxH3 Anchor Protection"}
