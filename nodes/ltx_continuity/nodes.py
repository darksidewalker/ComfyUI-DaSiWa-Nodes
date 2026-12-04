"""LTX 2.x continuity nodes: pin a checkpoint's latent tail, append the sample, publish the export.

Wiring (video and audio latents stay separate until the AV concat, as in the LTX Director):
Director -> Director Guide -> Continuity Prepare -> concat AV -> sampler -> separate AV -> Crop Guides
-> Continuity Append -> decode + export -> Continuity Publish.
"""
import logging
import math
import uuid
from pathlib import Path

import torch

from .layout import audio_overlap_steps, latent_to_pixel_frames, pixel_to_latent_frames, validate_overlap
from .store import LtxClipStore, safe_id

log = logging.getLogger(__name__)
CATEGORY = "DaSiWa/LTX Continuity"


def _audio_mask(audio_latent, steps):
    samples = audio_latent["samples"]
    mask = audio_latent.get("noise_mask")
    if mask is None:
        mask = torch.ones_like(samples)
    else:
        import comfy.utils
        mask = comfy.utils.reshape_mask(mask, samples.shape).clone()
    mask[:, :, :steps] = 0.0
    return mask


class DaSiWaLTXContinuityPrepare:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "positive": ("CONDITIONING",), "negative": ("CONDITIONING",), "vae": ("VAE",),
            "video_latent": ("LATENT",), "audio_latent": ("LATENT",),
            "session": ("STRING", {"default": "ltx-session"}),
            "source_id": ("STRING", {"default": "", "tooltip": "Checkpoint clip to continue; empty starts a new take."}),
            "overlap_frames": ("INT", {"default": 25, "min": 9, "max": 241, "step": 8, "tooltip": "Pinned tail, 8k+1 pixel frames."}),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
            "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.01}),
            "capture": ("BOOLEAN", {"default": True, "tooltip": "Stage the result as a new checkpoint."}),
        }, "optional": {
            "stream": (["final", "first_pass"], {"default": "final", "tooltip": "first_pass pins the checkpoint's half-size tail for the first sampling pass of a multi-pass run."}),
            "use_guide": ("BOOLEAN", {"default": True, "tooltip": "Attend the tail as keyframe tokens (core LTXVAddLatentGuide). Turn off together with freeze_overlap to pin the tail in place only."}),
            "freeze_overlap": ("BOOLEAN", {"default": False, "tooltip": "Also write the source tail into the window's first frames and freeze them (for refine passes, which would otherwise redraw the overlap and shift the seam)."}),
        }}

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "LATENT", "LATENT", "DF_LTX_CONTINUITY_CONTEXT")
    RETURN_NAMES = ("positive", "negative", "video_latent", "audio_latent", "context")
    FUNCTION = "prepare"
    CATEGORY = CATEGORY

    def prepare(self, positive, negative, vae, video_latent, audio_latent, session, source_id, overlap_frames, strength, fps, capture, stream="final", use_guide=True, freeze_overlap=False):
        session = safe_id(session)
        base = {"session": session, "capture": bool(capture), "fps": float(fps), "family": "ltx-2"}
        if not source_id:
            return positive, negative, video_latent, audio_latent, {**base, "operation": "new", "source_id": ""}
        source_id = safe_id(source_id)
        window = video_latent["samples"]
        if window.ndim != 5:
            raise ValueError("video_latent must be a 5-D LTX video latent.")
        # Keyframes appended by earlier guides sit behind the real frames; they do not count toward the window.
        window_frames = latent_to_pixel_frames(window.shape[2])
        store = LtxClipStore()
        source_video, source_audio, meta = store.load(session, source_id)
        if stream == "first_pass":
            source_video = store.load_low_tail(session, source_id)
            if source_video is None:
                raise ValueError(f"Checkpoint {source_id[:12]} has no first-pass tail: it was made with a single pass. Continue it with one pass, or start a new take.")
        overlap_latent = validate_overlap(overlap_frames, meta["frames"], None)
        if source_video.shape[2] < overlap_latent:
            raise ValueError(f"The stored tail holds {source_video.shape[2]} latent frames; the overlap needs {overlap_latent}.")
        if overlap_latent >= window.shape[2]:
            raise ValueError(f"The new window ({window_frames} frames) must be longer than the {overlap_frames}-frame overlap.")
        if source_video.shape[1] != window.shape[1] or source_video.shape[3:] != window.shape[3:]:
            raise ValueError(f"Checkpoint {source_id[:12]} is {meta['width']}x{meta['height']}"
                             + (" (final canvas)" if stream == "final" else " (first-pass tail)") + "; the window latent has another size.")
        if abs(meta["fps"] - fps) > 1e-6:
            raise ValueError(f"Checkpoint frame rate {meta['fps']} differs from {fps}.")
        from comfy_extras.nodes_lt import LTXVAddLatentGuide
        tail = {"samples": source_video[:, :, -overlap_latent:].to(window.device, window.dtype)}
        if use_guide:
            positive, negative, video_out = LTXVAddLatentGuide.execute(
                positive, negative, vae, video_latent, tail, 0, float(strength)).args
        else:
            if not freeze_overlap:
                raise ValueError("With use_guide off the tail must be pinned in place: turn freeze_overlap on.")
            video_out = {**video_latent, "noise_mask": torch.ones((window.shape[0], 1, window.shape[2], 1, 1), dtype=window.dtype, device=window.device)}
        if freeze_overlap:
            samples = video_out["samples"].clone()
            samples[:, :, :overlap_latent] = tail["samples"]
            mask = video_out["noise_mask"].clone()
            mask[:, :, :overlap_latent] = 0.0
            video_out = {**video_out, "samples": samples, "noise_mask": mask}
        audio = audio_latent["samples"]
        steps = audio_overlap_steps(overlap_frames, window_frames, audio.shape[2])
        audio_tail = source_audio[:, :, -steps:].to(audio.device, audio.dtype)
        if audio_tail.shape[1] != audio.shape[1] or audio_tail.shape[3] != audio.shape[3]:
            raise ValueError("Checkpoint audio latent does not match the audio VAE of this window.")
        merged = audio.clone()
        merged[:, :, :steps] = audio_tail
        audio_out = {**audio_latent, "samples": merged, "noise_mask": _audio_mask({**audio_latent, "samples": merged}, steps)}
        context = {**base, "operation": "continue", "source_id": source_id, "overlap_frames": int(overlap_frames),
                   "overlap_latent": overlap_latent, "audio_steps": steps, "source_frames": meta["frames"],
                   "window_frames": window_frames}
        return positive, negative, video_out, audio_out, context


def _join_video(previous, window, overlap, mode):
    """Cumulative latent: `previous` followed by the window past its pinned overlap, the overlap itself joined per `mode`."""
    if mode == "prefix":
        return torch.cat([previous, window[:, :, overlap:]], dim=2)
    if mode == "replace":
        return torch.cat([previous[:, :, :-overlap], window], dim=2)
    if mode == "crossfade":
        w = (torch.arange(1, overlap + 1, device=window.device, dtype=window.dtype) / (overlap + 1)).view(1, 1, -1, 1, 1)
        blend = previous[:, :, -overlap:] * (1 - w) + window[:, :, :overlap] * w
        return torch.cat([previous[:, :, :-overlap], blend, window[:, :, overlap:]], dim=2)
    raise ValueError(f"Unknown join mode {mode!r}.")


def _join_video(previous, window, overlap, mode):
    """Cumulative latent: `previous` followed by the window past its pinned overlap, the overlap itself joined per `mode`."""
    if mode == "prefix":
        return torch.cat([previous, window[:, :, overlap:]], dim=2)
    if mode == "replace":
        return torch.cat([previous[:, :, :-overlap], window], dim=2)
    if mode == "crossfade":
        w = (torch.arange(1, overlap + 1, device=window.device, dtype=window.dtype) / (overlap + 1)).view(1, 1, -1, 1, 1)
        blend = previous[:, :, -overlap:] * (1 - w) + window[:, :, :overlap] * w
        return torch.cat([previous[:, :, :-overlap], blend, window[:, :, overlap:]], dim=2)
    raise ValueError(f"Unknown join mode {mode!r}.")


class DaSiWaLTXContinuitySeamMask:
    """Mask a band of latent frames around the pinned-overlap boundary of a sampled window for a short partial-denoise pass.

    The first new frames are generated next to the (pinned) overlap but are not forced to continue it, which can leave a small
    pop at the seam. Re-sampling a few latent frames on both sides of the boundary with everything else frozen lets the model
    reconcile both sides (the audio stays frozen). Wire: window video + audio -> Seam Mask -> concat AV -> sampler (partial
    denoise, plain conditioning) -> separate AV -> Append.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "video_latent": ("LATENT",), "audio_latent": ("LATENT",), "context": ("DF_LTX_CONTINUITY_CONTEXT",),
            "frames_before": ("INT", {"default": 2, "min": 0, "max": 8, "tooltip": "Latent frames inside the pinned overlap that may change."}),
            "frames_after": ("INT", {"default": 3, "min": 1, "max": 16, "tooltip": "Latent frames after the overlap that are re-sampled."}),
        }}

    RETURN_TYPES = ("LATENT", "LATENT")
    RETURN_NAMES = ("video_latent", "audio_latent")
    FUNCTION = "mask"
    CATEGORY = CATEGORY

    def mask(self, video_latent, audio_latent, context, frames_before, frames_after):
        samples = video_latent["samples"]
        if context.get("operation") != "continue":
            raise ValueError("Seam Mask needs a continuation: there is no seam in a new take.")
        o = context["overlap_latent"]
        start, end = max(0, o - frames_before), min(samples.shape[2], o + frames_after)
        if end <= start:
            raise ValueError("The seam band is empty.")
        mask = torch.zeros((samples.shape[0], 1, samples.shape[2], 1, 1), dtype=samples.dtype, device=samples.device)
        mask[:, :, start:end] = 1.0
        audio = audio_latent["samples"]
        return ({**video_latent, "noise_mask": mask}, {**audio_latent, "noise_mask": torch.zeros_like(audio)})


class DaSiWaLTXContinuityAppend:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"video_latent": ("LATENT",), "audio_latent": ("LATENT",), "context": ("DF_LTX_CONTINUITY_CONTEXT",)},
                "optional": {"prompt": ("STRING", {"default": "", "forceInput": True}),
                             "join": (["prefix", "crossfade", "replace"], {"default": "prefix", "tooltip": "prefix keeps the whole source and adds what follows the overlap; crossfade blends the source's last overlap frames into the window's regenerated overlap in latent space (a smoother seam); replace uses the window's overlap outright."}),
                             "first_pass_latent": ("LATENT", {"tooltip": "Multi-pass: the first pass's window latent (guides cropped), kept as the checkpoint's half-size tail."})}}

    RETURN_TYPES = ("LATENT", "LATENT", "DF_LTX_CONTINUITY_TICKET", "LATENT")
    RETURN_NAMES = ("video_latent", "audio_latent", "ticket", "segment_audio_latent")
    FUNCTION = "commit"
    CATEGORY = CATEGORY

    def commit(self, video_latent, audio_latent, context, prompt="", join="prefix", first_pass_latent=None):
        video, audio = video_latent["samples"], audio_latent["samples"]
        low = None if first_pass_latent is None else first_pass_latent["samples"]
        # What was sampled without the pinned tail: the audio of a "new segment only" export (its video is the window decoded and trimmed).
        segment_audio = {**audio_latent, "samples": audio[:, :, context["audio_steps"]:] if context["operation"] == "continue" else audio}
        segment_audio.pop("noise_mask", None)
        if context["operation"] == "continue":
            store = LtxClipStore()
            previous_video, previous_audio, _ = store.load(context["session"], context["source_id"])
            o, s = context["overlap_latent"], context["audio_steps"]
            if video.shape[2] <= o or audio.shape[2] <= s:
                raise ValueError("The sampled window is not longer than the pinned overlap.")
            # The source stays untouched; only what follows its pinned tail is new.
            video = _join_video(previous_video.to(video), video, o, join)
            if low is not None:
                previous_low = store.load_low_tail(context["session"], context["source_id"])
                if previous_low is None:
                    raise ValueError("The source checkpoint has no first-pass tail; it cannot continue a multi-pass run.")
                low = torch.cat([previous_low.to(low), low[:, :, o:]], dim=2)
            audio = torch.cat([previous_audio.to(audio), audio[:, :, s:]], dim=2)
        out_video, out_audio = {**video_latent, "samples": video}, {**audio_latent, "samples": audio}
        out_video.pop("noise_mask", None)
        out_audio.pop("noise_mask", None)
        if not context.get("capture", True):
            return out_video, out_audio, {"disabled": True}, segment_audio
        ticket = LtxClipStore().stage(video, audio, {**context, "run_id": uuid.uuid4().hex, "prompt": prompt}, video_low=low)
        if context["operation"] == "continue":
            # Publish checks the exported file against the new segment when the exporter wrote only that.
            ticket = {**ticket, "segment_frames": context["window_frames"] - context["overlap_frames"], "start_frame": context["source_frames"]}
        return out_video, out_audio, ticket, segment_audio


class DaSiWaLTXContinuityPublish:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"filename": ("STRING", {"forceInput": True}), "ticket": ("DF_LTX_CONTINUITY_TICKET",)}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("status",)
    FUNCTION = "publish"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY

    def publish(self, filename, ticket):
        if ticket.get("disabled"):
            return ("Continuity capture is off.",)
        import folder_paths
        path = Path(filename).resolve()
        roots = [Path(folder_paths.get_output_directory()).resolve(), Path(folder_paths.get_temp_directory()).resolve()]
        if not any(path.is_relative_to(r) for r in roots) or not path.is_file() or path.stat().st_size == 0:
            raise ValueError("The video exporter did not produce a valid output file; continuity was not advanced.")
        store = LtxClipStore()
        meta = store.inspect(ticket["session"], ticket["clip_id"], ready=False)
        import av
        with av.open(str(path)) as media:
            stream = next((s for s in media.streams if s.type == "video"), None)
            if stream is None:
                raise ValueError("Continuity export has no video stream.")
            seconds = (float(stream.duration * stream.time_base) if stream.duration is not None
                       else float(media.duration or 0) / av.time_base)
        segment = ticket.get("segment_frames")
        # The exporter wrote either the whole timeline or, for "new segment only", just what this run added.
        expected = (meta["frames"] if segment is None else segment if abs(seconds - segment / meta["fps"]) <= abs(seconds - meta["frames"] / meta["fps"]) else meta["frames"]) / meta["fps"]
        if not math.isfinite(seconds) or abs(seconds - expected) > max(0.125, 2 / meta["fps"]):
            raise ValueError("Export duration differs from the saved LTX timeline. Check FPS and trimming; checkpoint remains staged.")
        export = {"kind": "segment", "start_frame": ticket["start_frame"], "frames": segment} if segment is not None and expected != meta["frames"] / meta["fps"] else None
        import comfy.model_management
        comfy.model_management.throw_exception_if_processing_interrupted()
        data = store.publish(ticket, path, export=export)
        message = f"Saved {data['frames']} frames ({data['seconds']:.3f}s), clip {data['clip_id'][:8]}."
        try:
            from server import PromptServer
            PromptServer.instance.send_sync("df_ltx_continuity_saved", {"session": ticket["session"], "clip_id": ticket["clip_id"], "status": message})
        except (ImportError, AttributeError):
            pass
        return {"ui": {"text": [message]}, "result": (message,)}


NODE_CLASS_MAPPINGS = {c.__name__: c for c in (DaSiWaLTXContinuityPrepare, DaSiWaLTXContinuityAppend, DaSiWaLTXContinuityPublish)}
NODE_DISPLAY_NAME_MAPPINGS = {
    "DaSiWaLTXContinuityPrepare": "LTX Continuity • Prepare",
    "DaSiWaLTXContinuityAppend": "LTX Continuity • Append & Stage",
    "DaSiWaLTXContinuityPublish": "LTX Continuity • Publish Export",
}
