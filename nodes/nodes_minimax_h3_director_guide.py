"""Thin Director adapter for ComfyUI's native MiniMax H3 nodes."""

from .helper_minimax_h3_director import FPS, normalize_guide
from .helper_refmod_format import refmod_fingerprint
from .refmod_view import cut_to_length, native_view
from .helper_logging import log_dasiwa


def _describe_output(value) -> str:
    if isinstance(value, dict):
        details = []
        for key, item in value.items():
            shape = getattr(item, "shape", None)
            details.append(f"{key}:{tuple(shape) if shape is not None else type(item).__name__}")
        return "{" + ", ".join(details) + "}"
    shape = getattr(value, "shape", None)
    if shape is not None:
        return f"{type(value).__name__}{tuple(shape)}"
    if isinstance(value, (list, tuple)):
        return f"{type(value).__name__}[{len(value)}]"
    return type(value).__name__


def _native_node(name):
    """Resolve at execution so installed ComfyUI updates are used automatically."""
    try:
        from comfy_extras import nodes_minimax_h3
        return getattr(nodes_minimax_h3, name)
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            f"MiniMax H3 Director requires ComfyUI's native {name} node. "
            "Update ComfyUI to a version that includes MiniMax H3 support."
        ) from exc

def _h3_vae_kind(value):
    first_stage = getattr(value, "first_stage_model", None)
    class_name = type(first_stage).__name__ if first_stage is not None else ""

    if class_name == "MiniMaxH3VideoVAE":
        return "video"
    if class_name == "MiniMaxH3AudioVAE":
        return "audio"
    return "unknown"


def _validate_h3_vaes(vae, audio_vae, mode, *, audio_required=True):
    vae_kind = _h3_vae_kind(vae)
    audio_vae_kind = _h3_vae_kind(audio_vae)

    if vae_kind == "audio":
        raise ValueError(
            "MiniMax H3 Director: Audio VAE is connected to the 'vae' "
            "(Video VAE) slot. Connect an H3 video VAE (e.g. minimax_h3_video_vae_* or minimax_h3_sol_vae_*) to 'vae'."
        )

    if mode == "REF2VA":
        if audio_required and audio_vae is None:
            raise ValueError("audio_vae is required for REF2VA")

        if audio_vae_kind == "video":
            raise ValueError(
                "MiniMax H3 Director: Video VAE is connected to the "
                "'audio_vae' slot. Connect minimax_h3_audio_vae_* to 'audio_vae'."
            )

def _stored_view(block, latent):
    """The reference's own pixels from the file, or None: then they are decoded from the latent, as before 0.6.3.
    A strength below 1 weakens the decoded picture too, so it keeps decoding."""
    if block.get("_view") is None or float(block.get("strength", 1)) != 1:
        return None
    try:
        return native_view(block["_view"], block["kind"], latent, FPS // 2)
    except Exception as exc:
        log_dasiwa("MiniMax H3 Director Guide", f"RefMod '{block.get('name', '')}': stored picture not readable ({exc}); decoding the latent")
        return None


class MiniMaxH3DirectorGuide:
    """Turn one Director guide socket into the exact native MiniMax H3 call."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "guide": ("MINIMAX_H3_DIRECTOR_GUIDE",),
            },
            "optional": {
                "audio_vae": ("VAE",),
                "anti_drift": ("BOOLEAN", {"default": False, "tooltip":
                    "Keeps long continuity chains from falling apart: every continued clip holds the first picture of "
                    "the chain. For one scene that goes on; a change of pose can jump at a join. Needs MiniMaxH3 Anchor "
                    "Protection (drop_last 0) and MiniMaxH3 Keystone Attention."}),
            },
            "hidden": {"prompt": "PROMPT", "unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("CONDITIONING", "LATENT", "DF_H3_CONTINUITY_CONTEXT")
    RETURN_NAMES = ("positive", "latent", "continuity_context")
    FUNCTION = "apply"
    CATEGORY = "DaSiWa/MiniMax H3"

    @classmethod
    def IS_CHANGED(cls, clip, vae, guide, audio_vae=None, **kwargs):
        if isinstance(guide, dict) and "continuity" in guide:
            from .h3_continuity.core import parse_settings
            settings = parse_settings(guide["continuity"])
            if settings["capture"] or settings["operation"] == "continue":
                return float("nan")
        items = guide.get("minimax_ref_items", []) if isinstance(guide, dict) else []
        return tuple((item["name"], refmod_fingerprint(item["name"])) for item in items if item.get("name"))

    def apply(self, clip, vae, guide, audio_vae=None, prompt=None, unique_id=None, anti_drift=False):
        raw = guide.get("continuity") if isinstance(guide, dict) else None
        if raw is None:
            return (*self._apply_native(clip, vae, guide, audio_vae), {"disabled": True})
        from .h3_continuity.core import ClipStore, parse_settings, prepare_continuation, add_tail, continuation_timing
        from .h3_continuity.vendor.continuation_nodes import _require_native_arbitrary_guides
        settings = parse_settings(raw)
        if anti_drift:
            from .h3_continuity.core import anti_drift_settings
            settings = anti_drift_settings(settings)
        continuing = settings["operation"] == "continue"
        if not continuing and (not settings["capture"] or guide["mode"] == "Image Inpaint"):
            return (*self._apply_native(clip, vae, guide, audio_vae), {"disabled": True})
        if guide["mode"] == "Image Inpaint":
            raise ValueError("Continuity requires a video mode, not Image Inpaint.")
        if abs(float(guide.get("frame_rate", 24)) - 24) > 1e-6:
            raise ValueError("H3 continuity uses native 24 fps. Set Director frame_rate to 24.")
        from .h3_continuity.validation import validate_capture_graph
        validate_capture_graph(prompt, unique_id, settings["output_mode"])
        _require_native_arbitrary_guides()
        context = {**settings, "mode": guide["mode"],
                   "resolved_prompt": guide.get("resolved_prompt", guide.get("prompt", ""))}
        if not continuing:
            positive, latent = self._apply_native(clip, vae, guide, audio_vae)
            context.update(source_id="", overlap_frames=0, extension_frames=0)
            return positive, latent, context
        if settings["source_kind"] == "video":
            from .h3_continuity.video_source import import_checkpoint, read_manifest, input_video, file_digest, import_cache_id
            _validate_h3_vaes(vae, audio_vae, "REF2VA")
            store = ClipStore()
            cached = None
            if settings['output_mode'] == 'segment':
                manifest = read_manifest(store,settings['source_video_id'])
                source_id = import_cache_id(manifest,guide)
                if store.member(settings['session'],source_id,'clip.json').exists():
                    path = input_video(manifest['filename'])
                    if file_digest(path,interrupt=True) != manifest['sha256']:
                        raise ValueError('The selected source video changed. Select it again before continuing.')
                    cached = store.inspect(settings['session'],source_id)
            if cached is not None:
                metadata = cached
            else:
                previous, metadata, source_id = import_checkpoint(settings, guide, vae, audio_vae)
            context["source_id"] = source_id
        else:
            from .h3_continuity.inspection import checkpoint_issues
            store = ClipStore()
            info = store.inspect(settings["session"], settings["source_id"])
            issues = checkpoint_issues(info, guide["mode"], guide["width"], guide["height"])
            if issues:
                raise ValueError(" ".join(issues))
            metadata = info
            if settings["output_mode"] == "full":
                previous, metadata = store.load(settings["session"], settings["source_id"])
        if settings.get("version", 2) >= 3:
            settings.update(continuation_timing(settings["duration_seconds"], settings["overlap_frames"], metadata["frames"]))
            context.update({key: settings[key] for key in ("overlap_frames", "extension_frames", "duration_seconds")})
        if settings["output_mode"] == "segment":
            from .h3_continuity.core import prepare_segment_continuation
            settings["source_id"] = context["source_id"]
            from .h3_continuity.segment_store import file_stamp
            store = ClipStore()
            source_path = store.member(settings['session'],settings['source_id'],'delta.safetensors' if metadata.get('schema') == 2 else 'latent.safetensors')
            stamp = file_stamp(source_path)
            updated, target, layout, previous = prepare_segment_continuation(store, metadata, guide, settings)
            if stamp != file_stamp(source_path):
                raise ValueError('Continuity source changed while preparing its tail.')
            context['source_file_stamp'] = stamp
            context["source_frames"] = metadata["frames"]
        else:
            updated, target, layout = prepare_continuation(previous, metadata, guide, settings)
        positive, _ = self._apply_native(clip, vae, updated, audio_vae)
        context.update(layout=layout, resolved_prompt=updated["resolved_prompt"],
                       provenance={"source_kind": settings["source_kind"],
                                   "source_video_id": settings.get("source_video_id", "")})
        if settings.get("degradation_protection"):
            from .h3_protection.anchor import resolve_anchor, validate_anchor
            anchor = resolve_anchor(store, settings["session"], context["source_id"],
                                    settings.get("anchor_id") or None)
            validate_anchor(store, settings["session"], anchor, guide["mode"],
                            guide["width"], guide["height"])
            context["anchor_id"] = anchor
            if not settings["tail_guide"]:
                # Anchor Protection alone carries the tail, as held frames in the target.
                return positive, target, context
        return add_tail(positive, previous, target, layout), target, context

    def _apply_native(self, clip, vae, guide, audio_vae=None):
        state = normalize_guide(guide)
        pure_preencoded = bool(state.minimax_ref_items) and not any((
            state.ref_images, state.ref_videos, state.ref_video_audios, state.ref_audios))
        _validate_h3_vaes(vae, audio_vae, state.mode, audio_required=not pure_preencoded)

        if state.mode in {"T2VA", "I2VA", "FL2VA", "L2VA"}:
            native = _native_node("MiniMaxH3ImageToVideo")
            log_dasiwa(
                "MiniMax H3 Director Guide",
                f"mode=FL2VA; upstream=MiniMaxH3ImageToVideo; clip={type(clip).__name__}; "
                f"vae={type(vae).__name__}; audio_vae=not-used; frames={state.length}; "
                f"first_frame={state.first_frame is not None}; last_frame={state.last_frame is not None}",
            )
            positive, latent = native.execute(
                clip, vae, state.resolved_prompt, state.width, state.height, state.length,
                state.first_frame, state.last_frame,
            )
            log_dasiwa(
                "MiniMax H3 Director Guide",
                f"passed forward from MiniMaxH3ImageToVideo: conditioning={_describe_output(positive)}; "
                f"latent={_describe_output(latent)}",
            )
            return positive, latent

        if state.mode == "Image Inpaint":
            if state.first_frame is None:
                raise ValueError("Image Inpaint requires one image keyframe")
            native = _native_node("MiniMaxH3ImageToVideo")
            log_dasiwa(
                "MiniMax H3 Director Guide",
                f"mode=Image Inpaint; upstream=MiniMaxH3ImageToVideo; clip={type(clip).__name__}; "
                f"vae={type(vae).__name__}; audio_vae=not-used; frames=5; "
                f"first_frame={state.first_frame is not None}; last_frame=None",
            )
            positive, latent = native.execute(
                clip, vae, state.resolved_prompt, state.width, state.height, 5,
                state.first_frame, None,
            )
            log_dasiwa(
                "MiniMax H3 Director Guide",
                f"passed forward from MiniMaxH3ImageToVideo: conditioning={_describe_output(positive)}; "
                f"latent={_describe_output(latent)}",
            )
            return positive, latent

        ref_blocks = list(state.minimax_ref_items or [])
        if audio_vae is None and not pure_preencoded:
            raise ValueError("audio_vae is required for REF2VA")
        native = _native_node("MiniMaxH3ReferenceToVideo")
        ref_clip = clip
        native_blocks = []
        if ref_blocks:
            decoded_items = []
            for block in ref_blocks:
                if block.get("kind") == "audio":
                    decoded_items.append({"type": "audio"})
                    native_blocks.append({"kind": "audio", "ref_audio_t": int(block.get("latent_t", 0)),
                                          "audio_latent": block["latent"]})
                    continue
                latent = block["latent"]
                if block["kind"] == "video" and block.get("_concept") == "motion":
                    # As the native node does with a clip longer than the new video. Other video RefMods can be stills
                    # of one person stacked along time; they stay whole.
                    latent = cut_to_length(latent, state.length)
                view = _stored_view(block, latent)
                pixels = vae.decode(latent) if view is None else view
                if getattr(pixels, "ndim", 0) == 5 and pixels.shape[0] == 1:
                    pixels = pixels[0]
                if getattr(pixels, "ndim", 0) != 4 or pixels.shape[-1] != 3:
                    raise ValueError("Connect the MiniMax H3 video VAE: invalid decoded RefMod shape.")
                # Video refs need ref_audio_t/latent_t for ComfyUI's PackedLayout; images don't.
                is_video = block["kind"] == "video" or (getattr(latent, "ndim", 0) >= 5 and latent.shape[2] > 1)
                if is_video:
                    # Match native H3's 2-fps Qwen presentation; keep the full DiT latent.
                    qwen_frames = pixels[::FPS // 2].cpu().clone() if view is None else view
                    decoded_items.append({"type": "video", "data": qwen_frames,
                                          "timestamps": [i / 2.0 for i in range(qwen_frames.shape[0])]})
                    native_block = {"kind": block["kind"], "latent": latent,
                                    "latent_t": latent.shape[2], "latent_h": latent.shape[3], "latent_w": latent.shape[4],
                                    "ref_audio_t": 0, "audio_latent": None}
                else:
                    decoded_items.append({"type": "image", "data": pixels.cpu().clone()})
                    # Image refs are still 5D (B,C,T=1,H,W); skip the temporal dim.
                    native_block = {"kind": "image", "latent": latent,
                                    "latent_h": latent.shape[3], "latent_w": latent.shape[4]}
                native_blocks.append(native_block)

            class ReferenceClip:
                def tokenize(self, text, **kwargs):
                    # Native H3 contract: reference media are supplied only at tokenize time.
                    kwargs["minimax_ref_items"] = list(kwargs.get("minimax_ref_items") or []) + decoded_items
                    return clip.tokenize(text, **kwargs)

                def encode_from_tokens_scheduled(self, tokens):
                    return clip.encode_from_tokens_scheduled(tokens)
            ref_clip = ReferenceClip()
        log_dasiwa(
            "MiniMax H3 Director Guide",
            f"mode=REF2VA; upstream=MiniMaxH3ReferenceToVideo; clip={type(clip).__name__}; "
            f"vae={type(vae).__name__}; audio_vae={type(audio_vae).__name__}; frames={state.length}; "
            f"refs=images:{len(state.ref_images)},videos:{len(state.ref_videos)},"
            f"video_audio:{len(state.ref_video_audios)},audio:{len(state.ref_audios)}",
        )
        # Current native signature puts prompt before the optional VAEs. Bind every
        # argument by name so this adapter remains safe if ComfyUI reorders inputs.
        positive, latent = native.execute(
            clip=ref_clip, prompt=state.resolved_prompt,
            width=state.width, height=state.height, length=state.length,
            ref_image_size=state.ref_image_size, vae=vae, audio_vae=audio_vae,
            ref_images=state.ref_images, ref_videos=state.ref_videos,
            ref_video_audios=state.ref_video_audios, ref_audios=state.ref_audios,
        )
        if ref_blocks:
            positive = [[embedding, {**metadata, "minimax_refs": list(metadata.get("minimax_refs", [])) + native_blocks}]
                        for embedding, metadata in positive]
        log_dasiwa(
            "MiniMax H3 Director Guide",
            f"passed forward from MiniMaxH3ReferenceToVideo: conditioning={_describe_output(positive)}; "
            f"latent={_describe_output(latent)}",
        )
        return positive, latent


NODE_CLASS_MAPPINGS = {"MiniMaxH3DirectorGuide": MiniMaxH3DirectorGuide}
NODE_DISPLAY_NAME_MAPPINGS = {"MiniMaxH3DirectorGuide": "MiniMaxH3 Director Guide"}
