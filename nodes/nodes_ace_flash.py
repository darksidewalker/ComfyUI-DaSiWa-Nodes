"""ACE Music V1 Flash, run in-process inside ComfyUI.

The reference program (ACE-Music/ACE-Music-V1-Flash, Apache-2.0) splits the model
chain across a Rust service and resident Python workers. Inside the node pack the
same chain runs in this process: the looped Qwen3.5 LM (Transformers baseline),
the 2B flow-matching DiT and the convolutional decoder load from the released
weight folders and the song is generated on the backend's own device.

The ported modules live in ``ace_flash/`` (imports rewritten, loguru replaced by
the standard library); the nodes below are the ComfyUI face: a loader that owns
the models and a generator that drives the streaming window loop.
"""

import json
import os
import random
from pathlib import Path

import torch
from safetensors.torch import save_file

from .ace_flash.audio_decoder import AceMusicFlashAudioDecoder
from .ace_flash.dit import AceMusicFlashDiT
from .ace_flash.lm_runtime import AceMusicFlashTransformersLM
from .ace_flash.solver import default_steps
from .ace_flash.timeline import HOP, SAMPLE_RATE, WINDOW_FRAMES

# The reference's streaming geometry: first window CONTEXT+HOP frames, later
# windows overlap CONTEXT frames and add HOP new ones (25 fps of song).
CONTEXT = WINDOW_FRAMES - HOP
REDO_FRAMES = 16

# Resolved folder -> loaded bundle, so repeated runs do not reload the models.
_BUNDLES: dict[str, dict] = {}


def resolve_models_dir(models_dir: str) -> Path:
    """Absolute paths are used as given; relative names resolve against ACE_MUSIC_MODELS_ROOT."""
    path = Path(models_dir)
    if not path.is_absolute():
        root = os.environ.get("ACE_MUSIC_MODELS_ROOT", "")
        if not root:
            raise RuntimeError(
                f"ACE Music models folder {models_dir!r} is relative and ACE_MUSIC_MODELS_ROOT "
                "is not set; pass the absolute folder that contains lm/, dit/ and decoder/."
            )
        path = Path(root) / path
    missing = [
        file
        for _, file in (
            ("lm", "lm/config.json"),
            ("dit", "dit/weights.safetensors"),
            ("decoder", "decoder/weights.safetensors"),
        )
        if not (path / file).is_file()
    ]
    if missing:
        raise RuntimeError(
            f"ACE Music models folder {path} is missing {', '.join(missing)}; "
            "download ACE-Music/ACE-Music-V1-Flash into it."
        )
    return path


def _device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_bundle(models_dir: str) -> dict:
    path = resolve_models_dir(models_dir)
    return _bundle_at(path)


def _bundle_at(path: Path) -> dict:
    key = str(path)
    bundle = _BUNDLES.get(key)
    if bundle is not None:
        return bundle
    device = _device()
    # The LM names its precision (SAMPLES lookup in lm_runtime); DiT/decoder only take the device.
    dtype = "bfloat16" if device.type == "cuda" else "float32"
    lm = AceMusicFlashTransformersLM(path / "lm", device=device, dtype=dtype)
    dit = AceMusicFlashDiT(path / "dit", device=device)
    decoder = AceMusicFlashAudioDecoder(path / "decoder", device=device)
    bundle = {"lm": lm, "dit": dit, "decoder": decoder, "device": device, "path": path}
    _BUNDLES[key] = bundle
    return bundle


def load_from_checkpoint(ckpt_path: Path) -> dict:
    """Unpack a bundled checkpoint into its component folders once, then load it."""
    cache = ckpt_path.with_suffix(".extracted")
    if not (cache / "lm/config.json").is_file():
        from safetensors import safe_open

        cache.mkdir(parents=True, exist_ok=True)
        groups = {"lm": {}, "lm/loop": {}, "dit": {}, "decoder": {}, "drafter": {}}
        with safe_open(str(ckpt_path), framework="pt") as handle:
            metadata = handle.metadata() or {}
            configs = json.loads(metadata.get("configs", "{}"))
            for key in handle.keys():
                component, _, rest = key.partition(".")
                if component == "lm":
                    if rest.startswith("loop."):
                        groups["lm/loop"][rest[len("loop."):]] = handle.get_tensor(key)
                    else:
                        groups["lm"][rest] = handle.get_tensor(key)
                elif component in groups:
                    groups[component][rest] = handle.get_tensor(key)
        names = {"lm": "model.safetensors", "lm/loop": "weights.safetensors", "dit": "weights.safetensors",
                 "decoder": "weights.safetensors", "drafter": "model.safetensors"}
        for group, tensors in groups.items():
            if not tensors:
                continue
            target = cache / group
            target.mkdir(parents=True, exist_ok=True)
            save_file(tensors, str(target / names[group]))
        for relative, text in configs.items():
            target = cache / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text)
    return _bundle_at(cache)


class DaSiWa_AceMusicFlashLoader:
    """Loads the ACE Music Flash language model, DiT and decoder from one folder."""

    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths

        return {
            "required": {
                "ckpt_name": (["", *folder_paths.get_filename_list("checkpoints")],
                              {"default": "",
                               "tooltip": "Bundled ACE Music Flash checkpoint, or empty to use the folder below."}),
                "models_dir": (
                    "STRING",
                    {"default": "ace-music-flash",
                     "tooltip": "Folder with lm/, dit/ and decoder/ (absolute, or relative to ACE_MUSIC_MODELS_ROOT)."},
                ),
            }
        }

    RETURN_TYPES = ("ACE_FLASH",)
    RETURN_NAMES = ("flash",)
    FUNCTION = "load"
    CATEGORY = "audio"
    DESCRIPTION = "Loads ACE Music V1 Flash (looped LM + DiT + decoder) for in-process generation."

    def load(self, models_dir, ckpt_name):
        if ckpt_name:
            import folder_paths

            path = folder_paths.get_full_path("checkpoints", ckpt_name)
            if not path:
                raise RuntimeError(f"Checkpoint {ckpt_name!r} is not in the checkpoints folder.")
            return (load_from_checkpoint(Path(path)),)
        return (load_bundle(models_dir),)


def _windows(token_count: int):
    """Mirror the reference Timeline: first window, then HOP new frames with a CONTEXT overlap."""
    windows = []
    previous = 0
    while previous < token_count:
        overlap = min(previous, CONTEXT)
        target = previous + HOP if previous else CONTEXT
        end = min(token_count, target)
        redo = min(overlap, REDO_FRAMES) if previous else 0
        windows.append((previous - overlap, end, overlap, redo, end == token_count))
        previous = end
    return windows


class DaSiWa_AceMusicFlashGenerate:
    """Generates one whole song in-process and returns it as 48 kHz stereo AUDIO."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "flash": ("ACE_FLASH",),
                "caption": ("STRING", {"multiline": True, "default": ""}),
                "lyrics": ("STRING", {"multiline": True, "default": ""}),
                "duration": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 600.0, "step": 1.0}),
                "seed": ("INT", {"default": -1, "min": -1, "max": 0xFFFFFFFFFFFFFFFF}),
                "abc": ("BOOLEAN", {"default": False}),
                "streaming": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "generate"
    CATEGORY = "audio"
    DESCRIPTION = "Runs the ACE Music Flash chain (LM plan/score/tokens, DiT windows, decoder) in-process."

    def generate(self, flash, caption, lyrics, duration, seed, abc, streaming):
        if not caption.strip():
            raise RuntimeError("Caption must not be blank.")
        if duration > 600.0:
            raise RuntimeError("Duration must be at most 600 seconds.")
        lm, dit, decoder = flash["lm"], flash["dit"], flash["decoder"]
        seed = random.randrange(0, 2**53) if seed is None or seed < 0 else int(seed)
        options = {
            "caption": caption,
            "lyrics": lyrics,
            "abc": bool(abc),
            "music": True,
            "seed": seed,
            "duration": float(duration) if duration > 0 else None,
            "max_duration": 600.0,
        }
        # run_stages mutates the state it is given, so the tokens come back through it.
        state = {"stage": "plan", "ids": [], "music_tokens": []}
        result = lm.run({"options": options, "state": state}, emit=lambda *args, **kwargs: None)
        if result.get("status") != "complete":
            raise RuntimeError(f"ACE Music language model ended with {result.get('status')!r}.")
        tokens = state["music_tokens"]
        if not tokens:
            raise RuntimeError("ACE Music language model wrote no music tokens.")

        condition = {"caption": caption, "lyrics": lyrics}
        dit.prepare_condition(condition)
        steps = default_steps("ab3")
        pcm = []
        committed = 0
        latent_buf = torch.empty((0, 128), dtype=torch.float32)
        for start, end, overlap, redo, final in _windows(len(tokens)):
            reference = (
                latent_buf[start : start + overlap]
                if overlap
                else torch.empty((0, 128), dtype=torch.float32)
            )
            latent, _ = dit.generate(
                tokens[start:end],
                condition,
                reference,
                seed=seed,
                redo=redo,
                steps=steps,
                scale=1.0,
                sampler="ab3",
                full_context=final and end <= WINDOW_FRAMES,
            )
            latent_array = torch.as_tensor(latent).float().cpu()
            if len(latent_buf) < end:
                latent_buf = torch.cat([latent_buf, torch.zeros(end - len(latent_buf), 128)])
            latent_buf[start:end] = latent_array
            latent_tensor = latent_array.to(flash["device"])
            piece = decoder.decode(latent_tensor, start_sample=committed)
            pcm.append(piece.float().cpu())
            committed += len(piece)
        if not pcm:
            raise RuntimeError("ACE Music produced no audio.")
        waveform = torch.cat(pcm, dim=0).t().contiguous()  # [2, T]
        return ({"waveform": waveform, "sample_rate": SAMPLE_RATE},)
