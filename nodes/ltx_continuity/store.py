"""Immutable LTX continuity checkpoints: one cumulative audio/video latent per clip."""
from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .layout import LATENT_CHANNELS, is_pixel_frames, latent_to_pixel_frames

VERSION = "0.2.0"
# Multi-pass checkpoints also keep the last LOW_TAIL latent frames of the first (half-size) pass: the pinned tail must exist at that pass's canvas.
LOW_TAIL = 31
_ID = re.compile(r"^[a-zA-Z0-9_-]{1,80}$")
_LOCK = threading.RLock()
_FLOATS = {"F16", "BF16", "F32", "F64"}


def safe_id(value):
    value = str(value)
    if not _ID.fullmatch(value):
        raise ValueError("Invalid continuity session/clip ID (letters, numbers, _ and - only).")
    return value


def atomic_json(path: Path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")
    os.replace(temp, path)


class LtxClipStore:
    """IDs never denote 'latest' during execution: every queue pins a parent."""

    def __init__(self, root=None):
        if root is None:
            import folder_paths
            root = Path(folder_paths.get_output_directory()) / "df_ltx_continuity"
        self.root = Path(root).resolve()

    def session_dir(self, session):
        path = self.root / safe_id(session)
        if not path.resolve().is_relative_to(self.root):
            raise ValueError("Session path escapes the continuity store.")
        return path

    def clip_dir(self, session, clip):
        path = self.session_dir(session) / safe_id(clip)
        if not path.resolve().is_relative_to(self.root):
            raise ValueError("Clip path escapes the continuity store.")
        return path

    def metadata(self, session, clip, ready=True):
        data = json.loads((self.clip_dir(session, clip) / "clip.json").read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("session") != session or data.get("clip_id") != clip:
            raise ValueError("Checkpoint identity does not match its directory.")
        if data.get("status") not in {"staged", "ready"}:
            raise ValueError("Invalid checkpoint status.")
        if ready and data["status"] != "ready":
            raise ValueError("The source clip has not finished exporting successfully.")
        if not is_pixel_frames(data.get("frames")) or data["frames"] < 9:
            raise ValueError("Invalid checkpoint frame count.")
        if any(type(data.get(k)) is not int or data[k] <= 0 for k in ("width", "height", "created_ns")):
            raise ValueError("Invalid checkpoint dimensions or timestamp.")
        fps = data.get("fps")
        if not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Invalid checkpoint frame rate.")
        return data

    def inspect(self, session, clip, ready=True):
        """Read metadata and safetensors headers, never the tensors."""
        data = self.metadata(session, clip, ready)
        path = self.clip_dir(session, clip) / "latent.safetensors"
        try:
            with safe_open(str(path), framework="pt", device="cpu") as file:
                if set(file.keys()) not in ({"video", "audio"}, {"video", "audio", "video_low"}):
                    raise ValueError("Expected video and audio streams.")
                if "video_low" in file.keys():
                    ls = file.get_slice("video_low").get_shape()
                    if len(ls) != 5 or ls[:2] != [1, LATENT_CHANNELS] or ls[2] < 1:
                        raise ValueError("Invalid first-pass tail shape.")
                v, a = file.get_slice("video"), file.get_slice("audio")
                vs, aus = v.get_shape(), a.get_shape()
                if len(vs) != 5 or vs[:2] != [1, LATENT_CHANNELS] or len(aus) != 4 or aus[0] != 1:
                    raise ValueError("Invalid LTX latent shapes.")
                if latent_to_pixel_frames(vs[2]) != data["frames"]:
                    raise ValueError("Tensor frame count differs from checkpoint metadata.")
                if v.get_dtype() not in _FLOATS or a.get_dtype() not in _FLOATS:
                    raise ValueError("Checkpoint streams must be floating point.")
        except Exception as exc:
            raise ValueError(f"Checkpoint {clip[:12]} is missing or invalid: {exc}") from exc
        return {**data, "latent_bytes": path.stat().st_size}

    def load(self, session, clip):
        metadata = self.inspect(session, clip)
        tensors = load_file(str(self.clip_dir(session, clip) / "latent.safetensors"), device="cpu")
        return tensors["video"], tensors["audio"], metadata

    def load_low_tail(self, session, clip):
        """The checkpoint's first-pass (half-size) tail, or None for a single-pass checkpoint."""
        path = self.clip_dir(session, clip) / "latent.safetensors"
        with safe_open(str(path), framework="pt", device="cpu") as file:
            return file.get_tensor("video_low") if "video_low" in file.keys() else None

    def stage(self, video, audio, context, video_low=None):
        if video.ndim != 5 or audio.ndim != 4:
            raise ValueError("Expected a 5-D video latent and a 4-D audio latent.")
        frames = latent_to_pixel_frames(video.shape[2])
        session, clip = safe_id(context["session"]), safe_id(context["run_id"])
        directory = self.clip_dir(session, clip)
        directory.mkdir(parents=True, exist_ok=False)
        temp = directory / "latent.safetensors.tmp"
        try:
            tensors = {"video": video.detach().cpu().contiguous(), "audio": audio.detach().cpu().contiguous()}
            if video_low is not None:
                tensors["video_low"] = video_low[:, :, -LOW_TAIL:].detach().cpu().contiguous()
            save_file(tensors, str(temp))
            os.replace(temp, directory / "latent.safetensors")
            data = {"schema": 1, "package_version": VERSION, "clip_id": clip, "session": session,
                    "status": "staged", "created_ns": time.time_ns(), "parent_id": context.get("source_id", ""),
                    "frames": frames, "fps": context["fps"], "seconds": frames / context["fps"],
                    "width": video.shape[4] * 32, "height": video.shape[3] * 32,
                    "family": context.get("family", "ltx-2"), "overlap_frames": context.get("overlap_frames", 0),
                    "prompt": context.get("prompt", ""), "provenance": context.get("provenance", {})}
            atomic_json(directory / "clip.json", data)
        finally:
            temp.unlink(missing_ok=True)
        return {"session": session, "clip_id": clip}

    def publish(self, ticket, output_path, export=None):
        session, clip = ticket["session"], ticket["clip_id"]
        with _LOCK:
            data = self.inspect(session, clip, ready=False)
            data.pop("latent_bytes", None)
            data.update(status="ready", output_path=str(output_path), completed_ns=time.time_ns())
            if export is not None:
                data["export"] = export
            atomic_json(self.clip_dir(session, clip) / "clip.json", data)
            atomic_json(self.session_dir(session) / "latest.json", {"clip_id": clip})
        return data

    def list_clips(self, session):
        directory = self.session_dir(session)
        clips, unavailable, staged = [], 0, 0
        for path in directory.glob("*/clip.json"):
            try:
                data = self.metadata(session, path.parent.name, ready=False)
                if data["status"] == "staged":
                    staged += 1
                    continue
                data = self.inspect(session, path.parent.name)
                output = data.pop("output_path", None)
                export = dict(data.get("export") or {"kind": "full", "start_frame": 0, "frames": data["frames"]})
                if isinstance(output, str) and output:
                    import folder_paths
                    for kind, root in (("output", folder_paths.get_output_directory()), ("temp", folder_paths.get_temp_directory())):
                        base = Path(root).resolve()
                        exported = Path(output).resolve()
                        if exported.is_relative_to(base) and exported.is_file() and exported.stat().st_size:
                            rel = exported.relative_to(base)
                            export.update(filename=rel.name, subfolder="" if rel.parent == Path(".") else rel.parent.as_posix(), type=kind)
                            break
                data["export"] = export
                clips.append(data)
            except (ValueError, OSError, KeyError, TypeError):
                unavailable += 1
        clips.sort(key=lambda c: (c["completed_ns"], c["clip_id"]), reverse=True)
        return {"clips": clips[:200], "latest_id": clips[0]["clip_id"] if clips else "", "ready_count": len(clips),
                "latent_bytes": sum(c["latent_bytes"] for c in clips), "unavailable_count": unavailable,
                "staged_count": staged, "latest_completed_ns": clips[0]["completed_ns"] if clips else 0}
