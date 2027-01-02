"""The LTX Director Guide reads motion videos only from ComfyUI's input folder."""
import os
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.environ.get("COMFYUI_PATH") or str(ROOT.parent / "ComfyUI"))
package = types.ModuleType("_ltx_guide_nodes")
package.__path__ = [str(ROOT / "nodes")]
sys.modules[package.__name__] = package
import comfy.cli_args

comfy.cli_args.args.cpu = True
import folder_paths

director = pytest.importorskip("_ltx_guide_nodes.ltx_director.director")
from _ltx_guide_nodes.ltx_director import guide


def test_motion_videos_come_from_the_input_folder_only(tmp_path, monkeypatch):
    inputs = tmp_path / "input"
    (inputs / "whatdreamscost").mkdir(parents=True)
    own = inputs / "whatdreamscost" / "clip.mp4"
    own.write_bytes(b"x")
    outside = tmp_path / "private.mp4"
    outside.write_bytes(b"x")
    monkeypatch.setattr(folder_paths, "get_input_directory", lambda: str(inputs))
    # What the timeline stores after an upload, and an absolute path to the same file.
    for name in ("whatdreamscost/clip.mp4", "clip.mp4", str(own)):
        assert guide._resolve_input_video_path(name) == str(own)
    for name in (str(outside), "../private.mp4", "whatdreamscost/../../private.mp4", "", None):
        with pytest.raises(FileNotFoundError, match="input folder"):
            guide._resolve_input_video_path(name)
