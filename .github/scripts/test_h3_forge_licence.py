"""The H3 Forge ships no MiniMax-licensed text, and keeps the H3 syntax contract.

MiniMax's H3 prompt-writing guides are MiniMax H3 "Documentation" under the MiniMax
H3 Community License. The Forge carries DaSiWa-authored syntax notes instead
(data/h3_syntax_notes/), baked into data/h3_forge.json by
tools/h3_forge_clean_references.py. These tests fail on a PromptForge re-export
that was not cleaned, on pasted guide text anywhere in the pack, and on a note
rewrite that drops a rule the Director's parser or H3 relies on.
"""
import importlib
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
# Load the pack's own "nodes" package (ComfyUI core also has a nodes module).
package = sys.modules.get("nodes") or types.ModuleType("nodes")
package.__path__ = [str(ROOT / "nodes")]
sys.modules["nodes"] = package
hp = importlib.import_module("nodes.h3_prompting")

import h3_forge_clean_references as clean  # noqa: E402
import h3_vendor_fingerprints as prints  # noqa: E402

NOTES = {
    "T2VA": ["core.md", "base-modes.md"],
    "I2VA": ["core.md", "base-modes.md", "i2va.md"],
    "FL2VA": ["core.md", "base-modes.md", "fl2va.md"],
    "L2VA": ["core.md", "base-modes.md", "l2va.md"],
    "REF2VA": ["core.md", "ref2va.md"],
    "REF2VA easy": ["core.md", "ref2va.md"],
}


def _strings(o):
    if isinstance(o, str):
        yield o
    elif isinstance(o, dict):
        for v in o.values():
            yield from _strings(v)
    elif isinstance(o, list):
        for v in o:
            yield from _strings(v)


def test_shipped_bundle_is_already_clean():
    assert clean.main(["--check"]) == 0


def test_bundle_carries_no_vendor_marker():
    text = "\n".join(_strings(hp.load_bundle()))
    for marker in clean.VENDOR_MARKERS + ("# Reference: h3-",):
        assert marker not in text, marker


def test_no_shipped_file_carries_fingerprinted_guide_text():
    size, hashes = prints.load_fixture()
    assert size == 12 and len(hashes) > 1000
    assert prints.check(list(prints.shipped_files())) == []


def test_fingerprints_catch_a_pasted_vendor_passage():
    # Self-check of the detector on a stand-in: fingerprints built from a text
    # flag a verbatim copy of it and ignore a rewording of the same facts.
    source = ("The quick brown fox jumps over the lazy dog while the camera tracks it slowly "
              "across the meadow and the evening light fades behind the distant hills")
    fixture = (12, set(prints.windows(source)))
    assert prints.hits_in("intro " + source + " outro", fixture) > 0
    assert prints.hits_in("A fox leaps a sleeping dog; the camera follows across the field at dusk.", fixture) == 0


@pytest.mark.parametrize("mode", sorted(NOTES))
def test_each_mode_loads_exactly_its_notes(mode):
    system = hp.load_bundle()["modes"][mode]["system"]
    loaded = [line.split("dasiwa/", 1)[1] for line in system.splitlines() if line.startswith("# Reference: dasiwa/")]
    assert loaded == NOTES[mode]
    for name in loaded:
        assert (ROOT / "data" / "h3_syntax_notes" / name).read_text(encoding="utf-8").strip() in system


@pytest.mark.parametrize("mode", sorted(NOTES))
def test_core_syntax_contract_survives(mode):
    system = hp.load_bundle()["modes"][mode]["system"]
    for rule in ("`[Shot 1]` never carries a time", "At 00:07.250", "<d>[French]", "(S1,S2)", "<scenetrans>", "<cutoff>",
                 "says in an off-screen voiceover", "with small amplitude", "at slow speed", "tracking shot",
                 "`overall_soundscape`", "`non_diegetic_music`", "Write `N/A` when the clip has no score",
                 "only when the person asked for complete silence", "in double quotes exactly as written",
                 "The H3 syntax notes above are the authority"):
        assert rule in system, rule


@pytest.mark.parametrize("mode", ["I2VA", "FL2VA", "L2VA"])
def test_frame_modes_leave_the_alignment_line_to_the_director(mode):
    system = hp.load_bundle()["modes"][mode]["system"]
    assert "Leave the picture-timing line to the Director" in system
    assert "a copy written by you would state the instruction twice" in system


@pytest.mark.parametrize("mode", ["REF2VA", "REF2VA easy"])
def test_full_reference_contract_survives(mode):
    system = hp.load_bundle()["modes"][mode]["system"]
    for term in ("subject_definitions", "summary", "retention_analysis", "detailed_description",
                 "fully_preserved", "partially_preserved", "attribute_transfer", "weak_reference",
                 "fully_copy", "partially_copy", "`reference`",
                 "keyframe completion", "reference generation", "video editing", "video continuation",
                 "audio reuse", "audio reference", "The target video is an edited version of <Video 1>.",
                 "350–500 English words", "**ahead of** `[Shot 1]`", "Video and audio labels are counted separately"):
        assert term in system, term


@pytest.mark.parametrize("mode", sorted(NOTES))
def test_the_frame_stays_out_of_the_prompt(mode):
    # H3 takes aspect ratio and resolution from the Director's canvas (0.5.91).
    system = hp.load_bundle()["modes"][mode]["system"]
    assert "16:9" not in system
    assert "Names the duration, aspect ratio" not in system
    assert "never write an aspect ratio, resolution or format word into the prompt" in system
    assert "a landscape frame" in hp.output_canvas_context({"width": 1280, "height": 720})
    assert "1280" not in hp.output_canvas_context({"width": 1280, "height": 720})


def test_notes_say_they_are_dasiwa_authored():
    for path in sorted((ROOT / "data" / "h3_syntax_notes").glob("*.md")):
        head = path.read_text(encoding="utf-8").split("\n", 4)[:4]
        assert "(DaSiWa)" in head[0], path.name
        assert any("DaSiWa-authored" in line and "no MiniMax documentation text" in line for line in head), path.name
