"""REF2VA RefMod roles and Cast cards (no model/service required)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nodes import h3_forge as forge


class Model:
    base = "http://remote.example"
    def __init__(self, raw, sees=True):
        self.raw, self.sees, self.calls, self.unloads = raw, sees, [], []
    def models(self):
        return [{"id": "openai:test"}]
    def can_see(self, name):
        return self.sees
    def unload(self, name):
        self.unloads.append(name)
        return True
    def chat(self, *args):
        self.calls.append(args)
        return self.raw, {}


@pytest.fixture
def draft_context(tmp_path, monkeypatch):
    from PIL import Image
    from nodes.h3_continuity import media
    inputs, tail = tmp_path / "inputs", tmp_path / "tail"
    inputs.mkdir(); tail.mkdir()
    for directory, name in ((inputs, "ref.png"), (tail, "old.jpg"), (tail, "new.jpg")):
        Image.new("RGB", (8, 8), "red").save(directory / name)
    monkeypatch.setattr(media, "ensure_tail_thumbnails", lambda *a: ["old.jpg", "new.jpg"])
    monkeypatch.setattr(forge, "_image_b64", lambda p: Path(p).name)
    refs = [{"kind": "image", "role": "pose", "path": "ref.png", "instructions": "Only arms"}]
    return inputs, tail, refs


def structured_raw(definitions="<Subject 7>: dancer from <Picture 1>"):
    bodies = [definitions, "Continue dancing", "Preserve stance", "[Shot 1] dancer steps forward", "Footsteps", "N/A"]
    return "\n".join(f"===SEGMENT: {label} ===\n{body}" for (label, _), body in zip(forge._REF_FIELDS, bodies))


def _video_line(lines):
    return next(line for line in lines if "<Video 1>" in line)


def test_saved_video_motion_role():
    refs = [{"kind": "video", "role": "motion", "stream": "video", "saved_reference": True}]
    lines, _ = forge.format_references(refs, "REF2VA")
    line = _video_line(lines)
    assert "motion" in line
    assert "pacing, cuts, camera" in line
    assert "identity" not in line


def test_saved_video_subject_role_who():
    refs = [{"kind": "video", "role": "subject", "stream": "video", "saved_reference": True, "who": [1]}]
    lines, _ = forge.format_references(refs, "REF2VA")
    line = _video_line(lines)
    assert "identity" in line
    assert "no motion, camera, pacing or cuts" in line
    assert "<Video 1>" in line
    assert 'shows "Subject 1" of the idea' in line
    assert "gives structure only" not in line


def test_identity_video_same_subject_as_character_1_picture():
    refs = [
        {"kind": "video", "role": "subject", "stream": "video", "saved_reference": True, "who": [1]},
        {"kind": "image", "role": "subject", "easy_role": "character-1", "path": "ref.png"},
    ]
    lines, _ = forge.format_references(refs, "REF2VA")
    line = _video_line(lines)
    assert "the same one as <Picture 1>" in line
    assert "ONE <Subject N>" in line


def test_identity_video_same_subject_as_character_2_picture_not_same():
    refs = [
        {"kind": "video", "role": "subject", "stream": "video", "saved_reference": True, "who": [1]},
        {"kind": "image", "role": "subject", "easy_role": "character-2", "path": "ref.png"},
    ]
    lines, _ = forge.format_references(refs, "REF2VA")
    line = _video_line(lines)
    assert "the same one" not in line


def test_identity_video_without_who():
    refs = [{"kind": "video", "role": "subject", "stream": "video", "saved_reference": True}]
    lines, _ = forge.format_references(refs, "REF2VA")
    line = _video_line(lines)
    assert "identity" in line
    assert "of the idea" not in line


def test_normal_ref2va_cast_card_with_picture_and_saved_video(draft_context, monkeypatch):
    inputs, _, _ = draft_context
    refs = [
        {"kind": "image", "role": "subject", "easy_role": "character-1", "path": "ref.png"},
        {"kind": "video", "role": "subject", "stream": "video", "saved_reference": True},
    ]
    model = Model(structured_raw())
    monkeypatch.setattr(forge, "backends", lambda settings: {"openai": model})
    result = forge.generate(
        {"model": "openai:test", "mode": "REF2VA", "brief": "Dance", "duration": 5,
         "references": refs, "cast": {"1": "short green hair"}, "easy": True},
        str(inputs))
    user = model.calls[0][2]
    assert any("short green hair" in line and "<Picture 1>" in line for line in user.splitlines())
    assert result["cards_used"] == ["1"]


def test_continuity_cast_cards_only_for_shown_subjects(draft_context, monkeypatch):
    inputs, tail, _ = draft_context
    refs = [{"kind": "image", "role": "subject", "easy_role": "character-1", "path": "ref.png"}]
    model = Model("Continue.")
    monkeypatch.setattr(forge, "backends", lambda settings: {"openai": model})
    forge.generate_continuity_draft(
        {}, "", str(tail), "openai:test", {}, input_directory=str(inputs), references=refs,
        options={"mode": "REF2VA", "cast": {"1": "short green hair", "2": "ghost text"}})
    user = model.calls[0][2]
    assert "short green hair" in user
    assert "Cards describe looks only" in user
    assert "ghost text" not in user


def test_continuity_cast_without_references_shows_no_cards(draft_context, monkeypatch):
    _, tail, _ = draft_context
    model = Model("Continue.")
    monkeypatch.setattr(forge, "backends", lambda settings: {"openai": model})
    forge.generate_continuity_draft(
        {}, "", str(tail), "openai:test", {}, references=None,
        options={"mode": "REF2VA", "cast": {"1": "short green hair"}})
    assert "short green hair" not in model.calls[0][2]


def test_continuity_cast_non_text_value_is_bad_cast(draft_context, monkeypatch):
    _, tail, _ = draft_context
    refs = [{"kind": "image", "role": "subject", "easy_role": "character-1", "path": "ref.png"}]
    model = Model("Continue.")
    monkeypatch.setattr(forge, "backends", lambda settings: {"openai": model})
    with pytest.raises(forge.ForgeError) as exc:
        forge.generate_continuity_draft(
            {}, "", str(tail), "openai:test", {}, references=refs,
            options={"mode": "REF2VA", "cast": {"1": 5}})
    assert exc.value.code == "bad_cast"
