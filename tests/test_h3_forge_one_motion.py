"""One motion (PromptForge, 7 Dec 2026): a clip lends one movement to a
subject, not its structure. The writer line names the movement as its own
subject, credits who performs it, and retention uses attribute_transfer."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nodes import h3_forge as forge
from nodes.llm_backends import ForgeError


def test_one_motion_line_names_the_movement_and_performer():
    refs = [{"kind": "video", "role": "one_motion", "stream": "video", "who": [2], "keep": "the spin at the start", "duration_seconds": 4.0}]
    lines, _ = forge.format_references(refs, "REF2VA")
    assert len(lines) == 1
    assert lines[0].startswith("- <Video 1>")
    assert "one motion" in lines[0]
    assert "<Subject N> is the motion of" in lines[0]
    assert "attribute_transfer" in lines[0]
    assert "no standalone <Video 1> line" in lines[0]
    assert "performed by: Subject 2" in lines[0]
    assert "keep: the spin at the start" in lines[0]


def test_one_motion_multiple_performers_deduplicated():
    refs = [{"kind": "video", "role": "one_motion", "stream": "both", "who": [3, 1, 3]}]
    lines, _ = forge.format_references(refs, "REF2VA")
    assert "performed by: Subject 3, Subject 1" in lines[0]
    # Paired audio line carries no performer credit.
    assert "performed by" not in lines[1]


def test_one_motion_without_who_omits_performer():
    lines, _ = forge.format_references([{"kind": "video", "role": "one_motion", "stream": "video"}], "REF2VA")
    assert "performed by: Subject" not in lines[0]
    assert "one motion" in lines[0]


def test_motion_role_unchanged():
    lines, _ = forge.format_references([{"kind": "video", "role": "motion", "stream": "video", "who": [1]}], "REF2VA")
    assert "motion — <Video 1> gives structure only: pacing, cuts, camera" in lines[0]
    assert "performed by" not in lines[0]
    assert "attribute_transfer" not in lines[0]


def test_one_motion_in_a_frame_mode_falls_back_to_motion():
    lines, _ = forge.format_references([{"kind": "video", "role": "one_motion", "stream": "video", "who": [1]}], "I2VA")
    assert "motion — <Video 1> gives structure only" in lines[0]
    assert "attribute_transfer" not in lines[0]
    assert "performed by" not in lines[0]


@pytest.mark.parametrize("who", [[0], [33], ["1"], [1.5], [True], "1", [1] * 33])
def test_validate_references_rejects_bad_who(who):
    with pytest.raises(ForgeError) as exc:
        forge.validate_references([{"kind": "video", "role": "one_motion", "who": who}])
    assert exc.value.code == "bad_references"


def test_validate_references_accepts_valid_who():
    refs = [{"kind": "video", "role": "one_motion", "who": [1, 32]}]
    assert forge.validate_references(refs) == refs
