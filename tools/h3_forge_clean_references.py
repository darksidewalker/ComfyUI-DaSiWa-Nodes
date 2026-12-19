"""Keep data/h3_forge.json free of MiniMax-licensed documentation text.

PromptForge's H3 export embeds reference files sliced from MiniMax's official
prompt-writing guides. Those guides are MiniMax H3 "Documentation" under the
MiniMax H3 Community License (territorial limits, NOTICE and licence-copy duties),
so this node pack never ships them. This tool replaces every `# Reference: ...`
block of every Forge mode with the DaSiWa-authored syntax notes in
data/h3_syntax_notes/ and rewrites the house text that pointed at the vendor
files. It is idempotent: run it after every PromptForge re-export.

    python tools/h3_forge_clean_references.py          # rewrite data/h3_forge.json
    python tools/h3_forge_clean_references.py --check  # exit 1 if it would change

.github/scripts/test_h3_forge_licence.py (CI) runs the --check path.
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "data" / "h3_forge.json"
NOTES = ROOT / "data" / "h3_syntax_notes"

# Reference block name (PromptForge's vendor slice or our own) -> note file.
SOURCES = {
    "h3-core.md": "core.md",
    "h3-base-modes.md": "base-modes.md",
    "h3-i2va.md": "i2va.md",
    "h3-fl2va.md": "fl2va.md",
    "h3-l2va.md": "l2va.md",
    "h3-ref2va.md": "ref2va.md",
}
SOURCES.update({f"dasiwa/{n}": n for n in set(SOURCES.values())})

BLOCK = re.compile(r"# Reference: (\S+)\n(.*?)(?=\n+# Reference: |\n+---\n|\Z)", re.S)

BEFORE = re.compile(r"## Before you rely on this file\n\n.*?(?=\n\nThis file is in two parts)", re.S)
BEFORE_TEXT = """## Before you rely on this file

The H3 syntax notes above are the authority on field names and syntax:

- the core notes — shots, cut times, camera, voices, on-screen text and the
  two audio fields. Loaded in every mode.
- the base-mode notes and the note for your frame mode — T2VA / I2VA /
  FL2VA / L2VA
- the full-reference notes — REF2VA

Only the notes your mode uses are loaded, so the notes in front of you are
the ones that apply. They are DaSiWa's own description of the syntax H3 and
the Director expect, not a copy of any vendor guide.

**Where those notes and this file disagree, the notes win.** This file gives
you the house style, the segment contract, and the judgement calls."""

# House-text pointers at the vendor files, renamed to the notes that replace them.
WORDING = [
    (re.compile(r"core guide's vocabulary"), "core notes' vocabulary"),
    (re.compile(r"marked as the core guide(\s+)specifies"), r"marked as the core notes\1specify"),
    (re.compile(r"your mode's guide puts(\s+)it"), r"your mode's notes put\1it"),
    (re.compile(r"the base guide calls"), "the base-mode notes call"),
    (re.compile(r"the base guide's"), "the base-mode notes'"),
    (re.compile(r"of the base guide\b"), "of the base-mode notes"),
    (re.compile(r"(from|of) the reference guide\b"), r"\1 the full-reference notes"),
]

# The frame belongs to the job, not the prompt (owner decision 19 Dec 2026): H3
# takes the aspect ratio and resolution from the Director's canvas, and a writer
# that saw "16:9" in the rules or examples wrote it into 9 of 20 prompts.
FRAME = [
    ("The Director output canvas supplied in the request is authoritative. Use only its stated aspect ratio; "
     "never copy a ratio from an example or reference image. If the canvas is unknown, omit aspect ratio and "
     "resolution even from Summary.",
     "The Director output canvas in the request sets the frame: compose every shot for it, but never write an "
     "aspect ratio, resolution or format word into the prompt (not in Summary, not in the style sentence), and "
     "never take a ratio from an example or reference image. If the canvas is unknown, omit aspect ratio and "
     "resolution as well."),
    ("Names the duration, aspect ratio, which subjects appear, and the\nshot progression at a high level.",
     "Names which subjects appear and the shot progression at a high\nlevel — never the aspect ratio or resolution, which the job sets."),
    ("15 seconds, 16:9, T2VA.", "15 seconds, T2VA."),
    ("15 seconds, 16:9, with two references", "15 seconds, with two references"),
    ("Generate a fifteen-second 16:9 animated sequence", "Generate a fifteen-second animated sequence"),
    ("A clean 2D animated science fiction style in 16:9, crisp", "A clean 2D animated science fiction style, crisp"),
    ("10 seconds, 16:9\".", "10 seconds\"."),
    ("Keeps the look of the reference pictures, 16:9, cool", "Keeps the look of the reference pictures, cool"),
]

# Text that only a vendor slice carries; any hit after cleaning is an error.
VENDOR_MARKERS = (
    "Verbatim from h3-",
    "-official.md",
    "sliced verbatim",
    "MiniMax's own documents",
    "official MiniMax prompt-writing guides",
)


def note(name):
    text = (NOTES / name).read_text(encoding="utf-8").strip()
    if "\n---\n" in text or "# Reference: " in text:
        raise SystemExit(f"{name}: a note may not contain a '---' rule or a '# Reference:' line")
    return text


def clean_system(system):
    def block(m):
        source = SOURCES.get(m.group(1))
        if source is None:
            raise SystemExit(f"Unknown H3 reference block {m.group(1)!r}: add a DaSiWa note for it first")
        return f"# Reference: dasiwa/{source}\n\n{note(source)}"

    system = BLOCK.sub(block, system)
    system, n = BEFORE.subn(BEFORE_TEXT, system)
    if n != 1:
        raise SystemExit("The 'Before you rely on this file' section changed shape upstream; update this tool")
    for pattern, repl in WORDING:
        system = pattern.sub(repl, system)
    for old, new in FRAME:
        system = system.replace(old, new)
    if "16:9" in system:
        raise SystemExit("An aspect ratio is still written into the H3 writer's text; extend FRAME")
    hits = [m for m in VENDOR_MARKERS if m in system]
    if hits:
        raise SystemExit(f"Vendor text remains after cleaning: {hits}")
    return system


def cleaned(bundle):
    out = json.loads(json.dumps(bundle))
    for spec in out["modes"].values():
        spec["system"] = clean_system(spec["system"])
    return out


def render(bundle):
    return json.dumps(bundle, indent=2, ensure_ascii=False) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="exit 1 instead of writing when the bundle is not clean")
    args = parser.parse_args(argv)
    raw = BUNDLE.read_text(encoding="utf-8")
    text = render(cleaned(json.loads(raw)))
    if text == raw:
        print("data/h3_forge.json is clean")
        return 0
    if args.check:
        print("data/h3_forge.json carries vendor reference text; run tools/h3_forge_clean_references.py")
        return 1
    BUNDLE.write_text(text, encoding="utf-8")
    print("data/h3_forge.json rewritten with the DaSiWa H3 syntax notes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
