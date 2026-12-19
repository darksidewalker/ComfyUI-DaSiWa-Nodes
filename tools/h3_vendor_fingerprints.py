"""One-way fingerprints that keep MiniMax-licensed guide text out of this pack.

The MiniMax H3 prompt-writing guides are MiniMax H3 "Documentation" under the
MiniMax H3 Community License, so the node pack ships none of their text. This
tool stores only truncated SHA-256 hashes of normalised 12-word windows of those
guides (a deterministic half of them); the guide text cannot be recovered from
the fixture. .github/scripts/test_h3_forge_licence.py (CI) checks every shipped text file
against it, so a PromptForge re-export or a pasted paragraph fails the suite.

    # maintainers, with guides they obtained themselves under MiniMax's terms:
    python tools/h3_vendor_fingerprints.py build GUIDE.md [GUIDE.md ...]
    # anyone:
    python tools/h3_vendor_fingerprints.py check [PATH ...]

Short interface strings that the H3 syntax requires (field names, markers such
as `says in an off-screen voiceover`, a camera sentence) are shorter than one
window and never match on their own.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / ".github" / "scripts" / "fixtures" / "h3_vendor_fingerprints.json"
WINDOW = 12
TOKEN = re.compile(r"[a-z0-9_]+")
TEXT_SUFFIXES = {".json", ".md", ".py", ".js", ".mjs", ".cjs", ".txt", ".yaml", ".yml", ".html"}


def tokens(text):
    return TOKEN.findall(text.lower())


def digest(window):
    return hashlib.sha256(" ".join(window).encode("utf-8")).hexdigest()[:16]


def windows(text, size=WINDOW):
    t = tokens(text)
    return (digest(t[i:i + size]) for i in range(len(t) - size + 1))


def build(paths):
    kept = set()
    for path in paths:
        kept.update(h for h in windows(Path(path).read_text(encoding="utf-8")) if int(h[0], 16) < 8)
    return {
        "about": "Truncated SHA-256 of lower-cased [a-z0-9_]+ token windows of the MiniMax H3 video prompt-writing "
                 "guides (base and full-reference). Detection only; contains no guide text.",
        "window": WINDOW,
        "sample": "first hex digit < 8",
        "hashes": sorted(kept),
    }


def load_fixture(path=FIXTURE):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["window"], set(data["hashes"])


def hits_in(text, fixture=None):
    size, hashes = fixture or load_fixture()
    return sum(1 for h in windows(text, size) if h in hashes)


def shipped_files(root=ROOT):
    skip = {".git", "__pycache__", "node_modules", "fixtures", ".venv"}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix in TEXT_SUFFIXES and not (skip & set(path.relative_to(root).parts)):
            yield path


def check(paths):
    fixture = load_fixture()
    found = []
    for path in paths:
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        n = hits_in(text, fixture)
        if n:
            found.append((path, n))
    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="write the fixture from guide files you supply (never commit the guides)")
    b.add_argument("guides", nargs="+")
    c = sub.add_parser("check", help="report files that contain fingerprinted guide text")
    c.add_argument("paths", nargs="*")
    args = parser.parse_args(argv)
    if args.command == "build":
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        FIXTURE.write_text(json.dumps(build(args.guides), indent=1) + "\n", encoding="utf-8")
        print(f"wrote {FIXTURE.relative_to(ROOT)}")
        return 0
    paths = [Path(p) for p in args.paths] or list(shipped_files())
    found = check(paths)
    for path, n in found:
        print(f"{path}: {n} fingerprinted window(s) of MiniMax guide text")
    if not found:
        print(f"clean: {len(paths)} file(s) checked")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
