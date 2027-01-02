#!/usr/bin/env python3
"""Move saved graphs to the MiniMaxH3 Director's new node id (0.6.0, issue #115).

    python tools/migrate_h3_director_id.py FILE_OR_FOLDER ...            # report only
    python tools/migrate_h3_director_id.py --write FILE_OR_FOLDER ...    # change the files

"MiniMaxH3Director" became "DaSiWaMiniMaxH3Director", because another node pack
registers the old id as well. The browser does this by itself when it opens a
workflow. Graphs sent straight to /prompt never pass the browser: run this on them.

Reads workflow and API-format JSON, also when one is embedded in other JSON.
Only nodes with this pack's own inputs and outputs change; the other pack's
Director is left alone and counted. --write keeps a copy as FILE.json.bak.
Exit code: 0 done or nothing to do, 1 files still need --write, 2 a file failed.
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

OLD_ID = "MiniMaxH3Director"
NEW_ID = "DaSiWaMiniMaxH3Director"
# Keep these rules equal to js/minimax_h3_director_migration.js.
GUIDE_TYPE = "MINIMAX_H3_DIRECTOR_GUIDE"
REQUIRED_INPUTS = {"mode", "prompt", "duration", "timeline_data"}
FOREIGN_INPUTS = {"task_type", "global_prompt", "total_frames"}


def _names(sockets, key):
    return {s.get(key) for s in sockets if isinstance(s, dict)} if isinstance(sockets, list) else set()


def is_our_workflow_node(node):
    return GUIDE_TYPE in _names(node.get("outputs"), "type") and not FOREIGN_INPUTS & _names(node.get("inputs"), "name")


def is_our_api_node(node):
    inputs = node.get("inputs")
    return isinstance(inputs, dict) and REQUIRED_INPUTS <= inputs.keys() and not FOREIGN_INPUTS & inputs.keys()


def migrate(data):
    """Change `data` in place; return (migrated, left alone)."""
    migrated = skipped = 0
    pending = [data]
    while pending:
        value = pending.pop()
        if isinstance(value, list):
            pending.extend(value)
            continue
        if not isinstance(value, dict):
            continue
        pending.extend(value.values())
        if value.get("class_type") == OLD_ID:
            key, ours = "class_type", is_our_api_node(value)
        elif value.get("type") == OLD_ID and ("outputs" in value or "widgets_values" in value):
            key, ours = "type", is_our_workflow_node(value)
        else:
            continue
        if not ours:
            skipped += 1
            continue
        value[key] = NEW_ID
        properties = value.get("properties")
        if isinstance(properties, dict) and properties.get("Node name for S&R") == OLD_ID:
            properties["Node name for S&R"] = NEW_ID
        migrated += 1
    return migrated, skipped


def json_files(paths):
    for path in paths:
        if path.is_dir():
            yield from sorted(p for p in path.rglob("*.json") if p.is_file())
        else:
            yield path


def write(path, data, text):
    backup = path.with_name(path.name + ".bak")
    if backup.exists():
        raise OSError(f"{backup.name} already exists; move it away first")
    shutil.copy2(path, backup)
    # Keep the file's layout: one line stays one line.
    indent = 2 if "\n" in text.strip() else None
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=indent) + ("\n" if text.endswith("\n") else ""), encoding="utf-8")
    shutil.copymode(path, temporary)
    os.replace(temporary, path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", type=Path, help="JSON files, or folders to search for them")
    parser.add_argument("--write", action="store_true", help="change the files (default: report only)")
    args = parser.parse_args(argv)
    found = failed = 0
    for path in json_files(args.paths):
        try:
            text = path.read_text(encoding="utf-8-sig")
            if OLD_ID not in text:
                continue
            data = json.loads(text)
            migrated, skipped = migrate(data)
            if migrated and args.write:
                write(path, data, text)
        except (OSError, ValueError, RecursionError) as error:
            print(f"FAILED   {path}: {error}", file=sys.stderr)
            failed += 1
            continue
        if migrated:
            found += 1
            print(f"{'migrated' if args.write else 'would migrate'}  {path}: {migrated} node(s)")
        if skipped:
            print(f"left alone  {path}: {skipped} node(s) without this pack's schema")
    print(f"{found} file(s) {'migrated' if args.write else 'to migrate'}, {failed} failed")
    if found and not args.write:
        print("Run again with --write to change them.")
    return 2 if failed else int(bool(found and not args.write))


if __name__ == "__main__":
    raise SystemExit(main())
