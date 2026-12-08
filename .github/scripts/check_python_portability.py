#!/usr/bin/env python3
"""Python-version portability gate for every .py file in the pack.

One failed top-level import kills the whole pack, so a source file that only compiles on
the interpreter CI happens to run is a release blocker. This gate checks what a single
interpreter cannot see on its own (issue #106: a docstring with a UTF-16 surrogate-pair
escape compiled on 3.12 and failed on 3.13+ with "surrogates not allowed"):

1. the file is strict UTF-8;
2. it parses with the *minimum* supported grammar (``ast.parse(feature_version=...)``);
3. no string literal holds a lone surrogate (U+D800-U+DFFF) — write ``\\U0001faa6`` or the
   literal character, never ``\\ud83e\\udee6``;
4. no unguarded import of a stdlib module that is missing on a supported version (added
   after the minimum, e.g. ``tomllib``; or removed, e.g. ``imp``/``distutils``/``cgi``).
   Imports inside a ``try`` that handles ImportError/ModuleNotFoundError are allowed;
5. it compiles with the running interpreter (CI runs this across the supported matrix).

Usage: python check_python_portability.py [--min 3.10] [--exclude DIR] [ROOT ...]  (exit 1 on findings)
Stdlib only; must itself run on the minimum version.
"""
from __future__ import annotations

import argparse
import ast
import os
import sys
import warnings

DEFAULT_MIN = (3, 10)

# Stdlib modules absent on some supported interpreter: name -> (first version, removed in).
VERSION_BOUND_MODULES = {
    "tomllib": ((3, 11), None),
    "imp": (None, (3, 12)),
    "distutils": (None, (3, 12)),
    "asynchat": (None, (3, 12)),
    "asyncore": (None, (3, 12)),
    "smtpd": (None, (3, 12)),
    **{name: (None, (3, 13)) for name in (
        "aifc", "audioop", "cgi", "cgitb", "chunk", "crypt", "imghdr", "mailcap", "msilib",
        "nis", "nntplib", "ossaudiodev", "pipes", "sndhdr", "spwd", "sunau", "telnetlib",
        "uu", "xdrlib", "lib2to3",
    )},
}

SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", ".tox", "build", "dist",
             ".target", "target"}


def iter_python_files(roots, exclude=()):
    excluded = {os.path.normpath(os.path.abspath(e)) for e in exclude}
    for root in roots:
        if os.path.isfile(root):
            if root.endswith(".py"):
                yield root
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(
                d for d in dirnames
                if d not in SKIP_DIRS
                and os.path.normpath(os.path.abspath(os.path.join(dirpath, d))) not in excluded)
            for name in sorted(filenames):
                if name.endswith(".py"):
                    yield os.path.join(dirpath, name)


def _handles_import_error(handler: ast.ExceptHandler) -> bool:
    if handler.type is None:
        return True
    names = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
    return any(isinstance(n, ast.Name) and n.id in {"ImportError", "ModuleNotFoundError", "Exception",
                                                    "BaseException"} for n in names)


def _guarded_import_nodes(tree: ast.AST) -> set:
    guarded = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Try) and any(_handles_import_error(h) for h in node.handlers):
            for stmt in node.body:
                for sub in ast.walk(stmt):
                    if isinstance(sub, (ast.Import, ast.ImportFrom)):
                        guarded.add(id(sub))
    return guarded


def _surrogate_positions(text: str):
    return [i for i, ch in enumerate(text) if 0xD800 <= ord(ch) <= 0xDFFF]


def _fmt(v):
    return "%d.%d" % v


def check_source(path: str, data: bytes, minimum=DEFAULT_MIN):
    """Return a list of human-readable findings for one file (empty = portable)."""
    try:
        source = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        return ["%s: not valid UTF-8 (%s)" % (path, exc)]

    findings = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # invalid-escape SyntaxWarnings are not our concern here
        try:
            tree = ast.parse(source, filename=path, feature_version=minimum)
        except SyntaxError as exc:
            return ["%s:%s: does not parse with Python %s grammar: %s"
                    % (path, exc.lineno, _fmt(minimum), exc.msg)]

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            bad = _surrogate_positions(node.value)
            if bad:
                cps = ", ".join("U+%04X" % ord(node.value[i]) for i in bad[:4])
                findings.append(
                    "%s:%s: string literal contains lone surrogate(s) %s — Python 3.13+ refuses to "
                    "compile such docstrings ('surrogates not allowed'); use a \\U0001xxxx escape "
                    "or the literal character" % (path, node.lineno, cps))

    guarded = _guarded_import_nodes(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            mods = [node.module]
        else:
            continue
        if id(node) in guarded:
            continue
        for mod in mods:
            top = mod.split(".")[0]
            bound = VERSION_BOUND_MODULES.get(top)
            if not bound:
                continue
            added, removed = bound
            if added and added > minimum:
                findings.append("%s:%s: unguarded 'import %s' — only exists on Python %s+, the "
                                "pack supports %s+; wrap it in try/except ImportError"
                                % (path, node.lineno, top, _fmt(added), _fmt(minimum)))
            if removed:
                findings.append("%s:%s: unguarded 'import %s' — removed in Python %s; wrap it in "
                                "try/except ImportError or drop it" % (path, node.lineno, top,
                                                                      _fmt(removed)))

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            compile(source, path, "exec", dont_inherit=True)
    except (SyntaxError, ValueError, UnicodeError) as exc:
        findings.append("%s: does not compile on Python %s: %s: %s"
                        % (path, _fmt(sys.version_info[:2]), type(exc).__name__, exc))
    return findings


def check_tree(roots, minimum=DEFAULT_MIN, exclude=()):
    findings = []
    count = 0
    for path in iter_python_files(roots, exclude):
        count += 1
        with open(path, "rb") as fh:
            findings.extend(check_source(path, fh.read(), minimum))
    return count, findings


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--min", default="%d.%d" % DEFAULT_MIN, help="minimum supported Python")
    parser.add_argument("--exclude", action="append", default=[],
                        help="directory to skip (repeatable), e.g. CI-only tooling")
    parser.add_argument("roots", nargs="*", default=["."])
    args = parser.parse_args(argv)
    minimum = tuple(int(p) for p in args.min.split("."))[:2]
    count, findings = check_tree(args.roots, minimum, args.exclude)
    for line in findings:
        print(line)
    print("python-portability: %d file(s), %d finding(s), min %s, compiled with %s"
          % (count, len(findings), _fmt(minimum), _fmt(sys.version_info[:2])))
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
