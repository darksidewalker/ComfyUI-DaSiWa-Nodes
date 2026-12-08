"""Regression gate for issue #106: the pack must import on every supported Python.

0.5.73 shipped a docstring with a UTF-16 surrogate-pair escape (``\\ud83e\\udee6``). Python
3.10-3.12 compile it; 3.13+ fail with *UnicodeEncodeError: surrogates not allowed*, and that
one module took the whole pack down (IMPORT FAILED). CI ran only 3.12, so nothing noticed.

``check_python_portability`` finds that class of bug with ANY interpreter (it inspects the
parsed literals instead of relying on the running compiler), and the CI ``python-compat``
job also runs it on 3.10-3.14.
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(os.path.dirname(HERE))

_spec = importlib.util.spec_from_file_location(
    "check_python_portability", os.path.join(HERE, "check_python_portability.py"))
gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gate)


def test_pack_runtime_sources_are_portable():
    # Everything a ComfyUI install can import: nodes/, helpers, __init__.py, tests/.
    count, findings = gate.check_tree([PACK], gate.DEFAULT_MIN, exclude=[os.path.join(PACK, ".github")])
    assert count > 50, "gate scanned suspiciously few files: %d" % count
    assert findings == []


def test_ci_tooling_is_portable_on_its_runner():
    # .github/scripts runs only on CI (Python 3.12, e.g. tomllib is fine there).
    _count, findings = gate.check_tree([HERE], (3, 12))
    assert findings == []


def test_issue_106_surrogate_docstring_is_refused_on_any_interpreter():
    src = b'"""Article *"R.I.P. SeedVR2 \\ud83e\\udee6 LC Relay VSR"*."""\n'
    findings = gate.check_source("relay_vsr_memory_saver.py", src)
    assert any("lone surrogate" in f and "U+D83E" in f for f in findings), findings


def test_surrogate_in_plain_string_is_refused_too():
    findings = gate.check_source("x.py", b'LABEL = "grave \\udc00"\n')
    assert any("lone surrogate" in f for f in findings), findings


def test_astral_escape_and_literal_emoji_are_accepted():
    src = '"""SeedVR2 \\U0001faa6 and \U0001FAA6 literal."""\nX = "\\u2014"\n'.encode("utf-8")
    assert gate.check_source("ok.py", src) == []


def test_raw_string_surrogate_pattern_is_accepted():
    # A raw regex pattern is text, not a surrogate code point.
    assert gate.check_source("re.py", b'PAT = r"[\\ud800-\\udfff]"\n') == []


def test_unguarded_version_bound_imports_are_refused():
    findings = gate.check_source("a.py", b"import tomllib\n")
    assert any("tomllib" in f and "3.11+" in f for f in findings), findings
    findings = gate.check_source("b.py", b"from distutils.version import LooseVersion\n")
    assert any("distutils" in f and "removed" in f for f in findings), findings
    findings = gate.check_source("c.py", b"import imghdr\n")
    assert any("imghdr" in f for f in findings), findings


def test_guarded_version_bound_import_is_accepted():
    src = b"try:\n    import tomllib\nexcept ModuleNotFoundError:\n    tomllib = None\n"
    assert gate.check_source("g.py", src) == []


def test_newer_grammar_is_refused_for_minimum_version():
    # PEP 695 (3.12) syntax must not reach a pack that supports 3.10.
    findings = gate.check_source("t.py", b"type Alias = int\n")
    assert any("grammar" in f for f in findings), findings


def test_non_utf8_source_is_refused():
    findings = gate.check_source("latin.py", b"# caf\xe9\n")
    assert any("UTF-8" in f for f in findings), findings


def test_gate_runs_on_this_interpreter():
    assert sys.version_info[:2] >= gate.DEFAULT_MIN
