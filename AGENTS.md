# Nodepack development rules

## DEAS compatibility gate

Check every nodepack change against DEAS before calling it complete or publishing it. This nodepack is also consumed by DEAS; preserve standalone ComfyUI behavior as well.

- Inspect the affected node IDs, inputs, outputs, routes and helpers in the nodepack, then search the DEAS checkout for their consumers or copied logic. Use the sibling `DEAS` repository when available.
- For affected DEAS integrations, trace the actual emitted graph or request and run the focused nodepack regression tests plus the relevant DEAS compiler/consumer tests. For Core/model-management changes, also check the actual DEAS-owned ComfyUI source and exercise the regression against that Core when available.
- Preserve saved-workflow and API compatibility. Do not add DEAS-specific behavior to standalone execution or duplicate a shared nodepack fix in DEAS unnecessarily.
- If DEAS has no affected consumer, record that finding. If its checkout, runtime or hardware is unavailable, name the missing verification explicitly; do not claim cross-project acceptance from nodepack-only tests.
- Report source/test verification separately from real model inference and installed-runtime verification. A published nodepack fix is not an updated DEAS installation; users receive it through Backend → Upgrade → ComfyUI and node packs, followed by a backend restart.
- Do not silently patch installed nodepacks, restart services or include unrelated DEAS working-tree changes. Cross-repository edits and publication must remain within the user's authorized scope.

## Python-version portability gate (issue #106)

One failed top-level import kills the whole pack, and CI's main suite runs on a single Python. Every change to a `.py` file must keep the pack importable on **every supported Python (3.10–3.14)**:

- Run `python .github/scripts/check_python_portability.py --min 3.10 --exclude .github .` before committing (it is also the CI `python-compat` matrix job and `.github/scripts/test_python_portability.py`). It must report 0 findings.
- Non-ASCII text in source (docstrings, labels, log messages): write the literal character or a single code-point escape (`\U0001faa6`). Never a UTF-16 surrogate pair (`\ud83e\udee6`) — 3.10–3.12 compile it, 3.13+ refuse with *surrogates not allowed*.
- No 3.11+ grammar or stdlib at import time (`tomllib`, `except*`, PEP 695 `type`), and no modules removed in 3.12/3.13 (`imp`, `distutils`, `cgi`, `imghdr`, …) unless guarded by `try/except ImportError`.
- When the supported range changes (new CPython release, new floor), update the CI matrix, `DEFAULT_MIN`/`VERSION_BOUND_MODULES` in the gate, and this section together.
