"""Route registration must survive imports without a running PromptServer.

The pack is imported standalone by test harnesses and tools (no ComfyUI
server bootstrap). Top-level ``@PromptServer.instance.routes.get(...)``
raised ``AttributeError: type object 'PromptServer' has no attribute
'instance'`` at import time and killed the whole pack — first in
``about.py`` (tomllib era), then again in ``nodes_advanced_lora_loader.py``
(0.5.73 report). All route modules now register through ``nodes/_routes.py``:
the decorator attaches to the live server when one exists and is a no-op
otherwise, so module import never depends on server timing.
"""
import importlib.util
import sys
import types
from pathlib import Path

NODES_DIR = Path(__file__).resolve().parents[1] / "nodes"


def _load_routes_module():
    """Load nodes/_routes.py fresh against the stubbed ``server`` module."""
    name = "dasiwa_routes_under_test"
    sys.modules.pop(name, None)
    spec = importlib.util.spec_from_file_location(name, NODES_DIR / "_routes.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(name, None)
    return module


def _stub_server(*, with_instance: bool):
    prompt_server = type("PromptServer", (), {})
    routes = types.SimpleNamespace(get=None, post=None)
    registered = []

    def recorder(method):
        def register(path):
            def deco(fn):
                registered.append((method, path, fn))
                return fn
            return deco
        return register

    routes.get = recorder("get")
    routes.post = recorder("post")
    if with_instance:
        prompt_server.instance = types.SimpleNamespace(routes=routes)
    server = types.ModuleType("server")
    server.PromptServer = prompt_server
    return server, registered


def test_route_get_registers_on_live_instance():
    server, registered = _stub_server(with_instance=True)
    sys.modules["server"] = server
    try:
        routes = _load_routes_module()

        @routes.route_get("/dasiwa/test")
        def handler():
            return "ok"

        assert len(registered) == 1
        method, path, fn = registered[0]
        # Registered behind the foreign-request guard; the module keeps the bare function.
        assert (method, path, fn.__wrapped__) == ("get", "/dasiwa/test", handler)
    finally:
        sys.modules.pop("server", None)


def test_route_post_registers_on_live_instance():
    server, registered = _stub_server(with_instance=True)
    sys.modules["server"] = server
    try:
        routes = _load_routes_module()

        @routes.route_post("/dasiwa/test")
        def handler():
            return "ok"

        assert [(m, p) for m, p, _ in registered] == [("post", "/dasiwa/test")]
    finally:
        sys.modules.pop("server", None)


def test_decorators_are_no_ops_without_instance():
    # No ``instance`` attribute at all — the exact 0.5.73 AttributeError.
    server, registered = _stub_server(with_instance=False)
    sys.modules["server"] = server
    try:
        routes = _load_routes_module()

        @routes.route_get("/dasiwa/test")
        def handler():
            return "ok"

        assert registered == []
        assert handler() == "ok"  # function returned untouched
    finally:
        sys.modules.pop("server", None)


def test_registers_on_the_server_live_at_decoration_time():
    # 0.5.74-0.5.76: _routes bound PromptServer at import, so a route module
    # (re)imported after ``server`` changed registered on the stale server and
    # the route answered 404 (wildcard build/variables CI failures).
    old_server, old_registered = _stub_server(with_instance=True)
    sys.modules["server"] = old_server
    try:
        routes = _load_routes_module()
        new_server, new_registered = _stub_server(with_instance=True)
        sys.modules["server"] = new_server

        @routes.route_post("/dasiwa/test")
        def handler():
            return "ok"

        assert old_registered == []
        assert [(m, p) for m, p, _ in new_registered] == [("post", "/dasiwa/test")]
    finally:
        sys.modules.pop("server", None)


def test_helper_imports_and_no_ops_without_server_module(monkeypatch):
    # No importable ``server`` at all (plain ``python -c "import ..."``).
    monkeypatch.delitem(sys.modules, "server", raising=False)
    monkeypatch.setattr(sys, "path", [p for p in sys.path if not (Path(p) / "server.py").exists()])
    routes = _load_routes_module()

    @routes.route_get("/dasiwa/test")
    def handler():
        return "ok"

    assert handler() == "ok"
    assert "server" not in sys.modules


def test_no_route_module_registers_bare_instance_at_import():
    # Every module that registers routes must go through _routes (or an
    # explicit guard) — a bare module-level ``@PromptServer.instance.routes``
    # decorator is the recurring crash pattern. Guarded (indented, inside
    # ``if PromptServer is not None:``) registrations are fine.
    import ast

    def is_bare(dec):
        # Match the attribute chain PromptServer[.instance].routes.<get|post>
        node = dec
        while isinstance(node, ast.Attribute):
            node = node.value
        return isinstance(node, ast.Name) and node.id == "PromptServer"

    offenders = []
    for path in sorted(NODES_DIR.rglob("*.py")):
        if path.name == "_routes.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
        for node in ast.walk(tree):
            # Only module-level definitions: decorators inside functions or
            # if-blocks are evaluated lazily and guarded by the file itself.
            if isinstance(node, (ast.Module,)):
                body = node.body
            else:
                continue
            for stmt in body:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if any(is_bare(d) for d in stmt.decorator_list):
                        offenders.append(f"{path.relative_to(NODES_DIR.parent)}:{stmt.lineno}")
    assert offenders == [], f"bare PromptServer.instance route decorators: {offenders}"
