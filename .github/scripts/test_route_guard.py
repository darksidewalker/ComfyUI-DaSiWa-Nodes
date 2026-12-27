"""Lock the route guard (nodes/_routes.py) and input_file path checks."""
import ast
import asyncio
import importlib.util
import os
import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_routes():
    path = REPO_ROOT / "nodes" / "_routes.py"
    spec = importlib.util.spec_from_file_location("_routes_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def routes():
    return _load_routes()


@pytest.fixture(autouse=True)
def _default_allowed_cors_origin(monkeypatch, routes):
    monkeypatch.setattr(routes, "_allowed_cors_origin", lambda: None)


def _request(headers):
    return types.SimpleNamespace(headers=headers, path="/x")


@pytest.mark.parametrize("headers", [
    {"Host": "127.0.0.1:8188", "Origin": "https://evil.example"},
    {"Host": "127.0.0.1:8188", "Origin": "null"},
    {"Host": "127.0.0.1:8188", "Origin": "http://127.0.0.1:3000"},
    {"Host": "127.0.0.1:8188", "Sec-Fetch-Site": "cross-site"},
    {"Host": "127.0.0.1:8188", "Sec-Fetch-Site": "same-site"},
    {"Host": "comfy.lan:8188", "Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site"},
    {"Host": "127.0.0.1:8188", "Origin": "http://[bad"},
])
def test_foreign_request_true(routes, headers):
    assert routes.foreign_request(_request(headers)) is True


@pytest.mark.parametrize("headers", [
    {},
    {"Host": "127.0.0.1:8188"},
    {"Host": "127.0.0.1:8188", "Origin": "http://127.0.0.1:8188"},
    {"Host": "Comfy.Example", "Origin": "https://comfy.example"},
    {"Host": "comfy.example:443", "Origin": "https://comfy.example"},
    {"Host": "comfy.lan:8188", "Origin": "http://comfy.lan:8188"},
    {"Host": "10.0.0.2:8188", "Origin": "https://comfy.example", "Sec-Fetch-Site": "same-origin"},
    {"Host": "10.0.0.2:8188", "Origin": "http://comfy.example", "X-Forwarded-Host": "comfy.example"},
    {"Host": "127.0.0.1:8188", "Sec-Fetch-Site": "none"},
])
def test_foreign_request_false(routes, headers):
    assert routes.foreign_request(_request(headers)) is False


def test_allowed_cors_origin_specific(routes, monkeypatch):
    monkeypatch.setattr(routes, "_allowed_cors_origin", lambda: "tauri://localhost")
    assert routes.foreign_request(_request(
        {"Host": "127.0.0.1:8188", "Origin": "tauri://localhost"})) is False
    assert routes.foreign_request(_request(
        {"Host": "127.0.0.1:8188", "Origin": "https://evil.example"})) is True


def test_allowed_cors_origin_star(routes, monkeypatch):
    monkeypatch.setattr(routes, "_allowed_cors_origin", lambda: "*")
    assert routes.foreign_request(_request(
        {"Host": "127.0.0.1:8188", "Origin": "https://evil.example"})) is False


def test_guarded_refuses_foreign_and_skips_inner(routes):
    calls = []

    async def inner(request):
        calls.append(request)
        return "inner-result"

    handler = routes.guarded(inner)
    result = asyncio.run(handler(_request(
        {"Host": "127.0.0.1:8188", "Origin": "https://evil.example"})))
    assert result.status == 403
    assert calls == []


def test_guarded_allows_local(routes):
    async def inner(request):
        return "inner-result"

    handler = routes.guarded(inner)
    result = asyncio.run(handler(_request({"Host": "127.0.0.1:8188"})))
    assert result == "inner-result"


class _FakeRoutes:
    def __init__(self):
        self.recorded = []

    def _register(self, method, path):
        def wrap(fn):
            self.recorded.append((method, path, fn))
            return fn
        return wrap

    def get(self, path):
        return self._register("get", path)

    def post(self, path):
        return self._register("post", path)


def test_guarded_routes_get_and_post(routes):
    fake = _FakeRoutes()
    guarded_routes = routes.GuardedRoutes(fake)

    async def get_handler(request):
        return "get-result"

    async def post_handler(request):
        return "post-result"

    assert guarded_routes.get("/test-get")(get_handler) is get_handler
    assert guarded_routes.post("/test-post")(post_handler) is post_handler
    assert [(m, p) for m, p, _ in fake.recorded] == [
        ("get", "/test-get"), ("post", "/test-post")]

    foreign = _request({"Host": "127.0.0.1:8188", "Origin": "https://evil.example"})
    for _, _, registered in fake.recorded:
        assert asyncio.run(registered(foreign)).status == 403
    # Allowed request reaches the inner handler.
    assert asyncio.run(fake.recorded[0][2](_request({"Host": "127.0.0.1:8188"}))) == "get-result"
    assert asyncio.run(fake.recorded[1][2](_request({"Host": "127.0.0.1:8188"}))) == "post-result"


def test_all_pack_routes_are_guarded():
    methods = ("get", "post", "put", "delete", "patch")
    found = 0
    offenders = []
    for path in sorted((REPO_ROOT / "nodes").rglob("*.py")):
        if path.name == "_routes.py":
            continue
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for decorator in node.decorator_list:
                if not isinstance(decorator, ast.Call):
                    continue
                if not isinstance(decorator.func, ast.Attribute):
                    continue
                if decorator.func.attr not in methods:
                    continue
                if not decorator.args:
                    continue
                first = decorator.args[0]
                if not (isinstance(first, ast.Constant) and isinstance(first.value, str)
                        and first.value.startswith("/")):
                    continue
                found += 1
                if not (isinstance(decorator.func.value, ast.Name)
                        and decorator.func.value.id == "routes"):
                    offenders.append(f"{path}:{decorator.lineno}")
                elif "GuardedRoutes(" not in source:
                    offenders.append(f"{path}:{decorator.lineno}")
    assert found >= 15
    assert offenders == []


def test_route_get_and_route_post_register_guarded_handlers(routes, monkeypatch):
    fake = _FakeRoutes()
    monkeypatch.setitem(sys.modules, "server", types.SimpleNamespace(
        PromptServer=types.SimpleNamespace(
            instance=types.SimpleNamespace(routes=fake))))

    async def get_handler(request):
        return "get-result"

    async def post_handler(request):
        return "post-result"

    assert routes.route_get("/test-get")(get_handler) is get_handler
    assert routes.route_post("/test-post")(post_handler) is post_handler
    assert [(m, p) for m, p, _ in fake.recorded] == [
        ("get", "/test-get"), ("post", "/test-post")]

    foreign = _request({"Host": "127.0.0.1:8188", "Origin": "https://evil.example"})
    for _, _, registered in fake.recorded:
        assert asyncio.run(registered(foreign)).status == 403


@pytest.fixture
def input_file(tmp_path):
    input_dir = tmp_path / "input"
    (input_dir / "sub").mkdir(parents=True)
    (input_dir / "whatdreamscost").mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (input_dir / "a.png").write_bytes(b"a")
    (input_dir / "sub" / "b.png").write_bytes(b"b")
    (input_dir / "whatdreamscost" / "c.mp4").write_bytes(b"c")
    (tmp_path / "secret.mp4").write_bytes(b"secret")
    (outside / "d.png").write_bytes(b"d")
    os.symlink(outside, input_dir / "link")

    source = (REPO_ROOT / "nodes" / "ltx_director" / "director.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    func_def = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "input_file")
    namespace = {"os": os, "folder_paths": types.SimpleNamespace(
        get_input_directory=lambda: str(input_dir))}
    exec(compile(ast.Module(body=[func_def], type_ignores=[]), "director.py", "exec"), namespace)
    return namespace["input_file"], tmp_path


def test_input_file_finds(input_file):
    fn, tmp_path = input_file
    input_dir = tmp_path / "input"
    assert fn("a.png") == str(input_dir / "a.png")
    assert fn("sub/b.png") == str(input_dir / "sub" / "b.png")
    assert fn("sub\\b.png") == str(input_dir / "sub" / "b.png")
    assert fn("c.mp4") == str(input_dir / "whatdreamscost" / "c.mp4")
    assert fn("link/d.png") == str(input_dir / "link" / "d.png")


@pytest.mark.parametrize("name", [
    "../secret.mp4",
    "whatdreamscost/../../secret.mp4",
    "",
    None,
    "sub",
    "missing.png",
])
def test_input_file_returns_none(input_file, name):
    fn, _ = input_file
    assert fn(name) is None


def test_input_file_returns_none_for_absolute_outside(input_file):
    fn, tmp_path = input_file
    assert fn(str(tmp_path / "secret.mp4")) is None
