"""Import-safe HTTP route registration for the DaSiWa node pack.

ComfyUI creates ``PromptServer`` (and sets ``PromptServer.instance``) before
it loads custom nodes, so ``@PromptServer.instance.routes.get(...)`` works in
a normal launch. But the pack is also imported *without* a running server —
standalone test harnesses, external tools, ``python -c "import ..."`` — and
there ``PromptServer.instance`` does not exist yet: the bare decorator
raises ``AttributeError: type object 'PromptServer' has no attribute
'instance'`` at import time and kills the whole pack. That crash resurfaced
in ``nodes_advanced_lora_loader.py`` after the same top-level pattern had
already bitten ``about.py`` (tomllib fix, c702cd8), so registration now goes
through one standard helper instead of per-file improvisation.

``route_get`` / ``route_post`` register the decorated handler on the live
server when one exists and otherwise return the function untouched, so every
route module stays importable everywhere. In a real ComfyUI launch the
instance is always present before node imports (``main.py`` constructs
``PromptServer`` before ``init_extra_nodes``), so no route is ever lost.

The server is looked up when a handler is decorated, not when this helper is
imported: binding ``PromptServer`` at import pinned whichever ``server``
module existed first, so a later (re)import of a route module registered on
a stale server (0.5.74–0.5.76 CI: the wildcard build route answered 404).
Without an importable ``server`` the decorators are no-ops as well.

Every pack route also refuses requests sent by another website
(``foreign_request``). ComfyUI has such a check, but ``--enable-cors-header``
replaces it. Modules that register on ``server.routes`` themselves wrap it in
``GuardedRoutes`` first; ``.github/scripts/test_route_guard.py`` fails when one does not.
"""
import functools
import logging
import sys
from urllib.parse import urlsplit


def _live_instance():
    server = sys.modules.get("server")
    if server is None:
        try:
            import server  # noqa: F811 - ComfyUI's module, imported on demand
        except ImportError:
            return None
    prompt_server = getattr(server, "PromptServer", None)
    return getattr(prompt_server, "instance", None)


def _allowed_cors_origin():
    """The origin the operator passed to ``--enable-cors-header``, if any."""
    try:
        from comfy.cli_args import args
    except ImportError:
        return None
    return getattr(args, "enable_cors_header", None)


def _same_host(origin, host):
    """Host and port match; a side without a port matches the origin's default port."""
    try:
        left, right = urlsplit(origin), urlsplit("//" + host)
        default = {"http": 80, "https": 443}.get(left.scheme)
        return bool(left.hostname) and left.hostname == right.hostname and \
            (left.port or default) == (right.port or default)
    except ValueError:
        return False


def foreign_request(request) -> bool:
    """True when a browser says that another website sent this request.

    Browsers set these headers themselves; a page cannot change them. Programs
    (curl, DEAS) send neither and pass. Host names are not restricted, so access
    by DNS name or through a reverse proxy keeps working.
    """
    headers = getattr(request, "headers", None) or {}
    site = headers.get("Sec-Fetch-Site")
    if site == "same-origin":
        return False
    origin = headers.get("Origin")
    if origin is None:
        return site in ("cross-site", "same-site")
    if _allowed_cors_origin() in ("*", origin):
        return False
    # A proxy may replace Host and keep the opened name in X-Forwarded-Host.
    hosts = [headers.get("Host", "")]
    hosts += [h.strip() for h in headers.get("X-Forwarded-Host", "").split(",")]
    return not any(host and _same_host(origin, host) for host in hosts)


def guarded(fn):
    """Answer 403 to requests from other websites, otherwise run the handler."""
    @functools.wraps(fn)
    async def handler(request):
        if foreign_request(request):
            from aiohttp import web
            logging.warning("[DaSiWa Nodes] Refused a request from another website to %s (Origin %r).",
                            getattr(request, "path", "?"), request.headers.get("Origin"))
            return web.json_response({"error": "foreign_origin",
                                      "message": "Requests from other websites are not accepted."}, status=403)
        return await fn(request)
    return handler


class GuardedRoutes:
    """``server.routes`` whose GET and POST handlers are ``guarded``."""

    def __init__(self, routes):
        self._routes = routes

    def _add(self, method, path):
        def wrap(fn):
            getattr(self._routes, method)(path)(guarded(fn))
            return fn
        return wrap

    def get(self, path):
        return self._add("get", path)

    def post(self, path):
        return self._add("post", path)


def _route(method: str):
    def decorator(path: str):
        def wrap(fn):
            instance = _live_instance()
            if instance is not None:
                getattr(GuardedRoutes(instance.routes), method)(path)(fn)
            return fn
        return wrap
    return decorator


route_get = _route("get")
route_post = _route("post")
