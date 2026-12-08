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
"""
import sys


def _live_instance():
    server = sys.modules.get("server")
    if server is None:
        try:
            import server  # noqa: F811 - ComfyUI's module, imported on demand
        except ImportError:
            return None
    prompt_server = getattr(server, "PromptServer", None)
    return getattr(prompt_server, "instance", None)


def _route(method: str):
    def decorator(path: str):
        def wrap(fn):
            instance = _live_instance()
            if instance is not None:
                getattr(instance.routes, method)(path)(fn)
            return fn
        return wrap
    return decorator


route_get = _route("get")
route_post = _route("post")
