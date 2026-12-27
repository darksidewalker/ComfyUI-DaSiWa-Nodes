"""Read-only LTX continuity listings."""
import asyncio

from aiohttp import web

from .store import LtxClipStore, safe_id


def register_routes(server=None):
    if server is None:
        from server import PromptServer
        server = getattr(PromptServer, "instance", None)
    if server is None:  # imported without a running ComfyUI server
        return
    from .._routes import GuardedRoutes
    routes = GuardedRoutes(server.routes)

    @routes.get("/df_ltx_continuity/session/{session}")
    async def session(request):
        try:
            result = await asyncio.to_thread(LtxClipStore().list_clips, safe_id(request.match_info["session"]))
            return web.json_response(result)
        except (ValueError, OSError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
