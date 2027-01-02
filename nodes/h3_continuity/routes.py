"""Read-only H3 continuity listings, bounded tail JPEGs and Forge drafts."""
import asyncio
from aiohttp import web
from .core import ClipStore, safe_id
from .video_source import prepare_video, read_manifest, manifest_dir


def register_routes(server=None):
    if server is None:
        from server import PromptServer
        server = getattr(PromptServer, "instance", None)
    if server is None:  # imported without a running ComfyUI server
        return
    from .._routes import GuardedRoutes
    routes = GuardedRoutes(server.routes)

    @routes.get("/df_h3_continuity/assembly/media-info")
    async def assembly_media_info(request):
        from .assembly import media_info
        result = await asyncio.to_thread(media_info, request.query.get("filename"))
        return web.json_response(result, status=200 if result.get("ok") else 400)

    @routes.post("/df_h3_continuity/assembly/preflight")
    async def assembly_preflight(request):
        import json
        from .assembly import preflight
        limit = 65536
        if request.content_length is not None and request.content_length > limit:
            return web.json_response({"ok": False, "issues": ["Clip assembly request exceeds 64 KiB."]}, status=413)
        body = bytearray()
        while True:
            chunk = await request.content.read(min(8192, limit + 1 - len(body)))
            if not chunk:
                break
            body.extend(chunk)
            if len(body) > limit:
                return web.json_response({"ok": False, "issues": ["Clip assembly request exceeds 64 KiB."]}, status=413)
        try:
            data = json.loads(body)
            if not isinstance(data, dict):
                raise ValueError("Clip assembly request must be an object.")
            result = await asyncio.to_thread(preflight, data)
            return web.json_response(result, status=200 if result.get("ok") else 400)
        except (ValueError, KeyError, OSError, TypeError, UnicodeDecodeError) as exc:
            return web.json_response({"ok": False, "issues": [str(exc)]}, status=400)

    @routes.post("/df_h3_continuity/video")
    async def prepare(request):
        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError("Video request must be an object.")
            result = await asyncio.to_thread(prepare_video, body["filename"])
            return web.json_response(result)
        except (ValueError, KeyError, OSError, TypeError) as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @routes.get("/df_h3_continuity/video/{source}/{index}")
    async def video_preview(request):
        try:
            store = ClipStore()
            source = safe_id(request.match_info["source"])
            meta = await asyncio.to_thread(read_manifest, store, source)
            index = int(request.match_info["index"])
            if index < 0 or index >= len(meta.get("thumbnails", [])):
                raise ValueError("Preview index out of range.")
            directory = manifest_dir(store, source).resolve()
            path = (directory / meta["thumbnails"][index]).resolve()
            if path.parent != directory or path.suffix != ".jpg" or not path.is_file():
                raise ValueError("Invalid preview file.")
            return web.FileResponse(path)
        except (ValueError, KeyError, OSError, TypeError) as exc:
            return web.json_response({"error": str(exc)}, status=404)

    @routes.get("/df_h3_continuity/session/{session}")
    async def session(request):
        try:
            selected = request.query.get("selected") or None
            if selected:
                safe_id(selected)
            result = await asyncio.to_thread(ClipStore().list_clips, safe_id(request.match_info["session"]), selected)
            return web.json_response(result)
        except (ValueError, OSError) as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @routes.get("/df_h3_continuity/sessions")
    async def sessions(request):
        try:
            return web.json_response(await asyncio.to_thread(ClipStore().list_sessions))
        except (OSError, ValueError) as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @routes.post("/df_h3_continuity/preflight")
    async def check_source(request):
        from .inspection import preflight
        try:
            if request.content_length is not None and request.content_length > 16384:
                raise ValueError("Source check exceeds 16 KiB.")
            result = await asyncio.to_thread(preflight, await request.json(), ClipStore())
            return web.json_response(result)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            return web.json_response({"ok": False, "issues": [str(exc)], "notes": []}, status=400)

    @routes.get("/df_h3_continuity/tail/{session}/{clip}/{index}")
    async def tail(request):
        try:
            store = ClipStore()
            session_id = safe_id(request.match_info["session"])
            clip_id = safe_id(request.match_info["clip"])
            meta = await asyncio.to_thread(store.metadata, session_id, clip_id)
            index = int(request.match_info["index"])
            thumbnails = meta.get("thumbnails", [])
            if index < 0 or index >= len(thumbnails):
                raise ValueError("Preview index out of range.")
            directory = store.clip_dir(session_id, clip_id).resolve()
            path = (directory / thumbnails[index]).resolve()
            if path.parent != directory or path.suffix != ".jpg" or not path.is_file():
                raise ValueError("Invalid preview file.")
            return web.FileResponse(path)
        except (ValueError, KeyError, OSError, TypeError) as exc:
            return web.json_response({"error": str(exc)}, status=404)

    @routes.post("/df_h3_continuity/analyze")
    async def analyze(request):
        from .. import h3_forge
        from ..llm_backends import request_settings
        def release_memory():
            if server.prompt_queue.get_tasks_remaining() > 0:
                raise h3_forge.ForgeError("busy", "A workflow started. Draft after it finishes.")
            from ..nodes_llm import _release_all_model_memory
            _release_all_model_memory()
        if request.content_length is not None and request.content_length > 65536:
            return web.json_response({"error": "Analyze request exceeds 64 KiB."}, status=413)
        if server.prompt_queue.get_tasks_remaining() > 0:
            return web.json_response({"error": "A workflow is running. Draft before queuing."}, status=409)
        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError("Analyze request must be an object.")
            session_id, clip_id = safe_id(body["session"]), safe_id(body["clip_id"])
            idea = body.get("idea", "")
            model = body.get("model", "")
            if not isinstance(idea, str) or len(idea) > 12000 or not isinstance(model, str):
                raise ValueError("Invalid idea or model.")
            settings = request_settings(server, request, body)
            store = ClipStore()
            kind = body.get("source_kind", "checkpoint")
            if kind == "video":
                metadata = await asyncio.to_thread(read_manifest, store, clip_id)
                directory = manifest_dir(store, clip_id)
            elif kind == "checkpoint":
                metadata = await asyncio.to_thread(store.metadata, session_id, clip_id)
                directory = store.clip_dir(session_id, clip_id)
            else:
                raise ValueError("Invalid source kind.")
            extension = int(body.get("extension_frames", 119))
            if extension < 17 or extension > 357 or extension % 17:
                raise ValueError("Invalid continuation duration.")
            result = await asyncio.to_thread(
                h3_forge.generate_continuity_draft, metadata, idea,
                directory, model, settings, release_memory, None, extension)
            result["source_kind"] = kind
            return web.json_response(result)
        except (ValueError, KeyError, OSError, TypeError, h3_forge.ForgeError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except Exception as exc:
            return web.json_response({"error": f"Forge analysis failed: {exc}"}, status=502)
