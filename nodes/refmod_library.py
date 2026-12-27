"""Metadata-only RefMod library route."""
import os

from .helper_refmod_format import (
    _refmod_members, _safetensors_path, find_mod_path, iter_refmod_files, list_refmods, read_refmod_meta, refmods_roots,
)

_entries_cache = {"sig": None, "entries": []}


def _signature():
    parts = []
    for root in refmods_roots():
        files = []
        if os.path.isdir(root):
            for path in iter_refmod_files(root):
                filename = os.path.basename(path)
                if not filename.casefold().endswith((".safetensors", ".json")):
                    continue
                stat = os.stat(path)
                files.append((os.path.relpath(path, root), stat.st_mtime_ns, stat.st_size))
        parts.append((os.path.realpath(root), tuple(sorted(files))))
    return tuple(parts)


def library_entries():
    signature = _signature()
    if signature != _entries_cache["sig"]:
        entries = []
        for name in list_refmods():
            path = find_mod_path(name)
            meta = read_refmod_meta(path) or {}
            members = _refmod_members(meta)
            if not members:
                continue
            kind = members[0]["kind"]
            tokens = sum(
                (int(member.get("latent_t", 0) or 0) * 2 if member["kind"] == "audio"
                 else int(member.get("latent_t", 0) or 0) * (int(member.get("latent_h", 0) or 0) // 2) * (int(member.get("latent_w", 0) or 0) // 2))
                for member in members
            )
            entries.append({"name": name, "kind": kind, "kinds": [member["kind"] for member in members],
                            "members": [{"kind": member["kind"], "description": str(member.get("description", ""))}
                                        for member in members],
                            "concept": meta.get("concept_type", "generic"),
                            "description": meta.get("description") or members[0].get("description", ""),
                            "tokens": tokens or None, "mtime": os.path.getmtime(_safetensors_path(path))})
        _entries_cache.update(sig=signature, entries=entries)
    return _entries_cache["entries"]


def refmod_details(name):
    """Read editable metadata without loading tensors or exposing source paths."""
    meta = read_refmod_meta(find_mod_path(name))
    if not isinstance(meta, dict):
        raise ValueError('RefMod has no supported metadata.')
    members = _refmod_members(meta)
    if not members:
        raise ValueError('RefMod has no supported members.')
    return {"name": name, "description": str(meta.get("description", "")),
            "concept_type": meta.get("concept_type", "generic"),
            "members": [{"kind": member["kind"], "description": str(member.get("description", ""))}
                        for member in members]}


def register_routes(server):
    if server is None:  # imported without a running ComfyUI server
        return
    import asyncio
    from aiohttp import web
    from ._routes import GuardedRoutes
    routes = GuardedRoutes(server.routes)

    @routes.get("/dasiwa/refmods/detail")
    async def refmod_detail_route(request):
        try:
            return web.json_response(await asyncio.to_thread(refmod_details, request.query.get("name", "")))
        except (OSError, ValueError) as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @routes.get("/dasiwa/refmods")
    async def refmods_route(_request):
        try:
            return web.json_response(library_entries())
        except (OSError, ValueError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
