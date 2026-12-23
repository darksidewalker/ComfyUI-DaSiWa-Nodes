"""LoRA info backend for the Advanced LoRA Loader's "info" button.

Ports the rgthree Power Lora Loader info feature, scoped to this nodepack:
sha256 of the LoRA file, safetensors header metadata (trigger words), and a
Civitai lookup by sha256, cached next to the nodepack in lorainfo/<sha256>.json.
"""

import hashlib
import json
import os
import re
import socket
import ssl
import urllib.error
import urllib.parse as urlparse
import urllib.request
from http import HTTPStatus
from pathlib import Path, PureWindowsPath

import folder_paths
import aiohttp

try:
    from ._routes import route_get
except ImportError:  # standalone import without package context
    from _routes import route_get

CHUNK_SIZE = 128 * 1024
CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lorainfo")
CIVITAI_BY_HASH_URL = "https://civitai.com/api/v1/model-versions/by-hash/{}"
CIVITAI_BY_HASH_URL_RED = "https://civitai.red/api/v1/model-versions/by-hash/{}"
CIVITAI_BASE_COM = "https://civitai.com"
CIVITAI_BASE_RED = "https://civitai.red"
CIVITAI_HOSTS = ("civitai.com", "civitai.red")
CIVITAI_LOOKUP_PATH = "/api/v1/model-versions/by-hash/"
CIVITAI_TIMEOUT = 15
# By-hash metadata plus a handful of image entries stays far below this; the cap only bounds a
# hostile or broken response before it reaches json.loads.
CIVITAI_MAX_BYTES = 4 * 1024 * 1024


def civitai_base_url(domain: str) -> str:
    """Canonical base URL for a Civitai domain ("red" -> .red, anything else -> .com)."""
    return CIVITAI_BASE_RED if domain == "red" else CIVITAI_BASE_COM


def sha256_file(path: str) -> str:
    """Chunked sha256 of a (possibly large) LoRA file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK_SIZE), b""):
            h.update(block)
    return h.hexdigest()


def header_metadata(path: str) -> dict:
    """Read safetensors __metadata__ from the file header without torch.

    Returns {} for non-safetensors / unreadable files. String values that are
    themselves JSON objects (the standard ss_* fields) are parsed in place.
    """
    try:
        with open(path, "rb") as f:
            size = int.from_bytes(f.read(8), "little", signed=False)
            if size <= 0:
                return {}
            header = json.loads(f.read(size))
    except Exception:
        return {}
    md = header.get("__metadata__") or {}
    if not isinstance(md, dict):
        return {}
    for key, value in list(md.items()):
        if isinstance(value, str) and value.startswith("{") and value.endswith("}"):
            try:
                md[key] = json.loads(value)
            except Exception:
                pass
    return md


def trained_words_from_metadata(md: dict) -> list:
    """ss_tag_frequency ({bucket: {word: count}}) -> [{word, count}], aggregated.

    Buckets come from different training stages ("sks:045", "sks:090", ...);
    per-word counts are summed across buckets.
    """
    freq = md.get("ss_tag_frequency")
    if isinstance(freq, str):
        try:
            freq = json.loads(freq)
        except Exception:
            freq = None
    words = {}
    if isinstance(freq, dict):
        for bucket in freq.values():
            if not isinstance(bucket, dict):
                continue
            for tag, count in bucket.items():
                entry = words.setdefault(tag, {"word": tag, "count": 0})
                try:
                    entry["count"] += int(count)
                except (TypeError, ValueError):
                    pass
    return list(words.values())


def merge_civitai(info: dict, civ) -> bool:
    """Merge a Civitai model-versions API response into `info`. Returns True if changed.

    `civ` may be None (model not found on Civitai) — then nothing is touched.
    """
    if not civ:
        return False
    changed = False
    model = civ.get("model") if isinstance(civ.get("model"), dict) else {}
    if "name" not in info and civ.get("name"):
        model_name = model.get("name", "")
        version_name = civ["name"]
        info["name"] = f"{model_name} - {version_name}" if model_name else version_name
        changed = True
    for key in ("type", "baseModel"):
        value = civ.get(key) or model.get(key)
        if key not in info and value:
            info[key] = value
            changed = True
    word_map = {w["word"]: w for w in info.get("trainedWords", []) if isinstance(w, dict)}
    merged = False
    for word in list(civ.get("triggerWords") or []) + list(civ.get("trainedWords") or []):
        if not isinstance(word, str) or not word:
            continue
        entry = word_map.setdefault(word, {"word": word})
        entry["civitai"] = True
        merged = True
    if merged:
        for w in word_map.values():
            w.setdefault("count", 0)
        info["trainedWords"] = sorted(word_map.values(), key=lambda w: -w["count"])
        changed = True
    if civ.get("modelId") or civ.get("id"):
        # A model version exists on both mirrors with the same id/modelId
        # (confirmed byte-identical by-hash responses), so one lookup yields a
        # valid link for each domain. The panel shows both side by side.
        tail = f"?modelVersionId={civ['id']}" if civ.get("id") else ""
        link_tail = f"/models/{civ.get('modelId', '')}{tail}"
        info["links"] = list(dict.fromkeys(info.get("links", []) + [
            f"{CIVITAI_BASE_COM}{link_tail}",
            f"{CIVITAI_BASE_RED}{link_tail}",
        ]))
        changed = True
    if civ.get("images"):
        existing_urls = {im.get("url") for im in info.get("images", []) if isinstance(im, dict)}
        for img in civ["images"]:
            if not isinstance(img, dict):
                continue
            url = img.get("url")
            if not isinstance(url, str) or not url or url in existing_urls:
                continue
            meta = img.get("meta") if isinstance(img.get("meta"), dict) else {}
            info.setdefault("images", []).append({
                "url": url,
                "type": img.get("type"),
                "width": img.get("width"),
                "height": img.get("height"),
                "seed": meta.get("seed"),
                "positive": meta.get("prompt"),
                "negative": meta.get("negativePrompt"),
                "steps": meta.get("steps"),
                "sampler": meta.get("sampler"),
                "cfg": meta.get("cfgScale"),
                "model": meta.get("Model"),
            })
            changed = True
    return changed


def cache_read(sha: str):
    """Cached info for a file sha256, or None."""
    path = os.path.join(CACHE_DIR, f"{sha}.json")
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def cache_write(sha: str, data: dict):
    """Persist info next to the nodepack. Never raises (cache is convenience)."""
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(os.path.join(CACHE_DIR, f"{sha}.json"), "w", encoding="utf-8") as f:
            json.dump(data, f)
    except Exception:
        pass


def civitai_url_allowed(url: str) -> bool:
    """True only for a plain https lookup of one sha256 key on the two pinned Civitai hosts.

    The lookup URL is built from a module constant and the sha256 of a local file, so this is a
    second boundary rather than the place a caller-supplied host would be judged: it refuses
    non-https, other hosts (including subdomain suffixes), non-standard ports, userinfo, query,
    fragment, and any key that is not exactly one lowercase sha256 hex digest."""
    if not isinstance(url, str):
        return False
    try:
        parsed = urlparse.urlsplit(url)
    except ValueError:
        return False
    if (parsed.scheme != "https" or parsed.hostname not in CIVITAI_HOSTS
            or parsed.port not in (None, 443)
            or parsed.username is not None or parsed.password is not None
            or parsed.query or parsed.fragment):
        return False
    if not parsed.path.startswith(CIVITAI_LOOKUP_PATH):
        return False
    key = parsed.path[len(CIVITAI_LOOKUP_PATH):]
    return len(key) == 64 and all(character in "0123456789abcdef" for character in key)


class _RefuseRedirects(urllib.request.HTTPRedirectHandler):
    """A Civitai redirect would move the lookup to a host this review did not pin."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D102
        return None


def civitai_opener():
    return urllib.request.build_opener(_RefuseRedirects)


class CivitaiError(Exception):
    """A display-safe lookup failure. Only an origin 404 is a cacheable miss."""

    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


def civitai_proxy():
    """Read one complete proxy profile per lookup, shared by both hosts."""
    from comfy.cli_args import args

    address = os.environ.get("DASIWA_CIVITAI_PROXY_URL", "").strip()
    if address:
        user = os.environ.get("DASIWA_CIVITAI_PROXY_USERNAME", "")
        password = os.environ.get("DASIWA_CIVITAI_PROXY_PASSWORD", "")
    elif getattr(args, "multi_user", False):
        return None
    else:
        path = Path(folder_paths.get_user_directory()) / "default" / "comfy.settings.json"
        try:
            settings = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            raise CivitaiError("Cannot read ComfyUI proxy settings") from None
        if not isinstance(settings, dict):
            raise CivitaiError("Invalid ComfyUI settings")
        address = str(settings.get("DaSiWa.Civitai.ProxyURL") or "").strip()
        user = str(settings.get("DaSiWa.Civitai.ProxyUsername") or "")
        password = str(settings.get("DaSiWa.Civitai.ProxyPassword") or "")
    if not address:
        return None
    try:
        parsed = urlparse.urlsplit(address)
        if (parsed.scheme not in ("http", "https") or not parsed.hostname or not parsed.port
                or parsed.username is not None or parsed.path not in ("", "/")
                or parsed.query or parsed.fragment or any(c.isspace() for c in address)):
            raise ValueError
    except ValueError:
        raise CivitaiError("Invalid proxy URL. Use http://host:port or https://host:port") from None
    if bool(user) != bool(password) or ":" in user:
        raise CivitaiError("Check proxy username and password")
    return address, user, password


def _proxy_request(url, headers, proxy):
    # ProxyManager supports TLS to the proxy itself as well as HTTPS CONNECT.
    # Explicit configuration must never be bypassed by NO_PROXY.
    import urllib3

    address, user, password = proxy
    auth = urllib3.make_headers(proxy_basic_auth=f"{user}:{password}") if user else {}
    try:
        with urllib3.ProxyManager(address, proxy_headers=auth) as manager:
            with manager.request("GET", url, headers=headers, redirect=False, retries=False,
                                 timeout=CIVITAI_TIMEOUT, preload_content=False) as response:
                return response.status, response.read(CIVITAI_MAX_BYTES + 1)
    except urllib3.exceptions.ProxyError as exc:
        # A CONNECT failure comes from the proxy, never the model endpoint.
        match = re.search(r"Tunnel connection failed: (\d{3})", str(exc))
        code = match.group(1) if match else None
        if code == "407":
            raise CivitaiError("Proxy HTTP 407 authentication required") from None
        raise CivitaiError(f"Proxy HTTP {code}" if code else "Proxy connection failed") from None
    except urllib3.exceptions.TimeoutError:
        raise CivitaiError("Proxy request timed out") from None
    except urllib3.exceptions.SSLError:
        raise CivitaiError("TLS connection failed via proxy") from None


def _http_error(status, body):
    try:
        reason = HTTPStatus(status).phrase
    except ValueError:
        reason = ""
    try:
        data = json.loads(body[:8192])
    except (ValueError, RecursionError):
        data = None
    if isinstance(data, dict):
        parts = (data.get("code"), data.get("error") or data.get("message"))
        reason = " ".join(item for item in parts if isinstance(item, str))[:300] or reason
    return CivitaiError(f"HTTP {status} {reason}", status)


def fetch_civitai(url: str, proxy=None):
    """Fetch a pinned URL without redirects or unbounded reads, off the event loop."""
    if not civitai_url_allowed(url):
        raise CivitaiError("Invalid Civitai lookup URL")
    headers = {"User-Agent": "ComfyUI-DaSiWa-Nodes/0.4"}
    try:
        if proxy:
            status, body = _proxy_request(url, headers, proxy)
        else:
            req = urllib.request.Request(url, headers=headers)
            try:
                response = civitai_opener().open(req, timeout=CIVITAI_TIMEOUT)
            except urllib.error.HTTPError as exc:
                response = exc
            with response:
                status = response.code
                body = response.read(CIVITAI_MAX_BYTES + 1)
    except CivitaiError:
        raise
    except Exception as exc:
        reason = getattr(exc, "reason", exc)
        if isinstance(reason, TimeoutError):
            raise CivitaiError("Request timed out") from None
        if isinstance(reason, socket.gaierror):
            raise CivitaiError("DNS lookup failed") from None
        if isinstance(reason, ssl.SSLError):
            raise CivitaiError("TLS connection failed") from None
        # Never expose raw exception text containing proxy configuration.
        raise CivitaiError(f"Connection failed ({type(reason).__name__})") from None
    if status != 200:
        raise _http_error(status, body)
    if len(body) > CIVITAI_MAX_BYTES:
        raise CivitaiError("Response exceeds 4 MiB")
    try:
        result = json.loads(body)
    except (ValueError, RecursionError):
        raise CivitaiError("Invalid JSON response") from None
    if (not isinstance(result, dict) or not (result.get("id") or result.get("modelId"))
            or any(result.get(key) is not None and not isinstance(result[key], list)
                   for key in ("images", "triggerWords", "trainedWords"))):
        raise CivitaiError("Invalid model version response")
    return result


def lookup_civitai(sha):
    try:
        proxy = civitai_proxy()
    except CivitaiError as exc:
        return None, str(exc), False
    errors = []
    for host, template in zip(CIVITAI_HOSTS, (CIVITAI_BY_HASH_URL, CIVITAI_BY_HASH_URL_RED)):
        try:
            result = fetch_civitai(template.format(sha), proxy)
        except CivitaiError as exc:
            errors.append((host, exc))
            continue
        result.update(_sha256=sha, _domain=host.rsplit(".", 1)[1])
        return result, None, False
    if all(exc.status == 404 for _, exc in errors):
        return None, "HTTP 404 model not found on civitai (.com and .red)", True
    return None, " · ".join(f"{host}: {exc}" for host, exc in errors), False


def _inside_lora_roots(path):
    """Resolve symlinks before checking the operator-configured LoRA roots."""
    try:
        target = Path(path).resolve()
        return any(target.is_relative_to(Path(root).resolve())
                   for root in folder_paths.get_folder_paths("loras"))
    except (OSError, ValueError, RuntimeError):
        return False


def _lora_path(lora_name):
    if not isinstance(lora_name, str) or not lora_name or "\x00" in lora_name:
        return None
    relative = PureWindowsPath(lora_name)
    if relative.drive or relative.root or ".." in relative.parts:
        return None
    path = folder_paths.get_full_path("loras", lora_name)
    return path if path and _inside_lora_roots(path) and os.path.isfile(path) else None


def _local_image_path(path):
    if not path or not _inside_lora_roots(path):
        return None
    for ext in ("jpg", "jpeg", "png", "webp"):
        candidate = f"{os.path.splitext(path)[0]}.{ext}"
        if _inside_lora_roots(candidate) and os.path.isfile(candidate):
            return os.path.realpath(candidate)
    return None


def _local_image_url(lora_name: str, path: str):
    """URL of a bounded sidecar image next to the LoRA, or None."""
    if _local_image_path(path):
        return f"/dasiwa/ltx2/loraimg?lora={lora_name}"
    return None


# ── Routes ────────────────────────────────────────────────────────────────────
@route_get("/dasiwa/ltx2/lorainfo")
async def lora_info(request):
    """LoRA info: sha256 + header metadata + cached/live Civitai data."""
    import asyncio
    lora_name = request.rel_url.query.get("lora", "")
    refresh = request.rel_url.query.get("refresh") in ("1", "true")
    path = _lora_path(lora_name)
    if path is None:
        return aiohttp.web.json_response({"status": 404, "error": "LoRA not found"}, status=404)

    sha = sha256_file(path)
    cached = {} if refresh else cache_read(sha) or {}
    # Older civitaiLooked entries cannot distinguish a 404 from a network failure.
    if not cached.get("civitai") and cached.get("civitaiNotFound") is not True:
        cached = {}
    info = {
        "file": lora_name,
        "sha256": sha,
        "imageLocal": _local_image_url(lora_name, path),
        "trainedWords": list(cached.get("trainedWords", [])),
        "images": list(cached.get("images", [])),
        "civitaiFound": bool(cached.get("civitaiFound")),
    }
    for key in ("name", "type", "baseModel"):
        if cached.get(key):
            info[key] = cached[key]
    if cached.get("links"):
        info["links"] = list(cached["links"])

    civitai = cached.get("civitai")
    missing = cached.get("civitaiNotFound") is True
    civitai_error = cached.get("civitaiError")
    if not civitai and not missing:
        civitai, civitai_error, missing = await asyncio.to_thread(lookup_civitai, sha)

    merge_civitai(info, civitai)
    info["civitaiFound"] = bool(civitai)
    if civitai is None:
        info["civitaiError"] = civitai_error or "civitai lookup unavailable"
    metadata_words = trained_words_from_metadata(header_metadata(path))
    if metadata_words:
        known = {w.get("word") for w in info["trainedWords"]}
        for w in metadata_words:
            if w["word"] not in known:
                info["trainedWords"].append(w)
        info["trainedWords"] = sorted(info["trainedWords"], key=lambda w: -w.get("count", 0))

    if not cached and (civitai or missing):
        cache_write(sha, {**info, "civitai": civitai, "civitaiNotFound": missing, "raw": {}})
    return aiohttp.web.json_response({**info, "status": 200})


@route_get("/dasiwa/ltx2/loraimg")
async def lora_img(request):
    """Sidecar image next to the LoRA file (same basename, .jpg/.png/.jpeg/.webp)."""
    lora_name = request.rel_url.query.get("lora", "")
    path = _local_image_path(_lora_path(lora_name))
    if path:
        return aiohttp.web.FileResponse(path)
    return aiohttp.web.json_response({"status": 404, "error": "no image next to LoRA"}, status=404)
