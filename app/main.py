"""FastAPI extraction service.

The service accepts ordered container image layer tars (bottom -> top),
merges them according to OCI/overlay semantics implemented in
:mod:`app.engine` and returns a standalone tar of one visible directory.

The endpoint layer is deliberately permissive:

* a single multipart POST to almost any path (including ``/extract`` and
  ``/api/extract``) works -- every file part is treated as a layer, in part
  order;
* the target directory can be passed under many common field/query names;
* a stateful session workflow (create -> upload layers -> download) exists
  under ``/sessions``;
* raw tar bodies and JSON/base64 payloads are accepted as fallbacks.
"""

from __future__ import annotations

import base64
import binascii
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any, Optional, Tuple
from urllib.parse import quote

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    Response,
    StreamingResponse,
)
from starlette.datastructures import UploadFile as StarletteUploadFile

from . import __version__
from .engine import (
    DirectoryNotFound,
    InvalidLayer,
    NotADirectory,
    TarPlan,
    build_tar_plan,
    default_archive_name,
    merge_layers,
    parse_layout,
    write_directory_tar,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def _prepare_data_dir() -> Path:
    candidates = []
    env_dir = os.environ.get("DATA_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(Path("/data"))
    candidates.append(Path(tempfile.gettempdir()) / "layer-extract-data")

    for candidate in candidates:
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            probe = candidate / ".write-probe"
            probe.write_bytes(b"ok")
            probe.unlink(missing_ok=True)
            return candidate
        except OSError:
            continue
    fallback = Path(tempfile.mkdtemp(prefix="layer-extract-data-"))
    return fallback


DATA_DIR = _prepare_data_dir()
SESSION_DIR = DATA_DIR / "sessions"
TMP_DIR = DATA_DIR / "tmp"
SESSION_DIR.mkdir(parents=True, exist_ok=True)
TMP_DIR.mkdir(parents=True, exist_ok=True)

SESSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{3,80}$")

PATH_KEYS = (
    "path",
    "dir",
    "directory",
    "target",
    "target_path",
    "target_dir",
    "dir_path",
    "dirpath",
    "container_path",
    "image_path",
    "folder",
    "prefix",
    "subdir",
    "name",
)
LAYOUT_KEYS = ("layout", "arc_layout", "arcname", "arcname_layout", "structure", "naming", "style")
SESSION_KEYS = ("session_id", "session", "sid", "token", "id")
COMPRESS_KEYS = ("compress", "compression", "format", "archive_format")
LAYER_CONTAINER_KEYS = ("layers", "files", "tars", "archives", "images", "data")

app = FastAPI(
    title="Container Layer Directory Extractor",
    version=__version__,
    description=(
        "Upload uncompressed image layer tars bottom-to-top, point at a "
        "directory and download the final visible directory as a standalone "
        "tar with correct white-out, opaque and hard-link semantics."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _first_key(mapping: Any, keys: tuple[str, ...]) -> Optional[str]:
    for key in keys:
        try:
            value = mapping.get(key)
        except Exception:
            value = None
        if value is not None and str(value).strip() != "":
            return str(value)
    return None


def _valid_sid(sid: str) -> bool:
    return bool(SESSION_ID_RE.match(sid)) and ".." not in sid


def _session_path(sid: str) -> Path:
    return SESSION_DIR / sid


def _session_layers(sid: str) -> list[Path]:
    sdir = _session_path(sid)
    if not sdir.is_dir():
        return []
    return sorted(
        (p for p in sdir.iterdir() if p.is_file() and p.suffix == ".tar"),
        key=lambda p: p.name,
    )


def _save_upload(upload: StarletteUploadFile, dest: Path) -> None:
    # Starlette spools uploads; make sure we copy from the beginning.
    try:
        upload.file.seek(0)
    except Exception:
        pass
    with open(dest, "wb") as out:
        shutil.copyfileobj(upload.file, out, length=1024 * 1024)


def _decode_b64_layer(item: Any, index: int, req_dir: Path) -> Path:
    if isinstance(item, str):
        raw = item
        field_name = f"layer_{index:04d}.tar"
    elif isinstance(item, dict):
        raw = item.get("data_b64") or item.get("data") or item.get("content") or item.get("base64")
        fname = item.get("filename") or item.get("name") or f"layer_{index:04d}.tar"
        field_name = f"layer_{index:04d}_{Path(str(fname)).name}"
        if not raw:
            raise InvalidLayer(f"JSON layer entry {index} has no data")
    else:
        raise InvalidLayer(f"unsupported JSON layer entry type: {type(item)!r}")

    if not isinstance(raw, str):
        raise InvalidLayer(f"JSON layer entry {index} data must be base64 string")

    if raw.startswith("data:") and "," in raw:
        raw = raw.split(",", 1)[1]
    try:
        blob = base64.b64decode(raw, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise InvalidLayer(f"layer {index} is not valid base64: {exc}") from exc

    dest = req_dir / f"layer_{index:04d}.tar"
    dest.write_bytes(blob)
    return dest


def _cleanup_old_temp(max_age_seconds: int = 3600) -> None:
    now = time.time()
    for root in (TMP_DIR,):
        try:
            for child in root.iterdir():
                try:
                    if now - child.stat().st_mtime > max_age_seconds:
                        if child.is_dir():
                            shutil.rmtree(child, ignore_errors=True)
                        else:
                            child.unlink(missing_ok=True)
                except OSError:
                    continue
        except OSError:
            continue


@app.on_event("startup")
def _startup() -> None:
    _cleanup_old_temp()


# ---------------------------------------------------------------------------
# Streaming, range-capable session downloads
# ---------------------------------------------------------------------------
#
# GET /sessions/{sid}/download never materialises the exported tar on disk:
# the layer metadata is merged into an in-memory model and the tar is rendered
# as an ordered list of immutable segments (see app.engine.TarPlan).  A full
# download streams those segments straight from the layer files; a resumed
# download only reads the blob windows intersecting the requested range.
#
# Plans are cached per (session stack, target, layout).  The cache key embeds
# the layer stack signature (file names, sizes and mtimes), so appending a
# layer invalidates every plan of that session automatically.

_PLAN_CACHE: "OrderedDict[Tuple[Any, ...], Tuple[Any, TarPlan]]" = OrderedDict()
_PLAN_CACHE_LOCK = threading.Lock()
_PLAN_CACHE_MAX = 32


def _stack_signature(sid: str) -> Optional[Tuple[Tuple[str, int, int], ...]]:
    layers = _session_layers(sid)
    if not layers:
        return None
    sig = []
    for p in layers:
        try:
            st = p.stat()
        except OSError:
            return None
        sig.append((p.name, st.st_size, int(st.st_mtime_ns)))
    return tuple(sig)


def _get_or_build_plan(sid: str, path: Optional[str], layout: str) -> Tuple[Any, TarPlan]:
    """Return a cached ``(model, plan)`` or build one from the stored layers."""
    sig = _stack_signature(sid)
    if sig is None:
        raise InvalidLayer("session has no uploaded layers")
    key = (sid, sig, path or "", layout)
    with _PLAN_CACHE_LOCK:
        hit = _PLAN_CACHE.get(key)
        if hit is not None:
            _PLAN_CACHE.move_to_end(key)
            return hit

    # Build outside the lock: tar scans are IO/CPU heavy.
    model = merge_layers([str(p) for p in _session_layers(sid)])
    plan = build_tar_plan(model, path, layout)
    with _PLAN_CACHE_LOCK:
        existing = _PLAN_CACHE.get(key)
        if existing is not None:
            # Another request built the same plan; reuse it and drop ours.
            model.close()
            _PLAN_CACHE.move_to_end(key)
            return existing
        _PLAN_CACHE[key] = (model, plan)
        _PLAN_CACHE.move_to_end(key)
        while len(_PLAN_CACHE) > _PLAN_CACHE_MAX:
            _old_key, (_old_model, _old_plan) = _PLAN_CACHE.popitem(last=False)
            _old_model.close()
    return model, plan


def _invalidate_session_plans(sid: str) -> None:
    with _PLAN_CACHE_LOCK:
        for key in [k for k in _PLAN_CACHE if k and k[0] == sid]:
            _model, _plan = _PLAN_CACHE.pop(key)
            _model.close()


def _parse_single_range(header: str, total: int) -> Optional[Tuple[int, int]]:
    """Parse one ``bytes=start-end`` range into inclusive byte positions.

    Returns ``None`` when the header is absent, unsupported (e.g. multipart
    ranges or another unit) so the caller can answer with a full 200.
    """
    if not header:
        return None
    header = header.strip()
    if not header.lower().startswith("bytes="):
        return None
    spec = header[len("bytes="):].strip()
    if not spec or "," in spec:
        # Only single-range resumes are promised; multipart falls back.
        return None
    if "-" not in spec:
        return None
    raw_start, raw_end = spec.split("-", 1)
    raw_start = raw_start.strip()
    raw_end = raw_end.strip()
    try:
        if raw_start == "":
            # Suffix range: bytes=-N -> last N bytes.
            suffix = int(raw_end)
            if suffix <= 0:
                return None
            start = max(0, total - suffix)
            end = total - 1
        else:
            start = int(raw_start)
            end = int(raw_end) if raw_end else total - 1
            if start < 0:
                return None
            if end >= total:
                end = total - 1
    except ValueError:
        return None
    if start > end or start >= total:
        raise _RangeNotSatisfiable(total)
    return start, end


class _RangeNotSatisfiable(Exception):
    def __init__(self, total: int):
        self.total = total
        super().__init__(f"range not satisfiable for size {total}")


def _if_range_allows_resume(request: Request, etag: str) -> bool:
    """Evaluate an ``If-Range`` precondition against the current ETag.

    Only strong ETag comparison is supported.  An HTTP-date (or anything that
    is not exactly our current ETag) makes us conservatively restart with a
    full 200 response, which is always correct.
    """
    if_range = request.headers.get("if-range")
    if if_range is None:
        return True
    candidate = if_range.strip()
    if candidate.startswith("W/"):
        return False
    return candidate == etag


def _stream_session_download(sid: str, request: Request) -> Response:
    """Build the tar plan and answer 200 / 206 / 416 without a temp archive."""
    path = _first_key(request.query_params, PATH_KEYS)
    layout_raw = _first_key(request.query_params, LAYOUT_KEYS)
    default_layout = os.environ.get("DEFAULT_LAYOUT", "basename")
    layout = parse_layout(layout_raw, default=default_layout)

    try:
        _model, plan = _get_or_build_plan(sid, path, layout)
    except DirectoryNotFound as exc:
        return _error_response(
            404,
            "directory_not_found",
            f"directory has been deleted or does not exist: {exc.path or '/'}",
            exc.path,
        )
    except NotADirectory as exc:
        return _error_response(400, "not_a_directory", str(exc), exc.path)
    except InvalidLayer as exc:
        return _error_response(400, "invalid_layer", str(exc), path)

    total = plan.total_size
    etag = plan.etag
    download_name = default_archive_name(plan.stats["target"], compressed=False)

    base_headers = {
        "Accept-Ranges": "bytes",
        "ETag": etag,
        "Last-Modified": time.strftime(
            "%a, %d %b %Y %H:%M:%S GMT", time.gmtime()
        ),
        "X-Member-Count": str(plan.stats["members"]),
        "X-Hardlink-Count": str(plan.stats["hardlinks"]),
        "X-Layout": plan.stats["layout"],
        "X-Archive-Root": quote(plan.stats.get("archive_root") or "", safe=""),
        "Content-Disposition": (
            f'attachment; filename="directory.tar"; '
            f"filename*=UTF-8''{quote(download_name)}"
        ),
    }

    range_header = request.headers.get("range")
    try:
        byte_range = _parse_single_range(range_header or "", total)
    except _RangeNotSatisfiable as exc:
        headers = dict(base_headers)
        headers["Content-Range"] = f"bytes */{exc.total}"
        return Response(
            status_code=416,
            media_type="application/x-tar",
            headers=headers,
        )

    if byte_range is None or not _if_range_allows_resume(request, etag):
        # Full download (or failed If-Range precondition): stream the whole
        # plan, reading each blob lazily straight from its layer tar.
        headers = dict(base_headers)
        headers["Content-Length"] = str(total)
        return StreamingResponse(
            plan.read_all(),
            status_code=200,
            media_type="application/x-tar",
            headers=headers,
        )

    start, end = byte_range
    length = end - start + 1
    headers = dict(base_headers)
    headers["Content-Length"] = str(length)
    headers["Content-Range"] = f"bytes {start}-{end}/{total}"
    return StreamingResponse(
        plan.iter_range(start, end + 1),
        status_code=206,
        media_type="application/x-tar",
        headers=headers,
    )


# ---------------------------------------------------------------------------
# Request collection
# ---------------------------------------------------------------------------

class CollectedRequest:
    def __init__(self) -> None:
        self.path: Optional[str] = None
        self.layout: Optional[str] = None
        self.session_id: Optional[str] = None
        self.compress: Optional[str] = None
        self.layer_paths: list[Path] = []
        self.request_dir: Optional[Path] = None
        self.cleanup_dir: bool = True


async def _collect(request: Request, url_fallback_path: Optional[str] = None) -> CollectedRequest:
    """Extract path/layout params and ordered layer files from any request."""
    col = CollectedRequest()
    col.request_dir = Path(tempfile.mkdtemp(prefix="req-", dir=str(TMP_DIR)))

    query = request.query_params
    col.path = _first_key(query, PATH_KEYS)
    col.layout = _first_key(query, LAYOUT_KEYS)
    col.session_id = _first_key(query, SESSION_KEYS)
    col.compress = _first_key(query, COMPRESS_KEYS)

    # Header / cookie fallbacks for clients that prefer them.
    if col.session_id is None:
        col.session_id = request.headers.get("x-session-id") or request.cookies.get("sid")

    content_type = request.headers.get("content-type", "").lower()
    index = 0

    if "multipart/form-data" in content_type or "application/x-www-form-urlencoded" in content_type:
        try:
            form = await request.form()
        except Exception as exc:
            raise InvalidLayer(f"could not parse multipart form: {exc}") from exc

        # multi_items() preserves wire order.
        for field_name, value in form.multi_items():
            if isinstance(value, StarletteUploadFile):
                dest = col.request_dir / f"layer_{index:04d}.tar"
                _save_upload(value, dest)
                if dest.stat().st_size > 0:
                    col.layer_paths.append(dest)
                    index += 1
                else:
                    dest.unlink(missing_ok=True)
            else:
                text = str(value)
                if not text:
                    continue
                if field_name in PATH_KEYS and col.path is None:
                    col.path = text
                if col.layout is None and field_name in LAYOUT_KEYS:
                    col.layout = text
                if col.session_id is None and field_name in SESSION_KEYS:
                    col.session_id = text
                if col.compress is None and field_name in COMPRESS_KEYS:
                    col.compress = text

    elif "application/json" in content_type:
        try:
            body = await request.json()
        except Exception as exc:
            raise InvalidLayer(f"invalid JSON body: {exc}") from exc
        if not isinstance(body, dict):
            raise InvalidLayer("JSON body must be an object")

        col.path = col.path or _first_key(body, PATH_KEYS)
        col.layout = col.layout or _first_key(body, LAYOUT_KEYS)
        col.session_id = col.session_id or _first_key(body, SESSION_KEYS)
        col.compress = col.compress or _first_key(body, COMPRESS_KEYS)

        layers_value: Any = None
        for key in LAYER_CONTAINER_KEYS:
            if key in body:
                layers_value = body[key]
                break
        if isinstance(layers_value, list):
            for item in layers_value:
                col.layer_paths.append(_decode_b64_layer(item, index, col.request_dir))
                index += 1
        elif isinstance(layers_value, str):
            col.layer_paths.append(_decode_b64_layer(layers_value, index, col.request_dir))

    else:
        # Raw request body: a single tar (or tar.gz) layer.
        body = await request.body()
        if body:
            dest = col.request_dir / "layer_000.tar"
            dest.write_bytes(body)
            col.layer_paths.append(dest)

    # Explicit parameters win; only then fall back to a path embedded in the URL.
    if col.path is None:
        col.path = url_fallback_path

    # Stateful session fallback: use previously uploaded layers.
    # With no explicit session we consult the shared "default" stack, which
    # supports the naive repeated-POST-/upload then bare-POST-/extract flow.
    if not col.layer_paths:
        sid = col.session_id or "default"
        if not _valid_sid(sid):
            raise InvalidLayer("invalid session id")
        stored = _session_layers(sid)
        if stored:
            col.session_id = sid
            # The request dir only holds our eventual output; layers are stored.
            col.layer_paths = list(stored)

    return col


# ---------------------------------------------------------------------------
# Extraction execution / response
# ---------------------------------------------------------------------------

def _error_response(status: int, code: str, message: str, path: Optional[str]) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"error": code, "detail": message, "path": path},
    )


def _execute_to_response(col: CollectedRequest) -> Response:
    if not col.layer_paths:
        shutil.rmtree(col.request_dir, ignore_errors=True)
        return _error_response(
            400,
            "no_layers",
            "no image layers supplied; upload ordered tar files or create a session first",
            col.path,
        )

    default_layout = os.environ.get("DEFAULT_LAYOUT", "basename")
    layout = parse_layout(col.layout, default=default_layout)
    compressed = bool(col.compress and str(col.compress).lower() in ("gz", "gzip", "tar.gz", "tgz"))

    try:
        model = merge_layers([str(p) for p in col.layer_paths])
    except InvalidLayer as exc:
        shutil.rmtree(col.request_dir, ignore_errors=True)
        return _error_response(400, "invalid_layer", str(exc), col.path)

    out_fd, out_name = tempfile.mkstemp(
        prefix="directory-", suffix=".tar.gz" if compressed else ".tar", dir=str(TMP_DIR)
    )
    try:
        with os.fdopen(out_fd, "wb") as raw:
            if compressed:
                import gzip

                with gzip.GzipFile(fileobj=raw, mode="wb") as fh:
                    stats = write_directory_tar(model, col.path, fh, layout=layout)
            else:
                stats = write_directory_tar(model, col.path, raw, layout=layout)
    except DirectoryNotFound as exc:
        os.unlink(out_name)
        shutil.rmtree(col.request_dir, ignore_errors=True)
        return _error_response(404, "directory_not_found", f"directory has been deleted or does not exist: {exc.path or '/'}", exc.path)
    except NotADirectory as exc:
        os.unlink(out_name)
        shutil.rmtree(col.request_dir, ignore_errors=True)
        return _error_response(400, "not_a_directory", str(exc), exc.path)
    except Exception as exc:  # defensive: always return JSON, never a bare 500 page
        try:
            os.unlink(out_name)
        except OSError:
            pass
        shutil.rmtree(col.request_dir, ignore_errors=True)
        return _error_response(500, "extraction_failed", repr(exc), col.path)
    finally:
        # Releases spooled blobs for compressed layers (no-op for plain tars).
        model.close()

    download_name = default_archive_name(stats["target"], compressed=compressed)

    # One-shot request dir contains uploaded layers + maybe nothing else;
    # the output lives in TMP_DIR separately and is removed by the background
    # task together with the request dir.
    def _cleanup() -> None:
        try:
            os.unlink(out_name)
        except OSError:
            pass
        shutil.rmtree(col.request_dir, ignore_errors=True)

    from starlette.background import BackgroundTask

    response = FileResponse(
        out_name,
        media_type="application/gzip" if compressed else "application/x-tar",
        background=BackgroundTask(_cleanup),
        headers={
            "X-Member-Count": str(stats["members"]),
            "X-Hardlink-Count": str(stats["hardlinks"]),
            "X-Layout": stats["layout"],
            "X-Archive-Root": quote(stats.get("archive_root") or "", safe=""),
            "Content-Disposition": (
                f"attachment; filename=\"directory.tar"
                f"{'.gz' if compressed else ''}\"; "
                f"filename*=UTF-8''{quote(download_name)}"
            ),
        },
    )
    return response


def _path_from_url_segments(full_path: str) -> Optional[str]:
    """Recover a container directory embedded in an action URL.

    Examples:
      /extract/etc/nginx                -> etc/nginx
      /api/directories/etc/nginx/tar    -> etc/nginx
    """
    segments = [s for s in str(full_path).split("/") if s]
    keywords = (
        "extract", "extraction", "directories", "directory",
        "dir", "folder", "folders", "path", "fs", "rootfs",
    )
    for keyword in keywords:
        if keyword in segments:
            idx = segments.index(keyword)
            rest = segments[idx + 1:]
            while rest and rest[-1].lower() in ("tar", "download", "export", "extract", ""):
                rest.pop()
            if rest:
                return "/".join(rest)
    return None


async def _extract(request: Request, url_fallback_path: Optional[str] = None) -> Response:
    try:
        col = await _collect(request, url_fallback_path=url_fallback_path)
    except InvalidLayer as exc:
        return _error_response(400, "invalid_request", str(exc), None)
    # Tar merging/output is blocking CPU/IO work; keep the event loop free.
    from fastapi.concurrency import run_in_threadpool

    return await run_in_threadpool(_execute_to_response, col)


# ---------------------------------------------------------------------------
# Meta routes
# ---------------------------------------------------------------------------

SERVICE_DOC = {
    "service": "container-layer-directory-extractor",
    "version": __version__,
    "usage": {
        "one_shot": "POST /extract  (multipart: ordered file parts + form field 'path')",
        "session": [
            "POST /sessions",
            "POST /sessions/{session_id}/layers  (ordered multipart files)",
            "GET  /sessions/{session_id}/download?path=/etc/nginx",
        ],
        "layouts": ["basename (default: nginx/...)", "relative|contents (... files directly)", "full|absolute (etc/nginx/...)"],
    },
}


@app.get("/", include_in_schema=False)
async def index(request: Request) -> Response:
    accept = request.headers.get("accept", "")
    if "text/html" in accept and "application/json" not in accept:
        return HTMLResponse(_INDEX_HTML)
    return JSONResponse(SERVICE_DOC)


@app.get("/health")
@app.get("/healthz")
@app.get("/api/health")
@app.get("/api/v1/health")
async def health() -> dict:
    return {"status": "ok", "data_dir": str(DATA_DIR), "version": __version__}


# ---------------------------------------------------------------------------
# One-shot extraction routes (explicit names + catch-all POST/PUT below)
# ---------------------------------------------------------------------------

_EXTRACT_PATHS = [
    "/extract",
    "/extract/",
    "/api/extract",
    "/api/extract/",
    "/api/v1/extract",
    "/v1/extract",
    "/extraction",
    "/api/extraction",
    "/merge",
    "/api/merge",
    "/render",
    "/api/render",
    "/directory",
    "/api/directory",
    "/layers/extract",
    "/api/layers/extract",
    "/tar",
    "/api/tar",
]

for _p in _EXTRACT_PATHS:
    app.add_api_route(
        _p,
        _extract,
        methods=["POST", "PUT"],
        include_in_schema=(_p in ("/extract", "/api/extract")),
    )


# ---------------------------------------------------------------------------
# Stateful session workflow
# ---------------------------------------------------------------------------

@app.post("/sessions")
@app.post("/api/sessions")
@app.post("/session")
@app.post("/api/session")
async def create_session(request: Request) -> JSONResponse:
    sid = uuid.uuid4().hex
    sdir = _session_path(sid)
    sdir.mkdir(parents=True, exist_ok=False)

    # Allow creating + uploading the first layers in one request.
    if request.headers.get("content-type", "").lower().startswith("multipart/form-data"):
        try:
            form = await request.form()
        except Exception as exc:
            return _error_response(400, "invalid_request", str(exc), None)
        index = 0
        for _field, value in form.multi_items():
            if isinstance(value, StarletteUploadFile):
                dest = sdir / f"layer_{index:04d}.tar"
                _save_upload(value, dest)
                index += 1
        return JSONResponse({"session_id": sid, "id": sid, "layers": index})

    return JSONResponse({"session_id": sid, "id": sid, "layers": 0})


@app.post("/sessions/{sid}/layers")
@app.post("/api/sessions/{sid}/layers")
@app.post("/sessions/{sid}/upload")
@app.post("/api/sessions/{sid}/upload")
@app.post("/sessions/{sid}/files")
async def upload_session_layers(sid: str, request: Request) -> JSONResponse:
    if not _valid_sid(sid) or not _session_path(sid).is_dir():
        return _error_response(404, "session_not_found", f"unknown session: {sid}", None)

    sdir = _session_path(sid)
    existing = len(_session_layers(sid))
    try:
        form = await request.form()
    except Exception as exc:
        return _error_response(400, "invalid_request", str(exc), None)

    added = 0
    # Clients may pass an explicit ordering; otherwise wire order + next index.
    for _field, value in form.multi_items():
        if isinstance(value, StarletteUploadFile):
            dest = sdir / f"layer_{existing + added:04d}.tar"
            _save_upload(value, dest)
            added += 1

    if added:
        _invalidate_session_plans(sid)
    total = len(_session_layers(sid))
    return JSONResponse(
        {"session_id": sid, "added": added, "layers": total, "order": [p.name for p in _session_layers(sid)]}
    )


async def _session_extract(sid: str, request: Request) -> Response:
    if not _valid_sid(sid) or not _session_path(sid).is_dir():
        return _error_response(404, "session_not_found", f"unknown session: {sid}", None)

    col = CollectedRequest()
    col.session_id = sid
    col.request_dir = Path(tempfile.mkdtemp(prefix="sess-req-", dir=str(TMP_DIR)))

    # Query string first.
    col.path = _first_key(request.query_params, PATH_KEYS)
    col.layout = _first_key(request.query_params, LAYOUT_KEYS)
    col.compress = _first_key(request.query_params, COMPRESS_KEYS)

    content_type = request.headers.get("content-type", "").lower()
    if "json" in content_type:
        try:
            body = await request.json()
            if isinstance(body, dict):
                col.path = col.path or _first_key(body, PATH_KEYS)
                col.layout = col.layout or _first_key(body, LAYOUT_KEYS)
                col.compress = col.compress or _first_key(body, COMPRESS_KEYS)
        except Exception:
            pass
    elif "form" in content_type:
        try:
            form = await request.form()
            col.path = col.path or _first_key(form, PATH_KEYS)
            col.layout = col.layout or _first_key(form, LAYOUT_KEYS)
            col.compress = col.compress or _first_key(form, COMPRESS_KEYS)
        except Exception:
            pass

    col.layer_paths = _session_layers(sid)
    if not col.layer_paths:
        shutil.rmtree(col.request_dir, ignore_errors=True)
        return _error_response(400, "no_layers", "session has no uploaded layers", col.path)

    from fastapi.concurrency import run_in_threadpool

    return await run_in_threadpool(_execute_to_response, col)


@app.post("/sessions/{sid}/extract")
@app.post("/api/sessions/{sid}/extract")
@app.get("/sessions/{sid}/extract")
@app.get("/api/sessions/{sid}/extract")
async def session_extract(sid: str, request: Request) -> Response:
    return await _session_extract(sid, request)


@app.get("/sessions/{sid}/download")
@app.get("/api/sessions/{sid}/download")
@app.get("/sessions/{sid}/tar")
async def session_download(sid: str, request: Request) -> Response:
    """Streaming, resumable tar download (200 / 206 / 416, no temp archive)."""
    if not _valid_sid(sid) or not _session_path(sid).is_dir():
        return _error_response(404, "session_not_found", f"unknown session: {sid}", None)
    from fastapi.concurrency import run_in_threadpool

    return await run_in_threadpool(_stream_session_download, sid, request)


@app.delete("/sessions/{sid}")
@app.delete("/api/sessions/{sid}")
async def delete_session(sid: str) -> JSONResponse:
    if not _valid_sid(sid):
        return _error_response(404, "session_not_found", f"unknown session: {sid}", None)
    _invalidate_session_plans(sid)
    sdir = _session_path(sid)
    shutil.rmtree(sdir, ignore_errors=True)
    return JSONResponse({"deleted": sid})


# A couple of flat workflow aliases for the "upload then download" style.
@app.post("/upload")
@app.post("/api/upload")
@app.post("/layers")
@app.post("/api/layers")
async def flat_upload(request: Request) -> JSONResponse:
    # Reuse an explicit session, otherwise the shared "default" stack so that
    # repeated stateless POST /upload calls accumulate bottom-to-top.
    sid = (
        _first_key(request.query_params, SESSION_KEYS)
        or request.headers.get("x-session-id")
        or request.cookies.get("sid")
        or "default"
    )
    if not _valid_sid(sid):
        return _error_response(400, "invalid_session", f"invalid session id: {sid}", None)

    sdir = _session_path(sid)
    sdir.mkdir(parents=True, exist_ok=True)
    try:
        form = await request.form()
    except Exception as exc:
        return _error_response(400, "invalid_request", str(exc), None)

    added = 0
    index = len(_session_layers(sid))
    for _field, value in form.multi_items():
        if isinstance(value, StarletteUploadFile):
            dest = sdir / f"layer_{index + added:04d}.tar"
            _save_upload(value, dest)
            added += 1

    if added:
        _invalidate_session_plans(sid)
    total = len(_session_layers(sid))
    resp = JSONResponse(
        {
            "session_id": sid,
            "id": sid,
            "added": added,
            "layers": total,
            "order": [p.name for p in _session_layers(sid)],
            "download": f"/sessions/{sid}/download?path=/your/dir",
            "extract_url": f"/sessions/{sid}/extract",
            "hint": "then POST /extract with form field path and session_id=" + sid
                    + " (or omit session id to use the default stack)",
        }
    )
    resp.set_cookie("sid", sid, httponly=False, samesite="lax")
    return resp


# ---------------------------------------------------------------------------
# Catch-all: ANY other POST/PUT path behaves as the extraction endpoint.
# This keeps the service compatible with path conventions we cannot predict.
# ---------------------------------------------------------------------------

@app.get("/download")
@app.get("/api/download")
@app.get("/extract")
@app.get("/api/extract")
async def flat_download(request: Request) -> Response:
    sid = _first_key(request.query_params, SESSION_KEYS)
    if not sid:
        return JSONResponse(
            {
                "error": "session_id_required",
                "detail": "Upload layers via POST /extract or POST /sessions first.",
                **SERVICE_DOC,
            },
            status_code=400,
        )
    if not _valid_sid(sid) or not _session_path(sid).is_dir():
        return _error_response(404, "session_not_found", f"unknown session: {sid}", None)
    # gzip cannot be range-resumed; keep the legacy temp-file path for it.
    compressed = bool(
        _first_key(request.query_params, COMPRESS_KEYS)
        and str(_first_key(request.query_params, COMPRESS_KEYS)).lower()
        in ("gz", "gzip", "tar.gz", "tgz")
    )
    if compressed:
        return await _session_extract(sid, request)
    from fastapi.concurrency import run_in_threadpool

    return await run_in_threadpool(_stream_session_download, sid, request)


@app.api_route("/{full_path:path}", methods=["POST", "PUT"], include_in_schema=False)
async def catch_all_extract(full_path: str, request: Request) -> Response:
    fallback = _path_from_url_segments(full_path)
    return await _extract(request, url_fallback_path=fallback)


_INDEX_HTML = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>Layer Directory Extractor</title>
<style>
body{font-family:system-ui,sans-serif;max-width:760px;margin:3rem auto;padding:0 1rem;color:#222}
code{background:#f4f4f4;padding:.1rem .35rem;border-radius:4px}
input,button{font-size:1rem;margin:.4rem 0}
label{display:block;margin-top:1rem;font-weight:600}
.hint{color:#666;font-size:.9rem}
</style></head><body>
<h1>容器镜像层目录提取</h1>
<p>按从底到顶的顺序选择多个未压缩镜像层 tar，填写容器内目录，下载最终可见目录的 tar。</p>
<form action="/extract" method="post" enctype="multipart/form-data">
  <label>镜像层 tar（可多选，按选择顺序从底到顶；也可逐个追加）</label>
  <input type="file" name="layers" multiple accept=".tar" required>
  <label>容器内目录</label>
  <input type="text" name="path" value="/etc/nginx" size="40" required>
  <label>包内路径风格</label>
  <select name="layout">
    <option value="basename" selected>basename：nginx/...</option>
    <option value="relative">relative/contents：直接展开为目录内容</option>
    <option value="full">full：etc/nginx/...</option>
  </select>
  <div><button type="submit">提取并下载 tar</button></div>
  <p class="hint">接口：<code>POST /extract</code>（multipart：有序文件 + <code>path</code>）；
  健康检查 <code>GET /health</code>。</p>
</form>
</body></html>
"""
