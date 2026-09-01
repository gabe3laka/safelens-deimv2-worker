"""
reconstruct/router.py -- FastAPI APIRouter mounted at /capture/* (server.py).

Routes (all behind the worker's shared-secret middleware, like /build/*):
  GET  /capture/health                  always 200 (enabled flag + deps)
  POST /capture/session/start           {type: site|object} -> session
  POST /capture/session/frame           multipart JPEG -> frame_count
  POST /capture/session/finish          {session_id} -> job_id
  GET  /capture/jobs/{job_id}           status / result
  GET  /capture/reconstruct/status      deps + pool snapshot
  GET  /capture/artifacts/{filename}    artifact download (manual ingestion)

Gating:
  * RECONSTRUCT_ENABLED=false (committed default) -> every route except
    /capture/health answers 501 {"error":"reconstruct_disabled"}.
  * enabled but the opt-in deps (pycolmap/COLMAP, open3d) are missing ->
    /capture/reconstruct* and /capture/session/finish answer 501
    {"error":"reconstruct_disabled","reason":"deps_missing"}; capture upload
    still works so the mobile flow can be exercised.
NOTE: POST /scan already exists for vision -- nothing here collides with it.
"""

from __future__ import annotations

import email.parser
import email.policy
import logging
import os
import re
from typing import Any, Dict, Optional

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, JSONResponse

from . import config, idle_guard, jobs, pipeline, sessions

log = logging.getLogger("safelens-vision-worker.reconstruct.router")

router = APIRouter()

_SAFE_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")


def _disabled(reason: str = "flag_off") -> JSONResponse:
    return JSONResponse({"error": "reconstruct_disabled", "enabled": config.enabled(),
                         "reason": reason}, status_code=501)


def _gate(need_deps: bool = False) -> Optional[JSONResponse]:
    if not config.enabled():
        return _disabled("flag_off")
    if need_deps and not pipeline.deps_available():
        return _disabled("deps_missing")
    return None


def _session_error(exc: sessions.SessionError) -> JSONResponse:
    body: Dict[str, Any] = {"ok": False, "error": exc.code}
    body.update(exc.detail)
    return JSONResponse(body, status_code=exc.status)


def _opt_float(v: Any) -> Optional[float]:
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _opt_int(v: Any) -> Optional[int]:
    f = _opt_float(v)
    return int(f) if f is not None else None


@router.get("/health")
async def capture_health():
    return JSONResponse({
        "ok": True, "layer": "reconstruct", "enabled": config.enabled(),
        "deps": pipeline.deps_status(), "jobs_inflight": jobs.queue_depth(),
        "active_sessions": sessions.active_count(),
    })


@router.post("/session/start")
async def capture_session_start(payload: Dict[str, Any]):
    gate = _gate()
    if gate:
        return gate
    try:
        scan_type = str((payload or {}).get("type", "")).strip().lower()
        return JSONResponse(sessions.start(scan_type))
    except sessions.SessionError as exc:
        return _session_error(exc)


def parse_multipart(content_type: str, body: bytes) -> Dict[str, Any]:
    """Minimal multipart/form-data parser on the stdlib `email` package (the
    worker deliberately does not depend on python-multipart). Returns
    {field_name: str | bytes}; file parts come back as bytes."""
    msg = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
        b"Content-Type: " + content_type.encode("latin-1") + b"\r\nMIME-Version: 1.0\r\n\r\n" + body)
    out: Dict[str, Any] = {}
    if not msg.is_multipart():
        return out
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        payload = part.get_payload(decode=True) or b""
        if part.get_param("filename", header="content-disposition") is not None \
                or part.get_content_type().startswith(("image/", "application/octet-stream")):
            out[str(name)] = payload
        else:
            out[str(name)] = payload.decode("utf-8", "replace")
    return out


@router.post("/session/frame")
async def capture_session_frame(request: Request):
    """Accepts EITHER multipart/form-data (fields: session_id, seq, ts,
    heading_deg, pitch_deg + file part `frame`) OR a raw image/jpeg body with
    the same fields as query parameters."""
    gate = _gate()
    if gate:
        return gate
    ctype = request.headers.get("content-type", "")
    body = await request.body()
    if len(body) > config.max_frame_bytes() + 65536:
        return JSONResponse({"ok": False, "error": "frame_too_large",
                             "max_bytes": config.max_frame_bytes()}, status_code=413)
    fields: Dict[str, Any]
    if ctype.lower().startswith("multipart/form-data"):
        try:
            fields = parse_multipart(ctype, body)
        except Exception as exc:  # noqa: BLE001
            return JSONResponse({"ok": False, "error": "bad_multipart", "detail": str(exc)},
                                status_code=400)
        data = fields.get("frame")
        if not isinstance(data, (bytes, bytearray)):
            return JSONResponse({"ok": False, "error": "missing_frame"}, status_code=400)
    else:
        fields = dict(request.query_params)
        data = body
    session_id = str(fields.get("session_id", "")).strip()
    if not session_id:
        return JSONResponse({"ok": False, "error": "missing_session_id"}, status_code=400)
    try:
        out = sessions.add_frame(session_id, bytes(data),
                                 seq=_opt_int(fields.get("seq")), ts=_opt_float(fields.get("ts")),
                                 heading_deg=_opt_float(fields.get("heading_deg")),
                                 pitch_deg=_opt_float(fields.get("pitch_deg")))
        return JSONResponse(out)
    except sessions.SessionError as exc:
        return _session_error(exc)


@router.post("/session/finish")
async def capture_session_finish(payload: Dict[str, Any]):
    gate = _gate(need_deps=True)
    if gate:
        return gate
    session_id = str((payload or {}).get("session_id", "")).strip()
    try:
        meta = sessions.finish(session_id)
    except sessions.SessionError as exc:
        return _session_error(exc)
    try:
        job_id = jobs.submit("reconstruct", pipeline.run_job_safe, meta)
    except jobs.QueueFull as exc:
        # Un-freeze so the client can retry once the queue drains.
        sessions.reset_finished(session_id)
        return JSONResponse({"ok": False, "error": "queue_full", "detail": str(exc)},
                            status_code=429)
    sessions.set_job(session_id, job_id)
    return JSONResponse({"ok": True, "job_id": job_id, "session_id": session_id,
                         "frame_count": len(meta["frames"]), "type": meta["type"]},
                        status_code=202)


@router.get("/jobs/{job_id}")
async def capture_job(job_id: str):
    gate = _gate()
    if gate:
        return gate
    job = jobs.get(job_id)
    if not job:
        return JSONResponse({"ok": False, "error": "unknown_job"}, status_code=404)
    body = {
        "ok": job["status"] != "error", "job_id": job_id, "status": job["status"],
        "result": job.get("result"), "error": job.get("error"),
        "progress": job.get("progress"), "activity": job.get("activity"),
        "created_at_ms": job.get("created_at_ms"), "updated_at_ms": job.get("updated_at_ms"),
    }
    if job["status"] == "queued_waiting_idle":
        body["activity"] = idle_guard.activity()
    return JSONResponse(body)


@router.get("/reconstruct/status")
async def reconstruct_status():
    gate = _gate(need_deps=True)
    if gate:
        return gate
    return JSONResponse({
        "ok": True, "enabled": True, "deps": pipeline.deps_status(),
        "config": config.snapshot(), "jobs_inflight": jobs.queue_depth(),
        "activity": idle_guard.activity(),
    })


@router.get("/artifacts/{filename}")
async def capture_artifact(filename: str, request: Request):
    gate = _gate()
    if gate:
        return gate
    if not _SAFE_NAME.match(filename) or ".." in filename:
        return JSONResponse({"ok": False, "error": "bad_name"}, status_code=400)
    path = os.path.join(config.artifact_root(), filename)
    if not os.path.isfile(path):
        return JSONResponse({"ok": False, "error": "not_found"}, status_code=404)
    media = "model/gltf-binary" if filename.endswith(".glb") else "application/octet-stream"
    return FileResponse(path, media_type=media, filename=filename)
