"""
reconstruct/sessions.py -- capture session store (disk-backed keyframes).

A session is a directory `{SCAN_ROOT}/{session_id}/` holding
`frame_00000.jpg ...` plus `meta.json` (per-frame heading/pitch/ts tags).
Caps enforced per write: frame count (by scan type), per-frame bytes and total
session bytes (SCAN_MAX_SESSION_MB). Idle sessions are evicted after
SCAN_SESSION_TTL_S. Thread-safe; pure stdlib.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
import uuid
from typing import Any, Dict, List, Optional

from . import config


class SessionError(Exception):
    def __init__(self, code: str, status: int = 400, **detail: Any):
        super().__init__(code)
        self.code = code
        self.status = status
        self.detail = detail


_LOCK = threading.RLock()
_SESSIONS: Dict[str, Dict[str, Any]] = {}

VALID_TYPES = ("site", "object")


def _now_ms() -> int:
    return int(time.time() * 1000)


def _dir(session_id: str) -> str:
    return os.path.join(config.scan_root(), session_id)


def _is_jpeg(data: bytes) -> bool:
    return len(data) >= 4 and data[:3] == b"\xff\xd8\xff"


def _evict_idle_locked() -> None:
    ttl_ms = config.session_ttl_s() * 1000
    now = _now_ms()
    for sid, s in list(_SESSIONS.items()):
        if s["finished"]:
            continue
        if now - s["updated_at_ms"] > ttl_ms:
            _SESSIONS.pop(sid, None)
            shutil.rmtree(_dir(sid), ignore_errors=True)


def start(scan_type: str) -> Dict[str, Any]:
    if scan_type not in VALID_TYPES:
        raise SessionError("invalid_type", 400, allowed=list(VALID_TYPES))
    with _LOCK:
        _evict_idle_locked()
        active = sum(1 for s in _SESSIONS.values() if not s["finished"])
        if active >= config.max_active_sessions():
            raise SessionError("too_many_sessions", 429, max=config.max_active_sessions())
        sid = "scan_" + uuid.uuid4().hex[:16]
        os.makedirs(_dir(sid), exist_ok=True)
        s = {
            "session_id": sid, "type": scan_type, "frames": [], "bytes": 0,
            "created_at_ms": _now_ms(), "updated_at_ms": _now_ms(),
            "finished": False, "job_id": None,
        }
        _SESSIONS[sid] = s
        return {
            "session_id": sid, "type": scan_type,
            "max_frames": config.max_frames_for(scan_type),
            "min_frames": config.min_frames(),
            "max_session_mb": config.max_session_mb(),
            "capture_interval_ms": 700,
        }


def add_frame(session_id: str, data: bytes, *, seq: Optional[int] = None,
              ts: Optional[float] = None, heading_deg: Optional[float] = None,
              pitch_deg: Optional[float] = None) -> Dict[str, Any]:
    if not data:
        raise SessionError("empty_frame", 400)
    if len(data) > config.max_frame_bytes():
        raise SessionError("frame_too_large", 413, max_bytes=config.max_frame_bytes())
    if not _is_jpeg(data):
        raise SessionError("not_jpeg", 415)
    with _LOCK:
        s = _SESSIONS.get(session_id)
        if s is None:
            raise SessionError("unknown_session", 404)
        if s["finished"]:
            raise SessionError("session_finished", 409)
        cap = config.max_frames_for(s["type"])
        if len(s["frames"]) >= cap:
            raise SessionError("frame_cap_reached", 429, max_frames=cap)
        if s["bytes"] + len(data) > config.max_session_bytes():
            raise SessionError("session_bytes_cap_reached", 413,
                               max_session_mb=config.max_session_mb())
        idx = len(s["frames"])
        name = f"frame_{idx:05d}.jpg"
        path = os.path.join(_dir(session_id), name)
        with open(path, "wb") as fh:
            fh.write(data)
        s["frames"].append({
            "idx": idx, "file": name, "bytes": len(data),
            "seq": seq if seq is not None else idx, "ts": ts,
            "heading_deg": heading_deg, "pitch_deg": pitch_deg,
        })
        s["bytes"] += len(data)
        s["updated_at_ms"] = _now_ms()
        return {"ok": True, "session_id": session_id, "frame_count": len(s["frames"]),
                "bytes_total": s["bytes"], "max_frames": cap}


def finish(session_id: str) -> Dict[str, Any]:
    """Validate and freeze the session; returns the frozen snapshot (the caller
    enqueues the job and stores job_id via set_job)."""
    with _LOCK:
        s = _SESSIONS.get(session_id)
        if s is None:
            raise SessionError("unknown_session", 404)
        if s["finished"]:
            raise SessionError("session_finished", 409, job_id=s["job_id"])
        if len(s["frames"]) < config.min_frames():
            raise SessionError("too_few_frames", 422, min=config.min_frames(),
                               frame_count=len(s["frames"]))
        s["finished"] = True
        s["updated_at_ms"] = _now_ms()
        meta = {"session_id": session_id, "type": s["type"], "frames": list(s["frames"]),
                "bytes": s["bytes"], "created_at_ms": s["created_at_ms"]}
        with open(os.path.join(_dir(session_id), "meta.json"), "w") as fh:
            json.dump(meta, fh)
        return dict(meta, dir=_dir(session_id))


def reset_finished(session_id: str) -> None:
    """Un-freeze a finished session (job submission was refused -> retryable)."""
    with _LOCK:
        s = _SESSIONS.get(session_id)
        if s and s["job_id"] is None:
            s["finished"] = False
            s["updated_at_ms"] = _now_ms()


def set_job(session_id: str, job_id: str) -> None:
    with _LOCK:
        s = _SESSIONS.get(session_id)
        if s:
            s["job_id"] = job_id


def get(session_id: str) -> Optional[Dict[str, Any]]:
    with _LOCK:
        s = _SESSIONS.get(session_id)
        if not s:
            return None
        return {"session_id": s["session_id"], "type": s["type"],
                "frame_count": len(s["frames"]), "bytes_total": s["bytes"],
                "finished": s["finished"], "job_id": s["job_id"]}


def frame_paths(session_id: str) -> List[str]:
    with _LOCK:
        s = _SESSIONS.get(session_id)
        if not s:
            return []
        return [os.path.join(_dir(session_id), f["file"]) for f in s["frames"]]


def remove(session_id: str) -> None:
    with _LOCK:
        _SESSIONS.pop(session_id, None)
    shutil.rmtree(_dir(session_id), ignore_errors=True)


def active_count() -> int:
    with _LOCK:
        return sum(1 for s in _SESSIONS.values() if not s["finished"])


def reset() -> None:
    """Test helper: drop every session (memory + disk)."""
    with _LOCK:
        ids = list(_SESSIONS.keys())
        _SESSIONS.clear()
    for sid in ids:
        shutil.rmtree(_dir(sid), ignore_errors=True)
