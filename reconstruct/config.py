"""
reconstruct/config.py -- env-driven configuration for the capture/reconstruct
layer (S.I.M.S). 12-factor; every knob has a SAFE default: the feature is OFF,
nothing touches the GPU while a live detect/stream session is active, and the
reconstruction dependencies are opt-in at Docker build time.

Mirrors the style of agentic_cpu/config.py but shares nothing with it.
"""

from __future__ import annotations

import os
from typing import Any, Dict


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


# -- master switch -------------------------------------------------------------

def enabled() -> bool:
    """RECONSTRUCT_ENABLED -- default False. Routes exist but return 501."""
    return _bool("RECONSTRUCT_ENABLED", False)


# -- capture sessions ----------------------------------------------------------

def scan_root() -> str:
    return os.getenv("SCAN_ROOT", "/tmp/scans").strip() or "/tmp/scans"


def min_frames() -> int:
    """finish() refuses sessions with fewer frames (SfM needs overlap)."""
    return max(1, _int("SCAN_MIN_FRAMES", 40))


def max_frames_site() -> int:
    return max(1, _int("SCAN_MAX_FRAMES_SITE", 600))


def max_frames_object() -> int:
    return max(1, _int("SCAN_MAX_FRAMES_OBJECT", 240))


def max_frames_for(scan_type: str) -> int:
    return max_frames_site() if scan_type == "site" else max_frames_object()


def max_session_mb() -> int:
    return max(1, _int("SCAN_MAX_SESSION_MB", 800))


def max_session_bytes() -> int:
    return max_session_mb() * 1024 * 1024


def max_frame_bytes() -> int:
    """Per-frame JPEG cap (a 1920 px JPEG at q0.85 is ~0.5-1.5 MB)."""
    return max(1, _int("SCAN_MAX_FRAME_BYTES", 6 * 1024 * 1024))


def session_ttl_s() -> int:
    """Idle sessions (no frame for this long) are evicted from disk."""
    return max(60, _int("SCAN_SESSION_TTL_S", 3600))


def max_active_sessions() -> int:
    return max(1, _int("SCAN_MAX_ACTIVE_SESSIONS", 8))


# -- job pool ------------------------------------------------------------------

def max_inflight() -> int:
    return max(1, _int("RECONSTRUCT_MAX_INFLIGHT", 1))


def queue_max() -> int:
    return max(1, _int("RECONSTRUCT_QUEUE_MAX", 4))


def job_timeout_ms() -> int:
    return max(1, _int("RECONSTRUCT_JOB_TIMEOUT_MS", 2_700_000))  # 45 min


# -- GPU protection ------------------------------------------------------------

def allow_while_live() -> bool:
    """RECONSTRUCT_ALLOW_WHILE_LIVE -- default False: monitoring always wins."""
    return _bool("RECONSTRUCT_ALLOW_WHILE_LIVE", False)


def idle_window_s() -> float:
    """A /detect or ws frame within this window counts as 'live'."""
    return max(1.0, _float("RECONSTRUCT_IDLE_WINDOW_S", 20.0))


def idle_poll_s() -> float:
    """How often a queued_waiting_idle job re-checks the guard."""
    return max(0.05, _float("RECONSTRUCT_IDLE_POLL_S", 5.0))


def idle_wait_max_s() -> float:
    """Give up (job error) after waiting this long for the GPU to go idle."""
    return max(1.0, _float("RECONSTRUCT_IDLE_WAIT_MAX_S", 3600.0))


def use_gpu() -> bool:
    return _bool("RECONSTRUCT_USE_GPU", True)


# -- pipeline ------------------------------------------------------------------

def dense_enabled() -> bool:
    """Dense MVS (patch-match stereo) -- GPU only; skipped when the guard fails."""
    return _bool("RECONSTRUCT_DENSE", True)


def glb_max_bytes() -> int:
    """MultiSet Object Tracking spec: GLB < 20 MB."""
    return max(1, _int("RECONSTRUCT_GLB_MAX_BYTES", 20 * 1024 * 1024))


def object_min_dim_m() -> float:
    return _float("RECONSTRUCT_OBJECT_MIN_DIM_M", 0.3)


def object_max_dim_m() -> float:
    return _float("RECONSTRUCT_OBJECT_MAX_DIM_M", 7.5)


def poisson_depth() -> int:
    return max(4, _int("RECONSTRUCT_POISSON_DEPTH", 9))


def colmap_bin() -> str:
    return os.getenv("COLMAP_BIN", "colmap").strip() or "colmap"


def artifact_root() -> str:
    return os.getenv("RECONSTRUCT_ARTIFACT_ROOT", "/tmp/scans/artifacts").strip() \
        or "/tmp/scans/artifacts"


def artifact_base_url() -> str:
    """Public base for artifact downloads (manual MultiSet ingestion). Empty =>
    the job result carries a worker-relative /capture/artifacts/... path."""
    return os.getenv("RECONSTRUCT_ARTIFACT_BASE_URL", "").strip().rstrip("/")


# -- MultiSet ------------------------------------------------------------------

def multiset_mode() -> str:
    """manual (default) | api."""
    m = os.getenv("MULTISET_INGEST_MODE", "manual").strip().lower()
    return m if m in ("manual", "api") else "manual"


def multiset_api_base() -> str:
    return os.getenv("MULTISET_API_BASE", "https://api.multiset.ai/v1").strip().rstrip("/")


def multiset_client_id() -> str:
    return os.getenv("MULTISET_CLIENT_ID", "").strip()


def multiset_client_secret() -> str:
    return os.getenv("MULTISET_CLIENT_SECRET", "").strip()


def snapshot() -> Dict[str, Any]:
    """Non-sensitive config snapshot for /debug/state (never secrets)."""
    return {
        "enabled": enabled(),
        "scan_root": scan_root(),
        "min_frames": min_frames(),
        "max_frames_site": max_frames_site(),
        "max_frames_object": max_frames_object(),
        "max_session_mb": max_session_mb(),
        "max_inflight": max_inflight(),
        "queue_max": queue_max(),
        "job_timeout_ms": job_timeout_ms(),
        "allow_while_live": allow_while_live(),
        "idle_window_s": idle_window_s(),
        "dense_enabled": dense_enabled(),
        "glb_max_bytes": glb_max_bytes(),
        "multiset_mode": multiset_mode(),
        "multiset_credentials_configured": bool(multiset_client_id() and multiset_client_secret()),
    }
