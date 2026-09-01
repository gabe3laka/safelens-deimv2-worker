"""
reconstruct -- S.I.M.S capture sessions + server-side reconstruction.

Mounted at /capture/* by server.py (never under /scan, which is vision's).
Gated by RECONSTRUCT_ENABLED (default False) and by the opt-in dependency
set installed with `--build-arg INSTALL_RECONSTRUCT=1`. Runs on its own
bounded job pool (a copy of the agentic_cpu design, nothing shared) and
never touches the GPU while live monitoring is active.

Importing this package pulls in NO torch/cv2/open3d/pycolmap -- those are
imported lazily inside the job body -- so registration can never break
server boot or the vision routes.
"""

from __future__ import annotations

from typing import Any, Dict

from . import config


def enabled() -> bool:
    return config.enabled()


def get_router():
    """Lazy import so importing the package does not require FastAPI."""
    from .router import router
    return router


def status_snapshot() -> Dict[str, Any]:
    """Non-sensitive snapshot for GET /debug/state."""
    from . import jobs, pipeline, sessions
    snap = config.snapshot()
    snap.update({
        "deps": pipeline.deps_status(),
        "jobs_inflight": jobs.queue_depth(),
        "active_sessions": sessions.active_count(),
    })
    return snap


def reset_all() -> None:
    """Test helper: sessions, jobs and the idle-guard baseline."""
    from . import idle_guard, jobs, sessions
    sessions.reset()
    jobs.reset()
    idle_guard.reset()


__all__ = ["config", "enabled", "get_router", "status_snapshot", "reset_all"]
