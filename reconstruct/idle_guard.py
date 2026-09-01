"""
reconstruct/idle_guard.py -- "monitoring always wins".

Before a reconstruction job touches the GPU it asks this module whether ANY
live detect/stream session is active. The answer is derived ONLY from existing
read-only signals (never by instrumenting the monitoring path):

  * worker_runtime counter `detect_requests_total` -- a /detect call inside
    RECONSTRUCT_IDLE_WINDOW_S counts as live (we sample the counter and keep
    the timestamp of the last observed increase).
  * ws_vision totals `received_frames` -- same rule for the WebSocket stream.
  * risk.tracking.active_session_count() -- per-session trackers still alive.
  * gpu_vision.inflight() -- a GPU reasoner job in flight.

Any of those => busy. If RECONSTRUCT_ALLOW_WHILE_LIVE=true the guard always
passes (explicit operator opt-in, e.g. a dedicated reconstruction worker).
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict

from . import config

_LOCK = threading.RLock()
_LAST = {"detect_total": -1.0, "detect_seen_at": 0.0,
         "ws_total": -1.0, "ws_seen_at": 0.0}


def _detect_total() -> float:
    try:
        import worker_runtime as runtime
        return runtime.get_counter("detect_requests_total")
    except Exception:  # noqa: BLE001
        return 0.0


def _ws_total() -> float:
    try:
        from ws_vision import _GLOBAL
        return float(_GLOBAL["totals"].get("received_frames", 0))
    except Exception:  # noqa: BLE001
        return 0.0


def _tracker_sessions() -> int:
    try:
        import risk.tracking as tracking
        return int(tracking.active_session_count())
    except Exception:  # noqa: BLE001
        return 0


def _gpu_reasoner_inflight() -> int:
    try:
        import gpu_vision
        return int(gpu_vision.inflight())
    except Exception:  # noqa: BLE001
        return 0


def _sample(now: float) -> None:
    """Track the last time each traffic counter increased."""
    d = _detect_total()
    w = _ws_total()
    with _LOCK:
        if d != _LAST["detect_total"]:
            if _LAST["detect_total"] >= 0:  # first sample only seeds the baseline
                _LAST["detect_seen_at"] = now
            _LAST["detect_total"] = d
        if w != _LAST["ws_total"]:
            if _LAST["ws_total"] >= 0:
                _LAST["ws_seen_at"] = now
            _LAST["ws_total"] = w


def activity(now: float | None = None) -> Dict[str, Any]:
    """Structured live-activity snapshot (also surfaced on job status)."""
    now = time.time() if now is None else now
    _sample(now)
    window = config.idle_window_s()
    with _LOCK:
        detect_recent = (now - _LAST["detect_seen_at"]) <= window and _LAST["detect_seen_at"] > 0
        ws_recent = (now - _LAST["ws_seen_at"]) <= window and _LAST["ws_seen_at"] > 0
    trackers = _tracker_sessions()
    reasoner = _gpu_reasoner_inflight()
    busy = detect_recent or ws_recent or trackers > 0 or reasoner > 0
    return {
        "live": bool(busy),
        "detect_recent": detect_recent,
        "ws_recent": ws_recent,
        "tracker_sessions": trackers,
        "gpu_reasoner_inflight": reasoner,
        "idle_window_s": window,
        "allow_while_live": config.allow_while_live(),
    }


def gpu_available(now: float | None = None) -> bool:
    """True when a reconstruction job may use the GPU right now."""
    if config.allow_while_live():
        return True
    return not activity(now)["live"]


def reset() -> None:
    """Test helper."""
    with _LOCK:
        _LAST.update({"detect_total": -1.0, "detect_seen_at": 0.0,
                      "ws_total": -1.0, "ws_seen_at": 0.0})
