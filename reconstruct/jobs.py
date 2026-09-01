"""
reconstruct/jobs.py -- bounded background job pool for reconstruction work.

A COPY of the agentic_cpu/jobs.py design (bounded pool, hard timeout, stored
results) with its OWN executor, lock and store -- it never imports or shares
the agent pool, and it can never block /detect:

  * RECONSTRUCT_MAX_INFLIGHT (default 1) worker threads.
  * queued+running capped at RECONSTRUCT_QUEUE_MAX -> QueueFull (HTTP 429).
  * RECONSTRUCT_JOB_TIMEOUT_MS (default 45 min) hard timeout -> job error.
  * Extra state `queued_waiting_idle`: the job holds (without the GPU) while
    the idle guard reports live monitoring, re-checking every
    RECONSTRUCT_IDLE_POLL_S, up to RECONSTRUCT_IDLE_WAIT_MAX_S.

Status lifecycle: queued -> queued_waiting_idle* -> running -> done | error.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, Optional

from . import config, idle_guard

log = logging.getLogger("safelens-vision-worker.reconstruct.jobs")


class QueueFull(Exception):
    """Raised by submit() when queued+running reached RECONSTRUCT_QUEUE_MAX."""


class IdleWaitTimeout(Exception):
    """Raised when the GPU never became idle within RECONSTRUCT_IDLE_WAIT_MAX_S."""


_LOCK = threading.RLock()
_JOBS: Dict[str, Dict[str, Any]] = {}
_PENDING = {"n": 0}
_EXECUTOR: Optional[ThreadPoolExecutor] = None
_JOBS_MAX = 200


def _now_ms() -> int:
    return int(time.time() * 1000)


def _executor() -> ThreadPoolExecutor:
    global _EXECUTOR
    if _EXECUTOR is None:
        _EXECUTOR = ThreadPoolExecutor(max_workers=config.max_inflight(),
                                       thread_name_prefix="reconstruct")
    return _EXECUTOR


def _gauge(name: str, value: float) -> None:
    try:
        import worker_runtime as runtime
        runtime.set_gauge(name, value)
    except Exception:  # noqa: BLE001
        pass


def _inc(name: str) -> None:
    try:
        import worker_runtime as runtime
        runtime.inc(name)
    except Exception:  # noqa: BLE001
        pass


def _publish_depth() -> None:
    with _LOCK:
        n = _PENDING["n"]
        waiting = sum(1 for j in _JOBS.values() if j["status"] == "queued_waiting_idle")
    _gauge("reconstruct_jobs_inflight", float(n))
    _gauge("reconstruct_jobs_waiting_idle", float(waiting))


def queue_depth() -> int:
    with _LOCK:
        return _PENDING["n"]


def _set_status(job_id: str, status: str, **fields: Any) -> None:
    with _LOCK:
        job = _JOBS.get(job_id)
        if job:
            job["status"] = status
            job.update(fields)
            job["updated_at_ms"] = _now_ms()


def wait_for_idle(job_id: str, *, poll_s: Optional[float] = None,
                  max_wait_s: Optional[float] = None) -> float:
    """Block (in the job thread, NOT on a request path) until the idle guard
    passes. Returns seconds waited. Raises IdleWaitTimeout."""
    poll = config.idle_poll_s() if poll_s is None else poll_s
    limit = config.idle_wait_max_s() if max_wait_s is None else max_wait_s
    started = time.monotonic()
    waited = False
    while not idle_guard.gpu_available():
        if not waited:
            _set_status(job_id, "queued_waiting_idle", activity=idle_guard.activity())
            _publish_depth()
            _inc("reconstruct_jobs_waited_idle_total")
            waited = True
        if time.monotonic() - started > limit:
            raise IdleWaitTimeout(f"gpu busy for > {limit:.0f}s")
        time.sleep(poll)
    return time.monotonic() - started


def _run_with_timeout(fn: Callable[..., Any], args, kwargs, timeout_s: float):
    box: Dict[str, Any] = {}

    def _target():
        try:
            box["value"] = fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001
            box["error"] = f"{type(exc).__name__}: {exc}"

    th = threading.Thread(target=_target, daemon=True)
    th.start()
    th.join(timeout_s)
    if th.is_alive():
        return None, "job_timeout"
    if "error" in box:
        return None, box["error"]
    return box.get("value"), None


def _worker(job_id: str, fn: Callable[..., Any], args, kwargs) -> None:
    with _LOCK:
        job = _JOBS.get(job_id)
        if job:
            job["status"] = "running"
            job["started_at_ms"] = _now_ms()
            job["updated_at_ms"] = _now_ms()
    _publish_depth()
    timeout_s = max(0.01, config.job_timeout_ms() / 1000.0)
    # The job function receives `job_id` so it can call wait_for_idle() and
    # set_progress() at the exact point it is about to touch the GPU.
    value, error = _run_with_timeout(fn, (job_id, *args), kwargs, timeout_s)
    with _LOCK:
        job = _JOBS.get(job_id)
        if job:
            if error:
                job["status"] = "error"
                job["error"] = error
            else:
                job["status"] = "done"
                job["result"] = value
            job["updated_at_ms"] = _now_ms()
        _PENDING["n"] = max(0, _PENDING["n"] - 1)
    _publish_depth()
    _inc("reconstruct_jobs_failed_total" if error else "reconstruct_jobs_completed_total")


def submit(job_type: str, fn: Callable[..., Any], *args, **kwargs) -> str:
    """Submit; returns job_id. Raises QueueFull at capacity. Never blocks."""
    with _LOCK:
        if _PENDING["n"] >= config.queue_max():
            _inc("reconstruct_jobs_rejected_total")
            raise QueueFull(f"queue full ({_PENDING['n']}/{config.queue_max()})")
        job_id = "rjob_" + uuid.uuid4().hex[:16]
        _JOBS[job_id] = {
            "job_id": job_id, "job_type": job_type, "status": "queued",
            "result": None, "error": None, "progress": None, "activity": None,
            "created_at_ms": _now_ms(), "updated_at_ms": _now_ms(),
        }
        _PENDING["n"] += 1
        while len(_JOBS) > _JOBS_MAX:
            oldest = min(_JOBS.items(), key=lambda kv: kv[1]["created_at_ms"])[0]
            if oldest == job_id:
                break
            _JOBS.pop(oldest, None)
    _publish_depth()
    try:
        _executor().submit(_worker, job_id, fn, args, kwargs)
    except Exception as exc:  # noqa: BLE001
        with _LOCK:
            _PENDING["n"] = max(0, _PENDING["n"] - 1)
            j = _JOBS.get(job_id)
            if j:
                j["status"] = "error"
                j["error"] = f"submit_failed: {exc}"
        _publish_depth()
        raise QueueFull(f"executor refused job: {exc}") from exc
    return job_id


def set_progress(job_id: str, stage: str, **fields: Any) -> None:
    """Called from inside a job to expose its current stage on GET /jobs/{id}."""
    with _LOCK:
        job = _JOBS.get(job_id)
        if job and job["status"] in ("running", "queued_waiting_idle"):
            job["status"] = "running"
            job["progress"] = dict(stage=stage, **fields)
            job["updated_at_ms"] = _now_ms()


def get(job_id: str) -> Optional[Dict[str, Any]]:
    with _LOCK:
        job = _JOBS.get(job_id)
        return dict(job) if job else None


def wait(job_id: str, timeout_s: float = 5.0) -> Optional[Dict[str, Any]]:
    """Test helper: poll until terminal or timeout."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        j = get(job_id)
        if j and j["status"] in ("done", "error"):
            return j
        time.sleep(0.01)
    return get(job_id)


def reset() -> None:
    """Test helper: clear jobs + pending counter (does not kill live threads)."""
    with _LOCK:
        _JOBS.clear()
        _PENDING["n"] = 0
    _publish_depth()
