"""
tests/test_reconstruct_jobs.py -- job pool + GPU idle guard ("monitoring wins").

  * jobs run on their own bounded pool: queue cap -> QueueFull, hard timeout
    -> structured job error, results stored and fetchable
  * the pool is REALLY separate from the agentic_cpu pool
  * idle guard: recent /detect traffic (worker_runtime counter), ws frames,
    active risk-tracker sessions, or an in-flight GPU reasoner job -> busy;
    quiet metrics -> idle; RECONSTRUCT_ALLOW_WHILE_LIVE=true bypasses
  * wait_for_idle(): a queued job sits in `queued_waiting_idle` while live
    monitoring is active and proceeds when the guard clears; waiting past
    RECONSTRUCT_IDLE_WAIT_MAX_S -> IdleWaitTimeout -> job error via
    pipeline.run_job_safe
  * pipeline.run_job_safe: object scan without a mat -> job completes with
    metric=false and object export refused
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT))

import pytest

import worker_runtime as runtime
from reconstruct import config as rconfig
from reconstruct import idle_guard, jobs, pipeline


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    monkeypatch.setenv("SCAN_ROOT", str(tmp_path / "scans"))
    for var in ("RECONSTRUCT_ALLOW_WHILE_LIVE", "RECONSTRUCT_IDLE_WINDOW_S",
                "RECONSTRUCT_QUEUE_MAX", "RECONSTRUCT_JOB_TIMEOUT_MS",
                "RECONSTRUCT_IDLE_POLL_S", "RECONSTRUCT_IDLE_WAIT_MAX_S"):
        monkeypatch.delenv(var, raising=False)
    jobs.reset()
    idle_guard.reset()
    runtime.reset_metrics()
    try:  # other suites leave live tracker sessions behind -- clear them
        import risk.tracking as tracking
        tracking.reset()
    except Exception:  # noqa: BLE001
        pass
    yield
    jobs.reset()
    idle_guard.reset()
    runtime.reset_metrics()


# -- pool ----------------------------------------------------------------------

def test_job_runs_and_stores_result():
    job_id = jobs.submit("t", lambda jid: {"ok": True, "jid": jid})
    job = jobs.wait(job_id, 5.0)
    assert job["status"] == "done"
    assert job["result"] == {"ok": True, "jid": job_id}


def test_queue_cap_raises_queue_full(monkeypatch):
    monkeypatch.setenv("RECONSTRUCT_QUEUE_MAX", "2")
    release = threading.Event()
    ids = [jobs.submit("t", lambda _jid: release.wait(5)) for _ in range(2)]
    with pytest.raises(jobs.QueueFull):
        jobs.submit("t", lambda _jid: None)
    release.set()
    for jid in ids:
        assert jobs.wait(jid, 5.0)["status"] == "done"


def test_job_timeout_is_structured_error(monkeypatch):
    monkeypatch.setenv("RECONSTRUCT_JOB_TIMEOUT_MS", "50")
    job_id = jobs.submit("t", lambda _jid: time.sleep(2))
    job = jobs.wait(job_id, 5.0)
    assert job["status"] == "error" and job["error"] == "job_timeout"


def test_pool_is_separate_from_agent_pool():
    import agentic_cpu.jobs as ajobs
    assert jobs._executor() is not ajobs._executor()
    assert jobs._JOBS is not ajobs._JOBS
    job_id = jobs.submit("t", lambda _jid: 1)
    jobs.wait(job_id, 5.0)
    assert ajobs.get(job_id) is None  # never leaks into the agent store
    # and the config defaults match the spec
    assert rconfig.max_inflight() == 1
    assert rconfig.job_timeout_ms() == 2_700_000


def test_progress_is_exposed():
    def body(jid):
        jobs.set_progress(jid, "sfm", stage_detail="matching")
        return {"done": True}
    job_id = jobs.submit("t", body)
    job = jobs.wait(job_id, 5.0)
    assert job["status"] == "done"
    assert job["progress"] == {"stage": "sfm", "stage_detail": "matching"}


# -- idle guard ----------------------------------------------------------------

def test_idle_guard_quiet_metrics_mean_idle():
    assert idle_guard.gpu_available() is True
    a = idle_guard.activity()
    assert a["live"] is False and a["tracker_sessions"] == 0


def test_idle_guard_detect_traffic_means_busy(monkeypatch):
    monkeypatch.setenv("RECONSTRUCT_IDLE_WINDOW_S", "5")
    idle_guard.activity()                      # seed the counter baseline
    runtime.inc("detect_requests_total")       # a /detect request lands
    a = idle_guard.activity()
    assert a["detect_recent"] is True and a["live"] is True
    assert idle_guard.gpu_available() is False
    # ...and clears once the window passes (simulate by shrinking the window)
    monkeypatch.setenv("RECONSTRUCT_IDLE_WINDOW_S", "1")
    time.sleep(1.05)
    assert idle_guard.gpu_available() is True


def test_idle_guard_tracker_sessions_mean_busy(monkeypatch):
    monkeypatch.setattr("reconstruct.idle_guard._tracker_sessions", lambda: 2)
    a = idle_guard.activity()
    assert a["tracker_sessions"] == 2 and a["live"] is True


def test_idle_guard_gpu_reasoner_means_busy(monkeypatch):
    monkeypatch.setattr("reconstruct.idle_guard._gpu_reasoner_inflight", lambda: 1)
    assert idle_guard.gpu_available() is False


def test_allow_while_live_bypasses_guard(monkeypatch):
    monkeypatch.setattr("reconstruct.idle_guard._tracker_sessions", lambda: 3)
    assert idle_guard.gpu_available() is False
    monkeypatch.setenv("RECONSTRUCT_ALLOW_WHILE_LIVE", "true")
    assert idle_guard.gpu_available() is True


def test_job_waits_in_queued_waiting_idle_until_guard_clears(monkeypatch):
    busy = {"v": True}
    monkeypatch.setattr("reconstruct.idle_guard.gpu_available", lambda now=None: not busy["v"])

    def body(jid):
        waited = jobs.wait_for_idle(jid, poll_s=0.02, max_wait_s=5)
        return {"waited_s": waited}

    job_id = jobs.submit("t", body)
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        if jobs.get(job_id)["status"] == "queued_waiting_idle":
            break
        time.sleep(0.01)
    assert jobs.get(job_id)["status"] == "queued_waiting_idle"
    busy["v"] = False  # monitoring stopped -> the job proceeds
    job = jobs.wait(job_id, 5.0)
    assert job["status"] == "done" and job["result"]["waited_s"] > 0


def test_wait_for_idle_times_out_to_structured_job_error(monkeypatch):
    monkeypatch.setattr("reconstruct.idle_guard.gpu_available", lambda now=None: False)
    meta = {"session_id": "s", "type": "site",
            "frames": [{"file": "frame_00000.jpg"}, {"file": "frame_00001.jpg"}],
            "dir": "/nonexistent"}
    monkeypatch.setattr("reconstruct.jobs.wait_for_idle",
                        lambda jid, **kw: (_ for _ in ()).throw(jobs.IdleWaitTimeout("gpu busy")))
    monkeypatch.setattr("reconstruct.pipeline.config.use_gpu", lambda: True)
    monkeypatch.setattr("reconstruct.mat_solver.detect_paths", lambda paths, **kw: [])
    monkeypatch.setattr("reconstruct.sessions.frame_paths", lambda sid: [])
    monkeypatch.setattr("reconstruct.sessions.remove", lambda sid: None)
    result = pipeline.run_job_safe("rjob_x", meta)
    assert result["status"] == "error" and result["error"].startswith("gpu_busy")
    assert result["frame_count"] == 2 and result["scan_type"] == "site"


# -- pipeline: unscaled object refusal ----------------------------------------

def test_object_without_mat_completes_but_refuses_export(monkeypatch, tmp_path):
    meta = {"session_id": "s2", "type": "object",
            "frames": [{"file": "frame_00000.jpg"}] * 45, "dir": str(tmp_path)}
    monkeypatch.setattr("reconstruct.sessions.frame_paths", lambda sid: [])
    monkeypatch.setattr("reconstruct.sessions.remove", lambda sid: None)
    monkeypatch.setattr("reconstruct.pipeline.config.use_gpu", lambda: False)
    monkeypatch.setattr("reconstruct.mat_solver.detect_paths", lambda paths, **kw: [])
    fake_model = {"cameras": {i: None for i in range(40)}, "points": [], "colors": [],
                  "registered": 40, "total": 45, "model_dir": str(tmp_path)}
    monkeypatch.setattr("reconstruct.colmap_runner.run_sparse",
                        lambda *a, **k: fake_model)
    result = pipeline.run_job_safe("rjob_y", meta)
    assert result["status"] == "done"           # the job still completes...
    assert result["metric"] is False            # ...flagged unscaled...
    assert result["artifact_url"] is None       # ...and the export is refused
    assert result["error"] == "object_export_refused_unscaled"
    assert result["mat"]["reason"] == "mat_not_detected"
