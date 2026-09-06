"""
tests/test_reconstruct_routes.py -- /capture/* capture sessions + gating.

CPU-only, no COLMAP/open3d needed. Covers:
  * committed default (RECONSTRUCT_ENABLED unset) -> 501 reconstruct_disabled
    on every /capture/* route except /capture/health
  * enabled but reconstruction deps missing -> finish / reconstruct/status 501
  * session lifecycle: start -> frame (multipart AND raw) -> finish 422 below
    the minimum -> 202 + job_id (deps mocked) -> GET /capture/jobs/{id}
  * frame cap + total-bytes cap + per-frame cap + non-JPEG rejection
  * the shared-secret middleware applies to /capture/* like /build/*
  * /scan (vision) is untouched and /detect still answers
  * importing the package never pulls torch/cv2/open3d/pycolmap
"""

from __future__ import annotations

import io
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT))

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("pydantic")

import reconstruct
from reconstruct import config as rconfig
from reconstruct import jobs, sessions

JPEG_MAGIC = b"\xff\xd8\xff\xe0" + b"\x00" * 60 + b"\xff\xd9"


def _jpeg(n_bytes: int = 200) -> bytes:
    return JPEG_MAGIC[:4] + b"\x00" * max(0, n_bytes - 6) + b"\xff\xd9"


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    monkeypatch.setenv("SCAN_ROOT", str(tmp_path / "scans"))
    monkeypatch.setenv("RECONSTRUCT_ARTIFACT_ROOT", str(tmp_path / "artifacts"))
    monkeypatch.delenv("RECONSTRUCT_ENABLED", raising=False)
    monkeypatch.delenv("WORKER_SHARED_SECRET", raising=False)
    monkeypatch.delenv("SCAN_MIN_FRAMES", raising=False)
    monkeypatch.delenv("SCAN_MAX_FRAMES_OBJECT", raising=False)
    monkeypatch.delenv("SCAN_MAX_SESSION_MB", raising=False)
    reconstruct.reset_all()
    yield
    reconstruct.reset_all()


@pytest.fixture()
def server_mod(monkeypatch):
    import importlib
    monkeypatch.setenv("SKIP_WARMUP", "true")
    monkeypatch.setenv("AUTO_WARMUP", "false")
    if "server" in sys.modules:
        del sys.modules["server"]
    return importlib.import_module("server")


@pytest.fixture()
def client(server_mod):
    from fastapi.testclient import TestClient
    with TestClient(server_mod.app) as c:
        yield c


def _multipart(session_id: str, data: bytes, **fields):
    files = {"frame": ("frame_00000.jpg", io.BytesIO(data), "image/jpeg")}
    form = {"session_id": session_id, **{k: str(v) for k, v in fields.items()}}
    return {"files": files, "data": form}


# -- committed default: OFF ----------------------------------------------------

def test_default_off_returns_501_everywhere_but_health(client):
    r = client.get("/capture/health")
    assert r.status_code == 200
    body = r.json()
    assert body["enabled"] is False and body["layer"] == "reconstruct"

    for method, path, kw in [
        ("post", "/capture/session/start", {"json": {"type": "site"}}),
        ("post", "/capture/session/frame", _multipart("x", _jpeg())),
        ("post", "/capture/session/finish", {"json": {"session_id": "x"}}),
        ("get", "/capture/jobs/rjob_x", {}),
        ("get", "/capture/reconstruct/status", {}),
        ("get", "/capture/artifacts/a.glb", {}),
    ]:
        r = getattr(client, method)(path, **kw)
        assert r.status_code == 501, (path, r.status_code, r.text)
        assert r.json()["error"] == "reconstruct_disabled"
        assert r.json()["reason"] == "flag_off"


def test_enabled_without_deps_501_on_reconstruct_routes(client, monkeypatch):
    monkeypatch.setenv("RECONSTRUCT_ENABLED", "true")
    monkeypatch.setattr("reconstruct.pipeline.deps_available", lambda: False)
    r = client.get("/capture/reconstruct/status")
    assert r.status_code == 501 and r.json()["reason"] == "deps_missing"
    # capture upload still works so the mobile flow can be exercised...
    sid = client.post("/capture/session/start", json={"type": "site"}).json()["session_id"]
    assert client.post("/capture/session/frame", **_multipart(sid, _jpeg())).status_code == 200
    # ...but finishing (which needs the reconstruction stack) is refused.
    monkeypatch.setenv("SCAN_MIN_FRAMES", "1")
    r = client.post("/capture/session/finish", json={"session_id": sid})
    assert r.status_code == 501 and r.json()["reason"] == "deps_missing"


# -- session lifecycle ---------------------------------------------------------

def test_session_lifecycle_multipart_and_raw(client, monkeypatch):
    monkeypatch.setenv("RECONSTRUCT_ENABLED", "true")
    monkeypatch.setenv("SCAN_MIN_FRAMES", "3")
    monkeypatch.setattr("reconstruct.pipeline.deps_available", lambda: True)
    monkeypatch.setattr("reconstruct.pipeline.run_job_safe",
                        lambda job_id, meta: {"status": "done", "metric": True,
                                              "artifact_url": "/capture/artifacts/x.ply",
                                              "map_code": None, "object_anchor_id": None,
                                              "mat_frames": 3, "reproj_error": 0.4,
                                              "frame_count": len(meta["frames"])})

    r = client.post("/capture/session/start", json={"type": "object"})
    assert r.status_code == 200
    s = r.json()
    sid = s["session_id"]
    assert s["type"] == "object" and s["max_frames"] == rconfig.max_frames_object()
    assert s["min_frames"] == 3

    # multipart with tags
    r = client.post("/capture/session/frame",
                    **_multipart(sid, _jpeg(), seq=0, ts=1.5, heading_deg=12.5, pitch_deg=-3))
    assert r.status_code == 200, r.text
    assert r.json()["frame_count"] == 1
    # raw image/jpeg body with query params
    r = client.post(f"/capture/session/frame?session_id={sid}&seq=1&heading_deg=20",
                    content=_jpeg(), headers={"content-type": "image/jpeg"})
    assert r.status_code == 200 and r.json()["frame_count"] == 2

    # below the minimum -> 422 too_few_frames
    r = client.post("/capture/session/finish", json={"session_id": sid})
    assert r.status_code == 422 and r.json()["error"] == "too_few_frames"
    assert r.json()["min"] == 3 and r.json()["frame_count"] == 2

    r = client.post("/capture/session/frame", **_multipart(sid, _jpeg(), seq=2))
    assert r.status_code == 200
    r = client.post("/capture/session/finish", json={"session_id": sid})
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    assert job_id.startswith("rjob_") and r.json()["frame_count"] == 3

    # frames after finish are refused; second finish reports the job id
    assert client.post("/capture/session/frame", **_multipart(sid, _jpeg())).status_code == 409
    r = client.post("/capture/session/finish", json={"session_id": sid})
    assert r.status_code == 409 and r.json()["job_id"] == job_id

    job = jobs.wait(job_id, 5.0)
    assert job["status"] == "done"
    r = client.get(f"/capture/jobs/{job_id}")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "done" and body["result"]["metric"] is True
    assert body["result"]["frame_count"] == 3
    assert client.get("/capture/jobs/rjob_nope").status_code == 404


def test_frame_caps_and_validation(client, monkeypatch):
    monkeypatch.setenv("RECONSTRUCT_ENABLED", "true")
    monkeypatch.setenv("SCAN_MAX_FRAMES_OBJECT", "3")
    sid = client.post("/capture/session/start", json={"type": "object"}).json()["session_id"]
    for _ in range(3):
        assert client.post("/capture/session/frame", **_multipart(sid, _jpeg())).status_code == 200
    r = client.post("/capture/session/frame", **_multipart(sid, _jpeg()))
    assert r.status_code == 429 and r.json()["error"] == "frame_cap_reached"
    assert r.json()["max_frames"] == 3

    # non-JPEG payload
    sid2 = client.post("/capture/session/start", json={"type": "site"}).json()["session_id"]
    r = client.post("/capture/session/frame", **_multipart(sid2, b"PNG\x89 not a jpeg"))
    assert r.status_code == 415 and r.json()["error"] == "not_jpeg"
    # unknown session / bad type
    assert client.post("/capture/session/frame", **_multipart("nope", _jpeg())).status_code == 404
    r = client.post("/capture/session/start", json={"type": "room"})
    assert r.status_code == 400 and r.json()["error"] == "invalid_type"
    # missing frame part
    r = client.post("/capture/session/frame", data={"session_id": sid2}, files={"other": ("a.txt", b"x")})
    assert r.status_code == 400 and r.json()["error"] == "missing_frame"


def test_session_total_bytes_cap(monkeypatch):
    monkeypatch.setenv("RECONSTRUCT_ENABLED", "true")
    monkeypatch.setenv("SCAN_MAX_SESSION_MB", "1")
    s = sessions.start("site")
    sid = s["session_id"]
    half_mb = _jpeg(512 * 1024)
    assert sessions.add_frame(sid, half_mb)["bytes_total"] == len(half_mb)
    assert sessions.add_frame(sid, half_mb)["frame_count"] == 2
    with pytest.raises(sessions.SessionError) as ei:
        sessions.add_frame(sid, _jpeg(64))
    assert ei.value.code == "session_bytes_cap_reached" and ei.value.status == 413
    # per-frame cap
    monkeypatch.setenv("SCAN_MAX_FRAME_BYTES", "100")
    with pytest.raises(sessions.SessionError) as ei:
        sessions.add_frame(sid, _jpeg(200))
    assert ei.value.code == "frame_too_large"


def test_finish_queue_full_unfreezes_session(client, monkeypatch):
    monkeypatch.setenv("RECONSTRUCT_ENABLED", "true")
    monkeypatch.setenv("SCAN_MIN_FRAMES", "1")
    monkeypatch.setattr("reconstruct.pipeline.deps_available", lambda: True)

    def _boom(*_a, **_k):
        raise jobs.QueueFull("full")
    monkeypatch.setattr("reconstruct.jobs.submit", _boom)
    sid = client.post("/capture/session/start", json={"type": "site"}).json()["session_id"]
    client.post("/capture/session/frame", **_multipart(sid, _jpeg()))
    r = client.post("/capture/session/finish", json={"session_id": sid})
    assert r.status_code == 429 and r.json()["error"] == "queue_full"
    # the session is retryable (not frozen) after a refused submission
    assert sessions.get(sid)["finished"] is False


# -- hardening + non-collision ------------------------------------------------

def test_shared_secret_applies_to_capture_routes(monkeypatch, server_mod):
    monkeypatch.setenv("WORKER_SHARED_SECRET", "s3cret")
    monkeypatch.setenv("RECONSTRUCT_ENABLED", "true")
    from fastapi.testclient import TestClient
    with TestClient(server_mod.app) as c:
        r = c.post("/capture/session/start", json={"type": "site"})
        assert r.status_code == 401
        r = c.post("/capture/session/start", json={"type": "site"},
                   headers={"x-worker-secret": "s3cret"})
        assert r.status_code == 200
        assert c.get("/capture/health", headers={"x-worker-secret": "s3cret"}).status_code == 200


def test_vision_scan_and_detect_untouched(client):
    """POST /scan is vision's; /capture/* never collides. /detect still
    answers its usual cold-model contract."""
    r = client.post("/scan", json={})
    assert r.status_code != 404  # vision's /scan still routes (400/503 on empty body)
    r = client.post("/capture/session/start", json={"type": "site"})
    assert r.status_code == 501  # ours, gated -- a different route entirely
    r = client.post("/detect", json={"image_b64": ""})
    assert r.status_code in (400, 503)
    assert "error" in r.json()


def test_package_import_is_light():
    probe = "\n".join([
        "import sys",
        f"sys.path.insert(0, {str(REPO_ROOT)!r})",
        "import reconstruct",
        "from reconstruct import config, sessions, jobs, idle_guard, mat_spec, router, pipeline",
        "r = reconstruct.get_router()",
        "assert any(route.path == '/health' for route in r.routes)",
        "forbidden = ['torch', 'torchvision', 'ultralytics', 'cv2', 'open3d', 'pycolmap', 'trimesh']",
        "leaked = sorted(m for m in forbidden if m in sys.modules)",
        "print('LEAKED:' + ','.join(leaked))",
        "sys.exit(1 if leaked else 0)",
    ])
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_debug_state_and_health_still_work(client):
    assert client.get("/health").status_code == 200
    r = client.get("/debug/state")
    assert r.status_code == 200
