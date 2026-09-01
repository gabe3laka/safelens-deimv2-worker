"""
tests/test_reconstruct_mesher.py -- GLB size budget, crop bounds, object spec,
the COLMAP TXT parser, MultiSet submission modes and the Scan Mat generator.

All CPU / default-image safe: open3d is NOT required (the budget loop and
bounds are pure; the open3d calls are exercised only when open3d is present).
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pytest

from reconstruct import colmap_runner, mesher, multiset_submit
from reconstruct import config as rconfig


# -- size budget (pure) --------------------------------------------------------

def test_shrink_until_under_budget_converges():
    """Fake exporter: bytes ~ 100 * triangles. Budget 20 MB -> ~200k tris."""
    state = {"tris": 2_000_000}

    def export():
        return state["tris"] * 100

    def simplify(target):
        state["tris"] = target
        return target

    budget = 20 * 1024 * 1024
    out = mesher.shrink_until_under_budget(export, simplify, state["tris"], budget)
    assert out["under_budget"] is True
    assert out["bytes"] <= budget
    assert out["iterations"] >= 1
    # it should not overshoot into uselessness (margin keeps ~90% of budget)
    assert out["bytes"] > budget * 0.5


def test_shrink_gives_up_after_max_iters():
    # exporter never shrinks and the mesh refuses to simplify below 5000 tris
    out = mesher.shrink_until_under_budget(lambda: 10**9, lambda _t: 5000,
                                           2_000_000, 1000, max_iters=3)
    assert out["under_budget"] is False and out["iterations"] == 3
    # ...and it also stops once simplification bottoms out at the triangle floor
    out = mesher.shrink_until_under_budget(lambda: 10**9, lambda t: t // 2,
                                           2_000_000, 1000, max_iters=3)
    assert out["under_budget"] is False and out["triangles"] <= 1000


def test_next_triangle_target_monotone():
    t = mesher.next_triangle_target(1_000_000, 40 * 1024 * 1024, 20 * 1024 * 1024)
    assert 1000 <= t < 1_000_000
    assert mesher.next_triangle_target(0, 0, 100) >= 1000


# -- bounds + object spec ------------------------------------------------------

def test_scan_bounds_site_follows_camera_path():
    cams = np.array([[0, 1.6, 0], [4, 1.6, 0], [4, 1.6, 6], [0, 1.6, 6]], float)
    pts = np.vstack([np.random.default_rng(0).uniform([-1, -0.1, -1], [5, 3, 7], (500, 3))])
    lo, hi = mesher.scan_bounds(pts, cams, scan_type="site", pad_m=1.0)
    assert lo[0] <= -1 and hi[0] >= 5 and lo[2] <= -1 and hi[2] >= 7
    assert lo[1] <= 0.0 and hi[1] >= 2.6


def test_scan_bounds_object_is_box_around_orbit():
    cams = np.array([[2 + np.cos(a), 1.5, 2 + np.sin(a)] for a in np.linspace(0, 6.28, 30)])
    lo, hi = mesher.scan_bounds(np.zeros((0, 3)), cams, scan_type="object", object_radius_m=4.0)
    assert np.allclose((lo[0] + hi[0]) / 2, 2, atol=0.1)
    assert lo[1] == -0.2
    with pytest.raises(mesher.MeshError):
        mesher.scan_bounds(np.zeros((0, 3)), np.zeros((0, 3)), scan_type="site")


def test_crop_points_filters_outside():
    pts = np.array([[0, 0, 0], [10, 0, 0], [1, 1, 1]], float)
    cols = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], np.uint8)
    out, c = mesher.crop_points(pts, cols, np.array([-1, -1, -1]), np.array([2, 2, 2]))
    assert len(out) == 2 and c.tolist() == [[1, 2, 3], [7, 8, 9]]


def test_object_dimensions_spec():
    ok, longest = mesher.object_dimensions_ok(np.array([0.5, 1.2, 0.4]))
    assert ok and longest == 1.2
    assert not mesher.object_dimensions_ok(np.array([0.1, 0.1, 0.2]))[0]   # < 0.3 m
    assert not mesher.object_dimensions_ok(np.array([8.0, 1.0, 1.0]))[0]   # > 7.5 m
    assert rconfig.glb_max_bytes() == 20 * 1024 * 1024


# -- COLMAP TXT parser ---------------------------------------------------------

def test_parse_txt_model_roundtrip(tmp_path):
    (tmp_path / "cameras.txt").write_text(
        "# comment\n"
        "1 PINHOLE 1280 960 1000.0 1000.0 640.0 480.0\n")
    (tmp_path / "images.txt").write_text(
        "# comment\n"
        "1 1 0 0 0 0.1 -0.2 3.0 1 frame_00007.jpg\n"
        "100.0 200.0 5\n"
        "2 0.9238795 0 0.3826834 0 0.5 0.0 2.0 1 frame_00012.jpg\n"
        "\n"
        "3 1 0 0 0 0 0 1 1 not_a_frame.png\n"
        "\n")
    (tmp_path / "points3D.txt").write_text(
        "# comment\n"
        "7 1.0 2.0 3.0 255 128 0 0.5 1 0\n"
        "9 -1.0 0.5 2.0 10 20 30 0.4 1 0\n")
    m = colmap_runner.parse_txt_model(str(tmp_path))
    assert sorted(m["cameras"]) == [7, 12]          # non-frame names skipped
    K, R, t = m["cameras"][7]
    assert K[0, 0] == 1000.0 and np.allclose(R, np.eye(3)) and np.allclose(t, [0.1, -0.2, 3.0])
    K2, R2, _ = m["cameras"][12]
    assert abs(np.rad2deg(np.arccos((np.trace(R2) - 1) / 2)) - 45.0) < 1e-4
    assert m["points"].shape == (2, 3) and m["colors"].dtype == np.uint8
    assert m["registered"] == 2
    assert colmap_runner.frame_index_from_name("a/b/frame_00042.JPEG") == 42
    assert colmap_runner.frame_index_from_name("whatever.jpg") is None


def test_forbidden_features_guard():
    with pytest.raises(colmap_runner.ReconstructionError):
        colmap_runner._assert_licence_safe("SuperPoint")
    colmap_runner._assert_licence_safe("aliked", "lightglue", "sift")
    assert colmap_runner.PREFERRED_FEATURE == "aliked"
    assert colmap_runner.PREFERRED_MATCHER == "lightglue"
    assert "superpoint" in colmap_runner.FORBIDDEN_FEATURES


# -- MultiSet submission -------------------------------------------------------

def test_multiset_manual_mode_stores_and_links(tmp_path, monkeypatch):
    monkeypatch.setenv("RECONSTRUCT_ARTIFACT_ROOT", str(tmp_path / "artifacts"))
    monkeypatch.delenv("MULTISET_INGEST_MODE", raising=False)
    src = tmp_path / "site_x.ply"
    src.write_bytes(b"ply-data")
    out = multiset_submit.submit("site", str(src), "site_x.ply", metric=True)
    assert out["provider_mode"] == "manual"
    assert out["artifact_url"] == "/capture/artifacts/site_x.ply"
    assert out["map_code"] is None and out["object_anchor_id"] is None
    assert out["submission"]["status"] == "manual_pending"
    assert (tmp_path / "artifacts" / "site_x.ply").read_bytes() == b"ply-data"
    # absolute base URL when configured
    monkeypatch.setenv("RECONSTRUCT_ARTIFACT_BASE_URL", "https://w.example")
    assert multiset_submit.artifact_url_for("a.glb") == "https://w.example/capture/artifacts/a.glb"


def test_multiset_api_mode_is_a_safe_stub(tmp_path, monkeypatch):
    monkeypatch.setenv("RECONSTRUCT_ARTIFACT_ROOT", str(tmp_path / "artifacts"))
    src = tmp_path / "obj.glb"
    src.write_bytes(b"glb")
    out = multiset_submit.submit("object", str(src), "obj.glb", metric=True, mode="api")
    assert out["submission"]["status"] == "pending_api"       # no credentials
    monkeypatch.setenv("MULTISET_CLIENT_ID", "id")
    monkeypatch.setenv("MULTISET_CLIENT_SECRET", "sec")
    out = multiset_submit.submit("object", str(src), "obj.glb", metric=True, mode="api")
    assert out["submission"]["status"] == "pending_api"       # stub, never raises
    out = multiset_submit.submit("object", str(src), "obj.glb", metric=False, mode="api")
    assert out["submission"]["status"] == "refused"           # unscaled never submitted


# -- Scan Mat generator --------------------------------------------------------

def test_generate_scan_mat_renders_a_detectable_board(tmp_path):
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("cv2.aruco")
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import generate_scan_mat
    page = generate_scan_mat.render("A3", dpi=100)  # small render keeps the test fast
    assert page.ndim == 2 and page.dtype == np.uint8
    from reconstruct import mat_solver
    det = mat_solver.detect(page)
    assert det is not None and det.count == 24      # every ChArUco corner found
    out = tmp_path / "mat.png"
    assert generate_scan_mat.main(["--out", str(out), "--paper", "A3", "--dpi", "100"]) == 0
    assert out.exists() and cv2.imread(str(out)) is not None


# -- open3d path (skipped in the default image) --------------------------------

def test_open3d_mesh_pipeline_if_available():
    o3d = pytest.importorskip("open3d")
    rng = np.random.default_rng(1)
    # a noisy 1m cube shell around the origin
    pts = rng.uniform(-0.5, 0.5, (4000, 3))
    pts /= np.maximum(np.abs(pts).max(axis=1, keepdims=True) / 0.5, 1e-9)
    lo, hi = np.array([-1, -1, -1.0]), np.array([1, 1, 1.0])
    mesh = mesher.build_mesh(pts, None, lo, hi, depth=6)
    assert len(mesh.triangles) > 0
    mesh = mesher.floor_to_origin(mesh)
    v = np.asarray(mesh.vertices)
    assert abs(v[:, 1].min()) < 1e-6
