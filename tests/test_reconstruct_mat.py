"""
tests/test_reconstruct_mat.py -- Scan Mat spec parity + metric solve.

  * the shared board spec matches the app's SCAN_MAT_SPEC numbers exactly
  * board_corner_points() equals cv2's CharucoBoard.getChessboardCorners()
  * Umeyama similarity recovers a known (scale, R, t) exactly
  * apply_similarity keeps cameras consistent (centres map as s R C + t and
    the metric projection matrices still reproject the metric corners)
  * END-TO-END: render the ChArUco board through synthetic pinhole cameras
    (cv2 warpPerspective), run the REAL cv2.aruco detector, triangulate in an
    SfM frame that is a scaled/rotated copy of the truth, and recover the
    metric scale within 1 % (known scale in -> scale out)
  * no mat -> metric=False with a reason; object export refusal is the
    pipeline's job (tested in test_reconstruct_jobs)
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pytest

from reconstruct import colmap_runner, mat_solver, mat_spec

cv2 = pytest.importorskip("cv2")
pytest.importorskip("cv2.aruco")


# -- spec parity ----------------------------------------------------------------

def test_mat_spec_matches_app_constant():
    # src/features/site-scan/config.ts::SCAN_MAT_SPEC (app repo) pins the same.
    assert mat_spec.spec() == {
        "squaresX": 7, "squaresY": 5, "squareLengthM": 0.04, "markerLengthM": 0.03,
        "dictionary": "DICT_5X5_100", "version": 1,
    }
    assert abs(mat_spec.BOARD_WIDTH_M - 0.28) < 1e-9
    assert abs(mat_spec.BOARD_HEIGHT_M - 0.20) < 1e-9


def test_board_corner_points_match_cv2():
    board, _ = mat_spec.make_board()
    ours = mat_solver.board_corner_points()
    theirs = np.asarray(board.getChessboardCorners(), float).reshape(-1, 3)
    assert ours.shape == theirs.shape == (24, 3)
    assert np.allclose(ours, theirs, atol=1e-9)


def test_world_frame_is_y_up_and_right_handed():
    R = mat_solver.BOARD_TO_WORLD
    assert abs(np.linalg.det(R) - 1.0) < 1e-12
    # the face-up mat's sky-facing normal is board -z (see mat_solver comment)
    normal = R @ np.array([0.0, 0.0, -1.0])
    assert np.allclose(normal, [0.0, 1.0, 0.0])
    w = mat_solver.world_corner_points()
    assert np.allclose(w[:, 1], 0.0)  # every corner lies on the floor plane y = 0


# -- maths ----------------------------------------------------------------------

def _rot(axis, deg):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    a = np.deg2rad(deg)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def test_umeyama_recovers_similarity():
    rng = np.random.default_rng(3)
    src = rng.normal(size=(30, 3))
    s, R, t = 2.37, _rot([1, 2, 3], 41.0), np.array([0.3, -1.2, 5.0])
    dst = (s * (R @ src.T)).T + t
    s2, R2, t2, rms = mat_solver.solve_similarity(src, dst)
    assert abs(s2 - s) < 1e-9 and np.allclose(R2, R) and np.allclose(t2, t)
    assert rms < 1e-9


def test_quat_to_rot_and_apply_similarity_consistency():
    q = np.array([0.9, 0.1, -0.2, 0.3])
    q /= np.linalg.norm(q)
    Rc = colmap_runner.quat_to_rot(*q)
    assert abs(np.linalg.det(Rc) - 1) < 1e-12 and np.allclose(Rc @ Rc.T, np.eye(3))
    K = np.array([[800.0, 0, 320], [0, 800.0, 240], [0, 0, 1]])
    tc = np.array([0.1, -0.2, 3.0])
    model = {"cameras": {0: (K, Rc, tc)}, "points": np.array([[0.1, 0.2, 2.0], [-0.3, 0.1, 2.5]]),
             "colors": np.zeros((2, 3), np.uint8)}
    s, R, t = 3.1, _rot([0, 1, 0], 25), np.array([1.0, 2.0, 3.0])
    out = colmap_runner.apply_similarity(model, s, R, t)
    C = colmap_runner.camera_centers(model)[0]
    C2 = colmap_runner.camera_centers(out)[0]
    assert np.allclose(C2, s * R @ C + t)
    # projections of corresponding points are identical before/after
    for X, X2 in zip(model["points"], out["points"]):
        p1 = mat_solver.projection_matrix(K, Rc, tc) @ np.append(X, 1)
        p2 = mat_solver.projection_matrix(*out["cameras"][0]) @ np.append(X2, 1)
        assert np.allclose(p1[:2] / p1[2], p2[:2] / p2[2])


# -- end-to-end synthetic render -> real detector -> metric solve -------------

def _look_at(C, target, up=(0, 1, 0)):
    """World->camera rotation for a camera at C looking at target (+z forward)."""
    f = np.asarray(target, float) - C
    f /= np.linalg.norm(f)
    r = np.cross(f, np.asarray(up, float))
    r /= np.linalg.norm(r)
    d = np.cross(r, f)
    # camera axes: x right, y down, z forward
    return np.vstack([r, -d, f])


def _render_view(board_img, K, R, t, size, board_px_to_m):
    """Warp the flat board image into a synthetic camera view."""
    # metric board point (x, y, 0) -> pixel: P_plane = K [r1 r2 t]
    P_plane = K @ np.column_stack([R[:, 0], R[:, 1], t])
    H = P_plane @ board_px_to_m
    view = cv2.warpPerspective(board_img, H, size, flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=180)
    return view


@pytest.mark.parametrize("true_scale", [1.0, 2.5, 0.37])
def test_synthetic_board_scale_recovered_within_1pct(true_scale):
    board, _ = mat_spec.make_board()
    W_px, H_px = 700, 500  # 2.5 px / mm
    board_img = board.generateImage((W_px, H_px), marginSize=0, borderBits=1)

    # pixel -> metric homography from the flat render (ground truth mapping):
    # detect on the flat image and fit against the known corner coordinates.
    flat = mat_solver.detect(board_img)
    assert flat is not None and flat.count >= 20
    corners_m = mat_solver.board_corner_points()[flat.ids][:, :2]
    Hpx2m, _ = cv2.findHomography(flat.corners.astype(np.float32), corners_m.astype(np.float32))

    K = np.array([[1000.0, 0, 640], [0, 1000.0, 480], [0, 0, 1]])
    size = (1280, 960)
    target = np.array([mat_spec.BOARD_WIDTH_M / 2, mat_spec.BOARD_HEIGHT_M / 2, 0.0])
    cams_true = {}
    detections = []
    rng = np.random.default_rng(0)
    for i, (ang, elev) in enumerate([(-40, 55), (-15, 60), (10, 50), (35, 58), (60, 65)]):
        r = 0.9
        # cameras on the -z side: that is where the printed face is visible
        C = target + np.array([r * np.cos(np.deg2rad(ang)) * np.cos(np.deg2rad(elev)),
                               r * np.sin(np.deg2rad(ang)) * np.cos(np.deg2rad(elev)),
                               -r * np.sin(np.deg2rad(elev))])
        R = _look_at(C, target)
        t = -R @ C
        view = _render_view(board_img, K, R, t, size, Hpx2m)
        det = mat_solver.detect(view, frame_idx=i)
        assert det is not None and det.count >= mat_solver.MIN_CORNERS_PER_FRAME, f"view {i}"
        # a little detector noise is real; add a touch more to be honest
        det.corners = det.corners + rng.normal(scale=0.15, size=det.corners.shape)
        detections.append(det)
        cams_true[i] = (K, R, t)

    # The "SfM frame" = truth rotated, translated and scaled by 1/true_scale
    # (SfM is arbitrary up to a similarity). Cameras expressed in that frame:
    R_s, t_s = _rot([0.3, 1.0, 0.2], 73.0), np.array([0.4, -0.9, 1.7])
    cams_sfm = {}
    for i, (Ki, Ri, ti) in cams_true.items():
        C = -Ri.T @ ti
        C_sfm = (R_s @ C) / true_scale + t_s
        R_sfm = Ri @ R_s.T
        cams_sfm[i] = (Ki, R_sfm, -R_sfm @ C_sfm)

    sol = mat_solver.solve(detections, cams_sfm)
    assert sol.metric, sol.reason
    assert sol.mat_frames == 5 and sol.corners_used >= mat_solver.MIN_TRIANGULATED_CORNERS
    assert abs(sol.scale - true_scale) / true_scale < 0.01, (sol.scale, true_scale)
    assert sol.rms_fit_m < 0.003 and sol.rms_reproj_px < 2.0
    assert sol.confidence > 0.6
    # Gravity: the solved frame puts the sky-facing normal (-z board) on +Y.
    up_sfm = R_s @ np.array([0, 0, -1.0])
    assert np.allclose(sol.rotation @ up_sfm, [0, 1, 0], atol=0.02)
    # Origin: the board origin (corner of the first square) lands near (0,0,0).
    origin_sfm = (R_s @ np.zeros(3)) / true_scale + t_s
    assert np.linalg.norm(sol.apply(origin_sfm[None])[0]) < 0.005
    js = sol.to_json()
    assert js["metric"] is True and len(js["rotation"]) == 3


def test_no_mat_means_not_metric():
    blank = np.full((480, 640), 128, np.uint8)
    assert mat_solver.detect(blank) is None
    sol = mat_solver.solve([], {})
    assert sol.metric is False and sol.reason == "mat_not_detected"
    # detections without any registered camera -> not registered
    d = mat_solver.MatDetection(frame_idx=0, ids=np.arange(8), corners=np.zeros((8, 2)))
    sol = mat_solver.solve([d], {})
    assert sol.metric is False and sol.reason == "mat_not_registered"


def test_detect_paths_reads_from_disk(tmp_path):
    board, _ = mat_spec.make_board()
    img = board.generateImage((700, 500), marginSize=40, borderBits=1)
    p = tmp_path / "frame_00000.jpg"
    cv2.imwrite(str(p), img)
    blank = tmp_path / "frame_00001.jpg"
    cv2.imwrite(str(blank), np.full((500, 700), 128, np.uint8))
    dets = mat_solver.detect_paths([str(p), str(blank)])
    assert [d.frame_idx for d in dets] == [0]
