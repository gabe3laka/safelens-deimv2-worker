"""
reconstruct/mat_solver.py -- metric scale, gravity and origin from the Scan Mat.

The printed ChArUco board (reconstruct/mat_spec.py) is the ONLY metric
reference: no LiDAR, no ARKit. Pipeline:

  1. detect()            -- cv2.aruco ChArUco corners + ids per keyframe (CPU)
  2. triangulate()       -- for frames COLMAP registered, DLT-triangulate each
                            corner id across views in the SfM frame
  3. solve_similarity()  -- Umeyama similarity (scale s, rotation R,
                            translation t) mapping SfM-frame corners onto the
                            board's metric coordinates, re-expressed with the
                            board normal as +Y (gravity up) and the board
                            origin as world origin
  4. reproject()         -- RMS reprojection error of the fit (quality gate)

If the mat is never detected (or < MIN_CORNERS triangulate) the solver returns
`metric=False`; the caller still finishes the job but flags the result and
refuses object exports (an unscaled object anchor is worse than none).

numpy-only maths; cv2 is imported lazily inside detect() so importing this
module never requires OpenCV (unit tests for the maths run anywhere).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import mat_spec

MIN_CORNERS_PER_FRAME = 6
MIN_TRIANGULATED_CORNERS = 4
MIN_VIEWS_PER_CORNER = 2
MAX_RMS_REPROJ_PX = 4.0

# Board frame -> world frame with +Y up (gravity), det=+1.
#
# Convention (verified empirically in tests/test_reconstruct_mat.py): fitting
# cv2's detected ChArUco corners against CharucoBoard.getChessboardCorners()
# places any camera that can SEE the printed face on the board frame's -z
# side. A mat lying face-up on the floor therefore has its +z pointing INTO
# the floor, and "up" (board normal toward the cameras/sky) is -z:
#   (x, y, z) -> (x, -z, y)   [rotation about X by +90 deg]
BOARD_TO_WORLD = np.array([[1.0, 0.0, 0.0],
                           [0.0, 0.0, -1.0],
                           [0.0, 1.0, 0.0]])


@dataclass
class MatDetection:
    frame_idx: int
    ids: np.ndarray            # (N,) int  charuco corner ids
    corners: np.ndarray        # (N, 2) float image points (px)

    @property
    def count(self) -> int:
        return int(len(self.ids))


@dataclass
class MatSolution:
    metric: bool
    scale: float = 1.0
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))
    translation: np.ndarray = field(default_factory=lambda: np.zeros(3))
    rms_reproj_px: Optional[float] = None
    rms_fit_m: Optional[float] = None
    mat_frames: int = 0
    corners_used: int = 0
    confidence: float = 0.0
    reason: Optional[str] = None

    def matrix(self) -> np.ndarray:
        """4x4 similarity: X_world = scale * R @ X_sfm + t."""
        m = np.eye(4)
        m[:3, :3] = self.scale * self.rotation
        m[:3, 3] = self.translation
        return m

    def apply(self, pts: np.ndarray) -> np.ndarray:
        return (self.scale * (self.rotation @ np.asarray(pts, float).T)).T + self.translation

    def to_json(self) -> Dict[str, Any]:
        return {
            "metric": self.metric, "scale": float(self.scale),
            "rotation": self.rotation.tolist(), "translation": self.translation.tolist(),
            "rms_reproj_px": self.rms_reproj_px, "rms_fit_m": self.rms_fit_m,
            "mat_frames": self.mat_frames, "corners_used": self.corners_used,
            "confidence": self.confidence, "reason": self.reason,
        }


# -- board geometry -------------------------------------------------------------

def board_corner_points() -> np.ndarray:
    """(N, 3) metric coordinates of every ChArUco (chessboard) corner in the
    board frame, indexed by charuco id. Computed from the spec (no cv2) so the
    maths is testable anywhere; matches cv2 CharucoBoard.getChessboardCorners()."""
    nx, ny = mat_spec.SQUARES_X - 1, mat_spec.SQUARES_Y - 1
    pts = []
    for j in range(ny):
        for i in range(nx):
            pts.append([(i + 1) * mat_spec.SQUARE_LENGTH_M,
                        (j + 1) * mat_spec.SQUARE_LENGTH_M, 0.0])
    return np.asarray(pts, float)


def world_corner_points() -> np.ndarray:
    """Board corners expressed in the +Y-up world frame (origin = board origin)."""
    return (BOARD_TO_WORLD @ board_corner_points().T).T


# -- detection (cv2, lazy) -----------------------------------------------------

_DETECTOR_CACHE: Dict[str, Any] = {}


def _detector():
    if "det" not in _DETECTOR_CACHE:
        import cv2
        board, dictionary = mat_spec.make_board()
        aruco = cv2.aruco
        if hasattr(aruco, "CharucoDetector"):
            _DETECTOR_CACHE["det"] = ("new", aruco.CharucoDetector(board))
        else:  # pragma: no cover -- OpenCV < 4.7
            _DETECTOR_CACHE["det"] = ("legacy", (board, dictionary))
    return _DETECTOR_CACHE["det"]


def detect(image_bgr: np.ndarray, frame_idx: int = 0) -> Optional[MatDetection]:
    """Detect ChArUco corners in one image. Returns None when the mat is not
    (reliably) visible."""
    import cv2
    gray = image_bgr if image_bgr.ndim == 2 else cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    kind, det = _detector()
    if kind == "new":
        ch_corners, ch_ids, _m_corners, _m_ids = det.detectBoard(gray)
    else:  # pragma: no cover
        board, dictionary = det
        m_corners, m_ids, _ = cv2.aruco.detectMarkers(gray, dictionary)
        if m_ids is None or len(m_ids) == 0:
            return None
        _, ch_corners, ch_ids = cv2.aruco.interpolateCornersCharuco(m_corners, m_ids, gray, board)
    if ch_ids is None or ch_corners is None or len(ch_ids) < MIN_CORNERS_PER_FRAME:
        return None
    return MatDetection(frame_idx=frame_idx,
                        ids=np.asarray(ch_ids).reshape(-1).astype(int),
                        corners=np.asarray(ch_corners, float).reshape(-1, 2))


def detect_paths(paths: Sequence[str], *, max_frames: int = 120,
                 stride: Optional[int] = None) -> List[MatDetection]:
    """Detect across a keyframe list. The mat is visible at the START of every
    scan, so the first frames are always scanned densely; beyond that a stride
    keeps CPU cost bounded."""
    import cv2
    n = len(paths)
    if stride is None:
        stride = max(1, n // max_frames) if n > max_frames else 1
    out: List[MatDetection] = []
    for idx, p in enumerate(paths):
        if idx >= 60 and idx % stride != 0:
            continue
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        d = detect(img, idx)
        if d is not None:
            out.append(d)
    return out


# -- triangulation (DLT, numpy) -----------------------------------------------

def projection_matrix(K: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """3x4 P = K [R | t] (COLMAP convention: x_cam = R X_world + t)."""
    return np.asarray(K, float) @ np.hstack([np.asarray(R, float), np.asarray(t, float).reshape(3, 1)])


def triangulate_point(Ps: Sequence[np.ndarray], xs: Sequence[np.ndarray]) -> np.ndarray:
    """Linear DLT triangulation of one point from >= 2 views."""
    A = []
    for P, x in zip(Ps, xs):
        u, v = float(x[0]), float(x[1])
        A.append(u * P[2] - P[0])
        A.append(v * P[2] - P[1])
    A = np.asarray(A)
    _, _, vt = np.linalg.svd(A)
    X = vt[-1]
    return X[:3] / X[3]


def reprojection_error(P: np.ndarray, X: np.ndarray, x: np.ndarray) -> float:
    p = P @ np.append(X, 1.0)
    if abs(p[2]) < 1e-12:
        return float("inf")
    return float(np.hypot(p[0] / p[2] - x[0], p[1] / p[2] - x[1]))


def triangulate(detections: Sequence[MatDetection],
                cameras: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]],
                *, max_reproj_px: float = MAX_RMS_REPROJ_PX
                ) -> Tuple[Dict[int, np.ndarray], List[float], int]:
    """Triangulate every corner id seen in >= 2 registered views.

    cameras: frame_idx -> (K, R, t) in the SfM frame (only registered frames).
    Returns (corner_id -> XYZ_sfm, per-observation reprojection errors,
    number of frames that contributed)."""
    obs: Dict[int, List[Tuple[np.ndarray, np.ndarray]]] = {}
    used_frames = set()
    for d in detections:
        cam = cameras.get(d.frame_idx)
        if cam is None:
            continue
        P = projection_matrix(*cam)
        used_frames.add(d.frame_idx)
        for cid, xy in zip(d.ids, d.corners):
            obs.setdefault(int(cid), []).append((P, np.asarray(xy, float)))
    points: Dict[int, np.ndarray] = {}
    errors: List[float] = []
    for cid, views in obs.items():
        if len(views) < MIN_VIEWS_PER_CORNER:
            continue
        X = triangulate_point([v[0] for v in views], [v[1] for v in views])
        errs = [reprojection_error(P, X, x) for P, x in views]
        rms = float(np.sqrt(np.mean(np.square(errs))))
        if rms <= max_reproj_px:
            points[cid] = X
            errors.extend(errs)
    return points, errors, len(used_frames)


# -- similarity (Umeyama) -----------------------------------------------------

def solve_similarity(src: np.ndarray, dst: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray, float]:
    """Least-squares similarity dst ~= s R src + t (Umeyama 1991).
    Returns (s, R, t, rms residual in dst units)."""
    src = np.asarray(src, float)
    dst = np.asarray(dst, float)
    if src.shape != dst.shape or src.shape[0] < 3:
        raise ValueError("need >= 3 corresponding 3D points")
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    var_s = float((xs ** 2).sum() / len(src))
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    s = float(np.trace(np.diag(D) @ S) / var_s) if var_s > 0 else 1.0
    t = mu_d - s * R @ mu_s
    fit = (s * (R @ src.T)).T + t
    rms = float(np.sqrt(np.mean(np.sum((fit - dst) ** 2, axis=1))))
    return s, R, t, rms


def solve(detections: Sequence[MatDetection],
          cameras: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]]) -> MatSolution:
    """Full solve: SfM-frame corner triangulation -> similarity onto the +Y-up
    metric board frame. Never raises; returns metric=False with a reason."""
    n_det = len(detections)
    if n_det == 0:
        return MatSolution(metric=False, reason="mat_not_detected", mat_frames=0)
    pts_sfm, errs, used = triangulate(detections, cameras)
    if len(pts_sfm) < MIN_TRIANGULATED_CORNERS:
        return MatSolution(metric=False, reason="mat_not_registered", mat_frames=n_det,
                           corners_used=len(pts_sfm))
    world = world_corner_points()
    ids = sorted(pts_sfm.keys())
    src = np.asarray([pts_sfm[i] for i in ids])
    dst = np.asarray([world[i] for i in ids])
    try:
        s, R, t, rms_fit = solve_similarity(src, dst)
    except (ValueError, np.linalg.LinAlgError) as exc:
        return MatSolution(metric=False, reason=f"similarity_failed: {exc}", mat_frames=n_det)
    if not np.isfinite(s) or s <= 0:
        return MatSolution(metric=False, reason="degenerate_scale", mat_frames=n_det)
    rms_px = float(np.sqrt(np.mean(np.square(errs)))) if errs else None
    # Confidence: more corners + more frames + tighter fit -> closer to 1.
    total_corners = (mat_spec.SQUARES_X - 1) * (mat_spec.SQUARES_Y - 1)
    c_corners = min(1.0, len(ids) / total_corners)
    c_frames = min(1.0, used / 8.0)
    c_fit = max(0.0, 1.0 - rms_fit / 0.02)  # 2 cm residual -> 0
    confidence = round(float(0.4 * c_corners + 0.3 * c_frames + 0.3 * c_fit), 3)
    return MatSolution(metric=True, scale=s, rotation=R, translation=t,
                       rms_reproj_px=rms_px, rms_fit_m=rms_fit, mat_frames=n_det,
                       corners_used=len(ids), confidence=confidence)
