"""
reconstruct/colmap_runner.py -- Structure-from-Motion (+ optional dense MVS).

Runs COLMAP either through `pycolmap` (preferred, in-process) or the `colmap`
CLI, both installed ONLY by `requirements-reconstruct.txt` /
`--build-arg INSTALL_RECONSTRUCT=1`. Without them `available()` is False and
the router answers 501 reconstruct_disabled.

Feature/matcher policy (licence-safe): COLMAP's learned defaults --
ALIKED features + LightGlue matcher (both Apache-2.0) -- with classic SIFT as
the fallback for older COLMAP builds. SuperPoint / SuperGlue are NEVER used
(non-commercial licence); `FORBIDDEN_FEATURES` is asserted at call time.

Outputs a plain-dict model:
  {"cameras": {frame_idx: (K, R, t)},   # only REGISTERED frames
   "points": (N,3) float,  "colors": (N,3) uint8,
   "image_names": {frame_idx: name}, "registered": int, "total": int}
and `apply_similarity()` bakes the mat transform into it (metric, +Y up).

The TXT model parser is pure numpy and unit-tested; the COLMAP invocations
are thin wrappers (integration-tested only where the binary exists).
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from . import config

log = logging.getLogger("safelens-vision-worker.reconstruct.colmap")

FORBIDDEN_FEATURES = ("superpoint", "superglue")
PREFERRED_FEATURE = "aliked"
PREFERRED_MATCHER = "lightglue"


class ReconstructionError(Exception):
    pass


# -- availability ---------------------------------------------------------------

def pycolmap_available() -> bool:
    try:
        import pycolmap  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def colmap_cli_available() -> bool:
    return shutil.which(config.colmap_bin()) is not None


def available() -> bool:
    return pycolmap_available() or colmap_cli_available()


def _assert_licence_safe(*names: str) -> None:
    for n in names:
        if n and n.lower() in FORBIDDEN_FEATURES:
            raise ReconstructionError(f"forbidden feature/matcher (non-commercial licence): {n}")


# -- quaternion helpers ---------------------------------------------------------

def quat_to_rot(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    """COLMAP (w, x, y, z) unit quaternion -> 3x3 rotation."""
    n = np.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if n == 0:
        return np.eye(3)
    qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ])


def camera_K(model: str, params: List[float]) -> np.ndarray:
    """Pinhole intrinsics from a COLMAP camera row (distortion ignored -- the
    mat corners are undistorted implicitly by using registered poses)."""
    p = [float(x) for x in params]
    if model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL",
                 "RADIAL_FISHEYE"):
        f, cx, cy = p[0], p[1], p[2]
        fx = fy = f
    else:  # PINHOLE, OPENCV, OPENCV_FISHEYE, FULL_OPENCV, FOV, THIN_PRISM_FISHEYE
        fx, fy, cx, cy = p[0], p[1], p[2], p[3]
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])


# -- TXT model parser (pure numpy) --------------------------------------------

FRAME_RE = re.compile(r"frame_(\d+)\.jpe?g$", re.IGNORECASE)


def frame_index_from_name(name: str) -> Optional[int]:
    m = FRAME_RE.search(os.path.basename(name))
    return int(m.group(1)) if m else None


def parse_txt_model(model_dir: str) -> Dict[str, Any]:
    """Parse cameras.txt / images.txt / points3D.txt (COLMAP TXT export)."""
    cams: Dict[int, Tuple[str, List[float]]] = {}
    with open(os.path.join(model_dir, "cameras.txt")) as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            cams[int(parts[0])] = (parts[1], [float(x) for x in parts[4:]])
    cameras: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    names: Dict[int, str] = {}
    with open(os.path.join(model_dir, "images.txt")) as fh:
        lines = [ln for ln in fh if not ln.startswith("#") and ln.strip()]
    # images.txt alternates: pose line, then a 2D-points line.
    for ln in lines[0::2]:
        parts = ln.split()
        qw, qx, qy, qz = (float(x) for x in parts[1:5])
        tx, ty, tz = (float(x) for x in parts[5:8])
        cam_id = int(parts[8])
        name = parts[9]
        idx = frame_index_from_name(name)
        if idx is None or cam_id not in cams:
            continue
        K = camera_K(*cams[cam_id])
        cameras[idx] = (K, quat_to_rot(qw, qx, qy, qz), np.array([tx, ty, tz]))
        names[idx] = name
    pts: List[List[float]] = []
    cols: List[List[int]] = []
    p3d = os.path.join(model_dir, "points3D.txt")
    if os.path.exists(p3d):
        with open(p3d) as fh:
            for line in fh:
                if line.startswith("#") or not line.strip():
                    continue
                parts = line.split()
                pts.append([float(parts[1]), float(parts[2]), float(parts[3])])
                cols.append([int(parts[4]), int(parts[5]), int(parts[6])])
    return {
        "cameras": cameras, "image_names": names,
        "points": np.asarray(pts, float).reshape(-1, 3),
        "colors": np.asarray(cols, np.uint8).reshape(-1, 3),
        "registered": len(cameras), "total": len(cameras),
    }


def apply_similarity(model: Dict[str, Any], scale: float, R: np.ndarray, t: np.ndarray) -> Dict[str, Any]:
    """Bake X_world = s R X_sfm + t into points and camera poses.

    A COLMAP camera satisfies x_cam ~ R_c X_sfm + t_c. Substituting
    X_sfm = R^T (X_world - t) / s and dropping the projective scale gives
        R' = R_c R^T,   t' = s t_c - R' t,
    so P = K [R' | t'] projects METRIC world points directly and the camera
    centre transforms as C' = s R C + t (unit-tested)."""
    out = dict(model)
    out["points"] = (scale * (R @ np.asarray(model["points"], float).T)).T + t \
        if len(model["points"]) else model["points"]
    cams = {}
    for idx, (K, Rc, tc) in model["cameras"].items():
        Rn = Rc @ R.T
        tn = scale * tc - Rn @ t
        cams[idx] = (K, Rn, tn)
    out["cameras"] = cams
    return out


def camera_centers(model: Dict[str, Any]) -> np.ndarray:
    cs = []
    for _idx, (_K, Rc, tc) in model["cameras"].items():
        cs.append(-Rc.T @ tc)
    return np.asarray(cs, float).reshape(-1, 3)


# -- COLMAP execution -----------------------------------------------------------

def _run(cmd: List[str], cwd: Optional[str] = None) -> None:
    log.info("colmap: %s", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "")[-2000:]
        raise ReconstructionError(f"{cmd[1] if len(cmd) > 1 else cmd[0]} failed: {tail}")


def _cli_supports(flag: str, subcommand: str) -> bool:
    try:
        proc = subprocess.run([config.colmap_bin(), subcommand, "--help"],
                              capture_output=True, text=True, timeout=30)
        return flag in (proc.stdout + proc.stderr)
    except Exception:  # noqa: BLE001
        return False


def run_sparse(image_dir: str, workspace: str, *, use_gpu: bool,
               progress: Optional[Callable[[str], None]] = None) -> Dict[str, Any]:
    """Feature extraction + sequential matching + incremental mapping.
    Returns the parsed model of the LARGEST reconstruction (TXT export)."""
    _assert_licence_safe(PREFERRED_FEATURE, PREFERRED_MATCHER)
    os.makedirs(workspace, exist_ok=True)
    db = os.path.join(workspace, "database.db")
    sparse = os.path.join(workspace, "sparse")
    os.makedirs(sparse, exist_ok=True)
    gpu = "1" if use_gpu else "0"
    say = progress or (lambda _s: None)

    if pycolmap_available() and not colmap_cli_available():
        return _run_sparse_pycolmap(image_dir, workspace, use_gpu=use_gpu, progress=say)

    say("features")
    extract = [config.colmap_bin(), "feature_extractor", "--database_path", db,
               "--image_path", image_dir, "--ImageReader.single_camera", "1",
               "--ImageReader.camera_model", "OPENCV",
               "--FeatureExtraction.use_gpu", gpu]
    if _cli_supports("--FeatureExtraction.type", "feature_extractor"):
        extract += ["--FeatureExtraction.type", PREFERRED_FEATURE.upper()]
    _run(extract)

    say("matching")
    match = [config.colmap_bin(), "sequential_matcher", "--database_path", db,
             "--SequentialMatching.overlap", "10",
             "--SequentialMatching.loop_detection", "1",
             "--FeatureMatching.use_gpu", gpu]
    if _cli_supports("--FeatureMatching.type", "sequential_matcher"):
        match += ["--FeatureMatching.type", PREFERRED_MATCHER.upper()]
    _run(match)

    say("mapping")
    _run([config.colmap_bin(), "mapper", "--database_path", db, "--image_path", image_dir,
          "--output_path", sparse])
    best = _largest_model_dir(sparse)
    if best is None:
        raise ReconstructionError("mapper produced no model")
    txt = os.path.join(workspace, "sparse_txt")
    os.makedirs(txt, exist_ok=True)
    _run([config.colmap_bin(), "model_converter", "--input_path", best,
          "--output_path", txt, "--output_type", "TXT"])
    model = parse_txt_model(txt)
    model["model_dir"] = best
    model["total"] = len([f for f in os.listdir(image_dir) if f.lower().endswith((".jpg", ".jpeg"))])
    return model


def _largest_model_dir(sparse: str) -> Optional[str]:
    best, best_size = None, -1
    for name in sorted(os.listdir(sparse)):
        d = os.path.join(sparse, name)
        p = os.path.join(d, "images.bin")
        if os.path.isdir(d) and os.path.exists(p):
            size = os.path.getsize(p)
            if size > best_size:
                best, best_size = d, size
    return best


_LEARNED_PROBE: Dict[str, bool] = {}


def probe_pycolmap_learned(timeout_s: float = 180.0) -> bool:
    """Can this pycolmap build actually run ALIKED + LightGlue?

    Selecting ALIKED on a build without torch/ONNX support (or without its
    weights) ABORTS the whole process from C++ -- it cannot be caught -- so we
    probe once in a clean subprocess and fall back to SIFT when it fails. The
    result is cached per process."""
    if "aliked" not in _LEARNED_PROBE:
        code = "\n".join([
            "import os, tempfile",
            "import numpy as np, cv2, pycolmap",
            "d = tempfile.mkdtemp()",
            "img = np.random.default_rng(0).uniform(0, 255, (128, 128)).astype('uint8')",
            "cv2.imwrite(os.path.join(d, 'a.jpg'), img)",
            "o = pycolmap.FeatureExtractionOptions()",
            "o.type = pycolmap.FeatureExtractorType.ALIKED_N16ROT",
            "pycolmap.extract_features(os.path.join(d, 'db.db'), d,",
            "                          extraction_options=o, device=pycolmap.Device.auto)",
            "print('aliked ok')",
        ])
        try:
            proc = subprocess.run([sys.executable, "-c", code],
                                  capture_output=True, text=True, timeout=timeout_s)
            _LEARNED_PROBE["aliked"] = proc.returncode == 0
            if proc.returncode != 0:
                log.warning("pycolmap ALIKED probe failed (falling back to SIFT): %s",
                            (proc.stderr or proc.stdout or "")[-400:])
        except Exception as exc:  # noqa: BLE001
            log.warning("pycolmap ALIKED probe error: %s", exc)
            _LEARNED_PROBE["aliked"] = False
    return _LEARNED_PROBE["aliked"]


def _run_sparse_pycolmap(image_dir: str, workspace: str, *, use_gpu: bool,
                         progress: Callable[[str], None]) -> Dict[str, Any]:
    """pycolmap 4.x in-process pipeline. COLMAP 4.x's learned defaults are
    ALIKED features + the LightGlue matcher (both Apache-2.0); we select them
    explicitly and fall back to SIFT on builds without them. SuperPoint /
    SuperGlue are never referenced."""
    import pycolmap  # type: ignore
    db = os.path.join(workspace, "database.db")
    sparse = os.path.join(workspace, "sparse")
    device = pycolmap.Device.cuda if use_gpu else pycolmap.Device.cpu

    progress("features")
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "OPENCV"
    extraction = pycolmap.FeatureExtractionOptions()
    ftype = getattr(pycolmap.FeatureExtractorType, "ALIKED_N16ROT", None)
    if ftype is not None and probe_pycolmap_learned():
        extraction.type = ftype
    else:
        ftype = None  # SIFT defaults (learned stack unavailable on this build)
    pycolmap.extract_features(db, image_dir,
                              camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=reader,
                              extraction_options=extraction, device=device)

    progress("matching")
    matching = pycolmap.FeatureMatchingOptions()
    mtype = getattr(pycolmap.FeatureMatcherType, "ALIKED_LIGHTGLUE", None)
    if mtype is not None and ftype is not None:
        matching.type = mtype
    pairing = pycolmap.SequentialPairingOptions()
    pairing.overlap = 10
    pycolmap.match_sequential(db, matching_options=matching,
                              pairing_options=pairing, device=device)

    progress("mapping")
    os.makedirs(sparse, exist_ok=True)
    maps = pycolmap.incremental_mapping(db, image_dir, sparse)
    if not maps:
        raise ReconstructionError("mapper produced no model")
    best_idx = max(maps, key=lambda k: maps[k].num_reg_images())
    rec = maps[best_idx]
    txt = os.path.join(workspace, "sparse_txt")
    os.makedirs(txt, exist_ok=True)
    rec.write_text(txt)
    model = parse_txt_model(txt)
    model["model_dir"] = os.path.join(sparse, str(best_idx))
    model["total"] = len([f for f in os.listdir(image_dir) if f.lower().endswith((".jpg", ".jpeg"))])
    return model


def run_dense(image_dir: str, workspace: str, model_dir: str,
              progress: Optional[Callable[[str], None]] = None) -> Optional[str]:
    """GPU patch-match stereo + fusion (COLMAP CLI). Returns fused.ply path or
    None when the CLI is unavailable (pycolmap-only installs skip dense)."""
    if not colmap_cli_available():
        return None
    say = progress or (lambda _s: None)
    dense = os.path.join(workspace, "dense")
    os.makedirs(dense, exist_ok=True)
    say("undistort")
    _run([config.colmap_bin(), "image_undistorter", "--image_path", image_dir,
          "--input_path", model_dir, "--output_path", dense, "--output_type", "COLMAP"])
    say("stereo")
    _run([config.colmap_bin(), "patch_match_stereo", "--workspace_path", dense,
          "--PatchMatchStereo.geom_consistency", "true"])
    say("fusion")
    fused = os.path.join(dense, "fused.ply")
    _run([config.colmap_bin(), "stereo_fusion", "--workspace_path", dense,
          "--output_path", fused])
    return fused if os.path.exists(fused) else None
