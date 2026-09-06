"""
reconstruct/pipeline.py -- the reconstruction job body.

run_job(job_id, session_meta) executes on the reconstruct job pool:

  1. mat_detect  (CPU)      -- ChArUco corners on the keyframes
  2. wait_idle   (no GPU)   -- jobs.wait_for_idle(): monitoring always wins
  3. sfm         (GPU)      -- COLMAP sparse (ALIKED + LightGlue / SIFT)
  4. mat_solve   (CPU)      -- similarity from SfM frame -> metric, +Y up
  5. dense       (GPU, opt) -- only if the idle guard STILL passes
  6. mesh        (CPU)      -- Poisson -> crop -> simplify < 20 MB -> PLY/GLB
  7. submit                 -- MultiSet (manual | api stub)
  8. cleanup                -- keyframes removed, artifacts kept

Result shape (also mirrored by the app's ScanJobResult):
  {status, metric, artifact_url, map_code?, object_anchor_id?, mat_frames,
   reproj_error, frame_count, registered_frames, scan_type, mat, submission,
   error?}
If the mat is never detected the job still completes with metric=false;
object exports are refused in that case (artifact_url=null, error set).
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import time
from typing import Any, Dict, Optional

import numpy as np

from . import colmap_runner, config, idle_guard, jobs, mat_solver, mesher, multiset_submit, sessions

log = logging.getLogger("safelens-vision-worker.reconstruct.pipeline")


def deps_available() -> bool:
    return colmap_runner.available() and mesher.open3d_available()


def deps_status() -> Dict[str, Any]:
    return {
        "pycolmap": colmap_runner.pycolmap_available(),
        "colmap_cli": colmap_runner.colmap_cli_available(),
        "open3d": mesher.open3d_available(),
        "available": deps_available(),
    }


def _result(**kw: Any) -> Dict[str, Any]:
    base = {"status": "done", "metric": False, "artifact_url": None, "map_code": None,
            "object_anchor_id": None, "mat_frames": 0, "reproj_error": None,
            "frame_count": 0, "registered_frames": 0, "scan_type": None,
            "mat": None, "submission": None, "error": None}
    base.update(kw)
    return base


def run_job(job_id: str, session_meta: Dict[str, Any], *,
            keep_frames: bool = False) -> Dict[str, Any]:
    session_id = session_meta["session_id"]
    scan_type = session_meta["type"]
    image_dir = session_meta["dir"]
    frame_count = len(session_meta["frames"])
    os.makedirs(config.scan_root(), exist_ok=True)
    workspace = tempfile.mkdtemp(prefix=f"recon_{session_id}_", dir=config.scan_root())
    t0 = time.time()
    try:
        # 1. mat detection (CPU) -------------------------------------------------
        jobs.set_progress(job_id, "mat_detect")
        paths = sessions.frame_paths(session_id) or sorted(
            os.path.join(image_dir, f["file"]) for f in session_meta["frames"])
        detections = mat_solver.detect_paths(paths)

        # 2. GPU guard -----------------------------------------------------------
        use_gpu = config.use_gpu()
        if use_gpu:
            jobs.wait_for_idle(job_id)

        # 3. sparse SfM ----------------------------------------------------------
        jobs.set_progress(job_id, "sfm", stage_detail="features")
        model = colmap_runner.run_sparse(
            image_dir, workspace, use_gpu=use_gpu,
            progress=lambda s: jobs.set_progress(job_id, "sfm", stage_detail=s))
        if model["registered"] < max(3, frame_count // 10):
            raise colmap_runner.ReconstructionError(
                f"only {model['registered']}/{frame_count} frames registered")

        # 4. mat solve -----------------------------------------------------------
        jobs.set_progress(job_id, "mat_solve")
        sol = mat_solver.solve(detections, model["cameras"])
        if sol.metric:
            model = colmap_runner.apply_similarity(model, sol.scale, sol.rotation, sol.translation)

        # 5. dense (only if the GPU is STILL free) ------------------------------
        points, colors = model["points"], model["colors"]
        dense_used = False
        if config.dense_enabled() and use_gpu and idle_guard.gpu_available():
            jobs.set_progress(job_id, "dense")
            try:
                fused = colmap_runner.run_dense(
                    image_dir, workspace, model["model_dir"],
                    progress=lambda s: jobs.set_progress(job_id, "dense", stage_detail=s))
                if fused:
                    dpts, dcols = mesher.load_ply_points(fused)
                    if sol.metric:
                        dpts = sol.apply(dpts)
                    points, colors, dense_used = dpts, dcols, True
            except colmap_runner.ReconstructionError as exc:
                log.warning("dense failed, using sparse points: %s", exc)

        # Object exports are refused without metric scale ---------------------
        if scan_type == "object" and not sol.metric:
            return _result(metric=False, mat_frames=sol.mat_frames, frame_count=frame_count,
                           registered_frames=model["registered"], scan_type=scan_type,
                           mat=sol.to_json(), error="object_export_refused_unscaled",
                           reproj_error=sol.rms_reproj_px)

        # 6. mesh ----------------------------------------------------------------
        jobs.set_progress(job_id, "mesh", dense=dense_used, points=int(len(points)))
        centers = colmap_runner.camera_centers(model)
        lo, hi = mesher.scan_bounds(points, centers, scan_type=scan_type)
        mesh = mesher.build_mesh(points, colors, lo, hi)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        base = f"{scan_type}_{session_id}_{stamp}"
        artifacts: Dict[str, Any] = {}
        if scan_type == "object":
            mesh = mesher.floor_to_origin(mesh)
            extent = np.asarray(mesh.get_axis_aligned_bounding_box().get_extent())
            ok, longest = mesher.object_dimensions_ok(extent)
            if not ok:
                raise mesher.MeshError(
                    f"object longest dimension {longest:.2f} m outside "
                    f"{config.object_min_dim_m()}-{config.object_max_dim_m()} m")
            glb = os.path.join(workspace, base + ".glb")
            artifacts["glb"] = mesher.export_glb_under_budget(mesh, glb)
            primary_path, primary_name = glb, base + ".glb"
        else:
            ply = os.path.join(workspace, base + ".ply")
            artifacts["ply_bytes"] = mesher.export_ply(*mesher.crop_points(points, colors, lo, hi), ply)
            glb = os.path.join(workspace, base + ".glb")
            artifacts["glb"] = mesher.export_glb_under_budget(mesh, glb)
            multiset_submit.store_artifact(glb, base + ".glb")
            artifacts["glb_url"] = multiset_submit.artifact_url_for(base + ".glb")
            primary_path, primary_name = ply, base + ".ply"

        # 7. submit --------------------------------------------------------------
        jobs.set_progress(job_id, "submit")
        sub = multiset_submit.submit(scan_type, primary_path, primary_name, metric=sol.metric)

        return _result(
            metric=sol.metric, artifact_url=sub["artifact_url"], map_code=sub["map_code"],
            object_anchor_id=sub["object_anchor_id"], mat_frames=sol.mat_frames,
            reproj_error=sol.rms_reproj_px, frame_count=frame_count,
            registered_frames=model["registered"], scan_type=scan_type, mat=sol.to_json(),
            submission=sub["submission"], artifacts=artifacts, dense=dense_used,
            elapsed_s=round(time.time() - t0, 1))
    finally:
        # 8. cleanup -- keyframes are never retained after the job.
        shutil.rmtree(workspace, ignore_errors=True)
        if not keep_frames:
            sessions.remove(session_id)


def run_job_safe(job_id: str, session_meta: Dict[str, Any]) -> Dict[str, Any]:
    """Job entry point: converts pipeline exceptions into a structured error
    result (the pool would otherwise only store the exception text)."""
    try:
        return run_job(job_id, session_meta)
    except jobs.IdleWaitTimeout as exc:
        return _result(status="error", error=f"gpu_busy: {exc}",
                       frame_count=len(session_meta.get("frames", [])),
                       scan_type=session_meta.get("type"))
    except Exception as exc:  # noqa: BLE001
        log.exception("reconstruct job %s failed", job_id)
        return _result(status="error", error=f"{type(exc).__name__}: {exc}",
                       frame_count=len(session_meta.get("frames", [])),
                       scan_type=session_meta.get("type"))
