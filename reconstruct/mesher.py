"""
reconstruct/mesher.py -- point cloud -> mesh -> PLY / GLB artifacts.

open3d (MIT) does the heavy lifting: normal estimation, Poisson surface
reconstruction, cropping, quadric simplification and GLB export. It is an
OPT-IN dependency (requirements-reconstruct.txt); everything that does not
need it -- the crop bounds, the object dimension check and the size-budget
loop -- is pure numpy/stdlib so it is unit-tested in the default image.

Conventions baked here:
  * 1 unit = 1 metre, +Y up (the mat solver already put the model in that
    frame; the mesher only crops, meshes and re-checks).
  * Site artifacts: metric PLY (dense/sparse points) + GLB (mesh).
  * Object artifacts: GLB only, floor at y=0, longest dimension 0.3-7.5 m,
    vertex colours, < 20 MB (MultiSet Object Tracking spec).

TODO(texture-atlas): MultiSet object tracking may prefer a true texture atlas
over vertex colours. If tracking quality demands it, add an `mvs-texturing`
pass (Waechter et al., BSD) after Poisson: export the undistorted images +
cameras from the dense workspace, run `texrecon`, and load the textured OBJ
before GLB export. Keep it behind RECONSTRUCT_TEXTURE=atlas so the default
path stays vertex-colour.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from . import config

log = logging.getLogger("safelens-vision-worker.reconstruct.mesher")


class MeshError(Exception):
    pass


def open3d_available() -> bool:
    try:
        import open3d  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


# -- pure helpers (unit-tested without open3d) ---------------------------------

def scan_bounds(points: np.ndarray, camera_centers: np.ndarray, *, scan_type: str,
                pad_m: float = 1.0, object_radius_m: float = 4.0) -> Tuple[np.ndarray, np.ndarray]:
    """Axis-aligned crop box in metric world coordinates.

    site  : the hull of the camera path padded by `pad_m` in X/Z; Y from the
            floor (min of the 2nd percentile of points and 0) to the camera
            height + pad.
    object: a box of half-size `object_radius_m` around the centroid of the
            camera path (the operator orbits the machine), floor y >= -0.2.
    Returns (min_xyz, max_xyz)."""
    pts = np.asarray(points, float).reshape(-1, 3)
    cams = np.asarray(camera_centers, float).reshape(-1, 3)
    if len(cams) == 0:
        if len(pts) == 0:
            raise MeshError("no points and no cameras")
        cams = pts
    if scan_type == "object":
        c = cams.mean(0)
        lo = np.array([c[0] - object_radius_m, -0.2, c[2] - object_radius_m])
        hi = np.array([c[0] + object_radius_m, c[1] + object_radius_m, c[2] + object_radius_m])
        return lo, hi
    lo = cams.min(0) - pad_m
    hi = cams.max(0) + pad_m
    floor = 0.0
    if len(pts):
        floor = min(0.0, float(np.percentile(pts[:, 1], 2)))
    lo[1] = floor - 0.05
    hi[1] = cams[:, 1].max() + pad_m
    return lo, hi


def crop_points(points: np.ndarray, colors: Optional[np.ndarray], lo: np.ndarray, hi: np.ndarray):
    pts = np.asarray(points, float).reshape(-1, 3)
    keep = np.all((pts >= lo) & (pts <= hi), axis=1)
    cols = None if colors is None else np.asarray(colors)[keep]
    return pts[keep], cols


def object_dimensions_ok(extent: np.ndarray) -> Tuple[bool, float]:
    """MultiSet object spec: longest dimension 0.3-7.5 m."""
    longest = float(np.max(np.asarray(extent, float)))
    return (config.object_min_dim_m() <= longest <= config.object_max_dim_m()), longest


def next_triangle_target(current_triangles: int, current_bytes: int, budget_bytes: int,
                         *, margin: float = 0.9) -> int:
    """Pick the next simplification target so the export lands under budget:
    bytes scale ~linearly with triangles, so aim for margin * budget."""
    if current_bytes <= 0 or current_triangles <= 0:
        return max(1000, current_triangles // 2)
    ratio = (budget_bytes * margin) / current_bytes
    target = int(current_triangles * min(ratio, 0.75))
    return max(1000, target)


def shrink_until_under_budget(export_fn: Callable[[], int], simplify_fn: Callable[[int], int],
                              triangles: int, budget_bytes: int, *, max_iters: int = 8) -> Dict[str, Any]:
    """Generic size-budget loop (pure): export, measure, simplify, repeat.

    export_fn()          -> bytes written for the CURRENT mesh
    simplify_fn(target)  -> new triangle count after simplifying to `target`
    Returns {bytes, triangles, iterations, under_budget}."""
    size = export_fn()
    it = 0
    while size > budget_bytes and it < max_iters and triangles > 1000:
        target = next_triangle_target(triangles, size, budget_bytes)
        if target >= triangles:
            target = max(1000, int(triangles * 0.5))
        triangles = simplify_fn(target)
        size = export_fn()
        it += 1
    return {"bytes": size, "triangles": triangles, "iterations": it,
            "under_budget": size <= budget_bytes}


# -- open3d pipeline ------------------------------------------------------------

def _load_points(points: np.ndarray, colors: Optional[np.ndarray]):
    import open3d as o3d
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(points, float))
    if colors is not None and len(colors) == len(points):
        c = np.asarray(colors, float)
        if c.max() > 1.0:
            c = c / 255.0
        pcd.colors = o3d.utility.Vector3dVector(c)
    return pcd


def load_ply_points(path: str) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    import open3d as o3d
    pcd = o3d.io.read_point_cloud(path)
    pts = np.asarray(pcd.points)
    cols = np.asarray(pcd.colors) if pcd.has_colors() else None
    return pts, cols


def build_mesh(points: np.ndarray, colors: Optional[np.ndarray], lo: np.ndarray, hi: np.ndarray,
               *, depth: Optional[int] = None):
    """Poisson reconstruction cropped to [lo, hi]; returns an open3d mesh."""
    import open3d as o3d
    pts, cols = crop_points(points, colors, lo, hi)
    if len(pts) < 500:
        raise MeshError(f"too few points after crop: {len(pts)}")
    pcd = _load_points(pts, cols)
    pcd = pcd.voxel_down_sample(0.01)
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
    pcd.orient_normals_consistent_tangent_plane(20)
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=depth or config.poisson_depth())
    dens = np.asarray(densities)
    if len(dens):
        mesh.remove_vertices_by_mask(dens < np.quantile(dens, 0.03))
    bbox = o3d.geometry.AxisAlignedBoundingBox(lo, hi)
    mesh = mesh.crop(bbox)
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    return mesh


def export_ply(points: np.ndarray, colors: Optional[np.ndarray], path: str) -> int:
    import open3d as o3d
    pcd = _load_points(points, colors)
    o3d.io.write_point_cloud(path, pcd, write_ascii=False)
    return os.path.getsize(path)


def export_glb_under_budget(mesh, path: str, budget_bytes: Optional[int] = None) -> Dict[str, Any]:
    """Write the GLB, simplifying iteratively until under the size budget."""
    import open3d as o3d
    budget = budget_bytes or config.glb_max_bytes()
    state = {"mesh": mesh}

    def _export() -> int:
        m = state["mesh"]
        m.compute_vertex_normals()
        o3d.io.write_triangle_mesh(path, m, write_ascii=False, compressed=True,
                                   write_vertex_colors=True, write_vertex_normals=True,
                                   write_triangle_uvs=False)
        return os.path.getsize(path)

    def _simplify(target: int) -> int:
        state["mesh"] = state["mesh"].simplify_quadric_decimation(target_number_of_triangles=target)
        state["mesh"].remove_unreferenced_vertices()
        return len(state["mesh"].triangles)

    result = shrink_until_under_budget(_export, _simplify, len(mesh.triangles), budget)
    if not result["under_budget"]:
        raise MeshError(f"GLB still {result['bytes']} B after {result['iterations']} passes "
                        f"(budget {budget} B)")
    result["path"] = path
    return result


def floor_to_origin(mesh, floor_y: float = 0.0):
    """Object exports: translate so the lowest vertex sits at floor_y (+Y up)
    and the XZ centroid is at the origin."""
    v = np.asarray(mesh.vertices)
    if len(v) == 0:
        return mesh
    shift = np.array([v[:, 0].mean(), v[:, 1].min() - floor_y, v[:, 2].mean()])
    mesh.translate(-shift)
    return mesh
