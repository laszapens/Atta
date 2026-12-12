# -*- coding: utf-8 -*-
"""Scientific Micro-Perception Instruments (pure NumPy + SciPy + Pillow).

Three physical-instrument-inspired micro-scale geometry probes with ZERO
Blender or OpenGL dependencies:

1. **STM / AFM Contact Microscope** (``stm_scan``):
   Surface-conforming geodesic polar parameterization via the vector heat
   method (Sharp, Soliman & Crane, 2019) with parallel-transported tangent
   frames. Measures exact residual relief ``dh(u, v)`` (mm) against either an
   explicit ``reference_mesh`` or a zero-shrinkage implicit-Taubin / biharmonic
   baseline, plus discrete mean/Gaussian curvature ``(H, K)``, ASCII/Braille
   heightmaps, and optional high-contrast PNG readout.

2. **3D Laser Line Profilometer & Curvature Comb** (``laser_profile``):
   Exact triangle-plane intersection polylines with Simulation-of-Simplicity
   robustness, 3-point Menger circumcircle curvature ``kappa(s)`` (1/mm),
   curvature derivative ``dk/ds``, G1 tangent-break detection, G2 spike count,
   high-frequency ripple RMS, Class-A fairness score (0..100), ASCII comb, and
   optional Pillow PNG curvature-comb plot.

3. **50ms Headless Optical Scanner** (``optical_scan``):
   Pure-NumPy vectorized z-buffer triangle rasterizer with automatic crease
   normal splitting and single-pass G-buffer multi-mode shading:
   ``matcap`` (ZBrush terracotta clay + screen-space cavity darkening),
   ``zebra`` (Class-A reflection stripes), ``curvature`` (signed mean curvature
   false-color), and ``deviation`` (signed distance heatmap vs reference mesh).

Units
-----
All internal geometry coordinates and radii passed to Python functions are in
**metres** (and angles in **degrees**, ``+Z`` up). Returned telemetry metrics
explicitly suffixed ``*_mm``, ``*_inv_mm``, or ``*_deg`` are reported in
millimetres / degrees for direct LLM consumption.
"""

from __future__ import annotations

import math
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg, splu

from . import mesh as M
from ._intrinsic import CotangentMesh, vector_heat_log
from ._raster import depth_winners, expanded_indices, face_and_corner_normals
from . import perception_xray as pxray
from .bvh import _closest_point_on_triangles_vec, get_bvh
from .errors import AttaError

__all__ = [
    "STM_SCHEMA",
    "LASER_SCHEMA",
    "OPTICAL_SCHEMA",
    "compute_discrete_exp_map",
    "compute_discrete_curvatures",
    "closest_points_on_mesh",
    "stm_scan",
    "laser_profile",
    "optical_scan",
]

STM_SCHEMA = "atta.perceive.micro.stm/v1"
LASER_SCHEMA = "atta.perceive.micro.laser/v1"
OPTICAL_SCHEMA = "atta.perceive.micro.optical/v1"

_DIV_RAMP = "v=:-.~+*#^"

_EXTRA_VIEWS = {
    "iso_back": (np.array([1.0, -1.0, -0.75]), np.array([0.0, 0.0, 1.0])),
    "three_quarter": (np.array([-0.8, 1.0, -0.45]), np.array([0.0, 0.0, 1.0])),
    "iso_left": (np.array([1.0, 1.0, -0.75]), np.array([0.0, 0.0, 1.0])),
}


# --------------------------------------------------------------------------- #
# Small utilities
# --------------------------------------------------------------------------- #

def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000.0, 1)


def _load_font(size: int = 12):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _validate_mesh(mesh: M.Mesh, path: str = "mesh") -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(mesh, M.Mesh):
        raise AttaError(
            "bad_arg", f"expected atta.mesh.Mesh, got {type(mesh).__name__}",
            path=path, fix="pass an atta.mesh.Mesh instance",
        )
    verts = np.asarray(mesh.verts, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(verts) == 0 or len(faces) == 0:
        raise AttaError(
            "empty_mesh", "mesh has no vertices or faces",
            path=path, fix="supply a non-empty triangle mesh",
        )
    return verts, faces


def _normalize(v: np.ndarray, fallback: tuple[float, float, float] = (0.0, 0.0, 1.0)) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(arr))
    if not math.isfinite(n) or n < 1e-15:
        return np.asarray(fallback, dtype=np.float64)
    return arr / n


def _tangent_basis(normal: np.ndarray,
                   up_hint: Sequence[float] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build right-handed orthonormal frame ``(e1, e2, n)`` with ``e1 x e2 = n``.

    ``e2`` aligns with ``up_hint`` projected onto the tangent plane (``+v`` up),
    and ``e1 = e2 x n`` points to the right when viewing the surface along ``-n``.
    """
    n = _normalize(normal)
    if up_hint is not None:
        up = _normalize(np.asarray(up_hint, dtype=np.float64))
    else:
        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(up, n))) > 0.95:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        if abs(float(np.dot(up, n))) > 0.95:
            up = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    e2 = up - float(np.dot(up, n)) * n
    e2 = _normalize(e2, fallback=(0.0, 1.0, 0.0))
    e1 = _normalize(np.cross(e2, n), fallback=(1.0, 0.0, 0.0))
    e2 = _normalize(np.cross(n, e1), fallback=(0.0, 1.0, 0.0))
    return e1, e2, n


def _face_and_vertex_normals(verts: np.ndarray,
                             faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute unit face normals, triangle areas (m^2), and area-weighted vertex normals."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    dbl_area = np.linalg.norm(cross, axis=1)
    safe = np.where(dbl_area > 1e-18, dbl_area, 1.0)
    fn = cross / safe[:, None]
    areas = 0.5 * dbl_area

    vn = np.zeros_like(verts, dtype=np.float64)
    np.add.at(vn, faces[:, 0], cross)
    np.add.at(vn, faces[:, 1], cross)
    np.add.at(vn, faces[:, 2], cross)
    vn_len = np.linalg.norm(vn, axis=1, keepdims=True)
    vn = np.where(vn_len > 1e-18, vn / np.where(vn_len > 1e-18, vn_len, 1.0),
                  np.array([0.0, 0.0, 1.0], dtype=np.float64))
    return fn, areas, vn


def _compute_corner_normals(verts: np.ndarray, faces: np.ndarray,
                            crease_angle_deg: float = 45.0) -> np.ndarray:
    """Per-face-corner unit normals ``(F, 3, 3)`` with sharp-edge crease splitting."""
    return face_and_corner_normals(verts, faces, crease_angle_deg)[2]


# --------------------------------------------------------------------------- #
# Exact Vectorized Point-to-Triangle Closest Points
# --------------------------------------------------------------------------- #

def closest_points_on_mesh(points: np.ndarray, mesh: M.Mesh) -> dict:
    """Exact BVH surface projection, signed distance, face index & normal (metres)."""
    verts, faces = _validate_mesh(mesh)
    pts = np.asarray(points, dtype=np.float64)
    single = pts.ndim == 1
    if single:
        pts = pts.reshape(1, 3)

    fn, _, vn = _face_and_vertex_normals(verts, faces)
    best_d, best_cl, best_tri, best_bary = get_bvh(mesh).closest_points(
        pts, return_barycentrics=True)

    # Interpolate outward normal: use exact face normal when strictly interior,
    # smooth vertex normal blend when on an edge/vertex.
    n_interp = (
        best_bary[:, 0:1] * vn[faces[best_tri, 0]]
        + best_bary[:, 1:2] * vn[faces[best_tri, 1]]
        + best_bary[:, 2:3] * vn[faces[best_tri, 2]]
    )
    n_len = np.linalg.norm(n_interp, axis=1, keepdims=True)
    n_interp = np.where(n_len > 1e-12, n_interp / np.where(n_len > 1e-12, n_len, 1.0), fn[best_tri])

    interior = np.all(best_bary > 1e-4, axis=1)
    n_ref = np.where(interior[:, None], fn[best_tri], n_interp)
    signed_dist = np.einsum("ij,ij->i", pts - best_cl, n_ref)
    # Preserve exact magnitude when sign comes from pseudo-normal on edge/vertex
    sign_s = np.where(signed_dist >= 0.0, 1.0, -1.0)
    signed_exact = np.where(interior, signed_dist, sign_s * best_d)

    if single:
        return {
            "point": best_cl[0],
            "distance": float(best_d[0]),
            "signed_distance": float(signed_exact[0]),
            "face_index": int(best_tri[0]),
            "bary": best_bary[0],
            "normal": n_interp[0],
            "face_normal": fn[best_tri[0]],
        }
    return {
        "points": best_cl,
        "distances": best_d,
        "signed_distances": signed_exact,
        "face_indices": best_tri,
        "bary": best_bary,
        "normals": n_interp,
        "face_normals": fn[best_tri],
    }


# --------------------------------------------------------------------------- #
# Discrete Curvatures (Cotangent Mean H & Angle-Defect Gaussian K)
# --------------------------------------------------------------------------- #

def compute_discrete_curvatures(mesh: M.Mesh) -> dict:
    """Compute signed discrete mean curvature ``H`` (1/m) and Gaussian ``K`` (1/m^2).

    Uses Meyer et al. (2003) cotangent Laplace-Beltrami operator with positive
    barycentric dual areas. Positive ``H`` denotes convex outward curvature
    (``H = +1/R`` for a sphere of radius ``R``, ``H = +1/(2R)`` for a cylinder).
    """
    verts, faces = _validate_mesh(mesh)
    return CotangentMesh(verts, faces).curvatures()


# --------------------------------------------------------------------------- #
# Vector heat logarithmic map
# --------------------------------------------------------------------------- #

def compute_discrete_exp_map(
    mesh: M.Mesh,
    center: Sequence[float] | None = None,
    radius: float = 0.02,
    *,
    up_hint: Sequence[float] | None = None,
    margin: float = 1.25,
    frame: tuple[Sequence[float], Sequence[float], Sequence[float]] | None = None,
    smooth_transport_iters: int = 2,
) -> dict:
    """Compute Discrete Exponential Map geodesic polar coordinates ``(u, v)``.

    Diffuse a horizontal and radial tangent field using the connection
    Laplacian on a padded neighborhood, then integrate geodesic distance.

    Parameters
    ----------
    mesh : atta.mesh.Mesh
        Input triangle mesh (metres).
    center : 3-sequence or None
        3D seed point in metres. If ``None``, selects an informative front-facing
        or high-curvature surface vertex deterministically.
    radius : float
        Nominal STM patch radius in metres (must be > 0).
    up_hint : 3-sequence or None
        Preferred tangent ``+v`` direction.
    margin : float
        Geodesic expansion multiplier beyond ``radius`` (default ``1.25``).
    frame : tuple(e1, e2, n0) or None
        Optional explicit tangent basis to lock alignment across scans/canvas.
    smooth_transport_iters : int
        Light normal smoothing passes used ONLY for tangent transport stability
        across sharp groove sidewalls (default ``2``).

    Returns
    -------
    dict
        Contains ``center``, ``normal``, ``e1``, ``e2``, ``radius``,
        ``roi_vert_ids`` ``(K,)``, ``uv`` ``(K, 2)``, ``geo_dist`` ``(K,)``,
        ``t_u`` ``(K, 3)``, ``t_v`` ``(K, 3)``, ``normals`` ``(K, 3)``,
        ``roi_face_ids`` ``(M,)``, ``local_faces`` ``(M, 3)``.
    """
    verts, faces = _validate_mesh(mesh)
    r = float(radius)
    if not math.isfinite(r) or r <= 0.0:
        raise AttaError("bad_arg", "radius must be finite and > 0 (metres)",
                        path="radius", fix="pass positive radius in metres")

    # Auto-select center if omitted: prefer high-curvature or front-facing surface point
    if center is None:
        curv = compute_discrete_curvatures(mesh)
        vn = curv["vertex_normals"]
        abs_h = np.abs(curv["H"])
        # Exclude extreme numerical outliers (poles)
        p99 = float(np.percentile(abs_h, 99)) if len(abs_h) else 0.0
        p50 = float(np.median(abs_h)) if len(abs_h) else 0.0
        front_score = -vn[:, 1]  # prefer -Y front-facing
        if p99 > p50 * 1.5 + 1.0:
            # Prefer high-curvature feature that is reasonably front-facing
            clipped_h = np.minimum(abs_h, p99)
            score = clipped_h / max(p99, 1e-9) + 0.35 * np.maximum(front_score, 0.0)
            best_v = int(np.argmax(score))
        else:
            # Uniform curvature (sphere/box): pick central front-facing vertex
            b = M.bbox(mesh)
            c_box = np.asarray(b["center"], dtype=np.float64)
            target = np.array([c_box[0], b["min"][1], c_box[2]], dtype=np.float64)
            d2 = np.sum((verts - target) ** 2, axis=1)
            best_v = int(np.argmin(d2))
        seed_pt = verts[best_v]
    else:
        seed_pt = np.asarray(center, dtype=np.float64).reshape(3)
        if not np.isfinite(seed_pt).all():
            raise AttaError("bad_arg", "center must be 3 finite numbers (metres)",
                            path="center", fix="pass center=[x, y, z] in metres")

    # Avoid a second full-mesh normal pass during projection.
    bvh = get_bvh(mesh)
    _, closest, tri, weights = bvh.closest_points(
        seed_pt[None, :], return_barycentrics=True)
    p0, t0, bary = closest[0], int(tri[0]), weights[0]
    max_geo = r * max(float(margin), 1.05)
    # Pad the heat domain to reduce Neumann boundary bias. Use an exact
    # sphere test after broad-phase culling so the domain rotates with the mesh.
    pad = max_geo * 1.5
    cand = np.sort(bvh.query_box_triangles(p0 - pad, p0 + pad))
    a, b, c = verts[faces[cand].T]
    _, d2, _ = _closest_point_on_triangles_vec(np.broadcast_to(p0, a.shape), a, b, c)
    valid = np.any(np.cross(b - a, c - a) != 0., axis=1)
    cand = cand[(d2 <= pad * pad) & valid]
    if not len(cand) or not np.any(cand == t0):
        raise AttaError("bad_mesh", "Scan center projects to degenerate geometry", path="mesh")

    # A second sheet inside the ROI must not enter the Poisson system.
    ids, reverse = np.unique(faces[cand].ravel(), return_inverse=True)
    local = reverse.reshape(-1, 3)
    seed = np.searchsorted(ids, faces[t0])
    graph = sparse.csr_matrix((np.ones(local.size), (local.ravel(), local[:, [1, 2, 0]].ravel())),
                              shape=(len(ids), len(ids)))
    count, labels = sparse.csgraph.connected_components(graph, directed=False)
    if count > 1:
        cand = cand[labels[local[:, 0]] == labels[seed[0]]]
        ids, reverse = np.unique(faces[cand].ravel(), return_inverse=True)
        local = reverse.reshape(-1, 3)
        seed = np.searchsorted(ids, faces[t0])
    geom = CotangentMesh(verts[ids], local)
    # Full incident stars keep displacement normals independent of ROI cuts.
    if center is None:
        normals = vn[ids]
    elif not geom.boundary.any():
        normals = geom.vn
    else:
        # Only boundary vertices can be missing incident triangles.
        normals = geom.vn.copy()
        rim = ids[geom.boundary]
        star = np.zeros(len(verts), dtype=bool)
        star[rim] = True
        star_faces = faces[star[faces].any(axis=1)]
        ring, inverse = np.unique(star_faces.ravel(), return_inverse=True)
        _, _, ring_normals = _face_and_vertex_normals(verts[ring], inverse.reshape(-1, 3))
        normals[geom.boundary] = ring_normals[np.searchsorted(ring, rim)]
    n0_raw = _normalize(bary @ normals[seed])

    if frame is not None:
        e2 = _normalize(frame[1])
        n0 = _normalize(frame[2])
        # Ensure orthonormal right-handed frame
        e2 = _normalize(e2 - float(np.dot(e2, n0)) * n0)
        e1 = _normalize(np.cross(e2, n0))
    else:
        e1, e2, n0 = _tangent_basis(n0_raw, up_hint=up_hint)

    uv, dist, tangent = vector_heat_log(
        geom, seed, bary, p0, e1, e2, n0, normals, smooth_transport_iters)
    # Complete every triangle touching the geodesic disk. A coarse triangle
    # can span the entire disk without having a single vertex inside it.
    core = dist <= max_geo
    core[seed] = True
    keep = core[local].any(axis=1)
    kept, reverse = np.unique(local[keep].ravel(), return_inverse=True)
    kept_vn = normals[kept]
    kept_tu = tangent[kept]
    kept_tv = np.cross(kept_vn, kept_tu)

    return {
        "center": p0,
        "normal": n0,
        "e1": e1,
        "e2": e2,
        "radius": r,
        "roi_vert_ids": ids[kept],
        "uv": uv[kept],
        "geo_dist": dist[kept],
        "t_u": kept_tu,
        "t_v": kept_tv,
        "normals": kept_vn,
        "roi_face_ids": cand[keep],
        "local_faces": reverse.reshape(-1, 3),
    }


# --------------------------------------------------------------------------- #
# Zero-Shrinkage Implicit-Taubin / Biharmonic Curved Baseline
# --------------------------------------------------------------------------- #

def _pcg_columns(matrix, rhs, initial, preconditioner):
    """Warm-start each coordinate, checking convergence before accepting it."""
    result = np.empty_like(rhs)
    for k in range(rhs.shape[1]):
        # SciPy 1.10 and 1.11 accept tol, newer releases use rtol.
        try:
            x, info = cg(matrix, rhs[:, k], x0=initial[:, k], M=preconditioner,
                         rtol=1e-9, atol=0., maxiter=300)
        except TypeError:
            x, info = cg(matrix, rhs[:, k], x0=initial[:, k], M=preconditioner,
                         tol=1e-9, atol=0., maxiter=300)
        if info or not np.isfinite(x).all():
            return splu(matrix.tocsc(), options={"SymmetricMode": True}).solve(rhs)
        result[:, k] = x
    return result


def _taubin_baseline_residual(
    roi_verts: np.ndarray,
    local_faces: np.ndarray,
    radius_m: float,
    median_abs_H: float | None = None,
    *, geometry: CotangentMesh | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute zero-shrinkage curved baseline surface & signed normal residual ``dh`` (m).

    Uses a scale-invariant cotangent screened-biharmonic operator (the implicit
    zero-shrinkage counterpart to Taubin ``lambda/mu`` smoothing) with 2 Huber
    IRLS passes so local grooves and ridges are cleanly separated from smooth
    macro curvature (planes, cylinders, spheres, organic surfaces) with
    sub-0.05mm shrinkage.
    """
    n_v = len(roi_verts)
    if n_v < 6 or len(local_faces) < 4:
        _, _, vn = _face_and_vertex_normals(roi_verts, local_faces)
        return np.zeros(n_v, dtype=np.float64), roi_verts.copy(), vn

    geometry = geometry or CotangentMesh(roi_verts, local_faces)
    is_bnd = geometry.boundary
    interior_ids = np.flatnonzero(~is_bnd)
    if len(interior_ids) == 0:
        return np.zeros(n_v), roi_verts.copy(), geometry.vn

    # Fit in local coordinates to avoid cancellation in the biharmonic RHS.
    origin = roi_verts.mean(axis=0)
    roi_verts = roi_verts - origin
    C = geometry.L
    dual_area = np.maximum(geometry.mass, 1e-18)

    # Biharmonic energy ONLY on interior rows (no open-boundary Laplacian leak).
    # Subtracting the robust macro mean-curvature normal g = 2*A*H_bar*n_macro
    # makes spheres, cylinders, and planes exact zero-shrinkage fixed points
    # (C @ V == g), so only local relief (grooves/ridges) is smoothed away.
    C_int = C[interior_ids, :]
    M_int_inv = sparse.diags(1.0 / dual_area[interior_ids], format="csr")
    B = (C_int.T @ M_int_inv @ C_int).tocsc()

    # Estimate robust macro mean curvature H_bar using the exact same C operator
    vn_init = geometry.vn
    cv_init = C @ roi_verts
    h_int = np.einsum("ij,ij->i", cv_init[interior_ids], vn_init[interior_ids]) / (
        2.0 * dual_area[interior_ids]
    )
    h_macro = float(np.median(h_int)) if len(h_int) else 0.0

    # Smooth macro normal field across the ROI (eliminates sideways tilt inside steep grooves)
    n_smooth_sys = (sparse.diags(dual_area, format="csc") + ((0.18 * float(radius_m)) ** 2) * C.tocsc())
    jacobi = sparse.diags(1.0 / n_smooth_sys.diagonal())
    n_macro = _pcg_columns(n_smooth_sys, dual_area[:, None] * vn_init, vn_init, jacobi)
    nm_len = np.linalg.norm(n_macro, axis=1, keepdims=True)
    n_macro = np.where(nm_len > 1e-12, n_macro / np.where(nm_len > 1e-12, nm_len, 1.0), vn_init)

    # Scale-invariant cutoff length ell_c
    ell_c = 0.32 * float(radius_m)
    beta = ell_c ** 4

    # Initial uniform weights (strong anchor on ROI outer boundary)
    w = np.where(is_bnd, 12.0, 1.0)
    v_sm = roi_verts.copy()
    # Only the data diagonal changes. Its first factor is a strong SPD
    # preconditioner for the subsequent IRLS systems, even on slivers.
    preconditioner = None

    # 3 passes: curvature-preserving implicit Taubin + 2 Huber/Tukey IRLS passes
    for it in range(3):
        g_int = (2.0 * dual_area[interior_ids] * h_macro)[:, None] * n_macro[interior_ids]
        rhs_curv = beta * (C_int.T @ (M_int_inv @ g_int))

        W_mat = sparse.diags(w * dual_area, format="csc")
        A_sys = W_mat + beta * B
        rhs = (w * dual_area)[:, None] * roi_verts + rhs_curv
        if preconditioner is None:
            factor = splu(A_sys, permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True})
            preconditioner = LinearOperator(A_sys.shape, matvec=factor.solve, dtype=float)
            v_sm = factor.solve(rhs)
        else:
            v_sm = _pcg_columns(A_sys, rhs, v_sm, preconditioner)
        _, _, n_tmp = _face_and_vertex_normals(v_sm, local_faces)
        n_macro = n_tmp
        if it < 2:
            res_n = np.abs(np.einsum("ij,ij->i", roi_verts - v_sm, n_tmp))
            med_r = float(np.median(res_n[interior_ids]))
            mad = float(np.median(np.abs(res_n[interior_ids] - med_r))) * 1.4826
            thresh = max(mad * 1.8, 1e-5)
            # Down-weight sculpted groove/ridge outliers while keeping surround & boundary anchored
            robust = 1.0 / (1.0 + (res_n / thresh) ** 4)
            w = np.where(is_bnd, 12.0, np.maximum(robust, 0.015))
            # Refine macro curvature estimate on inlier surround vertices
            inliers = interior_ids[robust[interior_ids] > 0.5]
            if len(inliers) >= 6:
                h_in = np.einsum("ij,ij->i", cv_init[inliers], n_macro[inliers]) / (
                    2.0 * dual_area[inliers]
                )
                h_macro = float(np.median(h_in))

    dh = np.einsum("ij,ij->i", roi_verts - v_sm, n_macro)
    return dh, v_sm + origin, n_macro


# --------------------------------------------------------------------------- #
# 2D Barycentric Triangle Rasterizer (for STM Grid)
# --------------------------------------------------------------------------- #

def _rasterize_uv_attributes(
    uv: np.ndarray,
    local_faces: np.ndarray,
    attr_list: Sequence[np.ndarray],
    radius: float,
    res: int,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Rasterize vertex attributes in ``(u, v) in [-radius, +radius]^2`` onto ``(res, res)``.

    Row 0 corresponds to ``+v`` (top), Col 0 corresponds to ``-u`` (left).
    """
    res = int(res)
    grids = [np.full((res, res), np.nan, dtype=np.float64) for _ in attr_list]
    cov = np.zeros((res, res), dtype=bool)
    if len(local_faces) == 0 or res <= 0:
        return grids, cov

    u_lo, u_hi = -float(radius), float(radius)
    v_lo, v_hi = -float(radius), float(radius)
    du = (u_hi - u_lo) / res
    dv = (v_hi - v_lo) / res

    px_u = u_lo + (np.arange(res, dtype=np.float64) + 0.5) * du
    px_v = v_hi - (np.arange(res, dtype=np.float64) + 0.5) * dv

    tu = uv[local_faces, 0]  # (M, 3)
    tv = uv[local_faces, 1]  # (M, 3)
    ax, ay = tu[:, 0], tv[:, 0]
    bx, by = tu[:, 1], tv[:, 1]
    cx, cy = tu[:, 2], tv[:, 2]
    denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
    valid = np.abs(denom) > 1e-18

    c0 = np.clip(np.floor((tu.min(axis=1) - u_lo) / du).astype(np.int64), 0, res - 1)
    c1 = np.clip(np.ceil((tu.max(axis=1) - u_lo) / du).astype(np.int64), 0, res - 1)
    r0 = np.clip(np.floor((v_hi - tv.max(axis=1)) / dv).astype(np.int64), 0, res - 1)
    r1 = np.clip(np.ceil((v_hi - tv.min(axis=1)) / dv).astype(np.int64), 0, res - 1)

    in_bounds = (
        valid
        & (tu.max(axis=1) >= u_lo) & (tu.min(axis=1) <= u_hi)
        & (tv.max(axis=1) >= v_lo) & (tv.min(axis=1) <= v_hi)
    )
    active = np.nonzero(in_bounds)[0]
    if len(active) == 0:
        return grids, cov

    nr = r1[active] - r0[active] + 1
    nc = c1[active] - c0[active] + 1
    counts = nr * nc
    r0_a, c0_a = r0[active], c0[active]

    chunk_pairs = 800_000
    for i, offset in expanded_indices(counts, chunk_pairs):
        rr = r0_a[i] + offset // nc[i]
        cc = c0_a[i] + offset % nc[i]
        tri_ids = active[i]
        gu = px_u[cc]
        gv = px_v[rr]

        inv_d = 1.0 / denom[tri_ids]
        l0 = ((by[tri_ids] - cy[tri_ids]) * (gu - cx[tri_ids])
              + (cx[tri_ids] - bx[tri_ids]) * (gv - cy[tri_ids])) * inv_d
        l1 = ((cy[tri_ids] - ay[tri_ids]) * (gu - cx[tri_ids])
              + (ax[tri_ids] - cx[tri_ids]) * (gv - cy[tri_ids])) * inv_d
        l2 = 1.0 - l0 - l1

        inside = (l0 >= -1e-7) & (l1 >= -1e-7) & (l2 >= -1e-7)
        if inside.any():
            r_in = rr[inside]
            c_in = cc[inside]
            ti_in = tri_ids[inside]
            w0, w1, w2 = l0[inside], l1[inside], l2[inside]
            f_in = local_faces[ti_in]
            cov[r_in, c_in] = True
            for g_arr, a_src in zip(grids, attr_list):
                vals = (
                    w0 * a_src[f_in[:, 0]]
                    + w1 * a_src[f_in[:, 1]]
                    + w2 * a_src[f_in[:, 2]]
                )
                g_arr[r_in, c_in] = vals

    # Mask outside circular STM stage
    uu, vv = np.meshgrid(px_u, px_v)
    in_disk = (uu * uu + vv * vv) <= (radius * radius * 1.0001)
    cov &= in_disk
    for g_arr in grids:
        g_arr[~cov] = np.nan
    return grids, cov


# --------------------------------------------------------------------------- #
# Colormaps & Braille / ASCII helpers
# --------------------------------------------------------------------------- #

def _diverging_rgb(norm: np.ndarray) -> np.ndarray:
    """Map ``norm in [-1, 1]`` -> RGB ``uint8`` (deep blue -> slate -> gold/red)."""
    t = np.clip(norm, -1.0, 1.0)
    rgb = np.zeros(t.shape + (3,), dtype=np.float64)
    neg = t < 0.0
    pos = ~neg

    # Negative (groove): deep navy/cobalt -> cyan-slate -> neutral gray
    tn = np.clip(-t, 0.0, 1.0)
    rgb[..., 0] = np.where(neg, 0.52 * (1.0 - tn) + 0.08 * tn, rgb[..., 0])
    rgb[..., 1] = np.where(neg, 0.54 * (1.0 - tn) + 0.28 * tn, rgb[..., 1])
    rgb[..., 2] = np.where(neg, 0.56 * (1.0 - tn) + 0.88 * tn, rgb[..., 2])

    # Positive (ridge): neutral gray -> warm amber -> bright gold/red
    tp = np.clip(t, 0.0, 1.0)
    rgb[..., 0] = np.where(pos, 0.52 * (1.0 - tp) + 0.96 * tp, rgb[..., 0])
    rgb[..., 1] = np.where(pos, 0.54 * (1.0 - tp) + 0.42 * tp * (1.0 - 0.5 * tp) + 0.24 * tp, rgb[..., 1])
    rgb[..., 2] = np.where(pos, 0.56 * (1.0 - tp) + 0.14 * tp, rgb[..., 2])

    return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)


def _render_braille_mask(bits_map: np.ndarray) -> list[str]:
    return pxray._braille_lines(bits_map)


def _draw_scale_bar(draw: ImageDraw.ImageDraw, width: int, height: int,
                    mm_per_px: float, label_extra: str = "") -> None:
    """Draw a crisp engineering scale bar in bottom-right corner."""
    target_px = width * 0.22
    raw_mm = max(target_px * mm_per_px, 1e-3)
    # Snap bar length to nice 1 / 2 / 5 * 10^k value
    exp = math.floor(math.log10(raw_mm))
    base = 10.0 ** exp
    nice = base
    for mult in (1.0, 2.0, 5.0, 10.0):
        if mult * base >= raw_mm * 0.7:
            nice = mult * base
            break
    bar_px = max(12, min(int(round(nice / mm_per_px)), int(width * 0.4)))
    margin = max(10, width // 32)
    x1 = width - margin
    x0 = x1 - bar_px
    y0 = height - margin - 6

    draw.rectangle([x0 - 4, y0 - 16, x1 + 4, y0 + 10], fill=(18, 20, 24))
    draw.line([(x0, y0), (x1, y0)], fill=(245, 245, 248), width=3)
    draw.line([(x0, y0 - 4), (x0, y0 + 4)], fill=(245, 245, 248), width=2)
    draw.line([(x1, y0 - 4), (x1, y0 + 4)], fill=(245, 245, 248), width=2)
    font = _load_font(11)
    lbl = f"{nice:g} mm"
    draw.text((x0, y0 - 15), lbl, fill=(240, 242, 245), font=font)
    if label_extra:
        draw.rectangle([margin - 2, margin - 2, min(width - margin, margin + len(label_extra) * 7 + 10), margin + 16],
                       fill=(18, 20, 24))
        draw.text((margin + 2, margin), label_extra, fill=(235, 238, 245), font=font)


# --------------------------------------------------------------------------- #
# 1. STM / AFM Surface-Conforming Contact Microscope
# --------------------------------------------------------------------------- #

def stm_scan(
    mesh: M.Mesh,
    *,
    center: Sequence[float] | None = None,
    radius: float = 0.02,
    up_hint: Sequence[float] | None = None,
    grid_res: int = 48,
    reference_mesh: M.Mesh | None = None,
    out_png: str | Path | None = None,
) -> dict:
    """STM / AFM contact microscope probe using Discrete Exponential Maps.

    Flattens a geodesic circular patch around ``center`` (metres) of nominal
    ``radius`` (metres) into ``[-radius, +radius]^2`` and measures residual
    relief height ``dh(u, v)`` (reported in mm) plus discrete curvatures.

    Parameters
    ----------
    mesh : atta.mesh.Mesh
        Target triangle mesh (metres).
    center : 3-sequence or None
        Seed point in metres (projected to nearest surface point). If ``None``,
        auto-selects an informative high-curvature or front-facing point.
    radius : float
        Scan stage radius in metres (default ``0.02`` = 20 mm).
    up_hint : 3-sequence or None
        Optional ``+v`` orientation hint.
    grid_res : int
        2D STM raster resolution (default ``48`` -> ``48 x 48``).
    reference_mesh : atta.mesh.Mesh or None
        Optional baseline reference mesh. When provided, relief is exact signed
        normal distance from ``mesh`` to ``reference_mesh``. When ``None``, uses
        a zero-shrinkage implicit-Taubin / biharmonic curved baseline.
    out_png : str | Path | None
        Optional path to render a high-contrast Pillow STM relief PNG with
        crosshairs and mm scale bar.
    """
    t0 = time.perf_counter()
    verts, _ = _validate_mesh(mesh)
    res = max(12, min(512, int(grid_res)))

    dem = compute_discrete_exp_map(
        mesh, center=center, radius=radius, up_hint=up_hint, margin=1.25
    )
    roi_vids = dem["roi_vert_ids"]
    roi_verts = verts[roi_vids]
    local_faces = dem["local_faces"]
    uv = dem["uv"]
    r_m = float(dem["radius"])
    r_mm = r_m * 1000.0

    geometry = CotangentMesh(roi_verts, local_faces)
    curvature = geometry.curvatures()
    roi_H, roi_K = curvature["H"], curvature["K"]

    # Residual relief height dh (metres)
    if reference_mesh is not None:
        _validate_mesh(reference_mesh, path="reference_mesh")
        cl = closest_points_on_mesh(roi_verts, reference_mesh)
        dh_m = cl["signed_distances"]
        baseline_mode = "reference_mesh"
    else:
        dh_m, _, _ = _taubin_baseline_residual(roi_verts, local_faces, r_m, geometry=geometry)
        baseline_mode = "taubin_biharmonic"

    dh_mm_verts = dh_m * 1000.0
    H_inv_mm_verts = roi_H * 1e-3
    K_inv_mm2_verts = roi_K * 1e-6

    grids, cov = _rasterize_uv_attributes(
        uv, local_faces, [dh_mm_verts, H_inv_mm_verts, K_inv_mm2_verts], r_m, res
    )
    h_grid_mm, H_grid_inv_mm, K_grid_inv_mm2 = grids

    # Also measure directly on ROI vertices inside disk (captures exact groove floor even
    # if a very narrow groove falls between coarse raster pixel centers)
    in_disk_v = (uv[:, 0] ** 2 + uv[:, 1] ** 2) <= (r_m * r_m * 1.0001)
    if in_disk_v.any():
        v_dh = dh_mm_verts[in_disk_v]
        v_H = H_inv_mm_verts[in_disk_v]
        v_K = K_inv_mm2_verts[in_disk_v]
    else:
        v_dh = dh_mm_verts
        v_H = H_inv_mm_verts
        v_K = K_inv_mm2_verts

    valid_px = h_grid_mm[cov]
    if len(valid_px) > 0:
        min_rel = float(min(valid_px.min(), v_dh.min()))
        max_rel = float(max(valid_px.max(), v_dh.max()))
        rms_rel = float(np.sqrt(np.mean(valid_px ** 2)))
        h_stats = {
            "p05": round(float(np.percentile(valid_px, 5)), 4),
            "p25": round(float(np.percentile(valid_px, 25)), 4),
            "p50": round(float(np.percentile(valid_px, 50)), 4),
            "p75": round(float(np.percentile(valid_px, 75)), 4),
            "p95": round(float(np.percentile(valid_px, 95)), 4),
        }
        curv_p95 = float(np.percentile(np.abs(H_grid_inv_mm[cov]), 95))
        gauss_p95 = float(np.percentile(np.abs(K_grid_inv_mm2[cov]), 95))
    else:
        min_rel = float(v_dh.min()) if len(v_dh) else 0.0
        max_rel = float(v_dh.max()) if len(v_dh) else 0.0
        rms_rel = float(np.sqrt(np.mean(v_dh ** 2))) if len(v_dh) else 0.0
        h_stats = {"p05": 0.0, "p25": 0.0, "p50": 0.0, "p75": 0.0, "p95": 0.0}
        curv_p95 = float(np.percentile(np.abs(v_H), 95)) if len(v_H) else 0.0
        gauss_p95 = float(np.percentile(np.abs(v_K), 95)) if len(v_K) else 0.0

    groove_depth_mm = max(0.0, -min_rel)
    ridge_height_mm = max(0.0, max_rel)

    # Smoothness score (0..100): high when residual relief RMS is negligible vs stage size
    rel_scale = max(0.04 * r_mm, 0.25)
    smoothness_score = float(100.0 * math.exp(-rms_rel / rel_scale))
    smoothness_score = max(0.0, min(100.0, smoothness_score))

    # Compact ASCII heightmap (~32x16 chars)
    ascii_cols = min(36, res)
    ascii_rows = max(8, ascii_cols // 2)
    r_idx = np.linspace(0, res - 1, ascii_rows).astype(int)
    c_idx = np.linspace(0, res - 1, ascii_cols).astype(int)
    sub_h = h_grid_mm[np.ix_(r_idx, c_idx)]
    sub_cov = cov[np.ix_(r_idx, c_idx)]

    span_abs = max(abs(min_rel), abs(max_rel), 1e-4)
    valid = sub_cov & np.isfinite(sub_h)
    value = np.clip(np.where(valid, sub_h / span_abs, 0.), -1., 1.)
    index = np.rint((value + 1) * 0.5 * (len(_DIV_RAMP) - 1)).astype(int)
    ascii_lines = pxray._ramp_lines(" " + _DIV_RAMP, np.where(valid, index + 1, 0))

    # 2x4 Unicode Braille contour map (highlights relief iso-contours & steep steps)
    filled = np.where(cov, h_grid_mm, 0.0)
    gx = np.abs(np.diff(filled, axis=1, prepend=filled[:, :1]))
    gy = np.abs(np.diff(filled, axis=0, prepend=filled[:1, :]))
    grad = np.hypot(gx, gy)
    g_thresh = max(float(np.percentile(grad[cov], 82)) if cov.any() else 0.0, 0.03 * span_abs)
    padded = np.pad(cov, 1, mode="constant", constant_values=False)
    rim = cov & ~(padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:])
    braille_bits = rim | (cov & (grad >= g_thresh) & (grad > 1e-4))
    braille_lines = _render_braille_mask(braille_bits)

    center_mm = [round(float(x) * 1000.0, 3) for x in dem["center"]]
    normal_list = [round(float(x), 6) for x in dem["normal"]]
    e1_list = [round(float(x), 6) for x in dem["e1"]]
    e2_list = [round(float(x), 6) for x in dem["e2"]]

    canvas_frame = {
        "center_mm": center_mm,
        "normal": normal_list,
        "e1": e1_list,
        "e2": e2_list,
        "radius_mm": round(r_mm, 3),
    }

    out: dict[str, Any] = {
        "ok": True,
        "schema": STM_SCHEMA,
        "baseline_mode": baseline_mode,
        "center_mm": center_mm,
        "normal": normal_list,
        "e1": e1_list,
        "e2": e2_list,
        "radius_mm": round(r_mm, 3),
        "grid_res": res,
        "coverage": round(float(cov.mean()), 4),
        "min_relief_mm": round(min_rel, 4),
        "max_relief_mm": round(max_rel, 4),
        "rms_relief_mm": round(rms_rel, 4),
        "groove_depth_mm": round(groove_depth_mm, 4),
        "ridge_height_mm": round(ridge_height_mm, 4),
        "mean_curvature_p95_inv_mm": round(curv_p95, 5),
        "gaussian_curvature_p95_inv_mm2": round(gauss_p95, 6),
        "smoothness_score": round(smoothness_score, 2),
        "height_grid_mm": {
            "shape": [res, res],
            "min_mm": round(min_rel, 4),
            "max_mm": round(max_rel, 4),
            **h_stats,
        },
        "_height_grid_mm": h_grid_mm,
        "ascii": ascii_lines,
        "ascii_legend": (
            f"space=outside, {_DIV_RAMP} = groove({-span_abs:.2f}mm) .. flat(0) .. ridge(+{span_abs:.2f}mm)"
        ),
        "braille": braille_lines,
        "canvas_frame": canvas_frame,
        "ms": _ms(t0),
    }

    if out_png is not None:
        out_path = Path(out_png)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        img_size = max(320, min(512, res * 6))
        norm_g = np.where(cov, h_grid_mm / span_abs, 0.0)
        rgb = _diverging_rgb(norm_g)
        bg = np.array([22, 24, 28], dtype=np.uint8)
        rgb[~cov] = bg

        img = Image.fromarray(rgb, mode="RGB").resize(
            (img_size, img_size), resample=Image.Resampling.BILINEAR
        )
        draw = ImageDraw.Draw(img)
        mid = img_size // 2
        # Subtle crosshairs & stage boundary ring
        draw.ellipse([2, 2, img_size - 3, img_size - 3], outline=(110, 118, 130), width=1)
        draw.line([(mid, 8), (mid, img_size - 9)], fill=(200, 210, 220), width=1)
        draw.line([(8, mid), (img_size - 9, mid)], fill=(200, 210, 220), width=1)
        mm_per_px = (2.0 * r_mm) / float(img_size)
        _draw_scale_bar(
            draw, img_size, img_size, mm_per_px,
            label_extra=f"STM dh:[{min_rel:+.2f}, {max_rel:+.2f}]mm",
        )
        img.save(out_path, format="PNG")
        img_rec = {
            "mode": "stm_height",
            "path": str(out_path),
            "abs_path": str(out_path.resolve()),
            "width": img_size,
            "height": img_size,
        }
        out["image"] = img_rec
        out["images"] = [img_rec]

    return out


# --------------------------------------------------------------------------- #
# 2. 3D Laser Line Profilometer & Curvature Comb
# --------------------------------------------------------------------------- #

def _chain_segments_2d(p0: np.ndarray, p1: np.ndarray,
                       edge_ids: np.ndarray) -> list[tuple[np.ndarray, bool]]:
    """Each crossed mesh edge is one node, independent of coordinate scale."""
    if len(p0) == 0:
        return []
    _, first, inverse = np.unique(edge_ids.ravel(), return_index=True, return_inverse=True)
    node_pos = np.stack((p0, p1), axis=1).reshape(-1, 2)[first]
    directed_edges = inverse.reshape(-1, 2).tolist()
    n_nodes = len(first)

    # Undirected adjacency with edge indices so both closed & open chains trace cleanly
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n_nodes)]
    for ei, (u, v) in enumerate(directed_edges):
        adj[u].append((v, ei))
        adj[v].append((u, ei))

    used = np.zeros(len(directed_edges), dtype=bool)
    polylines: list[tuple[np.ndarray, bool]] = []

    def _trace(start_node: int, first_edge: int, first_next: int) -> tuple[np.ndarray, bool]:
        chain = [start_node, first_next]
        used[first_edge] = True
        cur = first_next
        while True:
            nxt_found = None
            for nb, ei in adj[cur]:
                if not used[ei]:
                    # Prefer continuing smoothly if branch occurs
                    nxt_found = (nb, ei)
                    break
            if nxt_found is None:
                break
            nb, ei = nxt_found
            used[ei] = True
            if nb == start_node:
                return node_pos[chain], True
            chain.append(nb)
            cur = nb
        return node_pos[chain], False

    # Trace open chains first (starting from degree-1 endpoints)
    for u in range(n_nodes):
        if len(adj[u]) == 1:
            nb, ei = adj[u][0]
            if not used[ei]:
                pts, closed = _trace(u, ei, nb)
                if len(pts) >= 2:
                    polylines.append((pts, closed))

    # Trace remaining closed loops
    for ei, (u, v) in enumerate(directed_edges):
        if not used[ei]:
            pts, closed = _trace(u, ei, v)
            if len(pts) >= 3 or (not closed and len(pts) >= 2):
                polylines.append((pts, closed))

    # Sort longest arc-length first
    def _arc_len(item: tuple[np.ndarray, bool]) -> float:
        pts, closed = item
        diffs = np.diff(pts, axis=0)
        total = float(np.linalg.norm(diffs, axis=1).sum())
        if closed and len(pts) >= 2:
            total += float(np.linalg.norm(pts[0] - pts[-1]))
        return total

    polylines.sort(key=_arc_len, reverse=True)
    return polylines


def _clean_micro_segments(pts: np.ndarray, is_closed: bool,
                          min_len: float) -> np.ndarray:
    """Drop tiny sliver vertices shorter than ``min_len`` while preserving corners."""
    n = len(pts)
    if n <= 3:
        return pts
    out = [pts[0]]
    for i in range(1, n):
        if float(np.linalg.norm(pts[i] - out[-1])) >= min_len:
            out.append(pts[i])
    if is_closed and len(out) > 3 and float(np.linalg.norm(out[-1] - out[0])) < min_len:
        out.pop()
    return np.asarray(out, dtype=np.float64)


def _menger_curvature(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Signed 2D Menger circumcircle curvature ``kappa`` (1/unit) through ``a, b, c``."""
    ab = b - a
    bc = c - b
    ca = a - c
    la = float(math.hypot(ab[0], ab[1]))
    lb = float(math.hypot(bc[0], bc[1]))
    lc = float(math.hypot(ca[0], ca[1]))
    denom = la * lb * lc
    if denom < 1e-24:
        return 0.0
    cross2 = float(ab[0] * (c[1] - a[1]) - ab[1] * (c[0] - a[0]))
    return (2.0 * cross2) / denom


def _analyze_polyline_mm(
    pts_mm: np.ndarray,
    is_closed: bool,
    g1_angle_deg: float = 15.0,
    poly_idx: int = 0,
) -> dict:
    """Compute arc-length curvature ``kappa(s)``, ``dk/ds``, G1 breaks & ripple."""
    n = len(pts_mm)
    if n < 3:
        return {
            "n_points": n, "is_closed": is_closed, "arc_length_mm": 0.0,
            "s_mm": np.zeros(n), "kappa_inv_mm": np.zeros(n),
            "dk_ds_inv_mm2": np.zeros(n), "turn_deg": np.zeros(n),
            "normals_2d": np.zeros((n, 2)), "g1_breaks": [],
            "g2_spikes": 0, "ripple_rms": 0.0,
        }

    # Segment lengths & cumulative arc length
    nxt_pts = np.roll(pts_mm, -1, axis=0)
    seg_vecs = nxt_pts - pts_mm
    seg_lens = np.linalg.norm(seg_vecs, axis=1)
    if not is_closed:
        seg_lens[-1] = 0.0

    s_mm = np.zeros(n, dtype=np.float64)
    if n > 1:
        s_mm[1:] = np.cumsum(seg_lens[:-1])
    total_len = float(seg_lens.sum()) if is_closed else float(s_mm[-1])

    # Unit tangents & vertex turning angles (deg)
    safe_l = np.maximum(seg_lens, 1e-12)
    tang = seg_vecs / safe_l[:, None]
    if not is_closed:
        tang[-1] = tang[-2]

    prev_tang = np.roll(tang, 1, axis=0)
    if not is_closed:
        prev_tang[0] = tang[0]

    dot_t = np.clip(np.einsum("ij,ij->i", prev_tang, tang), -1.0, 1.0)
    cross_t = prev_tang[:, 0] * tang[:, 1] - prev_tang[:, 1] * tang[:, 0]
    turn_deg = np.degrees(np.arctan2(cross_t, dot_t))
    if not is_closed:
        turn_deg[0] = 0.0
        turn_deg[-1] = 0.0

    # G1 tangent breaks
    is_g1 = np.abs(turn_deg) > float(g1_angle_deg)
    g1_breaks = []
    for i in np.nonzero(is_g1)[0].tolist():
        g1_breaks.append({
            "u_mm": round(float(pts_mm[i, 0]), 3),
            "v_mm": round(float(pts_mm[i, 1]), 3),
            "s_mm": round(float(s_mm[i]), 3),
            "angle_deg": round(float(abs(turn_deg[i])), 2),
            "signed_angle_deg": round(float(turn_deg[i]), 2),
            "polyline": poly_idx,
        })

    # Vertex 2D unit normals (left-hand perpendicular of average tangent)
    avg_t = prev_tang + tang
    avg_len = np.linalg.norm(avg_t, axis=1, keepdims=True)
    avg_t = np.where(avg_len > 1e-12, avg_t / np.where(avg_len > 1e-12, avg_len, 1.0), tang)
    normals_2d = np.column_stack([-avg_t[:, 1], avg_t[:, 0]])

    # 3-point Menger curvature with minimum chord stride (avoids sliver-edge noise
    # while never bridging across a G1 corner break)
    pos_segs = seg_lens[seg_lens > 1e-9]
    med_seg = float(np.median(pos_segs)) if len(pos_segs) else 1.0
    min_chord = max(med_seg * 0.75, total_len / 128.0)

    kappa = np.zeros(n, dtype=np.float64)
    for i in range(n):
        if is_g1[i] or (not is_closed and (i == 0 or i == n - 1)):
            kappa[i] = 0.0
            continue
        # Step backward until chord >= min_chord or hitting G1 break / end
        ib = i
        acc = 0.0
        for _ in range(min(8, n // 2)):
            prev_i = (ib - 1) % n if is_closed else ib - 1
            if prev_i < 0:
                break
            acc += float(seg_lens[prev_i])
            ib = prev_i
            if is_g1[ib] or acc >= min_chord:
                break
        # Step forward
        ifw = i
        acc = 0.0
        for _ in range(min(8, n // 2)):
            nxt_i = (ifw + 1) % n if is_closed else ifw + 1
            if nxt_i >= n:
                break
            acc += float(seg_lens[ifw])
            ifw = nxt_i
            if is_g1[ifw] or acc >= min_chord:
                break
        if ib != i and ifw != i and ib != ifw:
            kappa[i] = _menger_curvature(pts_mm[ib], pts_mm[i], pts_mm[ifw])

    # Curvature derivative dk/ds (1/mm^2) across non-G1 pairs
    dk_ds = np.zeros(n, dtype=np.float64)
    smooth_pair = np.zeros(n, dtype=bool)
    for i in range(n):
        nxt_i = (i + 1) % n if is_closed else i + 1
        if nxt_i >= n or is_g1[i] or is_g1[nxt_i]:
            continue
        ds = float(seg_lens[i])
        if ds > 1e-9:
            dk_ds[i] = (kappa[nxt_i] - kappa[i]) / ds
            smooth_pair[i] = True

    # G2 spikes: sharp curvature derivative outliers along smooth segments
    abs_dk = np.abs(dk_ds[smooth_pair])
    g2_spikes = 0
    if len(abs_dk) >= 4:
        med_dk = float(np.median(abs_dk))
        mad_dk = float(np.median(np.abs(abs_dk - med_dk))) * 1.4826
        k_scale = max(float(np.percentile(np.abs(kappa[~is_g1]), 90)) if (~is_g1).any() else 0.0, 0.02)
        spike_thresh = max(med_dk + 5.0 * mad_dk, 0.25 * k_scale / max(med_seg, 0.2), 0.02)
        g2_spikes = int((abs_dk > spike_thresh).sum())

    # High-frequency curvature ripple RMS: residual after local 5-point smoothing on smooth spans
    ripple_res: list[float] = []
    if n >= 5:
        for i in range(n):
            if is_g1[i]:
                continue
            vals = []
            ok_win = True
            for off in (-2, -1, 0, 1, 2):
                idx = (i + off) % n if is_closed else i + off
                if idx < 0 or idx >= n or is_g1[idx]:
                    ok_win = False
                    break
                vals.append(float(kappa[idx]))
            if ok_win:
                smooth_k = (vals[0] + 2.0 * vals[1] + 2.0 * vals[2] + 2.0 * vals[3] + vals[4]) / 8.0
                ripple_res.append(float(kappa[i]) - smooth_k)
    ripple_rms = float(np.sqrt(np.mean(np.square(ripple_res)))) if ripple_res else 0.0

    return {
        "n_points": n,
        "is_closed": is_closed,
        "arc_length_mm": total_len,
        "s_mm": s_mm,
        "kappa_inv_mm": kappa,
        "dk_ds_inv_mm2": dk_ds,
        "turn_deg": turn_deg,
        "normals_2d": normals_2d,
        "g1_breaks": g1_breaks,
        "g2_spikes": g2_spikes,
        "ripple_rms": ripple_rms,
    }


def laser_profile(
    mesh: M.Mesh,
    *,
    origin: Sequence[float] | None = None,
    normal: Sequence[float] = (0.0, 1.0, 0.0),
    roi_center: Sequence[float] | None = None,
    roi_radius: float | None = None,
    g1_angle_deg: float = 15.0,
    out_png: str | Path | None = None,
) -> dict:
    """3D Laser Line Profilometer & Curvature Comb.

    Slices ``mesh`` with plane ``(p - origin) . normal = 0`` (metres), chains
    exact intersection segments into ordered 2D polylines, computes Menger
    curvature ``kappa(s)`` (1/mm), detects G1 tangent breaks and G2 curvature
    spikes, scores Class-A fairness (0..100), and renders ASCII + optional PNG
    curvature comb.
    """
    t0 = time.perf_counter()
    verts, faces = _validate_mesh(mesh)
    n_raw = np.asarray(normal, dtype=np.float64).reshape(3)
    if not np.isfinite(n_raw).all() or float(np.linalg.norm(n_raw)) < 1e-12:
        raise AttaError("bad_arg", "normal must be a non-zero 3D vector",
                        path="normal", fix="pass e.g. normal=(0, 1, 0)")
    n_ax = n_raw / float(np.linalg.norm(n_raw))

    b = M.bbox(mesh)
    if origin is not None:
        orig = np.asarray(origin, dtype=np.float64).reshape(3)
    elif roi_center is not None:
        orig = np.asarray(roi_center, dtype=np.float64).reshape(3)
    else:
        orig = np.asarray(b["center"], dtype=np.float64)

    u_ax, v_ax, n_ax = _tangent_basis(n_ax)

    # Simulation of Simplicity: deterministic positive tie-break at exact d == 0
    eps_sos = 1e-11
    d_v = (verts - orig) @ n_ax
    d_v = np.where(d_v >= 0.0, np.maximum(d_v, eps_sos), d_v)

    df = d_v[faces]  # (F, 3)
    below = df < 0.0
    n_below = below.sum(axis=1)
    hit_f = (n_below == 1) | (n_below == 2)

    if not hit_f.any():
        return {
            "ok": True,
            "schema": LASER_SCHEMA,
            "origin_mm": [round(float(x) * 1000.0, 3) for x in orig],
            "normal": [round(float(x), 6) for x in n_ax],
            "n_polylines": 0,
            "total_arc_length_mm": 0.0,
            "g1_break_count": 0,
            "g1_breaks": [],
            "g2_spikes": 0,
            "ripple_rms": 0.0,
            "fairness_score": 0.0,
            "curvature_inv_mm": {"min": 0.0, "max": 0.0, "median": 0.0, "abs_p95": 0.0, "radius_median_mm": None},
            "ascii": ["(no intersection with plane)"],
            "ms": _ms(t0),
        }

    f_sub = faces[hit_f]
    va, vb, vc = verts[f_sub.T]
    fn_ok = np.cross(vb - va, vc - va)
    below_sub = below[hit_f]
    fi, corner = np.nonzero(below_sub != below_sub[:, [1, 2, 0]])
    a, b_id = f_sub[fi, corner], f_sub[fi, (corner + 1) % 3]
    lo, hi = np.minimum(a, b_id), np.maximum(a, b_id)
    edge_ids = (lo * len(verts) + hi).reshape(-1, 2)
    t = d_v[lo] / (d_v[lo] - d_v[hi])
    points = verts[lo] + t[:, None] * (verts[hi] - verts[lo])
    p0_3d, p1_3d = points[::2], points[1::2]

    # Optional spherical ROI clip
    if roi_center is not None and roi_radius is not None:
        rc = np.asarray(roi_center, dtype=np.float64).reshape(3)
        rr = float(roi_radius)
        if rr <= 0.0:
            raise AttaError("bad_arg", "roi_radius must be > 0", path="roi_radius",
                            fix="pass positive roi_radius in metres")
        mid_3d = 0.5 * (p0_3d + p1_3d)
        in_roi = (
            (np.linalg.norm(p0_3d - rc, axis=1) <= rr)
            | (np.linalg.norm(p1_3d - rc, axis=1) <= rr)
            | (np.linalg.norm(mid_3d - rc, axis=1) <= rr)
        )
        p0_3d = p0_3d[in_roi]
        p1_3d = p1_3d[in_roi]
        fn_ok = fn_ok[in_roi]
        edge_ids = edge_ids[in_roi]

    # Project to 2D section plane (u, v) in metres
    rel0 = p0_3d - orig
    rel1 = p1_3d - orig
    p0_2d = np.column_stack([rel0 @ u_ax, rel0 @ v_ax])
    p1_2d = np.column_stack([rel1 @ u_ax, rel1 @ v_ax])

    # Consistent segment orientation via outward face normal
    seg = p1_2d - p0_2d
    fn_u = fn_ok @ u_ax
    fn_v = fn_ok @ v_ax
    orient = seg[:, 0] * fn_v - seg[:, 1] * fn_u
    flip = orient < 0.0
    if flip.any():
        tmp = p0_2d[flip].copy()
        p0_2d[flip] = p1_2d[flip]
        p1_2d[flip] = tmp
        edge_ids[flip] = edge_ids[flip, ::-1]

    diag = max(float(b["diag"]), 1e-6)
    raw_polys = _chain_segments_2d(p0_2d, p1_2d, edge_ids)

    min_seg_m = max(1e-6, 1e-4 * diag)
    polylines_mm: list[tuple[np.ndarray, bool]] = []
    analyses: list[dict] = []
    for p_idx, (pts_m, is_closed) in enumerate(raw_polys):
        cleaned_m = _clean_micro_segments(pts_m, is_closed, min_len=min_seg_m)
        if len(cleaned_m) < 3:
            continue
        pts_mm = cleaned_m * 1000.0
        polylines_mm.append((pts_mm, is_closed))
        analyses.append(_analyze_polyline_mm(pts_mm, is_closed, g1_angle_deg=g1_angle_deg, poly_idx=p_idx))

    if not analyses:
        return {
            "ok": True,
            "schema": LASER_SCHEMA,
            "origin_mm": [round(float(x) * 1000.0, 3) for x in orig],
            "normal": [round(float(x), 6) for x in n_ax],
            "n_polylines": 0,
            "total_arc_length_mm": 0.0,
            "g1_break_count": 0,
            "g1_breaks": [],
            "g2_spikes": 0,
            "ripple_rms": 0.0,
            "fairness_score": 0.0,
            "curvature_inv_mm": {"min": 0.0, "max": 0.0, "median": 0.0, "abs_p95": 0.0, "radius_median_mm": None},
            "ascii": ["(degenerate section)"],
            "ms": _ms(t0),
        }

    all_g1: list[dict] = []
    total_g2 = 0
    total_arc = 0.0
    all_kappa_smooth: list[np.ndarray] = []
    weighted_ripple_sq = 0.0
    total_pts = 0

    for an in analyses:
        all_g1.extend(an["g1_breaks"])
        total_g2 += int(an["g2_spikes"])
        total_arc += float(an["arc_length_mm"])
        total_pts += int(an["n_points"])
        k_arr = an["kappa_inv_mm"]
        non_break = np.abs(an["turn_deg"]) <= float(g1_angle_deg)
        if non_break.any():
            all_kappa_smooth.append(k_arr[non_break])
        weighted_ripple_sq += (an["ripple_rms"] ** 2) * max(1, an["n_points"])

    ripple_rms = math.sqrt(weighted_ripple_sq / max(1, total_pts))
    k_cat = np.concatenate(all_kappa_smooth) if all_kappa_smooth else np.zeros(1)
    k_abs = np.abs(k_cat)
    k_med = float(np.median(k_cat))
    k_abs_med = float(np.median(k_abs))
    rad_med = round(1.0 / k_abs_med, 3) if k_abs_med > 1e-6 else None

    # Compute Class-A fairness score (0..100)
    all_pts_mm = np.vstack([p for p, _ in polylines_mm])
    span_mm = max(float(np.linalg.norm(all_pts_mm.max(axis=0) - all_pts_mm.min(axis=0))), 1.0)
    g1_angle_sum = sum(float(br["angle_deg"]) for br in all_g1)
    g1_pen = min(65.0, len(all_g1) * 10.0 + 0.08 * g1_angle_sum)
    dimless_ripple = ripple_rms * span_mm
    ripple_pen = 45.0 * (1.0 - math.exp(-1.5 * dimless_ripple))
    spike_ratio = total_g2 / max(1.0, total_pts / 6.0)
    spike_pen = 20.0 * min(1.0, spike_ratio)
    fairness_score = max(0.0, min(100.0, 100.0 - g1_pen - ripple_pen - spike_pen))

    # Build ASCII profile + curvature comb diagram (44 x 20)
    cols, rows = 44, 20
    canvas = [[" " for _ in range(cols)] for _ in range(rows)]
    u_min, v_min = float(all_pts_mm[:, 0].min()), float(all_pts_mm[:, 1].min())
    u_max, v_max = float(all_pts_mm[:, 0].max()), float(all_pts_mm[:, 1].max())
    u_span = max(u_max - u_min, 1e-3)
    v_span = max(v_max - v_min, 1e-3)
    pad_u, pad_v = 0.16 * u_span, 0.16 * v_span
    u_lo, u_hi = u_min - pad_u, u_max + pad_u
    v_lo, v_hi = v_min - pad_v, v_max + pad_v

    k_vis_max = max(float(np.percentile(k_abs, 95)) if len(k_abs) else 0.0, 1e-4)
    comb_len_mm = 0.12 * max(u_span, v_span)

    def _to_rc(u_val: float, v_val: float) -> tuple[int, int]:
        c = int(round((u_val - u_lo) / max(u_hi - u_lo, 1e-9) * (cols - 1)))
        r = int(round((v_hi - v_val) / max(v_hi - v_lo, 1e-9) * (rows - 1)))
        return max(0, min(rows - 1, r)), max(0, min(cols - 1, c))

    # Draw comb needles first, then curve, then G1 breaks on top
    for (pts_mm, _), an in zip(polylines_mm, analyses):
        k_arr = an["kappa_inv_mm"]
        n2d = an["normals_2d"]
        step = max(1, len(pts_mm) // 48)
        for i in range(0, len(pts_mm), step):
            kn = max(-1.0, min(1.0, float(k_arr[i]) / k_vis_max))
            if abs(kn) < 0.08:
                continue
            tip = pts_mm[i] + n2d[i] * (kn * comb_len_mm)
            for frac in (0.5, 1.0):
                p_m = pts_mm[i] + (tip - pts_mm[i]) * frac
                rr, cc = _to_rc(float(p_m[0]), float(p_m[1]))
                if canvas[rr][cc] == " ":
                    canvas[rr][cc] = ":" if frac < 1.0 else "+"
        for pt in pts_mm:
            rr, cc = _to_rc(float(pt[0]), float(pt[1]))
            canvas[rr][cc] = "#"

    for br in all_g1:
        rr, cc = _to_rc(br["u_mm"], br["v_mm"])
        canvas[rr][cc] = "!"

    ascii_lines = ["".join(row) for row in canvas]

    out: dict[str, Any] = {
        "ok": True,
        "schema": LASER_SCHEMA,
        "origin_mm": [round(float(x) * 1000.0, 3) for x in orig],
        "normal": [round(float(x), 6) for x in n_ax],
        "u_axis": [round(float(x), 6) for x in u_ax],
        "v_axis": [round(float(x), 6) for x in v_ax],
        "n_polylines": len(polylines_mm),
        "total_arc_length_mm": round(total_arc, 3),
        "g1_break_count": len(all_g1),
        "g1_breaks": all_g1,
        "g2_spikes": int(total_g2),
        "ripple_rms": round(ripple_rms, 5),
        "fairness_score": round(fairness_score, 2),
        "curvature_inv_mm": {
            "min": round(float(k_cat.min()), 5),
            "max": round(float(k_cat.max()), 5),
            "mean": round(float(k_cat.mean()), 5),
            "median": round(k_med, 5),
            "abs_median": round(k_abs_med, 5),
            "abs_p95": round(float(np.percentile(k_abs, 95)), 5),
            "std": round(float(k_cat.std()), 5),
            "radius_median_mm": rad_med,
        },
        "polylines": [
            {
                "index": i,
                "n_points": an["n_points"],
                "is_closed": an["is_closed"],
                "arc_length_mm": round(an["arc_length_mm"], 3),
                "g1_breaks": len(an["g1_breaks"]),
                "g2_spikes": an["g2_spikes"],
                "ripple_rms": round(an["ripple_rms"], 5),
            }
            for i, an in enumerate(analyses)
        ],
        "ascii": ascii_lines,
        "ascii_legend": "#=section curve, :+=curvature comb needles, !=G1 tangent break (>15 deg)",
        "ms": _ms(t0),
    }

    if out_png is not None:
        out_path = Path(out_png)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        img_sz = 512
        img = Image.new("RGB", (img_sz, img_sz), (20, 23, 28))
        draw = ImageDraw.Draw(img)

        # Uniform aspect-preserving viewport with room for comb needles
        half_span = max(u_span, v_span) * 0.68
        uc = 0.5 * (u_min + u_max)
        vc = 0.5 * (v_min + v_max)
        px_per_mm = (img_sz * 0.86) / max(2.0 * half_span, 1e-3)

        def _to_px(u_val: float, v_val: float) -> tuple[float, float]:
            return (
                img_sz * 0.5 + (u_val - uc) * px_per_mm,
                img_sz * 0.5 - (v_val - vc) * px_per_mm,
            )

        # Subtle background grid
        for frac in (-0.5, 0.0, 0.5):
            gx, _ = _to_px(uc + frac * half_span, vc)
            _, gy = _to_px(uc, vc + frac * half_span)
            draw.line([(gx, 12), (gx, img_sz - 12)], fill=(34, 38, 46), width=1)
            draw.line([(12, gy), (img_sz - 12, gy)], fill=(34, 38, 46), width=1)

        comb_px_scale = 0.14 * max(u_span, v_span)

        # Draw curvature comb needles & outer envelope
        for (pts_mm, is_closed), an in zip(polylines_mm, analyses):
            k_arr = an["kappa_inv_mm"]
            n2d = an["normals_2d"]
            tips_px = []
            for i in range(len(pts_mm)):
                kn = max(-1.5, min(1.5, float(k_arr[i]) / k_vis_max))
                p_xy = _to_px(float(pts_mm[i, 0]), float(pts_mm[i, 1]))
                tip = pts_mm[i] + n2d[i] * (kn * comb_px_scale)
                t_xy = _to_px(float(tip[0]), float(tip[1]))
                tips_px.append(t_xy)
                # Color needle by signed curvature (blue concave, orange/red convex)
                mag = min(1.0, abs(kn))
                if kn >= 0.0:
                    col = (int(80 + 175 * mag), int(190 - 95 * mag), int(120 - 80 * mag))
                else:
                    col = (int(60 + 20 * mag), int(145 - 30 * mag), int(180 + 75 * mag))
                draw.line([p_xy, t_xy], fill=col, width=1)

            # Outer comb envelope
            if len(tips_px) >= 2:
                env_pts = tips_px + ([tips_px[0]] if is_closed else [])
                draw.line(env_pts, fill=(225, 165, 75), width=1)

            # Crisp section curve on top
            curve_px = [_to_px(float(p[0]), float(p[1])) for p in pts_mm]
            if is_closed and len(curve_px) >= 2:
                curve_px.append(curve_px[0])
            draw.line(curve_px, fill=(242, 248, 255), width=2)

        # Highlight G1 tangent breaks
        for br in all_g1:
            bx, by = _to_px(br["u_mm"], br["v_mm"])
            r_dot = 5
            draw.ellipse([bx - r_dot, by - r_dot, bx + r_dot, by + r_dot],
                         outline=(255, 72, 72), width=2)

        _draw_scale_bar(
            draw, img_sz, img_sz, 1.0 / px_per_mm,
            label_extra=f"Laser fair={fairness_score:.0f} G1={len(all_g1)} k={k_abs_med:.3f}/mm",
        )
        img.save(out_path, format="PNG")
        img_rec = {
            "mode": "laser_comb",
            "path": str(out_path),
            "abs_path": str(out_path.resolve()),
            "width": img_sz,
            "height": img_sz,
        }
        out["image"] = img_rec
        out["images"] = [img_rec]

    return out


# --------------------------------------------------------------------------- #
# 3. 50ms Headless Optical Scanner (Pure NumPy Vectorized Z-Buffer)
# --------------------------------------------------------------------------- #

def _optical_camera_frame(view: str | Sequence[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    if isinstance(view, str):
        key = view.strip().lower()
        if key in pxray.VIEW_BASIS:
            u, v, d = pxray._camera_frame(key)
            return u, v, d, key
        if key in _EXTRA_VIEWS:
            d_raw, up_raw = _EXTRA_VIEWS[key]
            d = _normalize(d_raw)
            u = _normalize(np.cross(d, up_raw), fallback=(1.0, 0.0, 0.0))
            v = _normalize(np.cross(u, d), fallback=(0.0, 0.0, 1.0))
            return u, v, d, key
        known = sorted(list(pxray.VIEW_BASIS.keys()) + list(_EXTRA_VIEWS.keys()))
        raise AttaError(
            "bad_view", f"unknown view {view!r} (expected one of {', '.join(known)})",
            path="views", fix="use e.g. views=('iso', 'front')",
        )
    # Custom 3D view direction vector
    d = _normalize(np.asarray(view, dtype=np.float64))
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(d, up))) > 0.95:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u = _normalize(np.cross(d, up), fallback=(1.0, 0.0, 0.0))
    v = _normalize(np.cross(u, d), fallback=(0.0, 1.0, 0.0))
    return u, v, d, "custom"


def _rasterize_gbuffer(
    verts: np.ndarray,
    faces: np.ndarray,
    fn: np.ndarray,
    u_ax: np.ndarray,
    v_ax: np.ndarray,
    d_ax: np.ndarray,
    res: int,
    *,
    roi_center: Sequence[float] | None = None,
    roi_radius: float | None = None,
    cull_backfaces: bool = True,
) -> dict:
    """Blazing-fast pure-NumPy z-buffer rasterizer producing a pixel G-buffer."""
    h = w = int(res)
    pu = verts @ u_ax
    pv = verts @ v_ax
    pw = verts @ d_ax

    if roi_center is not None and roi_radius is not None:
        rc = np.asarray(roi_center, dtype=np.float64).reshape(3)
        rr = float(roi_radius) * 1.15
        cu = float(np.dot(rc, u_ax))
        cv = float(np.dot(rc, v_ax))
        u_lo, u_hi = cu - rr, cu + rr
        v_lo, v_hi = cv - rr, cv + rr
    else:
        u_min, u_max = float(pu.min()), float(pu.max())
        v_min, v_max = float(pv.min()), float(pv.max())
        span = max(u_max - u_min, v_max - v_min, 1e-9) * 1.14
        cu = 0.5 * (u_min + u_max)
        cv = 0.5 * (v_min + v_max)
        u_lo, u_hi = cu - 0.5 * span, cu + 0.5 * span
        v_lo, v_hi = cv - 0.5 * span, cv + 0.5 * span

    du = (u_hi - u_lo) / w
    dv = (v_hi - v_lo) / h
    px_u = u_lo + (np.arange(w, dtype=np.float64) + 0.5) * du
    px_v = v_hi - (np.arange(h, dtype=np.float64) + 0.5) * dv

    tu = pu[faces]
    tv = pv[faces]
    tw = pw[faces]

    ax, ay = tu[:, 0], tv[:, 0]
    bx, by = tu[:, 1], tv[:, 1]
    cx, cy = tu[:, 2], tv[:, 2]
    denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)

    valid = np.abs(denom) > 1e-18
    if cull_backfaces:
        # Front-facing triangles have fn . d_ax < 0 (normal points toward camera -d_ax)
        valid &= (fn @ d_ax) < 1e-9

    # Frustum cull
    valid &= (
        (tu.max(axis=1) >= u_lo) & (tu.min(axis=1) <= u_hi)
        & (tv.max(axis=1) >= v_lo) & (tv.min(axis=1) <= v_hi)
    )
    active = np.nonzero(valid)[0]

    n_pix = h * w
    z_buf = np.full(n_pix, np.inf, dtype=np.float64)
    tri_buf = np.full(n_pix, -1, dtype=np.int32)
    bary_buf = np.zeros((n_pix, 3), dtype=np.float32)

    if len(active) == 0:
        return {
            "hit": np.zeros((h, w), dtype=bool),
            "z": z_buf.reshape(h, w),
            "tri": tri_buf.reshape(h, w),
            "bary": bary_buf.reshape(h, w, 3),
            "mm_per_px": (u_hi - u_lo) * 1000.0 / w,
        }

    c0 = np.clip(np.floor((tu[active].min(axis=1) - u_lo) / du).astype(np.int64), 0, w - 1)
    c1 = np.clip(np.ceil((tu[active].max(axis=1) - u_lo) / du).astype(np.int64), 0, w - 1)
    r0 = np.clip(np.floor((v_hi - tv[active].max(axis=1)) / dv).astype(np.int64), 0, h - 1)
    r1 = np.clip(np.ceil((v_hi - tv[active].min(axis=1)) / dv).astype(np.int64), 0, h - 1)

    nr = r1 - r0 + 1
    nc = c1 - c0 + 1
    ok = (nr > 0) & (nc > 0)
    active = active[ok]
    r0, c0, nr, nc = r0[ok], c0[ok], nr[ok], nc[ok]
    counts = nr * nc

    chunk_pairs = 600_000
    keys = np.zeros(n_pix, dtype=np.uint64)
    z_center = 0.5 * (pw.min() + pw.max())
    for i, offset in expanded_indices(counts, chunk_pairs):
        rr = r0[i] + offset // nc[i]
        cc = c0[i] + offset % nc[i]
        tri_ids = active[i]
        gu = px_u[cc]
        gv = px_v[rr]

        inv_d = 1.0 / denom[tri_ids]
        l0 = ((by[tri_ids] - cy[tri_ids]) * (gu - cx[tri_ids])
              + (cx[tri_ids] - bx[tri_ids]) * (gv - cy[tri_ids])) * inv_d
        l1 = ((cy[tri_ids] - ay[tri_ids]) * (gu - cx[tri_ids])
              + (ax[tri_ids] - cx[tri_ids]) * (gv - cy[tri_ids])) * inv_d
        l2 = 1.0 - l0 - l1

        inside = (l0 >= -1e-7) & (l1 >= -1e-7) & (l2 >= -1e-7)
        if inside.any():
            pix = rr[inside] * w + cc[inside]
            ti_in = tri_ids[inside]
            w0, w1, w2 = l0[inside], l1[inside], l2[inside]
            depth = (tw[ti_in, 0] + w1 * (tw[ti_in, 1] - tw[ti_in, 0])
                     + w2 * (tw[ti_in, 2] - tw[ti_in, 0]))
            # The scanner looks down +d, so nearer depths have larger -z.
            win = depth_winners(keys, pix, z_center - depth)
            dst = pix[win]
            z_buf[dst] = depth[win]
            tri_buf[dst] = ti_in[win]
            bary_buf[dst] = np.column_stack((w0[win], w1[win], w2[win]))

    hit = tri_buf.reshape(h, w) >= 0
    return {
        "hit": hit,
        "z": z_buf.reshape(h, w),
        "tri": tri_buf.reshape(h, w),
        "bary": bary_buf.reshape(h, w, 3),
        "mm_per_px": (u_hi - u_lo) * 1000.0 / w,
    }


def _studio_background(h: int, w: int) -> np.ndarray:
    """Clean neutral-dark radial studio vignette background ``(H, W, 3)`` float64 in [0,1]."""
    yy = np.linspace(-1.0, 1.0, h, dtype=np.float64)[:, None]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float64)[None, :]
    r2 = np.clip(xx * xx + yy * yy, 0.0, 2.0)
    lum = 0.21 - 0.07 * r2
    bg = np.empty((h, w, 3), dtype=np.float64)
    bg[..., 0] = lum * 0.94
    bg[..., 1] = lum * 0.97
    bg[..., 2] = lum * 1.05
    return np.clip(bg, 0.0, 1.0)


def _shade_gbuffer(
    mode: str,
    gbuf: dict,
    faces: np.ndarray,
    corner_normals: np.ndarray,
    u_ax: np.ndarray,
    v_ax: np.ndarray,
    d_ax: np.ndarray,
    *,
    vertex_H: np.ndarray | None = None,
    vertex_dev_mm: np.ndarray | None = None,
    zebra_freq: float = 10.0,
) -> tuple[np.ndarray, str]:
    """Shade a pre-rasterized G-buffer into an RGB ``uint8 (H, W, 3)`` array."""
    hit = gbuf["hit"]
    tri = gbuf["tri"]
    bary = gbuf["bary"]
    h, w = hit.shape

    rgb = _studio_background(h, w)
    if not hit.any():
        return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8), mode

    t_hit = tri[hit]
    b_hit = bary[hit].astype(np.float64)
    cn_hit = corner_normals[t_hit]  # (P, 3, 3)
    N = (
        b_hit[:, 0:1] * cn_hit[:, 0, :]
        + b_hit[:, 1:2] * cn_hit[:, 1, :]
        + b_hit[:, 2:3] * cn_hit[:, 2, :]
    )
    n_len = np.linalg.norm(N, axis=1, keepdims=True)
    N = N / np.where(n_len > 1e-12, n_len, 1.0)

    V = -d_ax  # unit vector toward viewer
    ndotv = N @ V
    # Flip two-sided backfaces smoothly toward viewer
    N = np.where(ndotv[:, None] < 0.0, -N, N)
    ndotv = np.abs(ndotv)

    nx = N @ u_ax
    ny = N @ v_ax
    nz = np.clip(ndotv, 0.0, 1.0)

    # Full 2D normal view-space grids for fast cavity darkening
    nx_img = np.zeros((h, w), dtype=np.float64)
    ny_img = np.zeros((h, w), dtype=np.float64)
    nx_img[hit] = nx
    ny_img[hit] = ny

    # Screen-space normal divergence -> cavity darkening (grooves dark, ridges crisp)
    div_n = np.zeros((h, w), dtype=np.float64)
    if h >= 3 and w >= 3:
        inner_hit = hit[1:-1, 1:-1] & hit[1:-1, :-2] & hit[1:-1, 2:] & hit[:-2, 1:-1] & hit[2:, 1:-1]
        dn = (nx_img[1:-1, 2:] - nx_img[1:-1, :-2]) + (ny_img[:-2, 1:-1] - ny_img[2:, 1:-1])
        div_n[1:-1, 1:-1] = np.where(inner_hit, dn, 0.0)
    cav = np.clip(div_n[hit] * 0.45, -0.42, 0.22)

    label = mode
    if mode == "matcap":
        # ZBrush terracotta sculptor clay MatCap
        L_key = np.array([-0.46, 0.56, 0.69], dtype=np.float64)
        L_key /= np.linalg.norm(L_key)
        L_fill = np.array([0.65, 0.30, 0.70], dtype=np.float64)
        L_fill /= np.linalg.norm(L_fill)
        L_bounce = np.array([0.0, -0.85, 0.52], dtype=np.float64)
        L_bounce /= np.linalg.norm(L_bounce)

        N_view = np.column_stack([nx, ny, nz])
        nd_key = np.clip(N_view @ L_key, -1.0, 1.0)
        wrap_key = np.power(np.clip(nd_key * 0.55 + 0.45, 0.0, 1.0), 1.35)
        nd_fill = np.clip(N_view @ L_fill, 0.0, 1.0)
        nd_bounce = np.clip(N_view @ L_bounce, 0.0, 1.0)

        H_vec = L_key + np.array([0.0, 0.0, 1.0])
        H_vec /= np.linalg.norm(H_vec)
        spec = np.power(np.clip(N_view @ H_vec, 0.0, 1.0), 30.0) * 0.32
        rim = np.power(1.0 - nz, 2.6) * 0.28

        base_clay = np.array([0.78, 0.44, 0.32], dtype=np.float64)
        fill_tint = np.array([0.55, 0.68, 0.85], dtype=np.float64)
        rim_tint = np.array([0.98, 0.82, 0.68], dtype=np.float64)

        col = (
            base_clay * (0.16 + 0.86 * wrap_key[:, None])
            + fill_tint * (0.14 * nd_fill[:, None])
            + base_clay * (0.10 * nd_bounce[:, None])
            + rim_tint * rim[:, None]
            + spec[:, None] * 0.85
        )
        # Apply cavity occlusion / ridge highlight
        col *= (1.0 + cav[:, None])
        rgb[hit] = np.clip(col, 0.0, 1.0)
        label = "MatCap Clay"

    elif mode == "zebra":
        # Class-A Automotive/Aerospace reflection stripes: R = 2(N.V)N - V
        R = 2.0 * (N @ V)[:, None] * N - V[None, :]
        # Use view-space vertical reflection component for clear bands from every view
        r_band = R @ v_ax
        s = np.sin(float(zebra_freq) * math.pi * r_band)
        # Crisp anti-aliased smoothstep band edges
        t_s = np.clip((s + 0.16) / 0.32, 0.0, 1.0)
        stripe = t_s * t_s * (3.0 - 2.0 * t_s)
        gloss = 0.84 + 0.16 * nz
        val = (0.07 + 0.89 * stripe) * gloss
        col = np.column_stack([val * 0.98, val * 0.99, val * 1.01])
        rgb[hit] = np.clip(col, 0.0, 1.0)
        label = f"Zebra f={zebra_freq:g}"

    elif mode == "curvature":
        if vertex_H is None:
            raise AttaError("internal_error", "vertex_H required for curvature shading")
        f_hit = faces[t_hit]
        h_px = (
            b_hit[:, 0] * vertex_H[f_hit[:, 0]]
            + b_hit[:, 1] * vertex_H[f_hit[:, 1]]
            + b_hit[:, 2] * vertex_H[f_hit[:, 2]]
        )
        h_scale = max(float(np.percentile(np.abs(h_px), 95)), 1e-3)
        h_norm = np.clip(h_px / h_scale, -1.0, 1.0)
        base_rgb = _diverging_rgb(h_norm).astype(np.float64) / 255.0
        # Subtle clay shading so 3D form remains readable
        shade = 0.68 + 0.32 * np.clip(0.5 + 0.5 * (nx * -0.4 + ny * 0.5 + nz * 0.75), 0.0, 1.0)
        rgb[hit] = np.clip(base_rgb * shade[:, None], 0.0, 1.0)
        label = f"Curvature +/-{h_scale * 1e-3:.3f}/mm"

    elif mode == "deviation":
        if vertex_dev_mm is None:
            raise AttaError(
                "missing_reference_mesh",
                "optical_scan mode='deviation' requires reference_mesh",
                path="reference_mesh",
                fix="pass reference_mesh=<base Mesh> when requesting mode='deviation'",
            )
        f_hit = faces[t_hit]
        d_px = (
            b_hit[:, 0] * vertex_dev_mm[f_hit[:, 0]]
            + b_hit[:, 1] * vertex_dev_mm[f_hit[:, 1]]
            + b_hit[:, 2] * vertex_dev_mm[f_hit[:, 2]]
        )
        d_scale = max(float(np.percentile(np.abs(d_px), 98)), 0.1)
        d_norm = np.clip(d_px / d_scale, -1.0, 1.0)
        base_rgb = _diverging_rgb(d_norm).astype(np.float64) / 255.0
        shade = 0.72 + 0.28 * np.clip(0.5 + 0.5 * (nx * -0.4 + ny * 0.5 + nz * 0.75), 0.0, 1.0)
        rgb[hit] = np.clip(base_rgb * shade[:, None], 0.0, 1.0)
        label = f"Dev +/-{d_scale:.2f}mm"

    else:
        raise AttaError(
            "bad_mode",
            f"unknown optical_scan mode {mode!r} (expected matcap, zebra, curvature, deviation)",
            path="modes",
            fix="use modes=('matcap', 'zebra')",
        )

    return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8), label


def optical_scan(
    mesh: M.Mesh,
    *,
    views: Sequence[str | Sequence[float]] = ("iso", "front"),
    modes: Sequence[str] = ("matcap", "zebra"),
    res: int = 384,
    outdir: str | Path | None = None,
    roi_center: Sequence[float] | None = None,
    roi_radius: float | None = None,
    reference_mesh: M.Mesh | None = None,
    zebra_freq: float = 10.0,
    crease_angle_deg: float = 45.0,
) -> dict:
    """Blazing-fast headless pure-NumPy optical scanner (MatCap, Zebra, Curvature, Deviation).

    Rasterizes each requested view once into a z-buffer G-buffer and shades all
    requested ``modes`` into crisp PNG images without Blender or OpenGL.

    Returns an MCP-compatible dict containing ``images: [{"view", "mode",
    "path", "abs_path", "width", "height", "ms"}]``.
    """
    t0 = time.perf_counter()
    verts, faces = _validate_mesh(mesh)
    res_i = max(64, min(2048, int(res)))

    mode_list = [str(m).strip().lower() for m in modes]
    valid_modes = {"matcap", "zebra", "curvature", "deviation"}
    for m in mode_list:
        if m not in valid_modes:
            raise AttaError(
                "bad_mode", f"unknown optical_scan mode {m!r}",
                path="modes", fix="use modes from ('matcap', 'zebra', 'curvature', 'deviation')",
            )
    if "deviation" in mode_list and reference_mesh is None:
        raise AttaError(
            "missing_reference_mesh",
            "mode='deviation' requires reference_mesh",
            path="reference_mesh",
            fix="pass reference_mesh=<base Mesh> or remove 'deviation' from modes",
        )

    out_dir = Path(outdir) if outdir is not None else Path(tempfile.mkdtemp(prefix="atta_optical_"))
    out_dir.mkdir(parents=True, exist_ok=True)

    fn, _, corner_normals = face_and_corner_normals(verts, faces, crease_angle_deg)

    # Check if mesh is closed to enable fast backface culling safely
    topo = M.topology(mesh)
    cull_backfaces = bool(topo.get("closed", False))

    vertex_H = None
    if "curvature" in mode_list:
        vertex_H = compute_discrete_curvatures(mesh)["H"]

    vertex_dev_mm = None
    dev_stats: dict[str, float] | None = None
    if "deviation" in mode_list and reference_mesh is not None:
        _validate_mesh(reference_mesh, path="reference_mesh")
        cl = closest_points_on_mesh(verts, reference_mesh)
        vertex_dev_mm = cl["signed_distances"] * 1000.0
        dev_stats = {
            "min_mm": round(float(vertex_dev_mm.min()), 4),
            "max_mm": round(float(vertex_dev_mm.max()), 4),
            "rms_mm": round(float(np.sqrt(np.mean(vertex_dev_mm ** 2))), 4),
        }

    images_out: list[dict] = []
    coverage_by_view: dict[str, float] = {}
    view_names: list[str] = []

    for vi, view_spec in enumerate(views):
        t_v = time.perf_counter()
        u_ax, v_ax, d_ax, v_name = _optical_camera_frame(view_spec)
        if v_name == "custom":
            v_name = f"custom_{vi}"
        view_names.append(v_name)

        gbuf = _rasterize_gbuffer(
            verts, faces, fn, u_ax, v_ax, d_ax, res_i,
            roi_center=roi_center, roi_radius=roi_radius,
            cull_backfaces=cull_backfaces,
        )
        raster_ms = (time.perf_counter() - t_v) * 1000.0
        cov_ratio = float(gbuf["hit"].mean())
        coverage_by_view[v_name] = round(cov_ratio, 4)

        for mode in mode_list:
            t_m = time.perf_counter()
            rgb_u8, hud_lbl = _shade_gbuffer(
                mode, gbuf, faces, corner_normals, u_ax, v_ax, d_ax,
                vertex_H=vertex_H, vertex_dev_mm=vertex_dev_mm,
                zebra_freq=zebra_freq,
            )
            img = Image.fromarray(rgb_u8, mode="RGB")
            draw = ImageDraw.Draw(img)
            _draw_scale_bar(
                draw, res_i, res_i, float(gbuf["mm_per_px"]),
                label_extra=f"{v_name} | {hud_lbl}",
            )
            fname = f"optical_{v_name}_{mode}.png"
            out_path = out_dir / fname
            img.save(out_path, format="PNG")
            shade_ms = (time.perf_counter() - t_m) * 1000.0
            images_out.append({
                "view": v_name,
                "mode": mode,
                "path": str(out_path),
                "abs_path": str(out_path.resolve()),
                "width": res_i,
                "height": res_i,
                "ms": round(raster_ms / max(1, len(mode_list)) + shade_ms, 1),
            })

    stats: dict[str, Any] = {
        "n_verts": int(len(verts)),
        "n_tris": int(len(faces)),
        "closed": cull_backfaces,
        "coverage_by_view": coverage_by_view,
    }
    if dev_stats is not None:
        stats["deviation_mm"] = dev_stats

    return {
        "ok": True,
        "schema": OPTICAL_SCHEMA,
        "ms": _ms(t0),
        "views": view_names,
        "modes": mode_list,
        "res": res_i,
        "outdir": str(out_dir.resolve()),
        "images": images_out,
        "stats": stats,
    }
