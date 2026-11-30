# -*- coding: utf-8 -*-
"""Omnidirectional Pulse Radar, Internal Cavity Sonar, and Adaptive Tomography.

Pure NumPy/SciPy non-visual 3D perception without Blender or rtree:

1. **Event-Triggered Adaptive Tomography** (``adaptive_tomography``):
   Sweeps exact triangle-plane intersections along Z/X/Y to compute exact Green's
   theorem cross-sectional area ``A(s)`` and exact closed loop count ``L(s)``,
   reporting only structural transition planes (steps, cavities, holes, bosses).
2. **Internal Cavity Sonar** (``internal_sonar``):
   Automatically locates interior void seed(s) and fires a Fibonacci-sphere burst
   of rays outward to measure cavity enclosure (``sealed_cavity`` / ``open_cavity``
   / ``through_passage``), escape directions, inner-wall radius echoes, immediate
   wall thickness echoes, and an 8-sector equatorial distance ring.
3. **Angular Symmetry & Roughness Spectrum** (``angular_spectrum``):
   Fires multi-elevation inward radar rings and applies azimuthal FFT to detect
   rotational symmetry order (``C_inf``, ``C6``, ``C4``, ``C2``, ``C1``) and
   high-frequency surface roughness.
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from typing import Sequence

import numpy as np

from . import mesh as M

METHOD = "atta.perceive.radar/v1"
_BVH_CACHE: "OrderedDict[tuple[str, int, int], _MeshBVH]" = OrderedDict()
_BVH_CACHE_MAX = 8
_BVH_LEAF_SIZE = 32
_BVH_MIN_TRIS = 128


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000.0, 1)


def _fibonacci_sphere(n: int) -> np.ndarray:
    """Deterministic uniform unit directions on the unit sphere."""
    n = max(16, int(n))
    idx = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n)
    theta = math.pi * (1.0 + math.sqrt(5.0)) * idx
    x = np.sin(phi) * np.cos(theta)
    y = np.sin(phi) * np.sin(theta)
    z = np.cos(phi)
    dirs = np.column_stack([x, y, z])
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    return dirs


def _prepare_triangles(mesh: M.Mesh):
    verts = np.asarray(mesh.verts, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(verts) == 0 or len(faces) == 0:
        z3 = np.zeros((0, 3), dtype=np.float64)
        return z3, z3, z3, z3
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    fn = np.cross(e1, e2)
    fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
    ok = fn_len[:, 0] > 1e-15
    return v0[ok], e1[ok], e2[ok], fn[ok] / fn_len[ok]


class _MeshBVH:
    """Compact flat-array AABB BVH with vectorized packet traversal (pure NumPy)."""

    __slots__ = ("v0", "e1", "e2", "fn", "bmin", "bmax", "left", "right",
                 "tri_start", "tri_end", "n_tris")

    def __init__(self, v0: np.ndarray, e1: np.ndarray, e2: np.ndarray, fn: np.ndarray,
                 leaf_size: int = _BVH_LEAF_SIZE):
        n = len(v0)
        self.n_tris = n
        if n == 0:
            z3 = np.zeros((0, 3), dtype=np.float64)
            zi = np.zeros(0, dtype=np.int32)
            self.v0 = self.e1 = self.e2 = self.fn = z3
            self.bmin = self.bmax = z3
            self.left = self.right = self.tri_start = self.tri_end = zi
            return

        v1 = v0 + e1
        v2 = v0 + e2
        t_min = np.minimum(np.minimum(v0, v1), v2) - 1e-8
        t_max = np.maximum(np.maximum(v0, v1), v2) + 1e-8
        t_cent = (v0 + v1 + v2) * (1.0 / 3.0)

        # Iterative top-down median-split build
        order = np.arange(n, dtype=np.int32)
        bmin_list: list[np.ndarray] = []
        bmax_list: list[np.ndarray] = []
        left_list: list[int] = []
        right_list: list[int] = []
        start_list: list[int] = []
        end_list: list[int] = []

        # Allocate root node 0
        bmin_list.append(t_min.min(axis=0))
        bmax_list.append(t_max.max(axis=0))
        left_list.append(-1)
        right_list.append(-1)
        start_list.append(0)
        end_list.append(n)

        stack: list[tuple[int, int, int]] = [(0, 0, n)]
        while stack:
            nid, s, e = stack.pop()
            count = e - s
            if count <= leaf_size:
                continue

            sub = order[s:e]
            c_sub = t_cent[sub]
            ext = c_sub.max(axis=0) - c_sub.min(axis=0)
            axis = int(np.argmax(ext))
            if ext[axis] <= 1e-12:
                # Coincident centroids: keep as leaf to avoid degenerate splits
                continue

            mid_rel = count // 2
            part = np.argpartition(c_sub[:, axis], mid_rel)
            order[s:e] = sub[part]
            mid = s + mid_rel

            l_sub = order[s:mid]
            r_sub = order[mid:e]

            l_id = len(bmin_list)
            bmin_list.append(t_min[l_sub].min(axis=0))
            bmax_list.append(t_max[l_sub].max(axis=0))
            left_list.append(-1)
            right_list.append(-1)
            start_list.append(s)
            end_list.append(mid)

            r_id = len(bmin_list)
            bmin_list.append(t_min[r_sub].min(axis=0))
            bmax_list.append(t_max[r_sub].max(axis=0))
            left_list.append(-1)
            right_list.append(-1)
            start_list.append(mid)
            end_list.append(e)

            left_list[nid] = l_id
            right_list[nid] = r_id
            stack.append((r_id, mid, e))
            stack.append((l_id, s, mid))

        # Reorder triangle arrays into leaf-contiguous layout for fast slicing
        self.v0 = np.ascontiguousarray(v0[order])
        self.e1 = np.ascontiguousarray(e1[order])
        self.e2 = np.ascontiguousarray(e2[order])
        self.fn = np.ascontiguousarray(fn[order])
        self.bmin = np.asarray(bmin_list, dtype=np.float64)
        self.bmax = np.asarray(bmax_list, dtype=np.float64)
        self.left = np.asarray(left_list, dtype=np.int32)
        self.right = np.asarray(right_list, dtype=np.int32)
        self.tri_start = np.asarray(start_list, dtype=np.int32)
        self.tri_end = np.asarray(end_list, dtype=np.int32)

    def candidate_pairs(self, origins: np.ndarray, dirs: np.ndarray,
                        t_min: float) -> tuple[np.ndarray, np.ndarray]:
        """Wavefront level-by-level vectorized AABB traversal (pure NumPy, ~log2(N) steps)."""
        n_rays = len(origins)
        if n_rays == 0 or self.n_tris == 0:
            z = np.zeros(0, dtype=np.int32)
            return z, z

        is_zero = np.abs(dirs) <= 1e-15
        has_zero = bool(is_zero.any())
        safe_d = np.where(is_zero, 1.0, dirs)
        inv_d = np.where(is_zero, 0.0, 1.0 / safe_d)

        bmin = self.bmin
        bmax = self.bmax
        left = self.left
        right = self.right
        tri_start = self.tri_start
        tri_end = self.tri_end

        def _filter_hits(nids: np.ndarray, rids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            o = origins[rids]
            id_ = inv_d[rids]
            lo = bmin[nids]
            hi = bmax[nids]
            t1 = (lo - o) * id_
            t2 = (hi - o) * id_
            tmin_ax = np.minimum(t1, t2)
            tmax_ax = np.maximum(t1, t2)
            if has_zero:
                iz = is_zero[rids]
                inside_z = (o >= lo) & (o <= hi)
                tmin_ax = np.where(iz, np.where(inside_z, -np.inf, np.inf), tmin_ax)
                tmax_ax = np.where(iz, np.where(inside_z, np.inf, -np.inf), tmax_ax)
            t_enter = np.max(tmin_ax, axis=1)
            t_exit = np.min(tmax_ax, axis=1)
            mask = t_exit >= np.maximum(t_enter, t_min)
            return nids[mask], rids[mask]

        cur_n = np.zeros(n_rays, dtype=np.int32)
        cur_r = np.arange(n_rays, dtype=np.int32)
        cur_n, cur_r = _filter_hits(cur_n, cur_r)

        leaf_n_parts: list[np.ndarray] = []
        leaf_r_parts: list[np.ndarray] = []

        while len(cur_n):
            l_children = left[cur_n]
            is_leaf = l_children < 0
            if is_leaf.any():
                leaf_n_parts.append(cur_n[is_leaf])
                leaf_r_parts.append(cur_r[is_leaf])
            is_int = ~is_leaf
            if not is_int.any():
                break
            int_n = cur_n[is_int]
            int_r = cur_r[is_int]
            next_n = np.concatenate([l_children[is_int], right[int_n]])
            next_r = np.concatenate([int_r, int_r])
            cur_n, cur_r = _filter_hits(next_n, next_r)

        if not leaf_n_parts:
            z = np.zeros(0, dtype=np.int32)
            return z, z

        leaf_n = np.concatenate(leaf_n_parts)
        leaf_r = np.concatenate(leaf_r_parts)
        starts = tri_start[leaf_n]
        counts = tri_end[leaf_n] - starts
        total = int(counts.sum())
        if total == 0:
            z = np.zeros(0, dtype=np.int32)
            return z, z

        # Vectorized expansion of variable-length [start, start + count) ranges
        cand_r = np.repeat(leaf_r, counts)
        cum = np.cumsum(counts, dtype=np.int32)
        offsets = np.arange(total, dtype=np.int32) - np.repeat(cum - counts, counts)
        cand_t = np.repeat(starts, counts) + offsets
        return cand_r, cand_t


def _get_bvh(mesh: M.Mesh) -> _MeshBVH:
    key = (mesh.hash(), len(mesh.verts), len(mesh.faces))
    cached = _BVH_CACHE.get(key)
    if cached is not None:
        _BVH_CACHE.move_to_end(key)
        return cached
    v0, e1, e2, fn = _prepare_triangles(mesh)
    bvh = _MeshBVH(v0, e1, e2, fn)
    _BVH_CACHE[key] = bvh
    if len(_BVH_CACHE) > _BVH_CACHE_MAX:
        _BVH_CACHE.popitem(last=False)
    return bvh


def _moller_trumbore_pairs(
    origins: np.ndarray, dirs: np.ndarray,
    v0: np.ndarray, e1: np.ndarray, e2: np.ndarray, fn: np.ndarray,
    r_idx: np.ndarray, t_idx: np.ndarray,
    t_min: float, results: list[list[tuple[float, float]]],
    pair_chunk: int = 262144,
) -> None:
    """Exact vectorized Möller-Trumbore intersection on candidate ``(ray, tri)`` pairs."""
    n_pairs = len(r_idx)
    eps = 1e-10
    for s in range(0, n_pairs, pair_chunk):
        e = min(n_pairs, s + pair_chunk)
        ri = r_idx[s:e]
        ti = t_idx[s:e]

        o_p = origins[ri]
        d_p = dirs[ri]
        v0_p = v0[ti]
        e1_p = e1[ti]
        e2_p = e2[ti]

        h = np.cross(d_p, e2_p)
        a = np.einsum("ij,ij->i", e1_p, h)
        valid = np.abs(a) > eps
        if not valid.any():
            continue

        ri, ti = ri[valid], ti[valid]
        o_p, d_p = o_p[valid], d_p[valid]
        v0_p, e1_p, e2_p = v0_p[valid], e1_p[valid], e2_p[valid]
        h, a = h[valid], a[valid]

        f = 1.0 / a
        sv = o_p - v0_p
        u = f * np.einsum("ij,ij->i", sv, h)
        ok_u = (u >= -1e-7) & (u <= 1.0 + 1e-7)
        if not ok_u.any():
            continue

        ri, ti = ri[ok_u], ti[ok_u]
        d_p, e1_p, e2_p = d_p[ok_u], e1_p[ok_u], e2_p[ok_u]
        sv, f, u = sv[ok_u], f[ok_u], u[ok_u]

        q = np.cross(sv, e1_p)
        v = f * np.einsum("ij,ij->i", d_p, q)
        ok_v = (v >= -1e-7) & (u + v <= 1.0 + 1e-7)
        if not ok_v.any():
            continue

        ri, ti = ri[ok_v], ti[ok_v]
        d_p, e2_p, q, f = d_p[ok_v], e2_p[ok_v], q[ok_v], f[ok_v]

        t = f * np.einsum("ij,ij->i", e2_p, q)
        ok_t = t >= t_min
        if not ok_t.any():
            continue

        ri = ri[ok_t]
        ti = ti[ok_t]
        t_hit = t[ok_t]
        nd_hit = np.einsum("ij,ij->i", fn[ti], d_p[ok_t])

        for r_val, tv_val, nd_val in zip(ri.tolist(), t_hit.tolist(), nd_hit.tolist()):
            results[r_val].append((tv_val, nd_val))


def raycast_multi_hits(mesh: M.Mesh, origins: np.ndarray, dirs: np.ndarray, *,
                       t_min: float = 1e-6, chunk_tris: int = 2048):
    """Pure-NumPy BVH-accelerated Möller-Trumbore multi-hit raycaster.

    Returns per-ray sorted lists of ``(t, nd)`` where ``nd = dot(face_normal, dir)``.
    """
    origins = np.asarray(origins, dtype=np.float64)
    dirs = np.asarray(dirs, dtype=np.float64)
    n_rays = len(origins)
    results: list[list[tuple[float, float]]] = [[] for _ in range(n_rays)]
    if n_rays == 0 or len(mesh.verts) == 0 or len(mesh.faces) == 0:
        return results

    if len(mesh.faces) >= _BVH_MIN_TRIS:
        bvh = _get_bvh(mesh)
        if bvh.n_tris == 0:
            return results
        r_idx, t_idx = bvh.candidate_pairs(origins, dirs, t_min)
        if len(r_idx):
            _moller_trumbore_pairs(
                origins, dirs, bvh.v0, bvh.e1, bvh.e2, bvh.fn,
                r_idx, t_idx, t_min, results,
            )
    else:
        v0, e1, e2, fn = _prepare_triangles(mesh)
        n_tris = len(v0)
        if n_tris == 0:
            return results
        t_v1 = v0 + e1
        t_v2 = v0 + e2
        t_min_bb = np.minimum(np.minimum(v0, t_v1), t_v2)
        t_max_bb = np.maximum(np.maximum(v0, t_v1), t_v2)
        t_center = 0.5 * (t_min_bb + t_max_bb)
        t_rad2 = np.sum((t_max_bb - t_center) ** 2, axis=1) + 1e-12
        for s in range(0, n_tris, chunk_tris):
            e = min(n_tris, s + chunk_tris)
            oc = t_center[None, s:e, :] - origins[:, None, :]
            proj = np.einsum("ijk,ik->ij", oc, dirs)
            proj_clamped = np.maximum(proj, 0.0)
            d2 = np.sum(oc * oc, axis=2) - proj_clamped * proj_clamped
            r_idx, t_rel = np.nonzero(d2 <= t_rad2[None, s:e])
            if len(r_idx):
                _moller_trumbore_pairs(
                    origins, dirs, v0, e1, e2, fn,
                    r_idx.astype(np.int32), (t_rel + s).astype(np.int32),
                    t_min, results,
                )

    # Sort & deduplicate grazing edge ties per ray
    eps_t = 1e-6
    for i in range(n_rays):
        hits = results[i]
        if not hits:
            continue
        hits.sort(key=lambda x: x[0])
        cleaned = []
        for h in hits:
            if cleaned and abs(h[0] - cleaned[-1][0]) < eps_t and (h[1] * cleaned[-1][1] > 0):
                continue
            cleaned.append(h)
        results[i] = cleaned
    return results


# ------------------------------------------------------ 1. Adaptive Tomography

def _slice_area_and_loops(verts: np.ndarray, faces: np.ndarray, fn: np.ndarray,
                          axis_idx: int, coord: float) -> tuple[float, int]:
    """Exact cross-section area (m^2) via Green's theorem + closed loop count."""
    u_idx, v_idx = [i for i in range(3) if i != axis_idx]
    z = verts[:, axis_idx]
    zf = z[faces]  # (F, 3)
    below = zf < coord
    n_below = below.sum(axis=1)
    # Intersecting triangles have 1 or 2 vertices strictly below plane
    mask = (n_below == 1) | (n_below == 2)
    if not mask.any():
        return 0.0, 0

    f_sub = faces[mask]
    fn_sub = fn[mask]
    zf_sub = zf[mask]
    b_sub = below[mask]

    # Collect the 2 intersection points per triangle
    # Edges: (0,1), (1,2), (2,0)
    e_pairs = ((0, 1), (1, 2), (2, 0))
    pts0 = np.empty((len(f_sub), 2), dtype=np.float64)
    pts1 = np.empty((len(f_sub), 2), dtype=np.float64)
    filled = np.zeros(len(f_sub), dtype=np.int32)

    for ia, ib in e_pairs:
        cross_e = b_sub[:, ia] != b_sub[:, ib]
        if not cross_e.any():
            continue
        idxs = np.nonzero(cross_e)[0]
        za = zf_sub[idxs, ia]
        zb = zf_sub[idxs, ib]
        t = (coord - za) / np.where(np.abs(zb - za) > 1e-15, zb - za, 1e-15)
        va = verts[f_sub[idxs, ia]]
        vb = verts[f_sub[idxs, ib]]
        p = va + t[:, None] * (vb - va)
        p2 = np.column_stack([p[:, u_idx], p[:, v_idx]])

        first = filled[idxs] == 0
        if first.any():
            i0 = idxs[first]
            pts0[i0] = p2[first]
            filled[i0] = 1
        second = ~first
        if second.any():
            i1 = idxs[second]
            pts1[i1] = p2[second]
            filled[i1] = 2

    ok = filled == 2
    if not ok.any():
        return 0.0, 0

    p0 = pts0[ok]
    p1 = pts1[ok]
    n_sub = fn_sub[ok]

    # Orient each segment consistently using outward face normal projected to slice plane:
    # Tangent for CCW outer loop (CW inner hole) is (+n_v, -n_u) or (-n_v, +n_u)
    seg = p1 - p0
    # 2D cross product between segment and outward normal in (u, v):
    # orient so that seg x n_2d > 0 => consistent winding for Green's theorem
    orient = seg[:, 0] * n_sub[:, v_idx] - seg[:, 1] * n_sub[:, u_idx]
    flip = orient < 0
    if flip.any():
        tmp = p0[flip].copy()
        p0[flip] = p1[flip]
        p1[flip] = tmp

    # Signed area = 0.5 * sum(x0*y1 - x1*y0)
    signed_area = 0.5 * float(np.sum(p0[:, 0] * p1[:, 1] - p1[:, 0] * p0[:, 1]))
    area_m2 = abs(signed_area)

    # Count connected loops via quantized endpoint Union-Find
    scale = 1e4  # 0.1 mm vertex snap tolerance
    q0 = np.round(p0 * scale).astype(np.int64)
    q1 = np.round(p1 * scale).astype(np.int64)

    parent: dict[tuple[int, int], tuple[int, int]] = {}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for (x0, y0), (x1, y1) in zip(q0.tolist(), q1.tolist()):
        k0 = (x0, y0)
        k1 = (x1, y1)
        if k0 == k1:
            continue
        if k0 not in parent:
            parent[k0] = k0
        if k1 not in parent:
            parent[k1] = k1
        r0, r1 = find(k0), find(k1)
        if r0 != r1:
            parent[r1] = r0

    roots = {find(k) for k in parent}
    return area_m2, len(roots)


def adaptive_tomography(mesh: M.Mesh, *, axis: str = "z", n_slices: int = 48,
                        area_jump_ratio: float = 0.12) -> dict:
    """Event-triggered adaptive tomography along one axis.

    Scans cross-sectional area & loop counts and reports only structural transitions.
    """
    t0 = time.perf_counter()
    axis_key = str(axis or "z").strip().lower()
    axis_idx = {"x": 0, "y": 1, "z": 2}.get(axis_key, 2)

    verts = np.asarray(mesh.verts, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(verts) == 0 or len(faces) == 0:
        return {"axis": axis_key, "transitions": [], "max_area_mm2": 0.0,
                "max_loops": 0, "ms": _ms(t0)}

    v0 = verts[faces[:, 0]]
    fn = np.cross(verts[faces[:, 1]] - v0, verts[faces[:, 2]] - v0)
    fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
    ok = fn_len[:, 0] > 1e-15
    faces = faces[ok]
    fn = fn[ok] / fn_len[ok]

    c_lo = float(verts[:, axis_idx].min())
    c_hi = float(verts[:, axis_idx].max())
    span = max(c_hi - c_lo, 1e-9)

    n_slices = max(12, min(96, int(n_slices)))
    # Small interior margin avoids coplanar cap faces at exact c_lo / c_hi
    fracs = np.linspace(0.015, 0.985, n_slices)
    coords = c_lo + fracs * span

    areas_mm2 = []
    loops = []
    for c in coords:
        a_m2, n_l = _slice_area_and_loops(verts, faces, fn, axis_idx, float(c))
        areas_mm2.append(a_m2 * 1e6)
        loops.append(n_l)

    max_area = max(areas_mm2) if areas_mm2 else 0.0
    max_loops = max(loops) if loops else 0
    thresh = max(max_area * area_jump_ratio, 1.0)

    transitions = [{
        "coord_mm": round(c_lo * 1000.0, 2),
        "fraction": 0.0,
        "event": "solid_start",
        "area_mm2": round(areas_mm2[0], 1),
        "loops": loops[0],
    }]

    for i in range(1, n_slices):
        da = areas_mm2[i] - areas_mm2[i - 1]
        dl = loops[i] - loops[i - 1]
        if dl != 0 or abs(da) >= thresh:
            if dl > 0:
                ev = "cavity_or_hole_open"
            elif dl < 0:
                ev = "cavity_or_hole_close"
            elif da > 0:
                ev = "step_expand"
            else:
                ev = "step_shrink"
            c_mid = float(0.5 * (coords[i - 1] + coords[i]))
            transitions.append({
                "coord_mm": round(c_mid * 1000.0, 2),
                "fraction": round(float(0.5 * (fracs[i - 1] + fracs[i])), 3),
                "event": ev,
                "area_before_mm2": round(float(areas_mm2[i - 1]), 1),
                "area_after_mm2": round(float(areas_mm2[i]), 1),
                "loops_before": int(loops[i - 1]),
                "loops_after": int(loops[i]),
            })

    transitions.append({
        "coord_mm": round(c_hi * 1000.0, 2),
        "fraction": 1.0,
        "event": "solid_end",
        "area_mm2": round(areas_mm2[-1], 1),
        "loops": loops[-1],
    })

    # Compact downsampled profile (12 points) for trend visibility
    sample_idx = np.linspace(0, n_slices - 1, min(12, n_slices)).astype(int)
    profile = [
        {"mm": round(float(coords[k]) * 1000.0, 1),
         "area_mm2": round(areas_mm2[k], 1),
         "loops": loops[k]}
        for k in sample_idx
    ]

    return {
        "axis": axis_key,
        "span_mm": [round(c_lo * 1000.0, 2), round(c_hi * 1000.0, 2)],
        "max_area_mm2": round(max_area, 1),
        "max_loops": max_loops,
        "transition_count": len(transitions),
        "transitions": transitions,
        "profile": profile,
        "ms": _ms(t0),
    }


# --------------------------------------------------- 2. Internal Cavity Sonar

def _direction_label(vec: np.ndarray) -> str:
    idx = int(np.argmax(np.abs(vec)))
    sign = "+" if vec[idx] >= 0 else "-"
    return sign + ("X", "Y", "Z")[idx]


def internal_sonar(mesh: M.Mesh, *, n_rays: int = 192,
                   seed_mm: Sequence[float] | None = None) -> dict:
    """Fire an omnidirectional pulse burst from inside the best internal void seed."""
    t0 = time.perf_counter()
    bbox = M.bbox(mesh)
    lo = np.asarray(bbox["min"], dtype=np.float64)
    hi = np.asarray(bbox["max"], dtype=np.float64)
    size = hi - lo
    center = 0.5 * (lo + hi)

    if seed_mm is not None:
        candidates = [np.asarray(seed_mm, dtype=np.float64) * 1e-3]
    else:
        # Probe bbox center + shifted points along +/-Z, +/-X, +/-Y to locate cavities
        candidates = [
            center,
            center + np.array([0.0, 0.0, 0.18 * size[2]]),
            center - np.array([0.0, 0.0, 0.18 * size[2]]),
            center + np.array([0.15 * size[0], 0.0, 0.0]),
            center - np.array([0.15 * size[0], 0.0, 0.0]),
            center + np.array([0.0, 0.15 * size[1], 0.0]),
            center - np.array([0.0, 0.15 * size[1], 0.0]),
        ]

    # Quick 24-ray screening to find an empty seed point that is most enclosed by the mesh
    probe_dirs = _fibonacci_sphere(24)
    best_seed = center
    best_score = -1.0
    best_is_empty = False

    # Use one batch raycast for all candidate seeds
    all_o = np.repeat(np.asarray(candidates), len(probe_dirs), axis=0)
    all_d = np.tile(probe_dirs, (len(candidates), 1))
    screen_hits = raycast_multi_hits(mesh, all_o, all_d)

    for ci, cand in enumerate(candidates):
        sub = screen_hits[ci * len(probe_dirs):(ci + 1) * len(probe_dirs)]
        # Parity check across rays: even hit count => point is outside solid (in void/cavity)
        even_votes = sum(1 for h in sub if (len(h) % 2) == 0)
        is_empty = even_votes >= (len(probe_dirs) // 2)
        hit_frac = sum(1 for h in sub if len(h) > 0) / float(len(probe_dirs))
        # Prefer empty cavity points with highest enclosure
        score = (2.0 if is_empty else 0.0) + hit_frac
        if score > best_score:
            best_score = score
            best_seed = cand
            best_is_empty = is_empty

    if not best_is_empty:
        return {
            "found_cavity": False,
            "seed_mm": [round(float(x) * 1000.0, 2) for x in best_seed],
            "enclosure_kind": "solid_core",
            "escape_ratio": 0.0,
            "ms": _ms(t0),
        }

    # Full spherical pulse burst from best cavity seed
    dirs = _fibonacci_sphere(n_rays)
    origins = np.tile(best_seed, (len(dirs), 1))
    hits = raycast_multi_hits(mesh, origins, dirs)

    echo1_mm = []
    wall_mm = []
    escape_dirs = []
    multi_bounce_rays = 0

    for d_vec, h in zip(dirs, hits):
        if not h:
            escape_dirs.append(d_vec)
            continue
        t1, _ = h[0]
        echo1_mm.append(t1 * 1000.0)
        if len(h) >= 2:
            wall_mm.append((h[1][0] - h[0][0]) * 1000.0)
        if len(h) >= 4:
            multi_bounce_rays += 1

    escape_ratio = len(escape_dirs) / float(len(dirs))
    escape_labels: dict[str, int] = {}
    for ev in escape_dirs:
        lbl = _direction_label(ev)
        escape_labels[lbl] = escape_labels.get(lbl, 0) + 1
    top_escapes = sorted(escape_labels.items(), key=lambda x: -x[1])
    escape_summary = [k for k, cnt in top_escapes if cnt >= max(2, len(dirs) // 48)]

    # Axial escape check (only count rays strongly aligned with +/-X, +/-Y, +/-Z)
    axial_escapes = set()
    if escape_dirs:
        ev_arr = np.asarray(escape_dirs, dtype=np.float64)
        for ax_i, ax_name in enumerate(("X", "Y", "Z")):
            if int((ev_arr[:, ax_i] > 0.88).sum()) >= 2:
                axial_escapes.add("+" + ax_name)
            if int((ev_arr[:, ax_i] < -0.88).sum()) >= 2:
                axial_escapes.add("-" + ax_name)

    if escape_ratio == 0.0:
        kind = "sealed_cavity"
    elif (("+Z" in axial_escapes and "-Z" in axial_escapes)
          or ("+X" in axial_escapes and "-X" in axial_escapes)
          or ("+Y" in axial_escapes and "-Y" in axial_escapes)):
        kind = "through_passage"
    elif escape_ratio <= 0.45:
        kind = "open_cavity"
    else:
        kind = "exterior_open"

    # 8-sector equatorial distance readout around Z (0°, 45°, ..., 315°)
    sector_names = ("E(+X)", "NE", "N(+Y)", "NW", "W(-X)", "SW", "S(-Y)", "SE")
    eq_angles = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
    eq_dirs = np.column_stack([np.cos(eq_angles), np.sin(eq_angles), np.zeros(8)])
    eq_hits = raycast_multi_hits(mesh, np.tile(best_seed, (8, 1)), eq_dirs)
    sectors = {}
    for sname, eh in zip(sector_names, eq_hits):
        sectors[sname] = round(eh[0][0] * 1000.0, 2) if eh else None

    return {
        "found_cavity": kind != "exterior_open",
        "seed_mm": [round(float(x) * 1000.0, 2) for x in best_seed],
        "enclosure_kind": kind,
        "escape_ratio": round(escape_ratio, 3),
        "escape_directions": escape_summary,
        "multi_wall_ratio": round(multi_bounce_rays / float(len(dirs)), 3),
        "echo1_inner_mm": {
            "min": round(float(min(echo1_mm)), 2) if echo1_mm else None,
            "p10": round(float(np.percentile(echo1_mm, 10)), 2) if echo1_mm else None,
            "median": round(float(np.median(echo1_mm)), 2) if echo1_mm else None,
            "p90": round(float(np.percentile(echo1_mm, 90)), 2) if echo1_mm else None,
        },
        "echo2_wall_mm": {
            "min": round(float(min(wall_mm)), 2) if wall_mm else None,
            "median": round(float(np.median(wall_mm)), 2) if wall_mm else None,
            "p90": round(float(np.percentile(wall_mm, 90)), 2) if wall_mm else None,
        },
        "equatorial_sectors_mm": sectors,
        "ms": _ms(t0),
    }


# -------------------------------------------- 3. Angular Symmetry & Roughness

def angular_spectrum(mesh: M.Mesh, *, n_angles: int = 96) -> dict:
    """Inward multi-elevation radar rings + azimuthal FFT rotational symmetry spectrum."""
    t0 = time.perf_counter()
    bbox = M.bbox(mesh)
    lo = np.asarray(bbox["min"], dtype=np.float64)
    hi = np.asarray(bbox["max"], dtype=np.float64)
    center = 0.5 * (lo + hi)
    size = hi - lo
    r_outer = max(float(np.linalg.norm(size)) * 0.75, 1e-3)

    angles = np.linspace(0.0, 2.0 * math.pi, n_angles, endpoint=False)
    z_fracs = (0.25, 0.50, 0.75)

    origins = []
    dirs = []
    for zf in z_fracs:
        zc = lo[2] + zf * size[2]
        for a in angles:
            ca, sa = math.cos(a), math.sin(a)
            origins.append([center[0] + r_outer * ca, center[1] + r_outer * sa, zc])
            dirs.append([-ca, -sa, 0.0])

    hits = raycast_multi_hits(mesh, np.asarray(origins), np.asarray(dirs))

    # Build radial outer profile r(phi) averaged over elevation rings that hit
    ring_radii = np.full((len(z_fracs), n_angles), np.nan, dtype=np.float64)
    for ri in range(len(z_fracs)):
        for ai in range(n_angles):
            h = hits[ri * n_angles + ai]
            if h:
                rad = max(0.0, r_outer - h[0][0]) * 1000.0
                ring_radii[ri, ai] = rad

    valid_cols = np.any(~np.isnan(ring_radii), axis=0)
    if not valid_cols.any():
        return {"dominant_symmetry": "unknown", "roughness": 0.0, "ms": _ms(t0)}

    # Fill any missed angles with ring mean so FFT stays clean (avoid empty-slice warnings)
    valid_counts = np.sum(~np.isnan(ring_radii), axis=0)
    col_sums = np.nansum(ring_radii, axis=0)
    r_prof = np.where(valid_counts > 0, col_sums / np.maximum(valid_counts, 1), np.nan)
    mean_r = float(np.nanmean(r_prof))
    r_prof = np.where(np.isnan(r_prof), mean_r, r_prof)

    # Azimuthal FFT
    centered = r_prof - mean_r
    spec = np.abs(np.fft.rfft(centered)) ** 2
    total_ac = float(np.sum(spec[1:]))

    if mean_r <= 1e-6 or total_ac / max(mean_r * mean_r * n_angles * n_angles, 1e-9) < 2e-5:
        dom_sym = "C_inf (axisymmetric)"
        dom_order = 0
        dom_ratio = 1.0
        hf_rough = 0.0
        top_modes = []
    else:
        # Harmonic energies for m = 1..36 (captures bolts AND gear tooth counts)
        max_m = min(36, len(spec) - 1)
        m_energies = [(m, float(spec[m]) / total_ac) for m in range(1, max_m + 1)]
        m_energies.sort(key=lambda x: -x[1])
        dom_order, dom_ratio = m_energies[0]
        dom_sym = f"C{dom_order}" if dom_ratio >= 0.30 else "asymmetric"
        hf_cut = min(len(spec) - 1, max(13, dom_order + 2))
        hf_rough = float(np.sum(spec[hf_cut:])) / total_ac
        top_modes = [{"order": m, "energy_ratio": round(er, 3)} for m, er in m_energies[:4]]

    return {
        "mean_outer_radius_mm": round(mean_r, 2),
        "radius_min_max_mm": [round(float(r_prof.min()), 2), round(float(r_prof.max()), 2)],
        "dominant_symmetry": dom_sym,
        "dominant_order": dom_order,
        "dominant_energy_ratio": round(dom_ratio, 3),
        "high_freq_roughness": round(hf_rough, 4),
        "top_harmonics": top_modes,
        "ms": _ms(t0),
    }


# ----------------------------------------------------------- Public Orchestrator

def radar_perceive(mesh: M.Mesh, *, axis: str = "z", n_slices: int = 48,
                   n_rays: int = 192, n_angles: int = 96) -> dict:
    """Full radar pulse perception pack: adaptive tomography + internal sonar + angular spectrum."""
    t0 = time.perf_counter()
    tomo = adaptive_tomography(mesh, axis=axis, n_slices=n_slices)
    sonar = internal_sonar(mesh, n_rays=n_rays)
    harm = angular_spectrum(mesh, n_angles=n_angles)

    summary = (
        f"Radar: {tomo['transition_count']} {axis.upper()}-transitions "
        f"(max_loops={tomo['max_loops']}), "
        f"cavity={sonar['enclosure_kind']} "
        f"(escape={sonar['escape_ratio'] * 100:.0f}%), "
        f"sym={harm['dominant_symmetry']}"
    )
    return {
        "schema": METHOD,
        "summary": summary,
        "tomography": tomo,
        "internal_sonar": sonar,
        "angular_spectrum": harm,
        "units": "mm",
        "exact": False,
        "ms": _ms(t0),
    }
