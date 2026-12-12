# -*- coding: utf-8 -*-
"""Metrology: turn a triangle mesh into millimetre facts.

The mesh lives in metres; every public length here is millimetres.  Volume,
area, centroid and bbox are exact for the given triangulation.  Wall
thickness, dihedral and curvature are sampled or derived diagnostics, so all
results are marked ``exact: False``.
"""

from __future__ import annotations

import numpy as np

from . import mesh as M
from .bvh import MeshBVH, get_bvh

EPS = 1e-12
_DET_EPS = 1e-14
_RAY_RAYS = 32
_RAY_TRIS = 64


# ---------------------------------------------------------------- helpers

def _tri_arrays(v: np.ndarray, f: np.ndarray):
    return v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]


def _face_normals(v: np.ndarray, f: np.ndarray):
    a, b, c = _tri_arrays(v, f)
    ab, ac = b - a, c - a
    scale = np.maximum(np.max(np.abs(ab), axis=1), np.max(np.abs(ac), axis=1))
    safe = np.where(scale > 0, scale, 1.0)
    n = np.cross(ab / safe[:, None], ac / safe[:, None])
    ln = np.linalg.norm(n, axis=1)
    out = np.zeros_like(n)
    ok = np.isfinite(ln) & (ln > np.finfo(float).tiny)
    out[ok] = n[ok] / ln[ok, None]
    return out, 0.5 * ln * scale**2


def _signed_volume(v: np.ndarray, f: np.ndarray) -> float:
    if len(f) == 0:
        return 0.0
    # Translate the tetrahedral fan near the mesh before integrating. Without
    # this, a small part at a large world coordinate loses all volume digits.
    origin = v[f[0, 0]]
    a, b, c = _tri_arrays(v, f)
    a, b, c = a - origin, b - origin, c - origin
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def _edge_table(v: np.ndarray, f: np.ndarray):
    """Undirected edges with face ownership, vectorised.

    Returns ``(reps, counts, sorted_order, starts, face_ids)`` where
    ``sorted_order`` indexes the 3M directed-edge array sorted by edge key.
    """
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], axis=0)
    face_ids = np.tile(np.arange(len(f), dtype=np.int64), 3)
    base = max(1, int(len(v)))
    key = np.minimum(e[:, 0], e[:, 1]).astype(np.int64) * base + \
        np.maximum(e[:, 0], e[:, 1]).astype(np.int64)
    order = np.argsort(key, kind="stable")
    ks = key[order]
    starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]]) if len(ks) else order
    counts = np.diff(starts, append=len(ks))
    reps = e[order[starts]]
    return reps, counts, order, starts, face_ids


# ---------------------------------------------------------------- rays

def _ray_block(o, d, a, e1, e2, t_min):
    """Moller-Trumbore for a block of rays ``(R,3)`` and tris ``(T,3)``."""
    h = np.cross(d[:, None, :], e2[None, :, :])
    det = np.einsum("tj,rtj->rt", e1, h)
    ok = np.abs(det) > _DET_EPS
    inv = np.zeros_like(det)
    np.divide(1.0, det, out=inv, where=ok)
    s = o[:, None, :] - a[None, :, :]
    u = np.einsum("rtj,rtj->rt", s, h) * inv
    q = np.cross(s, e1[None, :, :])
    vv = np.einsum("rtj,rj->rt", q, d) * inv
    t = np.einsum("tj,rtj->rt", e2, q) * inv
    hit = ok & (u >= -1e-9) & (vv >= -1e-9) & (u + vv <= 1.0 + 1e-9) & (t > t_min)
    return t, hit


def _ray_reduce(origins, dirs, a, e1, e2, mode="min", t_min=1e-7,
                normals=None, min_dot=None, *, mesh=None):
    """Reduce ray/triangle hits per ray: ``min`` distance or ``count``.

    ``normals`` + ``min_dot`` filter hits whose surface faces away from the
    ray (a grazing hit is not a wall thickness).  For an inward wall ray the
    opposite surface normal is roughly parallel to the ray, so ``min_dot=0.5``
    keeps real walls and rejects bevel/lip slivers.
    """
    origins = np.ascontiguousarray(origins, dtype=np.float64)
    dirs = np.ascontiguousarray(dirs, dtype=np.float64)
    n = len(origins)
    out = (np.full(n, np.inf) if mode == "min"
           else np.zeros(n, dtype=np.int64))
    if n == 0 or len(a) == 0:
        return out
    if len(a) > _RAY_TRIS:
        tree = get_bvh(mesh) if mesh is not None else MeshBVH.from_edges(a, e1, e2)
        threshold = np.nextafter(float(t_min), np.inf)  # _ray_block uses strict >
        if mode == "min":
            return tree.raycast_first(origins, dirs, threshold, normals=normals, min_dot=min_dot)
        return tree.raycast_count(origins, dirs, threshold)
    for s in range(0, n, _RAY_RAYS):
        o = origins[s:s + _RAY_RAYS]
        d = dirs[s:s + _RAY_RAYS]
        t, hit = _ray_block(o, d, a, e1, e2, t_min)
        if mode == "min":
            if normals is not None and min_dot is not None:
                hit &= np.einsum("tj,rj->rt", normals, d) > float(min_dot)
            out[s:s + len(o)] = np.where(hit, t, np.inf).min(axis=1)
        else:
            out[s:s + len(o)] = hit.sum(axis=1)
    return out


def _tri_edges(v, f):
    a, b, c = _tri_arrays(v, f)
    return a, b - a, c - a


# ---------------------------------------------------------------- measures

def _display(value, decimals):
    """Keep historical rounding at product scale without erasing tiny geometry."""
    value = float(value)
    if 0 < abs(value) < 10.0 ** (2 - decimals):
        return float(format(value, ".12g"))
    return round(value, decimals)


def bbox_mm(mesh: M.Mesh) -> dict:
    b = M.bbox(mesh)
    out = {k: [_display(float(x) * 1000.0, 4) for x in b[k]]
           for k in ("min", "max", "size", "center")}
    out["diag_mm"] = _display(float(b["diag"]) * 1000.0, 4)
    return out


def volume_mm3(mesh: M.Mesh) -> float:
    return _display(float(M.volume(mesh)) * 1e9, 6)


def area_mm2(mesh: M.Mesh) -> float:
    return _display(float(M.area(mesh)) * 1e6, 6)


def centroid_mm(mesh: M.Mesh) -> list[float]:
    return [_display(float(x) * 1000.0, 4) for x in M.centroid(mesh)]


def mass_properties(mesh: M.Mesh, density_kg_m3: float | None = None) -> dict:
    vol_m3 = float(M.volume(mesh))
    out = {
        "volume_mm3": _display(vol_m3 * 1e9, 6),
        "centroid_mm": centroid_mm(mesh),
        "density_kg_m3": (None if density_kg_m3 is None
                          else float(density_kg_m3)),
        "mass_kg": None,
        "exact": False,
    }
    if density_kg_m3 is not None:
        out["mass_kg"] = float(vol_m3 * float(density_kg_m3))
    return out


# ---------------------------------------------------------------- wall

def concave_edge_count(mesh: M.Mesh) -> int:
    """Number of reflex (concave) manifold edges.

    A convex solid -- cube, sphere, cylinder, cone, plate -- has none: every
    two-face edge bends away from the material.  A part with a cavity, a bore,
    or a pocket necessarily has at least one.  This is the honest discriminator
    between "this part has walls" and "this part is a lump of material".
    """
    v = np.asarray(mesh.verts, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    if len(f) == 0:
        return 0
    reps, counts, order, starts, face_ids = _edge_table(v, f)
    two = np.where(counts == 2)[0]
    if len(two) == 0:
        return 0
    f0 = face_ids[order[starts[two]]]
    f1 = face_ids[order[starts[two] + 1]]
    rep = reps[two]
    f1v = f[f1]
    # The third vertex of f1 (the one not on the shared edge).
    mask = (f1v != rep[:, 0:1]) & (f1v != rep[:, 1:2])
    other = v[f1v[np.arange(len(f1v)), mask.argmax(axis=1)]]
    fn, _ = _face_normals(v, f)
    a, _, _ = _tri_arrays(v, f)
    # Positive => the neighbour lies above f0's plane => reflex/concave edge.
    d = np.einsum("ij,ij->i", fn[f0], other - a[f0])
    diag = float(np.linalg.norm(v.max(axis=0) - v.min(axis=0)))
    tol = max(1e-12, diag * 1e-7)
    return int((d > tol).sum())


def wall_thickness(mesh: M.Mesh, max_samples: int = 600,
                   seed: int = 0) -> dict:
    """Wall thickness by inward face-normal rays.

    Face centres are sampled (area is not weighted); the nearest forward hit
    gives a local thickness.  This is a sampled lower bound, never a proof.

    A ray from an inward-facing surface only measures a *wall* if the part is
    actually hollow there.  On a solid part the ray simply crosses the body and
    reports the chord -- a 20 mm cube would "measure" a 20 mm wall, which is a
    plausible-looking lie.  So when the mesh has no reflex edge at all (a
    convex solid) the measurement is reported as not applicable: ``min_mm`` and
    its percentiles are ``None`` and ``applicable`` is ``False``.
    """
    v = np.asarray(mesh.verts, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    empty = {"min_mm": None, "p05_mm": None, "p50_mm": None, "p95_mm": None,
             "n_samples": 0, "n_hits": 0, "coverage": 0.0, "exact": False,
             "applicable": False, "note": "empty mesh"}
    if len(f) == 0:
        return empty
    if concave_edge_count(mesh) == 0:
        out = dict(empty)
        out.update({
            "n_samples": int(min(max(1, max_samples), len(f))),
            "note": "solid part: no opposing surface, wall thickness is not "
                    "applicable (a convex solid has no wall to measure)",
        })
        return out
    fn, _ = _face_normals(v, f)
    a, b, c = _tri_arrays(v, f)
    centroids = (a + b + c) / 3.0
    signed = _signed_volume(v, f)
    inward = fn if signed < 0.0 else -fn
    k = max(1, min(int(max_samples), len(f)))
    if k < len(f):
        rng = np.random.default_rng(int(seed))
        idx = np.unique(rng.integers(0, len(f), size=k))
    else:
        idx = np.arange(len(f), dtype=np.int64)
    diag = float(np.linalg.norm(v.max(axis=0) - v.min(axis=0)))
    off = max(1e-7, diag * 1e-6)
    origins = centroids[idx] + inward[idx] * off
    dirs = inward[idx]
    t = _ray_reduce(origins, dirs, a, b - a, c - a, mode="min", t_min=off * 0.5,
                    normals=fn, min_dot=0.8, mesh=mesh)
    good = np.isfinite(t) & (t > 0.0)
    d = t[good] * 1000.0
    if len(d) == 0:
        out = dict(empty)
        out.update({"n_samples": int(len(idx)), "n_hits": 0,
                    "applicable": False,
                    "note": "no inward hit; open or zero-thickness shell"})
        return out
    return {
        "min_mm": round(float(d.min()), 4),
        "p05_mm": round(float(np.percentile(d, 5)), 4),
        "p50_mm": round(float(np.percentile(d, 50)), 4),
        "p95_mm": round(float(np.percentile(d, 95)), 4),
        "n_samples": int(len(idx)),
        "n_hits": int(len(d)),
        "coverage": round(float(len(d)) / max(1, len(idx)), 4),
        "exact": False,
        "applicable": True,
        "method": "ray_face_center_inward",
    }


# ---------------------------------------------------------------- angles

def dihedral(mesh: M.Mesh, thresholds=(30.0, 60.0)) -> dict:
    """Dihedral angles across two-face edges; 0 means coplanar."""
    v = np.asarray(mesh.verts, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    th = [float(x) for x in (thresholds or (30.0, 60.0))] or [30.0, 60.0]
    empty = {"p50_deg": 0.0, "p95_deg": 0.0, "max_deg": 0.0, "n_edges": 0,
             "count_gt_30": 0, "count_gt_60": 0,
             "thresholds_deg": th,
             "counts_above": [{"threshold_deg": t, "count": 0} for t in th],
             "exact": False}
    if len(f) == 0:
        return empty
    _, counts, order, starts, face_ids = _edge_table(v, f)
    two = np.where(counts == 2)[0]
    if len(two) == 0:
        return empty
    f0 = face_ids[order[starts[two]]]
    f1 = face_ids[order[starts[two] + 1]]
    fn, _ = _face_normals(v, f)
    dots = np.clip(np.einsum("ij,ij->i", fn[f0], fn[f1]), -1.0, 1.0)
    ang = np.degrees(np.arccos(dots))
    return {
        "p50_deg": round(float(np.percentile(ang, 50)), 4),
        "p95_deg": round(float(np.percentile(ang, 95)), 4),
        "max_deg": round(float(ang.max()), 4),
        "n_edges": int(len(ang)),
        "count_gt_30": int((ang > th[0]).sum()),
        "count_gt_60": int((ang > th[-1]).sum()),
        "thresholds_deg": th,
        "counts_above": [{"threshold_deg": t, "count": int((ang > t).sum())}
                         for t in th],
        "exact": False,
    }


def vertex_normals(mesh: M.Mesh) -> np.ndarray:
    v = np.asarray(mesh.verts, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    if len(f) == 0:
        return np.zeros_like(v)
    fn, area = _face_normals(v, f)
    # A common normalising area preserves weighting at all physical scales.
    area_scale = float(area.max())
    weighted = fn * (area / area_scale if area_scale > 0 else area)[:, None]
    out = np.zeros_like(v)
    for c in range(3):
        out[:, c] = np.bincount(f.ravel(), weights=np.repeat(weighted[:, c], 3),
                                minlength=len(v))
    ln = np.linalg.norm(out, axis=1)
    ok = ln > EPS
    out[ok] /= ln[ok, None]
    out[~ok] = 0.0
    return out


def curvature(mesh: M.Mesh) -> dict:
    """Curvature proxy: angle between vertex normals across shared edges."""
    v = np.asarray(mesh.verts, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    empty = {"p50_deg": 0.0, "p95_deg": 0.0, "max_deg": 0.0, "n_edges": 0,
             "exact": False}
    if len(f) == 0:
        return empty
    reps, _, _, _, _ = _edge_table(v, f)
    vn = vertex_normals(mesh)
    n0 = np.linalg.norm(vn[reps[:, 0]], axis=1)
    n1 = np.linalg.norm(vn[reps[:, 1]], axis=1)
    good = (n0 > 0.5) & (n1 > 0.5)
    if not good.any():
        return empty
    dots = np.clip(np.einsum("ij,ij->i", vn[reps[good, 0]], vn[reps[good, 1]]),
                   -1.0, 1.0)
    ang = np.degrees(np.arccos(dots))
    return {
        "p50_deg": round(float(np.percentile(ang, 50)), 4),
        "p95_deg": round(float(np.percentile(ang, 95)), 4),
        "max_deg": round(float(ang.max()), 4),
        "n_edges": int(len(ang)),
        "exact": False,
        "method": "vertex_normal_variation",
    }


# ---------------------------------------------------------------- enclosure & self-intersection

def dangling_edge_length_mm(mesh: M.Mesh) -> float:
    """Total length of boundary (single-face / open) edges in millimetres."""
    v = np.asarray(mesh.verts, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    if len(f) == 0:
        return 0.0
    reps, counts, _, _, _ = _edge_table(v, f)
    open_edges = reps[counts == 1]
    if len(open_edges) == 0:
        return 0.0
    lengths = np.linalg.norm(v[open_edges[:, 1]] - v[open_edges[:, 0]], axis=1)
    return _display(float(lengths.sum()) * 1000.0, 6)


def flux_enclosure_error(mesh: M.Mesh) -> float:
    """Dimensionless Gauss-divergence surface enclosure residual.

    Combines the vector surface closure residual
    ``||sum(A_i * n_i)|| / sum(A_i)`` (nonzero for open shells and partially
    flipped meshes) with the signed-volume orientation residual (2.0 for
    globally inverted closed meshes).  Closed outward manifolds yield ~0.0.
    """
    v = np.asarray(mesh.verts, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    if len(f) == 0:
        return 0.0
    a, b, c = _tri_arrays(v, f)
    cross = 0.5 * np.cross(b - a, c - a)
    areas = np.linalg.norm(cross, axis=1)
    total_area = float(areas.sum())
    if not np.isfinite(total_area) or total_area <= EPS:
        return 0.0
    vec_residual = float(np.linalg.norm(cross.sum(axis=0))) / total_area
    signed_vol = _signed_volume(v, f)
    abs_vol = abs(signed_vol)
    orient_residual = (
        abs(signed_vol - abs_vol) / max(abs_vol, EPS)
        if signed_vol < 0.0 and abs_vol > EPS * (total_area ** 1.5)
        else 0.0
    )
    return float(max(vec_residual, orient_residual))


def _exact_overlap(a, b):
    """Exact dyadic orientation predicates for uncertain triangle pairs.

    Scale the six binary64 vertices by a common power of two. All cross
    products and plane signs are then Python integers. Positive-length
    intersections count, isolated contacts and zero-area faces do not.
    """
    from fractions import Fraction

    ratios = [float(x).as_integer_ratio() for tri in (a, b) for x in tri.flat]
    scale = max(d for _, d in ratios)
    xyz = [n * (scale // d) for n, d in ratios]
    vertices = list(zip(xyz[::3], xyz[1::3], xyz[2::3]))
    a, b = vertices[:3], vertices[3:]

    def sub(p, q):
        return p[0] - q[0], p[1] - q[1], p[2] - q[2]

    def cross(p, q):
        return (p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2],
                p[0] * q[1] - p[1] * q[0])

    def dot(p, q):
        return p[0] * q[0] + p[1] * q[1] + p[2] * q[2]

    def normal(p):
        return cross(sub(p[1], p[0]), sub(p[2], p[0]))

    na, nb = normal(a), normal(b)
    if not any(na) or not any(nb):
        return False
    db = [dot(na, sub(x, a[0])) for x in b]
    da = [dot(nb, sub(x, b[0])) for x in a]
    if min(db) > 0 or max(db) < 0 or min(da) > 0 or max(da) < 0:
        return False
    line = cross(na, nb)
    if not any(line):
        # Coplanar SAT. A separating supporting line also rejects shared
        # geometric edges whose endpoints have different vertex indices.
        for tri, other, n in ((a, b, na), (b, a, nb)):
            for i in range(3):
                inward = cross(n, sub(tri[i], tri[i - 1]))
                if all(dot(inward, sub(p, tri[i])) <= 0 for p in other):
                    return False
        return True

    # Unwelded seams can have different vertex IDs on either side. If
    # both plane cuts are boundary edges, there is no interior crossing.
    if da.count(0) == 2 and db.count(0) == 2:
        return False
    axis = max(range(3), key=lambda i: abs(line[i]))

    def interval(tri, side):
        x = [p[axis] for p in tri]
        cuts = [p for p, d in zip(x, side) if d == 0]
        for i in range(3):
            j = i - 1
            if side[i] * side[j] < 0:
                cuts.append(Fraction(side[i] * x[j] - side[j] * x[i], side[i] - side[j]))
        return min(cuts), max(cuts)

    alo, ahi = interval(a, da)
    blo, bhi = interval(b, db)
    return min(ahi, bhi) > max(alo, blo)


def _tri_tri_intersect_batch(v, f, ca, cb, spans=None):
    """Filter orientation signs in local coordinates, then resolve uncertain signs."""
    hit = np.zeros(len(ca), dtype=bool)
    if not len(ca):
        return hit
    a, b = v[f[ca]], v[f[cb]]
    # The boxes overlap, so twice the largest triangle extent bounds every
    # coordinate difference. This is a roundoff filter, never a contact gap.
    if spans is None:
        spans = np.ptp(v[f], axis=1).max(axis=1)
    span = np.maximum(spans[ca], spans[cb])
    tol = (64 * np.finfo(float).eps * (2 * span) ** 3)[:, None]

    def plane(tri, other):
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        return np.einsum("ij,ikj->ik", normal, other - tri[:, :1])

    def separated(side, eps):
        return (side > eps).all(axis=1) | (side < -eps).all(axis=1)

    db = plane(a, b)
    idx = np.flatnonzero(~separated(db, tol))
    if not len(idx):
        return hit
    da = plane(b[idx], a[idx])
    keep = ~separated(da, tol[idx])
    idx, da = idx[keep], da[keep]
    if not len(idx):
        return hit
    db, eps = db[idx], tol[idx]
    uncertain = ((np.abs(da) <= eps) | (np.abs(db) <= eps)).any(axis=1)

    # For strict plane crossings an endpoint of one cut interval must lie
    # inside the other triangle. Three oriented volumes test each such edge
    # without dividing by a nearly parallel plane/line denominator.
    clear = np.flatnonzero(~uncertain)
    if len(clear):
        rows = idx[clear]
        for p, q, side in ((a[rows], b[rows], da[clear]), (b[rows], a[rows], db[clear])):
            for i in range(3):
                crossing = (side[:, i] > 0) != (side[:, i - 1] > 0)
                if not crossing.any():
                    continue
                origin = p[crossing, i - 1]
                edge = p[crossing, i] - origin
                rel = q[crossing] - origin[:, None]
                orient = np.einsum("ij,ikj->ik", edge, np.cross(rel, rel[:, [1, 2, 0]]))
                bound = eps[clear[crossing]]
                hit[rows[crossing]] |= separated(orient, bound)
                uncertain[clear[crossing]] |= (np.abs(orient) <= bound).any(axis=1)

    # Nearly coplanar patches often separate along an in-plane edge normal.
    # A strict separating axis is conclusive even when plane signs are not.
    pending = idx[uncertain]
    if len(pending):
        tri = a[pending]
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        inward = np.cross(normal[:, None], tri - tri[:, [2, 0, 1]])
        rel = b[pending, None] - tri[:, :, None]
        proj = np.einsum("nij,nikj->nik", inward, rel)
        margin = 16 * span[pending, None] * tol[pending]
        pending = pending[~(proj.max(axis=2) < -margin).any(axis=1)]
    # Coincident assembly instances can repeat the same triangle pair
    # thousands of times under different vertex IDs. Reuse the exact test
    # within this BVH batch only, without merging faces or rounding positions.
    exact = {}
    for i in pending:
        key = (a[i].tobytes(), b[i].tobytes())
        if key not in exact:
            exact[key] = _exact_overlap(a[i], b[i])
        hit[i] = exact[key]
    return hit


def self_intersection(mesh: M.Mesh, max_pairs: int = 200000) -> dict:
    """Check non-adjacent pairs, stopping only at the caller's narrow-phase budget."""
    v = np.asarray(mesh.verts, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    max_pairs = max(0, int(max_pairs))
    checked = intersections = 0
    bad = np.zeros(len(f), dtype=bool)
    truncated = False
    if len(f) >= 2 and len(v) and np.isfinite(v).all():
        # Use the original coordinates for equality tests and exact dyadic
        # predicates. The plane tests form differences relative to a vertex.
        tree = get_bvh(mesh)
        spans = np.empty(len(f))
        spans[tree.faces_orig_idx] = (tree.tmax - tree.tmin).max(axis=1)
        for ca, cb in tree.overlapping_pairs():
            a0, a1, a2 = f[ca].T
            b0, b1, b2 = f[cb].T
            adjacent = ((a0 == b0) | (a0 == b1) | (a0 == b2) |
                        (a1 == b0) | (a1 == b1) | (a1 == b2) |
                        (a2 == b0) | (a2 == b1) | (a2 == b2))
            ca, cb = ca[~adjacent], cb[~adjacent]
            remaining = max_pairs - checked
            if len(ca) > remaining:
                ca, cb = ca[:remaining], cb[:remaining]
                truncated = True
            checked += len(ca)
            # If both boxes have width along an axis and just touch on it,
            # any contact lies on the boundary of BOTH triangles. Neither
            # coplanar area nor an interior crossing is possible. Retain
            # flat boxes: a triangle can lie in the separating plane.
            i, j = tree._tri_idx[ca], tree._tri_idx[cb]
            touch = np.zeros(len(i), dtype=bool)
            for axis in range(3):
                al, ah = tree.tmin[i, axis], tree.tmax[i, axis]
                bl, bh = tree.tmin[j, axis], tree.tmax[j, axis]
                touch |= ((al == bh) | (bl == ah)) & (al < ah) & (bl < bh)
            ca, cb = ca[~touch], cb[~touch]
            hits = _tri_tri_intersect_batch(v, f, ca, cb, spans)
            intersections += int(hits.sum())
            bad[ca[hits]] = bad[cb[hits]] = True
            if truncated:
                break
    return {
        "intersecting_pairs": intersections,
        "checked_pairs": checked,
        "self_intersection_ratio": round(float(bad.mean()), 8) if len(f) else 0.0,
        "truncated": truncated,
        "exact": not truncated,
    }


# ---------------------------------------------------------------- aggregate

_dihedral_fn = dihedral
_curvature_fn = curvature


def measure(mesh: M.Mesh, *, wall: bool = False, dihedral: bool = True,
            curvature: bool = False,
            self_intersect: bool = True,
            density_kg_m3: float | None = None) -> dict:
    out = {
        "bbox_mm": bbox_mm(mesh),
        "volume_mm3": volume_mm3(mesh),
        "area_mm2": area_mm2(mesh),
        "centroid_mm": centroid_mm(mesh),
        "topology": M.topology(mesh),
        "dangling_edge_length_mm": dangling_edge_length_mm(mesh),
        "flux_enclosure_error": flux_enclosure_error(mesh),
        "units": "mm",
        "exact": False,
    }
    if self_intersect:
        out["self_intersection"] = self_intersection(mesh)
    if density_kg_m3 is not None:
        out["mass"] = mass_properties(mesh, density_kg_m3)
    if wall:
        out["wall"] = wall_thickness(mesh)
    if dihedral:
        out["dihedral"] = _dihedral_fn(mesh)
    if curvature:
        out["curvature"] = _curvature_fn(mesh)
    return out


__all__ = ["bbox_mm", "volume_mm3", "area_mm2", "centroid_mm",
           "mass_properties", "wall_thickness", "concave_edge_count",
           "dihedral", "curvature", "vertex_normals",
           "self_intersection", "dangling_edge_length_mm",
           "flux_enclosure_error", "measure"]
