# -*- coding: utf-8 -*-
"""Implicit sweep/revolve/loft surfaces and shelling.  Units: metres, degrees.

Closed solids: ``revolve`` (looped profile, or open profile with ``caps``),
``loft`` (``closed_ring`` and ``caps``), ``sweep`` (closed path, or open path
with ``caps``), ``extrude`` (with ``caps``), ``thicken``.

Open surfaces: ``coons`` and ``gordon`` return an open quad patch (a single
layer); they are not watertight until passed through ``thicken``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np

from . import curves as _curves
from ._polygons import (earclip as _earclip, plane_coords as _plane_coords,
                        polygon_normal as _polygon_normal, triangulate_polygon as _triangulate_polygon)
from .errors import AttaError
from .mesh import Mesh, oriented, topology, weld
from .quadmesh import QuadMesh

__all__ = ["revolve", "loft", "loft_spline", "sweep", "coons", "gordon",
           "curve_network_surface", "thicken", "lobes", "extrude"]

_EPS = 1e-12


def _signed_area(p):
    return 0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1)
                              - p[:, 1] * np.roll(p[:, 0], -1)))


def _cap_tris(ring, outward):
    tris = _triangulate_polygon(ring)
    if float(_polygon_normal(ring) @ np.asarray(outward, dtype=np.float64)) < 0.0:
        tris = [(a, c, b) for a, b, c in tris]
    return tris


def _compress_profile(prof, tol):
    keep = [0]
    for i in range(1, len(prof)):
        if np.linalg.norm(prof[i] - prof[keep[-1]]) > tol:
            keep.append(i)
    return prof[keep]


def revolve(profile_rz, segments=96, axis="z", caps=True) -> Mesh:
    """Revolve an ``(r, z)`` profile about +Z.

    A profile whose first and last points coincide is treated as a closed
    cross-section (thin-wall cup/vase loops).  An open profile is revolved as
    a strip and, with ``caps=True``, closed by prepending/appending axis
    points, which produces flat end discs.  ``caps=False`` returns an open
    surface.  ``r <= 0`` points collapse to a single pole vertex.
    """
    prof = np.asarray(profile_rz, dtype=np.float64)
    if prof.ndim != 2 or prof.shape[1] != 2 or len(prof) < 2:
        raise AttaError("bad_arg", "profile_rz must be (n>=2,2) as [r, z]", path="profile_rz",
                        fix="pass a list of [radius, z] pairs in metres")
    if not np.isfinite(prof).all():
        raise AttaError("bad_arg", "profile_rz contains NaN or Inf", path="profile_rz",
                        fix="remove non-finite coordinates")
    if np.any(prof[:, 0] < -1e-9):
        raise AttaError("bad_arg", "profile radius must be >= 0", path="profile_rz",
                        fix="clip negative radii to 0")
    prof = prof.copy()
    prof[:, 0] = np.maximum(prof[:, 0], 0.0)
    seg = int(segments)
    if seg < 3:
        raise AttaError("bad_arg", "segments must be >= 3", path="segments",
                        fix="use segments >= 8")
    ax = str(axis).lower()
    if ax not in ("x", "y", "z"):
        raise AttaError("bad_arg", "axis must be 'x', 'y' or 'z'", path="axis",
                        fix="use axis='z'")

    tol = max(1e-12, 1e-9 * float(np.max(prof[:, 0])))
    looped = len(prof) >= 3 and np.linalg.norm(prof[0] - prof[-1]) <= tol
    if looped:
        prof = prof[:-1]
    prof = _compress_profile(prof, tol)
    if not looped and caps:
        if prof[0, 0] > tol:
            prof = np.vstack([[0.0, prof[0, 1]], prof])
        if prof[-1, 0] > tol:
            prof = np.vstack([prof, [0.0, prof[-1, 1]]])
        prof = _compress_profile(prof, tol)
    closed = bool(looped or caps)

    verts, rows = [], []
    thetas = np.linspace(0.0, 2.0 * math.pi, seg, endpoint=False)
    ct, st = np.cos(thetas), np.sin(thetas)
    for r, z in prof:
        if r <= tol:
            rows.append((True, len(verts)))
            verts.append([0.0, 0.0, float(z)])
        else:
            base = len(verts)
            verts.extend(np.column_stack([r * ct, r * st, np.full(seg, float(z))]))
            rows.append((False, base))

    def v(row, k):
        return row[1] if row[0] else row[1] + k

    faces = []
    pairs = [(i, (i + 1) % len(rows)) for i in range(len(rows))] if closed \
        else [(i, i + 1) for i in range(len(rows) - 1)]
    for ia, ib in pairs:
        ra, rb = rows[ia], rows[ib]
        if ra[0] and rb[0]:
            continue
        for k in range(seg):
            k1 = (k + 1) % seg
            if ra[0]:
                faces.append((v(ra, k), v(rb, k1), v(rb, k)))
            elif rb[0]:
                faces.append((v(ra, k), v(ra, k1), v(rb, k)))
            else:
                faces += [(v(ra, k), v(ra, k1), v(rb, k1)),
                          (v(ra, k), v(rb, k1), v(rb, k))]
    mesh = Mesh(np.asarray(verts, dtype=np.float64),
                np.asarray(faces, dtype=np.int64), {"kind": "revolve"})
    mesh = weld(mesh, 1e-9)
    if closed:
        mesh = oriented(mesh)
    if ax != "z":
        rot = (0.0, 90.0, 0.0) if ax == "x" else (-90.0, 0.0, 0.0)
        mesh = mesh.transform(rotate_deg=rot)
    return mesh


def loft(rings, closed_ring=True, caps=True) -> Mesh:
    """Loft between ``rings`` (each an ``(n,3)`` loop with the same ``n``).

    With ``closed_ring=True`` and ``caps=True`` the result is watertight.
    """
    rs = [np.asarray(r, dtype=np.float64) for r in rings]
    if len(rs) < 2:
        raise AttaError("bad_arg", "loft needs >= 2 rings", path="rings",
                        fix="provide at least two rings")
    n = len(rs[0])
    if n < 3 or any(r.ndim != 2 or r.shape != (n, 3) for r in rs):
        raise AttaError("bad_arg", "every ring must be (n,3) with the same n>=3",
                        path="rings", fix="pass equally sized [x,y,z] rings")
    if not all(np.isfinite(r).all() for r in rs):
        raise AttaError("bad_arg", "rings contain NaN or Inf", path="rings",
                        fix="remove non-finite coordinates")
    m = len(rs)
    verts = np.vstack(rs)
    faces = []
    span = n if closed_ring else n - 1
    for i in range(m - 1):
        for k in range(span):
            k1 = (k + 1) % n
            a = i * n + k
            b = i * n + k1
            c = (i + 1) * n + k1
            d = (i + 1) * n + k
            faces += [[a, b, c], [a, c, d]]
    if caps and closed_ring:
        c0 = rs[0].mean(axis=0)
        c1 = rs[1].mean(axis=0)
        for base, ring, outward in ((0, rs[0], c0 - c1),
                                    ((m - 1) * n, rs[-1], rs[-1].mean(axis=0) - rs[-2].mean(axis=0))):
            for a, b, c in _cap_tris(ring, outward):
                faces.append([base + a, base + b, base + c])
    mesh = Mesh(verts, np.asarray(faces, dtype=np.int64), {"kind": "loft"})
    mesh = weld(mesh, 1e-9)
    if closed_ring and caps:
        mesh = oriented(mesh)
    return mesh


def sweep(section_xy, path, closed=False, twist_deg=0.0, scale_end=1.0) -> Mesh:
    """Sweep a closed 2D section along a 3D path using transport frames.

    A closed path produces a closed tube (no caps); an open path is capped
    when ``scale_end`` stays positive so the end rings remain non-degenerate.
    """
    loop = np.asarray(section_xy, dtype=np.float64)
    if loop.ndim != 2 or loop.shape[1] != 2 or len(loop) < 3:
        raise AttaError("bad_arg", "section_xy must be (n>=3,2)", path="section_xy",
                        fix="pass a closed 2D section with at least three points")
    if not np.isfinite(loop).all():
        raise AttaError("bad_arg", "section_xy contains NaN or Inf", path="section_xy",
                        fix="remove non-finite coordinates")
    se = float(scale_end)
    if not math.isfinite(se) or se <= 0.0:
        raise AttaError("bad_arg", "scale_end must be finite and > 0", path="scale_end",
                        fix="use scale_end=1.0 for a constant section")
    p = np.asarray(path, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 2:
        raise AttaError("bad_arg", "path must be (n>=2,3)", path="path",
                        fix="pass a 3D polyline with at least two points")
    if closed and len(p) > 2 and np.linalg.norm(p[0] - p[-1]) <= 1e-12:
        p = p[:-1]
    if closed and len(p) < 3:
        raise AttaError("bad_arg", "closed sweep needs >= 3 path points", path="path",
                        fix="provide at least three points for a closed path")
    probe = np.vstack([p, p[:1]]) if closed else p
    t, nn, bb = _curves.parallel_frames(probe)
    if closed:
        t, nn, bb = t[:-1], nn[:-1], bb[:-1]
    m = len(p)
    frac = np.arange(m) / (float(m) if closed else float(max(1, m - 1)))
    tw = math.radians(float(twist_deg))
    rings = []
    for i in range(m):
        s = 1.0 + (se - 1.0) * float(frac[i])
        a = tw * float(frac[i])
        ca, sa = math.cos(a), math.sin(a)
        x = loop[:, 0] * ca - loop[:, 1] * sa
        y = loop[:, 0] * sa + loop[:, 1] * ca
        rings.append(p[i] + (s * x)[:, None] * nn[i] + (s * y)[:, None] * bb[i])
    n = len(loop)
    verts = np.concatenate(rings, axis=0)
    faces = []
    band = m if closed else m - 1
    for i in range(band):
        i1 = (i + 1) % m
        for k in range(n):
            k1 = (k + 1) % n
            a = i * n + k
            b = i * n + k1
            c = i1 * n + k1
            d = i1 * n + k
            faces += [[a, b, c], [a, c, d]]
    if not closed:
        tris = _earclip(loop)
        for a, b, c in tris:
            faces.append([a, c, b])
        base = (m - 1) * n
        for a, b, c in tris:
            faces.append([base + a, base + b, base + c])
    mesh = Mesh(verts, np.asarray(faces, dtype=np.int64), {"kind": "sweep"})
    mesh = weld(mesh, 1e-9)
    mesh = oriented(mesh)
    return mesh


def _resample_curve(points, n, name="curve"):
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 2:
        raise AttaError("bad_arg", "%s must be (n>=2,3)" % name, path=name,
                        fix="pass a 3D polyline")
    if len(p) == n:
        return p.copy()
    return _curves.resample_arclength(p, n, closed=False)


def _quad_faces(nu, nv, flip=False):
    faces = []
    for i in range(int(nu)):
        for j in range(int(nv)):
            a = i * (nv + 1) + j
            b = (i + 1) * (nv + 1) + j
            c = (i + 1) * (nv + 1) + (j + 1)
            d = i * (nv + 1) + (j + 1)
            faces += [[d, c, b], [d, b, a]] if flip else [[a, b, c], [a, c, d]]
    return faces


def _hermite_basis(u: np.ndarray) -> np.ndarray:
    """Evaluate cubic Hermite basis ``[h00, h01, h10, h11]`` on ``u in [0, 1]``."""
    u2 = u * u
    u3 = u2 * u
    h00 = 2.0 * u3 - 3.0 * u2 + 1.0
    h01 = -2.0 * u3 + 3.0 * u2
    h10 = u3 - 2.0 * u2 + u
    h11 = u3 - u2
    return np.column_stack([h00, h01, h10, h11])


def _curve_end_derivs(curve: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Second-order one-sided parametric derivatives at u=0 and u=1 of an (m, 3) curve."""
    m = len(curve)
    ds = 1.0 / float(max(1, m - 1))
    if m >= 3:
        d0 = (-3.0 * curve[0] + 4.0 * curve[1] - curve[2]) / (2.0 * ds)
        d1 = (3.0 * curve[-1] - 4.0 * curve[-2] + curve[-3]) / (2.0 * ds)
    else:
        d0 = (curve[-1] - curve[0]) / ds
        d1 = d0.copy()
    return d0, d1


def _parse_coons_tangent(raw, count: int, name: str) -> np.ndarray:
    """Parse a constant 3-vector or ``(K, 3)`` cross-boundary tangent curve into ``(count, 3)``."""
    arr = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise AttaError("bad_arg", "tangents[%r] contains NaN or Inf" % name,
                        path="tangents.%s" % name, fix="use finite 3D tangent vectors")
    if arr.ndim == 1 and arr.shape == (3,):
        return np.repeat(arr[None, :], count, axis=0)
    if arr.ndim == 2 and arr.shape[1] == 3 and len(arr) >= 2:
        if len(arr) == count:
            return arr.copy()
        s_src = np.linspace(0.0, 1.0, len(arr))
        s_dst = np.linspace(0.0, 1.0, count)
        return np.column_stack([np.interp(s_dst, s_src, arr[:, k]) for k in range(3)])
    raise AttaError("bad_arg", "tangents[%r] must be a 3-vector or (K>=2, 3) curve" % name,
                    path="tangents.%s" % name, fix="pass [dx, dy, dz] or a list of 3D tangent vectors")


def coons(edges, u_samples=32, v_samples=32, flip=False, *,
          tangents=None, return_quad: bool = False):
    """Bilinear or Bicubic Hermite Coons patch from ``edges=(bottom, right, top, left)``.

    Units: **metres**.  The four curves run around the patch:
    ``bottom`` (c00->c10), ``right`` (c10->c11), ``top`` (c11->c01),
    ``left`` (c01->c00).

    When ``tangents=None`` (default), evaluates the exact bilinear Coons patch.
    When ``tangents`` is provided (a dict with any subset of ``"bottom"``,
    ``"top"``, ``"left"``, ``"right"`` giving cross-boundary derivative vectors
    or curves ``dS/dt`` for bottom/top along ``s in [0,1]`` and ``dS/ds`` for
    left/right along ``t in [0,1]``, plus optional ``"twists"=(t00,t10,t01,t11)``),
    evaluates the **Bicubic Hermite Coons** surface for smooth G1 patch joining.
    Omitted twists use Adini estimates from the four boundary curves.

    Returns an **open** single-layer :class:`~atta.mesh.Mesh`, or a
    :class:`~atta.quadmesh.QuadMesh` with ``(u, v)`` UVs when ``return_quad=True``.
    """
    if not isinstance(edges, (list, tuple)) or len(edges) != 4:
        raise AttaError("bad_arg", "coons needs exactly 4 boundary curves",
                        path="edges", fix="pass (bottom, right, top, left) curves")
    nu, nv = max(2, int(u_samples)), max(2, int(v_samples))
    bottom = _resample_curve(edges[0], nu + 1, "edges[0]")
    right = _resample_curve(edges[1], nv + 1, "edges[1]")
    top = _resample_curve(edges[2], nu + 1, "edges[2]")
    left = _resample_curve(edges[3], nv + 1, "edges[3]")
    c0 = bottom.copy()
    c1 = top[::-1].copy()
    d0 = left[::-1].copy()
    d1 = right.copy()
    p00 = 0.5 * (c0[0] + d0[0])
    p10 = 0.5 * (c0[-1] + d1[0])
    p01 = 0.5 * (c1[0] + d0[-1])
    p11 = 0.5 * (c1[-1] + d1[-1])
    c0[0], c0[-1] = p00, p10
    d0[0], d0[-1] = p00, p01
    c1[0], c1[-1] = p01, p11
    d1[0], d1[-1] = p10, p11

    s = np.linspace(0.0, 1.0, nu + 1)
    t = np.linspace(0.0, 1.0, nv + 1)

    if tangents is None:
        ss, tt = s[:, None, None], t[None, :, None]
        surf = ((1.0 - tt) * c0[:, None, :] + tt * c1[:, None, :]
                + (1.0 - ss) * d0[None, :, :] + ss * d1[None, :, :]
                - ((1.0 - ss) * (1.0 - tt)) * p00
                - (ss * (1.0 - tt)) * p10
                - ((1.0 - ss) * tt) * p01
                - (ss * tt) * p11)
        coons_mode = "bilinear"
    else:
        if not isinstance(tangents, Mapping):
            raise AttaError("bad_arg", "tangents must be a dict mapping edge names to tangent vectors/curves",
                            path="tangents", fix="pass {'bottom': ..., 'top': ..., 'left': ..., 'right': ...}")
        unknown = set(tangents.keys()) - {"bottom", "top", "left", "right", "twists"}
        if unknown:
            raise AttaError("bad_arg", "unknown tangents key(s): %s" % sorted(unknown),
                            path="tangents", fix="use keys from bottom, top, left, right, twists")

        Hs = _hermite_basis(s)   # (nu+1, 4): [h00, h01, h10, h11]
        Ht = _hermite_basis(t)   # (nv+1, 4)
        c0_s0, c0_s1 = _curve_end_derivs(c0)
        c1_s0, c1_s1 = _curve_end_derivs(c1)
        d0_t0, d0_t1 = _curve_end_derivs(d0)
        d1_t0, d1_t1 = _curve_end_derivs(d1)

        # Adini twists are the mixed partials of the bilinearly blended
        # boundary patch. Use the same twists in the missing tangent fields
        # and the Hermite tensor correction to keep corner jets compatible.
        if tangents.get("twists") is None:
            mixed = (p11 - p10) - (p01 - p00)
            t00 = (c1_s0 - c0_s0) + (d1_t0 - d0_t0) - mixed
            t10 = (c1_s1 - c0_s1) + (d1_t0 - d0_t0) - mixed
            t01 = (c1_s0 - c0_s0) + (d1_t1 - d0_t1) - mixed
            t11 = (c1_s1 - c0_s1) + (d1_t1 - d0_t1) - mixed
        else:
            tw = np.asarray(tangents["twists"], dtype=np.float64)
            if tw.shape != (4, 3) or not np.isfinite(tw).all():
                raise AttaError("bad_arg", "tangents['twists'] must have shape (4, 3) for (t00, t10, t01, t11)",
                                path="tangents.twists", fix="pass four finite 3D corner twist vectors")
            t00, t10, t01, t11 = tw

        def cross_field(name, basis, start, end, twist0, twist1):
            if tangents.get(name) is not None:
                return _parse_coons_tangent(tangents[name], len(basis), name)
            return basis @ np.stack((start, end, twist0, twist1))

        c0_t = cross_field("bottom", Hs, d0_t0, d1_t0, t00, t10)
        c1_t = cross_field("top", Hs, d0_t1, d1_t1, t01, t11)
        d0_s = cross_field("left", Ht, c0_s0, c1_s0, t00, t01)
        d1_s = cross_field("right", Ht, c0_s1, c1_s1, t10, t11)

        P_u = (Hs[:, 0][:, None, None] * d0[None, :, :]
               + Hs[:, 1][:, None, None] * d1[None, :, :]
               + Hs[:, 2][:, None, None] * d0_s[None, :, :]
               + Hs[:, 3][:, None, None] * d1_s[None, :, :])
        P_v = (Ht[:, 0][None, :, None] * c0[:, None, :]
               + Ht[:, 1][None, :, None] * c1[:, None, :]
               + Ht[:, 2][None, :, None] * c0_t[:, None, :]
               + Ht[:, 3][None, :, None] * c1_t[:, None, :])

        # Corner Hermite tensor correction guarantees exact boundary interpolation.
        B = np.zeros((4, 4, 3), dtype=np.float64)
        B[0, 0], B[0, 1], B[0, 2], B[0, 3] = p00, p01, c0_t[0], c1_t[0]
        B[1, 0], B[1, 1], B[1, 2], B[1, 3] = p10, p11, c0_t[-1], c1_t[-1]
        B[2, 0], B[2, 1], B[2, 2], B[2, 3] = d0_s[0], d0_s[-1], t00, t01
        B[3, 0], B[3, 1], B[3, 2], B[3, 3] = d1_s[0], d1_s[-1], t10, t11

        P_uv = np.einsum("ia,abk,jb->ijk", Hs, B, Ht)
        surf = P_u + P_v - P_uv
        coons_mode = "bicubic_hermite"

    # Avoid cancellation in the Boolean sum at a shared patch boundary.
    surf[:, 0], surf[:, -1] = c0, c1
    surf[0], surf[-1] = d0, d1
    meta = {
        "kind": "coons",
        "open": True,
        "coons_mode": coons_mode,
        "quad_grid": {"nu": nu, "nv": nv, "closed_u": False, "closed_v": False},
    }
    if return_quad:
        return QuadMesh.from_grid(surf, closed_u=False, closed_v=False,
                                  flip=bool(flip), meta=meta)
    return Mesh(surf.reshape(-1, 3), np.asarray(_quad_faces(nu, nv, bool(flip)),
                                                dtype=np.int64), meta)


def _hats(nodes, xs):
    w = np.zeros((len(nodes), len(xs)))
    for k, x in enumerate(xs):
        if x <= nodes[0]:
            w[0, k] = 1.0
        elif x >= nodes[-1]:
            w[-1, k] = 1.0
        else:
            j = int(np.searchsorted(nodes, x) - 1)
            j = max(0, min(j, len(nodes) - 2))
            u = (x - nodes[j]) / (nodes[j + 1] - nodes[j])
            w[j, k] = 1.0 - u
            w[j + 1, k] = u
    return w


def _cubic_basis(nodes: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """Cardinal C2 cubic spline blending weights ``W[i, k]`` satisfying ``W[i, node_j] = delta_ij``."""
    m = len(nodes)
    if m < 3:
        return _hats(nodes, xs)
    from scipy.interpolate import CubicSpline
    cs = CubicSpline(nodes, np.eye(m, dtype=np.float64), axis=0, bc_type="not-a-knot")
    return np.ascontiguousarray(cs(xs).T, dtype=np.float64)


def _network_curve(points, mode, name):
    """Retain the native sample parameters, independently of output resolution."""
    from scipy.interpolate import CubicSpline, make_interp_spline

    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2 or not np.isfinite(points).all():
        raise AttaError("bad_arg", "%s must be a finite (n>=2,3) curve" % name,
                        path=name, fix="supply a sampled 3D curve")
    t = np.linspace(0, 1, len(points))
    curve = (CubicSpline(t, points) if mode == "cubic" else
             make_interp_spline(t, points, k=1))
    # Bound each cubic segment by its four Bezier controls. This also
    # contains the original polyline segment, including both endpoints.
    tangent = curve(t, 1) / (3 * (len(t) - 1))
    hull = np.stack((points[:-1], points[:-1] + tangent[:-1],
                     points[1:] - tangent[1:], points[1:]))
    return t, points, curve, hull.min(axis=0), hull.max(axis=0)


def _network_crossing(c, d, name):
    """Find a common point in 3D, starting from overlapping segment boxes."""
    u, a, cu, alo, ahi = c
    v, b, cv, blo, bhi = d
    scale = max(np.ptp(a, axis=0).max(), np.ptp(b, axis=0).max())
    eps = max(1e-11 * scale, 16 * np.spacing(max(np.abs(a).max(), np.abs(b).max())))
    linear_hit = None
    for i in range(len(u) - 1):
        hits = np.all((bhi >= alo[i] - eps) & (blo <= ahi[i] + eps), axis=1)
        for j in np.flatnonzero(hits):
            # Exact segment crossing for polylines, also a local Newton seed.
            A = np.column_stack((a[i+1] - a[i], b[j] - b[j+1]))
            delta = b[j] - a[i]
            st = np.clip(np.linalg.lstsq(A, delta, rcond=None)[0], 0, 1)
            lo, hi = np.array([u[i], v[j]]), np.array([u[i+1], v[j+1]])
            x = lo + st * (hi - lo)
            if np.linalg.norm(A @ st - delta) <= eps:
                linear_hit = (x[0], x[1], a[i] + st[0] * A[:, 0])
            for _ in range(20):
                pu, pv = cu(x[0]), cv(x[1])
                if np.linalg.norm(pu - pv) <= eps:
                    return x[0], x[1], pu + 0.5 * (pv - pu)
                jac = np.column_stack((cu(x[0], 1), -cv(x[1], 1)))
                step = np.linalg.lstsq(jac, pv - pu, rcond=None)[0]
                trial = np.clip(x + step, lo, hi)
                if np.array_equal(x, trial):
                    break
                x = trial
    if linear_hit is not None:
        return linear_hit
    raise AttaError("bad_arg", "Gordon curves do not intersect in 3D", path=name,
                    fix="supply a compatible network with one crossing per pair of curves")


def _network_family(curves, local, intersections, samples, mode):
    """Average oriented crossing parameters and invert the maps by monotone cubic interpolation."""
    from scipy.interpolate import CubicSpline, PchipInterpolator

    reverse = local[:, 0] > local[:, -1]
    local[reverse] = 1 - local[reverse]
    if np.any(np.diff(local, axis=1) <= 0):
        raise AttaError("bad_arg", "Gordon crossings are not strictly ordered", path="u_curves/v_curves",
                        fix="order both families consistently and remove duplicate crossings")
    nodes = local.mean(axis=0)
    # Include intersection lines in the sampled mesh whenever resolution permits.
    xs = np.linspace(nodes[0], nodes[-1], samples + 1)
    if len(nodes) <= len(xs):
        ids = np.rint((nodes - nodes[0]) * samples / (nodes[-1] - nodes[0])).astype(int)
        for k in range(1, len(ids) - 1):
            ids[k] = min(max(ids[k], ids[k-1] + 1), samples - (len(ids) - 1 - k))
        xs = np.interp(np.arange(samples + 1), ids, nodes)

    family = []
    for (t, points, curve, _, _), rev, params, anchors in zip(curves, reverse, local, intersections):
        if rev:
            points = points[::-1]
        mapped = PchipInterpolator(nodes, params)(xs)
        # Preserve the original cubic (including its end conditions) if
        # Newton found the crossings on it. Refit only for polyline anchors.
        native = 1 - params if rev else params
        if np.allclose(curve(native), anchors, rtol=0, atol=1e-11 * np.ptp(points, axis=0).max()):
            family.append(curve(1 - mapped if rev else mapped))
            continue
        keep = np.ones(len(t), dtype=bool)
        nearest = np.rint(params * (len(t) - 1)).astype(int)
        keep[nearest[np.abs(t[nearest] - params) <= 1e-12]] = False
        knots = np.r_[t[keep], params]
        data = np.vstack((points[keep], anchors))
        order = np.argsort(knots)
        knots, data = knots[order], data[order]
        if mode == "cubic":
            values = CubicSpline(knots, data)(mapped)
        else:
            values = np.column_stack([np.interp(mapped, knots, col) for col in data.T])
        family.append(values)
    return nodes, xs, np.stack(family)


def gordon(u_curves, v_curves, u_samples=32, v_samples=32, flip=False, *,
           interpolation: str = "cubic", return_quad: bool = False):
    """Transfinite (Gordon) patch through two curve families.

    Units: **metres**.  ``u_curves`` run along ``u`` at fixed ``v``;
    ``v_curves`` run along ``v`` at fixed ``u``.

    Sample indices give each input curve its native parameter. Each pair
    must intersect in 3D and the crossings must occur in order (a reversed
    curve is allowed). Monotone cubic maps align the crossings at their
    average parameters, recorded in ``meta["gordon_nodes"]``.

    When ``interpolation="cubic"`` (default) and a curve family has ``>= 3``
    curves, uses cardinal :class:`scipy.interpolate.CubicSpline` blending for
    exact curve interpolation AND smooth ``C2`` cross-curve curvature (falling
    back cleanly to linear blending when a family has only 2 curves or when
    ``interpolation="linear"``).

    Returns an **open** single-layer :class:`~atta.mesh.Mesh`, or a
    :class:`~atta.quadmesh.QuadMesh` with ``(u, v)`` UVs when ``return_quad=True``.
    """
    if len(u_curves) < 2 or len(v_curves) < 2:
        raise AttaError("bad_arg", "gordon needs >= 2 u curves and >= 2 v curves",
                        path="u_curves/v_curves", fix="provide at least two curves per family")
    mode = str(interpolation or "cubic").lower()
    if mode not in ("cubic", "linear"):
        raise AttaError("bad_arg", "interpolation must be 'cubic' or 'linear', got %r" % interpolation,
                        path="interpolation", fix="use interpolation='cubic' or 'linear'")
    nu, nv = max(2, int(u_samples)), max(2, int(v_samples))
    m, n = len(u_curves), len(v_curves)
    rows = [_network_curve(c, mode, "u_curves[%d]" % i) for i, c in enumerate(u_curves)]
    cols = [_network_curve(d, mode, "v_curves[%d]" % i) for i, d in enumerate(v_curves)]
    local_u, local_v = np.empty((m, n)), np.empty((n, m))
    P = np.empty((m, n, 3))
    for i, row in enumerate(rows):
        for j, col in enumerate(cols):
            local_u[i, j], local_v[j, i], P[i, j] = _network_crossing(
                row, col, "u_curves[%d]/v_curves[%d]" % (i, j))
    alpha, us, C = _network_family(rows, local_u, P, nu, mode)
    beta, vs, D = _network_family(cols, local_v, P.swapaxes(0, 1), nv, mode)
    blend = _cubic_basis if mode == "cubic" else _hats
    L, M = blend(beta, vs), blend(alpha, us)

    t1 = np.einsum("cj,cik->ijk", L, C)
    t2 = np.einsum("di,djk->ijk", M, D)
    t3 = np.einsum("cj,di,cdk->ijk", L, M, P)
    surf = t1 + t2 - t3
    meta = {
        "kind": "gordon",
        "open": True,
        "interpolation": mode,
        "gordon_nodes": {"alpha": alpha.tolist(), "beta": beta.tolist()},
        "quad_grid": {"nu": nu, "nv": nv, "closed_u": False, "closed_v": False,
                      "u": us.tolist(), "v": vs.tolist()},
    }
    if return_quad:
        uvs = np.stack(np.meshgrid(us, vs, indexing="ij"), axis=2)
        return QuadMesh.from_grid(surf, closed_u=False, closed_v=False,
                                  flip=bool(flip), meta=meta, uvs=uvs)
    return Mesh(surf.reshape(-1, 3), np.asarray(_quad_faces(nu, nv, bool(flip)),
                                                dtype=np.int64), meta)


# ---------------------------------------------------------------- loft_spline

def _resample_ring_3d(pts: np.ndarray, count: int, closed: bool) -> np.ndarray:
    """Resample a 3D ring or open polyline to ``count`` arc-length-spaced points."""
    p = np.asarray(pts, dtype=np.float64)
    if closed and len(p) > 2 and float(np.linalg.norm(p[0] - p[-1])) <= 1e-12:
        p = p[:-1]
    if len(p) == count:
        return p.copy()
    if not closed:
        return _curves.resample_arclength(p, count, closed=False)
    loop = np.vstack([p, p[:1]])
    seg = np.linalg.norm(np.diff(loop, axis=0), axis=1)
    total = float(seg.sum())
    if total <= _EPS:
        # Degenerate pole ring: return repeated centroid.
        return np.repeat(p.mean(axis=0, keepdims=True), count, axis=0)
    cum = np.concatenate([[0.0], np.cumsum(seg)]) / total
    targets = np.linspace(0.0, 1.0, count, endpoint=False)
    out = np.empty((count, 3), dtype=np.float64)
    for k in range(3):
        out[:, k] = np.interp(targets, cum, loop[:, k])
    return out


def _align_ring_3d(ref: np.ndarray, ring: np.ndarray, closed: bool) -> np.ndarray:
    """Reorder ``ring`` to minimize total squared 3D distance to ``ref`` (zero twist)."""
    n = len(ring)
    if not closed:
        d_fwd = float(np.sum((ref - ring) ** 2))
        d_rev = float(np.sum((ref - ring[::-1]) ** 2))
        return ring[::-1].copy() if d_rev < d_fwd else ring.copy()

    best = ring
    best_cost = float("inf")
    for cand in (ring, ring[::-1]):
        for shift in range(n):
            rolled = np.roll(cand, shift, axis=0)
            cost = float(np.sum((ref - rolled) ** 2))
            if cost < best_cost:
                best_cost = cost
                best = rolled
    return best.copy()


def _ring_area_and_perim(ring: np.ndarray) -> tuple[float, float]:
    """Enclosed 3D polygon area (via Newell cross magnitude) and perimeter."""
    nxt = np.roll(ring, -1, axis=0)
    perim = float(np.linalg.norm(nxt - ring, axis=1).sum())
    c = ring.mean(axis=0)
    q = ring - c
    qn = np.roll(q, -1, axis=0)
    cross_sum = np.cross(q, qn).sum(axis=0)
    return 0.5 * float(np.linalg.norm(cross_sum)), perim


def _apply_guide_rails(Q: np.ndarray, t_out: np.ndarray, guide_rails,
                       closed_ring: bool) -> np.ndarray:
    """Smoothly deform loft grid ``Q`` ``(M_out, N, 3)`` to interpolate 3D ``guide_rails``."""
    m_out, n_pts, _ = Q.shape
    rails_raw = list(guide_rails)
    if not rails_raw:
        return Q

    # Map each rail to its best matching ring vertex index j_r and resampled positions.
    rail_by_idx: dict[int, list[np.ndarray]] = {}
    for ri, raw in enumerate(rails_raw):
        r = np.asarray(raw, dtype=np.float64)
        if r.ndim != 2 or r.shape[1] != 3 or len(r) < 2 or not np.isfinite(r).all():
            raise AttaError("bad_arg", "guide_rails[%d] must be a finite (K>=2, 3) curve" % ri,
                            path="guide_rails[%d]" % ri, fix="pass 3D polyline guide rails in metres")
        # Orient rail longitudinally from station 0 to station -1.
        d_fwd = (float(np.min(np.linalg.norm(Q[0] - r[0], axis=1)))
                 + float(np.min(np.linalg.norm(Q[-1] - r[-1], axis=1))))
        d_rev = (float(np.min(np.linalg.norm(Q[0] - r[-1], axis=1)))
                 + float(np.min(np.linalg.norm(Q[-1] - r[0], axis=1))))
        if d_rev < d_fwd:
            r = r[::-1].copy()

        # Parameterize rail by arc length and evaluate at normalized longitudinal parameters t_out.
        seg = np.linalg.norm(np.diff(r, axis=0), axis=1)
        total = float(seg.sum())
        if total <= _EPS:
            raise AttaError("bad_arg", "guide_rails[%d] has zero length" % ri,
                            path="guide_rails[%d]" % ri, fix="provide a non-degenerate guide rail")
        cum = np.concatenate([[0.0], np.cumsum(seg)]) / total
        r_eval = np.column_stack([np.interp(t_out, cum, r[:, k]) for k in range(3)])

        # Best corresponding ring vertex index (end-weighted matching).
        end_dist = (np.linalg.norm(Q[0] - r_eval[0], axis=1) ** 2
                    + np.linalg.norm(Q[-1] - r_eval[-1], axis=1) ** 2
                    + 0.25 * np.mean(np.linalg.norm(Q - r_eval[:, None, :], axis=2) ** 2, axis=0))
        j_best = int(np.argmin(end_dist))
        rail_by_idx.setdefault(j_best, []).append(r_eval)

    sorted_js = sorted(rail_by_idx.keys())
    deltas = {
        j: np.mean(rail_by_idx[j], axis=0) - Q[:, j, :]
        for j in sorted_js
    }
    R = len(sorted_js)
    out = Q.copy()

    if R == 1:
        j0 = sorted_js[0]
        d0 = deltas[j0]  # (M_out, 3)
        idx = np.arange(n_pts, dtype=np.float64)
        if closed_ring:
            ang = 2.0 * math.pi * ((idx - j0) / float(n_pts))
            w = 0.5 * (1.0 + np.cos(ang))  # 1 at j0, 0 opposite, C^inf smooth
        else:
            dist = np.abs(idx - j0) / float(max(1, n_pts - 1))
            w = 0.5 * (1.0 + np.cos(math.pi * np.clip(dist, 0.0, 1.0)))
        out += d0[:, None, :] * w[None, :, None]
        return out

    # R >= 2: C1 smoothstep Hermite blend between consecutive rail indices around ring.
    def smoothstep(u: np.ndarray) -> np.ndarray:
        return 2.0 * u * u * u - 3.0 * u * u + 1.0  # h00: 1 at u=0, 0 at u=1

    disp = np.zeros_like(Q)
    if closed_ring:
        for idx_r in range(R):
            ja = sorted_js[idx_r]
            jb = sorted_js[(idx_r + 1) % R]
            span = (jb - ja) % n_pts
            if span == 0:
                continue
            da, db = deltas[ja], deltas[jb]
            for step in range(span):
                j = (ja + step) % n_pts
                u = float(step) / float(span)
                wa = 2.0 * u * u * u - 3.0 * u * u + 1.0
                disp[:, j, :] = wa * da + (1.0 - wa) * db
    else:
        # Open ring: constant clamp outside [first_j, last_j], smoothstep inside.
        first_j, last_j = sorted_js[0], sorted_js[-1]
        for j in range(0, first_j + 1):
            disp[:, j, :] = deltas[first_j]
        for j in range(last_j, n_pts):
            disp[:, j, :] = deltas[last_j]
        for idx_r in range(R - 1):
            ja, jb = sorted_js[idx_r], sorted_js[idx_r + 1]
            span = jb - ja
            da, db = deltas[ja], deltas[jb]
            for step in range(span + 1):
                j = ja + step
                u = float(step) / float(span)
                wa = 2.0 * u * u * u - 3.0 * u * u + 1.0
                disp[:, j, :] = wa * da + (1.0 - wa) * db

    out += disp
    return out


def loft_spline(rings, *, samples_per_seg: int = 4, closed_ring: bool = True,
                caps: bool = True, guide_rails=None, tension: float = 0.0,
                return_quad: bool = False):
    """Smooth centripetal Catmull-Rom / Cardinal spline loft through 3D rings.

    Units: **metres**.  Resamples rings to a common vertex count by arc length,
    aligns ring correspondence to prevent twisting, interpolates longitudinally
    with centripetal Cardinal/Catmull-Rom Hermite splines, and optionally
    conforms smoothly to 3D ``guide_rails``.

    Parameters
    ----------
    rings:
        Sequence of ``>= 2`` 3D cross-section rings (each ``(n >= 3, 3)`` when
        ``closed_ring=True`` or ``(n >= 2, 3)`` when open).
    samples_per_seg:
        Number of subdivisions per longitudinal ring interval (``>= 1``).
    closed_ring:
        Whether each ring is a closed loop.
    caps:
        Add planar end caps (automatically skipped on collapsed pole/slit tips).
    guide_rails:
        Optional sequence of 3D polyline rail curves guiding the loft surface.
    tension:
        Cardinal spline tension in ``[-1.0, 1.0]`` (``0.0`` = centripetal
        Catmull-Rom, higher values tighten toward linear).
    return_quad:
        If ``True``, returns a :class:`~atta.quadmesh.QuadMesh` with cylindrical
        ``(u, v)`` UVs instead of a triangulated :class:`~atta.mesh.Mesh`.
    """
    if not isinstance(rings, (list, tuple)) or len(rings) < 2:
        raise AttaError("bad_arg", "loft_spline needs >= 2 rings", path="rings",
                        fix="provide at least two 3D cross-section rings")
    spp = int(samples_per_seg)
    if spp < 1:
        raise AttaError("bad_arg", "samples_per_seg must be >= 1", path="samples_per_seg",
                        fix="use samples_per_seg >= 1, e.g. 4")
    tau = float(tension)
    if not math.isfinite(tau) or abs(tau) > 1.0:
        raise AttaError("bad_arg", "tension must be finite and in [-1.0, 1.0]", path="tension",
                        fix="use tension=0.0 for centripetal Catmull-Rom")

    min_pts = 3 if closed_ring else 2
    parsed: list[np.ndarray] = []
    for i, raw in enumerate(rings):
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) < min_pts:
            raise AttaError("bad_arg", "rings[%d] must be (n>=%d, 3)" % (i, min_pts),
                            path="rings[%d]" % i, fix="pass 3D [x,y,z] rings in metres")
        if not np.isfinite(arr).all():
            raise AttaError("bad_arg", "rings[%d] contains NaN or Inf" % i,
                            path="rings[%d]" % i, fix="remove non-finite coordinates")
        if closed_ring and len(arr) > 3 and float(np.linalg.norm(arr[0] - arr[-1])) <= 1e-12:
            arr = arr[:-1]
        parsed.append(arr)

    n_pts = max(len(r) for r in parsed)
    prepared = [_resample_ring_3d(r, n_pts, bool(closed_ring)) for r in parsed]
    for i in range(1, len(prepared)):
        prepared[i] = _align_ring_3d(prepared[i - 1], prepared[i], bool(closed_ring))

    P = np.stack(prepared, axis=0)  # (M, N, 3)
    m = len(P)

    # Centripetal parameterization along stations.
    seg_dist = np.array([
        float(np.mean(np.linalg.norm(P[i + 1] - P[i], axis=1)))
        for i in range(m - 1)
    ], dtype=np.float64)
    if np.any(seg_dist <= _EPS):
        raise AttaError("bad_arg", "consecutive loft_spline rings are coincident",
                        path="rings", fix="separate consecutive rings in 3D space")
    dt = np.sqrt(seg_dist)
    knots = np.concatenate([[0.0], np.cumsum(dt)])
    knots /= knots[-1]
    dt = np.diff(knots)

    if m == 2:
        us_seg = np.linspace(0.0, 1.0, spp + 1)
        Q = (1.0 - us_seg)[:, None, None] * P[0:1] + us_seg[:, None, None] * P[1:2]
        t_out = us_seg.copy()
    else:
        # Secants and centripetal Bessel/Catmull-Rom tangents scaled by (1 - tension).
        sec = (P[1:] - P[:-1]) / dt[:, None, None]  # (m-1, N, 3)
        tang = np.empty_like(P)
        scale = 1.0 - tau
        tang[0] = scale * sec[0]
        tang[-1] = scale * sec[-1]
        for i in range(1, m - 1):
            w_prev = dt[i] / (dt[i - 1] + dt[i])
            w_next = dt[i - 1] / (dt[i - 1] + dt[i])
            tang[i] = scale * (w_prev * sec[i - 1] + w_next * sec[i])

        m_out = (m - 1) * spp + 1
        Q = np.empty((m_out, n_pts, 3), dtype=np.float64)
        t_out = np.empty(m_out, dtype=np.float64)
        u_local = np.arange(spp, dtype=np.float64) / float(spp)
        H = _hermite_basis(u_local)  # (spp, 4): [h00, h01, h10, h11]
        for i in range(m - 1):
            h_dt = dt[i]
            block = (H[:, 0][:, None, None] * P[i][None, :, :]
                     + H[:, 1][:, None, None] * P[i + 1][None, :, :]
                     + H[:, 2][:, None, None] * (h_dt * tang[i])[None, :, :]
                     + H[:, 3][:, None, None] * (h_dt * tang[i + 1])[None, :, :])
            Q[i * spp:(i + 1) * spp] = block
            t_out[i * spp:(i + 1) * spp] = knots[i] + u_local * h_dt
        Q[-1] = P[-1]
        t_out[-1] = 1.0

    if guide_rails is not None:
        Q = _apply_guide_rails(Q, t_out, guide_rails, bool(closed_ring))

    m_out = len(Q)
    meta = {
        "kind": "loft_spline",
        "closed_ring": bool(closed_ring),
        "caps": bool(caps),
        "stations": int(m_out),
        "ring_points": int(n_pts),
        "tension": tau,
        "n_guide_rails": len(guide_rails) if guide_rails is not None else 0,
    }

    if return_quad:
        qm = QuadMesh.from_grid(Q, closed_u=False, closed_v=bool(closed_ring), meta=meta)
        if caps and closed_ring:
            extra_faces = list(qm.faces)
            extra_uv_faces = list(qm.uv_faces) if qm.uv_faces is not None else None
            uv_list = qm.uvs.tolist() if qm.uvs is not None else []
            for end_idx, reverse_cap in ((0, False), (m_out - 1, True)):
                ring = Q[end_idx]
                r_area, r_perim = _ring_area_and_perim(ring)
                if r_area <= 1e-12 * max(r_perim * r_perim, 1.0):
                    continue
                base = end_idx * n_pts
                cap_vids = tuple(base + k for k in (range(n_pts - 1, -1, -1) if reverse_cap else range(n_pts)))
                extra_faces.append(cap_vids)
                if extra_uv_faces is not None:
                    uv_base = len(uv_list)
                    angles = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False)
                    if reverse_cap:
                        angles = angles[::-1]
                    for ang in angles:
                        uv_list.append([0.5 + 0.5 * math.cos(float(ang)),
                                        0.5 + 0.5 * math.sin(float(ang))])
                    extra_uv_faces.append(tuple(uv_base + k for k in range(n_pts)))
            qm = QuadMesh(
                verts=qm.verts,
                faces=extra_faces,
                uvs=np.asarray(uv_list, dtype=np.float64) if extra_uv_faces is not None else None,
                uv_faces=extra_uv_faces,
                meta=meta,
            )
        return qm

    verts = Q.reshape(m_out * n_pts, 3)
    faces = []
    span = n_pts if closed_ring else n_pts - 1
    for i in range(m_out - 1):
        for k in range(span):
            k1 = (k + 1) % n_pts
            a = i * n_pts + k
            b = i * n_pts + k1
            c = (i + 1) * n_pts + k1
            d = (i + 1) * n_pts + k
            faces.append([a, b, c])
            faces.append([a, c, d])

    if caps and closed_ring:
        for end_idx, nbr_idx in ((0, 1), (m_out - 1, m_out - 2)):
            ring = Q[end_idx]
            r_area, r_perim = _ring_area_and_perim(ring)
            if r_area <= 1e-12 * max(r_perim * r_perim, 1.0):
                continue
            outward = ring.mean(axis=0) - Q[nbr_idx].mean(axis=0)
            if float(np.linalg.norm(outward)) <= _EPS:
                outward = _polygon_normal(ring) * (-1.0 if end_idx == 0 else 1.0)
            base = end_idx * n_pts
            for a, b, c in _cap_tris(ring, outward):
                faces.append([base + a, base + b, base + c])

    mesh = Mesh(verts, np.asarray(faces, dtype=np.int64), meta)
    mesh = weld(mesh, 1e-9)
    if closed_ring and caps:
        mesh = oriented(mesh)
    return mesh


# ---------------------------------------------------------------- curve_network_surface

def _sample_blueprint_curve(raw_pts, x_targets: np.ndarray, name: str) -> np.ndarray:
    """Evaluate a 2D silhouette curve ``[[x, val], ...]`` smoothly at ``x_targets``."""
    arr = np.asarray(raw_pts, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2 or len(arr) < 2:
        raise AttaError("bad_arg", "%s must be an (n>=2, 2) array of 2D blueprint points" % name,
                        path=name, fix="pass [[x, coord], ...] with at least two points")
    if not np.isfinite(arr).all():
        raise AttaError("bad_arg", "%s contains NaN or Inf" % name, path=name,
                        fix="remove non-finite blueprint coordinates")
    # Flip if decreasing in x
    if arr[-1, 0] < arr[0, 0]:
        arr = arr[::-1].copy()
    # Deduplicate consecutive identical x points while preserving monotonicity
    keep = [0]
    for i in range(1, len(arr)):
        if arr[i, 0] > arr[keep[-1], 0] + 1e-12:
            keep.append(i)
    clean = arr[keep]
    if len(clean) >= 2 and np.all(np.diff(clean[:, 0]) > 0.0):
        xs = clean[:, 0]
        ys = clean[:, 1]
        xc = np.clip(x_targets, xs[0], xs[-1])
        if len(clean) >= 3:
            from scipy.interpolate import PchipInterpolator
            return PchipInterpolator(xs, ys)(xc)
        return np.interp(xc, xs, ys)
    # Fallback: parametric arc-length resampling mapped onto x_targets fraction
    resampled = _curves.resample_arclength(arr, len(x_targets), closed=False)
    return resampled[:, 1]


def _thicken_quad_grid(qm: QuadMesh, thickness: float) -> QuadMesh:
    """Thicken an open quad grid ``QuadMesh`` into a pure-quad closed shell."""
    tri_mesh = qm.to_tri_mesh(keep_quad_meta=False)
    top_v, bot_v = _offset_layers(tri_mesh.verts, tri_mesh.faces, float(thickness), 0.0)
    n = len(qm.verts)
    all_v = np.vstack([top_v, bot_v])
    out_faces: list[tuple[int, ...]] = list(qm.faces)
    out_faces.extend(tuple(n + v for v in reversed(f)) for f in qm.faces)

    # Boundary directed edges become side-wall quads.
    counts: dict[tuple[int, int], int] = {}
    directed: dict[tuple[int, int], tuple[int, int]] = {}
    for f in qm.faces:
        k = len(f)
        for c in range(k):
            a, b = f[c], f[(c + 1) % k]
            key = (a, b) if a < b else (b, a)
            counts[key] = counts.get(key, 0) + 1
            directed.setdefault(key, (a, b))
    for key, (a, b) in directed.items():
        if counts[key] == 1:
            out_faces.append((b, a, n + a, n + b))

    meta = dict(qm.meta)
    meta.update({"open": False, "thickness": float(thickness)})
    return QuadMesh(verts=all_v, faces=out_faces, meta=meta).compute_box_uv()


def curve_network_surface(views=None, u_curves=None, v_curves=None, *,
                          u_samples: int = 32, v_samples: int = 32,
                          thickness: float = 0.0, return_quad: bool = False):
    """Build a smooth 3D surface or shell from 3D curve networks or 2D multi-view blueprints.

    Units: **metres**.

    Two modes are supported:

    1. **Direct 3D curve network** (``u_curves`` and ``v_curves`` provided):
       builds a smooth cubic Gordon surface (and thickens when ``thickness > 0``).
    2. **2D multi-view blueprint** (``views`` provided):
       accepts ``views={"front": {"top": [[x,z],...], "bottom": [[x,z],...]},
       "top": {"left": [[x,y],...], "right": [[x,y],...]}}`` (missing ``left``
       or ``right`` is mirrored across ``y=0``).  Reconstructs the 3D upper,
       lower, left and right spine curves:
       - If both ``front.top`` and ``front.bottom`` are supplied, builds a
         closed 4-rail aerodynamic/fuselage lofted shell matching both front
         (XZ) and top (XY) silhouettes.
       - If only ``front.top`` is supplied, builds an open cubic Gordon canopy
         surface (thickened into a closed shell when ``thickness > 0``).
    """
    t_val = float(thickness)
    if not math.isfinite(t_val) or t_val < 0.0:
        raise AttaError("bad_arg", "thickness must be finite and >= 0", path="thickness",
                        fix="use thickness >= 0 in metres")
    nu, nv = max(2, int(u_samples)), max(4, int(v_samples))

    if views is None:
        if u_curves is None or v_curves is None:
            raise AttaError("bad_arg",
                            "curve_network_surface needs either 'views' or both 'u_curves' and 'v_curves'",
                            path="views",
                            fix="pass views={'front': ..., 'top': ...} or u_curves + v_curves")
        surf = gordon(u_curves, v_curves, u_samples=nu, v_samples=nv,
                      interpolation="cubic", return_quad=return_quad)
        if t_val > 0.0:
            if return_quad:
                return _thicken_quad_grid(surf, t_val)
            return thicken(surf, t_val)
        return surf

    if not isinstance(views, Mapping):
        raise AttaError("bad_arg", "views must be a mapping with 'front' and 'top' curves",
                        path="views", fix="pass views={'front': {...}, 'top': {...}}")
    front = views.get("front")
    top_v = views.get("top")
    if not isinstance(front, Mapping) or not isinstance(top_v, Mapping):
        raise AttaError("bad_arg", "views requires both 'front' (XZ) and 'top' (XY) dicts",
                        path="views", fix="pass views={'front': {'top': ...}, 'top': {'left': ..., 'right': ...}}")

    f_top_raw = front.get("top") if front.get("top") is not None else front.get("profile")
    f_bot_raw = front.get("bottom")
    t_left_raw = top_v.get("left")
    t_right_raw = top_v.get("right")

    if f_top_raw is None:
        raise AttaError("bad_arg", "views['front'] must provide 'top' (or 'profile') [[x, z], ...]",
                        path="views.front.top", fix="pass [[x, z], ...] curve in metres")
    if t_left_raw is None and t_right_raw is None:
        raise AttaError("bad_arg", "views['top'] must provide 'left' and/or 'right' [[x, y], ...]",
                        path="views.top", fix="pass 'left' and/or 'right' [[x, y], ...] curves in metres")

    # Mirror single-sided top blueprint across y = 0 for symmetric designs.
    if t_left_raw is None:
        tr = np.asarray(t_right_raw, dtype=np.float64)
        t_left_raw = np.column_stack([tr[:, 0], -tr[:, 1]])
    elif t_right_raw is None:
        tl = np.asarray(t_left_raw, dtype=np.float64)
        t_right_raw = np.column_stack([tl[:, 0], -tl[:, 1]])

    # Determine common x domain across all supplied curves.
    curves_for_x = [np.asarray(f_top_raw, dtype=np.float64),
                    np.asarray(t_left_raw, dtype=np.float64),
                    np.asarray(t_right_raw, dtype=np.float64)]
    if f_bot_raw is not None:
        curves_for_x.append(np.asarray(f_bot_raw, dtype=np.float64))
    for ci, ca in enumerate(curves_for_x):
        if ca.ndim != 2 or ca.shape[1] != 2 or len(ca) < 2 or not np.isfinite(ca).all():
            raise AttaError("bad_arg", "blueprint curve %d must be finite (n>=2, 2)" % ci,
                            path="views", fix="pass finite [[x, y/z], ...] curves")

    x_lo = max(float(ca[:, 0].min()) for ca in curves_for_x)
    x_hi = min(float(ca[:, 0].max()) for ca in curves_for_x)
    if x_hi <= x_lo + _EPS:
        # Fall back to union span if curves slightly miss overlap.
        x_lo = min(float(ca[:, 0].min()) for ca in curves_for_x)
        x_hi = max(float(ca[:, 0].max()) for ca in curves_for_x)
    if x_hi <= x_lo + _EPS:
        raise AttaError("bad_arg", "blueprint curves have zero x span", path="views",
                        fix="give blueprint curves distinct x coordinates")

    xs = np.linspace(x_lo, x_hi, nu + 1)
    z_top = _sample_blueprint_curve(f_top_raw, xs, "views.front.top")
    y_left = _sample_blueprint_curve(t_left_raw, xs, "views.top.left")
    y_right = _sample_blueprint_curve(t_right_raw, xs, "views.top.right")

    y_mid = 0.5 * (y_left + y_right)
    half_y = 0.5 * np.abs(y_right - y_left)
    # Ensure left/right sign ordering matches y_right >= y_left.
    y_hi = y_mid + half_y
    y_lo = y_mid - half_y

    if f_bot_raw is not None:
        # Closed 4-rail fuselage / aerodynamic shell matching all 4 blueprint silhouettes.
        z_bot = _sample_blueprint_curve(f_bot_raw, xs, "views.front.bottom")
        z_mid = 0.5 * (z_top + z_bot)
        half_z = 0.5 * np.abs(z_top - z_bot)

        # Even ring count guarantees slit/knife-edge tips zip symmetrically on weld.
        n_ring = nv if (nv % 2 == 0) else (nv + 1)
        theta = np.linspace(0.0, 2.0 * math.pi, n_ring, endpoint=False)
        ct = np.cos(theta)
        st = np.sin(theta)

        grid = np.empty((nu + 1, n_ring, 3), dtype=np.float64)
        grid[:, :, 0] = xs[:, None]
        grid[:, :, 1] = y_mid[:, None] + half_y[:, None] * ct[None, :]
        grid[:, :, 2] = z_mid[:, None] + half_z[:, None] * st[None, :]

        meta = {
            "kind": "curve_network_surface",
            "mode": "blueprint_fuselage",
            "open": False,
            "n_stations": int(nu + 1),
            "ring_points": int(n_ring),
            "spines": {
                "top_z_range": [float(z_top.min()), float(z_top.max())],
                "bottom_z_range": [float(z_bot.min()), float(z_bot.max())],
                "max_width_m": float(2.0 * half_y.max()),
                "max_height_m": float(2.0 * half_z.max()),
            },
        }
        if return_quad:
            return QuadMesh.from_grid(grid, closed_u=False, closed_v=True, meta=meta)

        verts = grid.reshape((nu + 1) * n_ring, 3)
        faces = []
        for i in range(nu):
            for k in range(n_ring):
                k1 = (k + 1) % n_ring
                a = i * n_ring + k
                b = i * n_ring + k1
                c = (i + 1) * n_ring + k1
                d = (i + 1) * n_ring + k
                faces.append([a, b, c])
                faces.append([a, c, d])
        for end_idx, nbr_idx in ((0, 1), (nu, nu - 1)):
            ring = grid[end_idx]
            r_area, r_perim = _ring_area_and_perim(ring)
            if r_area <= 1e-12 * max(r_perim * r_perim, 1.0):
                continue
            outward = ring.mean(axis=0) - grid[nbr_idx].mean(axis=0)
            base = end_idx * n_ring
            for a, b, c in _cap_tris(ring, outward):
                faces.append([base + a, base + b, base + c])

        mesh = Mesh(verts, np.asarray(faces, dtype=np.int64), meta)
        mesh = weld(mesh, 1e-9)
        mesh = oriented(mesh)
        return mesh

    # Open canopy mode (front.top + top.left/right -> 3D Gordon surface).
    z_base = float(min(z_top[0], z_top[-1]))
    spine_left = np.column_stack([xs, y_lo, np.full_like(xs, z_base)])
    spine_top = np.column_stack([xs, y_mid, z_top])
    spine_right = np.column_stack([xs, y_hi, np.full_like(xs, z_base)])
    u_c = [spine_left, spine_top, spine_right]

    # Build smooth elliptical cross-arches at stations along x.
    n_v_curves = max(3, min(7, nu + 1))
    station_ids = np.linspace(0, nu, n_v_curves).round().astype(int)
    # Include the exact apex in the source curves even on an odd output grid.
    ang = np.linspace(math.pi, 0.0, nv + (nv % 2) + 1)
    v_c = []
    for si in station_ids:
        xi = xs[si]
        ym = y_mid[si]
        hy = half_y[si]
        hz = z_top[si] - z_base
        v_c.append(np.column_stack([
            np.full_like(ang, xi),
            ym + hy * np.cos(ang),
            z_base + hz * np.sin(ang),
        ]))

    surf = gordon(u_c, v_c, u_samples=nu, v_samples=nv,
                  interpolation="cubic", return_quad=return_quad)
    surf.meta["curve_network"] = {"mode": "blueprint_canopy", "n_stations": int(nu + 1)}
    if t_val > 0.0:
        if return_quad:
            return _thicken_quad_grid(surf, t_val)
        return thicken(surf, t_val)
    return surf


_MITER_LIMIT = 4.0


def _offset_layers(verts, faces, thickness, offset):
    """Fit a unit plane offset to each one-ring using an area-weighted quadric."""
    a, b, c = (verts[col] for col in faces.T)
    ab, ac = b - a, c - a
    scale = max(np.max(np.abs(ab)), np.max(np.abs(ac)))
    if not math.isfinite(scale) or scale <= 0:
        raise AttaError("bad_arg", "surface has no finite area", path="surface",
                        fix="provide non-degenerate triangles")
    area_normal = np.cross(ab / scale, ac / scale)
    area = np.linalg.norm(area_normal, axis=1, keepdims=True)
    unit = np.divide(area_normal, area, out=np.zeros_like(area_normal), where=area > 0)
    quadric = area_normal[:, :, None] * unit[:, None, :]
    lhs = np.zeros((len(verts), 3, 3))
    rhs = np.zeros_like(verts)
    for col in faces.T:
        np.add.at(lhs, col, quadric)
        np.add.at(rhs, col, area_normal)
    used = np.unique(faces)
    if np.any(np.linalg.norm(rhs[used], axis=1) <= np.finfo(float).tiny):
        raise AttaError("bad_arg", "surface normals cancel or are degenerate",
                        path="surface", fix="orient the patch consistently and remove degenerate faces")

    # Minimum-norm solution to n_f . d = 1. A plane has rank one and a
    # fold has rank two. Drop unresolved tangent directions on smooth patches.
    eig, basis = np.linalg.eigh(lhs)
    projected = np.einsum("nij,ni->nj", basis, rhs)
    coeff = np.divide(projected, eig, out=np.zeros_like(eig), where=eig > 1e-10 * eig[:, -1:])
    direction = np.einsum("nij,nj->ni", basis, coeff)
    # Near a fold-back, forming N.T @ N can lose the small singular
    # direction. Refit only those one-rings from the unsquared normals.
    unstable = np.zeros(len(verts), dtype=bool)
    for col in faces.T:
        unstable[col[np.einsum("ij,ij->i", direction[col], unit) <= 0]] = True
    if unstable.any():
        rows, corners = np.nonzero(unstable[faces])
        ids = faces[rows, corners]
        order = ids.argsort()
        junctions, starts = np.unique(ids[order], return_index=True)
        for vid, ring in zip(junctions, np.split(rows[order], starts[1:])):
            weights = np.sqrt(area[ring])
            direction[vid] = np.linalg.lstsq(unit[ring] * weights, weights[:, 0], rcond=None)[0]
    length = np.linalg.norm(direction, axis=1, keepdims=True)
    direction /= np.maximum(1.0, length / _MITER_LIMIT)
    top = verts + direction * (0.5 * thickness * (1 + offset))
    bot = verts - direction * (0.5 * thickness * (1 - offset))
    # Compare the actual displacement vector to the intended miter, whose
    # length exceeds the wall thickness wherever adjacent normals differ.
    residual = (top[used] - bot[used]) / thickness - direction[used]
    if (not np.isfinite(top).all() or not np.isfinite(bot).all()
            or np.any(np.linalg.norm(residual, axis=1) > 1e-3)):
        raise AttaError("thicken_precision", "thickness cannot be represented at these coordinates",
                        path="thickness", fix="thicken in local coordinates before placement")
    return top, bot


def thicken(surface, thickness, offset=0.0) -> Mesh:
    """Offset an **open** surface along its normals into a closed shell.

    ``offset`` in ``[-1, 1]``: 0 centres the shell, 1 puts all material on the
    +normal side, -1 on the -normal side. Adjacent face planes determine the
    miter displacement, limited to four times the requested layer offset.
    Boundary edges become side walls.
    """
    if not isinstance(surface, Mesh):
        raise AttaError("bad_arg", "surface must be a Mesh", path="surface",
                        fix="pass a Mesh produced by coons/gordon")
    t = float(thickness)
    if not math.isfinite(t) or t <= 0.0:
        raise AttaError("bad_arg", "thickness must be finite and > 0", path="thickness",
                        fix="pass a positive thickness in metres")
    if topology(surface)["closed"]:
        raise AttaError("bad_arg", "thicken needs an open surface", path="surface",
                        fix="use boolean shells for closed solids")
    off = float(offset)
    if not math.isfinite(off) or not -1.0 <= off <= 1.0:
        raise AttaError("bad_arg", "offset must be finite and in [-1, 1]",
                        path="offset", fix="use offset=0 for a centred shell")
    verts = surface.verts
    faces = surface.faces
    if len(faces) == 0:
        raise AttaError("bad_arg", "surface has no faces", path="surface",
                        fix="pass a tessellated surface")
    top, bot = _offset_layers(verts, faces, t, off)
    n = len(verts)
    all_verts = np.vstack([top, bot])
    out_faces = [[int(a), int(b), int(c)] for a, b, c in faces]
    out_faces += [[n + int(c), n + int(b), n + int(a)] for a, b, c in faces]

    count, directed = {}, {}
    for f in faces:
        for a, b in ((int(f[0]), int(f[1])), (int(f[1]), int(f[2])), (int(f[2]), int(f[0]))):
            key = (a, b) if a < b else (b, a)
            count[key] = count.get(key, 0) + 1
            directed.setdefault(key, (a, b))
    boundary = [(a, b) for key, (a, b) in directed.items() if count[key] == 1]
    if not boundary:
        raise AttaError("bad_arg", "surface has no boundary; cannot thicken", path="surface",
                        fix="pass an open patch (coons/gordon)")
    for a, b in boundary:
        out_faces += [[b, a, n + a], [b, n + a, n + b]]
    meta = dict(surface.meta)
    meta.update({"kind": "thicken", "open": False, "thickness": t, "offset": off,
                 "thickening": {"method": "area_weighted_miter", "miter_limit": _MITER_LIMIT,
                                "self_intersection_checked": False}})
    # Top/bottom and side walls already share integer vertex IDs.  Welding is
    # unnecessary and can collapse legitimate small gaps or separate shells.
    mesh = oriented(Mesh(all_verts, np.asarray(out_faces, dtype=np.int64), meta))
    if not topology(mesh)["closed"]:
        raise AttaError("thicken_failed", "thickened shell is not closed", path="surface",
                        fix="reduce thickness or increase sampling of the patch")
    return mesh


def lobes(mesh, count=12, amplitude=0.03, phase_deg=0.0, twist_deg=0.0) -> Mesh:
    """Radial modulation ``r *= 1 + amplitude * cos(k*theta + phase + twist*t)``.

    ``t`` is normalised height along +Z.  ``|amplitude| < 1`` keeps the solid
    from folding through the axis.
    """
    k = int(count)
    amp = float(amplitude)
    if abs(amp) >= 1.0:
        raise AttaError("bad_arg", "amplitude must satisfy |amplitude| < 1", path="amplitude",
                        fix="use amplitude in (-0.5, 0.5)")
    if k <= 0 or abs(amp) <= _EPS:
        return mesh.copy()
    v = mesh.verts.copy()
    z = v[:, 2]
    span = float(z.max() - z.min())
    if span <= _EPS:
        return mesh.copy()
    theta = np.arctan2(v[:, 1], v[:, 0])
    tt = (z - z.min()) / span
    phase = math.radians(float(phase_deg))
    twist = math.radians(float(twist_deg))
    scale = 1.0 + amp * np.cos(k * theta + phase + twist * tt)
    v[:, 0] *= scale
    v[:, 1] *= scale
    return Mesh(v, mesh.faces.copy(), dict(mesh.meta))


def _direction_frame(direction):
    d = np.asarray(direction, dtype=np.float64).reshape(-1)
    ln = np.linalg.norm(d)
    if d.shape != (3,) or ln <= _EPS:
        raise AttaError("bad_arg", "direction must be a non-zero 3-vector", path="direction",
                        fix="use direction=[0,0,1]")
    d = d / ln
    ref = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = ref - d * float(ref @ d)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)
    return d, e1, e2


def extrude(loop_xy, height, direction=(0.0, 0.0, 1.0), caps=True,
            holes_xy=None) -> Mesh:
    """Extrude a closed 2D loop along ``direction``; capped is a closed solid.

    ``holes_xy`` is a list of inner loops in the same 2D frame.  Each hole is
    cut by subtracting a slightly over-long prism, which keeps the cap
    triangulation simple and makes the result a genuine through-hole (genus
    increases by one per hole) without a polygon-with-holes triangulator.
    """
    loop = np.asarray(loop_xy, dtype=np.float64)
    if loop.ndim != 2 or loop.shape[1] != 2 or len(loop) < 3:
        raise AttaError("bad_arg", "loop_xy must be (n>=3,2)", path="loop_xy",
                        fix="pass a closed 2D polygon")
    if not np.isfinite(loop).all():
        raise AttaError("bad_arg", "loop_xy contains NaN or Inf", path="loop_xy",
                        fix="remove non-finite coordinates")
    holes = []
    for i, raw in enumerate(holes_xy or []):
        hole = np.asarray(raw, dtype=np.float64)
        if hole.ndim != 2 or hole.shape[1] != 2 or len(hole) < 3:
            raise AttaError("bad_arg", "holes_xy[%d] must be (n>=3,2)" % i,
                            path="holes_xy",
                            fix="pass a closed 2D polygon for every hole")
        if not np.isfinite(hole).all():
            raise AttaError("bad_arg", "holes_xy[%d] contains NaN or Inf" % i,
                            path="holes_xy", fix="remove non-finite coordinates")
        holes.append(hole)
    if holes and not caps:
        raise AttaError("bad_arg", "holes_xy needs caps=True", path="holes_xy",
                        fix="extruded through-holes are only defined for a capped solid")
    h = float(height)
    if not math.isfinite(h) or h <= 0.0:
        raise AttaError("bad_arg", "height must be finite and > 0", path="height",
                        fix="pass a positive height in metres")
    loop = loop.copy()
    if _signed_area(loop) < 0.0:
        loop = loop[::-1]
    d, e1, e2 = _direction_frame(direction)
    base = loop[:, 0][:, None] * e1 + loop[:, 1][:, None] * e2
    top = base + d * h
    n = len(loop)
    verts = np.vstack([base, top])
    faces = []
    for k in range(n):
        k1 = (k + 1) % n
        faces += [[k, k1, n + k1], [k, n + k1, n + k]]
    if caps:
        tris = _earclip(loop)
        for a, b, c in tris:
            faces.append([c, b, a])
        for a, b, c in tris:
            faces.append([n + a, n + b, n + c])
    mesh = Mesh(verts, np.asarray(faces, dtype=np.int64), {"kind": "extrude"})
    mesh = weld(mesh, 1e-9)
    if caps:
        mesh = oriented(mesh)
    if holes:
        # A hole prism is over-long on both ends so the boolean has a clean
        # through cut and no coplanar cap faces.
        from .boolean import difference
        margin = max(0.02 * h, 1e-4)
        for hole in holes:
            cutter = extrude(hole, h + 2.0 * margin, direction=direction,
                             caps=True)
            cutter = cutter.transform(translate=tuple(-d * margin))
            mesh = difference(mesh, cutter)
            mesh = oriented(mesh)
    return mesh
