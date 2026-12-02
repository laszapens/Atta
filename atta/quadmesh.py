# -*- coding: utf-8 -*-
"""Authoring-layer quad/n-gon control mesh with semi-sharp creases, weights & UVs.

Atta separates the **Evaluation / Ruler Layer** (:class:`~atta.mesh.Mesh`, pure
triangles for exact metrology, ``manifold3d`` booleans, 4-channel perception and
``canonical_hash``) from the **Authoring / Asset Layer** (:class:`QuadMesh`),
which preserves true quads and n-gons, DeRose-Kass-Truong (1998) semi-sharp
edge/vertex crease weights, named per-vertex weight maps, corner UVs and
semantic ``face_tags``.

Units
-----
All coordinates and lengths are in **metres**; all angles are in **degrees**;
``+Z`` is up.

Dependencies
------------
Standard library + ``numpy`` + ``scipy.spatial.cKDTree`` only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np

from .errors import AttaError
from .mesh import Mesh

__all__ = ["QuadMesh"]

_EPS = 1e-12
_MAX_CREASE = 10.0


# ---------------------------------------------------------------- helpers

def _newell_normal(pts: np.ndarray) -> np.ndarray:
    """Compute a unit polygon normal via Newell's method (returns zero if degenerate)."""
    nxt = np.roll(pts, -1, axis=0)
    n = np.array([
        np.sum((pts[:, 1] - nxt[:, 1]) * (pts[:, 2] + nxt[:, 2])),
        np.sum((pts[:, 2] - nxt[:, 2]) * (pts[:, 0] + nxt[:, 0])),
        np.sum((pts[:, 0] - nxt[:, 0]) * (pts[:, 1] + nxt[:, 1])),
    ], dtype=np.float64)
    ln = float(np.linalg.norm(n))
    if ln <= 1e-30:
        return np.zeros(3, dtype=np.float64)
    return n / ln


def _earclip_ngon(pts: np.ndarray, face: tuple[int, ...]) -> list[tuple[int, int, int]]:
    """Deterministic ear-clipping triangulation of a 3D n-gon (n >= 4), with fan fallback."""
    n = len(face)
    if n == 3:
        return [(face[0], face[1], face[2])]
    normal = _newell_normal(pts)
    if float(np.linalg.norm(normal)) <= 0.5:
        # Degenerate polygon: deterministic fan fallback.
        return [(face[0], face[i], face[i + 1]) for i in range(1, n - 1)]

    ref = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = ref - normal * float(ref @ normal)
    e1 /= float(np.linalg.norm(e1))
    e2 = np.cross(normal, e1)
    p2 = np.column_stack([pts @ e1, pts @ e2])

    signed_area = 0.5 * float(np.sum(p2[:, 0] * np.roll(p2[:, 1], -1)
                                     - p2[:, 1] * np.roll(p2[:, 0], -1)))
    scale = max(float(np.linalg.norm(p2.max(axis=0) - p2.min(axis=0))), 1e-12)
    eps = 1e-12 * scale * scale
    if abs(signed_area) <= 1e-14 * scale * scale:
        return [(face[0], face[i], face[i + 1]) for i in range(1, n - 1)]

    # Keep track of whether we flipped winding for 2D CCW ear clipping.
    flipped = signed_area < 0.0
    idx = list(range(n))[::-1] if flipped else list(range(n))

    def cross2(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def in_tri(p, a, b, c):
        d1 = cross2(a, b, p)
        d2 = cross2(b, c, p)
        d3 = cross2(c, a, p)
        return ((d1 >= -eps and d2 >= -eps and d3 >= -eps)
                or (d1 <= eps and d2 <= eps and d3 <= eps))

    tris: list[tuple[int, int, int]] = []
    guard = 0
    while len(idx) > 3:
        guard += 1
        if guard > 4 * n * n:
            break
        found = False
        for pos in range(len(idx)):
            ia = idx[pos - 1]
            ib = idx[pos]
            ic = idx[(pos + 1) % len(idx)]
            if cross2(p2[ia], p2[ib], p2[ic]) <= eps:
                continue
            if any(in_tri(p2[j], p2[ia], p2[ib], p2[ic])
                   for j in idx if j not in (ia, ib, ic)):
                continue
            tris.append((face[ia], face[ic], face[ib]) if flipped else (face[ia], face[ib], face[ic]))
            del idx[pos]
            found = True
            break
        if not found:
            break

    if len(idx) == 3:
        ia, ib, ic = idx
        tris.append((face[ia], face[ic], face[ib]) if flipped else (face[ia], face[ib], face[ic]))
        return tris

    # Fallback fan if self-intersecting/collinear prevented complete ear-clipping.
    return [(face[0], face[i], face[i + 1]) for i in range(1, n - 1)]


def _triangulate_quad(verts: np.ndarray, f: tuple[int, int, int, int]) -> list[tuple[int, int, int]]:
    """Deterministic shortest-diagonal / convexity-preserving triangulation of a quad."""
    i0, i1, i2, i3 = f
    p0, p1, p2, p3 = verts[i0], verts[i1], verts[i2], verts[i3]
    normal = _newell_normal(np.stack([p0, p1, p2, p3], axis=0))

    # Split A: diagonal (0, 2) -> (0, 1, 2), (0, 2, 3)
    # Split B: diagonal (1, 3) -> (0, 1, 3), (1, 2, 3)
    c_a0 = np.cross(p1 - p0, p2 - p0)
    c_a1 = np.cross(p2 - p0, p3 - p0)
    c_b0 = np.cross(p1 - p0, p3 - p0)
    c_b1 = np.cross(p2 - p1, p3 - p1)

    if float(np.linalg.norm(normal)) > 0.5:
        valid_a = (float(c_a0 @ normal) >= -1e-18) and (float(c_a1 @ normal) >= -1e-18)
        valid_b = (float(c_b0 @ normal) >= -1e-18) and (float(c_b1 @ normal) >= -1e-18)
    else:
        valid_a = valid_b = True

    if valid_a and not valid_b:
        return [(i0, i1, i2), (i0, i2, i3)]
    if valid_b and not valid_a:
        return [(i0, i1, i3), (i1, i2, i3)]

    d02 = float(np.linalg.norm(p2 - p0))
    d13 = float(np.linalg.norm(p3 - p1))
    # Tie-breaker favors diagonal (0, 2) for squares/rectangles to stay 100% deterministic.
    if d02 <= d13 + 1e-12 * max(d02, d13, 1.0):
        return [(i0, i1, i2), (i0, i2, i3)]
    return [(i0, i1, i3), (i1, i2, i3)]


def _normalize_crease_weight(w: float, path: str) -> float:
    if isinstance(w, (bool, np.bool_)):
        raise AttaError("bad_arg", "crease weight must be numeric", path=path,
                        fix="pass a float weight in [0.0, 10.0]")
    val = float(w)
    if not math.isfinite(val):
        raise AttaError("bad_arg", "crease weight must be finite", path=path,
                        fix="pass a finite weight in [0.0, 10.0]")
    return float(np.clip(val, 0.0, _MAX_CREASE))


# ---------------------------------------------------------------- QuadMesh

@dataclass
class QuadMesh:
    """Authoring-layer polygon mesh preserving quads, creases, weights and UVs.

    Parameters
    ----------
    verts:
        ``(N, 3)`` float64 vertex coordinates in **metres** (``+Z`` up).
    faces:
        Sequence of polygon vertex-index tuples (each length >= 3; typically quads).
    creases:
        Undirected edge crease weights mapping ``(min(u, v), max(u, v))`` to
        a float weight clipped to ``[0.0, 10.0]``.
    vertex_creases:
        Per-vertex corner sharpness weights mapping ``vid`` to ``[0.0, 10.0]``.
    weights:
        Named per-vertex scalar maps (e.g. ``"freeze_ports"``, ``"sculpt_mask"``),
        each a ``(N,)`` float64 array clipped to ``[0.0, 1.0]``.
    uvs:
        Optional ``(K, 2)`` float64 UV texture coordinates.
    uv_faces:
        Optional list of UV-index tuples parallel to ``faces`` (each matching
        the corner count of its corresponding face). If omitted when
        ``len(uvs) == len(verts)``, defaults to ``list(faces)``.
    face_tags:
        Optional list of semantic string tags parallel to ``faces``.
    meta:
        Free-form metadata dictionary.
    """

    verts: np.ndarray
    faces: list[tuple[int, ...]]
    creases: dict[tuple[int, int], float] = field(default_factory=dict)
    vertex_creases: dict[int, float] = field(default_factory=dict)
    weights: dict[str, np.ndarray] = field(default_factory=dict)
    uvs: np.ndarray | None = None
    uv_faces: list[tuple[int, ...]] | None = None
    face_tags: list[str] | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.verts = np.ascontiguousarray(self.verts, dtype=np.float64)
        if self.verts.ndim != 2 or self.verts.shape[1] != 3:
            raise AttaError("bad_arg", "verts must have shape (N, 3), got %r" % (self.verts.shape,),
                            path="verts", fix="pass an (N, 3) array of vertex coordinates in metres")
        if len(self.verts) > 0 and not np.isfinite(self.verts).all():
            raise AttaError("bad_arg", "verts contains NaN or Inf", path="verts",
                            fix="remove non-finite vertex coordinates")
        n_v = len(self.verts)

        # Normalize and validate faces
        norm_faces: list[tuple[int, ...]] = []
        for fi, raw_f in enumerate(self.faces):
            f = tuple(int(v) for v in raw_f)
            if len(f) < 3:
                raise AttaError("bad_arg", "face %d has fewer than 3 vertices (%d)" % (fi, len(f)),
                                path="faces[%d]" % fi, fix="provide polygons with >= 3 vertices")
            for v in f:
                if v < 0 or v >= n_v:
                    raise AttaError("bad_arg", "face %d vertex index %d out of range [0, %d)"
                                    % (fi, v, n_v), path="faces[%d]" % fi,
                                    fix="ensure all face vertex indices are valid")
            norm_faces.append(f)
        self.faces = norm_faces
        n_f = len(self.faces)

        # Normalize edge creases -> sorted (min(a,b), max(a,b)) in [0.0, 10.0]
        norm_creases: dict[tuple[int, int], float] = {}
        if self.creases:
            for key, raw_w in self.creases.items():
                if not isinstance(key, (tuple, list)) or len(key) != 2:
                    raise AttaError("bad_arg", "crease edge key must be a (u, v) pair",
                                    path="creases", fix="use (u, v) vertex index pairs")
                a, b = int(key[0]), int(key[1])
                if a == b:
                    continue
                if a < 0 or a >= n_v or b < 0 or b >= n_v:
                    raise AttaError("bad_arg", "crease edge (%d, %d) out of range [0, %d)"
                                    % (a, b, n_v), path="creases",
                                    fix="use valid vertex indices in creases")
                ek = (a, b) if a < b else (b, a)
                w = _normalize_crease_weight(raw_w, "creases")
                prev = norm_creases.get(ek)
                norm_creases[ek] = max(prev, w) if prev is not None else w
        self.creases = norm_creases

        # Normalize vertex creases -> vid in [0, N), weight in [0.0, 10.0]
        norm_vc: dict[int, float] = {}
        if self.vertex_creases:
            for raw_v, raw_w in self.vertex_creases.items():
                v = int(raw_v)
                if v < 0 or v >= n_v:
                    raise AttaError("bad_arg", "vertex_creases index %d out of range [0, %d)"
                                    % (v, n_v), path="vertex_creases",
                                    fix="use valid vertex indices in vertex_creases")
                w = _normalize_crease_weight(raw_w, "vertex_creases")
                prev = norm_vc.get(v)
                norm_vc[v] = max(prev, w) if prev is not None else w
        self.vertex_creases = norm_vc

        # Normalize named weight groups -> (N,) float64 in [0.0, 1.0]
        norm_weights: dict[str, np.ndarray] = {}
        if self.weights:
            for name, raw_arr in self.weights.items():
                arr = np.ascontiguousarray(raw_arr, dtype=np.float64).reshape(-1)
                if len(arr) != n_v:
                    raise AttaError("bad_arg", "weight group %r has length %d, expected %d"
                                    % (name, len(arr), n_v), path="weights.%s" % name,
                                    fix="provide one scalar weight per vertex")
                if n_v > 0 and not np.isfinite(arr).all():
                    raise AttaError("bad_arg", "weight group %r contains NaN or Inf" % name,
                                    path="weights.%s" % name, fix="use finite weights in [0, 1]")
                norm_weights[str(name)] = np.clip(arr, 0.0, 1.0)
        self.weights = norm_weights

        # Normalize UVs & UV faces
        if self.uvs is not None:
            uv_arr = np.ascontiguousarray(self.uvs, dtype=np.float64)
            if uv_arr.ndim != 2 or uv_arr.shape[1] != 2:
                raise AttaError("bad_arg", "uvs must have shape (K, 2), got %r" % (uv_arr.shape,),
                                path="uvs", fix="pass a (K, 2) float64 UV array")
            if len(uv_arr) > 0 and not np.isfinite(uv_arr).all():
                raise AttaError("bad_arg", "uvs contains NaN or Inf", path="uvs",
                                fix="remove non-finite UV coordinates")
            self.uvs = uv_arr
            n_uv = len(uv_arr)
            if self.uv_faces is None:
                if n_uv == n_v:
                    self.uv_faces = [tuple(f) for f in self.faces]
                elif n_f == 0:
                    self.uv_faces = []
                else:
                    raise AttaError("bad_arg",
                                    "uv_faces must be supplied when len(uvs) (%d) != len(verts) (%d)"
                                    % (n_uv, n_v), path="uv_faces",
                                    fix="supply uv_faces parallel to faces or 1-to-1 per-vertex uvs")
            else:
                if len(self.uv_faces) != n_f:
                    raise AttaError("bad_arg", "uv_faces length (%d) must match faces (%d)"
                                    % (len(self.uv_faces), n_f), path="uv_faces",
                                    fix="provide one UV tuple per face")
                norm_uvf: list[tuple[int, ...]] = []
                for fi, (f, raw_uf) in enumerate(zip(self.faces, self.uv_faces)):
                    uf = tuple(int(i) for i in raw_uf)
                    if len(uf) != len(f):
                        raise AttaError("bad_arg",
                                        "uv_faces[%d] length (%d) != faces[%d] length (%d)"
                                        % (fi, len(uf), fi, len(f)),
                                        path="uv_faces[%d]" % fi,
                                        fix="match each UV face corner count to its polygon face")
                    for ui in uf:
                        if ui < 0 or ui >= n_uv:
                            raise AttaError("bad_arg",
                                            "uv_faces[%d] index %d out of range [0, %d)"
                                            % (fi, ui, n_uv), path="uv_faces[%d]" % fi,
                                            fix="use valid UV indices")
                    norm_uvf.append(uf)
                self.uv_faces = norm_uvf
        elif self.uv_faces is not None:
            raise AttaError("bad_arg", "uv_faces supplied without uvs", path="uvs",
                            fix="provide a (K, 2) uvs array alongside uv_faces")

        # Normalize face_tags
        if self.face_tags is not None:
            if len(self.face_tags) != n_f:
                raise AttaError("bad_arg", "face_tags length (%d) must match faces (%d)"
                                % (len(self.face_tags), n_f), path="face_tags",
                                fix="provide one string tag per face")
            self.face_tags = [str(t) for t in self.face_tags]

        if not isinstance(self.meta, dict):
            self.meta = {}

    def copy(self) -> "QuadMesh":
        """Deep copy of vertices, topology, creases, weights, UVs and tags."""
        return QuadMesh(
            verts=self.verts.copy(),
            faces=list(self.faces),
            creases=dict(self.creases),
            vertex_creases=dict(self.vertex_creases),
            weights={k: v.copy() for k, v in self.weights.items()},
            uvs=None if self.uvs is None else self.uvs.copy(),
            uv_faces=None if self.uv_faces is None else list(self.uv_faces),
            face_tags=None if self.face_tags is None else list(self.face_tags),
            meta=dict(self.meta),
        )

    # ------------------------------------------------------------ constructors

    @classmethod
    def box_cage(cls, size, center=(0.0, 0.0, 0.0), creases=None) -> "QuadMesh":
        """Create an outward-oriented 6-quad control cage for an axis-aligned box.

        Parameters
        ----------
        size:
            Box dimensions ``(sx, sy, sz)`` (or scalar) in **metres**.
        center:
            Center coordinates ``(cx, cy, cz)`` in **metres**.
        creases:
            Optional creases: ``None``, a scalar float applied to all 12 box edges,
            a ``dict[(u, v), weight]``, or an iterable of ``(u, v)`` / ``(u, v, w)``
            edge descriptors.
        """
        if np.isscalar(size):
            sx = sy = sz = float(size)
        else:
            s_arr = np.asarray(size, dtype=np.float64).reshape(-1)
            if len(s_arr) != 3:
                raise AttaError("bad_arg", "size must be a scalar or 3-vector (sx, sy, sz)",
                                path="size", fix="pass [sx, sy, sz] in metres")
            sx, sy, sz = float(s_arr[0]), float(s_arr[1]), float(s_arr[2])
        if not (math.isfinite(sx) and math.isfinite(sy) and math.isfinite(sz)) or min(sx, sy, sz) <= 0.0:
            raise AttaError("bad_arg", "box_cage size components must be finite and > 0",
                            path="size", fix="pass positive dimensions in metres")
        c = np.asarray(center, dtype=np.float64).reshape(-1)
        if len(c) != 3 or not np.isfinite(c).all():
            raise AttaError("bad_arg", "center must be a finite 3-vector", path="center",
                            fix="pass (cx, cy, cz) in metres")

        hx, hy, hz = 0.5 * sx, 0.5 * sy, 0.5 * sz
        verts = np.array([
            [-hx, -hy, -hz],  # 0
            [+hx, -hy, -hz],  # 1
            [+hx, +hy, -hz],  # 2
            [-hx, +hy, -hz],  # 3
            [-hx, -hy, +hz],  # 4
            [+hx, -hy, +hz],  # 5
            [+hx, +hy, +hz],  # 6
            [-hx, +hy, +hz],  # 7
        ], dtype=np.float64) + c[None, :]

        # Consistently outward-oriented (CCW from outside) quads.
        faces = [
            (0, 3, 2, 1),  # bottom (-Z)
            (4, 5, 6, 7),  # top    (+Z)
            (0, 1, 5, 4),  # front  (-Y)
            (2, 3, 7, 6),  # back   (+Y)
            (3, 0, 4, 7),  # left   (-X)
            (1, 2, 6, 5),  # right  (+X)
        ]
        face_tags = ["bottom", "top", "front", "back", "left", "right"]

        all_box_edges = [
            (0, 1), (1, 2), (2, 3), (0, 3),
            (4, 5), (5, 6), (6, 7), (4, 7),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]
        crease_dict: dict[tuple[int, int], float] = {}
        if creases is not None:
            if isinstance(creases, (bool, np.bool_)):
                raise AttaError("bad_arg", "creases cannot be boolean", path="creases",
                                fix="pass None, a float weight, a dict, or an edge list")
            elif isinstance(creases, (int, float, np.integer, np.floating)):
                w = _normalize_crease_weight(float(creases), "creases")
                crease_dict = {e: w for e in all_box_edges}
            elif isinstance(creases, Mapping):
                crease_dict = dict(creases)
            else:
                for item in creases:
                    t = tuple(item)
                    if len(t) == 2:
                        crease_dict[(int(t[0]), int(t[1]))] = _MAX_CREASE
                    elif len(t) == 3:
                        crease_dict[(int(t[0]), int(t[1]))] = float(t[2])
                    else:
                        raise AttaError("bad_arg", "crease entry must be (u, v) or (u, v, w)",
                                        path="creases", fix="pass pairs (u, v) or triples (u, v, w)")

        return cls(
            verts=verts,
            faces=faces,
            creases=crease_dict,
            face_tags=face_tags,
            meta={"kind": "box_cage", "size": [sx, sy, sz], "center": c.tolist()},
        )

    @classmethod
    def from_grid(cls, grid_pts, closed_u: bool = False, closed_v: bool = False,
                  uvs=None, *, flip: bool = False, face_tag: str | None = None,
                  meta: dict | None = None) -> "QuadMesh":
        """Build a pure-quad ``QuadMesh`` from an ``(nu, nv, 3)`` structured grid.

        Automatically generates seam-safe ``[0, 1] x [0, 1]`` UVs when ``uvs`` is
        omitted, so closed cylindrical/toroidal grids never smear UVs across the
        closing seam.
        """
        g = np.asarray(grid_pts, dtype=np.float64)
        if g.ndim != 3 or g.shape[2] != 3:
            raise AttaError("bad_arg", "grid_pts must have shape (nu, nv, 3), got %r" % (g.shape,),
                            path="grid_pts", fix="pass a 3D grid array of shape (nu, nv, 3) in metres")
        if not np.isfinite(g).all():
            raise AttaError("bad_arg", "grid_pts contains NaN or Inf", path="grid_pts",
                            fix="remove non-finite grid coordinates")

        nu_in, nv_in, _ = g.shape
        if closed_u and nu_in >= 3 and np.allclose(g[0], g[-1], atol=1e-12):
            g = g[:-1]
        if closed_v and nv_in >= 3 and np.allclose(g[:, 0], g[:, -1], atol=1e-12):
            g = g[:, :-1]

        nu, nv, _ = g.shape
        min_u = 3 if closed_u else 2
        min_v = 3 if closed_v else 2
        if nu < min_u or nv < min_v:
            raise AttaError("bad_arg",
                            "grid_pts shape (%d, %d) too small for closed_u=%s, closed_v=%s"
                            % (nu, nv, closed_u, closed_v),
                            path="grid_pts", fix="provide at least %dx%d grid points" % (min_u, min_v))

        nu_q = nu if closed_u else nu - 1
        nv_q = nv if closed_v else nv - 1
        verts = g.reshape(nu * nv, 3).copy()

        # Vectorized quad construction
        ii = np.arange(nu_q, dtype=np.int64)[:, None]
        jj = np.arange(nv_q, dtype=np.int64)[None, :]
        i1 = (ii + 1) % nu
        j1 = (jj + 1) % nv
        a = (ii * nv + jj).ravel()
        b = (i1 * nv + jj).ravel()
        c = (i1 * nv + j1).ravel()
        d = (ii * nv + j1).ravel()
        if flip:
            faces = list(zip(d.tolist(), c.tolist(), b.tolist(), a.tolist()))
        else:
            faces = list(zip(a.tolist(), b.tolist(), c.tolist(), d.tolist()))

        # UVs & uv_faces
        uv_arr: np.ndarray | None
        uv_faces: list[tuple[int, ...]] | None
        if uvs is None:
            uu_1d = np.linspace(0.0, 1.0, nu_q + 1, dtype=np.float64)
            vv_1d = np.linspace(0.0, 1.0, nv_q + 1, dtype=np.float64)
            uu, vv = np.meshgrid(uu_1d, vv_1d, indexing="ij")
            uv_arr = np.column_stack([uu.ravel(), vv.ravel()])
            stride = nv_q + 1
            ua = (ii * stride + jj).ravel()
            ub = ((ii + 1) * stride + jj).ravel()
            uc = ((ii + 1) * stride + (jj + 1)).ravel()
            ud = (ii * stride + (jj + 1)).ravel()
            if flip:
                uv_faces = list(zip(ud.tolist(), uc.tolist(), ub.tolist(), ua.tolist()))
            else:
                uv_faces = list(zip(ua.tolist(), ub.tolist(), uc.tolist(), ud.tolist()))
        else:
            raw_uv = np.asarray(uvs, dtype=np.float64)
            if raw_uv.ndim == 3 and raw_uv.shape == (nu_q + 1, nv_q + 1, 2):
                uv_arr = raw_uv.reshape(-1, 2).copy()
                stride = nv_q + 1
                ua = (ii * stride + jj).ravel()
                ub = ((ii + 1) * stride + jj).ravel()
                uc = ((ii + 1) * stride + (jj + 1)).ravel()
                ud = (ii * stride + (jj + 1)).ravel()
                if flip:
                    uv_faces = list(zip(ud.tolist(), uc.tolist(), ub.tolist(), ua.tolist()))
                else:
                    uv_faces = list(zip(ua.tolist(), ub.tolist(), uc.tolist(), ud.tolist()))
            elif raw_uv.ndim == 3 and raw_uv.shape == (nu, nv, 2):
                uv_arr = raw_uv.reshape(-1, 2).copy()
                uv_faces = list(faces)
            elif raw_uv.ndim == 2 and raw_uv.shape == (nu * nv, 2):
                uv_arr = raw_uv.copy()
                uv_faces = list(faces)
            else:
                raise AttaError("bad_arg", "uvs shape %r incompatible with grid (%d, %d)"
                                % (raw_uv.shape, nu, nv), path="uvs",
                                fix="pass uvs of shape (nu, nv, 2), (nu_q+1, nv_q+1, 2), or (N, 2)")

        tags = [str(face_tag)] * len(faces) if face_tag is not None else None
        out_meta = dict(meta or {})
        out_meta.setdefault("grid_shape", [int(nu), int(nv)])
        out_meta.setdefault("closed_u", bool(closed_u))
        out_meta.setdefault("closed_v", bool(closed_v))
        return cls(
            verts=verts,
            faces=faces,
            uvs=uv_arr,
            uv_faces=uv_faces,
            face_tags=tags,
            meta=out_meta,
        )

    @classmethod
    def from_tri_mesh(cls, mesh: Mesh, *, crease_angle_deg: float | None = 35.0,
                      pair_quads: bool = True, max_quad_angle_deg: float = 25.0,
                      default_crease_weight: float = 10.0) -> "QuadMesh":
        """Convert a triangle :class:`~atta.mesh.Mesh` into a :class:`QuadMesh`.

        Performs greedy best-dihedral-match triangle-to-quad pairing (preferring
        coplanar, orthogonal, strictly convex quads) and automatically extracts
        sharp dihedral edges (``>= crease_angle_deg``) into ``creases``.

        Parameters
        ----------
        mesh:
            Input triangle ``Mesh`` (metres).
        crease_angle_deg:
            Interior dihedral angle threshold in **degrees** above which an edge
            is tagged as a sharp crease. Pass ``None`` to skip automatic crease
            extraction.
        pair_quads:
            If ``True``, greedily pair triangles into convex planar/near-planar quads.
        max_quad_angle_deg:
            Maximum dihedral angle in **degrees** allowed across a paired quad diagonal.
        default_crease_weight:
            Crease weight assigned to extracted sharp edges (clipped to ``[0, 10]``).
        """
        if not isinstance(mesh, Mesh):
            raise AttaError("bad_arg", "mesh must be a Mesh", path="mesh",
                            fix="pass an atta.mesh.Mesh instance")
        if crease_angle_deg is not None:
            ca = float(crease_angle_deg)
            if not math.isfinite(ca) or ca < 0.0 or ca > 180.0:
                raise AttaError("bad_arg", "crease_angle_deg must be in [0, 180]",
                                path="crease_angle_deg", fix="use e.g. crease_angle_deg=35.0")
        else:
            ca = None
        mqa = float(max_quad_angle_deg)
        if not math.isfinite(mqa) or mqa < 0.0 or mqa > 180.0:
            raise AttaError("bad_arg", "max_quad_angle_deg must be in [0, 180]",
                            path="max_quad_angle_deg", fix="use e.g. max_quad_angle_deg=25.0")
        cw = _normalize_crease_weight(default_crease_weight, "default_crease_weight")

        verts = np.asarray(mesh.verts, dtype=np.float64)
        tris = np.asarray(mesh.faces, dtype=np.int64)
        n_t = len(tris)
        if n_t == 0:
            return cls(verts=verts.copy(), faces=[], meta=dict(mesh.meta))

        # Per-triangle unit normals
        v0 = verts[tris[:, 0]]
        v1 = verts[tris[:, 1]]
        v2 = verts[tris[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        ln = np.linalg.norm(cross, axis=1, keepdims=True)
        valid_tri = (ln[:, 0] > 1e-30)
        fn = np.divide(cross, ln, out=np.zeros_like(cross), where=ln > 1e-30)

        # Build undirected edge -> incident (tri_idx, directed_a, directed_b, opposite_v)
        edge_inc: dict[tuple[int, int], list[tuple[int, int, int, int]]] = {}
        for ti in range(n_t):
            a, b, c = int(tris[ti, 0]), int(tris[ti, 1]), int(tris[ti, 2])
            for u, v, opp in ((a, b, c), (b, c, a), (c, a, b)):
                key = (u, v) if u < v else (v, u)
                edge_inc.setdefault(key, []).append((ti, u, v, opp))

        faces: list[tuple[int, ...]] = []
        if pair_quads:
            # Never pair across an edge sharper than either max_quad_angle_deg or crease_angle_deg.
            pair_limit_deg = min(mqa, ca) if ca is not None else mqa
            candidates: list[tuple[float, int, int, tuple[int, int, int, int]]] = []
            half_pi = 0.5 * math.pi
            min_ang = math.radians(5.0)
            max_ang = math.radians(175.0)

            for key, inc in edge_inc.items():
                if len(inc) != 2:
                    continue
                (t0, u0, v0_e, o0), (t1, u1, v1_e, o1) = inc
                if t0 == t1 or o0 == o1:
                    continue
                # Never form a quad whose alternate diagonal already exists in the mesh
                # (re-triangulating across that diagonal would create a non-manifold edge).
                opp_key = (o0, o1) if o0 < o1 else (o1, o0)
                if opp_key in edge_inc:
                    continue
                if not (valid_tri[t0] and valid_tri[t1]):
                    continue
                # Must have opposite half-edge directions for consistent manifold orientation.
                if not (u0 == v1_e and v0_e == u1):
                    continue

                dot_n = float(np.clip(fn[t0] @ fn[t1], -1.0, 1.0))
                dihedral_deg = math.degrees(math.acos(dot_n))
                if dihedral_deg > pair_limit_deg + 1e-9:
                    continue

                # t0 has cyclic order (o0, u0, v0_e); t1 has cyclic order (o1, v0_e, u0).
                # Removing shared diagonal (u0, v0_e) yields quad (o0, u0, o1, v0_e).
                q_idx = (o0, u0, o1, v0_e)
                qp = verts[list(q_idx)]  # (4, 3)

                qn = fn[t0] + fn[t1]
                qnl = float(np.linalg.norm(qn))
                if qnl <= 1e-12:
                    continue
                qn /= qnl

                # Strict convexity + corner angle orthogonality
                edges_vec = np.roll(qp, -1, axis=0) - qp  # e_k = p_{k+1} - p_k
                e_lens = np.linalg.norm(edges_vec, axis=1)
                if np.any(e_lens <= 1e-15):
                    continue
                e_unit = edges_vec / e_lens[:, None]

                convex = True
                ortho_err = 0.0
                for k in range(4):
                    e_in = e_unit[(k - 1) % 4]   # p_k - p_{k-1}
                    e_out = e_unit[k]            # p_{k+1} - p_k
                    if float(np.cross(e_in, e_out) @ qn) <= 1e-6:
                        convex = False
                        break
                    # Interior angle between (-e_in) and e_out
                    ang = math.acos(float(np.clip(-(e_in @ e_out), -1.0, 1.0)))
                    if ang < min_ang or ang > max_ang:
                        convex = False
                        break
                    ortho_err += abs(ang - half_pi)
                if not convex:
                    continue

                d02 = float(np.linalg.norm(qp[2] - qp[0]))
                d13 = float(np.linalg.norm(qp[3] - qp[1]))
                diag_max = max(d02, d13, 1e-15)
                diag_asym = abs(d02 - d13) / diag_max
                edge_aspect = 1.0 - float(e_lens.min()) / float(e_lens.max())
                dihedral_term = dihedral_deg / max(pair_limit_deg, 1.0)
                ortho_term = (ortho_err * 0.25) / half_pi

                cost = (2.0 * dihedral_term
                        + 3.0 * ortho_term
                        + 1.0 * diag_asym
                        + 0.1 * edge_aspect)
                candidates.append((round(cost, 12), min(t0, t1), max(t0, t1), q_idx))

            candidates.sort(key=lambda item: (item[0], item[1], item[2]))
            used = np.zeros(n_t, dtype=bool)
            for _, t0, t1, q_idx in candidates:
                if used[t0] or used[t1]:
                    continue
                used[t0] = True
                used[t1] = True
                faces.append(q_idx)
            for ti in range(n_t):
                if not used[ti]:
                    faces.append((int(tris[ti, 0]), int(tris[ti, 1]), int(tris[ti, 2])))
        else:
            faces = [(int(t[0]), int(t[1]), int(t[2])) for t in tris]

        meta = {k: v for k, v in mesh.meta.items() if k != "_quadmesh"}
        qmesh = cls(verts=verts.copy(), faces=faces, meta=meta)

        if ca is not None and cw > 0.0:
            sharp_edges = qmesh.extract_sharp_edges(ca)
            qmesh.creases = {e: cw for e in sharp_edges}

        return qmesh

    # ------------------------------------------------------------ topology & queries

    def extract_sharp_edges(self, angle_deg: float = 35.0) -> list[tuple[int, int]]:
        """Return sorted interior edges whose adjacent face normals differ by ``>= angle_deg``."""
        ang = float(angle_deg)
        if not math.isfinite(ang) or ang < 0.0 or ang > 180.0:
            raise AttaError("bad_arg", "angle_deg must be in [0, 180]", path="angle_deg",
                            fix="pass angle_deg in [0, 180], e.g. 35.0")
        if not self.faces:
            return []

        n_f = len(self.faces)
        normals = np.empty((n_f, 3), dtype=np.float64)
        for fi, f in enumerate(self.faces):
            normals[fi] = _newell_normal(self.verts[list(f)])

        edge_faces: dict[tuple[int, int], list[int]] = {}
        for fi, f in enumerate(self.faces):
            k = len(f)
            for c in range(k):
                a, b = f[c], f[(c + 1) % k]
                key = (a, b) if a < b else (b, a)
                edge_faces.setdefault(key, []).append(fi)

        cos_lim = math.cos(math.radians(ang))
        sharp: list[tuple[int, int]] = []
        for key, inc in sorted(edge_faces.items()):
            if len(inc) != 2:
                continue
            n0, n1 = normals[inc[0]], normals[inc[1]]
            if float(np.linalg.norm(n0)) <= 0.5 or float(np.linalg.norm(n1)) <= 0.5:
                continue
            if float(np.clip(n0 @ n1, -1.0, 1.0)) <= cos_lim + 1e-12:
                sharp.append(key)
        return sharp

    def stats(self) -> dict:
        """Compute exact, honest topology statistics for this ``QuadMesh``."""
        n_v = int(len(self.verts))
        n_f = int(len(self.faces))
        n_quads = sum(1 for f in self.faces if len(f) == 4)
        n_tris = sum(1 for f in self.faces if len(f) == 3)
        n_ngons = sum(1 for f in self.faces if len(f) > 4)
        quad_ratio = float(n_quads) / float(n_f) if n_f > 0 else 0.0

        # Compute vertex valence and boundary status across unique undirected edges.
        edge_counts: dict[tuple[int, int], int] = {}
        used_verts: set[int] = set()
        for f in self.faces:
            k = len(f)
            for c in range(k):
                a, b = f[c], f[(c + 1) % k]
                used_verts.add(a)
                key = (a, b) if a < b else (b, a)
                edge_counts[key] = edge_counts.get(key, 0) + 1

        if used_verts:
            valences: dict[int, int] = {v: 0 for v in used_verts}
            boundary_verts: set[int] = set()
            for (a, b), cnt in edge_counts.items():
                valences[a] += 1
                valences[b] += 1
                if cnt < 2:
                    boundary_verts.add(a)
                    boundary_verts.add(b)
            n_reg = sum(
                1 for v, deg in valences.items()
                if (deg in (2, 3) if v in boundary_verts else deg == 4)
            )
            regular_vert_ratio = float(n_reg) / float(len(used_verts))
        else:
            regular_vert_ratio = 0.0

        n_creases = sum(1 for w in self.creases.values() if w > 0.0)
        has_uv = bool(
            self.uvs is not None
            and self.uv_faces is not None
            and len(self.uv_faces) == n_f
            and len(self.uvs) > 0
        )
        return {
            "n_verts": n_v,
            "n_faces": n_f,
            "n_quads": int(n_quads),
            "n_tris": int(n_tris),
            "n_ngons": int(n_ngons),
            "quad_ratio": float(quad_ratio),
            "regular_vert_ratio": float(regular_vert_ratio),
            "n_creases": int(n_creases),
            "has_uv": has_uv,
            "weight_groups": sorted(self.weights.keys()),
        }

    # ------------------------------------------------------------ conversions & UV

    def to_tri_mesh(self, *, keep_quad_meta: bool = True) -> Mesh:
        """Deterministically triangulate into an evaluation-layer :class:`~atta.mesh.Mesh`.

        Quads use shortest-diagonal / convexity-preserving triangulation; n-gons
        use ear-clipping with fan fallback. Records ``meta["quad_topology"]`` and,
        when ``keep_quad_meta=True``, attaches ``meta["_quadmesh"] = self`` for
        downstream authoring tools.
        """
        tris: list[tuple[int, int, int]] = []
        for f in self.faces:
            k = len(f)
            if k == 3:
                tris.append((f[0], f[1], f[2]))
            elif k == 4:
                tris.extend(_triangulate_quad(self.verts, (f[0], f[1], f[2], f[3])))
            else:
                tris.extend(_earclip_ngon(self.verts[list(f)], f))

        tri_arr = (np.asarray(tris, dtype=np.int64) if tris
                   else np.zeros((0, 3), dtype=np.int64))
        out_meta = {k: v for k, v in self.meta.items() if k != "_quadmesh"}
        out_meta["quad_topology"] = self.stats()
        if keep_quad_meta:
            out_meta["_quadmesh"] = self
        return Mesh(self.verts.copy(), tri_arr, out_meta)

    def compute_box_uv(self, tile_m: float = 0.1) -> "QuadMesh":
        """Compute deterministic dominant-axis triplanar box UV projection.

        Parameters
        ----------
        tile_m:
            World-space size of one UV tile ``[0, 1]`` in **metres** (must be > 0).

        Returns
        -------
        QuadMesh
            A copy with finite ``uvs`` and ``uv_faces`` populated for every corner.
        """
        tile = float(tile_m)
        if not math.isfinite(tile) or tile <= 0.0:
            raise AttaError("bad_arg", "tile_m must be finite and > 0", path="tile_m",
                            fix="pass a positive tile size in metres, e.g. 0.1")
        inv_tile = 1.0 / tile

        uv_map: dict[tuple[int, int], int] = {}
        uv_list: list[tuple[float, float]] = []
        uv_faces: list[tuple[int, ...]] = []

        for f in self.faces:
            n = _newell_normal(self.verts[list(f)])
            ax = int(np.argmax(np.abs(n))) if float(np.linalg.norm(n)) > 0.5 else 2
            sign = 1 if n[ax] >= 0.0 else -1
            plane_id = ax * 2 + (0 if sign > 0 else 1)

            uf: list[int] = []
            for vid in f:
                key = (plane_id, vid)
                uid = uv_map.get(key)
                if uid is None:
                    p = self.verts[vid]
                    if ax == 0:
                        u = (p[1] if sign > 0 else -p[1]) * inv_tile
                        v = p[2] * inv_tile
                    elif ax == 1:
                        u = (-p[0] if sign > 0 else p[0]) * inv_tile
                        v = p[2] * inv_tile
                    else:
                        u = p[0] * inv_tile
                        v = (p[1] if sign > 0 else -p[1]) * inv_tile
                    uid = len(uv_list)
                    uv_map[key] = uid
                    uv_list.append((float(u), float(v)))
                uf.append(uid)
            uv_faces.append(tuple(uf))

        uv_arr = (np.asarray(uv_list, dtype=np.float64) if uv_list
                  else np.zeros((0, 2), dtype=np.float64))
        out = self.copy()
        out.uvs = uv_arr
        out.uv_faces = uv_faces
        return out

    def transfer_weights_from(self, src_verts, src_weights: Mapping[str, np.ndarray],
                              *, k: int = 4, power: float = 2.0) -> "QuadMesh":
        """Transfer named per-vertex weight maps via ``cKDTree`` inverse-distance weighting.

        Parameters
        ----------
        src_verts:
            ``(M, 3)`` float64 source vertex positions in **metres**.
        src_weights:
            Mapping from group name to ``(M,)`` scalar weight arrays.
        k:
            Number of nearest neighbors (clamped to ``[1, M]``).
        power:
            Inverse-distance weighting exponent (must be > 0).
        """
        sv = np.asarray(src_verts, dtype=np.float64)
        if sv.ndim != 2 or sv.shape[1] != 3 or len(sv) == 0:
            raise AttaError("bad_arg", "src_verts must be a non-empty (M, 3) array",
                            path="src_verts", fix="pass an (M>=1, 3) array of positions in metres")
        if not np.isfinite(sv).all():
            raise AttaError("bad_arg", "src_verts contains NaN or Inf", path="src_verts",
                            fix="remove non-finite source coordinates")
        if not isinstance(src_weights, Mapping):
            raise AttaError("bad_arg", "src_weights must be a mapping of name -> (M,) array",
                            path="src_weights", fix="pass dict[str, np.ndarray]")
        p = float(power)
        if not math.isfinite(p) or p <= 0.0:
            raise AttaError("bad_arg", "power must be finite and > 0", path="power",
                            fix="use power=2.0")

        m = len(sv)
        validated_src: dict[str, np.ndarray] = {}
        for name, raw in src_weights.items():
            arr = np.asarray(raw, dtype=np.float64).reshape(-1)
            if len(arr) != m:
                raise AttaError("bad_arg", "src_weights[%r] length (%d) != len(src_verts) (%d)"
                                % (name, len(arr), m), path="src_weights.%s" % name,
                                fix="match weight length to source vertex count")
            if not np.isfinite(arr).all():
                raise AttaError("bad_arg", "src_weights[%r] contains NaN or Inf" % name,
                                path="src_weights.%s" % name, fix="use finite weight values")
            validated_src[str(name)] = np.clip(arr, 0.0, 1.0)

        out = self.copy()
        n_dst = len(self.verts)
        if n_dst == 0:
            for name in validated_src:
                out.weights[name] = np.zeros(0, dtype=np.float64)
            return out

        k_eff = min(max(1, int(k)), m)
        from scipy.spatial import cKDTree
        tree = cKDTree(sv)
        dists, idxs = tree.query(self.verts, k=k_eff)
        if k_eff == 1:
            dists = dists[:, None]
            idxs = idxs[:, None]

        exact = dists[:, 0] <= 1e-12
        # Compute normalized IDW weights for non-exact queries
        safe_d = np.where(dists > 1e-12, dists, 1.0)
        inv_w = np.power(safe_d, -p)
        inv_w_sum = np.sum(inv_w, axis=1, keepdims=True)
        norm_w = inv_w / np.where(inv_w_sum > 0.0, inv_w_sum, 1.0)

        for name, src_arr in validated_src.items():
            gathered = src_arr[idxs]  # (N, k_eff)
            blended = np.sum(norm_w * gathered, axis=1)
            if exact.any():
                blended[exact] = src_arr[idxs[exact, 0]]
            out.weights[name] = np.clip(blended, 0.0, 1.0)

        return out

    # ------------------------------------------------------------ export

    def export_obj(self, path: str | Path) -> dict:
        """Write a standards-compliant Quad/N-gon Wavefront ``.obj`` file.

        Preserves quads/n-gons verbatim (no forced triangulation), emits ``vt``
        texture coordinates when present, groups faces by ``face_tags`` via ``g``,
        and records semi-sharp creases as ``# atta_crease u v w`` comments.

        Returns
        -------
        dict
            ``{path, n_verts, n_faces, n_quads, n_tris, n_creases, has_uv}``.
        """
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        has_uv = bool(
            self.uvs is not None
            and self.uv_faces is not None
            and len(self.uv_faces) == len(self.faces)
            and len(self.uvs) > 0
        )
        active_creases = sorted((k, w) for k, w in self.creases.items() if w > 0.0)
        active_vc = sorted((v, w) for v, w in self.vertex_creases.items() if w > 0.0)

        lines: list[str] = [
            "# Atta QuadMesh OBJ (units: metres, +Z up)",
            "# verts: %d  faces: %d" % (len(self.verts), len(self.faces)),
        ]
        for (u, v), w in active_creases:
            lines.append("# atta_crease %d %d %.6g" % (u, v, w))
        for vid, w in active_vc:
            lines.append("# atta_vertex_crease %d %.6g" % (vid, w))

        for x, y, z in self.verts:
            lines.append("v %.9g %.9g %.9g" % (float(x), float(y), float(z)))

        if has_uv and self.uvs is not None:
            for u, v in self.uvs:
                lines.append("vt %.9g %.9g" % (float(u), float(v)))

        current_group: str | None = None
        for fi, f in enumerate(self.faces):
            if self.face_tags is not None:
                tag = self.face_tags[fi]
                if tag != current_group:
                    current_group = tag
                    lines.append("g %s" % tag)
            if has_uv and self.uv_faces is not None:
                uf = self.uv_faces[fi]
                tokens = ["%d/%d" % (v + 1, uv + 1) for v, uv in zip(f, uf)]
            else:
                tokens = [str(v + 1) for v in f]
            lines.append("f " + " ".join(tokens))

        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        st = self.stats()
        return {
            "path": str(out_path),
            "n_verts": st["n_verts"],
            "n_faces": st["n_faces"],
            "n_quads": st["n_quads"],
            "n_tris": st["n_tris"],
            "n_creases": st["n_creases"],
            "has_uv": st["has_uv"],
        }
