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

from ._polygons import (corners, edge_table, face_buffer, face_tuples,
                        incident_pairs, triangulate_polygon)
from .errors import AttaError
from .mesh import Mesh

__all__ = ["QuadMesh"]

_MAX_CREASE = 10.0


# ---------------------------------------------------------------- helpers

def _validated_faces(faces, count, name="faces", expected=None):
    flat, sizes = face_buffer(faces)
    bad = sizes < 3 if expected is None else sizes != expected
    if bad.any():
        i = int(np.flatnonzero(bad)[0])
        raise AttaError("bad_arg", "%s[%d] has an invalid corner count (%d)" % (name, i, sizes[i]),
                        path="%s[%d]" % (name, i),
                        fix="use at least three corners and match UV and polygon face sizes")
    if len(flat) and (flat.min() < 0 or flat.max() >= count):
        j = np.flatnonzero((flat < 0) | (flat >= count))[0]
        i = np.searchsorted(sizes.cumsum(), j, side="right")
        raise AttaError("bad_arg", "%s[%d] index %d out of range [0, %d)" % (name, i, flat[j], count),
                        path="%s[%d]" % (name, i), fix="use valid indices for every corner")
    return face_tuples(flat, sizes), sizes


def _face_normals(verts, ids, starts, owner, nxt):
    local = verts[ids] - verts[ids[starts]][owner]
    normals = np.add.reduceat(np.cross(local, local[nxt]), starts, axis=0)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    return np.divide(normals, lengths, out=np.zeros_like(normals), where=lengths > 0)


def _quad_tri_corners(verts, quads):
    """Local corner numbers for the shorter interior diagonal, preferring 02 on ties."""
    a, b, c, d = (verts[col] for col in quads.T)
    ac, bd = c - a, d - b
    normal = np.cross(ac, bd)
    floor = np.einsum("ij,ij->i", normal, normal) * (8 * np.finfo(float).eps)

    def forward(x, y):
        # A straight boundary sample must remain on the selected diagonal.
        # Clipping it off as a zero-area triangle would break the shared edge.
        return np.einsum("ij,ij->i", np.cross(x, y), normal) > floor

    valid_ac = forward(b - a, ac) & forward(ac, d - a)
    valid_bd = forward(b - a, d - a) & forward(c - b, bd)
    shorter = np.linalg.norm(ac, axis=1) <= np.linalg.norm(bd, axis=1) * (1 + 1e-12)
    split_ac = np.where(valid_ac == valid_bd, shorter, valid_ac)
    return np.where(split_ac[:, None, None], [[0, 1, 2], [0, 2, 3]],
                    [[0, 1, 3], [1, 2, 3]])


def _normalize_crease_weight(w: float, path: str) -> float:
    if isinstance(w, (bool, np.bool_)):
        raise AttaError("bad_arg", "crease weight must be numeric", path=path,
                        fix="pass a float weight in [0.0, 10.0]")
    val = float(w)
    if not math.isfinite(val):
        raise AttaError("bad_arg", "crease weight must be finite", path=path,
                        fix="pass a finite weight in [0.0, 10.0]")
    return max(0.0, min(val, _MAX_CREASE))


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

        self.faces, sizes = _validated_faces(self.faces, n_v)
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
                    self.uv_faces = list(self.faces)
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
                self.uv_faces, _ = _validated_faces(self.uv_faces, n_uv, "uv_faces", sizes)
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
            faces = np.column_stack((d, c, b, a))
        else:
            faces = np.column_stack((a, b, c, d))

        # UVs & uv_faces
        uv_arr: np.ndarray | None
        uv_faces: np.ndarray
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
                uv_faces = np.column_stack((ud, uc, ub, ua))
            else:
                uv_faces = np.column_stack((ua, ub, uc, ud))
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
                    uv_faces = np.column_stack((ud, uc, ub, ua))
                else:
                    uv_faces = np.column_stack((ua, ub, uc, ud))
            elif raw_uv.ndim == 3 and raw_uv.shape == (nu, nv, 2):
                uv_arr = raw_uv.reshape(-1, 2).copy()
                uv_faces = faces
            elif raw_uv.ndim == 2 and raw_uv.shape == (nu * nv, 2):
                uv_arr = raw_uv.copy()
                uv_faces = faces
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
        meta = {k: v for k, v in mesh.meta.items()
                if k not in ("_quadmesh", "quad_topology", "face_tags", "uvs", "uv_faces")}
        if n_t == 0:
            return cls(verts=verts.copy(), faces=[], meta=meta)

        tags = mesh.meta.get("face_tags")
        if not isinstance(tags, (tuple, list, np.ndarray)) or len(tags) != n_t:
            tags = None
        uvs, uv_tris = mesh.meta.get("uvs"), mesh.meta.get("uv_faces")
        if uvs is not None and uv_tris is None and len(uvs) == len(verts):
            uv_tris = tris
        uv_corners = None
        if uvs is not None and np.shape(uv_tris) == tris.shape:
            uv_corners = [dict(zip(t, uv)) for t, uv in zip(tris, uv_tris)]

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
        face_tags = [] if tags is not None else None
        uv_faces = [] if uv_corners is not None else None

        def append_face(face, first, second=None):
            faces.append(face)
            if face_tags is not None:
                face_tags.append(tags[first])
            if uv_faces is not None:
                mapping = uv_corners[first]
                if second is not None:
                    mapping = {**mapping, **uv_corners[second]}
                uv_faces.append(tuple(mapping[v] for v in face))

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
                # A material boundary or a UV seam must remain a polygon edge.
                if tags is not None and tags[t0] != tags[t1]:
                    continue
                if uv_corners is not None and any(
                        uv_corners[t0][v] != uv_corners[t1][v] for v in key):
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
                append_face(q_idx, t0, t1)
            for ti in range(n_t):
                if not used[ti]:
                    append_face(tuple(tris[ti].tolist()), ti)
        else:
            for ti, t in enumerate(tris):
                append_face(tuple(t.tolist()), ti)

        qmesh = cls(verts=verts.copy(), faces=faces, meta=meta, face_tags=face_tags,
                    uvs=None if uv_faces is None else np.array(uvs, copy=True), uv_faces=uv_faces)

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

        ids, sizes = face_buffer(self.faces)
        starts, owner, nxt = corners(sizes)
        normals = _face_normals(self.verts, ids, starts, owner, nxt)
        edges, inv, counts = edge_table(ids, ids[nxt])
        a, b = incident_pairs(inv, counts)
        n0, n1 = normals[owner[a]], normals[owner[b]]
        valid = np.any(n0 != 0, axis=1) & np.any(n1 != 0, axis=1)
        cos_lim = math.cos(math.radians(ang))
        sharp = valid & (np.einsum("ij,ij->i", n0, n1) <= cos_lim + 1e-12)
        return list(zip(*edges[counts == 2][sharp].T.tolist()))

    def stats(self) -> dict:
        """Compute exact topology statistics from the current public face list."""
        return self._stats(*face_buffer(self.faces))

    def _stats(self, ids, sizes):
        n_v, n_f = len(self.verts), len(sizes)
        n_quads = np.count_nonzero(sizes == 4)
        n_tris = np.count_nonzero(sizes == 3)
        n_ngons = n_f - n_quads - n_tris
        quad_ratio = n_quads / n_f if n_f else 0.0
        _, _, nxt = corners(sizes)
        edges, _, counts = edge_table(ids, ids[nxt])
        degree = np.bincount(edges.ravel(), minlength=n_v)
        boundary = np.zeros(n_v, dtype=bool)
        boundary[edges[counts == 1]] = True
        regular = np.where(boundary, (degree == 2) | (degree == 3), degree == 4)
        regular_vert_ratio = regular.sum() / max(1, np.count_nonzero(degree))
        n_creases = np.count_nonzero(np.fromiter(self.creases.values(), float) > 0)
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
        use quality-prioritized ear clipping. Records ``meta["quad_topology"]`` and,
        when ``keep_quad_meta=True``, attaches ``meta["_quadmesh"] = self`` for
        downstream authoring tools.
        """
        ids, sizes = face_buffer(self.faces)
        starts = sizes.cumsum() - sizes
        dest = starts - 2 * np.arange(len(sizes))
        # Resolve diagonals once in corner space. Vertex numbers cannot index
        # UV seams, and a second triangulation in UV space can flip a diagonal.
        tri_corners = np.empty((len(ids) - 2 * len(sizes), 3), dtype=np.int64)
        tri = sizes == 3
        tri_corners[dest[tri]] = starts[tri, None] + np.arange(3)
        quad = sizes == 4
        if quad.any():
            quads = ids[starts[quad, None] + np.arange(4)]
            tri_corners[dest[quad, None] + np.arange(2)] = (
                starts[quad, None, None] + _quad_tri_corners(self.verts, quads))
        for i in np.flatnonzero(sizes > 4):
            face = self.faces[i]
            local = triangulate_polygon(self.verts[list(face)])
            tri_corners[dest[i]:dest[i] + sizes[i] - 2] = starts[i] + np.asarray(local)
        out_meta = {k: v for k, v in self.meta.items()
                    if k not in ("_quadmesh", "face_tags", "uvs", "uv_faces")}
        if self.face_tags is not None:
            out_meta["face_tags"] = np.repeat(np.asarray(self.face_tags, object), sizes - 2).tolist()
        if self.uv_faces is not None:
            uv_ids, _ = face_buffer(self.uv_faces)
            out_meta["uvs"] = self.uvs.copy()
            out_meta["uv_faces"] = uv_ids[tri_corners]
        out_meta["quad_topology"] = self._stats(ids, sizes)
        if keep_quad_meta:
            out_meta["_quadmesh"] = self
        return Mesh(self.verts.copy(), ids[tri_corners], out_meta)

    to_mesh = to_tri_mesh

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

        out = self.copy()
        ids, sizes = face_buffer(self.faces)
        if not len(ids):
            out.uvs, out.uv_faces = np.empty((0, 2)), []
            return out
        starts, owner, nxt = corners(sizes)
        normals = _face_normals(self.verts, ids, starts, owner, nxt)
        axis = np.abs(normals).argmax(axis=1)
        axis[~np.any(normals, axis=1)] = 2
        neg = normals[np.arange(len(sizes)), axis] < 0
        plane = (2 * axis + neg)[owner]
        # Stable first-use order keeps OBJ texture indices deterministic.
        _, first, inv = np.unique(plane * len(self.verts) + ids, return_index=True,
                                  return_inverse=True)
        order = first.argsort()
        used = first[order]
        x, y, z = self.verts[ids[used]].T
        ax = plane[used] // 2
        sign = 1 - 2 * (plane[used] % 2)
        u = np.choose(ax, (sign * y, -sign * x, x))
        v = np.where(ax == 2, sign * y, z)
        out.uvs = np.column_stack((u, v)) * inv_tile
        out.uv_faces = face_tuples(order.argsort()[inv.ravel()], sizes)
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

    to_obj = export_obj
