# -*- coding: utf-8 -*-
"""Subdivision surfaces: turn a coarse control cage into a smooth limit surface.

Units: **metres**, **degrees** (``+Z`` up).

Schemes
-------
``catmull_clark_quad``
    True DeRose-Kass-Truong (1998) / OpenSubdiv semi-sharp Catmull-Clark on
    :class:`~atta.quadmesh.QuadMesh`.  Preserves 100% quads across every level
    (never triangulates between levels), applies exact semi-sharp crease decay
    (``w_{k+1} = max(0, w_k - 1)``), smooth / dart / crease / corner / boundary
    vertex masks, linear bilinear UV subdivision, and weight-map interpolation.
``catmull_clark``
    Public :class:`~atta.mesh.Mesh` entry point routed through ``QuadMesh`` +
    ``catmull_clark_quad``, triangulating only once at the end and attaching
    the subdivided ``QuadMesh`` in ``meta["_quadmesh"]``.
``loop``
    Triangle-based (3/8-3/8-1/8 stencil).  Cheaper, keeps triangles.
``simple``
    Linear midpoint split: no smoothing, just four times the triangles.

NumPy topology with SciPy sparse operators imported only during subdivision.
"""

from __future__ import annotations

import math
from typing import Mapping

import numpy as np

from ._polygons import corners, edge_keys, edge_table, face_buffer, incident_pairs
from .errors import AttaError
from .mesh import Mesh
from .quadmesh import QuadMesh

SCHEMES = ("catmull_clark", "loop", "simple")

__all__ = [
    "catmull_clark",
    "catmull_clark_quad",
    "loop",
    "subdivide",
    "SCHEMES",
    "crease_from_angle",
]


# ---------------------------------------------------------------- topology

def _crease_weights(creases, edges):
    weights = np.zeros(len(edges))
    if creases:
        keys = edge_keys(*edges.T)
        query = edge_keys(*np.asarray(list(creases), dtype=np.int64).T)
        idx = np.minimum(np.searchsorted(keys, query), len(keys) - 1)
        found = keys[idx] == query
        weights[idx[found]] = np.fromiter(creases.values(), float)[found].clip(0, 10)
    return weights


def _vertex_masks(qm, edges, counts, ew, valence):
    """Smooth, two-neighbour crease and pinned fractions, in old vertex order."""
    n = len(qm.verts)
    pin = np.zeros(n)
    if qm.vertex_creases:
        pin[np.fromiter(qm.vertex_creases, np.int64)] = np.fromiter(qm.vertex_creases.values(), float)
    boundary = counts == 1
    b = np.bincount(edges[boundary].ravel(), minlength=n)
    pin[(valence == 0) | ((b != 0) & ((b != 2) | (valence == 1)))] = 1
    pin[edges[counts > 2]] = 1
    np.clip(pin, 0, 1, out=pin)

    # Boundary edges outrank all finite creases. An incoming interior crease
    # then controls the boundary-to-corner transition by exactly its own weight.
    selected = boundary | (ew > 0)
    pairs = edges[selected]
    v, adj = pairs.ravel(), pairs[:, ::-1].ravel()
    w = np.repeat(np.where(boundary[selected], 11.0, ew[selected]), 2)
    order = np.lexsort((-w, v))
    v, adj, w = v[order], adj[order], w[order]
    owners, start, cnt = np.unique(v, return_index=True, return_counts=True)
    two = cnt >= 2
    rows, first = owners[two], start[two]
    neighbours = adj[first[:, None] + np.arange(2)]
    crease = np.zeros(n)
    crease[rows] = np.minimum(1, (w[first] + w[first + 1]) * 0.5)

    # A third edge fading through (0,1) interpolates the two strongest
    # neighbours' crease mask toward the corner. Equal fractional creases
    # blend directly from smooth to pinned, without choosing a preferred pair.
    three = cnt >= 3
    i, j = owners[three], start[three]
    corner = np.minimum(1, w[j + 2])
    smooth = 1 - crease
    crease[i] -= corner
    # Boundary and vertex sharpness compete for the same pinned mask.
    # Preserve the stronger one when an interior edge reaches the boundary.
    crease *= 1 - pin
    on_boundary = i[b[i] == 2]
    crease[on_boundary] = 1 - np.maximum(pin[on_boundary], corner[b[i] == 2])
    smooth *= 1 - pin
    return smooth, crease, rows, neighbours


def _cc_operator(qm, ids, sizes, owner, edges, inv, counts, ew):
    """Compose sparse face and one-ring masks into one (V+E+F) x V CSR."""
    from scipy.sparse import csr_matrix, diags, vstack

    n, ne, nf = len(qm.verts), len(edges), len(sizes)
    f = csr_matrix((np.repeat(1.0 / sizes, sizes), ids, np.r_[0, sizes.cumsum()]),
                   shape=(nf, n))
    # Edge mask is midpoint + smooth fraction * (adjacent face mean - midpoint)/2.
    blend = np.where(counts == 2, 0.25 * (1 - np.minimum(1, ew)), 0.0)
    e = csr_matrix((np.repeat(0.5 - blend, 2), edges.ravel(), np.arange(0, 2 * ne + 1, 2)),
                   shape=(ne, n))
    edge_faces = csr_matrix((blend[inv], (inv, owner)), shape=(ne, nf))
    edge_faces.eliminate_zeros()
    e += edge_faces @ f

    m = np.bincount(ids, minlength=n)
    degree = np.bincount(edges.ravel(), minlength=n)
    smooth, crease, rows, neighbours = _vertex_masks(qm, edges, counts, ew, m)
    # Expand (F + 2R + (m-3)V) / m. Low valences use (F+R)/2.
    denom = np.maximum(1, m)
    face_share = smooth * np.where(m >= 3, 1.0 / denom, 0.5)
    neighbour_share = smooth * np.where(m >= 3, 1.0 / denom, 0.25)
    center = 1.0 - face_share - neighbour_share - 0.25 * crease
    v = diags(center, format="csr")
    vertex_faces = csr_matrix(((face_share / denom)[ids], (ids, owner)), shape=(n, nf))
    vertex_faces.eliminate_zeros()
    v += vertex_faces @ f
    a, b = edges.ravel(), edges[:, ::-1].ravel()
    v += csr_matrix(((neighbour_share / np.maximum(1, degree))[a], (a, b)), shape=(n, n))
    if len(rows):
        v += csr_matrix((np.repeat(crease[rows] / 8, 2),
                         (np.repeat(rows, 2), neighbours.ravel())), shape=(n, n))
    return vstack((v, e, f), format="csr")


def _cc_quad_once(qm: QuadMesh) -> QuadMesh:
    """One Catmull-Clark level on a mixed polygon cage."""
    n = len(qm.verts)
    ids, sizes = face_buffer(qm.faces)
    starts, owner, nxt = corners(sizes)
    edges, inv, counts = edge_table(ids, ids[nxt])
    ew = _crease_weights(qm.creases, edges)
    op = _cc_operator(qm, ids, sizes, owner, edges, inv, counts, ew)
    attributes = np.column_stack((qm.verts, *qm.weights.values())) if qm.weights else qm.verts
    result = op @ attributes
    weights = {name: result[:, k] for k, name in enumerate(qm.weights, 3)}

    def children(corner, edge, vertex_count, edge_count):
        quads = np.empty((len(corner), 4), dtype=np.int64)
        quads[:, 0] = corner
        quads[:, 1] = vertex_count + edge
        quads[:, 2] = vertex_count + edge_count + owner
        quads[nxt, 3] = quads[:, 1]
        return quads

    faces = children(ids, inv, n, len(edges))
    tags = None if qm.face_tags is None else np.repeat(np.asarray(qm.face_tags, object), sizes).tolist()
    keep = np.flatnonzero(ew > 1)
    child_edges = np.column_stack((edges[keep].ravel(), np.repeat(n + keep, 2)))
    creases = dict(zip(zip(*child_edges.T.tolist()), np.repeat(ew[keep] - 1, 2).tolist()))
    vertex_creases = {v: w - 1 for v, w in qm.vertex_creases.items() if w > 1}

    uvs = uv_faces = None
    if qm.uv_faces is not None:
        # Independent half-edge table keeps the two sides of a UV seam separate.
        uv_ids, _ = face_buffer(qm.uv_faces)
        uv_edges, uv_inv, _ = edge_table(uv_ids, uv_ids[nxt])
        mid = qm.uvs[uv_edges].mean(axis=1)
        centers = np.add.reduceat(qm.uvs[uv_ids], starts, axis=0) / sizes[:, None]
        uvs = np.vstack((qm.uvs, mid, centers))
        uv_faces = children(uv_ids, uv_inv, len(qm.uvs), len(uv_edges))

    meta = dict(qm.meta)
    meta.update(subdiv_scheme="catmull_clark", subdiv_level=int(meta.get("subdiv_level", 0)) + 1)
    return QuadMesh(result[:, :3], faces, creases=creases, vertex_creases=vertex_creases,
                    weights=weights, uvs=uvs, uv_faces=uv_faces, face_tags=tags, meta=meta)


def catmull_clark_quad(qmesh: QuadMesh, levels: int = 2, *,
                       crease_angle_deg: float | None = None,
                       crease_weight: float = 10.0) -> QuadMesh:
    """DeRose-Kass-Truong (1998) semi-sharp Catmull-Clark on a :class:`QuadMesh`.

    Never triangulates between levels: after level 1, 100% of faces are pure
    quads. Edge and vertex crease weights decay linearly by ``1.0`` per level
    (``w_{k+1} = max(0, w_k - 1)``), producing exact smooth, semi-sharp bevel,
    sharp crease, and pinned corner behavior.

    Parameters
    ----------
    qmesh:
        Input :class:`~atta.quadmesh.QuadMesh` control cage (metres).
    levels:
        Number of subdivision levels (``>= 0``).
    crease_angle_deg:
        Optional dihedral angle threshold in **degrees** on the initial control
        cage; edges with dihedral ``>= crease_angle_deg`` receive ``crease_weight``.
    crease_weight:
        Crease weight in ``[0.0, 10.0]`` assigned to angle-extracted creases.
    """
    if not isinstance(qmesh, QuadMesh):
        raise AttaError("bad_arg", "qmesh must be a QuadMesh", path="qmesh",
                        fix="pass an atta.quadmesh.QuadMesh instance")
    levels = int(levels)
    if levels < 0:
        raise AttaError("bad_arg", "levels must be >= 0", path="levels",
                        fix="use levels: 2")
    if len(qmesh.faces) == 0:
        raise AttaError("bad_arg", "cannot subdivide an empty QuadMesh", path="qmesh",
                        fix="build geometry first")

    out = qmesh.copy()
    if crease_angle_deg is not None:
        cw = float(np.clip(float(crease_weight), 0.0, 10.0))
        if cw > 0.0:
            for ek in out.extract_sharp_edges(float(crease_angle_deg)):
                prev = out.creases.get(ek, 0.0)
                if cw > prev:
                    out.creases[ek] = cw

    if levels == 0:
        return out

    for _ in range(levels):
        out = _cc_quad_once(out)
    return out


# ---------------------------------------------------------------- catmull-clark (Mesh)

def catmull_clark(mesh: Mesh, levels: int = 1, *, crease_angle_deg=None,
                  creases=None, crease_weight=None,
                  preserve_quads: bool = True) -> Mesh:
    """Catmull-Clark subdivision on a :class:`~atta.mesh.Mesh`.

    Routes through :class:`~atta.quadmesh.QuadMesh` + :func:`catmull_clark_quad`
    so coplanar quads are recovered (when ``preserve_quads=True``), kept as pure
    quads across all subdivision levels with DeRose-Kass-Truong semi-sharp
    edge/vertex crease rules, and triangulated only once at output.  The
    subdivided ``QuadMesh`` is attached in ``meta["_quadmesh"]``.

    Parameters
    ----------
    mesh:
        Input triangle :class:`~atta.mesh.Mesh` (metres).
    levels:
        Subdivision levels (``>= 0``).
    crease_angle_deg:
        Optional sharp-edge dihedral threshold in **degrees** extracted from
        the control cage.
    creases:
        Optional explicit creases: either a ``dict[(u, v), weight]`` or an
        iterable of ``(u, v)`` / ``(u, v, weight)`` entries.
    crease_weight:
        Crease weight in ``[0.0, 10.0]`` used for ``crease_angle_deg`` and
        unweighted ``(u, v)`` crease pairs (default ``10.0`` = sharp across
        practical subdivision levels).
    preserve_quads:
        If ``True`` (default), reuse ``mesh.meta["_quadmesh"]`` when valid or
        recover quads from coplanar triangle pairs before subdividing.
    """
    levels = int(levels)
    if levels < 0:
        raise AttaError("bad_arg", "levels must be >= 0", path="levels",
                        fix="use levels: 2")
    if levels == 0:
        return mesh.copy()
    if len(mesh.faces) == 0:
        raise AttaError("bad_arg", "cannot subdivide an empty mesh", path="mesh",
                        fix="build geometry first")

    w_default = 10.0 if crease_weight is None else float(crease_weight)
    if not math.isfinite(w_default):
        raise AttaError("bad_arg", "crease_weight must be finite", path="crease_weight",
                        fix="pass a finite crease_weight in [0.0, 10.0]")
    w_default = float(np.clip(w_default, 0.0, 10.0))

    existing_qm = mesh.meta.get("_quadmesh") if preserve_quads else None
    if (isinstance(existing_qm, QuadMesh)
            and len(existing_qm.verts) == len(mesh.verts)
            and (len(mesh.verts) == 0 or np.allclose(existing_qm.verts, mesh.verts, atol=1e-12))):
        qm = existing_qm.copy()
        # Preserve caller mesh metadata keys (except stale _quadmesh)
        for k, v in mesh.meta.items():
            if k != "_quadmesh":
                qm.meta[k] = v
        if crease_angle_deg is not None and w_default > 0.0:
            for ek in qm.extract_sharp_edges(float(crease_angle_deg)):
                qm.creases[ek] = max(qm.creases.get(ek, 0.0), w_default)
    else:
        qm = QuadMesh.from_tri_mesh(
            mesh,
            crease_angle_deg=float(crease_angle_deg) if crease_angle_deg is not None else None,
            pair_quads=bool(preserve_quads),
            default_crease_weight=w_default,
        )

    # Merge explicit creases if provided
    if creases is not None:
        n_v = len(qm.verts)
        if isinstance(creases, Mapping):
            for key, raw_w in creases.items():
                a, b = int(key[0]), int(key[1])
                if a != b and 0 <= a < n_v and 0 <= b < n_v:
                    ek = (a, b) if a < b else (b, a)
                    w = float(np.clip(float(raw_w), 0.0, 10.0))
                    qm.creases[ek] = max(qm.creases.get(ek, 0.0), w)
        else:
            for item in creases:
                t = tuple(item)
                a, b = int(t[0]), int(t[1])
                w = float(np.clip(float(t[2]), 0.0, 10.0)) if len(t) >= 3 else w_default
                if a != b and 0 <= a < n_v and 0 <= b < n_v:
                    ek = (a, b) if a < b else (b, a)
                    qm.creases[ek] = max(qm.creases.get(ek, 0.0), w)

    sub_qm = catmull_clark_quad(qm, levels=levels)
    return sub_qm.to_tri_mesh(keep_quad_meta=True)


# ---------------------------------------------------------------- loop

def loop(mesh: Mesh, levels: int = 1) -> Mesh:
    """Loop subdivision for triangle meshes (3/8-3/8-1/8 stencil)."""
    levels = int(levels)
    if levels < 0:
        raise AttaError("bad_arg", "levels must be >= 0", path="levels",
                        fix="use levels: 2")
    out = mesh.copy()
    for _ in range(levels):
        out = _loop_once(out)
    return out


def _split_triangles(faces, mid):
    a, b, c = faces.T
    ab, bc, ca = mid.reshape(-1, 3).T
    return np.column_stack((a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca)).reshape(-1, 3)


def _loop_once(mesh: Mesh) -> Mesh:
    from scipy.sparse import csr_matrix

    verts, faces = mesh.verts, mesh.faces
    n = len(verts)
    edges, ids, counts = edge_table(faces.ravel(), np.roll(faces, -1, axis=1).ravel())
    a, b = edges.ravel(), edges[:, ::-1].ravel()
    degree = np.bincount(a, minlength=n)
    boundary = counts == 1
    nb = np.bincount(edges[boundary].ravel(), minlength=n)
    # Pin isolated, pinch and non-manifold vertices. A regular boundary
    # receives exactly two 1/8 contributions from its boundary neighbours.
    regular = (nb == 0) & (degree > 0)
    curve = nb == 2
    regular[edges[counts > 2]] = False
    curve[edges[counts > 2]] = False
    beta = np.zeros(n)
    k = degree[regular]
    beta[regular] = (5/8 - (3/8 + 0.25 * np.cos(2 * np.pi / k)) ** 2) / k
    center = np.where(curve, 0.75, 1 - degree * beta)
    adjacent = np.where(curve[a] & np.repeat(boundary, 2), 0.125, beta[a])

    # Each interior half-edge points directly at the opposite triangle corner.
    interior = counts == 2
    opp = np.roll(faces, 1, axis=1).ravel()
    mask = interior[ids]
    rows = np.concatenate((np.arange(n), a, np.repeat(n + np.arange(len(edges)), 2), n + ids[mask]))
    cols = np.concatenate((np.arange(n), b, a, opp[mask]))
    coeff = np.concatenate((center, adjacent, np.repeat(np.where(interior, 0.375, 0.5), 2),
                            np.full(mask.sum(), 0.125)))
    op = csr_matrix((coeff, (rows, cols)), shape=(n + len(edges), n))
    return Mesh(op @ verts, _split_triangles(faces, n + ids), dict(mesh.meta))


def _simple(mesh: Mesh, levels: int = 1) -> Mesh:
    """Linear midpoint split: no smoothing, just four times the triangles."""
    from scipy.sparse import csr_matrix

    out = mesh.copy()
    for _ in range(int(levels)):
        faces, n = out.faces, len(out.verts)
        edges, ids, _ = edge_table(faces.ravel(), np.roll(faces, -1, axis=1).ravel())
        coeff = np.r_[np.ones(n), np.full(edges.size, 0.5)]
        op = csr_matrix((coeff, np.r_[np.arange(n), edges.ravel()],
                         np.r_[np.arange(n), n + np.arange(0, edges.size + 1, 2)]),
                        shape=(n + len(edges), n))
        out = Mesh(op @ out.verts, _split_triangles(faces, n + ids), dict(out.meta))
    return out


# ---------------------------------------------------------------- dispatch

def subdivide(mesh: Mesh, scheme: str = "catmull_clark", levels: int = 1,
              **kwargs) -> Mesh:
    """Subdivide with the named scheme."""
    name = str(scheme or "catmull_clark").lower()
    if name in ("catmull_clark", "catmull-clark", "cc", "quad"):
        return catmull_clark(mesh, levels=levels, **kwargs)
    if name in ("loop", "tri", "triangle"):
        return loop(mesh, levels=levels)
    if name in ("simple", "linear", "midpoint"):
        return _simple(mesh, levels=levels)
    raise AttaError("bad_arg", "unknown subdivision scheme %r" % scheme,
                    path="scheme", fix="use catmull_clark, loop or simple")


def crease_from_angle(mesh: Mesh, angle_deg: float = 40.0):
    """Edges whose adjacent faces meet at more than ``angle_deg``.

    The bridge from a hard-surface cage to a subdivided result: crease the
    sharp edges and a box keeps its edges while its corners round off.
    """
    verts = np.asarray(mesh.verts, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(faces) == 0:
        return []
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    n = np.cross(v1 - v0, v2 - v0)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = n / np.where(ln > 0.0, ln, 1.0)

    edges, ids, counts = edge_table(faces.ravel(), np.roll(faces, -1, axis=1).ravel())
    a, b = incident_pairs(ids, counts, include_nonmanifold=True)
    sharp = counts < 2
    cos_lim = float(np.cos(np.deg2rad(float(angle_deg))))
    sharp[counts >= 2] = np.einsum("ij,ij->i", n[a // 3], n[b // 3]) < cos_lim
    return list(zip(*edges[sharp].T.tolist()))
