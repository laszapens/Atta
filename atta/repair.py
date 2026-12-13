# -*- coding: utf-8 -*-
"""Mesh repair and remeshing: make any soup into a solid.

Every generative path in this kernel can produce a mesh that is *almost* right:
a marching-tets surface with a pinhole, a boolean that left a sliver, a sweep
whose cap did not weld.  v1.2 had no way to fix any of that — the mesh either
verified or the model was discarded.

This module is the repair bench:

``weld``
    Merge coincident vertices and drop degenerate/duplicate faces.
``fill_holes``
    Find boundary loops and cap them with a fan, a centroid fan, or a
    triangulated polygon.  This is what turns an open shell into a solid.
``remove_non_manifold``
    Split non-manifold edges by duplicating vertices, so a surface that touches
    itself becomes two valid surfaces.
``remove_small_components``
    Drop floating debris below a volume or face-count threshold.
``orient_consistently``
    Propagate winding across the surface so every face agrees.
``remesh_isotropic``
    Split long edges and collapse short ones toward a target edge length.
``laplacian_smooth``
    Taubin smoothing (lambda/mu) — smooths without shrinking.
``quadric_decimate``
    Native tolerance-bounded simplification or opt-in quadric edge contraction.

All functions take and return :class:`~atta.mesh.Mesh` in metres, and none of
them depend on Blender.
"""

from __future__ import annotations

import math

import numpy as np

from ._polygons import earclip
from ._remesh import EdgeMesh, qem_simplify, relax_tangential
from .errors import AttaError
from .mesh import Mesh

__all__ = [
    "weld", "fill_holes", "remove_non_manifold", "remove_small_components",
    "orient_consistently", "remesh_isotropic", "laplacian_smooth",
    "quadric_decimate", "repair", "boundary_loops", "mesh_report",
]


# ---------------------------------------------------------------- topology

def _face_edges(faces):
    """All directed half-edges as an (F*3, 2) array."""
    return np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])


def _union_find(n, a, b):
    """Batched union by minimum ID with path compression."""
    parent = np.arange(n)
    while len(a):
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        np.minimum.at(parent, hi, lo)
        while np.any(parent != parent[parent]):
            parent = parent[parent]
        a, b = parent[lo], parent[hi]
        different = a != b
        a, b = a[different], b[different]
    return parent


def _halfedges(faces):
    """Return corner indices grouped by undirected edge."""
    a = faces.ravel()
    b = faces[:, [1, 2, 0]].ravel()
    key = np.minimum(a, b) * (int(a.max()) + 1) + np.maximum(a, b)
    order = np.argsort(key, kind="stable")
    starts = np.flatnonzero(np.diff(key[order], prepend=-1))
    return order, starts, np.diff(np.r_[starts, len(order)])


def _next(corner):
    return corner + 1 - 3 * (corner % 3 == 2)


def _fan_roots(faces, left, right):
    # Link the two corners at each endpoint of every paired edge.
    v = faces.ravel()
    same = v[left] == v[right]
    return _union_find(len(v), np.r_[left, _next(left)],
                       np.r_[np.where(same, right, _next(right)),
                             np.where(same, _next(right), right)])


def boundary_loops(mesh: Mesh):
    """Trace closed boundary halfedges, keeping distinct fans at a pinch."""
    f = mesh.faces
    if not len(f):
        return []
    order, starts, counts = _halfedges(f)
    rim = order[starts[counts == 1]]
    if not len(rim):
        return []
    pairs = starts[counts == 2]
    fan = _fan_roots(f, order[pairs], order[pairs + 1])
    # Each oriented manifold fan has one incoming and one outgoing rim edge.
    following = dict(zip(fan[rim].tolist(), fan[_next(rim)].tolist()))
    loops = []
    for node in tuple(following):
        if node not in following:
            continue
        path, index = [], {}
        while node in following:
            vertex = int(f.flat[node])
            index[vertex] = len(path)
            path.append(vertex)
            node = following.pop(node)
            # A loop may touch itself even when each fan is a disk.
            end = int(f.flat[node])
            if end in index:
                pos = index[end]
                cycle = path[pos:]
                if len(cycle) >= 3:
                    loops.append(cycle)
                for v in cycle:
                    del index[v]
                del path[pos:]
    return loops


def mesh_report(mesh: Mesh) -> dict:
    """A compact health report: what is wrong and how much of it."""
    topo = mesh.topology()
    loops = boundary_loops(mesh)
    return {
        "verts": int(len(mesh.verts)),
        "tris": int(len(mesh.faces)),
        "closed": bool(topo["closed"]),
        "boundary_edges": int(topo["boundary_edges"]),
        "non_manifold_edges": int(topo["non_manifold_edges"]),
        "inconsistent_winding_edges": int(topo["inconsistent_winding_edges"]),
        "degenerate_faces": int(topo["degenerate_faces"]),
        "components": int(topo["n_components"]),
        "genus": topo["genus"],
        "holes": len(loops),
        "hole_sizes": [len(l) for l in loops],
        "volume_mm3": round(float(mesh.volume()) * 1e9, 3),
    }


# ---------------------------------------------------------------- weld

def weld(mesh: Mesh, tol: float = 1e-9) -> Mesh:
    """Merge vertices closer than ``tol``; drop degenerate and duplicate faces.

    Connected chains of in-tolerance pairs share their first vertex.
    """
    from scipy.spatial import cKDTree

    verts, faces = mesh.verts, mesh.faces
    if not len(verts):
        return mesh.copy()
    tol = float(tol)
    if not math.isfinite(tol) or tol < 0:
        raise AttaError("bad_arg", "weld tolerance must be finite and nonnegative", path="tol")
    pairs = cKDTree(verts).query_pairs(tol, output_type="ndarray")
    roots = _union_find(len(verts), *pairs.T)
    used, remap = np.unique(roots, return_inverse=True)
    new_verts = verts[used]
    new_faces = remap[faces]
    a, b, c = new_verts[new_faces.T]
    new_faces = new_faces[np.any(np.cross(b - a, c - a) != 0, axis=1)]
    # Drop duplicate faces (same vertex set).
    if len(new_faces):
        key = np.sort(new_faces, axis=1)
        _, idx = np.unique(key, axis=0, return_index=True)
        new_faces = new_faces[np.sort(idx)]
    return Mesh(new_verts, new_faces, dict(mesh.meta))


# ---------------------------------------------------------------- holes

def fill_holes(mesh: Mesh, *, max_edges=0, mode="centroid") -> Mesh:
    """Cap every boundary loop.

    ``mode="fan"`` triangulates from the loop's first vertex; ``"centroid"``
    adds a centre vertex and fans from it (better for non-convex holes);
    ``"planar"`` projects to the loop's best-fit plane and ear-clips.
    ``"liepa"`` uses a cubic dynamic program on the 3D boundary, minimizing
    the worst dihedral angle with total triangle area as the tie breaker.

    ``max_edges`` skips loops longer than that (0 = no limit), so a repair can
    close pinholes without inventing a giant lid over a genuinely open shape.
    """
    loops = boundary_loops(mesh)
    if not loops:
        return mesh.copy()
    if mode == "liepa":
        order, starts, _ = _halfedges(mesh.faces)
        edges = order[starts]
        source = mesh.faces.ravel()
        existing = {tuple(sorted((int(a), int(b)))): int(fi)
                    for a, b, fi in zip(source[edges], source[_next(edges)], edges // 3)}
    verts = [np.asarray(mesh.verts, dtype=np.float64)]
    faces = [np.asarray(mesh.faces, dtype=np.int64)]
    offset = len(verts[0])
    extra_verts = []
    extra_faces = []
    for loop in loops:
        if max_edges and len(loop) > int(max_edges):
            continue
        pts = verts[0][np.asarray(loop, dtype=np.int64)]
        if mode == "liepa":
            extra_faces.extend(_liepa_cap(mesh, loop[::-1], existing))
            continue
        if mode == "planar":
            tri = _earclip_3d(pts)
            if tri is not None:
                extra_faces.extend((loop[a], loop[b], loop[c]) for a, b, c in tri)
            # An ambiguous cap is safer left open for inspection.
            continue
        if mode == "fan":
            for i in range(1, len(loop) - 1):
                extra_faces.append((loop[0], loop[i], loop[i + 1]))
        else:
            centre = pts.mean(axis=0)
            ci = offset + len(extra_verts)
            extra_verts.append(centre)
            for i in range(len(loop)):
                j = (i + 1) % len(loop)
                extra_faces.append((loop[i], loop[j], ci))
    if not extra_faces:
        return mesh.copy()
    all_verts = np.vstack([verts[0]] + ([np.asarray(extra_verts)]
                                        if extra_verts else []))
    all_faces = np.vstack([faces[0], np.asarray(extra_faces, dtype=np.int64)])
    out = Mesh(all_verts, all_faces, dict(mesh.meta))
    return orient_consistently(out)


def _liepa_cap(mesh, loop, existing):
    """Liepa triangulation with the exposed triangle stored for each span."""
    k = len(loop)
    p = mesh.verts[loop]
    rim = [existing[tuple(sorted((loop[i - 1], loop[i])))] for i in range(k)]
    a, b, c = mesh.verts[mesh.faces[rim].T]
    exterior = np.cross(b - a, c - a)
    exterior /= np.maximum(np.linalg.norm(exterior, axis=1, keepdims=True), 1e-30)
    if k == 3 and len(set(rim)) == 1:
        return []

    # A chord already on the mesh would introduce a non-manifold edge.
    allowed = np.ones((k, k), dtype=bool)
    for i in range(k):
        for j in range(i + 2, k):
            allowed[i, j] = tuple(sorted((loop[i], loop[j]))) not in existing
    allowed[0, -1] = True
    area = np.full((k, k), np.inf)
    quality = np.full((k, k), -np.inf)
    normal = np.zeros((k, k, 3))
    split = np.full((k, k), -1, dtype=int)
    i = np.arange(k - 1)
    area[i, i + 1] = 0
    quality[i, i + 1] = 1
    normal[i, i + 1] = exterior[1:]
    # For a planar concave rim reject ears outside the polygon.
    q = p - p.mean(axis=0)
    axis = np.cross(q, np.roll(q, -1, axis=0)).sum(axis=0)
    axis /= max(np.linalg.norm(axis), 1e-30)
    planar = np.max(np.abs(q @ axis)) < 1e-10 * np.linalg.norm(q, axis=1).max()

    for span in range(2, k):
        i = np.arange(k - span)[:, None]
        j = i + span
        mid = i + np.arange(1, span)
        raw = np.cross(p[mid] - p[i], p[j] - p[i])
        size = np.linalg.norm(raw, axis=2)
        n = raw / np.maximum(size[:, :, None], 1e-30)
        cost = area[i, mid] + area[mid, j] + 0.5 * size
        valid = (size > 0) & np.isfinite(cost) & allowed[i, j]
        if planar:
            valid &= n @ axis > 0
        # Maximizing the minimum cosine minimizes the largest dihedral.
        score = np.minimum(quality[i, mid], quality[mid, j])
        score = np.minimum(score, (n * normal[i, mid]).sum(axis=2))
        score = np.minimum(score, (n * normal[mid, j]).sum(axis=2))
        if span == k - 1:
            score = np.minimum(score, n @ exterior[0])
        score[~valid] = -np.inf
        tied = valid & (score >= score.max(axis=1, keepdims=True) - 1e-12)
        best = np.argmin(np.where(tied, cost, np.inf), axis=1)
        rows = np.flatnonzero(valid.any(axis=1))
        select = (rows, best[rows])
        pos = (rows, rows + span)
        area[pos], quality[pos] = cost[select], score[select]
        normal[pos], split[pos] = n[select], mid[select]
    if split[0, -1] < 0:
        return []
    triangles, stack = [], [(0, k - 1)]
    while stack:
        i, j = stack.pop()
        if j - i > 1:
            m = split[i, j]
            triangles.append((loop[i], loop[m], loop[j]))
            stack.extend(((i, m), (m, j)))
    return triangles


def _earclip_3d(pts):
    """Ear-clip a planar-ish 3D polygon; returns index triples or None."""
    n = len(pts)
    if n < 3:
        return None
    q = pts - pts.mean(axis=0)
    _, _, vt = np.linalg.svd(q, full_matrices=False)
    try:
        return earclip(q @ vt[:2].T)
    except AttaError:
        return None


# ---------------------------------------------------------------- winding

def orient_consistently(mesh: Mesh) -> Mesh:
    """Propagate a consistent winding across the surface, then face outward.

    Two faces agree when they traverse their shared edge in *opposite*
    directions.  The flood fill records, per face, whether it must be flipped
    relative to the seed; then the whole component is oriented outward by
    checking its signed volume.
    """
    faces = np.asarray(mesh.faces, dtype=np.int64).copy()
    if len(faces) == 0:
        return mesh.copy()
    verts = np.asarray(mesh.verts, dtype=np.float64)
    n_f = len(faces)

    order, starts, counts = _halfedges(faces)
    pair = starts[counts == 2]
    a, b = order[pair], order[pair + 1]
    same = faces.ravel()[a] == faces.ravel()[b]
    neighbors = [[] for _ in range(n_f)]
    for i, j, reverse in zip((a // 3).tolist(), (b // 3).tolist(), same.tolist()):
        neighbors[i].append((j, reverse))
        neighbors[j].append((i, reverse))

    shells = []
    visited = np.zeros(n_f, dtype=bool)
    flip = np.zeros(n_f, dtype=bool)
    for seed in range(n_f):
        if visited[seed]:
            continue
        visited[seed] = True
        group, stack = [], [seed]
        closed = True
        while stack:
            fi = stack.pop()
            group.append(fi)
            closed &= len(neighbors[fi]) == 3
            for nb, reverse in neighbors[fi]:
                if not visited[nb]:
                    visited[nb] = True
                    flip[nb] = flip[fi] ^ reverse
                    stack.append(nb)
        if closed:
            ids = np.asarray(group)
            points = verts[faces[ids].ravel()]
            shells.append((ids, points.min(axis=0), points.max(axis=0)))
    faces[flip] = faces[flip, ::-1]

    # Even nesting depth bounds material, odd depth bounds a cavity.
    # A vertex of the tested component is a reliable sample even for a
    # concave shell whose centroid is outside it.
    for ids, lo, hi in shells:
        sample = verts[faces[ids[0], 0]]
        inside = False
        for other, outer_lo, outer_hi in shells:
            if other is ids or np.any(lo < outer_lo) or np.any(hi > outer_hi):
                continue
            inside ^= _contains_point(verts[faces[other]], sample)
        signed, _ = _signed_volume(Mesh(verts, faces[ids]))
        if (signed < 0) != inside:
            faces[ids] = faces[ids, ::-1]
    return Mesh(verts.copy(), faces, dict(mesh.meta))


def _contains_point(triangles, point):
    """Classify against a closed shell by its signed solid angle."""
    rays = triangles - point
    rays /= np.maximum(np.linalg.norm(rays, axis=2, keepdims=True), 1e-300)
    a, b, c = rays.transpose(1, 0, 2)
    num = np.einsum("ij,ij->i", a, np.cross(b, c))
    den = 1 + (a * b + b * c + c * a).sum(axis=1)
    return bool(abs(np.arctan2(num, den).sum()) > np.pi)


def _signed_volume(mesh):
    v = np.asarray(mesh.verts, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    if len(f) == 0:
        return 0.0, np.zeros(3)
    origin = v[f[0, 0]]
    a, b, c = v[f[:, 0]] - origin, v[f[:, 1]] - origin, v[f[:, 2]] - origin
    vol = float(np.sum(np.einsum("ij,ij->i", a, np.cross(b, c))) / 6.0)
    return vol, np.zeros(3)


# ---------------------------------------------------------------- cleanup

def remove_non_manifold(mesh: Mesh) -> Mesh:
    """Give each connected fan at a vertex its own vertex index.

    Across an overloaded edge prefer continuations already connected around
    its endpoints, then opposite sides of the smoothest sheet. All faces in
    the resulting fan share the duplicate, including those away from the edge.
    """
    v, f = mesh.verts, mesh.faces
    if not len(f):
        return mesh.copy()
    order, starts, counts = _halfedges(f)
    pair = starts[counts == 2]
    left, right = order[pair], order[pair + 1]
    fan = _fan_roots(f, left, right)
    extra = []
    for start, count in zip(starts[counts > 2], counts[counts > 2]):
        corners = order[start:start + count]
        a, b = sorted((f.flat[corners[0]], f.flat[_next(corners[0])]))
        at_a = np.where(f.ravel()[corners] == a, corners, _next(corners))
        at_b = np.where(at_a == corners, _next(corners), corners)
        spokes = v[f.ravel()[_next(_next(corners))]] - v[a]
        axis = v[b] - v[a]
        axis = axis / max(np.linalg.norm(axis), 1e-30)
        spokes -= (spokes @ axis)[:, None] * axis
        spokes /= np.maximum(np.linalg.norm(spokes, axis=1, keepdims=True), 1e-30)
        i, j = np.triu_indices(count, 1)
        joined = ((fan[at_a[i]] == fan[at_a[j]]).astype(int)
                  + (fan[at_b[i]] == fan[at_b[j]]))
        cosine = np.einsum("ij,ij->i", spokes[i], spokes[j])
        used = set()
        for k in np.lexsort((cosine, -joined)):
            if i[k] not in used and j[k] not in used:
                extra.append((corners[i[k]], corners[j[k]]))
                used.update((i[k], j[k]))
    if extra:
        l, r = np.asarray(extra).T
        fan = _fan_roots(f, np.r_[left, l], np.r_[right, r])

    # Preserve original IDs for the first fan and all untouched vertices.
    roots = np.flatnonzero(fan == np.arange(len(fan)))
    vertices = f.ravel()[roots]
    _, first = np.unique(vertices, return_index=True)
    duplicate = np.ones(len(roots), dtype=bool)
    duplicate[first] = False
    if not duplicate.any():
        return mesh.copy()
    mapping = f.ravel().copy()
    mapping[roots[duplicate]] = len(v) + np.arange(duplicate.sum())
    return Mesh(np.vstack((v, v[vertices[duplicate]])), mapping[fan].reshape(-1, 3),
                dict(mesh.meta))


def remove_small_components(mesh: Mesh, *, min_faces=8, min_volume_mm3=0.0):
    """Drop disconnected debris below the thresholds."""
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(faces) == 0:
        return mesh.copy()
    # Union-find over vertices through faces.
    n_v = len(mesh.verts)
    parent = np.arange(n_v)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for f in faces:
        union(int(f[0]), int(f[1]))
        union(int(f[1]), int(f[2]))
    roots = np.array([find(int(f[0])) for f in faces])
    uniq = np.unique(roots)
    keep = np.ones(len(faces), dtype=bool)
    for root in uniq:
        mask = roots == root
        if int(mask.sum()) < int(min_faces):
            keep[mask] = False
            continue
        if min_volume_mm3 > 0.0:
            sub = Mesh(mesh.verts, faces[mask], {})
            if abs(float(sub.volume())) * 1e9 < float(min_volume_mm3):
                keep[mask] = False
    if keep.all():
        return mesh.copy()
    return Mesh(mesh.verts.copy(), faces[keep], dict(mesh.meta))


# ---------------------------------------------------------------- remesh

def remesh_isotropic(mesh: Mesh, target_edge=None, *, iterations=1,
                     split_factor=1.5, collapse_factor=0.5) -> Mesh:
    """Split long edges and collapse short ones toward ``target_edge``.

    Each Botsch-Kobbelt pass also equalizes valence by local edge flips
    and relaxes smooth interior vertices tangentially on the input surface.
    """
    if not len(mesh.faces):
        return mesh.copy()
    out = mesh.copy()
    if target_edge is None:
        edges = _unique_edges(out)
        if len(edges) == 0:
            return out
        v = out.verts
        lengths = np.linalg.norm(v[edges[:, 0]] - v[edges[:, 1]], axis=1)
        target_edge = float(np.median(lengths))
    target = float(target_edge)
    if not math.isfinite(target) or target <= 0.0:
        raise AttaError("bad_arg", "target_edge must be positive",
                        path="target_edge", fix="pass a length in metres")
    for _ in range(max(1, int(iterations))):
        out = _split_long(out, target * split_factor)
        out = _collapse_short(out, target * collapse_factor, target * split_factor)
        edit = EdgeMesh(out)
        edit.equalize_valence()
        out = relax_tangential(edit.export(), mesh)
    return out


def _unique_edges(mesh):
    f = np.asarray(mesh.faces, dtype=np.int64)
    if len(f) == 0:
        return np.zeros((0, 2), dtype=np.int64)
    he = _face_edges(f)
    return np.unique(np.sort(he, axis=1), axis=0)


def _split_long(mesh: Mesh, limit: float) -> Mesh:
    verts = [np.asarray(mesh.verts, dtype=np.float64)]
    faces = [np.asarray(mesh.faces, dtype=np.int64)]
    edges = _unique_edges(mesh)
    v = verts[0]
    lengths = np.linalg.norm(v[edges[:, 0]] - v[edges[:, 1]], axis=1)
    long_edges = edges[lengths > limit]
    if len(long_edges) == 0:
        return mesh
    mid = {}
    extra = []
    for a, b in long_edges:
        key = (min(int(a), int(b)), max(int(a), int(b)))
        if key in mid:
            continue
        mid[key] = len(v) + len(extra)
        extra.append((v[a] + v[b]) * 0.5)
    all_verts = np.vstack([v, np.asarray(extra)])
    new_faces = []
    for f in faces[0]:
        a, b, c = int(f[0]), int(f[1]), int(f[2])
        ab = mid.get((min(a, b), max(a, b)))
        bc = mid.get((min(b, c), max(b, c)))
        ca = mid.get((min(c, a), max(c, a)))
        # Standard 1-2-3 split cases.
        if ab is not None and bc is not None and ca is not None:
            new_faces.extend([(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)])
        elif ab is not None and bc is not None:
            new_faces.extend([(a, ab, bc), (a, bc, c), (ab, b, bc)])
        elif bc is not None and ca is not None:
            new_faces.extend([(b, bc, ca), (b, ca, a), (bc, c, ca)])
        elif ca is not None and ab is not None:
            new_faces.extend([(c, ca, ab), (c, ab, b), (ca, a, ab)])
        elif ab is not None:
            new_faces.extend([(a, ab, c), (ab, b, c)])
        elif bc is not None:
            new_faces.extend([(b, bc, a), (bc, c, a)])
        elif ca is not None:
            new_faces.extend([(c, ca, b), (ca, a, b)])
        else:
            new_faces.append((a, b, c))
    return Mesh(all_verts, np.asarray(new_faces, dtype=np.int64), dict(mesh.meta))


def _collapse_short(mesh: Mesh, limit: float, max_length=None) -> Mesh:
    """Apply safe one-ring edits, compacting vertex indices only once."""
    if not len(mesh.faces) or limit <= 0:
        return mesh
    edit = EdgeMesh(mesh)
    edit.collapse_short(limit, max_length)
    return edit.export()


def laplacian_smooth(mesh: Mesh, *, iterations=10, lam=0.5, mu=-0.53,
                     preserve_boundary=True) -> Mesh:
    """Taubin smoothing: low-pass with no volume loss.

    Plain Laplacian smoothing shrinks a mesh. Taubin alternates a positive
    step ``lam`` with a negative step ``mu`` to reduce that shrinkage; it does
    not exactly conserve volume. The classic pair is ``lam=0.5, mu=-0.53``.
    Each step recomputes the Laplacian at the updated positions.
    """
    v = np.asarray(mesh.verts, dtype=np.float64).copy()
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(faces) == 0:
        return mesh.copy()
    from scipy.sparse import coo_matrix

    edges = _unique_edges(mesh)
    n_v = len(v)
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    degree = np.bincount(rows, minlength=n_v)
    movable = degree > 0
    if preserve_boundary:
        halfedges = np.sort(_face_edges(faces), axis=1)
        unique, counts = np.unique(halfedges, axis=0, return_counts=True)
        movable[unique[counts == 1].ravel()] = False
    if not np.any(movable):
        return mesh.copy()
    weights = 1.0 / np.maximum(degree[rows], 1)
    average = coo_matrix((weights, (rows, cols)), shape=(n_v, n_v)).tocsr()

    for _ in range(max(1, int(iterations))):
        lap = average @ v - v
        v[movable] += float(lam) * lap[movable]
        lap = average @ v - v
        v[movable] += float(mu) * lap[movable]
    return Mesh(v, faces.copy(), dict(mesh.meta))


def quadric_decimate(mesh: Mesh, target_faces: int, *, max_error=None,
                     max_iterations=12, method="manifold_tolerance") -> Mesh:
    """Simplify toward a face target, with lengths in metres.

    The default Manifold backend uses 0.2% of the bounding-box diagonal
    unless an explicit surface tolerance is supplied. ``method="qem"``
    enables Garland-Heckbert contractions on open or closed meshes. QEM
    is uncapped by default. An explicit budget bounds cumulative surface
    displacement independently of the plane metric used for ranking. When
    Manifold cannot reduce a closed mesh, try bounded QEM at the same budget.

    The target is best effort: topology and error take priority over face
    count. Unsupported inputs and rejected results are returned unchanged
    with a reason in ``meta['decimation']``. No positional weld is performed.
    """
    if method not in ("manifold_tolerance", "qem"):
        raise AttaError("bad_arg", "expected manifold_tolerance or qem", path="method")
    try:
        target = max(1 if method == "qem" else 4, int(target_faces))
        iterations = int(max_iterations)
        error = (float(mesh.bbox()["diag"]) * 0.002 if max_error is None
                 else float(max_error))
    except (TypeError, ValueError, OverflowError) as exc:
        raise AttaError("bad_arg", "invalid simplification budget",
                        path="repair.decimate",
                        fix="pass a face count and finite nonnegative max_error in metres") from exc
    if not math.isfinite(error) or error < 0 or not 1 <= iterations <= 32:
        raise AttaError("bad_arg", "invalid simplification budget",
                        path="repair.decimate",
                        fix="use max_error >= 0 and max_iterations in 1..32")
    if not np.all(np.isfinite(mesh.verts)):
        raise AttaError("bad_arg", "mesh vertices must be finite",
                        path="repair.decimate", fix="remove non-finite coordinates")

    report = {
        "method": method, "units": "m",
        "input_faces": len(mesh.faces), "target_faces": target,
        "max_error": error, "tolerance": 0.0, "evaluations": 0, "surface_error_bound": 0.0,
        "error_bound_kind": "backend_surface_tolerance",
    }

    if method == "qem":
        report.update(max_error=None if max_error is None else error,
                      error_bound_kind="cumulative_surface_displacement", contractions=0)

    def finish(result, reason, tolerance=0.0):
        result = result.copy()
        result.meta["decimation"] = {
            **report, "output_faces": len(result.faces),
            "target_reached": len(result.faces) <= target,
            "reason": reason, "tolerance": float(tolerance),
        }
        return result

    if len(mesh.faces) <= target:
        return finish(mesh, "already_within_target")
    if error == 0 and (method != "qem" or max_error is not None):
        return finish(mesh, "zero_error_budget")
    before = mesh.topology()
    roundoff = float(np.max(np.abs(np.spacing(mesh.verts)))) * 2.0

    def bounded_qem(budget):
        result, reason, contractions, bound = qem_simplify(mesh, target, budget)
        if not contractions:
            return finish(mesh, reason if method == "qem" else "no_reduction_within_budget")
        after = result.topology()
        if (after["non_manifold_edges"] or after["degenerate_faces"]
                or (before["closed"] and (not after["closed"]
                    or after["genus"] != before["genus"]
                    or after["n_components"] != before["n_components"]))):
            return finish(mesh, "topology_guard")
        report.update(contractions=contractions, topology_preserved=True,
                      error_bound_kind="cumulative_surface_displacement",
                      surface_error_bound=bound + roundoff)
        return finish(result, reason)

    if method == "qem":
        if before["non_manifold_edges"] or before["degenerate_faces"]:
            return finish(mesh, "input_not_manifold")
        return bounded_qem(None if max_error is None else error - roundoff)

    if not before["closed"] or before["degenerate_faces"]:
        return finish(mesh, "input_not_closed_manifold")

    try:
        import manifold3d
    except ImportError:
        return finish(mesh, "backend_unavailable")
    if not hasattr(manifold3d, "Mesh64"):
        return finish(mesh, "double_precision_backend_unavailable")

    # Centre before import: Manifold's numeric tolerance also depends on the
    # coordinate magnitude, whereas the user's budget describes this object.
    origin = np.asarray(mesh.bbox()["center"], dtype=np.float64)
    verts = np.array(mesh.verts - origin, dtype=np.float64, order="C", copy=True)
    faces = np.array(mesh.faces, dtype=np.uint64, order="C", copy=True)
    try:
        solid = manifold3d.Manifold(manifold3d.Mesh64(
            vert_properties=verts, tri_verts=faces))
        if solid.status() != manifold3d.Error.NoError or solid.is_empty():
            return finish(mesh, "backend_rejected_input")
        if hasattr(solid, "get_tolerance"):
            import_error = float(solid.get_tolerance())
        elif hasattr(solid, "tolerance"):
            import_error = float(solid.tolerance())
        elif hasattr(solid, "epsilon"):
            import_error = float(solid.epsilon())
        else:
            scale = float(np.max(np.abs(verts))) if verts.size else 1.0
            import_error = max(1e-12 * max(scale, 1.0), float(np.finfo(np.float64).eps) * 8.0)
        available = float(np.nextafter(error - import_error - roundoff, 0.0))
        if available <= import_error:
            return finish(mesh, "below_backend_precision")
        signature = sorted(part.genus() for part in solid.decompose())

        def candidate(tolerance):
            report["evaluations"] += 1
            value = solid.simplify(float(tolerance))
            if (value.status() != manifold3d.Error.NoError or value.is_empty()
                    or sorted(part.genus() for part in value.decompose()) != signature):
                return None
            return value, value.num_tri(), float(tolerance)

        best = candidate(available)
        if best is None:
            return finish(mesh, "topology_guard")
        if best[1] <= target:
            low, high = max(import_error, np.finfo(float).tiny), available
            for _ in range(min(iterations, 12) - 1):
                mid = math.exp(0.5 * (math.log(low) + math.log(high)))
                trial = candidate(mid)
                if trial is not None and trial[1] <= target:
                    best, high = trial, mid
                else:
                    low = mid
        if best[1] >= len(mesh.faces):
            report["fallback"] = "qem"
            return bounded_qem(available)
        raw = best[0].to_mesh64()
        result = Mesh(np.asarray(raw.vert_properties)[:, :3] + origin,
                      np.asarray(raw.tri_verts, dtype=np.int64), dict(mesh.meta))
    except (RuntimeError, ValueError, TypeError, AttributeError) as exc:
        report["backend_error"] = str(exc)
        return finish(mesh, "backend_failed")

    after = result.topology()
    if (not after["closed"] or after["degenerate_faces"]
            or after["n_components"] != before["n_components"]
            or after["genus"] != before["genus"]):
        return finish(mesh, "topology_guard")
    old_volume = mesh.volume()
    report["topology_preserved"] = True
    report["volume_relative_change"] = ((result.volume() - old_volume) / old_volume
                                         if old_volume > 0 else None)
    report["surface_error_bound"] = best[2] + import_error + roundoff
    return finish(result, "target_reached" if best[1] <= target
                  else "error_budget_limited", best[2])


# ---------------------------------------------------------------- pipeline

def repair(mesh: Mesh, *, fill=True, max_hole_edges=0, min_faces=8,
           orient=True, smooth=0) -> tuple[Mesh, dict]:
    """The standard repair chain; returns ``(mesh, report)``.

    Order matters: weld first (so topology is real), then split non-manifold
    sheets, then orient, then cap holes, then drop debris.  Smoothing comes
    last so it cannot move a boundary that is about to be capped.
    """
    before = mesh_report(mesh)
    out = weld(mesh, 1e-9)
    out = remove_non_manifold(out)
    if orient:
        out = orient_consistently(out)
    if fill:
        out = fill_holes(out, max_edges=max_hole_edges)
        out = orient_consistently(out)
    if min_faces:
        out = remove_small_components(out, min_faces=min_faces)
    if smooth:
        out = laplacian_smooth(out, iterations=int(smooth))
    after = mesh_report(out)
    return out, {
        "before": before,
        "after": after,
        "fixed": {
            "welded": before["verts"] != after["verts"],
            "holes_filled": before["holes"] - after["holes"],
            "components_removed": before["components"] - after["components"],
            "now_closed": bool(after["closed"]),
        },
    }
