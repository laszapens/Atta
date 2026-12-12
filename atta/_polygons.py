"""Array topology and planar polygon triangulation shared by the geometry kernels."""
from __future__ import annotations

import heapq
import math
from itertools import chain

import numpy as np

from .errors import AttaError


def face_buffer(faces):
    """Return flat corner indices and face sizes, including mixed polygons."""
    if not isinstance(faces, np.ndarray):
        if not hasattr(faces, "__len__"):
            faces = list(faces)
        sizes = np.fromiter(map(len, faces), dtype=np.int64, count=len(faces))
        if not len(sizes) or sizes.min() != sizes.max():
            return np.fromiter(chain.from_iterable(faces), dtype=np.int64), sizes
    a = np.asarray(faces, dtype=np.int64)
    if a.ndim != 2:
        raise AttaError("bad_arg", "expected rows of polygon indices", path="faces",
                        fix="provide one sequence of indices per face")
    return a.ravel(), np.full(len(a), a.shape[1], dtype=np.int64)


def face_tuples(flat, sizes):
    """Materialize the public list of Python int tuples only at the API boundary."""
    if not len(sizes):
        return []
    if sizes.min() == sizes.max():
        return list(zip(*flat.reshape(len(sizes), -1).T.tolist()))
    ends = sizes.cumsum()
    return [tuple(flat[i:j].tolist()) for i, j in zip(ends - sizes, ends)]


def corners(sizes):
    ends = sizes.cumsum()
    starts = ends - sizes
    owner = np.repeat(np.arange(len(sizes)), sizes)
    nxt = np.arange(1, len(owner) + 1)
    nxt[ends - 1] = starts
    return starts, owner, nxt


def edge_keys(a, b):
    """Pack two unsigned 32-bit vertex ids in lexicographic order."""
    return (np.minimum(a, b).astype(np.int64) << 32) | np.maximum(a, b)


def edge_table(a, b):
    keys, ids, counts = np.unique(edge_keys(a, b), return_inverse=True, return_counts=True)
    return np.column_stack((keys >> 32, keys & 0xffffffff)), ids.ravel(), counts


def incident_pairs(ids, counts, *, include_nonmanifold=False):
    """First two half-edges of each selected interior edge, in edge order."""
    order = np.argsort(ids, kind="stable")
    mask = counts >= 2 if include_nonmanifold else counts == 2
    start = (np.cumsum(counts) - counts)[mask]
    return order[start], order[start + 1]


def polygon_normal(points):
    """Newell normal in local coordinates, including microscopic rings."""
    p = np.asarray(points, dtype=np.float64)
    p = p - p[0]
    extent = np.max(np.abs(p))
    if extent:
        p /= extent
    normal = np.cross(p, np.roll(p, -1, axis=0)).sum(axis=0)
    length = np.linalg.norm(normal)
    if not length > 0:
        raise AttaError("bad_arg", "polygon normal is undefined", path="polygon",
                        fix="remove duplicate points or pass a non-degenerate ring")
    return normal / length


def plane_coords(pts, normal):
    ref = np.eye(3)[np.argmin(np.abs(normal))]
    u = ref - normal * (ref @ normal)
    u /= np.linalg.norm(u)
    p = np.asarray(pts, dtype=np.float64)
    return (p - p[0]) @ np.column_stack((u, np.cross(normal, u)))


def triangulate_polygon(pts):
    return earclip(plane_coords(pts, polygon_normal(pts)))


def _orient2d(a, b, c):
    x = (b[0] - a[0]) * (c[1] - a[1])
    y = (b[1] - a[1]) * (c[0] - a[0])
    # A relative error filter treats uncertain turns as collinear. Such points
    # remain blockers, so a diagonal can never skip a collinear boundary node.
    return x - y if abs(x - y) > 8e-16 * (abs(x) + abs(y)) else 0.0


def earclip(points):
    """CCW triangles in original indices. Clip the best minimum angle first.

    Only two adjacent turns change per removal. The linked ring and reflex
    set require O(n*r) containment work plus O(n log n) heap operations.
    """
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 3 or not np.isfinite(p).all():
        raise AttaError("bad_arg", "polygon must be finite (n>=3,2)", path="polygon",
                        fix="pass at least three 2D points")
    p = p - p[0]
    scale = np.max(np.abs(p))
    if scale:
        p /= scale
    n = len(p)
    q = np.roll(p, -1, axis=0)
    area = math.fsum(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0])
    if not area:
        raise AttaError("bad_arg", "polygon has zero area", path="polygon",
                        fix="use a simple non-degenerate boundary")
    prev = np.roll(np.arange(n), 1 if area > 0 else -1).tolist()
    nxt = np.roll(np.arange(n), -1 if area > 0 else 1).tolist()
    p = p.tolist()
    reflex, heap, out = set(), [], []

    def update(i):
        a, b, c = p[prev[i]], p[i], p[nxt[i]]
        cross = _orient2d(a, b, c)
        if cross <= 0:
            reflex.add(i)
            return
        reflex.discard(i)
        # All three angle atan2 numerators are the same doubled area.
        dot = max((x[0] - y[0]) * (z[0] - y[0]) + (x[1] - y[1]) * (z[1] - y[1])
                  for x, y, z in ((a, b, c), (b, c, a), (c, a, b)))
        heapq.heappush(heap, (-math.atan2(cross, dot), i, prev[i], nxt[i]))

    for i in range(n):
        update(i)
    while heap:
        _, i, left, right = heapq.heappop(heap)
        if prev[i] != left or nxt[i] != right:
            continue  # stale after a neighbouring clip
        a, b, c = p[left], p[i], p[right]
        if any(_orient2d(a, b, p[j]) >= 0 and _orient2d(b, c, p[j]) >= 0
               and _orient2d(c, a, p[j]) >= 0 for j in reflex if j != left and j != right):
            continue
        out.append((left, i, right))
        if len(out) == n - 2:
            return out
        nxt[left], prev[right] = right, left
        prev[i] = nxt[i] = -1
        update(left)
        update(right)
    raise AttaError("bad_arg", "polygon could not be triangulated", path="polygon",
                    fix="remove duplicate points and self-intersections")
