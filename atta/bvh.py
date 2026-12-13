# -*- coding: utf-8 -*-
"""Flat triangle BVH for geometric queries in metres. Only NumPy is required.

Nodes and triangles occupy separate arrays. Every node owns one half-open
range of the reordered triangles. Public face indices always refer to the
input mesh, including when it contains collapsed faces.
"""

from __future__ import annotations

import weakref
import zlib
from collections import OrderedDict
from functools import cached_property

import numpy as np

from .errors import AttaError

__all__ = ["MeshBVH", "get_bvh"]

_BINS = 8
_PACKET = 4096
_PAIR_LIMIT = 65536
_BVH_CACHE = OrderedDict()


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _vectors(data, path):
    try:
        a = np.asarray(data, dtype=np.float64)
        if a.ndim == 1 and a.size in (0, 3):
            a = a.reshape(-1, 3)
        if a.ndim == 2 and a.shape[1] == 3 and np.isfinite(a).all():
            return np.ascontiguousarray(a)
    except (TypeError, ValueError):
        pass
    raise AttaError("bad_arg", "expected finite 3D vectors", path=path,
                    fix="pass an (n, 3) array in metres")


def _distance_limit(value):
    try:
        limit = float(value)
    except (ValueError, TypeError) as exc:
        raise AttaError("bad_arg", "invalid distance limit", path="max_dist") from exc
    if not limit >= 0:
        raise AttaError("bad_arg", "expected a non-negative distance limit", path="max_dist")
    return limit


def _ranges(starts, counts):
    """Expand disjoint, variable length ranges and return their owner rows."""
    offsets = np.cumsum(counts) - counts
    owner = np.repeat(np.arange(len(starts)), counts)
    return owner, np.arange(len(owner)) + (starts - offsets)[owner]


def _half_area(ext):
    x, y, z = np.moveaxis(ext, -1, 0)
    return x * (y + z) + y * z


def _sorted_hits(chunks, tol):
    """Sort by ray and depth. Opposite-facing hits can bound a thin shell."""
    r, t, nd = (np.concatenate(x) for x in zip(*chunks))
    order = np.lexsort((t, r))
    r, t, nd = r[order], t[order], nd[order]
    if tol is not None and tol <= 0:
        return r, t, nd
    keep = np.ones(len(r), dtype=bool)
    distinct = t[1:] != t[:-1] if tol is None else np.diff(t) >= tol
    keep[1:] = (r[1:] != r[:-1]) | distinct | (nd[1:] * nd[:-1] <= 0)
    return r[keep], t[keep], nd[keep]


def _split(order, starts, ends, centers, lo, hi):
    """Bin all pending nodes together along each node's longest centroid axis."""
    size = ends - starts
    owner, loc = _ranges(starts, size)
    ids = order[loc]
    c = centers[ids]
    offsets = np.cumsum(size) - size
    lower = np.minimum.reduceat(c, offsets, axis=0)
    span = np.maximum.reduceat(c, offsets, axis=0) - lower
    axis = span.argmax(axis=1)
    rows = np.arange(len(size))
    width = span[rows, axis]
    delta = c[np.arange(len(c)), axis[owner]] - lower[rows, axis][owner]
    bins = (delta * (_BINS / np.where(width > 0, width, 1.0))[owner]).astype(np.intp)
    keys = owner * _BINS + np.clip(bins, 0, _BINS - 1)
    perm = np.argsort(keys, kind="stable")
    ids = ids[perm]
    counts = np.bincount(keys, minlength=len(size) * _BINS)
    used = counts > 0
    first = (np.cumsum(counts) - counts)[used]
    b_lo = np.full((len(counts), 3), np.inf)
    b_hi = np.full_like(b_lo, -np.inf)
    b_lo[used] = np.minimum.reduceat(lo[ids], first, axis=0)
    b_hi[used] = np.maximum.reduceat(hi[ids], first, axis=0)
    b_lo = b_lo.reshape(-1, _BINS, 3)
    b_hi = b_hi.reshape(-1, _BINS, 3)
    left = (np.maximum.accumulate(b_hi, axis=1) -
            np.minimum.accumulate(b_lo, axis=1))[:, :-1]
    right = (np.maximum.accumulate(b_hi[:, ::-1], axis=1) -
             np.minimum.accumulate(b_lo[:, ::-1], axis=1))[:, -2::-1]
    n = counts.reshape(-1, _BINS).cumsum(axis=1)[:, :-1]
    # Empty bins can repeat a partition. Only ties between distinct cuts
    # require an object median. Bound the depth on very skewed distributions.
    valid = (n > 0) & (n < size[:, None])
    with np.errstate(invalid="ignore"):
        cost = n * _half_area(left) + (size[:, None] - n) * _half_area(right)
    cost[~valid] = np.inf
    cut = cost.argmin(axis=1)
    count = n[rows, cut].copy()
    tied = ((cost == cost[rows, cut, None]) & (n != count[:, None])).any(axis=1)
    median = tied | (np.minimum(count, size - count) * 32 < size)
    count[median] = size[median] // 2
    for i in np.flatnonzero(median & (width > 0)):
        part = ids[offsets[i]:offsets[i] + size[i]]
        part[:] = part[np.argpartition(centers[part, axis[i]], count[i])]
    order[loc] = ids
    return starts + count


class MeshBVH:
    """Geometry snapshot. Construct from a mesh or (verts, faces)."""

    def __init__(self, mesh, faces=None, *, leaf_size=12):
        if faces is None:
            if not hasattr(mesh, "faces") or not hasattr(mesh, "verts"):
                raise AttaError("bad_arg", "expected a triangle mesh", path="mesh")
            mesh, faces = mesh.verts, mesh.faces
        verts = _vectors(mesh, "verts")
        faces = np.asarray(faces)
        if (faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in "iu"
                or (len(faces) and (faces.min() < 0 or faces.max() >= len(verts)))):
            raise AttaError("bad_arg", "invalid triangle indices", path="faces",
                            fix="pass three valid vertex indices per triangle")
        a, b, c = (verts[col] for col in faces.T)
        self._build(a, b - a, c - a, b, c, leaf_size)
        self._faces = np.asarray(faces[self.faces_orig_idx], dtype=np.intp)
        self._verts = verts.copy()

    @classmethod
    def from_edges(cls, a, e1, e2, *, leaf_size=12):
        """Construct directly from metrology's triangle edge arrays."""
        tree = cls.__new__(cls)
        tree._build(a, e1, e2, a + e1, a + e2, leaf_size)
        tree._faces = None
        return tree

    def _build(self, a, e1, e2, b, c, leaf_size):
        n = self.n_tris = len(a)
        self.leaf_size = max(1, int(leaf_size))
        lo = np.minimum(np.minimum(a, b), c)
        hi = np.maximum(np.maximum(a, b), c)
        centers = a + (e1 + e2) / 3.0
        order = np.arange(n, dtype=np.intp)

        # Stack entries are packets of independent nodes. Reversing the
        # recorded parent packets gives a vectorised post-order reduction.
        capacity = max(1, 2 * n)
        starts = np.empty(capacity, dtype=np.intp)
        ends = np.empty_like(starts)
        left = np.full_like(starts, -1)
        starts[0], ends[0] = 0, n
        used = int(n > 0)
        stack = [np.array([0])] if n > self.leaf_size else []
        parents = []
        while stack:
            nodes = stack.pop()
            s, e = starts[nodes], ends[nodes]
            mid = _split(order, s, e, centers, lo, hi)
            children = np.arange(used, used + 2 * len(nodes))
            l, r = children[::2], children[1::2]
            left[nodes] = l
            starts[l], ends[l] = s, mid
            starts[r], ends[r] = mid, e
            used += len(children)
            parents.append(nodes)
            pending = children[ends[children] - starts[children] > self.leaf_size]
            if len(pending):
                stack.append(pending)

        self.left = left[:used].copy()
        self.right = np.where(self.left >= 0, self.left + 1, -1)
        self.tri_start = starts[:used].copy()
        self.tri_end = ends[:used].copy()
        self.faces_orig_idx = order
        self._tri_idx = np.empty_like(order)
        self._tri_idx[order] = np.arange(n)
        self.v0, self.e1, self.e2 = (np.ascontiguousarray(x[order]) for x in (a, e1, e2))
        self.tmin, self.tmax = lo[order], hi[order]
        self._cross = np.cross(self.e1, self.e2)
        dipole = 0.5 * self._cross
        area = np.sqrt(_dot(dipole, dipole))
        self.fn = dipole / np.where(area > 0, area, 1.0)[:, None]
        self._moments(parents, centers[order], dipole, area)

    @cached_property
    def is_closed_manifold(self):
        """Check paired, oppositely oriented half-edges and one fan per vertex.

        Build the Bærentzen–Aanæs pseudonormals once, on the first sign
        query. Ray-only trees and unindexed triangle soups need no adjacency.
        Half-edge i is opposite barycentric coordinate i within its face.
        """
        f = self._faces
        if f is None or not len(f) or len(f) % 2 or not np.any(self.fn, axis=1).all():
            return False
        nv = int(f.max()) + 1
        u, v = f[:, [1, 2, 0]].ravel(), f[:, [2, 0, 1]].ravel()
        key = np.minimum(u, v) * nv + np.maximum(u, v)
        order = np.argsort(key, kind="stable")
        a, b = order[::2], order[1::2]
        if ((u[a] != v[b]).any() or (v[a] != u[b]).any()
                or (key[a[:-1]] == key[a[1:]]).any()):
            return False
        twin = np.empty_like(order)
        twin[a], twin[b] = b, a
        # Follow one outgoing half-edge per vertex around its link. A
        # bow-tie vertex would leave a second cycle of edges unvisited.
        first = np.full(nv, -1, dtype=np.intp)
        first[u] = np.arange(len(u))
        start = first[first >= 0]
        nxt = twin + np.where(twin % 3 == 2, -2, 1)
        current = start
        visited = 0
        while len(current):
            visited += len(current)
            current = nxt[current]
            pending = current != start
            current, start = current[pending], start[pending]
        if visited != len(u):
            return False

        # Reversing the whole surface must leave the material side negative.
        volume6 = _dot(self.v0 - self.v0[0], self._cross).sum()
        if volume6 == 0:
            return False
        self._face_normals = self.fn * np.sign(volume6)
        self._edge_normals = self._face_normals[:, None] + self._face_normals[twin.reshape(-1, 3) // 3]
        self._vertex_normals = np.zeros((nv, 3))
        magnitude = np.sqrt(_dot(self._cross, self._cross))
        ab, ac = self.e1, self.e2
        for i, (x, y) in enumerate(((ab, ac), (-ab, ac - ab), (-ac, ab - ac))):
            angle = np.arctan2(magnitude, _dot(x, y))
            np.add.at(self._vertex_normals, f[:, i], angle[:, None] * self._face_normals)
        self._twin = twin
        return True

    def _moments(self, parents, centers, dipole, area):
        """Barill moments through order two, translated from children to parent."""
        n = len(self.left)
        self.bmin = np.empty((n, 3))
        self.bmax = np.empty((n, 3))
        self.centroid = p = np.empty((n, 3))
        self.P = np.empty((n, 3))
        self.Q = np.empty((n, 3, 3))
        self.H = np.empty((n, 3, 3, 3))
        self.radius = np.empty(n)
        if not n:
            return

        leaves = np.flatnonzero(self.left < 0)
        leaves = leaves[np.argsort(self.tri_start[leaves])]
        s = self.tri_start[leaves]
        self.bmin[leaves] = np.minimum.reduceat(self.tmin, s, axis=0)
        self.bmax[leaves] = np.maximum.reduceat(self.tmax, s, axis=0)
        mass = np.empty(n)
        mass[leaves] = np.add.reduceat(area, s)
        # Sum offsets locally so a large world translation cannot dominate Q.
        origin = centers[0]
        offsets = (centers - origin) * area[:, None]
        weight = np.where(mass[leaves] > 0, mass[leaves], 1.0)
        p[leaves] = origin + np.add.reduceat(offsets, s, axis=0) / weight[:, None]
        empty = leaves[mass[leaves] == 0]
        p[empty] = (self.bmin[empty] + self.bmax[empty]) * 0.5
        self.P[leaves] = np.add.reduceat(dipole, s, axis=0)
        local = centers - np.repeat(p[leaves], self.tri_end[leaves] - s, axis=0)
        self.Q[leaves] = np.add.reduceat(local[:, :, None] * dipole[:, None, :], s, axis=0)
        # Integrate x_i x_j over the triangle, including the covariance
        # about its centroid. Work one symmetric component at a time so
        # the temporary storage stays linear in the triangle vector count.
        offset = (self.e1 + self.e2) / 3.0
        for i in range(3):
            for j in range(i + 1):
                cov = (self.e1[:, i] * self.e1[:, j] + self.e2[:, i] * self.e2[:, j]
                       - 3 * offset[:, i] * offset[:, j]) / 12.0
                moment = (local[:, i] * local[:, j] + cov)[:, None] * dipole
                self.H[leaves, i, j] = self.H[leaves, j, i] = np.add.reduceat(moment, s, axis=0)

        for nodes in reversed(parents):
            l, r = self.left[nodes], self.right[nodes]
            self.bmin[nodes] = np.minimum(self.bmin[l], self.bmin[r])
            self.bmax[nodes] = np.maximum(self.bmax[l], self.bmax[r])
            mass[nodes] = mass[l] + mass[r]
            w = np.divide(mass[r], mass[nodes], out=np.full(len(l), 0.5), where=mass[nodes] > 0)
            p[nodes] = p[l] + w[:, None] * (p[r] - p[l])
            self.P[nodes] = self.P[l] + self.P[r]
            self.Q[nodes] = self.Q[l] + self.Q[r]
            self.H[nodes] = self.H[l] + self.H[r]
            for child in (l, r):
                shift = p[child] - p[nodes]
                dp = shift[:, :, None] * self.P[child, None, :]
                self.Q[nodes] += dp
                dq = shift[:, :, None, None] * self.Q[child, None, :, :]
                self.H[nodes] += (dq + dq.swapaxes(1, 2)
                                  + shift[:, :, None, None] * dp[:, None, :, :])
        corner = np.maximum(self.bmax - p, p - self.bmin)
        self.radius = np.sqrt(_dot(corner, corner))

    def overlapping_pairs(self):
        """Stream unique pairs of original faces with intersecting AABBs.

        Descend both trees together. Diagonal nodes need just LL, LR and
        RR. A leaf opposite an internal node stays put for the next split.
        """
        if self.n_tris < 2:
            return
        root = np.zeros(1, dtype=np.intp)
        stack = [(root, root)]
        pending, count = [], 0
        while stack:
            a, b = stack.pop()
            if len(a) > _PACKET:
                stack.append((a[_PACKET:], b[_PACKET:]))
                a, b = a[:_PACKET], b[:_PACKET]
            if len(a) > 1 or a[0] != b[0]:
                overlap = np.ones(len(a), dtype=bool)
                for k in range(3):
                    overlap &= self.bmin[a, k] <= self.bmax[b, k]
                    overlap &= self.bmin[b, k] <= self.bmax[a, k]
                a, b = a[overlap], b[overlap]
            leaf = (self.left[a] < 0) & (self.left[b] < 0)
            if leaf.any():
                # Most leaf tiles are sparse. Coalesce their hits before
                # running adjacency and orientation filters on the packet.
                for x, y in self._leaf_overlaps(a[leaf], b[leaf]):
                    if pending and count + len(x) > _PAIR_LIMIT:
                        yield tuple(np.concatenate(parts) for parts in zip(*pending))
                        pending, count = [], 0
                    pending.append((x, y))
                    count += len(x)
                    if count >= 4 * _PACKET:
                        yield tuple(np.concatenate(parts) for parts in zip(*pending))
                        pending, count = [], 0
                a, b = a[~leaf], b[~leaf]
            if not len(a):
                continue
            split_a, split_b = self.left[a] >= 0, self.left[b] >= 0
            a0 = np.where(split_a, self.left[a], a)
            b0 = np.where(split_b, self.left[b], b)
            rl = split_a & (a != b)
            rr = split_a & split_b
            stack.append((np.concatenate((a0, a0[split_b], self.right[a[rl]], self.right[a[rr]])),
                          np.concatenate((b0, self.right[b[split_b]], b0[rl], self.right[b[rr]]))))
        if pending:
            yield tuple(np.concatenate(parts) for parts in zip(*pending))

    def _leaf_overlaps(self, a, b):
        # Broadcast small leaf tiles. Never materialise the full Cartesian
        # product of triangle indices, even when every box overlaps.
        width = min(self.leaf_size, 64)
        step = max(1, _PAIR_LIMIT // (width * width))
        offsets = np.arange(width)
        for i in range(0, len(a), step):
            l, r = a[i:i + step], b[i:i + step]
            for j in range(0, int((self.tri_end[l] - self.tri_start[l]).max()), width):
                x = self.tri_start[l, None] + j + offsets
                for k in range(0, int((self.tri_end[r] - self.tri_start[r]).max()), width):
                    y = self.tri_start[r, None] + k + offsets
                    valid = ((x[:, :, None] < self.tri_end[l, None, None]) &
                             (y[:, None, :] < self.tri_end[r, None, None]) &
                             (x[:, :, None] < y[:, None, :]))
                    u, v = np.minimum(x, self.n_tris - 1), np.minimum(y, self.n_tris - 1)
                    for axis in range(3):
                        valid &= self.tmin[u, axis][:, :, None] <= self.tmax[v, axis][:, None, :]
                        valid &= self.tmax[u, axis][:, :, None] >= self.tmin[v, axis][:, None, :]
                    row, ia, ib = np.nonzero(valid)
                    if len(row):
                        yield self.faces_orig_idx[x[row, ia]], self.faces_orig_idx[y[row, ib]]

    def _expand(self, ids, nodes):
        """Yield bounded query/triangle packets, even for a single large leaf."""
        step = max(1, _PAIR_LIMIT // self.leaf_size)
        for i in range(0, len(nodes), step):
            batch = nodes[i:i + step]
            start = self.tri_start[batch]
            count = self.tri_end[batch] - start
            if self.leaf_size > _PAIR_LIMIT:
                for j in range(start[0], start[0] + count[0], _PAIR_LIMIT):
                    tri = np.arange(j, min(j + _PAIR_LIMIT, start[0] + count[0]))
                    yield np.full(len(tri), ids[i]), tri
            else:
                owner, tri = _ranges(start, count)
                yield ids[i:i + step][owner], tri

    def _walk(self, ids, lower_bound, best, *, ordered=True):
        """Bounded near-first descent for distances and first hits.

        Each active query descends to its nearest leaf first. The caller
        tightens best in place. Batch the deferred siblings before visiting
        them, testing against the new upper bounds. All-hit queries can
        visit both children immediately as their bounds never tighten.
        """
        if not self.n_tris:
            return
        nodes = np.zeros_like(ids)
        stack = [(ids, nodes, lower_bound(ids, nodes))]
        while stack:
            ids, nodes, bound = stack.pop()
            # Coalesce small deferred packets to avoid a NumPy call per node.
            if stack and len(ids) < _PACKET:
                batches = [(ids, nodes, bound)]
                size = len(ids)
                while stack and size < _PACKET:
                    batches.append(stack.pop())
                    size += len(batches[-1][0])
                ids, nodes, bound = (np.concatenate(x) for x in zip(*batches))
            if len(ids) > _PACKET:
                stack.append((ids[_PACKET:], nodes[_PACKET:], bound[_PACKET:]))
                ids, nodes, bound = ids[:_PACKET], nodes[:_PACKET], bound[:_PACKET]
            visit = np.isfinite(bound) & (bound <= best[ids])
            ids, nodes = ids[visit], nodes[visit]
            leaves = []
            while len(ids):
                left = self.left[nodes]
                leaf = left < 0
                if leaf.any():
                    leaves.append((ids[leaf], nodes[leaf]))
                    ids, nodes, left = ids[~leaf], nodes[~leaf], left[~leaf]
                    if not len(ids):
                        break
                right = self.right[nodes]
                rows = np.concatenate((ids, ids))
                children = np.concatenate((left, right))
                costs = lower_bound(rows, children)
                if not ordered:
                    stack.append((rows, children, costs))
                    break
                a, b = costs.reshape(2, -1)
                swap = a > b
                near, far = np.minimum(a, b), np.maximum(a, b)
                limit = best[ids]
                visit = np.isfinite(far) & (far <= limit)
                if visit.any():
                    stack.append((ids[visit], np.where(swap, left, right)[visit], far[visit]))
                visit = np.isfinite(near) & (near <= limit)
                ids, nodes = ids[visit], np.where(swap, right, left)[visit]
            # Different queries reach their first leaves at different depths.
            # Evaluate them together before reopening deferred subtrees.
            if leaves:
                rows, nodes = (np.concatenate(x) for x in zip(*leaves))
                yield from self._expand(rows, nodes)

    def _ray_hits(self, origins, dirs, t_min, best, normals, min_dot, *, ordered=True):
        # 1 / -0.0 is -inf. On a parallel slab boundary 0 * inf gives
        # NaN for one endpoint. Propagate it through minimum/maximum, then
        # replace *both* ends with an unconstrained interval via fmax/fmin.
        with np.errstate(divide="ignore", over="ignore"):
            inv = 1.0 / dirs

        def entry(ids, nodes):
            o, reciprocal = origins.take(ids, axis=0), inv.take(ids, axis=0)
            with np.errstate(invalid="ignore"):
                a = (self.bmin.take(nodes, axis=0) - o) * reciprocal
                b = (self.bmax.take(nodes, axis=0) - o) * reciprocal
            # Fold the three columns directly. fmax/fmin ignore the NaN
            # endpoints of a parallel slab without two full packet copies.
            x, y, z = np.minimum(a, b).T
            near = np.fmax(np.fmax(x, y), np.fmax(z, t_min))
            x, y, z = np.maximum(a, b).T
            far = np.fmin(np.fmin(x, y), np.fmin(z, np.inf))
            return np.where(near <= far, near, np.inf)

        for ri, ti in self._walk(np.arange(len(origins)), entry, best, ordered=ordered):
            d = dirs.take(ri, axis=0)
            e1, e2 = self.e1.take(ti, axis=0), self.e2.take(ti, axis=0)
            h = np.cross(d, e2)
            det = _dot(e1, h)
            # A relative bound keeps tiny triangles hittable in metre units.
            ok = np.abs(det) > 8 * np.finfo(float).eps * np.sqrt(_dot(e1, e1) * _dot(h, h))
            inv_det = np.divide(1.0, det, out=np.zeros_like(det), where=ok)
            s = origins.take(ri, axis=0) - self.v0.take(ti, axis=0)
            u = _dot(s, h) * inv_det
            q = np.cross(s, e1)
            v = _dot(d, q) * inv_det
            t = _dot(e2, q) * inv_det
            ok &= (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1.0 + 1e-9)
            ok &= (t >= t_min) & (t <= best[ri])
            if ok.any():
                r, tri, t = ri[ok], ti[ok], t[ok]
                fn = self.fn[tri] if normals is None else normals[self.faces_orig_idx[tri]]
                nd = _dot(fn, d[ok])
                if min_dot is not None:
                    take = nd > min_dot
                    r, t, nd = r[take], t[take], nd[take]
                if len(r):
                    yield r, t, nd

    @staticmethod
    def _rays(origins, dirs, t_max):
        o, d = _vectors(origins, "origins"), _vectors(dirs, "dirs")
        if len(o) != len(d):
            raise AttaError("bad_arg", "expected one direction per origin", path="dirs")
        try:
            limit = np.broadcast_to(np.asarray(t_max, dtype=float), (len(o),))
        except (TypeError, ValueError) as exc:
            raise AttaError("bad_arg", "expected a scalar or one limit per ray", path="t_max") from exc
        return o, d, limit

    def raycast_first(self, origins, dirs, t_min=1e-9, *, t_max=np.inf,
                      normals=None, min_dot=None):
        """Nearest forward t per ray, or +inf for a miss. Directions need not be unit.

        Supplied normals are indexed by original face. The dot filter is
        applied before tightening t_max so a grazing hit cannot hide a wall.
        """
        from ._accel import bvh_raycast_first

        origins, dirs, limit = self._rays(origins, dirs, t_max)
        return bvh_raycast_first(self, origins, dirs, t_min, limit, normals, min_dot)

    def _raycast_first_numpy(self, origins, dirs, t_min, limit, normals, min_dot):
        out = np.full(len(origins), np.inf)
        for i in range(0, len(out), _PACKET):
            s = slice(i, i + _PACKET)
            best = limit[s].copy()
            for r, t, _ in self._ray_hits(origins[s], dirs[s], t_min, best, normals, min_dot):
                np.minimum.at(best, r, t)
                out[i + r] = best[r]
        return out

    def raycast_count(self, origins, dirs, t_min=1e-9):
        """Count triangle hits without materialising, sorting or merging echoes."""
        origins, dirs, limit = self._rays(origins, dirs, np.inf)
        counts = np.zeros(len(origins), dtype=np.int64)
        for i in range(0, len(origins), _PACKET):
            s = slice(i, i + _PACKET)
            for r, _, _ in self._ray_hits(origins[s], dirs[s], t_min, limit[s], None, None,
                                          ordered=False):
                np.add.at(counts, i + r, 1)
        return counts

    def raycast_all(self, origins, dirs, t_min=1e-9, *, t_max=np.inf,
                    normals=None, min_dot=None, dedup_tol=1e-10):
        """Return flat (ray indices, t, normal dots), sorted by ray then t.

        Merge same-facing edge ties. Opposite signs preserve tangencies and
        the two sides of thin shells. Set dedup_tol=0 to count every triangle.
        """
        origins, dirs, limit = self._rays(origins, dirs, t_max)
        parts = []
        for i in range(0, len(origins), _PACKET):
            s = slice(i, i + _PACKET)
            chunks, hits, size = [], [], 0
            for batch in self._ray_hits(origins[s], dirs[s], t_min, limit[s], normals,
                                        min_dot, ordered=False):
                hits.append(batch)
                size += len(batch[0])
                # High-valence vertices and coincident faces can generate a
                # large number of raw echoes for a single output distance.
                if size >= _PAIR_LIMIT and dedup_tol > 0:
                    # Only collapse exact ties until the final merge. A
                    # tolerance applied twice would depend on packet size.
                    chunks.append(_sorted_hits(hits, None))
                    hits, size = [], 0
            if chunks or hits:
                r, t, nd = _sorted_hits(chunks + hits, dedup_tol)
                parts.append((r + i, t, nd))
        if not parts:
            return np.empty(0, dtype=np.intp), np.empty(0), np.empty(0)
        if len(parts) == 1:
            return parts[0]
        return tuple(np.concatenate(x) for x in zip(*parts))

    def _box_pairs(self, lo, hi):
        """Stream (box row, internal triangle) pairs, including touching boxes."""
        if not self.n_tris:
            return

        def overlaps(rows, ids, lower, upper):
            valid = np.ones(len(rows), dtype=bool)
            for k in range(3):
                valid &= (lower[ids, k] <= hi[rows, k]) & (upper[ids, k] >= lo[rows, k])
            return valid

        rows = np.arange(len(lo))
        stack = [(rows, np.zeros_like(rows))]
        while stack:
            rows, nodes = stack.pop()
            if len(rows) > _PAIR_LIMIT:
                stack.append((rows[_PAIR_LIMIT:], nodes[_PAIR_LIMIT:]))
                rows, nodes = rows[:_PAIR_LIMIT], nodes[:_PAIR_LIMIT]
            keep = overlaps(rows, nodes, self.bmin, self.bmax)
            rows, nodes = rows[keep], nodes[keep]
            left = self.left[nodes]
            leaf = left < 0
            for q, t in self._expand(rows[leaf], nodes[leaf]):
                keep = overlaps(q, t, self.tmin, self.tmax)
                if keep.any():
                    yield q[keep], t[keep]
            if not leaf.all():
                child = left[~leaf]
                stack.append((np.tile(rows[~leaf], 2), np.concatenate((child, child + 1))))

    def query_box_triangles(self, bmin, bmax):
        """Original face IDs whose AABBs intersect a closed query box."""
        lo, hi = _vectors(bmin, "bmin"), _vectors(bmax, "bmax")
        if len(lo) != 1 or len(hi) != 1 or np.any(lo > hi):
            raise AttaError("bad_arg", "expected one ordered bounding box", path="bmin")
        chunks = [self.faces_orig_idx[t] for _, t in self._box_pairs(lo, hi)]
        return np.concatenate(chunks) if chunks else np.empty(0, dtype=np.intp)

    def closest_points(self, points, *, max_dist=np.inf, return_barycentrics=False):
        """Exact distances, positions and original face indices, optionally barycentrics.

        Initial nearest-box descent seeds an upper bound from an actual
        triangle. All overlapping alternatives remain eligible, even ties.
        The distance limit is inclusive. Empty geometry and misses beyond
        max_dist yield +inf, NaN positions/barycentrics and face index -1.
        """
        from ._accel import bvh_closest_points

        points = _vectors(points, "points")
        return bvh_closest_points(self, points, _distance_limit(max_dist), return_barycentrics)

    def _closest_points_numpy(self, points, limit, return_barycentrics):
        n = len(points)
        best = np.full(n, limit * limit)
        closest = np.full((n, 3), np.nan)
        bary = np.full_like(closest, np.nan)
        face = np.full(n, -1, dtype=np.int64)

        def distance2(ids, nodes):
            p = points.take(ids, axis=0)
            delta = np.maximum(self.bmin.take(nodes, axis=0) - p, p - self.bmax.take(nodes, axis=0))
            np.maximum(delta, 0, out=delta)
            return _dot(delta, delta)

        for i in range(0, n, _PACKET):
            packet = np.arange(i, min(i + _PACKET, n))
            for ids, tri in self._walk(packet, distance2, best):
                # A vertex of any candidate is a valid witness, even before
                # the first exact projection. Reject individual boxes too.
                p = points.take(ids, axis=0)
                limit = best[i:i + _PACKET].copy()
                if (face[i:i + _PACKET] < 0).any():
                    witness = p - self.v0.take(tri, axis=0)
                    np.minimum.at(limit, ids - i, _dot(witness, witness))
                delta = np.maximum(self.tmin.take(tri, axis=0) - p, p - self.tmax.take(tri, axis=0))
                np.maximum(delta, 0, out=delta)
                keep = _dot(delta, delta) <= limit[ids - i]
                ids, tri = ids[keep], tri[keep]
                if not len(ids):
                    continue
                a = self.v0.take(tri, axis=0)
                cl, d2, ba = _closest_point_on_triangles_vec(
                    points.take(ids, axis=0), a, a + self.e1.take(tri, axis=0),
                    a + self.e2.take(tri, axis=0))
                # Two linear reductions replace a lexicographic sort of all
                # surviving pairs. Keep the smallest original face on a tie,
                # including ties with candidates from earlier leaf packets.
                limit[:] = best[i:i + _PACKET]
                np.minimum.at(limit, ids - i, d2)
                pick = np.flatnonzero(d2 == limit[ids - i])
                rows = ids[pick]
                original = self.faces_orig_idx[tri[pick]]
                better = (d2[pick] < best[rows]) | (face[rows] < 0)
                face[rows[better]] = self.n_tris
                np.minimum.at(face, rows, original)
                win = original == face[rows]
                rows, pick = rows[win], pick[win]
                best[rows] = d2[pick]
                closest[rows], bary[rows] = cl.take(pick, axis=0), ba.take(pick, axis=0)
        best[face < 0] = np.inf
        result = (np.sqrt(best), closest, face)
        return result + (bary,) if return_barycentrics else result

    def signed_distance(self, points, *, max_dist=np.inf):
        """Exact closest distance, negative in material, +inf beyond max_dist.

        A closed oriented surface uses the face, edge or angle-weighted
        vertex pseudonormal at the projection. For open, degenerate or
        non-manifold inputs use the generalized winding classification.
        """
        points = _vectors(points, "points")
        dist, q, face, bary = self.closest_points(
            points, max_dist=max_dist, return_barycentrics=True)
        rows = np.flatnonzero(face >= 0)
        if not len(rows):
            return dist
        if not self.is_closed_manifold:
            dist[rows[self.is_inside(points[rows])]] *= -1
            return dist
        tri = self._tri_idx[face[rows]]
        normal = self._face_normals[tri]
        weights = bary[rows]
        zero = weights <= 8 * np.finfo(float).eps
        count = zero.sum(axis=1)
        edges = np.flatnonzero(count == 1)
        corners = np.flatnonzero(count >= 2)
        normal[edges] = self._edge_normals[tri[edges], zero[edges].argmax(axis=1)]
        vertex = self._faces[tri[corners], weights[corners].argmax(axis=1)]
        normal[corners] = self._vertex_normals[vertex]
        dist[rows[_dot(points[rows] - q[rows], normal) < 0]] *= -1
        return dist

    @cached_property
    def _feature_slopes(self):
        """Bounds for scan conversion of the face, edge and vertex regions.

        Slice across the dominant normal axis k. Where the incident fan
        projects without folding, the displacement from a closest feature
        has each transverse slope between the incident face slopes. Indeed,
        moving from the projection along either transverse coordinate on
        the surface cannot decrease distance. The two one-sided derivatives
        bound that displacement by the slopes on the two sides. At a fold
        use a padded feature box instead.
        """
        f = self._faces
        n = self._face_normals
        axis = np.abs(n).argmax(axis=1)
        slope = n / n[np.arange(len(n)), axis, None]
        faces = axis, slope, slope

        def fan(normals, owner):
            k = np.abs(normals).argmax(axis=1)
            incident = np.repeat(n, 3, axis=0)
            divisor = incident[np.arange(len(incident)), k[owner]]
            direction = normals[np.arange(len(k)), k]
            fold = divisor * np.sign(direction[owner]) < 0.25
            slopes = incident / np.where(fold, 1, divisor)[:, None]
            lo, hi = np.full_like(normals, np.inf), np.full_like(normals, -np.inf)
            np.minimum.at(lo, owner, slopes)
            np.maximum.at(hi, owner, slopes)
            k[owner[fold]] = -1
            return k, lo, hi

        primary = np.minimum(np.arange(len(self._twin)), self._twin)
        edges = fan(self._edge_normals.reshape(-1, 3), primary)
        vertices = fan(self._vertex_normals, f.ravel())
        return faces, edges, vertices

    def signed_distance_bricks(self, origin, spacing, keys, size, *, max_dist):
        """Sample a spatial packet of equal regular bricks in metres.

        Query the BVH for the padded boxes, then scan the union of their
        candidate features once across the grid. Return one (size,)*3
        array per brick, with +inf beyond the inclusive distance limit.
        """
        max_dist = _distance_limit(max_dist)
        keys = np.asarray(keys, dtype=np.intp).reshape(-1, 3)

        def point_packets():
            local = np.indices((size,) * 3).reshape(3, -1).T
            out = np.empty((len(keys), size**3))
            for first in range(0, len(keys), 64):
                batch = keys[first:first + 64]
                ijk = batch[:, None] * size + local
                pts = origin + ijk.reshape(-1, 3) * spacing
                out[first:first + len(batch)] = self.signed_distance(
                    pts, max_dist=max_dist).reshape(len(batch), -1)
            return out.reshape(-1, size, size, size)

        if not len(keys) or not self.is_closed_manifold:
            return point_packets()
        start = keys.min(axis=0) * size
        shape = (keys.max(axis=0) + 1) * size - start
        if np.any(shape > 128):
            # Sparse keys far apart should never allocate their entire domain.
            return point_packets()
        axes = [o + spacing * (s + np.arange(n)) for o, s, n in zip(origin, start, shape)]
        lo = origin + spacing * (keys * size) - max_dist
        hi = origin + spacing * (keys * size + size - 1) + max_dist
        selected = np.zeros(self.n_tris, dtype=bool)
        pairs = 0
        for _, tri in self._box_pairs(lo, hi):
            pairs += len(tri)
            if pairs > 8 * size**3 * len(keys):
                # At extreme triangle densities a near-first traversal can
                # rule out entire subtrees before expanding the features.
                return point_packets()
            selected[tri] = True
        ids = np.flatnonzero(selected)
        best = np.full(tuple(shape), max_dist * max_dist)
        values = np.full_like(best, np.inf)
        if len(ids):
            tri = self._faces[ids]
            half = (3 * ids[:, None] + np.arange(3)).ravel()
            edges = np.unique(np.minimum(half, self._twin[half]))
            ends = self._faces[edges[:, None] // 3, (edges[:, None] + [1, 2]) % 3]
            corners = np.unique(tri)
            features = ((ids, tri, self._face_normals[ids]),
                        (edges, ends, self._edge_normals.reshape(-1, 3)[edges]),
                        (corners, corners[:, None], self._vertex_normals[corners]))
            for (idx, vertices, normal), bounds in zip(features, self._feature_slopes):
                axis, lower, upper = bounds
                for k in range(3):
                    use = (axis[idx] == k) | ((k == 2) & (axis[idx] < 0))
                    rows = idx[use]
                    if not len(rows):
                        continue
                    _scan_features(axes, spacing, max_dist, k, self._verts[vertices[use]],
                                   normal[use], lower[rows], upper[rows], axis[rows] < 0,
                                   best, values)
        lattice = [((keys[:, i, None] * size - start[i]) + np.arange(size))
                   for i in range(3)]
        x, y, z = lattice
        return values[x[:, :, None, None], y[:, None, :, None], z[:, None, None, :]]

    @cached_property
    def _winding_coefficients(self):
        """Collect like monomials of the second-order Barill expansion once."""
        q, h = self.Q, self.H
        tq = np.trace(q, axis1=1, axis2=2)
        th = np.einsum("niik->nk", h) + 2 * np.einsum("nikk->ni", h)
        # Fold trace terms into the homogeneous polynomials using s = r.r.
        cols = list(self.P.T)
        cols.extend(tq - 3 * q[:, i, i] for i in range(3))
        cols.extend(-3 * (q[:, i, j] + q[:, j, i]) for i, j in ((0, 1), (0, 2), (1, 2)))
        for i in range(3):
            for j in range(3):
                term = h[:, i, i, j]
                if i != j:
                    term = term + 2 * h[:, i, j, i]
                cols.append(7.5 * term - 1.5 * th[:, j])
        cols.append(15 * (h[:, 0, 1, 2] + h[:, 0, 2, 1] + h[:, 1, 2, 0]))
        return np.column_stack(cols)

    def _far_angles(self, nodes, r, s):
        x, y, z = r.T
        (px, py, pz, xx, yy, zz, xy, xz, yz, xxx, xxy, xxz, yyx, yyy, yyz,
         zzx, zzy, zzz, xyz) = self._winding_coefficients[nodes].T
        first = x * px + y * py + z * pz
        second = x * (x * xx + y * xy + z * xz) + y * (y * yy + z * yz) + z * z * zz
        third = (x*x * (x * xxx + y * xxy + z * xxz) + y*y * (x * yyx + y * yyy + z * yyz)
                 + z*z * (x * zzx + y * zzy + z * zzz) + x*y*z * xyz)
        return (first + (second + third / s) / s) / (s * np.sqrt(s))

    def winding_number(self, points, accuracy_beta=2.0):
        """Signed generalized winding numbers (outward orientation gives +1).

        Use the Barill et al. (2018) second-order expansion outside beta
        bounding radii. Infinite beta requests the exact solid-angle sum.
        On the surface the singular triangles contribute their principal
        value (zero). Open sheets retain fractional winding numbers.
        """
        points = _vectors(points, "points")
        beta = float(accuracy_beta)
        if not beta >= 1.0:
            raise AttaError("bad_arg", "accuracy_beta must be at least 1", path="accuracy_beta")
        result = np.zeros(len(points))
        if not self.n_tris:
            return result
        for start in range(0, len(points), _PACKET):
            ids = np.arange(start, min(start + _PACKET, len(points)))
            stack = [(ids, np.zeros_like(ids))]
            while stack:
                ids, nodes = stack.pop()
                leaf = self.left[nodes] < 0
                for rows, tri in self._expand(ids[leaf], nodes[leaf]):
                    a = self.v0[tri] - points[rows]
                    b, c = a + self.e1[tri], a + self.e2[tri]
                    # Van Oosterom-Strackee. The triple product using edges
                    # avoids subtracting large nearly parallel query vectors.
                    num = _dot(a, self._cross[tri])
                    la, lb, lc = (np.sqrt(_dot(x, x)) for x in (a, b, c))
                    den = la * lb * lc + lc * _dot(a, b) + la * _dot(b, c) + lb * _dot(c, a)
                    omega = np.where(num != 0, 2.0 * np.arctan2(num, den), 0.0)
                    np.add.at(result, rows, omega)
                ids, nodes = ids[~leaf], nodes[~leaf]
                if not len(ids):
                    continue
                if np.isfinite(beta):
                    r = self.centroid[nodes] - points[ids]
                    d2 = _dot(r, r)
                    far = d2 > (beta * self.radius[nodes]) ** 2
                    if far.any():
                        omega = self._far_angles(nodes[far], r[far], d2[far])
                        np.add.at(result, ids[far], omega)
                        ids, nodes = ids[~far], nodes[~far]
                for i in range(0, len(ids), _PACKET):
                    batch = nodes[i:i + _PACKET]
                    children = np.concatenate((self.left[batch], self.right[batch]))
                    stack.append((np.tile(ids[i:i + _PACKET], 2), children))
        result /= 4 * np.pi
        # Don't let expansion error decide borderline inside/outside votes.
        if np.isfinite(beta):
            near = np.abs(np.abs(result) - 0.5) < 0.1
            if near.any():
                result[near] = self.winding_number(points[near], np.inf)
        return result

    def is_inside(self, points, accuracy_beta=2.0):
        """Classify material on consistently oriented meshes of either winding."""
        return np.abs(self.winding_number(points, accuracy_beta)) > 0.5


def _scan_features(axes, spacing, radius, k, vertices, normal, lower, upper, folded,
                   best, values):
    """Intersect extruded features with grid slices, in bounded packets."""
    i, j = (k + 1) % 3, (k + 2) % 3
    width = vertices.shape[1]
    # A face projects along its unit normal. For a fan allow both sides
    # and the full depth of the distance band.
    depth = radius * np.abs(normal[:, k]) if width == 3 else radius
    z = vertices[:, :, k]
    begin = np.searchsorted(axes[k], z.min(axis=1) - depth, side="left")
    end = np.searchsorted(axes[k], z.max(axis=1) + depth, side="right")
    # Slice bounds are affine in the slice coordinate. Form intercepts
    # relative to the first grid point, avoiding world-coordinate products.
    planes = []
    for dim in (i, j):
        x = (vertices[:, :, dim] - axes[dim][0]) / spacing
        y = (z - axes[k][0]) / spacing
        a, b = lower[:, dim], upper[:, dim]
        left, right = x - y*a[:, None], x - y*b[:, None]
        pad = radius / spacing
        planes.append((a, b, left.min(1), right.min(1), left.max(1), right.max(1),
                       x.min(1) - pad, x.max(1) + pad))

    def span(rows, height, dim, bounds):
        a, b, la, lb, ha, hb, box_lo, box_hi = bounds
        sa, sb = height * a[rows], height * b[rows]
        lo = np.minimum(la[rows] + sa, lb[rows] + sb)
        hi = np.maximum(ha[rows] + sa, hb[rows] + sb)
        lo = np.where(folded[rows], box_lo[rows], np.maximum(lo, box_lo[rows]))
        hi = np.where(folded[rows], box_hi[rows], np.minimum(hi, box_hi[rows]))
        left = np.maximum(np.ceil(lo - slack), 0).astype(np.intp)
        right = np.minimum(np.floor(hi + slack) + 1, len(axes[dim])).astype(np.intp)
        return left, np.maximum(right - left, 0)

    # Round bounds outwards in lattice units. A large translation may
    # cost several ulps when forming an axis from its origin and spacing.
    slack = 32 * np.finfo(float).eps * (1 + max(np.max(np.abs(a)) for a in axes) / spacing)
    strides = np.array(best.strides) // best.itemsize
    best, values = best.ravel(), values.ravel()
    # Covering a large planar patch can produce many more voxels than
    # triangles. Bound both the slice count and the expanded voxel count.
    batch = max(1, _PAIR_LIMIT // len(axes[k]))
    for first in range(0, len(begin), batch):
        s = slice(first, first + batch)
        rows, height = _ranges(begin[s], end[s] - begin[s])
        rows += first
        x, nx = span(rows, height, i, planes[0])
        y, ny = span(rows, height, j, planes[1])
        counts = nx * ny
        ends = np.cumsum(counts)
        first_row = 0
        while first_row < len(ends):
            start = ends[first_row] - counts[first_row]
            last = max(first_row + 1, np.searchsorted(ends, start + _PAIR_LIMIT, side="right"))
            owner = np.repeat(np.arange(first_row, last), counts[first_row:last])
            first_row = last
            u, v = np.divmod(ends[owner] - 1 - np.arange(start, ends[last - 1]), ny[owner])
            pos = [None] * 3
            pos[i], pos[j], pos[k] = x[owner] + u, y[owner] + v, height[owner]
            a, b, c = pos
            site = a * strides[0] + b * strides[1] + c
            _project_features(vertices, normal, rows[owner], site, axes, pos, best, values)


def _project_features(vertices, normal, rows, site, axes, pos, best, values):
    """Ericson face/segment/vertex projections for a regular grid packet."""
    a = vertices[:, 0]
    x, y, z = (axis[p] - a[rows, dim] for dim, (axis, p) in enumerate(zip(axes, pos)))

    def dot(v):
        return x * v[rows, 0] + y * v[rows, 1] + z * v[rows, 2]

    if vertices.shape[1] == 3:
        ab, ac = vertices[:, 1] - a, vertices[:, 2] - a
        left, right = np.cross(normal, ab), np.cross(ac, normal)
        u, v = dot(right), dot(left)
        inside = (u >= 0) & (v >= 0) & (u + v <= _dot(ab, right)[rows])
        d = dot(normal)[inside]
        site = site[inside]
        d2 = d*d
    else:
        if vertices.shape[1] == 2:
            edge = vertices[:, 1] - a
            # The vertex pass owns the endpoints. Clamping an exterior
            # projection here would give it the wrong pseudonormal.
            t = dot(edge) / _dot(edge, edge)[rows]
            interior = (t > 0) & (t < 1)
            rows, site, t = rows[interior], site[interior], t[interior]
            x, y, z = x[interior], y[interior], z[interior]
            x -= t * edge[rows, 0]
            y -= t * edge[rows, 1]
            z -= t * edge[rows, 2]
        d2 = x*x + y*y + z*z
        d = np.copysign(np.sqrt(d2), dot(normal))
    np.minimum.at(best, site, d2)
    take = best[site] == d2
    values[site[take]] = d[take]


def _closest_point_on_triangles_vec(p, a, b, c):
    """Paired Ericson Voronoi queries returning position, distance², barycentrics.

    Compute the three signed subareas with cross products to avoid the
    difference of nearly equal Gram products for long thin triangles. Outside
    the face, a negative subarea selects the opposite edge. Clamping its
    projection includes the two vertex regions. Collinear triangles test
    all three segments, including any collapsed ones.
    """
    ab, ac, ap = b - a, c - a, p - a
    normal = np.cross(ab, ac)
    va = _dot(np.cross(b - p, c - p), normal)
    vb = _dot(np.cross(ap, ac), normal)
    vc = _dot(np.cross(ab, ap), normal)
    area2 = _dot(normal, normal)
    inside = (va >= 0) & (vb >= 0) & (vc >= 0) & (area2 > 0)
    bary = np.column_stack((va, vb, vc)) / np.where(inside, area2, 1.0)[:, None]
    closest = a + bary[:, 1:2] * ab + bary[:, 2:3] * ac
    diff = p - closest
    best = np.where(inside, _dot(diff, diff), np.inf)
    for sign, x, y, i, j in ((vc, a, b, 0, 1), (vb, a, c, 0, 2), (va, b, c, 1, 2)):
        rows = np.flatnonzero(~inside & (sign <= 0))
        if not len(rows):
            continue
        start = x.take(rows, axis=0)
        edge = y.take(rows, axis=0) - start
        length2 = _dot(edge, edge)
        points = p.take(rows, axis=0)
        u = np.clip(_dot(points - start, edge) / np.where(length2 > 0, length2, 1.0), 0, 1)
        q = start + u[:, None] * edge
        delta = points - q
        d2 = _dot(delta, delta)
        improve = d2 < best[rows]
        rows = rows[improve]
        best[rows] = d2[improve]
        closest[rows] = q[improve]
        bary[rows] = 0
        bary[rows, i], bary[rows, j] = 1.0 - u[improve], u[improve]
    return closest, best, bary


def get_bvh(mesh):
    """Reuse a snapshot while both mesh buffers are unchanged.

    Mesh exposes writable NumPy arrays without a mutation counter. A streaming
    CRC of each contiguous buffer also catches edits in the middle and writes
    through views, without canonicalisation, triangle sorting or SHA hashing.
    """
    if not hasattr(mesh, "verts") or not hasattr(mesh, "faces"):
        raise AttaError("bad_arg", "expected a triangle mesh", path="mesh")
    v, f = mesh.verts, mesh.faces
    key = (id(v), id(f), v.shape, f.shape, v.ctypes.data, f.ctypes.data)
    stamp = (zlib.crc32(np.ascontiguousarray(v)), zlib.crc32(np.ascontiguousarray(f)))
    cached = _BVH_CACHE.get(key)
    if cached is not None and cached[0]() is mesh and cached[1] == stamp:
        _BVH_CACHE.move_to_end(key)
        return cached[2]
    tree = MeshBVH(mesh)

    def discard(ref):
        entry = _BVH_CACHE.get(key)
        if entry is not None and entry[0] is ref:
            _BVH_CACHE.pop(key, None)

    _BVH_CACHE[key] = (weakref.ref(mesh, discard), stamp, tree)
    _BVH_CACHE.move_to_end(key)
    if len(_BVH_CACHE) > 8:
        _BVH_CACHE.popitem(last=False)
    return tree
