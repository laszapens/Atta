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
            return a
    except (TypeError, ValueError):
        pass
    raise AttaError("bad_arg", "expected finite 3D vectors", path=path,
                    fix="pass an (n, 3) array in metres")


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

    @classmethod
    def from_edges(cls, a, e1, e2, *, leaf_size=12):
        """Construct directly from metrology's triangle edge arrays."""
        tree = cls.__new__(cls)
        tree._build(a, e1, e2, a + e1, a + e2, leaf_size)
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
        self.v0, self.e1, self.e2 = (np.ascontiguousarray(x[order]) for x in (a, e1, e2))
        self.tmin, self.tmax = lo[order], hi[order]
        dipole = 0.5 * np.cross(self.e1, self.e2)
        area = np.sqrt(_dot(dipole, dipole))
        self.fn = dipole / np.where(area > 0, area, 1.0)[:, None]
        self._moments(parents, centers[order], dipole, area)
        self._trace_q = np.trace(self.Q, axis1=1, axis2=2)
        self._trace_h = np.einsum("niik->nk", self.H) + 2 * np.einsum("nikk->ni", self.H)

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
                yield from self._leaf_overlaps(a[leaf], b[leaf])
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
                rows = np.tile(ids, 2)
                children = np.concatenate((left, right))
                costs = lower_bound(rows, children)
                if not ordered:
                    stack.append((rows, children, costs))
                    break
                a, b = costs.reshape(2, -1)
                swap = a > b
                near, far = np.minimum(a, b), np.maximum(a, b)
                visit = np.isfinite(far) & (far <= best[ids])
                if visit.any():
                    stack.append((ids[visit], np.where(swap, left, right)[visit], far[visit]))
                visit = np.isfinite(near) & (near <= best[ids])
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
            o, reciprocal = origins[ids], inv[ids]
            with np.errstate(invalid="ignore"):
                a = (self.bmin[nodes] - o) * reciprocal
                b = (self.bmax[nodes] - o) * reciprocal
            lo = np.fmax(np.minimum(a, b), -np.inf)
            hi = np.fmin(np.maximum(a, b), np.inf)
            near = np.maximum(lo.max(axis=1), t_min)
            far = hi.min(axis=1)
            return np.where(near <= far, near, np.inf)

        for ri, ti in self._walk(np.arange(len(origins)), entry, best, ordered=ordered):
            d = dirs[ri]
            e1, e2 = self.e1[ti], self.e2[ti]
            h = np.cross(d, e2)
            det = _dot(e1, h)
            # A relative bound keeps tiny triangles hittable in metre units.
            ok = np.abs(det) > 8 * np.finfo(float).eps * np.sqrt(_dot(e1, e1) * _dot(h, h))
            inv_det = np.divide(1.0, det, out=np.zeros_like(det), where=ok)
            s = origins[ri] - self.v0[ti]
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
        origins, dirs, limit = self._rays(origins, dirs, t_max)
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

    def closest_points(self, points, *, return_barycentrics=False):
        """Exact distances, positions and original face indices, optionally barycentrics.

        Initial nearest-box descent seeds an upper bound from an actual
        triangle. All overlapping alternatives remain eligible, even ties.
        Empty geometry yields +inf, NaN positions and face index -1.
        """
        points = _vectors(points, "points")
        n = len(points)
        best = np.full(n, np.inf)
        closest = np.full((n, 3), np.nan)
        bary = np.full_like(closest, np.nan)
        face = np.full(n, -1, dtype=np.int64)

        def distance2(ids, nodes):
            p = points[ids]
            delta = np.maximum(np.maximum(self.bmin[nodes] - p, p - self.bmax[nodes]), 0)
            return _dot(delta, delta)

        for i in range(0, n, _PACKET):
            packet = np.arange(i, min(i + _PACKET, n))
            for ids, tri in self._walk(packet, distance2, best):
                # A vertex of any candidate is a valid witness, even before
                # the first exact projection. Reject individual boxes too.
                p = points[ids]
                limit = best[i:i + _PACKET].copy()
                if np.isinf(limit).any():
                    witness = p - self.v0[tri]
                    np.minimum.at(limit, ids - i, _dot(witness, witness))
                delta = np.maximum(np.maximum(self.tmin[tri] - p, p - self.tmax[tri]), 0)
                keep = _dot(delta, delta) <= limit[ids - i]
                ids, tri = ids[keep], tri[keep]
                if not len(ids):
                    continue
                a = self.v0[tri]
                cl, d2, ba = _closest_point_on_triangles_vec(
                    points[ids], a, a + self.e1[tri], a + self.e2[tri])
                original = self.faces_orig_idx[tri]
                order = np.lexsort((original, d2, ids))
                pick = order[np.r_[True, np.diff(ids[order]) != 0]]
                rows = ids[pick]
                improve = ((d2[pick] < best[rows]) |
                           ((d2[pick] == best[rows]) & (original[pick] < face[rows])))
                rows, pick = rows[improve], pick[improve]
                best[rows], face[rows] = d2[pick], original[pick]
                closest[rows], bary[rows] = cl[pick], ba[pick]
        result = (np.sqrt(best), closest, face)
        return result + (bary,) if return_barycentrics else result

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
                    num = _dot(a, np.cross(self.e1[tri], self.e2[tri]))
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
                        j, x, s = nodes[far], r[far], d2[far]
                        # G = r / |r|^3, grad G = (I - 3 rr^T / |r|^2) / |r|^3
                        rq = np.einsum("ij,ijk,ik->i", x, self.Q[j], x)
                        # 1/2 H_ijk d_i d_j G_k, with H symmetric in i,j.
                        rh = np.einsum("ni,nj,nk,nijk->n", x, x, x, self.H[j])
                        second = (7.5 * rh / s - 1.5 * _dot(x, self._trace_h[j])) / s
                        omega = (_dot(x, self.P[j]) + self._trace_q[j] - 3 * rq / s + second)
                        omega /= s * np.sqrt(s)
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
        start = x[rows]
        edge = y[rows] - start
        length2 = _dot(edge, edge)
        u = np.clip(_dot(p[rows] - start, edge) / np.where(length2 > 0, length2, 1.0), 0, 1)
        q = start + u[:, None] * edge
        delta = p[rows] - q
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
