"""Local triangle-mesh edits shared by QEM and isotropic remeshing."""

import heapq

import numpy as np

from .mesh import Mesh


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _normals(tris):
    return np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])


def _unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-30)


class EdgeMesh:
    """Mutable face stars. Only the two incident stars change on contraction."""

    def __init__(self, mesh):
        self.mesh = mesh
        self.origin = np.asarray(mesh.bbox()["center"])
        self.v = mesh.verts - self.origin
        self.f = mesh.faces.copy()
        self.alive = np.ones(len(self.f), dtype=bool)
        self.star = [set() for _ in self.v]
        for fi, (a, b, c) in enumerate(self.f.tolist()):
            self.star[a].add(fi)
            self.star[b].add(fi)
            self.star[c].add(fi)

        n = len(self.v)
        a, b = self.f.ravel(), self.f[:, [1, 2, 0]].ravel()
        keys, first, counts = np.unique(np.minimum(a, b) * n + np.maximum(a, b),
                                        return_index=True, return_counts=True)
        self.edges = np.column_stack(np.divmod(keys, n))
        self.neighbors = [set() for _ in self.v]
        for a, b in self.edges.tolist():
            self.neighbors[a].add(b)
            self.neighbors[b].add(a)
        self.boundary_edges = self.edges[counts == 1]
        self.boundary_faces = first[counts == 1] // 3
        self.boundary = np.zeros(n, dtype=bool)
        self.boundary[self.boundary_edges] = True

    def export(self):
        used, index = np.unique(self.f[self.alive].ravel(), return_inverse=True)
        return Mesh(self.v[used] + self.origin, index.reshape(-1, 3), dict(self.mesh.meta))

    def _link_condition(self, a, b, shared):
        # Lk(a) intersect Lk(b) == Lk(ab), including simplices of dimension
        # one. A common-neighbor count alone would collapse a tetrahedron.
        if len(shared) not in (1, 2):
            return False
        common = self.neighbors[a] & self.neighbors[b]
        if len(common) != len(shared):
            return False
        opposite = set(self.f[list(shared)].ravel()) - {a, b}
        if common != opposite:
            return False
        if len(shared) == 1:
            c = next(iter(common))
            # Also enforce the link condition on the boundary subcomplex.
            return not (len(self.star[a] & self.star[c]) == 1
                        and len(self.star[b] & self.star[c]) == 1)
        if self.boundary[a] and self.boundary[b]:
            return False
        c, d = common
        cd = self.star[c] & self.star[d]
        return not (cd & self.star[a] and cd & self.star[b])

    def contract(self, a, b, point, max_length=None):
        shared = self.star[a] & self.star[b]
        if not self._link_condition(a, b, shared):
            return 0
        nb = (self.neighbors[a] | self.neighbors[b]) - {a, b}
        if max_length is not None:
            diff = self.v[list(nb)] - point
            if np.any(_dot(diff, diff) > max_length ** 2):
                return 0

        # Test every surviving face in either star against its old normal.
        keep = list(self.star[a] ^ self.star[b])
        faces = self.f[keep]
        triangles = self.v[faces]
        old = _normals(triangles)
        triangles[(faces == a) | (faces == b)] = point
        new = _normals(triangles)
        if np.any(_dot(old, new) <= 1e-12 * _dot(old, old)):
            return 0

        self.v[a] = point
        self.boundary[a] |= self.boundary[b]
        for fi in shared:
            self.alive[fi] = False
            for vertex in self.f[fi]:
                self.star[vertex].discard(fi)
        faces[faces == b] = a
        self.f[keep] = faces
        self.star[a] = set(keep)
        self.star[b].clear()
        for u in self.neighbors[b] - {a}:
            self.neighbors[u].discard(b)
            self.neighbors[u].add(a)
        self.neighbors[a] = nb
        self.neighbors[b].clear()
        return len(shared)

    def collapse_short(self, limit, max_length):
        a, b = self.edges.T
        lengths = np.linalg.norm(self.v[a] - self.v[b], axis=1)
        for e in np.argsort(lengths):
            if lengths[e] >= limit:
                break
            u, v = self.edges[e]
            if v not in self.neighbors[u] or self.boundary[u] or self.boundary[v]:
                continue
            if np.linalg.norm(self.v[u] - self.v[v]) < limit:
                self.contract(u, v, (self.v[u] + self.v[v]) * 0.5, max_length)

    def equalize_valence(self):
        """Flip a smooth diagonal only when the valence error decreases."""
        targets = np.where(self.boundary, 4, 6)
        valence = np.array([len(x) for x in self.neighbors])
        for a, b in self.edges.tolist():
            pair = self.star[a] & self.star[b]
            if len(pair) != 2:
                continue
            fi, fj = pair
            c = int(self.f[fi].sum()) - a - b
            d = int(self.f[fj].sum()) - a - b
            if c == d or d in self.neighbors[c]:
                continue
            # Each endpoint loses one neighbor, each opposite gains one.
            # At least three must move toward their respective targets.
            improves = (int(valence[a] > targets[a]) + int(valence[b] > targets[b])
                        + int(valence[c] < targets[c]) + int(valence[d] < targets[d]))
            if improves < 3:
                continue
            if self.f[fi, (self.f[fi].tolist().index(a) + 1) % 3] != b:
                a, b = b, a
            if self.f[fj, (self.f[fj].tolist().index(b) + 1) % 3] != a:
                continue
            flipped = np.array([[c, d, b], [d, c, a]])
            old = _unit(_normals(self.v[self.f[[fi, fj]]]))
            new = _normals(self.v[flipped])
            if old[0] @ old[1] < 0.7 or np.any(new @ old.T <= 0):
                continue
            self.f[[fi, fj]] = flipped
            self.star[a].remove(fi)
            self.star[b].remove(fj)
            self.star[c].add(fj)
            self.star[d].add(fi)
            self.neighbors[a].remove(b)
            self.neighbors[b].remove(a)
            self.neighbors[c].add(d)
            self.neighbors[d].add(c)
            valence[[a, b]] -= 1
            valence[[c, d]] += 1


def relax_tangential(mesh, reference):
    """Move smooth vertices in their tangent planes, then project to the input."""
    from .bvh import get_bvh

    v, f = mesh.verts, mesh.faces
    raw = _normals(v[f])
    vn = np.zeros_like(v)
    for ids in f.T:
        np.add.at(vn, ids, raw)
    vn = _unit(vn)
    a, b = f.ravel(), f[:, [1, 2, 0]].ravel()
    keys, count = np.unique(np.minimum(a, b) * len(v) + np.maximum(a, b), return_counts=True)
    i, j = np.divmod(keys, len(v))
    movable = np.ones(len(v), dtype=bool)
    movable[i[count != 2]] = movable[j[count != 2]] = False
    # Pin corners and creases, as well as boundary contours.
    sharp = np.einsum("ij,ikj->ik", _unit(raw), vn[f]) < np.cos(np.pi / 8)
    movable[f[sharp]] = False
    delta = np.zeros_like(v)
    diff = v[j] - v[i]
    np.add.at(delta, i, diff)
    np.add.at(delta, j, -diff)
    degree = np.bincount(np.r_[i, j], minlength=len(v))
    delta /= np.maximum(degree[:, None], 1)
    delta -= _dot(delta, vn)[:, None] * vn
    movable &= _dot(delta, delta) > 0
    if not movable.any():
        return mesh
    pos = v.copy()
    _, projected, _ = get_bvh(reference).closest_points(v[movable] + 0.5 * delta[movable])
    pos[movable] = projected
    # Reverting a vertex can affect its other faces. Recheck after rollback.
    while True:
        bad = _dot(raw, _normals(pos[f])) <= 1e-12 * _dot(raw, raw)
        if not bad.any():
            break
        ids = f[bad].ravel()
        if not movable[ids].any():
            break
        pos[ids] = v[ids]
        movable[ids] = False
    return Mesh(pos, f.copy(), dict(mesh.meta))


def _quadrics(edit):
    """Garland-Heckbert plane quadrics with perpendicular boundary planes."""
    v, f = edit.v, edit.f
    normal = _unit(_normals(v[f]))
    plane = np.column_stack((normal, -_dot(normal, v[f[:, 0]])))
    q = plane[:, :, None] * plane[:, None, :]
    result = np.zeros((len(v), 4, 4))
    for ids in f.T:
        np.add.at(result, ids, q)
    a, b = edit.boundary_edges.T
    if len(a):
        normal = _unit(np.cross(v[b] - v[a], normal[edit.boundary_faces]))
        plane = np.column_stack((normal, -_dot(normal, v[a])))
        q = 100 * plane[:, :, None] * plane[:, None, :]
        np.add.at(result, a, q)
        np.add.at(result, b, q)
    return result


def _placements(edit, quadrics, edges):
    """Minimize each quadric in R^3 or on the edge for singular systems."""
    a, b = edges.T
    Q = quadrics[a] + quadrics[b]
    A, rhs = Q[:, :3, :3], -Q[:, :3, 3]
    start, end = edit.v[a], edit.v[b]
    delta = end - start
    Ad = np.einsum("ijk,ik->ij", A, delta)
    denom = _dot(Ad, delta)
    numerator = _dot(rhs, delta) - _dot(start, Ad)
    t = np.divide(numerator, denom, out=np.full(len(a), 0.5),
                  where=denom > 1e-14 * _dot(delta, delta))
    point = start + np.clip(t, 0, 1)[:, None] * delta
    # Keep boundary edges on their segment. If just one endpoint lies
    # on a rim, only the interior endpoint can move.
    ba, bb = edit.boundary[a], edit.boundary[b]
    point[ba & ~bb] = start[ba & ~bb]
    point[bb & ~ba] = end[bb & ~ba]
    scale = np.trace(A, axis1=1, axis2=2)
    invertible = (~ba & ~bb) & (np.linalg.det(A) > 1e-12 * scale ** 3)
    if invertible.any():
        point[invertible] = np.linalg.solve(A[invertible], rhs[invertible, :, None])[:, :, 0]
    h = np.column_stack((point, np.ones(len(a))))
    cost = np.einsum("ij,ijk,ik->i", h, Q, h)
    return np.maximum(cost, 0), point, _dot(delta, delta)


def _patch_height_bound(edit, a, b, point, patch, limit):
    """Bound both surface distances when two stars project onto the same disk.

    The new patch is a fan. Along each projected ray from its rim to the
    apex, both heights agree at the rim. Each old triangle interpolates
    between the previous height and its plane extrapolated to the apex.
    Thus the largest plane gap there bounds the entire ray, in both
    directions. Reject folds, multiple winding and moving boundaries.
    """
    if edit.boundary[a] or edit.boundary[b] or limit <= 0:
        return np.inf
    faces = edit.f[patch]
    tri = edit.v[faces] - point
    normals = _normals(tri)
    axis = normals.sum(axis=0)
    axis /= max(np.linalg.norm(axis), 1e-30)
    projected = normals @ axis
    if np.any(projected <= 0):
        return np.inf
    gap = np.max(np.abs(_dot(normals, tri[:, 0])) / projected)
    if gap > limit:
        return np.inf

    # The two shared triangles disappear. Every other triangle has
    # a directed rim edge opposite its moving vertex.
    moving = (faces == a) | (faces == b)
    rows = np.flatnonzero(moving.sum(axis=1) == 1)
    corners = moving[rows].argmax(axis=1)
    u = tri[rows, (corners + 1) % 3]
    v = tri[rows, (corners + 2) % 3]
    area = np.cross(u, v) @ axis
    if np.any(area <= 0):
        return np.inf
    dot = _dot(u, v) - (u @ axis) * (v @ axis)
    if not np.isclose(np.arctan2(area, dot).sum(), 2 * np.pi):
        return np.inf
    return float(gap)


def qem_simplify(mesh, target, budget):
    """Lazy min-heap over edge contractions. Reprice only incident edges."""
    edit = EdgeMesh(mesh)
    quadrics = _quadrics(edit)
    version = np.zeros(len(edit.v), dtype=np.int64)
    face_error = np.zeros(len(edit.f))
    heap = []

    def enqueue(edges):
        if not len(edges):
            return
        cost, points, lengths = _placements(edit, quadrics, edges)
        a, b = edges.T
        for item in zip(cost.tolist(), lengths.tolist(), a.tolist(), b.tolist(),
                        version[a].tolist(), version[b].tolist(), points.tolist()):
            heapq.heappush(heap, item)

    for start in range(0, len(edit.edges), 32768):
        enqueue(edit.edges[start:start + 32768])
    remaining = len(mesh.faces)
    limited = False
    contractions = 0
    while remaining > target and heap:
        _, _, a, b, va, vb, xyz = heapq.heappop(heap)
        if version[a] != va or version[b] != vb:
            continue
        point = np.asarray(xyz)
        # QEM ranks candidates. Vertex motion is a cheap sufficient bound,
        # but overestimates tangential moves on finely sampled surfaces.
        patch = list(edit.star[a] | edit.star[b])
        prior = face_error[patch].max()
        step = max(np.linalg.norm(point - edit.v[a]), np.linalg.norm(point - edit.v[b]))
        if budget is not None and prior + step > budget:
            step = _patch_height_bound(edit, a, b, point, patch, budget - prior)
        if budget is not None and not prior + step <= budget:
            limited = True
            continue
        removed = edit.contract(a, b, point)
        if not removed:
            continue
        contractions += 1
        remaining -= removed
        # The correspondence can cross old triangle boundaries. Charge
        # every surviving face for the worst history in the entire patch.
        face_error[patch] = prior + step
        quadrics[a] += quadrics[b]
        version[a] += 1
        version[b] += 1
        nb = np.fromiter(edit.neighbors[a], dtype=np.int64)
        enqueue(np.column_stack((np.minimum(a, nb), np.maximum(a, nb))))

    result = edit.export() if contractions else mesh
    reason = ("target_reached" if remaining <= target else
              "error_budget_limited" if limited else "topology_guard")
    return result, reason, contractions, float(face_error.max(initial=0.0))
