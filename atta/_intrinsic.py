"""Cotangent finite elements and the vector heat logarithmic map."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-30)


def _phase(z):
    return z / np.maximum(np.abs(z), 1e-300)


def _dot(x, y):
    return np.einsum("...i,...i->...", x, y)


class CotangentMesh:
    """One assembly for curvature, heat flow and the screened biharmonic fit."""

    def __init__(self, verts, faces):
        self.verts, self.faces = verts, faces
        n = len(verts)
        tri = verts[faces]
        forward = tri[:, [1, 2, 0]] - tri
        backward = tri[:, [2, 0, 1]] - tri
        cross = np.cross(forward[:, 0], backward[:, 0])
        twice_area = np.linalg.norm(cross, axis=1)
        self.areas = twice_area * 0.5
        self.fn = _unit(cross)
        normals = np.zeros((n, 3))
        for col in faces.T:
            np.add.at(normals, col, cross)
        self.vn = _unit(normals)
        self.vn[~np.any(self.vn, axis=1), 2] = 1
        self.mass = np.bincount(faces.ravel(), np.repeat(self.areas / 3, 3), minlength=n)
        dots = _dot(forward, backward)
        self.angles = np.arctan2(twice_area[:, None], dots)
        cot = np.divide(dots, twice_area[:, None], out=np.zeros_like(dots),
                        where=twice_area[:, None] > 0)
        a, b = faces.ravel(), faces[:, [1, 2, 0]].ravel()
        key = np.minimum(a, b) * n + np.maximum(a, b)
        keys, eid, count = np.unique(key, return_inverse=True, return_counts=True)
        self.i, self.j = np.divmod(keys, n)
        self.boundary = np.zeros(n, dtype=bool)
        self.boundary[self.i[count == 1]] = True
        self.boundary[self.j[count == 1]] = True
        self.halfedge = (eid + (a > b) * len(keys)).reshape(-1, 3)
        self.weights = 0.5 * np.bincount(eid, cot[:, [2, 0, 1]].ravel())
        self.L = self.stiffness(self.weights)

    def adjacency(self, weights):
        return sparse.csr_matrix((np.r_[weights, weights.conj()],
                                  (np.r_[self.i, self.j], np.r_[self.j, self.i])),
                                 shape=(len(self.verts),) * 2)

    def stiffness(self, weights):
        adj = self.adjacency(weights)
        return sparse.diags(np.asarray(adj.sum(axis=1)).ravel()) - adj

    def curvatures(self):
        area = np.maximum(self.mass, 1e-30)
        mean = 0.5 * _dot(self.L @ (self.verts - self.verts[0]), self.vn) / area
        defect = 2 * np.pi - np.bincount(self.faces.ravel(), self.angles.ravel(),
                                         minlength=len(area))
        gaussian = np.where(self.boundary | (self.mass == 0), 0., defect / area)
        return {"H": mean, "K": gaussian, "dual_area": self.mass,
                "vertex_normals": self.vn, "face_normals": self.fn,
                "face_areas": self.areas, "is_boundary": self.boundary}


def _edge_directions(g, x, y):
    """Flatten each vertex fan by rescaling its corner angles to a full turn.

    Use directed edge indices for both real and exterior halfedges. Prefix
    sums around the fans use pointer doubling, simultaneously on all vertices.
    Open fans start on a boundary edge and retain their physical opening.
    """
    i, j = np.r_[g.i, g.j], np.r_[g.j, g.i]
    m = len(i)
    edge = g.verts[j] - g.verts[i]
    projected = _phase(_dot(edge, x[i]) + 1j * _dot(edge, y[i]))
    outgoing = g.halfedge.ravel()
    incoming = (g.halfedge[:, [2, 0, 1]].ravel() + m // 2) % m
    total = np.bincount(g.faces.ravel(), g.angles.ravel(), minlength=len(x))
    scale = np.where(g.boundary, 1., 2 * np.pi / np.maximum(total, 1e-30))
    prev = np.arange(m)
    angle = np.zeros(m)
    prev[incoming] = outgoing
    angle[incoming] = g.angles.ravel() * scale[i[incoming]]
    # Break one cycle at each interior vertex. Only relative angles matter.
    root = np.full(len(x), m)
    np.minimum.at(root, i, np.arange(m))
    cut = root[~g.boundary & (root != m)]
    prev[cut], angle[cut] = cut, 0.
    for _ in range(int(np.bincount(i).max()).bit_length()):
        angle += angle[prev]
        prev = prev[prev]
    # Align the arbitrary polar zero with the embedding's tangent frame.
    intrinsic = np.exp(1j * angle)
    align = np.zeros(len(x), dtype=complex)
    np.add.at(align, i, projected * intrinsic.conj())
    valid = (prev == prev[prev]) & (np.abs(align[i]) > 1e-10)
    return np.where(valid, intrinsic * _phase(align[i]), projected)


def _radial_source(g, directions, delta):
    """Integrated radial impulse (Sharp et al. 2019, Appendix A).

    Express the two neighboring hat-function moments in their own edge
    frames. The center moment follows from partition of unity. Barycentric
    weights superpose the impulses for a source inside a triangle or edge.
    """
    f, k = np.nonzero(delta[g.faces])
    i, j, l = g.faces[f, k], g.faces[f, (k + 1) % 3], g.faces[f, (k + 2) % 3]
    m = len(g.i)
    ij, li = g.halfedge[f, k], g.halfedge[f, (k + 2) % 3]
    ji, il = (ij + m) % (2 * m), (li + m) % (2 * m)
    theta = g.angles[f, k]
    moment = 1 - theta * np.cos(theta) / np.maximum(np.sin(theta), 1e-15)
    a = delta[i] * (theta + 1j * moment) / (2 * np.linalg.norm(g.verts[j] - g.verts[i], axis=1))
    b = delta[i] * (theta - 1j * moment) / (2 * np.linalg.norm(g.verts[l] - g.verts[i], axis=1))
    rhs = np.zeros(len(delta), dtype=complex)
    np.add.at(rhs, j, -directions[ji] * a)
    np.add.at(rhs, l, -directions[li] * b)
    np.add.at(rhs, i, -directions[ij] * a - directions[il] * b)
    return rhs


def _factor(A):
    return splu(A.tocsc(), permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True})


def vector_heat_log(g, seed, bary, center, e1, e2, n0, normals, smooth_iters):
    """Return intrinsic log coordinates and a parallel-transported unit axis."""
    v, i, j = g.verts, g.i, g.j
    lengths = np.linalg.norm(v[j] - v[i], axis=1)
    # Use the mesh scale local to the patch. Clamping *assembled* negative
    # weights keeps the connection energy nonnegative on non-Delaunay edges.
    t = 3.0 * float(np.mean(lengths)) ** 2
    w = np.maximum(g.weights, 0.)
    adj = g.adjacency(np.ones_like(w))
    n = normals
    for _ in range(max(0, int(smooth_iters))):
        n = _unit(n + 0.5 * (adj @ n))
    x = e1 - (n @ e1)[:, None] * n
    bad = np.linalg.norm(x, axis=1) < 1e-8
    x[bad] = np.cross(e2, n[bad])
    x = _unit(x)
    y = np.cross(n, x)
    directions = _edge_directions(g, x, y)
    ij, ji = np.split(directions, 2)
    # The rotation from frame j to frame i identifies the two directed
    # representations of their common edge, with opposite signs.
    rotation = -ij * ji.conj()
    diag = np.bincount(np.r_[i, j], np.tile(w, 2), minlength=len(v))
    mass = np.maximum(g.mass, np.finfo(float).eps * t)
    D = sparse.diags(mass + t * diag)
    delta = np.zeros(len(v))
    delta[seed] = bary
    heat = _factor(D - t * g.adjacency(w)).solve(delta)
    horizontal = e1 - (n[seed] + n0) * ((n[seed] @ e1) / np.maximum(1 + n[seed] @ n0, 1e-12))[:, None]
    H0 = np.zeros(len(v), dtype=complex)
    H0[seed] = bary * (_dot(horizontal, x[seed]) + 1j * _dot(horizontal, y[seed]))
    R0 = _radial_source(g, directions, delta)
    connection = _factor(D - t * g.adjacency(w * rotation))
    H, R = connection.solve(np.column_stack((H0, R0))).T
    H = _phase(H)
    H[np.abs(H) < 0.5] = 1.
    tangent = H.real[:, None] * x + H.imag[:, None] * y
    tangent -= _dot(tangent, normals)[:, None] * normals
    tangent = _unit(tangent)

    # On a developable patch the transported coframe is integrable. Its
    # Poisson primitive recovers both coordinates exactly, avoiding angular
    # sampling bias near the source. A residual check excludes periodic
    # strips (a flat connection need not have a single-valued primitive).
    start, end = ij * H[i].conj(), -ji * H[j].conj()
    if np.max(np.abs(start - end)) < 1e-7:
        step = 0.5 * lengths * (start + end)
        div = np.zeros(len(v), dtype=complex)
        np.add.at(div, j, g.weights * step)
        np.add.at(div, i, -g.weights * step)
        free = np.arange(len(v)) != seed[np.argmax(bary)]
        xy = np.zeros((len(v), 2))
        xy[free] = _factor(g.L[free][:, free]).solve(
            np.column_stack((div.real, div.imag))[free])
        xy -= bary @ xy[seed]
        flat = xy[:, 0] + 1j * xy[:, 1]
        if np.max(np.abs(flat[j] - flat[i] - step)) < 1e-6 * np.mean(lengths):
            return xy, np.linalg.norm(xy, axis=1), tangent

    # Negative scalar heat gradient in intrinsic edge coordinates supplies
    # the outward orientation and a fallback at zeros of vector diffusion.
    flux = w * (heat[i] - heat[j]) / lengths
    gradient = np.zeros(len(v), dtype=complex)
    np.add.at(gradient, i, flux * ij)
    np.add.at(gradient, j, -flux * ji)
    radial = _phase(np.where((R * gradient.conj()).real > 0, R, gradient))
    chord = np.linalg.norm(v - center, axis=1)
    radial[chord < 1e-12] = 0.
    angle = radial * H.conj()
    # Integrate the radial one-form with a Poisson solve, pinning the
    # source simplex to its exact within-face distances (no nullspace).
    dr = 0.5 * lengths * (ij * radial[i].conj() - ji * radial[j].conj()).real
    fixed = delta > 1e-10
    if np.count_nonzero(fixed) == 1:
        fixed |= adj @ fixed > 0
    free = ~fixed
    dist = chord.copy()
    if free.any():
        div = np.bincount(j, g.weights * dr, minlength=len(v)) - np.bincount(
            i, g.weights * dr, minlength=len(v))
        poisson = _factor(g.L[free][:, free])
        rhs = div[free] - g.L[free][:, fixed] @ chord[fixed]
        dist[free] = np.maximum(chord[free], poisson.solve(rhs))
    direct = (v - center) @ e1 + 1j * ((v - center) @ e2)
    angle = np.where((delta > 1e-10) | (np.abs(angle) < 0.5), _phase(direct), angle)
    uv = np.column_stack((angle.real, angle.imag)) * dist[:, None]
    return uv, dist, tangent
