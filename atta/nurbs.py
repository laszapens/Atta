# -*- coding: utf-8 -*-
"""Bounded rational tensor-product B-spline patches. Kernel lengths are metres.

No external NURBS implementation is copied here. Local Cox--de Boor basis
recurrence plus the rational quotient rule supplies first and second partials.
Tessellation is a conforming tensor grid, NOT a certified error-bound algorithm.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from ._polygons import earclip, edge_keys, edge_table, incident_pairs
from .errors import AttaError
from .mesh import Mesh, oriented, topology

__all__ = ["NURBSSurface", "tessellate", "stitch_nurbs_patches"]

# Hard ceilings apply even when callers ask for larger budgets. Arrays are
# preflighted before conversion/allocation; evaluator scratch is chunk-local.
MAX_CONTROL_POINTS = 65_536
MAX_AXIS_CONTROLS = 1_024
MAX_DEGREE = 8
MAX_VERTICES = 250_000
MAX_FACES = 500_000
MAX_EVALUATIONS = 2_000_000
MAX_BASIS_PRODUCTS = 64_000_000
CHUNK = 1_024
_EPS = np.finfo(np.float64).eps


def _bad(message, path, fix="pass finite numeric values with the documented shape"):
    raise AttaError("bad_arg", message, path=path, fix=fix)


def _budget(message, path):
    raise AttaError("nurbs_budget", message, path=path,
                    fix="reduce controls/sampling or use budgets within the hard limits")


def _integer(value, name, low, high):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        _bad(name + " must be an integer", name)
    try:
        finite = math.isfinite(value)
    except (OverflowError, TypeError):
        finite = False
    if not finite or value != int(value) or not low <= value <= high:
        _bad("%s must be an integer in [%d, %d]" % (name, low, high), name)
    return int(value)


def _positive(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        _bad(name + " must be a positive finite number", name)
    try:
        out = float(value)
    except (OverflowError, ValueError):
        _bad(name + " is not representable", name)
    if not math.isfinite(out) or out <= 0:
        _bad(name + " must be a positive finite number", name)
    return out


def _flag(value, name):
    if not isinstance(value, (bool, np.bool_)):
        _bad(name + " must be boolean", name)
    return bool(value)


def _array(value, name, shape=None, max_values=MAX_CONTROL_POINTS * 3):
    """Check nested container size/types BEFORE numpy makes a dense allocation."""
    visited = 0

    def inspect(x, depth=0):
        nonlocal visited
        visited += 1
        if visited > 2 * max_values + 16:
            _budget(name + " exceeds the input traversal budget", name)
        if isinstance(x, np.ndarray):
            if x.size > max_values:
                _budget(name + " exceeds the input allocation budget", name)
            if x.dtype.kind not in "iuf" or x.ndim + depth > 4:
                _bad(name + " must contain real numeric values", name)
            return x.shape, x.size
        if isinstance(x, (list, tuple)):
            if depth >= 4 or len(x) > max_values:
                _budget(name + " exceeds the input allocation budget", name)
            subshape, count = None, 0
            for item in x:
                sh, n = inspect(item, depth + 1)
                if subshape is not None and subshape != sh:
                    _bad(name + " must be rectangular", name)
                subshape = sh
                count += n
                if count > max_values:
                    _budget(name + " exceeds the input allocation budget", name)
            return (len(x),) + (subshape or ()), count
        if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)):
            _bad(name + " must contain real numbers, not strings/bools/objects", name)
        return (), 1

    actual, _ = inspect(value)
    if shape is not None and actual != shape:
        _bad("%s must have shape %r, got %r" % (name, shape, actual), name)
    try:
        arr = np.array(value, dtype=np.float64, copy=True)
    except (ValueError, TypeError, OverflowError) as exc:
        _bad(name + " cannot be represented as float64: " + str(exc), name)
    if not np.isfinite(arr).all():
        _bad(name + " contains NaN or infinity", name)
    return arr


def _knots(value, count, degree, name):
    if value is None:
        interior = np.arange(1, count - degree, dtype=np.float64) / (count - degree)
        knots = np.concatenate((np.zeros(degree + 1), interior, np.ones(degree + 1)))
    else:
        knots = _array(value, name, (count + degree + 1,), max_values=MAX_AXIS_CONTROLS + MAX_DEGREE + 1)
    if np.any(knots[1:] < knots[:-1]):
        _bad(name + " must be nondecreasing", name)
    lo, hi = float(knots[degree]), float(knots[count])
    with np.errstate(over="ignore", invalid="ignore"):
        span = hi - lo
        normalized = (knots - lo) / span if span > 0 else knots.copy()
    if not math.isfinite(span) or span <= 0 or not np.isfinite(normalized).all():
        _bad(name + " must have a finite, positive active domain", name)
    unique, multiplicity = np.unique(knots, return_counts=True)
    if np.any(multiplicity > degree + 1) or np.any(multiplicity[(unique > lo) & (unique < hi)] > degree):
        _bad(name + " has excessive knot multiplicity (discontinuous patches unsupported)", name,
             "use endpoint multiplicity <= degree+1 and interior multiplicity <= degree")
    active = np.unique(normalized[degree:count + 1])
    if np.any(np.diff(active) < 64 * _EPS):
        _bad(name + " has numerically unresolved knot spans", name,
             "separate active knot spans by at least 64 machine eps relative to the domain")
    return knots, normalized, (lo, hi), span


def _basis(t, degree, count, x, derivative):
    """Nonzero basis values/derivatives only, at paired normalized parameters.

    Right-hand spans at interior knots; left-hand at the final active endpoint.
    The saved degree-(p-1) basis uses the SAME span as degree p.
    """
    span = np.clip(np.searchsorted(t, x, side="right") - 1, degree, count - 1)
    # At a non-clamped endpoint, the last active span can precede count-1.
    endpoint_span = max(degree, min(count - 1, int(np.searchsorted(t, 1.0, side="left")) - 1))
    span = np.where(x == 1.0, endpoint_span, span)
    n = len(x)
    b = np.zeros((n, degree + 1))
    b[:, 0] = 1.0
    left, right = np.zeros_like(b), np.zeros_like(b)
    for j in range(1, degree + 1):
        if derivative and j == degree:
            lower = b[:, :j].copy()
        if derivative == 2 and j == degree - 1:
            lower2 = b[:, :j].copy()
        left[:, j] = x - t[span + 1 - j]
        right[:, j] = t[span + j] - x
        saved = np.zeros(n)
        for r in range(j):
            denom = right[:, r + 1] + left[:, j - r]
            temp = np.divide(b[:, r], denom, out=np.zeros(n), where=denom != 0)
            b[:, r] = saved + right[:, r + 1] * temp
            saved = left[:, j - r] * temp
        b[:, j] = saved
    ids = span[:, None] - degree + np.arange(degree + 1)[None, :]

    def differentiate(indices, d, previous):
        # Contributions of N_(i,d-1) to the two adjacent degree-d derivatives.
        delta = t[indices[:, 1:] + d] - t[indices[:, 1:]]
        term = np.divide(d * previous, delta, out=np.zeros_like(previous), where=delta != 0)
        out = np.zeros(indices.shape)
        out[:, 1:] += term
        out[:, :-1] -= term
        return out

    db = differentiate(ids, degree, lower) if derivative else None
    ddb = None
    if derivative == 2:
        ddb = (differentiate(ids, degree, differentiate(ids[:, 1:], degree - 1, lower2))
               if degree > 1 else np.zeros_like(b))
    return ids, b, db, ddb


def _boehm(net, knots, degree, value):
    """Insert one knot into axis zero of a homogeneous control net."""
    k = int(np.searchsorted(knots, value, side="right")) - 1
    multiplicity = int(np.count_nonzero(knots == value))
    i = np.arange(k - degree + 1, k - multiplicity + 1)
    alpha = ((value - knots[i]) / (knots[i + degree] - knots[i]))[:, None, None]
    blended = (1 - alpha) * net[i - 1] + alpha * net[i]
    return (np.concatenate((net[:k - degree + 1], blended, net[k - multiplicity:])),
            np.insert(knots, k + 1, value))


class NURBSSurface:
    """A positive-weight, continuous rational tensor-product spline patch.

    ``control_points[u][v][xyz]`` are in metres. Knots and evaluation arguments
    are dimensionless and retain their original domain. Default knots are open
    clamped uniform; omitted weights give a polynomial B-spline. Degrees 1..8.
    Evaluation broadcasts u and v as *paired* coordinates, not an outer grid.
    """
    def __init__(self, control_points, *, weights=None, degree_u=None, degree_v=None,
                 knots_u=None, knots_v=None):
        cp = _array(control_points, "control_points")
        if cp.ndim != 3 or cp.shape[2] != 3 or min(cp.shape[:2]) < 2:
            _bad("control_points must have shape (nu>=2,nv>=2,3)", "control_points")
        nu, nv, _ = cp.shape
        if max(nu, nv) > MAX_AXIS_CONTROLS or nu * nv > MAX_CONTROL_POINTS:
            _budget("control net exceeds the control point budget", "control_points")
        pu = min(3, nu - 1) if degree_u is None else _integer(degree_u, "degree_u", 1, MAX_DEGREE)
        pv = min(3, nv - 1) if degree_v is None else _integer(degree_v, "degree_v", 1, MAX_DEGREE)
        if pu >= nu or pv >= nv:
            _bad("degree must be smaller than its axis control count", "degree")
        w = np.ones((nu, nv)) if weights is None else _array(weights, "weights", (nu, nv), MAX_CONTROL_POINTS)
        if np.any(w <= 0):
            _bad("weights must be strictly positive", "weights")
        w /= float(w.max())  # rational invariance to a global weight scale
        if float(w.min()) < 1e-12:
            _bad("weight ratio exceeds 1e12; rational denominator is ill-conditioned", "weights",
                 "use positive weights with max(weights)/min(weights) <= 1e12")
        ku, tu, du, su = _knots(knots_u, nu, pu, "knots_u")
        kv, tv, dv, sv = _knots(knots_v, nv, pv, "knots_v")
        self.origin = cp[0, 0].copy()
        with np.errstate(over="ignore", invalid="ignore"):
            local = cp - self.origin
        if not np.isfinite(local).all():
            _bad("control point extent overflows float64", "control_points")
        self.scale = float(np.max(np.abs(local)))
        if self.scale == 0:
            _bad("control net has zero extent", "control_points")
        self._local = local / self.scale
        self._homogeneous = np.concatenate((self._local * w[..., None], w[..., None]), axis=2)
        self._homogeneous.setflags(write=False)
        self.control_points, self.weights = cp, w
        self.degree_u, self.degree_v = pu, pv
        self.knots_u, self.knots_v = ku, kv
        self.domain_u, self.domain_v = du, dv
        self._tu, self._tv, self._su, self._sv = tu, tv, su, sv
        for a in (self.origin, self._local, cp, w, ku, kv, tu, tv):
            a.setflags(write=False)

    def _parameters(self, u, v, max_evaluations, products=1):
        cap = _integer(max_evaluations, "max_evaluations", 1, MAX_EVALUATIONS)
        a = _array(u, "u", max_values=cap)
        b = _array(v, "v", max_values=cap)
        try:
            shape = np.broadcast_shapes(a.shape, b.shape)
        except ValueError:
            _bad("u and v must have broadcast-compatible shapes", "parameters")
        count = math.prod(shape)
        if count > cap or count * products * (self.degree_u + 1) * (self.degree_v + 1) > MAX_BASIS_PRODUCTS:
            _budget("evaluation exceeds paired-sample/work budget", "parameters")
        if np.any(a < self.domain_u[0]) or np.any(a > self.domain_u[1]):
            _bad("u is outside the active knot domain", "u")
        if np.any(b < self.domain_v[0]) or np.any(b > self.domain_v[1]):
            _bad("v is outside the active knot domain", "v")
        a, b = np.broadcast_arrays(a, b)
        return ((a - self.domain_u[0]) / self._su).ravel(), ((b - self.domain_v[0]) / self._sv).ravel(), shape

    def _evaluate_normalized(self, u, v, derivative=False):
        n = len(u)
        result = np.empty((n, 3))
        if derivative:
            du, dv = np.empty_like(result), np.empty_like(result)
        if derivative == 2:
            duu, duv, dvv = (np.empty_like(result) for _ in range(3))
        nu, nv = self.weights.shape
        for start in range(0, n, CHUNK):
            sl = slice(start, min(n, start + CHUNK))
            iu, bu, dbu, ddu = _basis(self._tu, self.degree_u, nu, u[sl], derivative)
            iv, bv, dbv, ddv = _basis(self._tv, self.degree_v, nv, v[sl], derivative)
            w = self.weights[iu[:, :, None], iv[:, None, :]]
            cp = self._local[iu[:, :, None], iv[:, None, :]]

            def partial(a, b):
                coeff = a[:, :, None] * b[:, None, :] * w
                return np.einsum("bij,bijk->bk", coeff, cp), coeff.sum(axis=(1, 2))[:, None]

            num, den = partial(bu, bv)
            p = result[sl] = num / den
            if derivative:
                xu, wu = partial(dbu, bv)
                xv, wv = partial(bu, dbv)
                du[sl] = (xu - p * wu) / den
                dv[sl] = (xv - p * wv) / den
            if derivative == 2:
                xuu, wuu = partial(ddu, bv)
                xuv, wuv = partial(dbu, dbv)
                xvv, wvv = partial(bu, ddv)
                duu[sl] = (xuu - p * wuu - 2 * du[sl] * wu) / den
                duv[sl] = (xuv - p * wuv - du[sl] * wv - dv[sl] * wu) / den
                dvv[sl] = (xvv - p * wvv - 2 * dv[sl] * wv) / den
        values = (result, du, dv) if derivative else (result,)
        if derivative == 2:
            values += (duu, duv, dvv)
        if not all(np.isfinite(a).all() for a in values):
            _bad("spline evaluation became non-finite", "parameters", "reduce knot/weight conditioning")
        return values if derivative else result

    def evaluate(self, u, v, *, max_evaluations=MAX_EVALUATIONS):
        """Positions in metres with shape broadcast(u,v).shape + (3,)."""
        a, b, shape = self._parameters(u, v, max_evaluations)
        with np.errstate(over="ignore", invalid="ignore"):
            result = self._evaluate_normalized(a, b) * self.scale + self.origin
        if not np.isfinite(result).all():
            _bad("world positions overflow float64", "control_points")
        return result.reshape(shape + (3,))

    def derivatives(self, u, v, *, max_evaluations=MAX_EVALUATIONS):
        """Return analytic (dS/du,dS/dv), per ORIGINAL knot parameter unit."""
        a, b, shape = self._parameters(u, v, max_evaluations, products=3)
        _, du, dv = self._evaluate_normalized(a, b, True)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            du = (du * self.scale) / self._su
            dv = (dv * self.scale) / self._sv
        if not np.isfinite(du).all() or not np.isfinite(dv).all():
            _bad("derivatives overflow float64", "parameters", "rescale the knot parameter domain")
        return du.reshape(shape + (3,)), dv.reshape(shape + (3,))

    def second_derivatives(self, u, v, *, max_evaluations=MAX_EVALUATIONS):
        """Analytic (Suu, Suv, Svv) per original knot parameter units."""
        a, b, shape = self._parameters(u, v, max_evaluations, products=6)
        _, _, _, uu, uv, vv = self._evaluate_normalized(a, b, 2)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            values = (uu * self.scale / self._su / self._su,
                      uv * self.scale / self._su / self._sv,
                      vv * self.scale / self._sv / self._sv)
        if not all(np.isfinite(x).all() for x in values):
            _bad("second derivatives overflow float64", "parameters", "rescale the knot domain")
        return tuple(x.reshape(shape + (3,)) for x in values)

    def insert_knot_u(self, u, times=1):
        """Return an equivalent patch after inserting the u knot by Boehm refinement."""
        return self._insert_knot(0, u, times)

    def insert_knot_v(self, v, times=1):
        """Return an equivalent patch after inserting the v knot by Boehm refinement."""
        return self._insert_knot(1, v, times)

    def _insert_knot(self, axis, value, times):
        name = "uv"[axis]
        degree = (self.degree_u, self.degree_v)[axis]
        knots = (self.knots_u, self.knots_v)[axis]
        lo, hi = (self.domain_u, self.domain_v)[axis]
        val = float(_array(value, name, (), max_values=1))
        times = _integer(times, "times", 1, MAX_DEGREE + 1)
        if not lo <= val <= hi:
            _bad("knot is outside the active domain", name)
        limit = degree + int(val == lo or val == hi)
        if times + np.count_nonzero(knots == val) > limit:
            _bad("insertion would exceed knot multiplicity", name, "insert fewer copies")
        count = self.weights.shape[axis] + times
        if count > MAX_AXIS_CONTROLS or count * self.weights.shape[1-axis] > MAX_CONTROL_POINTS:
            _budget("refined control net exceeds the control point budget", "control_points")
        net = self._homogeneous.swapaxes(0, axis)
        for _ in range(times):
            net, knots = _boehm(net, knots, degree, val)
        net = net.swapaxes(0, axis)
        cp = self.origin + self.scale * (net[..., :3] / net[..., 3:])
        return NURBSSurface(cp, weights=net[..., 3], degree_u=self.degree_u, degree_v=self.degree_v,
                            knots_u=self.knots_u if axis else knots,
                            knots_v=knots if axis else self.knots_v)

    def closest_param(self, point, *, initial=None, tol=1e-12, max_iter=40):
        """Project a point in metres onto the bounded patch, returning (u, v).

        Damped Newton steps minimize squared distance in normalized coordinates.
        The grid seed can be overridden for a particular branch of a folded patch.
        This is a local projection, with no global minimum guarantee.
        """
        point = _array(point, "point", (3,), max_values=3)
        tol = _positive(tol, "tol")
        steps = _integer(max_iter, "max_iter", 1, 100)
        goal = (point - self.origin) / self.scale
        if not np.isfinite(goal).all():
            _bad("point outside representable local range", "point")
        if initial is None:
            def seeds(t, p, n):
                return np.unique(np.r_[t[p:n + 1], np.linspace(0, 1, 17)])

            u = seeds(self._tu, self.degree_u, len(self.weights))
            v = seeds(self._tv, self.degree_v, self.weights.shape[1])
            dist = np.linalg.norm(_grid_positions(self, u, v) - goal, axis=2)
            i, j = np.unravel_index(np.argmin(dist), dist.shape)
            x = np.array([u[i], v[j]])
        else:
            u, v = _array(initial, "initial", (2,), max_values=2)
            a, b, _ = self._parameters(u, v, 1)
            x = np.array([a[0], b[0]])

        for _ in range(steps):
            p, du, dv, uu, uv, vv = self._evaluate_normalized(x[:1], x[1:], 2)
            residual = p[0] - goal
            jac = np.vstack((du, dv))
            grad = jac @ residual
            free = ~(((x == 0) & (grad > 0)) | ((x == 1) & (grad < 0)))
            if not free.any():
                break
            h = np.vstack((uu, uv, vv)) @ residual
            hessian = jac @ jac.T + h[[[0, 1], [1, 2]]]
            hf = hessian[np.ix_(free, free)]
            step = np.zeros(2)
            if np.linalg.eigvalsh(hf)[0] > 0:
                step[free] = np.linalg.solve(hf, -grad[free])
            else:
                step[free] = np.linalg.lstsq(jac[free].T, -residual, rcond=None)[0]
            if np.linalg.norm(step) <= tol:
                break
            # Batch trial evaluations for a backtracking line search.
            trials = np.clip(x + (0.5 ** np.arange(12))[:, None] * step, 0, 1)
            distances = np.linalg.norm(self._evaluate_normalized(*trials.T) - goal, axis=1)
            k = np.argmin(distances)
            if distances[k] >= np.linalg.norm(residual):
                break
            x = trials[k]
        return tuple(float(np.clip(domain[0] + t * scale, *domain)) for t, domain, scale in
                     zip(x, (self.domain_u, self.domain_v), (self._su, self._sv)))

    def normal(self, u, v, *, max_evaluations=MAX_EVALUATIONS):
        """Unit dS/du cross dS/dv; singular/near-parallel tangents fail clearly."""
        a, b, shape = self._parameters(u, v, max_evaluations, products=3)
        _, du, dv = self._evaluate_normalized(a, b, True)
        # Per-tangent rescaling avoids area underflow on microscopic geometry.
        au, av = np.max(np.abs(du), axis=1), np.max(np.abs(dv), axis=1)
        if np.any(au == 0) or np.any(av == 0):
            raise AttaError("nurbs_singular", "surface normal is undefined", path="parameters",
                            fix="remove collapsed control rows/columns or avoid singular parameters")
        du, dv = du / au[:, None], dv / av[:, None]
        cross = np.cross(du, dv)
        length = np.linalg.norm(cross, axis=1)
        if np.any(length <= 64 * _EPS * np.linalg.norm(du, axis=1) * np.linalg.norm(dv, axis=1)):
            raise AttaError("nurbs_singular", "surface tangents are parallel", path="parameters",
                            fix="use a regular nondegenerate patch")
        return (cross / length[:, None]).reshape(shape + (3,))


# Correspondence samples on each triangle and all four boundary edges. The
# diagonal is 00->11; a point (a,b) has barycentric weights (1-a,a-b,b) if a>=b.
_PROBES = ((0.5, 0.0), (0.5, 1.0), (0.0, 0.5), (1.0, 0.5), (0.5, 0.5),
           (2 / 3, 1 / 3), (1 / 3, 2 / 3), (0.25, 0.25), (0.75, 0.75))


def _axis_grid(knots, degree, count, samples):
    active = np.unique(knots[degree:count + 1])
    # Budget already checked by the caller before constructing these arrays.
    return np.concatenate([np.linspace(a, b, samples)[:-1]
                           for a, b in zip(active[:-1], active[1:])] + [active[-1:]])


def _axis_basis(knots, degree, count, x, derivatives=False):
    """Compact M x count matrix with exactly degree+1 entries per row."""
    from scipy.sparse import csr_matrix

    width = degree + 1
    ids = np.empty((len(x), width), dtype=np.int32)
    basis = np.empty(ids.shape)
    if derivatives:
        db = np.empty_like(basis)
    for start in range(0, len(x), CHUNK):
        sl = slice(start, start + CHUNK)
        ids[sl], basis[sl], local_derivative, _ = _basis(knots, degree, count, x[sl], derivatives)
        if derivatives:
            db[sl] = local_derivative
    ptr = np.arange(len(x) + 1, dtype=np.int32) * width

    def matrix(data):
        return csr_matrix((data.ravel(), ids.ravel(), ptr), shape=(len(x), count))

    return (matrix(basis), matrix(db)) if derivatives else matrix(basis)


def _tensor_work(surface, x, y):
    """Conservative charge for one homogeneous grid, including the intermediate."""
    nu, nv = surface.weights.shape
    pu, pv = surface.degree_u + 1, surface.degree_v + 1
    if x * nv <= y * nu:
        products = x * nv * pu + x * y * pv
    else:
        products = y * nu * pv + x * y * pu
    # Retain the original support ceiling even when separability saves work.
    return max(products, x * y * pu * pv)


def _contract(net, u, v):
    """Sparse B_u P^w B_v^T with the smaller intermediate contracted first."""
    if u.shape[0] * v.shape[1] > v.shape[0] * u.shape[1]:
        return _contract(net.transpose(1, 0, 2), v, u).transpose(1, 0, 2)
    tmp = (u @ net.reshape(u.shape[1], -1)).reshape(u.shape[0], v.shape[1], 4)
    out = v @ tmp.transpose(1, 0, 2).reshape(v.shape[1], -1)
    return out.reshape(v.shape[0], u.shape[0], 4).transpose(1, 0, 2)


def _project(net, u, v):
    h = _contract(net, u, v)
    return h[..., :3] / h[..., 3:]


def _grid_positions(surface, u, v):
    """Normalized positions at the Cartesian product of two parameter axes."""
    nu, nv = surface.weights.shape
    count = len(u) * len(v)
    if count > MAX_EVALUATIONS or _tensor_work(surface, len(u), len(v)) > MAX_BASIS_PRODUCTS:
        _budget("tensor grid exceeds evaluation budget", "parameters")
    bu = _axis_basis(surface._tu, surface.degree_u, nu, u)
    bv = _axis_basis(surface._tv, surface.degree_v, nv, v)
    return _project(surface._homogeneous, bu, bv)


def _refine_grid(surface, u, v, previous):
    """Keep the old Cartesian block, evaluating just the two missing strips.

    Each vertex stores its ideal local position and two normalized tangents.
    The corresponding 1D rows are reused when a strip crosses an old grid line.
    """
    from scipy.sparse import vstack

    def extend(axis, t, degree, count, old):
        if old is None:
            return _axis_basis(t, degree, count, axis, True), np.arange(len(axis)), np.empty(0, int)
        old_axis, old_basis = old
        kept = np.searchsorted(axis, old_axis)
        mask = np.ones(len(axis), dtype=bool)
        mask[kept] = False
        new = np.flatnonzero(mask)
        if not len(new):
            return old_basis, new, kept
        added = _axis_basis(t, degree, count, axis[new], True)
        order = np.argsort(np.r_[kept, new])
        return tuple(vstack(pair, format="csr")[order] for pair in zip(old_basis, added)), new, kept

    nu, nv = surface.weights.shape
    bu, iu, ku = extend(u, surface._tu, surface.degree_u, nu, previous[0] if previous else None)
    bv, iv, kv = extend(v, surface._tv, surface.degree_v, nv, previous[1] if previous else None)
    values = np.empty((len(u), len(v), 3, 3))
    if previous:
        values[np.ix_(ku, kv)] = previous[2]
    net = surface._homogeneous

    def fill(i, j, a, b):
        if not len(i) or not len(j):
            return
        h = _contract(net, a[0], b[0])
        pos = h[..., :3] / h[..., 3:]
        block = np.ix_(i, j)
        values[block + (0,)] = pos
        for k, (x, y) in enumerate(((a[1], b[0]), (a[0], b[1])), 1):
            d = _contract(net, x, y)
            values[block + (k,)] = (d[..., :3] - pos * d[..., 3:]) / h[..., 3:]

    fill(iu, np.arange(len(v)), tuple(x[iu] for x in bu), bv)
    if len(ku) and len(iv):
        fill(ku, iv, tuple(x[ku] for x in bu), tuple(y[iv] for y in bv))
    return (u, bu), (v, bv), values


def _span_flatness(net, knots, degree):
    """Extract homogeneous Bezier controls for each nonzero span.

    Evaluate the de Boor blossom at p+1 multisets of the two endpoints.
    Row j uses j right endpoints and p-j left endpoints. This gives the
    same control polygon as repeated knot insertion without growing a
    full tensor control net (particularly important for degree eight).
    """
    spans = np.flatnonzero(np.diff(knots[degree:len(net) + 1]) > 0) + degree
    width = degree + 1
    batch = max(1, MAX_CONTROL_POINTS // (width * net.shape[1]))
    errors = np.empty(len(spans))
    for start in range(0, len(spans), batch):
        idx = slice(start, start + batch)
        k = spans[idx]
        ctrl = k[:, None] - degree + np.arange(width)
        coef = np.zeros((len(k), width, width))
        coef[:, :, 0] = 1
        for level in range(1, width):
            right = k[:, None] + np.arange(1, level + 1)
            lower = knots[right - level]
            t = knots[k[:, None] + (np.arange(width) >= level)]
            alpha = (t[:, :, None] - lower[:, None]) / (knots[right] - lower)[:, None]
            term = coef[:, :, :level] * alpha
            coef[:, :, :level] -= term
            coef[:, :, 1:level+1] += term
        bez = np.einsum("bij,bjkc->bikc", coef, net[ctrl])
        xyz, w = bez[..., :3], bez[..., 3:]
        # Compare with the endpoint chord in homogeneous coordinates.
        # Elevate X and form W * chord in the same degree-(p+1) basis.
        f = np.arange(1, width)[None, :, None, None] / width
        left = xyz[:, 1:] - w[:, 1:] * (xyz[:, :1] / w[:, :1])
        right = xyz[:, :-1] - w[:, :-1] * (xyz[:, -1:] / w[:, -1:])
        diff = ((1 - f) * left + f * right) / ((1 - f) * w[:, 1:] + f * w[:, :-1])
        errors[idx] = np.linalg.norm(diff, axis=3).max(axis=(1, 2))
    return np.r_[knots[spans], 1.0], errors


def _bezier_flatness(axis, knots, degree, pos, tangent, spans):
    """Directional deviation estimate from the cubic Hermite Bezier controls.

    The two interior controls differ from a straight cubic's by (h*D-chord)/3.
    Their Bernstein weights sum to at most 3/4. These controls are exact for
    polynomial spans through degree three and a local proxy otherwise.
    """
    h = np.diff(axis)[:, None, None]
    chord = np.diff(pos, axis=0)
    left = np.linalg.norm(h * tangent[:-1] - chord, axis=2)
    right = np.linalg.norm(h * tangent[1:] - chord, axis=2)
    # At a C0 knot the cached derivative belongs to the following span.
    distinct, counts = np.unique(knots, return_counts=True)
    breaks = distinct[(counts >= degree) & (distinct > 0) & (distinct < 1)]
    right[np.isin(axis[1:], breaks)] = 0
    estimate = 0.25 * np.maximum(left, right).max(axis=1)
    if spans is not None:
        # Supplement endpoint jets on rational/higher-order spans. Quadratic
        # decay under bisection is an estimate, not a certified subspan bound.
        breaks, deviations = spans
        idx = np.searchsorted(breaks, axis[:-1], side="right") - 1
        relative = np.diff(axis) / np.diff(breaks)[idx]
        estimate = np.maximum(estimate, deviations[idx] * relative**2)
    return estimate


def _sample_error(surface, grid, positions, spans):
    """All nine correspondences, sharing edge probes across neighbouring cells."""
    (u, (bu, _)), (v, (bv, _)), values = grid
    p00, p10 = positions[:-1, :-1], positions[1:, :-1]
    p01, p11 = positions[:-1, 1:], positions[1:, 1:]
    for a, b in ((p10 - p00, p11 - p00), (p11 - p00, p01 - p00)):
        sa = np.max(np.abs(a), axis=2, keepdims=True)
        sb = np.max(np.abs(b), axis=2, keepdims=True)
        if np.any(sa == 0) or np.any(sb == 0):
            raise AttaError("nurbs_singular", "tessellation has collapsed edges", path="control_points",
                            fix="remove singularities or increase initial sampling")
        if np.any(np.linalg.norm(np.cross(a / sa, b / sb), axis=2) <= 64 * _EPS):
            raise AttaError("nurbs_singular", "tessellation contains degenerate triangles", path="control_points",
                            fix="use a regular patch or increase initial sampling")

    def probe_bases(axis, knots, degree, count, fractions):
        params = axis[:-1] + np.asarray(fractions)[:, None] * np.diff(axis)
        bases = _axis_basis(knots, degree, count, params.ravel())
        width = len(axis) - 1
        return {f: bases[i*width:(i+1)*width] for i, f in enumerate(fractions)}

    nu, nv = surface.weights.shape
    us = probe_bases(u, surface._tu, surface.degree_u, nu, [a for a, _ in _PROBES[4:]])
    vs = probe_bases(v, surface._tv, surface.degree_v, nv, [b for _, b in _PROBES[4:]])
    net = surface._homogeneous
    eu = np.linalg.norm(_project(net, us[0.5], bv) - 0.5 * (positions[:-1] + positions[1:]), axis=2)
    ev = np.linalg.norm(_project(net, bu, vs[0.5]) - 0.5 * (positions[:, :-1] + positions[:, 1:]), axis=2)
    cell = np.maximum(np.maximum(eu[:, :-1], eu[:, 1:]), np.maximum(ev[:-1], ev[1:]))
    for a, b in _PROBES[4:]:
        exact = _project(net, us[a], vs[b])
        approx = ((1 - a) * p00 + (a - b) * p10 + b * p11 if a >= b else
                  (1 - b) * p00 + (b - a) * p01 + a * p11)
        np.maximum(cell, np.linalg.norm(exact - approx, axis=2), out=cell)

    pos = values[:, :, 0]
    fu = _bezier_flatness(u, surface._tu, surface.degree_u, pos, values[:, :, 1], spans[0])
    fv = _bezier_flatness(v, surface._tv, surface.degree_v, pos.swapaxes(0, 1),
                          values[:, :, 2].swapaxes(0, 1), spans[1])
    scale = surface.scale
    flatness = float(max(fu.max(), fv.max())) * scale
    cell *= scale
    sampled = float(cell.max())
    if not math.isfinite(sampled) or not math.isfinite(flatness):
        _bad("tessellation error overflows float64", "control_points", "reduce the geometric extent")
    return sampled, flatness, np.maximum(eu.max(axis=1), fu) * scale, np.maximum(ev.max(axis=0), fv) * scale, cell


def _bisect_selective(axis, split):
    mid = axis[:-1] + np.diff(axis) * 0.5
    refined = np.sort(np.concatenate((axis, mid[split])))
    return None if np.any(np.diff(refined) <= 0) else refined


def tessellate(surface, *, tolerance=5e-5, u_samples=3, v_samples=3,
               max_vertices=100_000, max_faces=200_000, max_evaluations=1_000_000,
               max_refinements=8, fail_on_tolerance=True, flip=False,
               adaptive=False):
    """Return one open, crack-free patch Mesh with honest sampled-error metadata.

    Samples count per nonzero knot span. All spans enter the initial tensor grid.
    When ``adaptive=False`` (default), each unsuccessful level bisects every
    interval globally. When ``adaptive=True``, only u-intervals and v-intervals
    whose sampled error exceeds ``tolerance`` are bisected, preserving a
    crack-free conforming tensor grid with zero T-junctions while avoiding
    redundant refinement on flat or linear regions.

    Nine probes per cell measure parametric correspondence to the piecewise
    linear triangles. A directional Bezier flatness estimate supplements the
    probes. Neither measure guarantees a global error bound.
    """
    if not isinstance(surface, NURBSSurface):
        _bad("surface must be a NURBSSurface", "surface")
    tolerance = _positive(tolerance, "tolerance")
    us = _integer(u_samples, "u_samples", 2, 1_025)
    vs = _integer(v_samples, "v_samples", 2, 1_025)
    mv = _integer(max_vertices, "max_vertices", 4, MAX_VERTICES)
    mf = _integer(max_faces, "max_faces", 2, MAX_FACES)
    me = _integer(max_evaluations, "max_evaluations", 1, MAX_EVALUATIONS)
    mr = _integer(max_refinements, "max_refinements", 0, 16)
    strict = _flag(fail_on_tolerance, "fail_on_tolerance")
    flip = _flag(flip, "flip")
    adaptive_flag = _flag(adaptive, "adaptive")
    nu, nv = surface.weights.shape
    spans_u = len(np.unique(surface._tu[surface.degree_u:nu + 1])) - 1
    spans_v = len(np.unique(surface._tv[surface.degree_v:nv + 1])) - 1
    nx, ny = spans_u * (us - 1) + 1, spans_v * (vs - 1) + 1
    used = 0
    previous = None
    extract_u = surface.degree_u > 3 or np.any(np.diff(surface.weights, axis=0))
    extract_v = surface.degree_v > 3 or np.any(np.diff(surface.weights, axis=1))
    # Preflight the once-per-span extraction alongside all tensor evaluations.
    work = (spans_u * nv * (surface.degree_u + 1)**2 if extract_u else 0)
    work += spans_v * nu * (surface.degree_v + 1)**2 if extract_v else 0

    def level_cost(x, y):
        old_x, old_y = (0, 0) if previous is None else previous[2].shape[:2]
        # New vertex strips need positions and both tangents. Each edge
        # midpoint belongs to one grid shared by both adjacent cells.
        vertices = (_tensor_work(surface, x - old_x, y)
                    + _tensor_work(surface, old_x, y - old_y))
        interior = len(_PROBES) - 4
        probes = (_tensor_work(surface, x - 1, y) + _tensor_work(surface, x, y - 1)
                  + interior * _tensor_work(surface, x - 1, y - 1))
        evaluations = (x * y - old_x * old_y + (x - 1) * y + x * (y - 1)
                       + interior * (x - 1) * (y - 1))
        return evaluations, 3 * vertices + probes

    def reason(x, y):
        nverts, cells = x * y, (x - 1) * (y - 1)
        if nverts > mv:
            return "max_vertices"
        if 2 * cells > mf:
            return "max_faces"
        evaluations, products = level_cost(x, y)
        if used + evaluations > me:
            return "max_evaluations"
        if work + products > MAX_BASIS_PRODUCTS:
            return "max_basis_products"
        return None

    stop = reason(nx, ny)
    if stop:
        _budget("initial tensor grid exceeds " + stop, stop)
    u = _axis_grid(surface._tu, surface.degree_u, nu, us)
    v = _axis_grid(surface._tv, surface.degree_v, nv, vs)
    span_errors = (
        _span_flatness(surface._homogeneous, surface._tu, surface.degree_u) if extract_u else None,
        _span_flatness(surface._homogeneous.swapaxes(0, 1), surface._tv, surface.degree_v) if extract_v else None,
    )
    for level in range(mr + 1):
        grid = _refine_grid(surface, u, v, previous)
        ideal_positions = grid[2][:, :, 0]
        with np.errstate(over="ignore", invalid="ignore"):
            world_positions = ideal_positions * surface.scale + surface.origin
        if not np.isfinite(world_positions).all():
            _bad("tessellated world positions overflow float64", "control_points")
        # Compare against the ACTUAL representable output triangles. At large
        # translations, adding the origin can round away local surface detail.
        positions = (world_positions - surface.origin) / surface.scale
        world_roundoff = float(np.max(np.linalg.norm(positions - ideal_positions, axis=2))) * surface.scale
        # Distinguish loss of precision on translation from singular input.
        for axis in (0, 1):
            collapsed = ~np.any(np.diff(positions, axis=axis), axis=2)
            if collapsed.any() and np.any(np.diff(ideal_positions, axis=axis)[collapsed]):
                raise AttaError("nurbs_precision", "world coordinates collapse mesh edges", path="control_points",
                                fix="move the object nearer the origin or increase its representable feature scale")
        sampled, flatness, err_u_edge, err_v_edge, cell_err = _sample_error(surface, grid, positions, span_errors)
        evaluations, products = level_cost(len(u), len(v))
        used += evaluations
        work += products
        previous = grid
        target = max(sampled, flatness) <= tolerance
        if target:
            stop = "sampled_target_met"
            break
        if level == mr:
            stop = "max_refinements"
            break

        if adaptive_flag:
            split_u = err_u_edge > tolerance
            split_v = err_v_edge > tolerance
            # Handle interior/diagonal twist errors not captured by pure edge probes.
            bad_i, bad_j = np.nonzero(cell_err > tolerance)
            unresolved = ~(split_u[bad_i] | split_v[bad_j])
            i, j = bad_i[unresolved], bad_j[unresolved]
            eu, ev = err_u_edge[i], err_v_edge[j]
            split_u[i[10 * eu >= ev]] = True
            split_v[j[10 * ev >= eu]] = True
        else:
            split_u = np.ones(len(u) - 1, bool)
            split_v = np.ones(len(v) - 1, bool)
        stop = reason(len(u) + int(split_u.sum()), len(v) + int(split_v.sum()))
        if stop:
            break
        next_u = _bisect_selective(u, split_u)
        next_v = _bisect_selective(v, split_v)
        if next_u is None or next_v is None:
            stop = "parameter_precision"
            break
        u, v = next_u, next_v

    report = {
        "method": ("knot_span_tensor_grid_adaptive_bisection" if adaptive_flag
                   else "knot_span_tensor_grid_global_bisection"),
        "exact": False,
        "error_metric": "sampled_parametric_correspondence_to_triangles",
        "sampled_error": sampled, "tolerance": tolerance, "length_unit": "m",
        "max_vertex_roundoff": world_roundoff, "bezier_flatness": flatness,
        "surface_error_bound": None, "target_met": bool(target), "stop_reason": stop,
        "refinements": level, "grid_shape": [len(u), len(v)],
        "evaluations": used, "basis_products": work, "probes_per_cell": len(_PROBES),
        "max_vertices": mv, "max_faces": mf, "max_evaluations": me,
        "max_basis_products": MAX_BASIS_PRODUCTS, "scratch_chunk": CHUNK,
        "crack_free_within_patch": True, "cross_patch_sewing": False,
        "self_intersection_checked": False,
    }
    if adaptive_flag:
        report["adaptive"] = True
    if not target and strict:
        raise AttaError("nurbs_tolerance_unmet", "sampled approximation target was not reached: " + stop,
                        path="tolerance", fix="relax tolerance, increase bounded budgets, or explicitly set fail_on_tolerance=false",
                        details=report)
    nx, ny = len(u), len(v)
    cells = (nx - 1) * (ny - 1)
    faces = np.empty((2 * cells, 3), dtype=np.int64)
    ids = np.arange(cells)
    a = (ids // (ny - 1)) * ny + ids % (ny - 1)
    faces[0::2] = np.column_stack((a, a + ny, a + ny + 1))
    faces[1::2] = np.column_stack((a, a + ny + 1, a + 1))
    if flip:
        faces = faces[:, ::-1].copy()
    verts = world_positions.reshape(-1, 3)
    # Detect loss of representable detail during translation (no silent merging).
    for k in (1, 2):
        if np.any(np.all(verts[faces[:, 0]] == verts[faces[:, k]], axis=1)):
            raise AttaError("nurbs_precision", "world coordinates collapse mesh edges", path="control_points",
                            fix="move the object nearer the origin or increase its representable feature scale")
    meta = {"kind": "nurbs_surface", "open": True, "nurbs": report,
            "degree_u": surface.degree_u, "degree_v": surface.degree_v,
            "domain_u": list(surface.domain_u), "domain_v": list(surface.domain_v)}
    if not target:
        meta["issues"] = [{"code": "nurbs_tolerance_unmet", "severity": "warn",
                           "message": "sampled approximation target not reached; no global bound is claimed",
                           "fix": "increase bounded budgets or relax tolerance", "details": report}]
    return Mesh(verts, faces, meta)


def _conform_boundaries(verts, faces, face_patch, boundary, bnd_ids, tree, remap, tol):
    """Split directed boundary half-edges at projected boundary vertices.

    Keep original winding and patch ownership. Track boundary pieces separately
    so ordinary interior edges can never be mistaken for periodic seams.
    """
    a = faces.ravel()[boundary]
    b = np.roll(faces, -1, axis=1).ravel()[boundary]
    delta = verts[b] - verts[a]
    lengths = np.linalg.norm(delta, axis=1)
    changed = {}
    pieces = []
    split_count = 0
    gap = 0.0
    for start in range(0, len(boundary), CHUNK):
        sl = slice(start, start + CHUNK)
        balls = tree.query_ball_point(verts[a[sl]] + 0.5 * delta[sl], 0.5 * lengths[sl] + tol)
        for k, hits in enumerate(balls, start):
            u, v = int(remap[a[k]]), int(remap[b[k]])
            if u == v or lengths[k] == 0:
                continue
            ids = bnd_ids[hits]
            ids = ids[(remap[ids] != u) & (remap[ids] != v)]
            fi, side = divmod(int(boundary[k]), 3)
            cuts = {}
            if len(ids):
                d = verts[ids] - verts[a[k]]
                t = (d @ delta[k]) / lengths[k] ** 2
                dist = np.linalg.norm(d - t[:, None] * delta[k], axis=1)
                inside = (t > 0) & (t < 1) & (dist <= tol)
                opposite = remap[faces[fi, (side + 2) % 3]]
                for pos, vid, error in zip(t[inside], remap[ids[inside]], dist[inside]):
                    if vid != opposite:
                        cuts[int(vid)] = float(pos)
                        gap = max(gap, float(error))
            if cuts:
                ordered = sorted(cuts.items(), key=lambda pair: pair[1])
                changed.setdefault(fi, {})[side] = ordered
                split_count += len(ordered)
                chain = [u, *(idx for idx, _ in ordered), v]
                pieces.extend(zip(chain, chain[1:]))
            else:
                pieces.append((u, v))

    result = remap[faces]
    keep = (result[:, 0] != result[:, 1]) & (result[:, 0] != result[:, 2]) & (result[:, 1] != result[:, 2])
    extra, labels = [], []
    for fi, cuts in changed.items():
        if not keep[fi]:
            continue
        keep[fi] = False
        row = result[fi]
        if len(cuts) == 1:
            side, ordered = next(iter(cuts.items()))
            chain = [row[side], *(idx for idx, _ in ordered), row[(side + 1) % 3]]
            tris = [(x, y, row[(side + 2) % 3]) for x, y in zip(chain, chain[1:])]
        else:
            # Triangulate in barycentric space to avoid slivers caused by
            # tiny out-of-plane distances between nominally coincident seams.
            ref = np.array([[0., 0.], [1., 0.], [0., 1.]])
            polygon, indices = [], []
            for side in range(3):
                polygon.append(ref[side])
                indices.append(row[side])
                for idx, t in cuts.get(side, ()):
                    polygon.append((1-t) * ref[side] + t * ref[(side+1) % 3])
                    indices.append(idx)
            tris = [(indices[x], indices[y], indices[z]) for x, y, z in earclip(polygon)]
        extra.extend(tris)
        labels.extend([face_patch[fi]] * len(tris))
    result, labels_out = result[keep], face_patch[keep]
    if extra:
        result = np.vstack((result, extra))
        labels_out = np.concatenate((labels_out, labels))
    keys = edge_keys(*np.asarray(pieces, dtype=np.int64).reshape(-1, 2).T)
    keys, multiplicity = np.unique(keys, return_counts=True)
    return result, labels_out, keys[multiplicity == 2], split_count, gap


def _periodic_seam_count(edges):
    """Count open chains or independent cycles on a self-sewn boundary.

    On a doubly periodic patch the two cycles share the corner vertex.
    """
    graph = {}
    for a, b in edges:
        graph.setdefault(a, []).append(b)
        graph.setdefault(b, []).append(a)
    count = 0
    while graph:
        pending = [next(iter(graph))]
        vertices = degree = 0
        while pending:
            neighbours = graph.pop(pending.pop(), None)
            if neighbours is not None:
                vertices += 1
                degree += len(neighbours)
                pending.extend(neighbours)
        count += max(1, degree // 2 - vertices + 1)
    return count


def stitch_nurbs_patches(patches, *, tol: float = 1e-5,
                         close_tolerance: float | None = None,
                         g1_angle_tol_deg: float = 5.0) -> tuple[Mesh, dict]:
    """Stitch multiple open NURBS/surface patch meshes along coincident boundaries.

    Units: **metres**, **degrees**.

    Splits boundary segments at T-vertices, including periodic self-seams.
    Merges boundary vertices across patches within ``tol`` (or
    ``max(tol, close_tolerance)`` when ``close_tolerance`` is provided) without
    disturbing interior patch vertices, aligns patch winding consistently across
    stitched seams, and reports honest seam gap & G1 normal continuity metrics.

    Returns
    -------
    tuple[Mesh, dict]
        ``(stitched_mesh, seam_report)`` where ``seam_report`` includes
        ``n_seams``, ``n_seam_edges``, ``n_stitched_verts``, ``max_gap_m``,
        ``max_seam_angle_deg``, ``g1_continuous``, and ``closed``.
    """
    if not isinstance(patches, (list, tuple)) or len(patches) == 0:
        _bad("patches must be a non-empty sequence of Mesh objects", "patches",
             "pass a list of tessellated surface Mesh patches")
    tol_val = _positive(tol, "tol")
    close_val = _positive(close_tolerance, "close_tolerance") if close_tolerance is not None else None
    g1_tol = _positive(g1_angle_tol_deg, "g1_angle_tol_deg")
    merge_tol = max(tol_val, close_val) if close_val is not None else tol_val

    patch_list: list[Mesh] = []
    for i, m in enumerate(patches):
        if not isinstance(m, Mesh):
            _bad("patches[%d] must be a Mesh" % i, "patches[%d]" % i,
                 "tessellate each NURBSSurface before stitching")
        if len(m.faces) == 0 or len(m.verts) == 0:
            _bad("patches[%d] is empty" % i, "patches[%d]" % i,
                 "pass non-empty surface patches")
        patch_list.append(m)

    from scipy.spatial import cKDTree

    offsets = np.cumsum([0] + [len(m.verts) for m in patch_list])
    all_verts = np.vstack([m.verts for m in patch_list])
    all_faces = np.vstack([m.faces + offset for m, offset in zip(patch_list, offsets)])
    n_patches = len(patch_list)
    face_patch = np.repeat(np.arange(n_patches), [len(m.faces) for m in patch_list])
    edges, ids, counts = edge_table(all_faces.ravel(), np.roll(all_faces, -1, axis=1).ravel())
    boundary = np.flatnonzero(counts[ids] == 1)
    bnd_vids = np.unique(edges[counts == 1])
    tree = cKDTree(all_verts[bnd_vids])
    pairs = bnd_vids[tree.query_pairs(r=merge_tol, output_type="ndarray")]
    # The two copies of a periodic boundary can belong to one patch. Never
    # collapse actual topological neighbours, even on a very finely sampled edge.
    connected = np.isin(edge_keys(*pairs.T), edge_keys(*edges.T))
    parent = np.arange(len(all_verts))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs[~connected]:
        ra, rb = find(a), find(b)
        parent[max(ra, rb)] = min(ra, rb)
    while np.any(parent[parent] != parent):
        parent = parent[parent]
    roots, remap, sizes = np.unique(parent, return_inverse=True, return_counts=True)
    remap = remap.ravel()
    new_verts = all_verts[roots].copy()
    merged = np.flatnonzero(sizes > 1)
    max_gap_m = 0.0
    if len(merged):
        order = np.argsort(remap, kind="stable")
        starts = sizes.cumsum() - sizes
        for idx in merged:
            pts = all_verts[order[starts[idx]:starts[idx] + sizes[idx]]]
            new_verts[idx] = pts[0] + (pts - pts[0]).mean(axis=0)
            for j in range(1, len(pts)):
                max_gap_m = max(max_gap_m, float(np.linalg.norm(pts[:j] - pts[j], axis=1).max()))

    new_faces, new_face_patch, seams, splits, gap = _conform_boundaries(
        all_verts, all_faces, face_patch, boundary, bnd_vids, tree, remap, merge_tol)
    max_gap_m = max(max_gap_m, gap)
    directed = new_faces.ravel()
    edges, ids, counts = edge_table(directed, np.roll(new_faces, -1, axis=1).ravel())
    first, second = incident_pairs(ids, counts)
    joined = np.isin(edge_keys(*edges[counts == 2].T), seams)
    first, second = first[joined], second[joined]
    f1, f2 = first // 3, second // 3
    p1, p2 = new_face_patch[f1], new_face_patch[f2]
    self_seam = p1 == p2
    self_count = _periodic_seam_count(edges[counts == 2][joined][self_seam]) if self_seam.any() else 0
    pair_votes = {}
    for a, b, same in zip(p1, p2, directed[first] == directed[second]):
        if a == b:
            continue
        key = (min(a, b), max(a, b))
        votes = pair_votes.setdefault(key, [0, 0])
        votes[int(same)] += 1

    adj: dict[int, list[tuple[int, int]]] = {p: [] for p in range(n_patches)}
    for (p1, p2), (cons, incons) in pair_votes.items():
        rel = 1 if cons >= incons else -1
        adj[p1].append((p2, rel))
        adj[p2].append((p1, rel))

    patch_sign = [0] * n_patches
    for start in range(n_patches):
        if patch_sign[start] != 0:
            continue
        patch_sign[start] = 1
        q: deque[int] = deque([start])
        while q:
            cur = q.popleft()
            for nbr, rel in adj[cur]:
                if patch_sign[nbr] == 0:
                    patch_sign[nbr] = patch_sign[cur] * rel
                    q.append(nbr)

    for p_idx, sgn in enumerate(patch_sign):
        if sgn < 0:
            mask = new_face_patch == p_idx
            new_faces[mask] = new_faces[mask][:, ::-1]

    # Measure seam edges & G1 normal dihedral continuity after orientation alignment.
    v0 = new_verts[new_faces[:, 0]]
    v1 = new_verts[new_faces[:, 1]]
    v2 = new_verts[new_faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    ln = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = np.divide(fn, ln, out=np.zeros_like(fn), where=ln > 0)

    dot = np.einsum("ij,ij->i", fn[f1], fn[f2])
    seam_angles = np.degrees(np.arccos(np.clip(dot, -1, 1)))
    n_seams = len(pair_votes) + self_count
    n_seam_edges = len(seam_angles)
    max_seam_angle_deg = float(seam_angles.max()) if n_seam_edges else 0.0
    mean_seam_angle_deg = float(seam_angles.mean()) if n_seam_edges else 0.0
    g1_continuous = bool(n_seam_edges and max_seam_angle_deg <= g1_tol)

    stitched = Mesh(new_verts, new_faces, {"kind": "nurbs_stitched"})
    topo = topology(stitched)
    if topo["closed"]:
        stitched = oriented(stitched)

    seam_report = {
        "n_patches": int(n_patches),
        "n_seams": int(n_seams),
        "n_seam_edges": int(n_seam_edges),
        "n_stitched_verts": int(len(merged) + splits),
        "n_boundary_splits": int(splits),
        "max_gap_m": float(max_gap_m),
        "max_seam_angle_deg": float(max_seam_angle_deg),
        "mean_seam_angle_deg": float(mean_seam_angle_deg),
        "g1_angle_tol_deg": float(g1_tol),
        "g1_continuous": g1_continuous,
        "closed": bool(topo["closed"]),
        "boundary_edges": int(topo["boundary_edges"]),
        "non_manifold_edges": int(topo["non_manifold_edges"]),
    }
    stitched.meta["open"] = not bool(topo["closed"])
    stitched.meta["nurbs_stitch"] = seam_report
    return stitched, seam_report
