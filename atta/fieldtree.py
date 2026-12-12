# -*- coding: utf-8 -*-
"""Bounded, composable implicit-field trees. Kernel coordinates are metres.

This is a scalar-field modeller, not an exact distance oracle. CSG, TPMS,
noise and warps do not in general preserve Euclidean distance. Tree order is
literal: a noise child of a transform moves with that transform. Sampling
uses fixed world coordinates in bounded chunks; no Python expression eval.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import sdf, sdfkit, _interval as iv
from ._interval import (iv_const as const, iv_add as add, iv_sub as sub, iv_neg as neg,
                        iv_mul as mul, iv_abs, iv_min, iv_max, iv_hypot2, iv_hypot3)
from .errors import AttaError

MAX_NODES = 128
MAX_DEPTH = 24
MAX_SAMPLES = 2_500_000
MAX_EVALUATIONS = 200_000_000
MAX_TRIANGLES = 2_000_000


def _bad(message, path, fix="use the documented field_tree schema"):
    raise AttaError("bad_arg", message, path=path, fix=fix)


def number(value, path, *, positive=False, nonnegative=False):
    if isinstance(value, (bool, np.bool_, str)):
        _bad("expected a finite number", path)
    try:
        value = float(value)
    except (ValueError, TypeError, OverflowError):
        _bad("expected a finite number", path)
    if not math.isfinite(value) or (positive and value <= 0) or (nonnegative and value < 0):
        _bad("number is non-finite or outside its allowed range", path)
    return value


def integer(value, path, lo, hi):
    value = number(value, path)
    if value != int(value) or not lo <= value <= hi:
        _bad("expected an integer in [%d, %d]" % (lo, hi), path)
    return int(value)


def vector(value, path, *, positive=False):
    if (not isinstance(value, (list, tuple, np.ndarray))
            or (isinstance(value, np.ndarray) and value.ndim != 1)
            or len(value) != 3):
        _bad("expected three finite coordinates", path)
    return np.array([number(v, path, positive=positive) for v in value])


def _norm(points):
    return np.hypot.reduce(points, axis=-1)


def _checked(evaluate, path):
    def checked(points):
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise", under="raise"):
                result = evaluate(points)
        except (FloatingPointError, OverflowError, ZeroDivisionError) as exc:
            raise AttaError("field_invalid", "field arithmetic is not representable",
                            path=path, fix="use a local coordinate frame and representable feature scales") from exc
        if result.shape != (len(points),) or not np.isfinite(result).all():
            raise AttaError("field_invalid", "field returned non-finite or incorrectly shaped values",
                            path=path, fix="reduce the parameter range or simplify the tree")
        return result
    return checked


def _rotation(deg):
    x, y, z = np.deg2rad(deg)
    sx, sy, sz = np.sin([x, y, z])
    cx, cy, cz = np.cos([x, y, z])
    return (np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @
            np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @
            np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]))


@dataclass(frozen=True)
class Field:
    evaluate: object
    nodes: int
    cost: int
    depth: int
    interval: object | None = None

    def __call__(self, points):
        try:
            points = np.asarray(points, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise AttaError("bad_arg", "points must be finite (N,3) coordinates",
                            path="points", fix="provide numeric metre-based coordinates") from exc
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            _bad("points must be finite (N,3) coordinates", "points")
        return self.evaluate(points)


def compile_tree(tree, *, scale=1.0, path="tree"):
    """Validate/compile a JSON tree, scaling all length values exactly once.

    ``scale=1`` for the metre-based Python API; the feature boundary supplies
    model-unit-to-metre scale. No allocation proportional to a sample grid.
    """
    scale = number(scale, "scale", positive=True)
    seen_nodes = 0
    max_depth = 0
    extreme_scale = False

    def track_scale(values):
        # Interior samples can underflow even when both AABB endpoints are
        # representable (e.g. fractional coordinates squared by value noise).
        # Leave exponent headroom for products and cancellation near zero.
        nonlocal extreme_scale
        for value in values:
            if value and not 1e-60 <= abs(value) <= 1e60:
                extreme_scale = True

    def visit(node, where, depth):
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise", under="raise"):
                evaluate, cost, interval = compile_node(node, where, depth)
        except (FloatingPointError, OverflowError, ZeroDivisionError) as exc:
            raise AttaError("bad_arg", "field parameters are not representable",
                            path=where, fix="use representable lengths in a local coordinate frame") from exc
        return _checked(evaluate, where), cost, interval

    def compile_node(node, where, depth):
        nonlocal seen_nodes, max_depth
        seen_nodes += 1
        max_depth = max(depth, max_depth)
        if seen_nodes > MAX_NODES or depth > MAX_DEPTH:
            raise AttaError("field_budget", "field tree exceeds node/depth budget",
                            path=where, fix="split the model into smaller field trees")
        if (not isinstance(node, dict) or not isinstance(node.get("op"), str)
                or any(not isinstance(key, str) for key in node)):
            _bad("field node needs an op string and string argument names", where)
        op = node["op"]
        binary = {"union", "intersection", "difference", "smooth_union",
                  "smooth_intersection", "smooth_difference"}
        allowed = {
            "sphere": {"radius", "center"}, "box": {"size", "center", "round"},
            "cylinder": {"radius", "height", "center", "axis"},
            "torus": {"major_radius", "minor_radius", "center", "axis"},
            "capsule": {"a", "b", "radius"},
            "gyroid": {"period", "band", "thickness", "phase_deg"},
            "schwarz_p": {"period", "band", "thickness", "phase_deg"},
            "diamond": {"period", "band", "thickness", "phase_deg"},
            "neovius": {"period", "band", "thickness", "phase_deg"},
            "transform": {"child", "translate", "rotate_deg", "scale"},
            "shell": {"child", "thickness"}, "offset": {"child", "distance"},
            "noise": {"child", "amplitude", "wavelength", "seed", "octaves"},
            "twist": {"child", "angle_deg", "length", "axis"},
        }
        if op in binary:
            keys = {"children", "radius"} if op.startswith("smooth_") else {"children"}
        else:
            keys = allowed.get(op)
        if keys is None:
            _bad("unknown field op %r" % op, where + ".op")
        extra = set(node) - keys - {"op"}
        if extra:
            _bad("unknown field arguments: " + ", ".join(sorted(extra)), where)

        def num(key, default=None, **kwargs):
            value = number(node.get(key, default), where + "." + key, **kwargs)
            track_scale((value,))
            return value

        def length(key, default=None, **kwargs):
            source = num(key, default, **kwargs)
            value = source * scale
            if not math.isfinite(value):
                _bad("length overflows after unit scaling", where + "." + key,
                     "reduce the declared length or use a smaller model unit")
            if source != 0 and value == 0:
                _bad("length underflows to zero after unit scaling", where + "." + key,
                     "build the feature in local units or increase the scaling factor")
            track_scale((value,))
            return value

        def vec(key, default=None, *, scaled=True, positive=False):
            value = vector(node.get(key, default), where + "." + key,
                           positive=positive) * (scale if scaled else 1.0)
            if not np.isfinite(value).all():
                _bad("vector overflows after unit scaling", where + "." + key,
                     "reduce the declared coordinates or use a smaller model unit")
            if positive and np.any(value <= 0):
                _bad("vector underflows to zero after unit scaling", where + "." + key,
                     "build the feature in local units or lower the scaling factor")
            track_scale(value)
            return value

        def axis():
            result = node.get("axis", "z")
            if not isinstance(result, str) or result not in ("x", "y", "z"):
                _bad("axis must be x, y or z", where + ".axis")
            return result

        if op in binary:
            children = node.get("children")
            if not isinstance(children, list) or not 2 <= len(children) <= MAX_NODES:
                _bad("children must contain 2..128 fields", where + ".children")
            compiled = [visit(c, where + ".children[%d]" % i, depth + 1)
                        for i, c in enumerate(children)]
            k = length("radius", positive=True) if op.startswith("smooth_") else 0
            methods = {"union": sdfkit.union, "intersection": sdfkit.intersect,
                       "difference": sdfkit.subtract, "smooth_union": sdfkit.smooth_union,
                       "smooth_intersection": sdfkit.smooth_intersect,
                       "smooth_difference": sdfkit.smooth_subtract}
            fn = methods[op]
            def combined(p):
                result = compiled[0][0](p)
                for child, _, _ in compiled[1:]:
                    other = child(p)
                    result = fn(result, other, k) if k else fn(result, other)
                return result
            def combined_iv(box):
                result = compiled[0][2](box)
                for _, _, other in compiled[1:]:
                    b = other(box)
                    if op.endswith("union"):
                        result = iv.iv_smooth_min(result, b, k)
                    else:
                        if op.endswith("difference"):
                            b = neg(b)
                        result = neg(iv.iv_smooth_min(neg(result), neg(b), k))
                return result
            return combined, 1 + sum(c[1] for c in compiled), combined_iv

        if "child" in keys:
            child, cost, child_iv = visit(node.get("child"), where + ".child", depth + 1)
            if op == "transform":
                shift = vec("translate", [0, 0, 0])
                rotation = _rotation(vec("rotate_deg", [0, 0, 0], scaled=False))
                if not np.isfinite(rotation).all():
                    _bad("rotation is not representable", where + ".rotate_deg",
                         "use a finite angle in degrees")
                factor = num("scale", 1, positive=True)
                def transformed(p):
                    q = p - shift
                    # Explicit fixed-order reductions avoid BLAS selecting a
                    # different dot-product kernel for a one-point chunk.
                    local = np.column_stack([q[:, 0] * rotation[0, k] +
                                             q[:, 1] * rotation[1, k] +
                                             q[:, 2] * rotation[2, k] for k in range(3)])
                    return factor * child(local / factor)
                def transformed_iv(box):
                    # Each linear form attains its extrema at two of the eight
                    # corners. Signed interval products select them per axis.
                    q = [sub(a, const(t)) for a, t in zip(box, shift)]
                    local = []
                    for col in rotation.T:
                        x, y, z = (mul(a, const(t)) for a, t in zip(q, col))
                        local.append(iv._out(*(v / factor for v in add(add(x, y), z))))
                    return mul(const(factor), child_iv(local))
                return transformed, cost + 1, transformed_iv
            if op == "shell":
                thickness = length("thickness", positive=True)
                return (lambda p: np.abs(child(p)) - thickness / 2, cost + 1,
                        lambda box: sub(iv_abs(child_iv(box)), const(thickness / 2)))
            if op == "offset":
                distance = length("distance")
                return (lambda p: child(p) - distance, cost + 1,
                        lambda box: sub(child_iv(box), const(distance)))
            if op == "twist":
                angle_deg = num("angle_deg")
                rate = math.radians(angle_deg) / length("length", positive=True)
                if not math.isfinite(rate) or (angle_deg != 0 and rate == 0):
                    _bad("twist rate is not representable", where,
                         "use a finite angle and a non-degenerate length")
                ax = {"x": 0, "y": 1, "z": 2}[axis()]
                i, j = (ax + 1) % 3, (ax + 2) % 3
                def twisted(p):
                    angle = -rate * p[:, ax]
                    c, s = np.cos(angle), np.sin(angle)
                    q = p.copy()
                    q[:, i] = c * p[:, i] - s * p[:, j]
                    q[:, j] = s * p[:, i] + c * p[:, j]
                    return child(q)
                def twisted_iv(box):
                    angle = mul(const(-rate), box[ax])
                    c, s = iv.iv_cos(angle), iv.iv_sin(angle)
                    q = list(box)
                    q[i] = sub(mul(c, box[i]), mul(s, box[j]))
                    q[j] = add(mul(s, box[i]), mul(c, box[j]))
                    return child_iv(q)
                return twisted, cost + 1, twisted_iv
            amplitude = length("amplitude", nonnegative=True)
            wavelength = length("wavelength", positive=True)
            seed = integer(node.get("seed", 0), where + ".seed", 0, 2**31 - 1)
            octaves = integer(node.get("octaves", 3), where + ".octaves", 1, 8)
            def noisy(p):
                q = p / wavelength
                # Noise lattice uses integer hashing; refuse coordinates that
                # would overflow it rather than silently changing the pattern.
                if np.max(np.abs(q), initial=0) * 2**octaves > 2**30:
                    _bad("noise coordinates exceed the lattice range", where,
                         "move the field into a local coordinate frame")
                return child(p) + amplitude * sdfkit.fbm(
                    q[:, 0], q[:, 1], q[:, 2], octaves=octaves, seed=seed)
            def noisy_iv(box):
                # A warp can put the largest lattice coordinate inside the grid.
                if any(np.any(iv_abs(a)[1] / wavelength * 2**octaves > 2**30) for a in box):
                    raise FloatingPointError
                lo, hi = child_iv(box)
                return iv.widen(lo, hi + amplitude, max(1., amplitude))
            return noisy, cost + 8 * octaves, noisy_iv

        if op in ("gyroid", "schwarz_p", "diamond", "neovius"):
            period = length("period", positive=True)
            has_band = "band" in node
            has_thick = "thickness" in node
            if has_band and has_thick:
                _bad("specify either band or thickness, not both", where)
            phase_deg = vec("phase_deg", [0, 0, 0], scaled=False)
            phase = np.deg2rad(phase_deg)
            if not np.isfinite(phase).all():
                _bad("phase is not representable", where + ".phase_deg",
                     "use a finite angle in degrees")
            if has_thick:
                thickness = length("thickness", positive=True)
                if thickness >= 0.5 * period:
                    _bad("thickness must be < 0.5 * period", where + ".thickness")
                phase_cells = tuple(float(d) / 360.0 for d in phase_deg)

                def periodic_metric(p):
                    with np.errstate(under="ignore"):
                        return sdfkit.tpms_sheet_distance(
                            op, p[:, 0], p[:, 1], p[:, 2], period, thickness,
                            phase=phase_cells, newton_steps=3)
                def metric_iv(box):
                    # d0 <= max|F| / (0.05*k). Newton displacement is
                    # capped at 0.4 + 3*0.5 radians even without convergence.
                    k = 2 * math.pi / period
                    q = [add(mul(a, const(k)), const(2 * math.pi * t))
                         for a, t in zip(box, phase_cells)]
                    low, high = iv.periodic_level(op, q)
                    partial = {"gyroid": 2, "diamond": 4, "schwarz_p": 1, "neovius": 7}[op]
                    dmin = low / math.sqrt(3 * partial**2 + .05**2) / k
                    half = thickness / 2
                    solve = dmin <= 1.6 * (half + max(half, .15 * period)) * (1 + 1e-12)
                    lower = np.where(solve, 0., dmin)
                    upper = np.maximum(high / .05, np.where(solve, 1.9, 0.)) / k
                    return iv.widen(lower - half, upper - half, max(period, 1.))
                return periodic_metric, 6, metric_iv

            band = num("band", .25, positive=True)

            def periodic(p):
                q = p * (2 * math.pi / period) + phase
                sx, sy, sz = np.sin(q).T
                cx, cy, cz = np.cos(q).T
                if op == "gyroid":
                    value = sx * cy + sy * cz + sz * cx
                elif op == "schwarz_p":
                    value = cx + cy + cz
                elif op == "diamond":
                    value = sx * sy * sz + sx * cy * cz + cx * sy * cz + cx * cy * sz
                else:
                    value = 3.0 * (cx + cy + cz) + 4.0 * cx * cy * cz
                # band is a dimensionless level-set interval, NOT wall thickness.
                return (np.abs(value) - band) * period / (2 * math.pi)
            def periodic_iv(box):
                q = [add(mul(a, const(2 * math.pi / period)), const(t))
                     for a, t in zip(box, phase)]
                level = sub(iv.periodic_level(op, q), const(band))
                scaled = mul(level, const(period))
                return iv._out(*(v / (2 * math.pi) for v in scaled))
            return periodic, 3, periodic_iv
        def relative(box, origin):
            return [sub(v, const(t)) for v, t in zip(box, origin)]

        def ball_iv(box):
            return sub(iv_hypot3(*relative(box, center)), const(radius))

        if op == "capsule":
            a, b = vec("a"), vec("b")
            radius = length("radius", positive=True)
            edge = b - a
            edge_len = float(_norm(edge))
            if edge_len == 0:
                center = a
                return lambda p: _norm(p - a) - radius, 1, ball_iv
            direction = edge / edge_len
            def capsule(p):
                local = p - a
                projection = (local[:, 0] * direction[0] + local[:, 1] * direction[1]
                              + local[:, 2] * direction[2])
                t = np.clip(projection, 0, edge_len)
                return _norm(local - t[:, None] * direction) - radius
            def capsule_iv(box):
                local = relative(box, a)
                x, y, z = (mul(v, const(d)) for v, d in zip(local, direction))
                t = iv_min(iv_max(add(add(x, y), z), const(0)), const(edge_len))
                delta = [sub(v, mul(t, const(d))) for v, d in zip(local, direction)]
                return sub(iv_hypot3(*delta), const(radius))
            return capsule, 1, capsule_iv
        center = vec("center", [0, 0, 0])
        if op == "sphere":
            radius = length("radius", positive=True)
            return lambda p: _norm(p - center) - radius, 1, ball_iv
        if op == "box":
            size = vec("size", positive=True)
            rounding = length("round", 0, nonnegative=True)
            if rounding > min(size) / 2:
                _bad("round must be <= half the shortest box side", where + ".round")
            def box_iv(box):
                axes = [add(sub(iv_abs(v), const(s / 2)), const(rounding))
                        for v, s in zip(relative(box, center), size)]
                return iv.rounded_box(axes, rounding)
            return lambda p: sdfkit.box(*p.T, size=size, center=center, round_r=rounding), 1, box_iv
        ax = axis()
        def cylindrical(box):
            axes = relative(box, center)
            axial = axes.pop("xyz".index(ax))
            return iv_hypot2(*axes), axial
        if op == "cylinder":
            radius, height = length("radius", positive=True), length("height", positive=True)
            def cylinder_iv(box):
                r, w = cylindrical(box)
                return iv.rounded_box([sub(r, const(radius)), sub(iv_abs(w), const(height / 2))])
            return lambda p: sdfkit.cylinder(*p.T, radius=radius, height=height,
                                             center=center, axis=ax), 1, cylinder_iv
        major, minor = length("major_radius", positive=True), length("minor_radius", positive=True)
        if minor >= major:
            _bad("torus needs minor_radius < major_radius", where)
        def torus_iv(box):
            r, w = cylindrical(box)
            return sub(iv_hypot2(sub(r, const(major)), w), const(minor))
        return lambda p: sdfkit.torus(*p.T, major=major, minor=minor, center=center, axis=ax), 1, torus_iv

    fn, cost, bounds_fn = visit(tree, path, 1)

    def interval(bx_lo, bx_hi):
        lo, hi = np.asarray(bx_lo, float), np.asarray(bx_hi, float)
        try:
            with np.errstate(all="raise"):
                if extreme_scale or not (np.isfinite(lo).all() and np.isfinite(hi).all()):
                    raise FloatingPointError
                magnitude = np.maximum(abs(lo), abs(hi))
                if np.any((magnitude > 1e60) | ((magnitude > 0) & (magnitude < 1e-60))):
                    raise FloatingPointError
                result = bounds_fn(list(zip(lo.T, hi.T)))
                if np.isfinite(result).all():
                    return tuple(np.broadcast_to(v, (len(lo),)) for v in result)
        except ArithmeticError:
            pass
        # Keep the checked point evaluator responsible for errors and paths.
        return np.full(len(lo), -np.inf), np.full(len(lo), np.inf)

    return Field(fn, seen_nodes, cost, max_depth, interval)


def _active_vertices(interval, phi, origin, spacing):
    """Split uncertain 16-cell blocks once. Children share endpoint vertices."""
    end = np.array(phi.shape) - 1
    starts = np.indices((end + 15) // 16).reshape(3, -1).T * 16
    active = np.zeros(phi.shape, bool)
    phi.fill(1.)
    for size in (16, 8):
        stops = np.minimum(starts + size, end)
        lo, hi = interval(np.nextafter(origin + starts * spacing, -np.inf),
                          np.nextafter(origin + stops * spacing, np.inf))
        boundary = ((starts == 0) | (stops == end)).any(axis=1)
        keep = (lo <= 0) & ((hi >= 0) | boundary)
        # Only strictly negative interior blocks need a different fill.
        for a, b in zip(starts[~keep & (hi < 0)], stops[~keep & (hi < 0)]):
            phi[tuple(map(slice, a, b + 1))] = -1.
        if size == 16:
            offsets = np.indices((2, 2, 2)).reshape(3, -1).T * 8
            starts = (starts[keep, None] + offsets).reshape(-1, 3)
            starts = starts[(starts < end).all(axis=1)]
            if not len(starts):
                break
        else:
            for a, b in zip(starts[keep], stops[keep]):
                active[tuple(map(slice, a, b + 1))] = True
    active[::end[0], ::end[1], ::end[2]] = True
    return np.flatnonzero(active)


def mesh_field(field, bounds, spacing, *, max_samples=1_200_000,
               max_evaluations=100_000_000, max_triangles=1_000_000,
               chunk_points=32768, budget_policy="error", min_feature=None, prune: bool = True):
    """Sample one compiled field then extract once, with allocation/work caps.

    Bounds are the requested sampling domain, not a clipping solid. The field
    must be positive on all six padded boundary faces. Coarsening is opt-in;
    declared min_feature must retain >=3 voxels even with coarsening enabled.
    """
    if not isinstance(field, Field):
        _bad("compile the tree before sampling", "field")
    try:
        bounds = np.asarray(bounds, dtype=float)
    except (TypeError, ValueError, OverflowError):
        _bad("bounds must be [min_xyz,max_xyz]", "bounds")
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[1] <= bounds[0]):
        _bad("bounds must be finite and strictly ordered", "bounds")
    with np.errstate(over="ignore", invalid="ignore"):
        span = bounds[1] - bounds[0]
    if not np.isfinite(span).all():
        _bad("bounds span overflows floating point", "bounds",
             "use a local coordinate frame or smaller bounds")
    spacing = number(spacing, "spacing", positive=True)
    max_samples = integer(max_samples, "max_samples", 343, MAX_SAMPLES)
    max_evaluations = integer(max_evaluations, "max_evaluations", 343, MAX_EVALUATIONS)
    max_triangles = integer(max_triangles, "max_triangles", 4, MAX_TRIANGLES)
    chunk_points = integer(chunk_points, "chunk_points", 1, 262144)
    if not isinstance(budget_policy, str) or budget_policy not in ("error", "coarsen"):
        _bad("budget_policy must be error or coarsen", "budget_policy")
    effective_budget = min(max_samples, max_evaluations // field.cost)
    requested_spacing = spacing
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            if budget_policy == "coarsen":
                spacing = sdf.fit_spacing(*bounds, spacing, effective_budget)
            shape = sdf.grid_shape(*bounds, spacing)
    except AttaError:
        raise
    except (OverflowError, ValueError, ZeroDivisionError, TypeError) as exc:
        raise AttaError("bad_arg", "sampling grid is not representable: %s" % exc,
                        path="bounds", fix="use a local coordinate frame and a positive spacing") from exc
    samples = math.prod(shape)
    if samples > effective_budget:
        raise AttaError("field_budget", "field exceeds sampling or evaluation budget",
                        path="spacing", fix="increase spacing or explicitly choose budget_policy='coarsen'",
                        details={"samples": samples, "estimated_evaluations": samples * field.cost,
                                 "max_samples": max_samples, "max_evaluations": max_evaluations})
    if min_feature is not None:
        min_feature = number(min_feature, "min_feature", positive=True)
        if min_feature / spacing < 3:
            raise AttaError("field_under_resolved", "declared minimum feature has fewer than three voxels",
                            path="min_feature", fix="decrease spacing and increase the sampling budget",
                            details={"feature_samples": min_feature / spacing})
    origin = bounds[0] - 2.5 * spacing
    # Guard against a spacing smaller than representable increments at origin.
    endpoint = origin + (np.asarray(shape) - 1) * spacing
    if not np.isfinite(origin).all() or not np.isfinite(endpoint).all():
        _bad("sampling grid coordinates overflow floating point", "bounds",
             "build in local coordinates, then position the completed module")
    ulp = np.maximum(np.abs(np.spacing(origin)), np.abs(np.spacing(endpoint)))
    # Tetrahedral interpolation retains features down to 1e-3 voxel. Merely
    # representing one whole voxel does not preserve those surface vertices.
    if np.any(ulp > spacing * 1e-4):
        _bad("surface interpolation is below floating-point resolution at this origin", "bounds",
             "build in local coordinates, then position the completed module")
    phi = np.empty(shape, dtype=np.float64)
    flat = phi.ravel()
    ny, nz = shape[1:]
    used = bool(prune and field.interval is not None and samples >= 4096)
    active = _active_vertices(field.interval, phi, origin, spacing) if used else None
    evaluated = len(active) if used else samples
    for start in range(0, evaluated, chunk_points):
        ids = (active[start:start + chunk_points] if used else
               np.arange(start, min(samples, start + chunk_points), dtype=np.int64))
        coords = np.column_stack([ids // (ny * nz), (ids // nz) % ny, ids % nz])
        values = np.asarray(field(origin + coords * spacing), dtype=float)
        if values.shape != (len(ids),) or not np.isfinite(values).all():
            raise AttaError("field_invalid", "field returned non-finite or incorrectly shaped values",
                            path="tree", fix="reduce the parameter range or simplify the tree")
        flat[ids] = values
    boundary_min = min(float(a.min()) for a in (phi[0], phi[-1], phi[:, 0],
                       phi[:, -1], phi[:, :, 0], phi[:, :, -1]))
    if boundary_min <= 0:
        raise AttaError("sdf_open", "field intersects the sampling domain boundary",
                        path="bounds", fix="increase bounds or intersect the tree with a clipping primitive")
    mesh = sdf.marching_tets(phi, origin, spacing, max_triangles=max_triangles)
    if not mesh.topology()["closed"] or not np.isfinite(mesh.verts).all():
        raise AttaError("field_invalid", "extracted field is not a finite closed manifold",
                        path="tree", fix="increase sampling precision or use a local coordinate frame")
    sampling = {"samples": samples, "shape": list(shape), "chunk_points": chunk_points,
                "evaluated_samples": evaluated, "interval_pruning": used,
                "pruned_fraction": round(1. - evaluated / samples, 4),
                "max_samples": max_samples, "estimated_evaluations": samples * field.cost,
                "max_evaluations": max_evaluations, "requested_spacing_mm": requested_spacing * 1000,
                "spacing_mm": spacing * 1000, "coarsened": spacing > requested_spacing,
                "min_feature_samples": min_feature / spacing if min_feature else None}
    mesh.meta.update({"op": "field_tree", "field": {"nodes": field.nodes, "depth": field.depth,
                     "distance_exact": False, "method": "composable_scalar_field"},
                     "sampling": sampling})
    return mesh
