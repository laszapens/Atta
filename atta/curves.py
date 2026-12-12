# -*- coding: utf-8 -*-
"""Polylines, Catmull-Rom sampling, arc-length resampling, transport frames.

Units are metres; no angle input here.  All functions return ``(n, k)``
float64 arrays with the same dimension as their input (2D or 3D).
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np

from .errors import AttaError

__all__ = [
    "polyline", "catmull_rom", "resample_arclength", "parallel_frames",
    "eval_sketch_segments",
]

_EPS = 1e-12


def _points(value, name="points"):
    p = np.asarray(value, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] not in (2, 3) or len(p) < 2:
        raise AttaError("bad_arg", "%s must be an (n,2) or (n,3) array with n>=2" % name,
                        path=name, fix="pass a list of two or more coordinate pairs/triples")
    if not np.isfinite(p).all():
        raise AttaError("bad_arg", "%s contains NaN or Inf" % name, path=name,
                        fix="remove non-finite coordinates")
    return p


def _compress(p, closed=False):
    if len(p) > 1 and np.all(np.linalg.norm(np.diff(p, axis=0), axis=1) > _EPS):
        return p[:-1] if closed and np.linalg.norm(p[0] - p[-1]) <= _EPS else p
    # For runs of near-duplicates compare with the last *retained* sample.
    keep = [0]
    for i in range(1, len(p)):
        if np.linalg.norm(p[i] - p[keep[-1]]) > _EPS:
            keep.append(i)
    q = p[keep]
    if closed and len(q) > 1 and np.linalg.norm(q[0] - q[-1]) <= _EPS:
        q = q[:-1]
    return q


def polyline(points, closed=False) -> np.ndarray:
    """Return the points as an array; optionally append the first point."""
    p = _points(points)
    if closed and np.linalg.norm(p[0] - p[-1]) > _EPS:
        p = np.vstack([p, p[:1]])
    return np.ascontiguousarray(p, dtype=np.float64)


def catmull_rom(points, samples_per_seg=16, closed=False, *, arc_length=False) -> np.ndarray:
    """Sample a uniform Catmull-Rom spline, optionally equally by arc length.

    Closed curves omit the repeated endpoint. With the default parameter
    spacing every control point remains a sample.
    """
    p = _compress(_points(points), closed=bool(closed))
    spp = int(samples_per_seg)
    if spp < 1:
        raise AttaError("bad_arg", "samples_per_seg must be >= 1", path="samples_per_seg",
                        fix="use samples_per_seg >= 1, e.g. 16")
    if len(p) < (3 if closed else 2):
        raise AttaError("bad_arg", "too few distinct Catmull-Rom points", path="points",
                        fix="provide at least two points, or three for a closed curve")
    count = (len(p) if closed else len(p) - 1) * spp + int(not closed)
    if arc_length:
        return resample_arclength(p, count, closed, kind="catmull_rom")
    ext = np.vstack((p[-1:], p, p[:2])) if closed else np.vstack((p[:1], p, p[-1:]))
    a, b, c, d = ext[:-3], ext[1:-2], ext[2:-1], ext[3:]
    t = (np.arange(spp) / spp)[:, None]
    linear = c - a
    quadratic = 2*a - 5*b + 4*c - d
    cubic = 3*(b - c) + d - a
    out = b[:, None] + .5 * t * (linear[:, None] + t * (quadratic[:, None] + t * cubic[:, None]))
    out = out.reshape(-1, p.shape[1])
    return out if closed else np.vstack((out, p[-1]))


def _spline_path(points, kind, closed, degree, knots, weights):
    """Return a vector-valued spline and its distinct active knot spans."""
    from scipy.interpolate import BSpline, CubicHermiteSpline, CubicSpline

    if isinstance(points, BSpline):
        return points, np.unique(points.t[points.k:len(points.t) - points.k]), False
    if isinstance(points, CubicHermiteSpline):
        return points, points.x, False

    p = _points(points)
    if kind in ("bspline", "nurbs"):
        from .nurbs import MAX_DEGREE, _integer, _knots

        k = _integer(min(3, len(p) - 1) if degree is None else degree,
                     "degree", 1, min(MAX_DEGREE, len(p) - 1))
        w = np.ones(len(p)) if weights is None else np.asarray(weights, dtype=float)
        if w.shape != (len(p),) or not np.isfinite(w).all() or np.any(w <= 0.):
            raise AttaError("bad_arg", "invalid NURBS weights", path="weights",
                            fix="provide one finite positive weight per control point")
        if closed and knots is None and np.linalg.norm(p[0] - p[-1]) > _EPS:
            # Uniform periodic extension. Explicit clamped loops (e.g. a
            # rational circle) instead keep their supplied controls and knots.
            p, w = np.vstack((p, p[:k])), np.r_[w, w[:k]]
            knots = np.arange(len(p) + k + 1)
        _, t, _, _ = _knots(knots, len(p), k, "knots")
        w = w / w.max()
        curve = BSpline(t, np.column_stack((p * w[:, None], w)), k)
        return curve, np.unique(t[k:len(p)+1]), True

    p = _compress(p, closed=closed)
    if kind not in ("spline", "catmull_rom") or len(p) < (3 if closed else 2):
        raise AttaError("bad_arg", "invalid spline kind or too few points", path="points",
                        fix="use spline, catmull_rom, bspline or nurbs with distinct points")
    q = np.vstack((p, p[0])) if closed else p
    t = np.arange(len(q), dtype=float)
    if kind == "catmull_rom":
        ext = np.vstack((q[-2] if closed else q[0], q, q[1] if closed else q[-1]))
        curve = CubicHermiteSpline(t, q, .5 * (ext[2:] - ext[:-2]))
    else:
        curve = CubicSpline(t, q, bc_type="periodic" if closed else "not-a-knot")
    return curve, t, False


def _sample_spline(curve, spans, rational, n, closed):
    """Invert the integral of speed on each knot span to numerical precision."""
    from scipy.integrate import quad
    from scipy.optimize import brentq

    def positions(params):
        result = np.moveaxis(curve(params), curve.axis, 0)
        if rational:
            result = result[:, :-1] / result[:, -1:]
        return result

    endpoints = _points(positions(spans[[0, -1]]))
    if closed and np.linalg.norm(endpoints[0] - endpoints[1]) > _EPS:
        raise AttaError("bad_arg", "closed spline endpoints do not coincide", path="points",
                        fix="use a periodic spline or repeat the first endpoint")
    derivative = curve.derivative()

    def speed(u):
        d = derivative(u)
        if rational:
            h = curve(u)
            d = (d[:-1] - h[:-1] * (d[-1] / h[-1])) / h[-1]
        return math.sqrt(float(d @ d))

    def length(a, b):
        return quad(speed, a, b, epsabs=1e-15, epsrel=2e-12)[0]

    cumulative = np.r_[0., np.cumsum([length(a, b) for a, b in zip(spans, spans[1:])])]
    total = cumulative[-1]
    if not np.isfinite(total) or total <= _EPS:
        raise AttaError("bad_arg", "invalid spline length", path="points",
                        fix="provide a finite, nonconstant spline")
    targets = np.linspace(0., total, n, endpoint=not closed)
    params = np.full(n, spans[0], dtype=float)
    for i in range(1, n - int(not closed)):
        s = targets[i]
        j = np.searchsorted(cumulative, s, side="right") - 1
        a, b = spans[j:j + 2]
        # Work on a unit interval even for very short knot spans.
        f = brentq(lambda u: cumulative[j] + length(a, a + u * (b - a)) - s,
                   0., 1., xtol=1e-14)
        params[i] = a + f * (b - a)
    if not closed:
        params[-1] = spans[-1]
    return np.ascontiguousarray(positions(params), dtype=np.float64)


def resample_arclength(points, n, closed=False, *, kind="polyline", degree=None,
                       knots=None, weights=None) -> np.ndarray:
    """Sample equally by length, excluding the duplicate endpoint on a loop.

    Use raw polyline vertices, an interpolating ``spline`` or ``catmull_rom``,
    or ``kind="nurbs"`` with control points, degree, knots and positive weights.
    A SciPy BSpline or CubicSpline can also be supplied directly. Splines
    use adaptive speed integration, independent of any preview tessellation.
    """
    n = int(n)
    if n < 2:
        raise AttaError("bad_arg", "n must be >= 2", path="n", fix="use n >= 2")
    if isinstance(points, Mapping):
        kind = points.get("kind", "nurbs" if "control_points" in points else kind)
        degree = points.get("degree", degree)
        knots = points.get("knots", knots)
        weights = points.get("weights", weights)
        points = points.get("control_points", points.get("points"))
    if kind == "polyline" and any(v is not None for v in (degree, knots, weights)):
        kind = "nurbs"
    if kind != "polyline" or callable(points):
        curve, spans, rational = _spline_path(points, kind, closed, degree, knots, weights)
        return _sample_spline(curve, spans, rational, n, closed)
    p = _compress(_points(points), closed=bool(closed))
    if len(p) < 2:
        raise AttaError("bad_arg", "resample needs >= 2 distinct points", path="points",
                        fix="provide at least two distinct points")
    q = np.vstack([p, p[:1]]) if closed else p
    cum = np.r_[0., np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    s = np.linspace(0.0, cum[-1], n, endpoint=not closed)
    return np.column_stack([np.interp(s, cum, col) for col in q.T])


def _path_stations(path, closed):
    """Prepare chord geometry and normalized arc lengths including the seam."""
    sampled = isinstance(path, Mapping) or callable(path)
    if sampled:
        count = path.get("samples", 64) if isinstance(path, Mapping) else 64
        p = resample_arclength(path, count, closed=closed)
    else:
        p = np.asarray(path, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 2 or not np.isfinite(p).all():
        raise AttaError("bad_arg", "path must be finite (n,3) with n>=2", path="path",
                        fix="pass a 3D polyline with at least two points")
    repeated = closed and np.linalg.norm(p[0] - p[-1]) <= _EPS
    if repeated:
        p = p[:-1]
    if closed and len(p) < 3:
        raise AttaError("bad_arg", "closed path needs at least three points", path="path",
                        fix="provide at least three distinct stations")
    chords = np.diff(np.vstack((p, p[0])) if closed else p, axis=0)
    lengths = np.linalg.norm(chords, axis=1)
    if np.any(lengths <= _EPS):
        raise AttaError("bad_arg", "path has duplicate consecutive points", path="path",
                        fix="remove duplicate consecutive points before sweeping")
    if sampled:
        # Stations already divide the curve into equal arcs. Chord lengths
        # are shorter in high-curvature spans and would bias the correction.
        fraction = np.linspace(0., 1., len(lengths) + 1)
    else:
        fraction = np.r_[0., lengths.cumsum()]
        fraction /= fraction[-1]
    return p, chords / lengths[:, None], lengths, fraction, repeated


def _double_reflection(directions, fraction, up, closed):
    # Angle bisectors are independent of the spacing of adjacent stations.
    if closed:
        t = directions + np.roll(directions, 1, axis=0)
        t = np.vstack((t, t[0]))
    else:
        t = np.vstack((directions[0], directions[1:] + directions[:-1], directions[-1]))
    norms = np.linalg.norm(t, axis=1)
    if np.any(norms <= _EPS):
        raise AttaError("bad_arg", "path reverses direction at a cusp", path="path",
                        fix="round the corner or split the sweep at the reversal")
    t /= norms[:, None]
    hint = np.asarray(up, dtype=float)
    if hint.shape != (3,) or not np.isfinite(hint).all():
        raise AttaError("bad_arg", "invalid up vector", path="up", fix="pass three finite values")
    r = hint - t[0] * (hint @ t[0])
    if np.linalg.norm(r) <= 1e-9:
        alt = np.eye(3)[0 if abs(t[0, 0]) < .9 else 1]
        r = alt - t[0] * (alt @ t[0])
    n = np.empty_like(t)
    n[0] = r / np.linalg.norm(r)

    # The chord and the difference between target and reflected tangent
    # are the two Householder normals. Only transport of r is sequential.
    reflected = t[:-1] - 2 * np.einsum("ij,ij->i", t[:-1], directions)[:, None] * directions
    second = t[1:] - reflected
    d2 = np.einsum("ij,ij->i", second, second)
    coeff = np.divide(2., d2, out=np.zeros_like(d2), where=d2 > 1e-28)
    for i, (v1, v2) in enumerate(zip(directions, second)):
        r = n[i] - (2 * (v1 @ n[i])) * v1
        r -= (coeff[i] * (v2 @ r)) * v2
        r -= (t[i + 1] @ r) * t[i + 1]
        n[i + 1] = r / math.sqrt(r @ r)

    if closed:
        angle = math.atan2(t[0] @ np.cross(n[-1], n[0]), n[-1] @ n[0])
        phase = (angle * fraction)[:, None]
        n = np.cos(phase) * n + np.sin(phase) * np.cross(t, n)
        n[-1] = n[0]
    return t, n, np.cross(t, n)


def parallel_frames(path, up=(0, 0, 1), *, closed=False):
    """Wang et al. double-reflection frames (tangent, normal, binormal).

    For a periodic path transport across the last chord as well, then spread
    the inverse holonomy by arc length. Explicit repeated endpoints receive
    exactly the starting frame. Each returned array has one row per station.
    """
    _, directions, _, fraction, repeated = _path_stations(path, closed)
    t, n, b = _double_reflection(directions, fraction, up, closed)
    if closed and not repeated:
        return t[:-1], n[:-1], b[:-1]
    return t, n, b


def _xy(value, path):
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != 2:
        raise AttaError("bad_arg", "%s must be [x, y]" % path, path=path,
                        fix="pass a 2D coordinate [x, y]")
    try:
        x = float(value[0])
        y = float(value[1])
    except (TypeError, ValueError) as exc:
        raise AttaError("bad_arg", "%s must contain numeric [x, y]" % path,
                        path=path, fix="pass finite numbers") from exc
    if isinstance(value[0], bool) or isinstance(value[1], bool) or not (math.isfinite(x) and math.isfinite(y)):
        raise AttaError("bad_arg", "%s must contain finite numbers" % path,
                        path=path, fix="pass finite [x, y] coordinates")
    return np.array([x, y], dtype=np.float64)


def _arc_from_via(p0, via, p1, path):
    x1, y1 = float(p0[0]), float(p0[1])
    x2, y2 = float(via[0]), float(via[1])
    x3, y3 = float(p1[0]), float(p1[1])
    d = 2.0 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
    scale = max(float(np.linalg.norm(p1 - p0)), float(np.linalg.norm(via - p0)), 1.0)
    if abs(d) <= 1e-9 * scale * scale:
        raise AttaError("bad_arg", "arc via point is collinear with start and end",
                        path=path, fix="pick a non-collinear via point on the arc")
    ux = ((x1 * x1 + y1 * y1) * (y2 - y3) + (x2 * x2 + y2 * y2) * (y3 - y1) + (x3 * x3 + y3 * y3) * (y1 - y2)) / d
    uy = ((x1 * x1 + y1 * y1) * (x3 - x2) + (x2 * x2 + y2 * y2) * (x1 - x3) + (x3 * x3 + y3 * y3) * (x2 - x1)) / d
    center = np.array([ux, uy], dtype=np.float64)
    radius = float(np.linalg.norm(p0 - center))
    a0 = math.atan2(y1 - uy, x1 - ux)
    am = math.atan2(y2 - uy, x2 - ux)
    a1 = math.atan2(y3 - uy, x3 - ux)
    dm = (am - a0) % (2.0 * math.pi)
    d1 = (a1 - a0) % (2.0 * math.pi)
    if d1 <= 1e-12:
        raise AttaError("bad_arg", "arc start and end coincide", path=path,
                        fix="use op='circle' for a full circle")
    if dm < d1:
        sweep = d1
        cw = False
    else:
        sweep = d1 - 2.0 * math.pi
        cw = True
    return center, radius, a0, sweep, cw


def _arc_from_center(p0, p1, center, cw, path):
    r0 = float(np.linalg.norm(p0 - center))
    r1 = float(np.linalg.norm(p1 - center))
    if r0 <= 1e-9 or r1 <= 1e-9:
        raise AttaError("bad_arg", "arc radius must be positive", path=path,
                        fix="move center away from arc endpoints")
    if abs(r0 - r1) > max(1e-4, 1e-3 * max(r0, r1)):
        raise AttaError("bad_arg", "arc start and end are not equidistant from center (r0=%g, r1=%g)" % (r0, r1),
                        path=path, fix="adjust center or endpoint so ||to - center|| == ||from - center||")
    radius = 0.5 * (r0 + r1)
    a0 = math.atan2(p0[1] - center[1], p0[0] - center[0])
    a1 = math.atan2(p1[1] - center[1], p1[0] - center[0])
    if cw:
        sweep = -((a0 - a1) % (2.0 * math.pi))
        if abs(sweep) <= 1e-12:
            sweep = -2.0 * math.pi
    else:
        sweep = (a1 - a0) % (2.0 * math.pi)
        if abs(sweep) <= 1e-12:
            sweep = 2.0 * math.pi
    return radius, a0, sweep


def _arc_tangent(angle, cw):
    return np.array([math.sin(angle), -math.cos(angle)], dtype=np.float64) if cw else np.array(
        [-math.sin(angle), math.cos(angle)], dtype=np.float64)


def eval_sketch_segments(segments, samples_per_arc: int = 24) -> tuple[np.ndarray, list[dict]]:
    """Compile declarative 2D sketch segments into a closed ``(N, 2)`` loop and metadata.

    Supported segment dicts:
    - ``{"op": "start", "at": [x, y]}`` / ``{"op": "move", "to": [x, y]}``
    - ``{"op": "line", "to": [x, y], "tag": ...}``
    - ``{"op": "arc", "to": [x, y], "center": [cx, cy] | "via": [mx, my], "cw": bool, "tag": ...}``
    - ``{"op": "tangent_arc", "to": [x, y], "tag": ...}``
    - ``{"op": "circle", "center": [cx, cy], "radius": r, "tag": ...}``
    - ``{"op": "close", "tag": ...}``
    """
    if not isinstance(segments, (list, tuple)) or len(segments) == 0:
        raise AttaError("bad_arg", "segments must be a non-empty list of segment dicts",
                        path="segments", fix="pass a list of {op, ...} segment objects")
    if isinstance(samples_per_arc, bool):
        raise AttaError("bad_arg", "samples_per_arc must be an integer >= 2",
                        path="samples_per_arc", fix="use samples_per_arc=24")
    spp = int(samples_per_arc)
    if spp < 2:
        raise AttaError("bad_arg", "samples_per_arc must be >= 2",
                        path="samples_per_arc", fix="use samples_per_arc=24")

    # Handle standalone circle loop first.
    ops = [str(s.get("op", "")).lower() if isinstance(s, Mapping) else "" for s in segments]
    if "circle" in ops:
        if len(segments) != 1:
            raise AttaError("bad_arg", "circle segment must be the sole segment in a loop",
                            path="segments", fix="use a single circle segment per loop")
        seg = segments[0]
        if not isinstance(seg, Mapping):
            raise AttaError("bad_arg", "segment must be an object", path="segments[0]",
                            fix="pass a dict")
        center = _xy(seg.get("center"), "segments[0].center")
        r = seg.get("radius")
        if isinstance(r, bool) or not isinstance(r, (int, float)) or not math.isfinite(float(r)) or float(r) <= 0:
            raise AttaError("bad_arg", "circle radius must be a positive finite number",
                            path="segments[0].radius", fix="pass radius > 0")
        radius = float(r)
        n_circ = max(8, 2 * spp)
        theta = np.linspace(0.0, 2.0 * math.pi, n_circ, endpoint=False)
        pts = np.column_stack([center[0] + radius * np.cos(theta),
                               center[1] + radius * np.sin(theta)])
        tag = seg.get("tag")
        if tag is not None:
            tag = str(tag)
        p_start = [float(pts[0, 0]), float(pts[0, 1])]
        meta = [{
            "op": "circle",
            "tag": tag,
            "from": p_start,
            "to": p_start,
            "center": [float(center[0]), float(center[1])],
            "radius": radius,
            "point_range": [0, n_circ],
            "points": [[float(x), float(y)] for x, y in pts],
        }]
        return np.ascontiguousarray(pts, dtype=np.float64), meta

    cursor = None
    start_pt = None
    prev_tangent = None
    loop_pts: list[np.ndarray] = []
    meta: list[dict] = []
    closed_explicitly = False

    for idx, seg in enumerate(segments):
        spath = "segments[%d]" % idx
        if not isinstance(seg, Mapping):
            raise AttaError("bad_arg", "%s must be an object" % spath, path=spath,
                            fix="pass a segment dict like {'op': 'line', 'to': [x, y]}")
        op = str(seg.get("op") or "").lower()
        tag = seg.get("tag")
        if tag is not None:
            tag = str(tag)

        if op in ("start", "move"):
            if meta:
                raise AttaError("bad_arg", "%s can only appear at the beginning of a loop" % op,
                                path=spath, fix="place start/move before drawing segments")
            raw = seg.get("at") if "at" in seg else seg.get("to")
            cursor = _xy(raw, spath + (".at" if "at" in seg else ".to"))
            start_pt = cursor.copy()
            continue

        if closed_explicitly:
            raise AttaError("bad_arg", "no segments allowed after close", path=spath,
                            fix="put close at the end of the loop")

        if cursor is None:
            if "from" in seg:
                cursor = _xy(seg["from"], spath + ".from")
            else:
                cursor = np.array([0.0, 0.0], dtype=np.float64)
            start_pt = cursor.copy()
        elif "from" in seg:
            frm = _xy(seg["from"], spath + ".from")
            if np.linalg.norm(frm - cursor) > 1e-6:
                raise AttaError("bad_arg", "segment from %s does not match current cursor %s" % (frm.tolist(), cursor.tolist()),
                                path=spath + ".from", fix="omit 'from' or match the previous segment's 'to'")

        if op == "close":
            closed_explicitly = True
            if np.linalg.norm(cursor - start_pt) <= 1e-9:
                continue
            p0 = cursor.copy()
            p1 = start_pt.copy()
            d = p1 - p0
            if not loop_pts:
                loop_pts.append(p0.copy())
            start_idx = len(loop_pts) - 1
            meta.append({
                "op": "line",
                "tag": tag,
                "from": [float(p0[0]), float(p0[1])],
                "to": [float(p1[0]), float(p1[1])],
                "point_range": [start_idx, start_idx + 1],
                "points": [[float(p0[0]), float(p0[1])], [float(p1[0]), float(p1[1])]],
            })
            cursor = p1.copy()
            prev_tangent = d / float(np.linalg.norm(d))
            continue

        if op == "line":
            p0 = cursor.copy()
            p1 = _xy(seg.get("to"), spath + ".to")
            d = p1 - p0
            ln = float(np.linalg.norm(d))
            if ln <= 1e-12:
                raise AttaError("bad_arg", "line segment has zero length", path=spath,
                                fix="provide a distinct 'to' coordinate")
            if not loop_pts:
                loop_pts.append(p0.copy())
            start_idx = len(loop_pts) - 1
            closing_here = np.linalg.norm(p1 - start_pt) <= 1e-9 and idx == len(segments) - 1
            if not closing_here:
                loop_pts.append(p1.copy())
            end_idx = len(loop_pts) - 1 if not closing_here else 0
            meta.append({
                "op": "line",
                "tag": tag,
                "from": [float(p0[0]), float(p0[1])],
                "to": [float(p1[0]), float(p1[1])],
                "point_range": [start_idx, end_idx],
                "points": [[float(p0[0]), float(p0[1])], [float(p1[0]), float(p1[1])]],
            })
            cursor = p1.copy()
            prev_tangent = d / ln
            continue

        if op == "arc":
            p0 = cursor.copy()
            p1 = _xy(seg.get("to"), spath + ".to")
            has_center = seg.get("center") is not None
            has_via = seg.get("via") is not None
            if has_center == has_via:
                raise AttaError("bad_arg", "arc requires exactly one of 'center' or 'via'",
                                path=spath, fix="provide center=[cx,cy] or via=[mx,my]")
            if has_via:
                via = _xy(seg["via"], spath + ".via")
                center, radius, a0, sweep, cw = _arc_from_via(p0, via, p1, spath)
            else:
                center = _xy(seg["center"], spath + ".center")
                cw = bool(seg.get("cw", False))
                radius, a0, sweep = _arc_from_center(p0, p1, center, cw, spath)
                a_mid = a0 + 0.5 * sweep
                via = np.array([center[0] + radius * math.cos(a_mid),
                                center[1] + radius * math.sin(a_mid)], dtype=np.float64)

            if not loop_pts:
                loop_pts.append(p0.copy())
            start_idx = len(loop_pts) - 1
            closing_here = np.linalg.norm(p1 - start_pt) <= 1e-9 and idx == len(segments) - 1
            angles = np.linspace(a0, a0 + sweep, spp + 1)
            seg_pts = np.column_stack([center[0] + radius * np.cos(angles),
                                       center[1] + radius * np.sin(angles)])
            seg_pts[0] = p0
            seg_pts[-1] = p1
            interior = seg_pts[1:-1] if closing_here else seg_pts[1:]
            for pt in interior:
                loop_pts.append(pt.copy())
            end_idx = 0 if closing_here else len(loop_pts) - 1
            a1 = a0 + sweep
            meta.append({
                "op": "arc",
                "tag": tag,
                "from": [float(p0[0]), float(p0[1])],
                "to": [float(p1[0]), float(p1[1])],
                "center": [float(center[0]), float(center[1])],
                "radius": float(radius),
                "via": [float(via[0]), float(via[1])],
                "cw": bool(cw),
                "start_deg": math.degrees(a0),
                "end_deg": math.degrees(a1),
                "sweep_deg": math.degrees(sweep),
                "point_range": [start_idx, end_idx],
                "points": [[float(x), float(y)] for x, y in seg_pts],
            })
            cursor = p1.copy()
            prev_tangent = _arc_tangent(a1, cw)
            continue

        if op == "tangent_arc":
            if prev_tangent is None:
                raise AttaError("bad_arg", "tangent_arc requires a preceding segment for its entry tangent",
                                path=spath, fix="precede tangent_arc with a line or arc segment")
            p0 = cursor.copy()
            p1 = _xy(seg.get("to"), spath + ".to")
            d = p1 - p0
            ln = float(np.linalg.norm(d))
            if ln <= 1e-12:
                raise AttaError("bad_arg", "tangent_arc endpoint coincides with start",
                                path=spath, fix="provide a distinct 'to' coordinate")
            t0 = prev_tangent / float(np.linalg.norm(prev_tangent))
            n0 = np.array([-t0[1], t0[0]], dtype=np.float64)
            denom = float(np.dot(d, n0))
            if abs(denom) <= 1e-9 * ln:
                if float(np.dot(d, t0)) <= 0.0:
                    raise AttaError("bad_arg", "tangent_arc cannot reverse 180 degrees collinearly",
                                    path=spath, fix="use an explicit arc with center or via")
                # Collinear forward: degenerate straight segment.
                if not loop_pts:
                    loop_pts.append(p0.copy())
                start_idx = len(loop_pts) - 1
                closing_here = np.linalg.norm(p1 - start_pt) <= 1e-9 and idx == len(segments) - 1
                if not closing_here:
                    loop_pts.append(p1.copy())
                end_idx = 0 if closing_here else len(loop_pts) - 1
                meta.append({
                    "op": "line",
                    "tag": tag,
                    "from": [float(p0[0]), float(p0[1])],
                    "to": [float(p1[0]), float(p1[1])],
                    "point_range": [start_idx, end_idx],
                    "points": [[float(p0[0]), float(p0[1])], [float(p1[0]), float(p1[1])]],
                })
                cursor = p1.copy()
                prev_tangent = d / ln
                continue

            s = (ln * ln) / (2.0 * denom)
            center = p0 + s * n0
            cw = bool(s < 0.0)
            radius = abs(s)
            a0 = math.atan2(p0[1] - center[1], p0[0] - center[0])
            a1 = math.atan2(p1[1] - center[1], p1[0] - center[0])
            if cw:
                sweep = -((a0 - a1) % (2.0 * math.pi))
                if abs(sweep) <= 1e-12:
                    sweep = -2.0 * math.pi
            else:
                sweep = (a1 - a0) % (2.0 * math.pi)
                if abs(sweep) <= 1e-12:
                    sweep = 2.0 * math.pi
            a_mid = a0 + 0.5 * sweep
            via = np.array([center[0] + radius * math.cos(a_mid),
                            center[1] + radius * math.sin(a_mid)], dtype=np.float64)
            if not loop_pts:
                loop_pts.append(p0.copy())
            start_idx = len(loop_pts) - 1
            closing_here = np.linalg.norm(p1 - start_pt) <= 1e-9 and idx == len(segments) - 1
            angles = np.linspace(a0, a0 + sweep, spp + 1)
            seg_pts = np.column_stack([center[0] + radius * np.cos(angles),
                                       center[1] + radius * np.sin(angles)])
            seg_pts[0] = p0
            seg_pts[-1] = p1
            interior = seg_pts[1:-1] if closing_here else seg_pts[1:]
            for pt in interior:
                loop_pts.append(pt.copy())
            end_idx = 0 if closing_here else len(loop_pts) - 1
            a1_eff = a0 + sweep
            meta.append({
                "op": "tangent_arc",
                "tag": tag,
                "from": [float(p0[0]), float(p0[1])],
                "to": [float(p1[0]), float(p1[1])],
                "center": [float(center[0]), float(center[1])],
                "radius": float(radius),
                "via": [float(via[0]), float(via[1])],
                "cw": cw,
                "start_deg": math.degrees(a0),
                "end_deg": math.degrees(a1_eff),
                "sweep_deg": math.degrees(sweep),
                "point_range": [start_idx, end_idx],
                "points": [[float(x), float(y)] for x, y in seg_pts],
            })
            cursor = p1.copy()
            prev_tangent = _arc_tangent(a1_eff, cw)
            continue

        raise AttaError("bad_arg", "unknown sketch segment op %r" % op, path=spath + ".op",
                        fix="use line, arc, tangent_arc, circle, start, move, or close")

    if not meta or start_pt is None or cursor is None:
        raise AttaError("bad_arg", "segments produced no geometric edges", path="segments",
                        fix="add line/arc/circle segments")

    # Auto-close if not already closed back to start_pt.
    if np.linalg.norm(cursor - start_pt) > 1e-9:
        p0 = cursor.copy()
        p1 = start_pt.copy()
        start_idx = len(loop_pts) - 1
        meta.append({
            "op": "line",
            "tag": None,
            "implicit_close": True,
            "from": [float(p0[0]), float(p0[1])],
            "to": [float(p1[0]), float(p1[1])],
            "point_range": [start_idx, 0],
            "points": [[float(p0[0]), float(p0[1])], [float(p1[0]), float(p1[1])]],
        })

    arr = _compress(np.asarray(loop_pts, dtype=np.float64), closed=True)
    if len(arr) < 3:
        raise AttaError("bad_arg", "sketch loop must enclose >= 3 distinct points",
                        path="segments", fix="add more non-collinear segments")
    return np.ascontiguousarray(arr, dtype=np.float64), meta
