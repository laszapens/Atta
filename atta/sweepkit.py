# -*- coding: utf-8 -*-
"""Sweeps, lofts and pipes with rotation-minimising frames.

v1.2's ``sweep`` used a fixed up-vector, so a path that turned more than 90°
flipped the profile and a closed loop twisted shut.  That is why a cable, a
handle or a hose could not be modelled: the primitive existed but the frame
maths did not.

This module supplies the missing maths:

``sweep_frames``
    Rotation-minimising frames by the **double reflection** method (Wang,
    Jüttler, Zheng & Liu 2008).  The frame is parallel-transported along the
    path, so the profile never spins and a closed path closes without twist.

``sweep_profile``
    Sweep an arbitrary 2D profile along a 3D path, with per-station scale,
    twist and roll.  Caps are generated for open paths.

``pipe``
    A circular tube along a path — the cable/hose/handle case, with optional
    inner radius for a hollow tube.

``loft_sections``
    Loft through sections with **correspondence matching**: sections are
    resampled to a common count, aligned by minimising the total squared
    distance over a cyclic shift, and oriented consistently.  That is what
    stops a loft from pinching into a bow-tie when two sections are rotated
    relative to each other.

All lengths are metres; the feature-graph boundary converts from mm.
"""

from __future__ import annotations

import math

import numpy as np

from . import curves
from ._polygons import triangulate_polygon
from .errors import AttaError
from .mesh import Mesh

__all__ = [
    "sweep_frames",
    "sweep_profile",
    "pipe",
    "loft_sections",
    "resample_loop",
    "align_loops",
]


# ---------------------------------------------------------------- frames

def sweep_frames(path, *, closed=False, up_hint=(0.0, 0.0, 1.0)):
    """Return Wang double-reflection frames, including periodic twist closure."""
    return curves.parallel_frames(path, up=up_hint, closed=closed)


# ---------------------------------------------------------------- loops

def resample_loop(loop, count):
    """Resample a closed 2D loop to ``count`` points by arc length."""
    p = np.asarray(loop, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 3:
        raise AttaError("bad_arg", "loop must be (n>=3, 2)", path="loop",
                        fix="pass a closed 2D polygon")
    return curves.resample_arclength(p, max(3, int(count)), closed=True)


def align_loops(a, b):
    """Minimise squared correspondence distance over all phases and windings.

    Only the cross term depends on phase. Circular correlation evaluates it
    for all shifts in O(n log n), in the original common coordinate frame.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2 or not len(a):
        raise AttaError("bad_arg", "align_loops needs equal point counts and dimensions",
                        path="loop", fix="resample both loops to the same shape")
    ac = np.fft.rfft(a - a.mean(axis=0), axis=0)
    bc = b - b.mean(axis=0)
    scores = []
    for ring in (bc, bc[::-1]):
        corr = (ac * np.fft.rfft(ring, axis=0).conj()).sum(axis=1)
        scores.append(np.fft.irfft(corr, n=len(a)))
    winding, shift = divmod(int(np.argmax(scores)), len(a))
    return np.roll(b[::-1] if winding else b, shift, axis=0)


def _strip_faces(m, k, closed, closed_section=True):
    """Two consistently wound triangles per quad, wrapping each axis separately."""
    idx = np.arange(m * k).reshape(m, k)
    a = idx if closed else idx[:-1]
    d = np.roll(idx, -1, axis=0)[:len(a)]
    b, c = np.roll(a, -1, axis=1), np.roll(d, -1, axis=1)
    faces = np.stack((a, b, c, a, c, d), axis=-1)
    if not closed_section:
        faces = faces[:, :-1]
    return faces.reshape(-1, 3)


def _cap_faces(rings):
    """Triangulate both rims, including concave sections."""
    start = np.asarray(triangulate_polygon(rings[0]))[:, ::-1]
    end = np.asarray(triangulate_polygon(rings[-1])) + (len(rings) - 1) * len(rings[0])
    return np.vstack((start, end))


# ---------------------------------------------------------------- sweep

def _sweep_rings(prof, path, closed, scales, twist_deg, roll_deg, up_hint, miter_limit):
    p, unit, lengths, fraction, repeated = curves._path_stations(path, closed)
    _, normal, binormal = curves._double_reflection(unit, fraction, up_hint, closed)
    if closed:
        normal, binormal = normal[:-1], binormal[:-1]
    if scales is None or np.isscalar(scales):
        sc = np.full(len(p), 1. if scales is None else float(scales))
    else:
        sc = np.asarray(scales, dtype=float).reshape(-1)
        if repeated and len(sc) == len(p) + 1 and sc[0] == sc[-1]:
            sc = sc[:-1]
        if len(sc) != len(p):
            raise AttaError("bad_arg", "scales must have one value per station",
                            path="scales", fix="pass %d values" % len(p))
    if np.any(sc <= 0.) or not np.isfinite(sc).all():
        raise AttaError("bad_arg", "scales must be finite and positive",
                        path="scales", fix="use scales >= 0.001")
    limit = float(miter_limit)
    if not math.isfinite(limit) or limit < 1.:
        raise AttaError("bad_arg", "miter_limit must be finite and >= 1",
                        path="miter_limit", fix="use miter_limit=4")

    angle = np.deg2rad(float(roll_deg) + float(twist_deg) * fraction[:len(p)])
    ca, sa = np.cos(angle)[:, None], np.sin(angle)[:, None]
    frame = np.stack((normal * ca + binormal * sa, binormal * ca - normal * sa), axis=1)
    offsets = (prof @ frame) * sc[:, None, None]

    # The miter plane bisects the two incident directions. Stretch only the
    # in-plane bend component by sec(turn/2), preserving the other dimension.
    incoming = np.roll(unit, 1, axis=0) if closed else np.vstack((unit[0], unit))
    outgoing = unit if closed else np.vstack((unit, unit[-1]))
    bend = outgoing - incoming
    sin_half = .5 * np.linalg.norm(bend, axis=1)
    cos_half = .5 * np.linalg.norm(incoming + outgoing, axis=1)
    if np.any(cos_half < 1. / limit - 1e-14):
        raise AttaError("bad_arg", "corner exceeds miter_limit", path="path",
                        fix="round the corner or increase miter_limit for a longer joint")
    bend /= np.maximum(2. * sin_half[:, None], 1e-15)
    projection = np.einsum("ijk,ik->ij", offsets, bend)
    offsets += ((1. / cos_half - 1.)[:, None] * projection)[:, :, None] * bend[:, None]
    # Each longitudinal edge needs a positive run along its chord. Compare
    # corresponding profile points so reverse bends on opposite sides do
    # not spuriously add both maximum setbacks.
    setback = projection * (sin_half / cos_half)[:, None]
    occupied = setback + np.roll(setback, -1, axis=0)
    if np.any(occupied[:len(lengths)] >= lengths[:, None] * (1. - 1e-12)):
        raise AttaError("bad_arg", "sweep would self-intersect at a corner", path="path",
                        fix="reduce the section size, lengthen the segment or round the corner")
    return p[:, None, :], offsets


def sweep_profile(section_xy, path, *, closed=False, scales=None,
                  twist_deg=0.0, roll_deg=0.0, caps=True,
                  up_hint=(0.0, 0.0, 1.0), closed_section=True, miter_limit=4.) -> Mesh:
    """Sweep a profile on a polyline or an arc-length sampled spline path.

    The path may be a station array or a mapping with kind, points (or
    control_points), samples and optional degree, knots, weights. Twist is
    distributed by path length. Reject excessive miters and overlapping
    adjacent joints before generating faces.
    """
    prof = np.asarray(section_xy, dtype=np.float64)
    if prof.ndim == 2 and closed_section and len(prof) and np.array_equal(prof[0], prof[-1]):
        prof = prof[:-1]
    if prof.ndim != 2 or prof.shape[1] != 2 or len(prof) < 3 or not np.isfinite(prof).all():
        raise AttaError("bad_arg", "section_xy must be finite (n>=3, 2)", path="section_xy",
                        fix="pass a closed 2D profile")
    center, offsets = _sweep_rings(prof, path, closed, scales, twist_deg, roll_deg,
                                   up_hint, miter_limit)
    rings = center + offsets
    m, k = rings.shape[:2]
    faces = _strip_faces(m, k, closed, closed_section)
    if caps and not closed and closed_section:
        faces = np.vstack((faces, _cap_faces(rings)))
    return _finish_sweep(rings.reshape(-1, 3), faces, mesh_meta(closed, m, k))


def mesh_meta(closed, stations, section_pts):
    return {"sweep": {"closed_path": bool(closed), "stations": int(stations),
                      "section_points": int(section_pts)}}


def _finish_sweep(verts, faces, meta):
    from .mesh import oriented, weld
    m = Mesh(verts, faces, dict(meta))
    m = weld(m, 1e-12)
    return oriented(m)


# ---------------------------------------------------------------- pipe

def pipe(path, radius, *, inner_radius=None, closed=False, segments=24,
         caps=True, up_hint=(0.0, 0.0, 1.0), miter_limit=4.) -> Mesh:
    """A circular tube along ``path``.

    ``inner_radius`` makes it hollow (a real tube with a wall), which is the
    difference between a cable and a pipe.
    """
    r = float(radius)
    if not math.isfinite(r) or r <= 0.0:
        raise AttaError("bad_arg", "radius must be positive", path="radius",
                        fix="use radius > 0")
    segments = max(3, int(segments))
    ang = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
    outer = np.column_stack([r * np.cos(ang), r * np.sin(ang)])

    if inner_radius is None:
        return sweep_profile(outer, path, closed=closed, caps=caps,
                             up_hint=up_hint, miter_limit=miter_limit)

    ri = float(inner_radius)
    if not math.isfinite(ri) or ri <= 0.0 or ri >= r:
        raise AttaError("bad_arg", "inner_radius must be positive and < radius",
                        path="inner_radius", fix="use inner_radius < radius")
    center, offsets = _sweep_rings(outer, path, closed, None, 0., 0., up_hint, miter_limit)
    m, k = offsets.shape[:2]
    verts = np.vstack((center + offsets, center + (ri / r) * offsets)).reshape(-1, 3)
    wall = _strip_faces(m, k, closed)
    faces = [wall, wall[:, ::-1] + m * k]
    if caps and not closed:
        # Bridge concentric rings with opposite winding at the two ends.
        annulus = _strip_faces(2, k, False)
        annulus[annulus >= k] += (m - 1) * k
        faces.extend((annulus[:, ::-1], annulus + (m - 1) * k))
    return _finish_sweep(verts, np.vstack(faces),
                         {"pipe": {"hollow": True, "stations": m, "segments": k}})


# ---------------------------------------------------------------- loft

def loft_sections(sections, *, closed_ring=True, caps=True,
                  resample=None, align=True) -> Mesh:
    """Loft through 2D or 3D sections with correspondence matching.

    Sections may be:

    * ``(n, 2)`` — a planar loop, placed at ``z = index``.
    * ``(n, 3)`` — a 3D ring.

    ``resample`` forces every section to the same point count (default: the
    max count present). ``align`` searches circular phases and windings of
    closed rings, or just the two endpoint orders of open sections.
    """
    if not isinstance(sections, (list, tuple)) or len(sections) < 2:
        raise AttaError("bad_arg", "loft needs at least two sections",
                        path="sections", fix="pass two or more rings")
    rings = []
    for i, s in enumerate(sections):
        arr = np.asarray(s, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] not in (2, 3) or len(arr) < 3:
            raise AttaError("bad_arg", "section %d must be (n>=3, 2 or 3)" % i,
                            path="sections[%d]" % i,
                            fix="pass a closed ring of points")
        if not np.isfinite(arr).all():
            raise AttaError("bad_arg", "section %d contains NaN or Inf" % i,
                            path="sections[%d]" % i,
                            fix="remove non-finite coordinates")
        if arr.shape[1] == 2:
            arr = np.column_stack([arr, np.full(len(arr), float(i))])
        if closed_ring and np.array_equal(arr[0], arr[-1]):
            arr = arr[:-1]
        if len(arr) < 3:
            raise AttaError("bad_arg", "loft ring has too few points", path="sections",
                            fix="use at least three distinct vertices")
        rings.append(arr)

    k = max(3, int(resample) if resample else max(map(len, rings)))
    prepared = []
    for ring in rings:
        if len(ring) != k:
            ring = curves.resample_arclength(ring, k, closed=closed_ring)
        if align and prepared:
            prev = prepared[-1]
            if closed_ring:
                ring = align_loops(prev, ring)
            elif np.sum((prev - ring[::-1]) ** 2) < np.sum((prev - ring) ** 2):
                ring = ring[::-1]
        prepared.append(ring)

    m = len(prepared)
    faces = _strip_faces(m, k, False, closed_ring)
    if caps and closed_ring:
        faces = np.vstack((faces, _cap_faces(prepared)))
    return _finish_sweep(np.vstack(prepared), faces,
                         {"loft": {"sections": m, "section_points": k}})
