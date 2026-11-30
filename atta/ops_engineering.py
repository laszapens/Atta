# -*- coding: utf-8 -*-
"""Universal mechanical & engineering geometry ops (Atta 1.3.1beta).

Pure-Python (NumPy + SciPy + Manifold3D) parametric building blocks designed
for blank-slate modeling without baked-in recipes.  Every op takes SI metres
after ``features._prepare_extra`` unit conversion and returns a watertight
:class:`atta.mesh.Mesh`.

Registered ops
--------------
* ``rounded_box`` — Box with smooth rounded vertical (and optional top/bottom) edges.
* ``slot``        — Stadium/oblong solid extrusion.
* ``slot_cut``    — Subtract a stadium/oblong slot directly from an input solid.
* ``hole``        — Drill a precision through/blind/counterbored/countersunk hole.
* ``rib``         — Structural stiffener wall or triangular/trapezoidal gusset rib.
* ``boss``        — Parametric mounting boss / standoff with optional bore, counterbore, flange, and radial gussets.
* ``shell``       — Hollow any closed solid to uniform wall thickness with optional open faces.
* ``helix``       — Parametric helical sweep (springs, screw threads, augers, spiral ramps).
* ``gear_solid``  — Parametric involute spur or helical gear solid primitive.
* ``twist``       — Parametric axial twist deformation (with automatic edge subdivision).
* ``taper``       — Parametric axial taper / draft deformation.
* ``bend``        — Parametric circular-arc bending deformation.
* ``split_plane`` — Exact manifold half-space clipping by an arbitrary plane.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np

from . import boolean as _B
from . import curves as _C
from . import features as _F
from . import kit as _K
from . import mesh as _M
from . import primitives as _P
from . import surfaces as _S
from .errors import AttaError
from .mesh import Mesh


# ------------------------------------------------------------------ helpers

def _unit(v, default=(0.0, 0.0, 1.0)) -> np.ndarray:
    arr = np.asarray(v if v is not None else default, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(arr))
    if n < 1e-12 or not math.isfinite(n):
        return np.asarray(default, dtype=np.float64)
    return arr / n


def _axis_vec(axis) -> np.ndarray:
    if isinstance(axis, str):
        a = axis.strip().lower()
        table = {
            "x": (1, 0, 0), "+x": (1, 0, 0), "-x": (-1, 0, 0),
            "y": (0, 1, 0), "+y": (0, 1, 0), "-y": (0, -1, 0),
            "z": (0, 0, 1), "+z": (0, 0, 1), "-z": (0, 0, -1),
        }
        if a in table:
            return np.asarray(table[a], dtype=np.float64)
    return _unit(axis)


def _frame_from_z(z_axis: np.ndarray) -> np.ndarray:
    z = _unit(z_axis)
    h = np.array([1.0, 0.0, 0.0]) if abs(float(z[0])) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = _unit(np.cross(h, z))
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def _orient_from_z(mesh: Mesh, axis, center=(0.0, 0.0, 0.0)) -> Mesh:
    R = _frame_from_z(_axis_vec(axis))
    c = np.asarray(center, dtype=np.float64).reshape(3)
    verts = mesh.verts @ R.T + c
    return Mesh(verts, mesh.faces.copy(), dict(mesh.meta))


def _subdivide_longest(mesh: Mesh, max_edge: float, max_passes: int = 4) -> Mesh:
    """Midpoint-subdivide triangles whose longest edge exceeds ``max_edge`` (metres)."""
    if max_edge <= 0.0 or len(mesh.faces) == 0:
        return mesh
    verts = np.asarray(mesh.verts, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    for _ in range(max_passes):
        v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
        e01 = np.linalg.norm(v1 - v0, axis=1)
        e12 = np.linalg.norm(v2 - v1, axis=1)
        e20 = np.linalg.norm(v0 - v2, axis=1)
        longest = np.maximum(np.maximum(e01, e12), e20)
        if float(longest.max()) <= max_edge or len(faces) > 60000:
            break
        # Uniform 1->4 midpoint split on all faces to preserve watertightness (no T-junctions)
        edge_map: dict[tuple[int, int], int] = {}
        new_verts = list(verts)

        def midpoint(a: int, b: int) -> int:
            key = (a, b) if a < b else (b, a)
            idx = edge_map.get(key)
            if idx is None:
                idx = len(new_verts)
                new_verts.append(0.5 * (verts[a] + verts[b]))
                edge_map[key] = idx
            return idx

        new_faces = []
        for f in faces:
            a, b, c = int(f[0]), int(f[1]), int(f[2])
            ab = midpoint(a, b)
            bc = midpoint(b, c)
            ca = midpoint(c, a)
            new_faces.extend([
                (a, ab, ca),
                (ab, b, bc),
                (ca, bc, c),
                (ab, bc, ca),
            ])
        verts = np.asarray(new_verts, dtype=np.float64)
        faces = np.asarray(new_faces, dtype=np.int64)
    return _M.oriented(_M.weld(Mesh(verts, faces, dict(mesh.meta)), 1e-9))


# ------------------------------------------------------------------ rounded_box

def _rounded_box_op(*, size, radius=0.0, center=(0.0, 0.0, 0.0), segments=12) -> Mesh:
    sx, sy, sz = (float(x) for x in np.asarray(size, dtype=np.float64).reshape(3))
    if sx <= 0 or sy <= 0 or sz <= 0:
        raise AttaError("bad_arg", "rounded_box size components must be > 0",
                        path="args.size", fix="pass positive [x, y, z]")
    r = max(0.0, float(radius))
    r = min(r, 0.499 * min(sx, sy))
    seg = max(3, int(segments))
    loop = _K.rounded_rect(sx, sy, r, per_corner=seg)
    m = _S.extrude(loop, sz)
    c = np.asarray(center, dtype=np.float64).reshape(3)
    m = m.transform(translate=(c[0], c[1], c[2] - 0.5 * sz))
    return _M.oriented(_M.weld(m, 1e-9))


# ------------------------------------------------------------------ slot / slot_cut

def _stadium_loop(length: float, width: float, segments: int = 16) -> np.ndarray:
    r = 0.5 * width
    straight = max(0.0, length - width)
    if straight <= 1e-9:
        ang = np.linspace(0.0, 2.0 * math.pi, max(12, 2 * segments), endpoint=False)
        return np.column_stack([r * np.cos(ang), r * np.sin(ang)])
    half_s = 0.5 * straight
    a_r = np.linspace(-0.5 * math.pi, 0.5 * math.pi, max(4, segments))
    a_l = np.linspace(0.5 * math.pi, 1.5 * math.pi, max(4, segments))
    right = np.column_stack([half_s + r * np.cos(a_r), r * np.sin(a_r)])
    left = np.column_stack([-half_s + r * np.cos(a_l), r * np.sin(a_l)])
    return np.vstack([right, left])


def _slot_op(*, length, width, height, center=(0.0, 0.0, 0.0), axis="z",
             angle_deg=0.0, segments=16) -> Mesh:
    length, width, height = float(length), float(width), float(height)
    if length <= 0 or width <= 0 or height <= 0:
        raise AttaError("bad_arg", "slot length/width/height must be > 0",
                        path="args", fix="pass positive dimensions")
    loop = _stadium_loop(length, width, int(segments))
    if abs(float(angle_deg)) > 1e-9:
        rad = math.radians(float(angle_deg))
        ca, sa = math.cos(rad), math.sin(rad)
        rot = np.array([[ca, -sa], [sa, ca]], dtype=np.float64)
        loop = loop @ rot.T
    m = _S.extrude(loop, height)
    m = m.transform(translate=(0.0, 0.0, -0.5 * height))
    return _M.oriented(_M.weld(_orient_from_z(m, axis, center), 1e-9))


def _slot_cut_op(*, mesh, length, width, depth=None, center=(0.0, 0.0, 0.0),
                 axis="z", angle_deg=0.0, segments=16) -> Mesh:
    b = _M.bbox(mesh)
    diag = float(np.linalg.norm(np.asarray(b["max"]) - np.asarray(b["min"])))
    h = float(depth) if depth is not None else max(diag * 2.2, 0.02)
    cutter = _slot_op(length=length, width=width, height=h, center=center,
                      axis=axis, angle_deg=angle_deg, segments=segments)
    return _B.difference(mesh, cutter)


# ------------------------------------------------------------------ hole

def _hole_op(*, mesh, radius, center=(0.0, 0.0, 0.0), axis="z", depth=None,
             through=True, counterbore_radius=0.0, counterbore_depth=0.0,
             countersink_radius=0.0, countersink_angle_deg=90.0,
             segments=48) -> Mesh:
    r = float(radius)
    if r <= 0:
        raise AttaError("bad_arg", "hole radius must be > 0", path="args.radius",
                        fix="pass radius > 0")
    seg = max(8, int(segments))
    b = _M.bbox(mesh)
    diag = float(np.linalg.norm(np.asarray(b["max"]) - np.asarray(b["min"])))
    c = np.asarray(center, dtype=np.float64).reshape(3)
    ax = _axis_vec(axis)
    # Build cutter along local +Z, with z=0 at `center` and cutting toward -Z (or both sides if through)
    if bool(through) and depth is None:
        h = max(diag * 2.2, 0.02)
        cutter = _P.cylinder(r, h, center=(0.0, 0.0, 0.0), axis="z", segments=seg)
    else:
        d = float(depth) if depth is not None else max(diag, 0.01)
        pad = max(1e-3, 0.05 * d)
        cutter = _P.cylinder(r, d + pad, center=(0.0, 0.0, 0.5 * (pad - d)),
                             axis="z", segments=seg)
    cb_r = float(counterbore_radius or 0.0)
    cb_d = float(counterbore_depth or 0.0)
    if cb_r > r and cb_d > 0.0:
        pad = max(1e-3, 0.1 * cb_d)
        cb = _P.cylinder(cb_r, cb_d + pad, center=(0.0, 0.0, 0.5 * (pad - cb_d)),
                         axis="z", segments=seg)
        cutter = _B.union(cutter, cb)
    cs_r = float(countersink_radius or 0.0)
    if cs_r > r:
        half_ang = math.radians(max(10.0, min(170.0, float(countersink_angle_deg))) * 0.5)
        cs_d = (cs_r - r) / max(math.tan(half_ang), 1e-6)
        cs = _P.cone(r, cs_r, cs_d, center=(0.0, 0.0, -0.5 * cs_d), axis="z", segments=seg)
        pad_c = _P.cylinder(cs_r, max(1e-3, 0.2 * cs_d),
                            center=(0.0, 0.0, 0.5 * max(1e-3, 0.2 * cs_d)),
                            axis="z", segments=seg)
        cutter = _B.union(cutter, _B.union(cs, pad_c))
    cutter = _orient_from_z(cutter, ax, c)
    return _B.difference(mesh, cutter)


# ------------------------------------------------------------------ rib

def _rib_op(*, start, end, height, thickness, up=(0.0, 0.0, 1.0),
            taper=0.0, top_length_ratio=None) -> Mesh:
    p0 = np.asarray(start, dtype=np.float64).reshape(3)
    p1 = np.asarray(end, dtype=np.float64).reshape(3)
    h = float(height)
    t = float(thickness)
    if h <= 0 or t <= 0:
        raise AttaError("bad_arg", "rib height and thickness must be > 0",
                        path="args", fix="pass positive height and thickness")
    span = p1 - p0
    L = float(np.linalg.norm(span))
    if L <= 1e-9:
        raise AttaError("bad_arg", "rib start and end must be distinct",
                        path="args.end", fix="separate start and end points")
    ex = span / L
    ez_raw = _unit(up)
    ez = ez_raw - ex * float(np.dot(ez_raw, ex))
    if float(np.linalg.norm(ez)) < 1e-8:
        ez = _frame_from_z(ex)[:, 0]
    else:
        ez = _unit(ez)
    ey = np.cross(ez, ex)

    # Profile in (x along span, z along up) plane:
    # taper=0 -> rectangle (0,0)-(L,0)-(L,h)-(0,h)
    # taper=1 -> right triangular gusset (0,0)-(L,0)-(0,h)
    tap = max(0.0, min(1.0, float(taper)))
    top_L = L * (1.0 - tap) if top_length_ratio is None else L * max(0.0, min(1.0, float(top_length_ratio)))
    if top_L <= 1e-6:
        pts_2d = np.array([[0.0, 0.0], [L, 0.0], [0.0, h]], dtype=np.float64)
    else:
        pts_2d = np.array([[0.0, 0.0], [L, 0.0], [top_L, h], [0.0, h]], dtype=np.float64)

    # Extrude in local XY then map (x -> ex, y -> ez, z -> ey centered)
    m = _S.extrude(pts_2d, t)
    v = m.verts
    world = (p0[None, :]
             + v[:, 0:1] * ex[None, :]
             + v[:, 1:2] * ez[None, :]
             + (v[:, 2:3] - 0.5 * t) * ey[None, :])
    return _M.oriented(_M.weld(Mesh(world, m.faces.copy()), 1e-9))


# ------------------------------------------------------------------ boss

def _boss_op(*, radius, height, center=(0.0, 0.0, 0.0), axis="z",
             hole_radius=0.0, hole_depth=None,
             counterbore_radius=0.0, counterbore_depth=0.0,
             flange_radius=0.0, flange_height=0.0,
             gussets=0, gusset_length=0.0, gusset_height=0.0,
             gusset_thickness=0.0, segments=48) -> Mesh:
    r = float(radius)
    h = float(height)
    if r <= 0 or h <= 0:
        raise AttaError("bad_arg", "boss radius and height must be > 0",
                        path="args", fix="pass positive radius and height")
    seg = max(12, int(segments))
    body = _P.cylinder(r, h, center=(0.0, 0.0, 0.5 * h), axis="z", segments=seg)

    fr = float(flange_radius or 0.0)
    fh = float(flange_height or 0.0)
    if fr > r and fh > 0.0:
        fl = _P.cylinder(fr, fh, center=(0.0, 0.0, 0.5 * fh), axis="z", segments=seg)
        body = _B.union(body, fl)

    ng = int(gussets or 0)
    if ng > 0:
        g_len = float(gusset_length) if gusset_length else max(r * 0.8, (fr - r) if fr > r else r * 0.7)
        g_h = float(gusset_height) if gusset_height else h * 0.75
        g_t = float(gusset_thickness) if gusset_thickness else max(0.0012, r * 0.22)
        for k in range(ng):
            ang = 2.0 * math.pi * k / ng
            ca, sa = math.cos(ang), math.sin(ang)
            r0 = r * 0.65
            r1 = r + g_len
            rib = _rib_op(
                start=(r0 * ca, r0 * sa, 0.0),
                end=(r1 * ca, r1 * sa, 0.0),
                height=g_h,
                thickness=g_t,
                up=(0.0, 0.0, 1.0),
                taper=1.0,
            )
            body = _B.union(body, rib)

    hr = float(hole_radius or 0.0)
    if hr > 0.0:
        if hr >= r * 0.98:
            raise AttaError("bad_arg", "boss hole_radius must be smaller than boss radius",
                            path="args.hole_radius", fix="reduce hole_radius")
        through = hole_depth is None
        body = _hole_op(
            mesh=body,
            radius=hr,
            center=(0.0, 0.0, h),
            axis="z",
            depth=hole_depth,
            through=through,
            counterbore_radius=counterbore_radius,
            counterbore_depth=counterbore_depth,
            segments=seg,
        )

    return _M.oriented(_M.weld(_orient_from_z(body, axis, center), 1e-9))


# ------------------------------------------------------------------ shell

def _shell_op(*, mesh, thickness, open_faces=None, resolution=0,
              direction="inward") -> Mesh:
    """Hollow a closed solid to uniform ``thickness`` with optional open faces."""
    t = float(thickness)
    if t <= 0.0:
        raise AttaError("bad_arg", "shell thickness must be > 0",
                        path="args.thickness", fix="pass thickness > 0")
    b = _M.bbox(mesh)
    mn = np.asarray(b["min"], dtype=np.float64)
    mx = np.asarray(b["max"], dtype=np.float64)
    span = mx - mn
    if float(np.min(span)) <= 2.0 * t and str(direction).lower() != "outward":
        raise AttaError("bad_arg", "shell thickness exceeds half of minimum part dimension",
                        path="args.thickness", fix="reduce thickness")

    from .families import offset_ops as _OFF
    res = int(resolution) if int(resolution or 0) > 0 else None

    if str(direction).lower() == "outward":
        outer = _OFF.offset_mesh(mesh, +t, mode="round", resolution=res)
        inner = mesh
    else:
        outer = mesh
        inner = _OFF.offset_mesh(mesh, -t, mode="round", resolution=res)

    # Punch openings on requested faces so the cavity breaks cleanly through those faces.
    faces_spec = list(open_faces or [])
    if faces_spec:
        # Build punch-out volumes extending from the inner cavity outward past each open face.
        # For canonical box/axis faces, we clip a shifted copy of `inner` (or exact face box)
        # so curved or arbitrary walls keep exact wall thickness everywhere except the opening!
        axis_map = {
            "+x": (0, +1.0), "x+": (0, +1.0), "right": (0, +1.0),
            "-x": (0, -1.0), "x-": (0, -1.0), "left": (0, -1.0),
            "+y": (1, +1.0), "y+": (1, +1.0), "back": (1, +1.0),
            "-y": (1, -1.0), "y-": (1, -1.0), "front": (1, -1.0),
            "+z": (2, +1.0), "z+": (2, +1.0), "top": (2, +1.0),
            "-z": (2, -1.0), "z-": (2, -1.0), "bottom": (2, -1.0),
        }
        punch_dist = 2.0 * t + 0.002
        for entry in faces_spec:
            if isinstance(entry, str) and entry.strip().lower() in axis_map:
                ax_i, sgn = axis_map[entry.strip().lower()]
                shift = np.zeros(3, dtype=np.float64)
                shift[ax_i] = sgn * punch_dist
                # Union inner with a swept/shifted version toward the open face
                # Using 2 steps ensures no air gap between inner and shifted inner
                s1 = inner.transform(translate=0.5 * shift)
                s2 = inner.transform(translate=shift)
                inner = _B.union(_B.union(inner, s1), s2)
            elif isinstance(entry, Mapping):
                nrm = _unit(entry.get("normal") or (0.0, 0.0, 1.0))
                s1 = inner.transform(translate=0.5 * punch_dist * nrm)
                s2 = inner.transform(translate=punch_dist * nrm)
                inner = _B.union(_B.union(inner, s1), s2)

    result = _B.difference(outer, inner)
    return _M.oriented(_M.weld(result, 1e-9))


# ------------------------------------------------------------------ helix

def _helix_op(*, major_radius, pitch, turns, section_radius=0.002,
              section_xy=None, taper_ratio=1.0, left_handed=False,
              center=(0.0, 0.0, 0.0), axis="z",
              segments_per_turn=32, section_segments=16) -> Mesh:
    R = float(major_radius)
    P = float(pitch)
    T = float(turns)
    if R <= 0 or abs(P) <= 1e-9 or T <= 0:
        raise AttaError("bad_arg", "helix requires positive major_radius, non-zero pitch, positive turns",
                        path="args", fix="pass valid helix dimensions")
    n_pts = max(12, int(round(T * max(8, int(segments_per_turn)))) + 1)
    u = np.linspace(0.0, 1.0, n_pts)
    sgn = -1.0 if bool(left_handed) else 1.0
    theta = sgn * 2.0 * math.pi * T * u
    rad = R * (1.0 + (float(taper_ratio) - 1.0) * u)
    z = P * T * u
    path = np.column_stack([rad * np.cos(theta), rad * np.sin(theta), z])

    if section_xy is not None:
        sec = np.asarray(section_xy, dtype=np.float64)
    else:
        sr = float(section_radius)
        if sr <= 0:
            raise AttaError("bad_arg", "helix section_radius must be > 0",
                            path="args.section_radius", fix="pass section_radius > 0")
        sec = _K.circle_loop(sr, max(6, int(section_segments)))

    m = _S.sweep(sec, path, closed=False)
    return _M.oriented(_M.weld(_orient_from_z(m, axis, center), 1e-9))


# ------------------------------------------------------------------ gear_solid

def _gear_solid_op(*, teeth, module, thickness, pressure_deg=20.0,
                   bore_radius=0.0, helix_deg=0.0,
                   center=(0.0, 0.0, 0.0), axis="z") -> Mesh:
    z = int(teeth)
    m_val = float(module)
    h = float(thickness)
    if z < 6 or m_val <= 0 or h <= 0:
        raise AttaError("bad_arg", "gear_solid needs teeth>=6, module>0, thickness>0",
                        path="args", fix="pass valid gear parameters")
    pitch_r = 0.5 * z * m_val
    loop = _K.gear_loop(z, pitch_r, m_val)
    if abs(float(helix_deg)) > 1e-4:
        pitch_r = 0.5 * z * m_val
        twist_rad = h * math.tan(math.radians(float(helix_deg))) / max(pitch_r, 1e-6)
        twist_deg = math.degrees(twist_rad)
        n_layers = max(6, int(math.ceil(abs(twist_deg) / 6.0)) + 1)
        rings = []
        for k in range(n_layers):
            t = k / (n_layers - 1)
            ang = math.radians(twist_deg * t)
            ca, sa = math.cos(ang), math.sin(ang)
            rot = np.array([[ca, -sa], [sa, ca]], dtype=np.float64)
            xy = loop @ rot.T
            rings.append(np.column_stack([xy, np.full(len(xy), -0.5 * h + t * h)]))
        gear = _S.loft(rings, closed_ring=True, caps=True)
    else:
        gear = _S.extrude(loop, h)
        gear = gear.transform(translate=(0.0, 0.0, -0.5 * h))

    br = float(bore_radius or 0.0)
    if br > 0.0:
        bore = _P.cylinder(br, h * 1.4, center=(0.0, 0.0, 0.0), axis="z",
                           segments=max(24, min(96, z * 2)))
        gear = _B.difference(gear, bore)
    return _M.oriented(_M.weld(_orient_from_z(gear, axis, center), 1e-9))


# ------------------------------------------------------------------ deformations

def _twist_op(*, mesh, angle_deg, axis="z", center=(0.0, 0.0, 0.0),
              subdivide_max_edge=0.0) -> Mesh:
    m = _subdivide_longest(mesh, float(subdivide_max_edge)) if float(subdivide_max_edge or 0.0) > 0 else mesh
    R = _frame_from_z(_axis_vec(axis))
    c = np.asarray(center, dtype=np.float64).reshape(3)
    local = (m.verts - c) @ R
    z_min, z_max = float(local[:, 2].min()), float(local[:, 2].max())
    span = max(z_max - z_min, 1e-9)
    t = (local[:, 2] - z_min) / span
    theta = math.radians(float(angle_deg)) * t
    ct, st = np.cos(theta), np.sin(theta)
    nx = local[:, 0] * ct - local[:, 1] * st
    ny = local[:, 0] * st + local[:, 1] * ct
    local[:, 0], local[:, 1] = nx, ny
    world = local @ R.T + c
    return _M.oriented(_M.weld(Mesh(world, m.faces.copy(), dict(m.meta)), 1e-9))


def _taper_op(*, mesh, scale_start=1.0, scale_end=0.5, axis="z",
              center=(0.0, 0.0, 0.0), subdivide_max_edge=0.0) -> Mesh:
    m = _subdivide_longest(mesh, float(subdivide_max_edge)) if float(subdivide_max_edge or 0.0) > 0 else mesh
    R = _frame_from_z(_axis_vec(axis))
    c = np.asarray(center, dtype=np.float64).reshape(3)
    local = (m.verts - c) @ R
    z_min, z_max = float(local[:, 2].min()), float(local[:, 2].max())
    span = max(z_max - z_min, 1e-9)
    t = (local[:, 2] - z_min) / span
    s = float(scale_start) + (float(scale_end) - float(scale_start)) * t
    local[:, 0] *= s
    local[:, 1] *= s
    world = local @ R.T + c
    return _M.oriented(_M.weld(Mesh(world, m.faces.copy(), dict(m.meta)), 1e-9))


def _bend_op(*, mesh, angle_deg, axis="x", bend_axis="z",
             center=(0.0, 0.0, 0.0), subdivide_max_edge=0.0) -> Mesh:
    """Circular-arc bend: bends along ``axis`` curving around ``bend_axis``."""
    ang_rad = math.radians(float(angle_deg))
    if abs(ang_rad) < 1e-6:
        return mesh.copy()
    m = _subdivide_longest(mesh, float(subdivide_max_edge)) if float(subdivide_max_edge or 0.0) > 0 else mesh
    ex = _axis_vec(axis)
    ez_raw = _axis_vec(bend_axis)
    ez = ez_raw - ex * float(np.dot(ez_raw, ex))
    if float(np.linalg.norm(ez)) < 1e-8:
        ez = _frame_from_z(ex)[:, 0]
    else:
        ez = _unit(ez)
    ey = np.cross(ez, ex)  # radial inward direction of bend
    R = np.column_stack([ex, ey, ez])
    c = np.asarray(center, dtype=np.float64).reshape(3)
    local = (m.verts - c) @ R
    x_min, x_max = float(local[:, 0].min()), float(local[:, 0].max())
    L = max(x_max - x_min, 1e-9)
    x_mid = 0.5 * (x_min + x_max)
    bend_r = L / ang_rad  # signed radius of curvature
    theta = (local[:, 0] - x_mid) / bend_r
    rad = bend_r - local[:, 1]
    nx = rad * np.sin(theta) + x_mid
    ny = bend_r - rad * np.cos(theta)
    local[:, 0], local[:, 1] = nx, ny
    world = local @ R.T + c
    return _M.oriented(_M.weld(Mesh(world, m.faces.copy(), dict(m.meta)), 1e-9))


# ------------------------------------------------------------------ split_plane

def _split_plane_op(*, mesh, origin=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0),
                    keep="positive") -> Mesh:
    b = _M.bbox(mesh)
    diag = max(float(np.linalg.norm(np.asarray(b["max"]) - np.asarray(b["min"]))), 0.05)
    S = diag * 4.0
    nrm = _unit(normal)
    if str(keep).strip().lower() in ("negative", "neg", "-", "below"):
        nrm = -nrm
    orig = np.asarray(origin, dtype=np.float64).reshape(3)
    # Half-space box occupying z in [0, S] in local plane frame
    half = _P.box((S, S, S), center=(0.0, 0.0, 0.5 * S))
    half = _orient_from_z(half, nrm, orig)
    return _B.intersection(mesh, half)


# ------------------------------------------------------------------ registration

def register_all() -> None:
    """Register all universal engineering ops into :mod:`atta.features`."""
    _F.register_op("rounded_box", {
        "required": ("size",),
        "optional": ("radius", "center", "segments"),
        "arity": 0,
        "lengths": ("radius",),
        "vectors": ("size", "center"),
        "ints": ("segments",),
        "doc": "Box with smooth rounded vertical edges; size=[x,y,z] mm, radius mm.",
    }, _rounded_box_op)

    _F.register_op("slot", {
        "required": ("length", "width", "height"),
        "optional": ("center", "axis", "angle_deg", "segments"),
        "arity": 0,
        "lengths": ("length", "width", "height"),
        "vectors": ("center",),
        "ints": ("segments",),
        "doc": "Stadium/oblong solid extrusion along axis.",
    }, _slot_op)

    _F.register_op("slot_cut", {
        "required": ("length", "width"),
        "optional": ("depth", "center", "axis", "angle_deg", "segments"),
        "arity": 1,
        "lengths": ("length", "width", "depth"),
        "vectors": ("center",),
        "ints": ("segments",),
        "doc": "Subtract a stadium/oblong slot from the input solid.",
    }, _slot_cut_op)

    _F.register_op("hole", {
        "required": ("radius",),
        "optional": ("center", "axis", "depth", "through",
                     "counterbore_radius", "counterbore_depth",
                     "countersink_radius", "countersink_angle_deg", "segments"),
        "arity": 1,
        "lengths": ("radius", "depth", "counterbore_radius",
                    "counterbore_depth", "countersink_radius"),
        "vectors": ("center",),
        "ints": ("segments",),
        "doc": "Drill a through/blind/counterbored/countersunk hole into input solid.",
    }, _hole_op)

    _F.register_op("rib", {
        "required": ("start", "end", "height", "thickness"),
        "optional": ("up", "taper", "top_length_ratio"),
        "arity": 0,
        "lengths": ("height", "thickness"),
        "vectors": ("start", "end"),
        "doc": "Structural stiffener wall or gusset rib (taper=0 rect, taper=1 triangle).",
    }, _rib_op)

    _F.register_op("boss", {
        "required": ("radius", "height"),
        "optional": ("center", "axis", "hole_radius", "hole_depth",
                     "counterbore_radius", "counterbore_depth",
                     "flange_radius", "flange_height",
                     "gussets", "gusset_length", "gusset_height",
                     "gusset_thickness", "segments"),
        "arity": 0,
        "lengths": ("radius", "height", "hole_radius", "hole_depth",
                    "counterbore_radius", "counterbore_depth",
                    "flange_radius", "flange_height",
                    "gusset_length", "gusset_height", "gusset_thickness"),
        "vectors": ("center",),
        "ints": ("gussets", "segments"),
        "doc": "Parametric mounting boss / standoff with optional bore, counterbore, flange, and radial gussets.",
    }, _boss_op)

    _F.register_op("shell", {
        "required": ("thickness",),
        "optional": ("open_faces", "resolution", "direction"),
        "arity": 1,
        "lengths": ("thickness",),
        "ints": ("resolution",),
        "doc": "Hollow a closed solid to uniform wall thickness with optional open faces (+z/-z/etc).",
    }, _shell_op)

    _F.register_op("helix", {
        "required": ("major_radius", "pitch", "turns"),
        "optional": ("section_radius", "section_xy", "taper_ratio",
                     "left_handed", "center", "axis",
                     "segments_per_turn", "section_segments"),
        "arity": 0,
        "lengths": ("major_radius", "pitch", "section_radius"),
        "vectors": ("center",),
        "ints": ("segments_per_turn", "section_segments"),
        "doc": "Parametric helical sweep (springs, threads, augers, spiral ramps).",
    }, _helix_op)

    _F.register_op("gear_solid", {
        "required": ("teeth", "module", "thickness"),
        "optional": ("pressure_deg", "bore_radius", "helix_deg", "center", "axis"),
        "arity": 0,
        "lengths": ("module", "thickness", "bore_radius"),
        "vectors": ("center",),
        "ints": ("teeth",),
        "doc": "Parametric involute spur or helical gear solid primitive.",
    }, _gear_solid_op)

    _F.register_op("twist", {
        "required": ("angle_deg",),
        "optional": ("axis", "center", "subdivide_max_edge"),
        "arity": 1,
        "lengths": ("subdivide_max_edge",),
        "vectors": ("center",),
        "doc": "Parametric axial twist deformation along axis.",
    }, _twist_op)

    _F.register_op("taper", {
        "required": (),
        "optional": ("scale_start", "scale_end", "axis", "center", "subdivide_max_edge"),
        "arity": 1,
        "lengths": ("subdivide_max_edge",),
        "vectors": ("center",),
        "doc": "Parametric axial taper / draft deformation.",
    }, _taper_op)

    _F.register_op("bend", {
        "required": ("angle_deg",),
        "optional": ("axis", "bend_axis", "center", "subdivide_max_edge"),
        "arity": 1,
        "lengths": ("subdivide_max_edge",),
        "vectors": ("center",),
        "doc": "Parametric circular-arc bending deformation.",
    }, _bend_op)

    _F.register_op("split_plane", {
        "required": (),
        "optional": ("origin", "normal", "keep"),
        "arity": 1,
        "vectors": ("origin",),
        "doc": "Clip solid by half-space plane (keep='positive'|'negative').",
    }, _split_plane_op)
