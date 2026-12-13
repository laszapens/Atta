"""Rigid placement and deterministic instancing in metres, with millimetre adapters."""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping

import numpy as np

from .errors import AttaError
from .mesh import Mesh


def _values(value, shape, path):
    try:
        arr = np.asarray(value, dtype=float)
    except (ValueError, TypeError) as exc:
        raise AttaError("bad_arg", "expected numeric coordinates", path=path) from exc
    if arr.shape != shape or not np.isfinite(arr).all():
        raise AttaError("bad_arg", f"expected finite values of shape {shape}", path=path)
    return arr


def _number(value, path):
    return float(_values(value, (), path))


def _bounds(mesh):
    if not len(mesh.verts):
        raise AttaError("empty_mesh", "placement needs vertices", path="mesh")
    return mesh.verts.min(axis=0), mesh.verts.max(axis=0)


def _moved(mesh, vertices):
    meta = dict(mesh.meta)
    quad = meta.get("_quadmesh")
    if quad is not None and len(quad.verts) == len(vertices):
        meta["_quadmesh"] = copy.copy(quad)
        meta["_quadmesh"].verts = vertices
    return Mesh(vertices, mesh.faces.copy(), meta)


def ground(mesh, *, z_m=0.0):
    """Rest the lowest vertex on the horizontal plane at z_m."""
    lo, _ = _bounds(mesh)
    vertices = mesh.verts.copy()
    vertices[:, 2] = (vertices[:, 2] - lo[2]) + _number(z_m, "z_m")
    return _moved(mesh, vertices)


def _up_frame(up, yaw=0.0):
    """Rotate local +Z to up, then yaw about the new axis."""
    x, y, z = up
    if z < -1 + 1e-12:
        tilt = np.diag([1., -1., -1.])
    else:
        # Rodrigues' formula using cross(+Z, up) without normalising the axis.
        k = np.array([[0., 0., x], [0., 0., y], [-x, -y, 0.]])
        tilt = np.eye(3) + k + k @ k / (1. + z)
    c, s = math.cos(yaw), math.sin(yaw)
    return tilt @ np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def _seat(item_mesh, surface_mesh, align, offset_m, raycast, slope_align):
    lo, hi = _bounds(surface_mesh)
    a, b = _bounds(item_mesh)
    base = (a + b) / 2
    base[2] = a[2]
    xy = (lo[:2] + hi[:2]) / 2
    if isinstance(align, str):
        if align in ("min_x", "max_x", "min_y", "max_y"):
            axis = "xy".index(align[-1])
            edge, item_edge = (lo, a) if align.startswith("min") else (hi, b)
            xy[axis] = edge[axis] + base[axis] - item_edge[axis]
        elif align != "center":
            raise AttaError("bad_arg", "unknown surface alignment", path="align")
    elif isinstance(align, Mapping) and "ratio" in align:
        xy = lo[:2] + _values(align["ratio"], (2,), "align.ratio") * (hi - lo)[:2]
    else:
        xy = _values(align, (2,), "align")
    offset = _values(offset_m, (3,), "offset_m")
    contact = np.r_[xy + offset[:2], hi[2]]
    up = np.array([0., 0., 1.])
    hit = False
    if raycast and len(surface_mesh.faces):
        from .bvh import get_bvh

        tree = get_bvh(surface_mesh)
        origin = contact + up * max(1e-5, np.linalg.norm(hi - lo) * .01)
        distance = tree.raycast_first(origin[None], -up[None])[0]
        if np.isfinite(distance):
            hit = True
            contact[2] = origin[2] - distance
            if slope_align:
                face = tree.closest_points(contact[None])[2][0]
                p, q, r = surface_mesh.verts[surface_mesh.faces[face]]
                normal = np.cross(q - p, r - p)
                if abs(normal[2]) > 0:
                    up = normal * np.sign(normal[2]) / np.linalg.norm(normal)
    verts = (item_mesh.verts - base) @ _up_frame(up).T + contact
    verts[:, 2] += offset[2]
    return _moved(item_mesh, verts), {
        "contact_m": contact.tolist(), "ray_hit": hit, "up": up.tolist(),
        "gap_m": float(offset[2]), "support": "surface" if hit else "bbox",
    }


def place_on(item_mesh, surface_mesh, *, align="center", offset_m=(0., 0., 0.),
             raycast=True, slope_align=False):
    """Seat the item's bottom centre on the surface, optionally in its tangent plane.

    Named edges align the corresponding bounding-box edges. A pair gives world
    XY in metres, or pass {"ratio": [u, v]} for fractions of the surface box.
    XY offsets precede the query and the Z offset follows it.
    """
    return _seat(item_mesh, surface_mesh, align, offset_m, raycast, slope_align)[0]


def next_to(item_mesh, ref_mesh, *, side="+x", gap_m=0.0, align_z="base"):
    """Align box centres on free horizontal axes and separate the named faces."""
    if side not in ("+x", "-x", "+y", "-y", "+z", "-z"):
        raise AttaError("bad_arg", "expected a signed axis", path="side")
    heights = {"base": 0., "center": .5, "top": 1.}
    if align_z not in heights:
        raise AttaError("bad_arg", "expected base, center or top", path="align_z")
    lo, hi = _bounds(ref_mesh)
    a, b = _bounds(item_mesh)
    delta = ((lo + hi) - (a + b)) / 2
    delta[2] = lo[2] - a[2] + heights[align_z] * (hi[2] - lo[2] - b[2] + a[2])
    axis = "xyz".index(side[1])
    gap = _number(gap_m, "gap_m")
    delta[axis] = hi[axis] + gap - a[axis] if side[0] == "+" else lo[axis] - gap - b[axis]
    return _moved(item_mesh, item_mesh.verts + delta)


def _center(mesh):
    return mesh.centroid() if mesh.volume() else mesh.verts.mean(axis=0)


def facing(item_mesh, target_point_m, *, forward_axis="+y"):
    """Turn about the centroid in XY. A target directly above it leaves yaw unchanged."""
    angles = {"+x": 0., "-x": math.pi, "+y": math.pi / 2, "-y": -math.pi / 2}
    if forward_axis not in angles:
        raise AttaError("bad_arg", "forward axis must be horizontal", path="forward_axis")
    pivot = _center(item_mesh)
    x, y, _ = _values(target_point_m, (3,), "target_point_m") - pivot
    angle = math.atan2(y, x) - angles[forward_axis] if math.hypot(x, y) > 1e-14 else 0.
    rotation = _up_frame((0., 0., 1.), angle)
    return _moved(item_mesh, (item_mesh.verts - pivot) @ rotation.T + pivot)


def _count(value):
    n = _number(value, "count")
    if n < 0 or not n.is_integer() or isinstance(value, bool):
        raise AttaError("bad_arg", "count must be a non-negative integer", path="count")
    return int(n)


def _instances(item, pivot, points, frames, scales):
    """Repeat indexed geometry, including independent texture-coordinate indices."""
    n = len(points)
    transforms = np.asarray(frames).reshape(n, 3, 3) * np.asarray(scales)[:, None, None]
    verts = (item.verts - pivot) @ transforms.transpose(0, 2, 1)
    verts += np.asarray(points).reshape(n, 1, 3)
    offsets = np.arange(n)[:, None, None]
    faces = item.faces + offsets * len(item.verts)
    meta = dict(item.meta)
    tags = meta.get("face_tags")
    uvs, uv_faces = meta.get("uvs"), meta.get("uv_faces")
    if meta.pop("_quadmesh", None) is not None:
        from .appearance import face_tags, mesh_uvs

        tags = face_tags(item)
        uvs, uv_faces = mesh_uvs(item)
        meta.pop("quad_topology", None)
    if tags is not None:
        meta["face_tags"] = list(tags) * n
    for key in ("vertex_colors", "_vertex_factors"):
        if meta.get(key) is not None:
            meta[key] = np.tile(meta[key], (n, 1))
    if uvs is not None:
        meta["uvs"] = np.tile(uvs, (n, 1))
        if uv_faces is not None:
            meta["uv_faces"] = (np.asarray(uv_faces) + offsets * len(uvs)).reshape(-1, 3)
    return Mesh(verts.reshape(-1, 3), faces.reshape(-1, 3), meta)


def scatter_on_surface(surface_mesh, item_mesh, *, count=20, min_dist_m=0.0,
                       normal_align=True, up_bias=0.0, scale_range=(0.9, 1.1),
                       yaw_random=True, slope_max_deg=None, z_range_m=None, seed=0):
    """Sample triangle area uniformly and place bottom centres at the accepted points.

    Distances are Euclidean. Slopes use oriented face normals relative to +Z.
    Infeasible filters or spacing can yield fewer than count after bounded retries.
    The report contains accepted positions in metres and the transforms in order.
    """
    count = _count(count)
    gap = _number(min_dist_m, "min_dist_m")
    bias = _number(up_bias, "up_bias")
    low, high = _values(scale_range, (2,), "scale_range")
    slope = 180. if slope_max_deg is None else _number(slope_max_deg, "slope_max_deg")
    zlo, zhi = (-np.inf, np.inf) if z_range_m is None else _values(z_range_m, (2,), "z_range_m")
    if gap < 0 or not 0 <= bias <= 1 or not 0 < low <= high or not 0 <= slope <= 180 or zlo > zhi:
        raise AttaError("bad_arg", "invalid spacing, up bias, scale, slope or height limits",
                        path="scatter_on_surface")
    rng = np.random.default_rng(seed)
    a, b, c = surface_mesh.verts[surface_mesh.faces.T]
    normals = np.cross(b - a, c - a)
    area = np.linalg.norm(normals, axis=1)
    normals /= np.where(area > 0, area, 1.)[:, None]
    eligible = np.flatnonzero(
        (area > 0) & (normals[:, 2] >= math.cos(math.radians(slope)) - 1e-12)
        & (np.minimum(np.minimum(a[:, 2], b[:, 2]), c[:, 2]) <= zhi)
        & (np.maximum(np.maximum(a[:, 2], b[:, 2]), c[:, 2]) >= zlo))
    cdf = np.cumsum(area[eligible])
    points = np.empty((count, 3))
    indices = np.empty(count, dtype=int)
    placed = attempts = 0
    budget = max(256, 100 * count)
    while placed < count and len(cdf) and attempts < budget:
        size = min(4096, max(64, 2 * (count - placed)), budget - attempts)
        draws = rng.random((size, 3))
        ids = eligible[np.searchsorted(cdf, draws[:, 0] * cdf[-1])]
        u, v = np.sqrt(draws[:, 1:2]), draws[:, 2:3]
        samples = (1 - u) * a[ids] + u * ((1 - v) * b[ids] + v * c[ids])
        for face, p in zip(ids, samples):
            attempts += 1
            if not zlo <= p[2] <= zhi:
                continue
            if gap and placed:
                delta = points[:placed] - p
                if np.any(np.einsum("ij,ij->i", delta, delta) < gap * gap):
                    continue
            points[placed], indices[placed] = p, face
            placed += 1
            if placed == count:
                break

    points, indices = points[:placed], indices[:placed]
    scales = rng.uniform(low, high, placed)
    yaws = rng.uniform(0, 2 * math.pi, placed) if yaw_random else np.zeros(placed)
    frames, placements = [], []
    vertical = np.array([0., 0., 1.])
    for p, face, scale, yaw in zip(points, indices, scales, yaws):
        normal = normals[face]
        up = (1 - bias) * normal + bias * vertical if normal_align else vertical
        length = np.linalg.norm(up)
        up = up / length if length > 1e-12 else vertical
        frames.append(_up_frame(up, yaw))
        placements.append({"position_m": p.tolist(), "face_index": int(face),
                           "normal": normal.tolist(), "up": up.tolist(),
                           "scale": float(scale), "yaw_deg": math.degrees(yaw)})
    lo, hi = _bounds(item_mesh)
    pivot = (lo + hi) / 2
    pivot[2] = lo[2]
    combined = _instances(item_mesh, pivot, points, frames, scales)
    report = {"requested": count, "placed": placed, "attempts": attempts,
              "positions_m": points.tolist(), "placements": placements}
    return combined, report


def distribute_along_curve(curve_pts_m, item_mesh, *, count=10, align_tangent=True,
                           twist_deg=0.0, scale_end=1.0):
    """Place box centres at equal arcs. Local +Y follows the Wang frame tangent.

    Twist is the total roll about local +Y. Repeating the first point closes
    the curve and suppresses the duplicate end station.
    """
    from .curves import parallel_frames, polyline

    count = _count(count)
    end = _number(scale_end, "scale_end")
    if end <= 0:
        raise AttaError("bad_arg", "scale_end must be positive", path="scale_end")
    path = polyline(curve_pts_m)
    if path.shape[1] != 3:
        raise AttaError("bad_arg", "expected at least two 3D points", path="curve_pts_m")
    closed = np.linalg.norm(path[-1] - path[0]) < 1e-12
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    if arc[-1] <= 1e-12:
        raise AttaError("bad_arg", "expected distinct curve points", path="curve_pts_m")
    fraction = np.linspace(0., 1., count, endpoint=not closed)
    stations = fraction * arc[-1]
    # Keep the original bends even when few instances were requested. A chord
    # joining two distant placements may have neither endpoint's true tangent.
    distances = np.sort(np.r_[arc, stations])
    distances = distances[np.r_[True, np.diff(distances) > 1e-12]]
    at = np.searchsorted(distances, stations - 1e-12)
    points = np.column_stack([np.interp(distances, arc, col) for col in path.T])
    angle = fraction * math.radians(_number(twist_deg, "twist_deg"))
    if align_tangent:
        t, normal, binormal = parallel_frames(points, closed=closed)
        frames = np.stack((binormal[at], t[at], normal[at]), axis=2)
    else:
        frames = np.tile(np.eye(3), (count, 1, 1))
    c, s = np.cos(angle)[:, None], np.sin(angle)[:, None]
    x, z = frames[:, :, 0].copy(), frames[:, :, 2].copy()
    frames[:, :, 0], frames[:, :, 2] = c * x - s * z, s * x + c * z
    lo, hi = _bounds(item_mesh)
    return _instances(item_mesh, (lo + hi) / 2, points[at], frames, 1 + fraction * (end - 1))


def ground_mm(mesh, *, z_mm=0.0):
    return ground(mesh, z_m=_number(z_mm, "z_mm") * .001)


def place_on_mm(item_mesh, surface_mesh, *, align="center", offset_mm=(0., 0., 0.), **options):
    if not isinstance(align, (str, Mapping)):
        align = _values(align, (2,), "align") * .001
    return place_on(item_mesh, surface_mesh, align=align,
                    offset_m=_values(offset_mm, (3,), "offset_mm") * .001, **options)


def next_to_mm(item_mesh, ref_mesh, *, gap_mm=0.0, **options):
    return next_to(item_mesh, ref_mesh, gap_m=_number(gap_mm, "gap_mm") * .001, **options)


def facing_mm(item_mesh, target_point_mm, **options):
    return facing(item_mesh, _values(target_point_mm, (3,), "target_point_mm") * .001, **options)


def scatter_on_surface_mm(surface_mesh, item_mesh, *, min_dist_mm=0., z_range_mm=None, **options):
    heights = None if z_range_mm is None else _values(z_range_mm, (2,), "z_range_mm") * .001
    return scatter_on_surface(surface_mesh, item_mesh, min_dist_m=_number(min_dist_mm, "min_dist_mm") * .001,
                              z_range_m=heights, **options)


def distribute_along_curve_mm(curve_mm, item_mesh, **options):
    return distribute_along_curve(np.asarray(curve_mm, dtype=float) * .001, item_mesh, **options)


def _rule_length(rule, name, default):
    if name + "_mm" in rule:
        return np.asarray(rule[name + "_mm"], dtype=float) * .001
    return rule.get(name + "_m", default)


def resolve_layout(parts, placements):
    """Apply ordered rules to a copy of a named mesh or part-record mapping.

    Each rule names an op and item. Use surface for place_on, ref for next_to,
    and target (a part name) or target_point_m for facing. Length keys also
    accept an explicit _mm suffix. Contacts describe the step at which they
    occurred, including whether the ray actually found a supporting triangle.
    """
    result = dict(parts)
    steps, contacts, grounded = [], [], []

    def lookup(key):
        part = result.get(key)
        mesh = part.get("mesh") if isinstance(part, Mapping) else part
        if not isinstance(mesh, Mesh):
            raise AttaError("bad_arg", f"unknown layout part {key!r}", path="parts")
        return mesh

    for i, rule in enumerate(placements):
        path = f"placements[{i}]"
        if not isinstance(rule, Mapping):
            raise AttaError("bad_arg", "expected a placement object", path=path)
        op = rule.get("op", rule.get("type"))
        key = rule.get("item", rule.get("part"))
        item = lookup(key)
        step = {"op": op, "item": key}

        if op == "ground":
            mesh = ground(item, z_m=_rule_length(rule, "z", 0.))
            step.update(z_m=mesh.bbox()["min"][2], gap_m=0.)
            grounded.append(key)
        elif op == "place_on":
            surface = rule.get("surface", rule.get("ref"))
            mesh, info = _seat(item, lookup(surface), rule.get("align", "center"),
                               _rule_length(rule, "offset", (0., 0., 0.)), rule.get("raycast", True),
                               rule.get("slope_align", False))
            step.update(surface=surface, **info)
        elif op == "next_to":
            ref = rule.get("ref")
            side, gap = rule.get("side", "+x"), _rule_length(rule, "gap", 0.)
            mesh = next_to(item, lookup(ref), side=side, gap_m=gap, align_z=rule.get("align_z", "base"))
            step.update(ref=ref, side=side, gap_m=float(gap))
        elif op == "facing":
            point = _rule_length(rule, "target_point", rule.get("target"))
            if isinstance(point, str):
                point = _center(lookup(point))
            mesh = facing(item, point, forward_axis=rule.get("forward_axis", "+y"))
            step.update(target_point_m=np.asarray(point).tolist())
        else:
            raise AttaError("bad_arg", f"unknown layout operation {op!r}", path=path + ".op")
        record = result[key]
        result[key] = {**record, "mesh": mesh} if isinstance(record, Mapping) else mesh
        steps.append(step)
        if step.get("gap_m") == 0. and step.get("support") != "bbox":
            contacts.append(step)
    return result, {"placements": steps, "contacts": contacts, "grounded": grounded}
