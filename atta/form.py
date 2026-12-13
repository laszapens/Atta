# -*- coding: utf-8 -*-
"""Form-first construction: skeleton, silhouette and visual agreement.

Why this module exists
----------------------
The v1.2 kernel is *parametric*: you name a recipe, tune numbers, and geometry
appears.  That works when the numbers already encode the shape.  It fails when
the shape is the thing you are still deciding — every parameter is locally
correct and the whole is wrong, because nothing in the loop ever looked at the
form as a whole.

Three mechanisms close that gap without asking a model to read a render:

``skeleton_solid``
    A **skeleton** is a graph of joints and bones (a "mathematical bone").
    The solid is grown as a *field*: every point's signed distance is the
    distance to the nearest bone minus that bone's local radius.  One field,
    one isosurface, no booleans — so a limb never fails to fuse at a joint.
    Radius may vary along a bone, so a limb tapers, and ``blend`` rounds the
    crotch where two bones meet, which is what flesh actually does.

``silhouette_solid``
    Three orthographic outlines (front / top / right) *intersected* into a
    solid — the classical visual hull.  It is the direct answer to "I know what
    it looks like from these three sides, not what its parameters are".  Also
    a field: ``max`` of the per-view distances, so the intersection is exact
    and watertight by construction.

``form_agreement``
    Compares a built mesh against a target outline or skeleton and reports
    per-view IoU plus signed area error, so "the numbers matched but it looks
    wrong" becomes a number an agent can act on.

The Python kernels use metres. The graph adapters convert model units at
the boundary. Both solid builders default to marching tetrahedra. Sparse
dual contouring retains the sampled field for subsequent sculpt operations.
"""

from __future__ import annotations

import math
from itertools import product

import numpy as np

from . import mesh as M
from . import probe
from .errors import AttaError

__all__ = [
    "skeleton_solid",
    "silhouette_solid",
    "form_agreement",
    "skeleton_from_points",
    "METHOD",
]

METHOD = "atta.form/v1"

#: A field is only trustworthy when the thinnest feature spans several voxels.
_MIN_VOX = 3.0
_MAX_SAMPLES = 2_500_000
_MAX_RES = 220


# ---------------------------------------------------------------- field grid

def _field_grid(lo, hi, spacing):
    """Sample a padded grid, coarsening until the exact shape fits the budget."""
    from .sdf import fit_spacing
    from .sdfkit import grid

    spacing = fit_spacing(lo, hi, spacing, _MAX_SAMPLES)
    X, Y, Z, org = grid(lo, hi, spacing, max_samples=_MAX_SAMPLES)
    return (X, Y, Z), org, spacing


def _isosurface(phi, org, spacing):
    from .sdf import marching_tets
    return marching_tets(phi, org, spacing)


def _number(value, path):
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError):
        number = math.nan
    if isinstance(value, (bool, np.bool_)) or not math.isfinite(number):
        raise AttaError("bad_arg", "expected a finite number", path=path)
    return number


def _tag(value, path):
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise AttaError("bad_arg", "tag must be a non-empty string", path=path)
    return value.strip()


def _backend(backend, voxel_size, voxel_size_mm):
    if backend not in ("marching_tets", "sparse_dc"):
        raise AttaError("bad_arg", "backend must be marching_tets or sparse_dc", path="backend")
    if voxel_size_mm is not None:
        if voxel_size is not None:
            raise AttaError("bad_arg", "specify only one voxel size", path="voxel_size")
        voxel_size = _number(voxel_size_mm, "voxel_size_mm") * 1e-3
    if voxel_size is not None:
        voxel_size = _number(voxel_size, "voxel_size")
        if voxel_size <= 0.0:
            raise AttaError("bad_arg", "voxel_size must be positive", path="voxel_size")
        backend = "sparse_dc"
    return backend, voxel_size


def _sparse_form(field, lo, hi, h, kind, *, lipschitz=1.0, bounds=None, tags=()):
    """Sample a narrow band with conservative, hierarchical brick-box rejection.

    A field with Lipschitz bound L can vary by at most L times the half
    diagonal from the centre of a box. Skeletons supply tighter bounds per
    contributor. The largest gradient bound protects the final voxel band.
    """
    from . import sculpt

    # Centre the lattice between voxels on each world mirror plane. Opposite
    # bricks then cover exactly reflected sets of sample positions.
    grid = sculpt.SparseBrickSDF(np.full(3, 0.5 * h), h,
                                 base_tag="body" if tags else "base")
    size = grid.brick_size
    step = size * h
    pad = grid.band_dist + 2 * h
    limits = np.floor((np.array([lo - pad, hi + pad]) - grid.origin) / step)
    if not np.isfinite(limits).all() or np.any(np.abs(limits) > 2**50):
        raise AttaError("sculpt_budget", "form exceeds the voxel index range", path="voxel_size")
    lower, upper = limits.astype(np.int64)
    grid._domain_min_brick = lower.copy()
    grid._domain_max_brick = upper.copy()
    # Half-open ranges in brick coordinates. Split only boxes intersecting
    # the band, even when widely separated limbs span a huge virtual grid.
    lower, upper = lower[None], upper[None] + 1
    band = grid.band_dist * lipschitz
    samples = 0
    interior = []
    while len(lower):
        span = upper - lower
        centers = (lower + upper) * (0.5 * step)
        radius = np.linalg.norm(span * size - 1, axis=1) * (0.5 * h)
        if bounds is None:
            distance = field(*centers.T)
            reach = band + lipschitz * radius
            below, above = distance - reach, distance + reach
        else:
            below, above = bounds(*centers.T, radius, grid.band_dist)
        samples += len(centers)
        deep = above < 0
        if deep.any():
            # Delay materializing coarse signs until the surface fits its
            # budget. A very fine requested voxel size can hide huge interiors.
            interior.append((lower[deep], upper[deep]))
        near = (below <= 0) & ~deep
        leaf = (span == 1).all(axis=1)
        for batch in sculpt._batches(lower[near & leaf]):
            sites = batch[:, None, :] * size + sculpt._LOCAL
            xyz = (sites.reshape(-1, 3) + 0.5) * h
            owners = np.empty(len(xyz), dtype=np.int32) if tags else None
            values = field(*xyz.T, owners=owners).reshape(len(batch), -1)
            samples += values.size
            keep = np.min(np.abs(values), axis=1) <= band
            for key in map(tuple, batch[~keep & (values[:, 0] < 0)].tolist()):
                grid.brick_signs[key] = -1
            for i in np.flatnonzero(keep):
                key = tuple(batch[i].tolist())
                grid.ensure_brick(key).flat[:] = values[i]
                if owners is not None:
                    ids = owners.reshape(len(batch), -1)[i]
                    for label in np.unique(ids):
                        grid.paint_tag_brick(tags[label], key, ids == label)

        split = near & ~leaf
        a, b = lower[split], upper[split]
        axes = np.argmax(span[split], axis=1)
        rows = np.arange(len(axes))
        mid = (a[rows, axes] + b[rows, axes]) // 2
        lower, upper = np.tile(a, (2, 1)), np.tile(b, (2, 1))
        lower[rows, axes] = mid
        upper[rows + len(a), axes] = mid
        if len(lower) > 16 * grid.max_bricks:
            raise AttaError("sculpt_budget", "form exceeds the sparse brick budget",
                            path="voxel_size", fix="increase voxel_size")

    for starts, stops in interior:
        for start, stop in zip(starts, stops):
            for key in product(*(range(a, b) for a, b in zip(start, stop))):
                grid.brick_signs[key] = -1

    result = sculpt.dual_contour_extract(grid)
    mesh = result["mesh"]
    mesh.meta.update(kind=kind, op=kind, backend="sparse_dc")
    grid._attach(mesh)
    return mesh, {"backend": "sparse_dc", "samples": samples,
                  "sparse_stats": result["info"]["sparse_stats"],
                  "watertight": result["info"]["watertight"]}


def _extract_form(field, lo, hi, spacing, kind, backend, **sparse_options):
    if backend == "sparse_dc":
        mesh, info = _sparse_form(field, lo, hi, spacing, kind, **sparse_options)
    else:
        coords, org, spacing = _field_grid(lo, hi, spacing)
        phi = field(*coords)
        del coords
        if not all(np.min(np.take(phi, [0, -1], axis=axis)) > 0 for axis in range(3)):
            raise AttaError("form_open", "the %s field touches the grid boundary" % kind,
                            path="joints" if kind == "skeleton" else "views",
                            fix="check the input extents and blend radius")
        mesh = _isosurface(phi, org, spacing)
        info = {"samples": int(phi.size)}
    return mesh, {"spacing_mm": round(spacing * 1000.0, 4), **info,
                  "method": METHOD, "exact": False}


# ---------------------------------------------------------------- skeleton

def _as_vec3(value, name, path, scale=1.0):
    try:
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError, OverflowError):
        arr = np.empty(0)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        raise AttaError("bad_arg", "%s must be 3 finite numbers" % name,
                        path=path, fix="pass [x, y, z] in mm")
    return arr * float(scale)


def _seg_distance(X, Y, Z, a, b):
    """Distance from every grid point to segment ``a-b``."""
    ab = b - a
    denom = float(ab @ ab)
    if denom <= 1e-18:
        return np.sqrt((X - a[0]) ** 2 + (Y - a[1]) ** 2 + (Z - a[2]) ** 2), None
    t = ((X - a[0]) * ab[0] + (Y - a[1]) * ab[1] + (Z - a[2]) * ab[2]) / denom
    t = np.clip(t, 0.0, 1.0)
    dx = X - (a[0] + t * ab[0])
    dy = Y - (a[1] + t * ab[1])
    dz = Z - (a[2] + t * ab[2])
    return np.sqrt(dx * dx + dy * dy + dz * dz), t


def _smin(a, b, k):
    """Polynomial smooth minimum: rounds the crease where two bones meet."""
    if k <= 0.0:
        return np.minimum(a, b)
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1.0 - h) + a * h - k * h * (1.0 - h)


def _pose_joints(placed, bones, pose):
    """Compose local XYZ rotations and offsets along an a -> b bone forest."""
    from .fieldtree import _rotation

    if not isinstance(pose, dict):
        raise AttaError("bad_arg", "pose must map joint ids to transforms", path="pose")
    local = {}
    for jid, transform in pose.items():
        path = "pose.%s" % jid
        if jid not in placed:
            raise AttaError("unknown_input", "pose names unknown joint %r" % jid,
                            path=path, fix="available joints: " + ", ".join(placed))
        if not isinstance(transform, dict):
            raise AttaError("bad_arg", "joint pose must be an object", path=path)
        angles = _as_vec3(transform.get("rotate_deg", (0, 0, 0)), "rotate_deg",
                          path + ".rotate_deg")
        if "translate_mm" in transform:
            offset = _as_vec3(transform["translate_mm"], "translate_mm",
                              path + ".translate_mm", 1e-3)
        else:
            offset = _as_vec3(transform.get("translate", (0, 0, 0)), "translate",
                              path + ".translate")
        local[jid] = _rotation(angles), offset

    children = {jid: [] for jid in placed}
    incoming = set()
    for bone in bones:
        children[bone["a"]].append(bone["b"])
        incoming.add(bone["b"])

    # Follow roots in declaration order. Closed chains have no root, so start
    # the remaining components at their first joint and visit each pivot once.
    posed, rotations = {}, {}
    identity, zero = np.eye(3), np.zeros(3)
    roots = [jid for jid in placed if jid not in incoming]
    for root in roots + list(placed):
        if root in posed:
            continue
        queue = [(root, None)]
        for jid, parent in queue:
            if jid in posed:
                continue
            at, radius = placed[jid]
            rotation, delta = local.get(jid, (identity, zero))
            inherited = rotations.get(parent, identity)
            if parent is not None:
                at = posed[parent][0] + inherited @ (at - placed[parent][0])
            posed[jid] = (at + inherited @ delta, radius)
            rotations[jid] = inherited @ rotation
            queue.extend((child, jid) for child in children[jid])
    # Keep the original smooth-min reduction order independent of traversal.
    placed.update(posed)
    return rotations


def _bone_profile(row, path, a, b, ra, rb, rotation):
    """Prepare the local ellipse, quadratic radius and a distance variation bound."""
    try:
        scales = np.asarray(row.get("profile_scale", [1, 1]), dtype=float)
    except (ValueError, TypeError, OverflowError):
        scales = np.empty(0)
    if scales.shape != (2,) or not np.isfinite(scales).all() or np.any(scales <= 0):
        raise AttaError("bad_arg", "profile_scale must be two positive finite numbers",
                        path=path + ".profile_scale")
    sx, sy = map(float, scales)
    roll = math.radians(_number(row.get("roll_deg", 0.0), path + ".roll_deg"))
    mean = 0.5 * (ra + rb)
    if row.get("radius_mid") is not None:
        mid = _number(row["radius_mid"], path + ".radius_mid")
    elif row.get("radius_mid_mm") is not None:
        mid = _number(row["radius_mid_mm"], path + ".radius_mid_mm") * 1e-3
    else:
        mid = mean * (1 + _number(row.get("bulge", 0.0), path + ".bulge"))
    if mid < 0:
        raise AttaError("bad_arg", "midpoint radius must be non-negative", path=path)
    amplitude = mid - mean
    rmin, rmax = min(ra, rb), max(ra, rb)
    if amplitude:
        # A tapered quadratic can peak away from the midpoint.
        t = np.clip(0.5 + (rb - ra) / (8 * amplitude), 0.0, 1.0)
        extremum = ra + (rb - ra) * t + 4 * amplitude * t * (1 - t)
        rmin, rmax = max(1e-5, min(rmin, extremum)), max(rmax, extremum)

    ab = b - a
    length2 = float(ab @ ab)
    length = math.sqrt(length2)
    scale = max(1., sx, sy)
    anisotropic = sx != 1.0 or sy != 1.0
    if anisotropic:
        axis = ab / length if length2 > 1e-18 else np.array([0., 0., 1.])
        # Project a rest-frame axis onto the section and carry it through FK,
        # including rotations about the bone itself.
        frame = np.eye(3) if rotation is None else rotation
        ref = frame[:, 0] if abs(frame[:, 0] @ axis) < .999 else frame[:, 1]
        u = ref - axis * (ref @ axis)
        u /= np.linalg.norm(u)
        v = np.cross(axis, u)
        cs, sn = math.cos(roll), math.sin(roll)
        u, v = (cs * u + sn * v) / sx, (-sn * u + cs * v) / sy

    def distance(X, Y, Z, radius=None, band=0.0):
        if anisotropic:
            x, y, z = X - a[0], Y - a[1], Z - a[2]
            du = x * u[0] + y * u[1] + z * u[2]
            dv = x * v[0] + y * v[1] + z * v[2]
            along = x * axis[0] + y * axis[1] + z * axis[2]
            cap = along - np.clip(along, 0.0, length)
            if radius is not None:
                # Bound the three local coordinates independently. A thin
                # section only expands the bound along its own scaled axis.
                pad = radius + band * scale
                lower = np.sqrt(np.maximum(np.abs(du) - pad / sx, 0.) ** 2
                                + np.maximum(np.abs(dv) - pad / sy, 0.) ** 2
                                + np.maximum(np.abs(cap) - pad, 0.) ** 2)
                upper = np.sqrt((np.abs(du) + pad / sx) ** 2
                                + (np.abs(dv) + pad / sy) ** 2 + (np.abs(cap) + pad) ** 2)
                return lower - rmax, upper - rmin
            d = np.sqrt(du * du + dv * dv + cap * cap)
            t = np.clip(along / length, 0.0, 1.0) if length2 > 1e-18 else None
        else:
            d, t = _seg_distance(X, Y, Z, a, b)
            if radius is not None:
                # The total radius variation is finite even for a steep,
                # very short bone. Its slope must not widen unrelated limbs.
                return d - radius - band - rmax, d + radius + band - rmin
        if t is None:
            return d - rmax
        r = ra + (rb - ra) * t
        if amplitude:
            r = np.maximum(1e-5, r + 4 * amplitude * t * (1 - t))
        return d - r

    # Inside the segment the transverse gradient and axial radius slope
    # are orthogonal. The end caps have constant radius.
    slope = (abs(rb - ra) + 4 * abs(amplitude)) / length if length2 > 1e-18 else 0.0
    bound = max(1.0, math.hypot(1 / min(sx, sy), slope))
    if not math.isfinite(bound) or not math.isfinite(rmax * scale):
        raise AttaError("bad_arg", "bone profile exceeds the numeric range", path=path)
    return distance, rmin * min(1., sx, sy), rmax * scale, bound, scale


def skeleton_solid(joints, bones, *, segments=32, blend=0.0, resolution=0,
                   pose=None, backend="marching_tets", voxel_size=None, voxel_size_mm=None):
    """Grow a closed solid around a skeleton.

    ``joints`` is a list of ``{"id", "at", "radius"}``; ``bones`` is a list of
    ``{"a", "b", "radius_a", "radius_b"}`` naming joint ids.
    Every bone contributes ``distance_to_segment - radius(t)`` with the radius
    interpolated along the bone; every joint with a radius contributes a ball.
    The pieces are combined with a smooth minimum, so they fuse into one body
    instead of intersecting as separate lumps.

    Lengths are metres unless suffixed with ``_mm``. A bone's ``profile_scale``
    scales the local transverse axes, rotated about a -> b by ``roll_deg``.
    ``radius_mid`` sets the quadratic midpoint directly. ``bulge`` is a
    fractional increase over the mean endpoint radius (0.5 adds 50%).
    Joint poses rotate descendants about their pivot and translate the subtree
    in the parent's frame. Supplying a voxel size selects sparse DC. Joint
    and bone tags are evaluated at triangle centres, with ``body`` as fallback.

    Returns ``(mesh, info)`` in metres.

    Proportion and pose live in the skeleton, not in a parameter list: move a
    joint and the body follows; change a radius and only the flesh changes.
    That is the difference between designing a form and tuning a shape.
    """
    if not isinstance(joints, (list, tuple)) or not joints:
        raise AttaError("bad_arg", "skeleton needs at least one joint",
                        path="joints", fix='pass [{"id":"hip","at":[0,0,0]}]')
    backend, voxel_size = _backend(backend, voxel_size, voxel_size_mm)
    index = {}
    placed = {}
    joint_tags = {}
    for i, row in enumerate(joints):
        if not isinstance(row, dict):
            raise AttaError("bad_arg", "joint must be an object",
                            path="joints[%d]" % i,
                            fix='use {"id":..., "at":[...], "radius":...}')
        jid = row.get("id")
        if not isinstance(jid, str) or not jid:
            raise AttaError("bad_arg", "joint needs a non-empty id",
                            path="joints[%d].id" % i, fix="give each joint a unique id")
        if jid in index:
            raise AttaError("duplicate_id", "joint id %r is used twice" % jid,
                            path="joints[%d].id" % i, fix="rename one of them")
        index[jid] = i
        at = _as_vec3(row.get("at"), "at", "joints[%d].at" % i)
        r = row.get("radius", 0.0)
        r = float(r) if r is not None else 0.0
        if not math.isfinite(r) or r < 0.0:
            raise AttaError("bad_arg", "joint radius must be >= 0",
                            path="joints[%d].radius" % i, fix="use radius >= 0")
        placed[jid] = (at, r)
        joint_tags[jid] = _tag(row.get("tag"), "joints[%d].tag" % i)

    bones = list(bones or [])
    for i, row in enumerate(bones):
        if not isinstance(row, dict):
            raise AttaError("bad_arg", "bone must be an object",
                            path="bones[%d]" % i, fix='use {"a":"hip","b":"knee"}')
        for key in ("a", "b"):
            ref = row.get(key)
            if not isinstance(ref, str) or ref not in placed:
                raise AttaError("unknown_input", "bone %s names unknown joint %r"
                                % (key, ref), path="bones[%d].%s" % (i, key),
                                fix="available joints: " + ", ".join(index))
        if row.get("a") == row.get("b"):
            raise AttaError("bad_arg", "bone endpoints must differ",
                            path="bones[%d]" % i, fix="name two different joints")

    if not bones and not any(r > 0 for _, r in placed.values()):
        raise AttaError("bad_arg",
                        "skeleton has no bones and no joint radii, so it has no volume",
                        path="bones", fix="add a bone or give joints a radius")

    rotations = _pose_joints(placed, bones, pose) if pose is not None else {}
    # ---- resolve per-bone radii, and the thinnest feature for the grid
    resolved = []
    radii = [r for _, r in placed.values() if r > 0.0]
    tags = [joint_tags[jid] for jid, (_, r) in placed.items() if r > 0.0]
    lipschitz = max_scale = 1.0
    for i, row in enumerate(bones):
        a, ra0 = placed[row["a"]]
        b, rb0 = placed[row["b"]]
        ra = row.get("radius_a")
        rb = row.get("radius_b")
        ra = float(ra) if ra is not None else ra0
        rb = float(rb) if rb is not None else rb0
        if not (math.isfinite(ra) and math.isfinite(rb)):
            raise AttaError("bad_arg", "bone %d radius is not finite" % i,
                            path="bones[%d]" % i, fix="use finite radii")
        if ra < 0.0 or rb < 0.0:
            raise AttaError("bad_arg", "bone %d radius must be >= 0" % i,
                            path="bones[%d]" % i, fix="use non-negative radii")
        if ra <= 0.0 and rb <= 0.0 and not (row.get("radius_mid") or row.get("radius_mid_mm")):
            raise AttaError("bad_arg",
                            "bone %d has no radius at either end" % i,
                            path="bones[%d]" % i,
                            fix="set radius_a/radius_b or a joint radius")
        # A zero end is a tip: taper to a small cap rather than a knife edge.
        ra = max(ra, 1e-5)
        rb = max(rb, 1e-5)
        path = "bones[%d]" % i
        profile, thin, thick, bound, scale = _bone_profile(
            row, path, a, b, ra, rb, rotations.get(row["a"]))
        resolved.append(profile)
        radii.extend([thin, thick])
        lipschitz = max(lipschitz, bound)
        max_scale = max(max_scale, scale)
        tags.append(_tag(row.get("tag"), path + ".tag"))

    tagged = any(tags) or any(joint_tags.values())
    tags = [tag or "body" for tag in tags] if tagged else []

    r_min = min(radii) if radii else 1e-3
    pts = np.array([at for at, _ in placed.values()], dtype=np.float64)
    r_max = max(radii) if radii else 0.0
    lo = pts.min(axis=0) - r_max
    hi = pts.max(axis=0) + r_max

    blend = _number(blend, "blend")
    if blend < 0.0:
        raise AttaError("bad_arg", "blend must be >= 0", path="blend",
                        fix="use blend: 0 (or a few mm for an organic fillet)")

    # Repeated polynomial minima can extend the surface by at most one
    # blend radius in field units. Preserve the legacy dense grid exactly.
    if backend == "sparse_dc" or max_scale > 1:
        lo -= blend * max_scale
        hi += blend * max_scale

    # Grid spacing: enough voxels across the thinnest limb, capped for sanity.
    res = int(resolution) if resolution else 0
    if res > 0:
        span = float(np.linalg.norm(hi - lo)) or 1e-3
        spacing = span / float(max(8, min(_MAX_RES, res)))
    else:
        spacing = max(r_min / _MIN_VOX, 1e-5)
        span = float(np.linalg.norm(hi - lo)) or 1e-3
        spacing = max(spacing, span / float(_MAX_RES))

    def contributors(X, Y, Z, radius=None, band=0.0):
        for at, r in placed.values():
            if r > 0.0:
                d = np.sqrt((X - at[0]) ** 2 + (Y - at[1]) ** 2 + (Z - at[2]) ** 2) - r
                yield d if radius is None else (d - radius - band, d + radius + band)
        for profile in resolved:
            yield profile(X, Y, Z, radius, band)

    def bounds(X, Y, Z, radius, band):
        # The polynomial smooth minimum is monotone in both arguments.
        lower = upper = None
        for low, high in contributors(X, Y, Z, radius, band):
            lower = low if lower is None else _smin(lower, low, blend)
            upper = high if upper is None else _smin(upper, high, blend)
        return lower, upper

    def field(X, Y, Z, owners=None):
        phi = None
        if owners is not None:
            nearest = np.full(X.shape, np.inf)
        for i, d in enumerate(contributors(X, Y, Z)):
            if owners is not None:
                closer = d < nearest
                owners[closer] = i
                np.minimum(nearest, d, out=nearest)
            phi = d if phi is None else _smin(phi, d, blend)
        return phi

    out, extraction = _extract_form(field, lo, hi, voxel_size or spacing, "skeleton",
                                    backend, lipschitz=lipschitz, bounds=bounds, tags=tags)
    if tagged:
        # Classify the actual output triangles after any DC repairs/fairing.
        # Keep sparse voxel labels for subsequent brushes and graph branches.
        face_tags = []
        for start in range(0, len(out.faces), 65536):
            centers = out.verts[out.faces[start:start + 65536]].mean(axis=1)
            owners = np.empty(len(centers), dtype=np.int32)
            field(*centers.T, owners=owners)
            face_tags.extend(tags[i] for i in owners)
        out.meta["face_tags"] = face_tags
    info = {
        "joints": len(placed),
        "bones": len(bones),
        "pieces": len(placed) + len(bones),
        "blend_mm": round(blend * 1000.0, 4),
        **extraction,
    }
    return out, info


def skeleton_from_points(points, radius, *, closed=False, segments=32,
                         blend=0.0):
    """Convenience: a chain of joints through ``points`` (metres).

    Give the centre-line and one radius and the flesh follows.  ``closed``
    joins the last point to the first (a ring).
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 2:
        raise AttaError("bad_arg", "points must be (n>=2, 3)",
                        path="points", fix="pass a centre-line of [x,y,z] points")
    if not np.isfinite(pts).all():
        raise AttaError("bad_arg", "points contains NaN or Inf",
                        path="points", fix="remove non-finite coordinates")
    joints = [{"id": "p%d" % i, "at": pts[i].tolist(), "radius": radius}
              for i in range(len(pts))]
    bones = [{"a": "p%d" % i, "b": "p%d" % (i + 1)} for i in range(len(pts) - 1)]
    if closed and len(pts) > 2:
        bones.append({"a": "p%d" % (len(pts) - 1), "b": "p0"})
    return skeleton_solid(joints, bones, segments=segments, blend=blend)


# ---------------------------------------------------------------- silhouette

def _loop_area(loop):
    p = np.asarray(loop, dtype=np.float64)
    return 0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1)
                              - p[:, 1] * np.roll(p[:, 0], -1)))


def _clean_loop(loop, name, path):
    p = np.asarray(loop, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 3:
        raise AttaError("bad_arg", "%s must be a closed 2D loop of >= 3 points"
                        % name, path=path, fix="pass [[x,y], ...] in mm")
    if not np.isfinite(p).all():
        raise AttaError("bad_arg", "%s contains NaN or Inf" % name, path=path,
                        fix="remove non-finite coordinates")
    if len(p) > 3 and np.allclose(p[0], p[-1]):
        p = p[:-1]
    if abs(_loop_area(p)) <= 1e-12:
        raise AttaError("bad_arg", "%s has zero area" % name, path=path,
                        fix="give the outline a non-degenerate polygon")
    if _loop_area(p) < 0.0:
        p = p[::-1]
    return p


def _poly_distance(u, v, loop):
    """Unsigned distance from each (u,v) grid point to a closed polygon."""
    n = len(loop)
    best = np.full(u.shape, np.inf)
    for i in range(n):
        ax, ay = float(loop[i, 0]), float(loop[i, 1])
        bx, by = float(loop[(i + 1) % n, 0]), float(loop[(i + 1) % n, 1])
        ex, ey = bx - ax, by - ay
        den = ex * ex + ey * ey
        if den <= 1e-18:
            d = np.sqrt((u - ax) ** 2 + (v - ay) ** 2)
        else:
            t = np.clip(((u - ax) * ex + (v - ay) * ey) / den, 0.0, 1.0)
            d = np.sqrt((u - (ax + t * ex)) ** 2 + (v - (ay + t * ey)) ** 2)
        best = np.minimum(best, d)
    return best


def _poly_inside(u, v, loop):
    """Even-odd point-in-polygon, vectorised over the grid."""
    inside = np.zeros(u.shape, dtype=bool)
    n = len(loop)
    for i in range(n):
        x1, y1 = float(loop[i, 0]), float(loop[i, 1])
        x2, y2 = float(loop[(i + 1) % n, 0]), float(loop[(i + 1) % n, 1])
        cond = (y1 > v) != (y2 > v)
        if not cond.any():
            continue
        xint = (x2 - x1) * (v - y1) / ((y2 - y1) or 1e-15) + x1
        inside ^= cond & (u < xint)
    return inside


def _signed_poly_distance(u, v, loop):
    """Compute each projected column only once in a sparse brick packet."""
    inverse = None
    if u.ndim == 1 and len(u) >= 1024:
        # Each pair of float64 coordinates names an entire depth column.
        # The temporary map is bounded by the packet, even for distant parts.
        pairs = np.column_stack((u, v)).view("V16").ravel()
        _, first, inverse = np.unique(pairs, return_index=True, return_inverse=True)
        u, v = u[first], v[first]
    d = _poly_distance(u, v, loop)
    d = np.where(_poly_inside(u, v, loop), -d, d)
    return d if inverse is None else d[inverse]


def _view_axes(view):
    """(u_axis, v_axis, depth_axis) for a named orthographic view."""
    return {
        "front": (0, 2, 1),   # u=x, v=z, depth=y
        "top": (0, 1, 2),     # u=x, v=y, depth=z
        "right": (1, 2, 0),   # u=y, v=z, depth=x
    }[view]


def silhouette_solid(views, *, height=None, resolution=0, smooth=0.0, smooth_mm=None,
                     tag=None, backend="marching_tets", voxel_size=None, voxel_size_mm=None):
    """Intersect orthographic outlines into a solid (visual hull).

    ``views`` maps a view name to ``{"outline": [[u,v], ...], "depth":
    [min,max]}``.  ``front`` is (u=x, v=z), ``top`` is (u=x, v=y), ``right`` is
    (u=y, v=z) — the same convention as :mod:`atta.probe`.

    The hull is built as a field: ``max`` over views of
    ``max(polygon_distance, depth_slab_distance)``.  Intersecting fields is
    exact and watertight, where intersecting meshes can fail on a coincident
    face.

    Positive ``smooth`` (metres) rounds intersections between successive view
    fields with a polynomial smooth maximum. A voxel size selects sparse DC.

    The result is the **visual hull**: the largest solid consistent with every
    view.  It cannot represent a concavity no view reveals, so treat it as a
    first body to refine, not a finished part.
    """
    if not isinstance(views, dict) or not views:
        raise AttaError("bad_arg", "views must be a non-empty object",
                        path="views",
                        fix='use {"front":{"outline":[...]}, "top":{...}}')
    backend, voxel_size = _backend(backend, voxel_size, voxel_size_mm)
    tag = _tag(tag, "tag")
    smooth = (_number(smooth_mm, "smooth_mm") * 1e-3 if smooth_mm is not None
              else _number(smooth, "smooth"))
    if smooth < 0:
        raise AttaError("bad_arg", "smooth must be non-negative", path="smooth")
    known = ("front", "top", "right")
    unknown = [k for k in views if str(k).lower() not in known]
    if unknown:
        raise AttaError("bad_arg", "unknown view(s): %s" % ", ".join(map(str, unknown)),
                        path="views",
                        fix="use front (x-z), top (x-y) and/or right (y-z)")

    prepared = []
    extents = {}
    for name, raw in views.items():
        key = str(name).lower()
        if not isinstance(raw, dict):
            raise AttaError("bad_arg", "view %r must be an object" % key,
                            path="views.%s" % key,
                            fix='use {"outline":[[u,v],...]}')
        loop = _clean_loop(raw.get("outline"), "views.%s.outline" % key,
                           "views.%s.outline" % key)
        depth = raw.get("depth")
        if depth is None:
            if height is None:
                raise AttaError("bad_arg",
                                "view %r needs depth (or pass height)" % key,
                                path="views.%s.depth" % key,
                                fix="pass [min,max] along the view axis")
            depth = [0.0, float(height)]
        if not isinstance(depth, (list, tuple)) or len(depth) != 2:
            raise AttaError("bad_arg", "views.%s.depth must be [min,max]" % key,
                            path="views.%s.depth" % key, fix="use [0, 0.04]")
        d0, d1 = float(depth[0]), float(depth[1])
        if not (math.isfinite(d0) and math.isfinite(d1)) or d1 <= d0:
            raise AttaError("bad_arg", "view %r depth must be finite with max > min"
                            % key, path="views.%s.depth" % key,
                            fix="use [0, 0.04] in metres")
        prepared.append((key, loop, d0, d1))
        lo = loop.min(axis=0)
        hi = loop.max(axis=0)
        extents[key] = {"u_mm": [round(float(lo[0]) * 1000.0, 3),
                                 round(float(hi[0]) * 1000.0, 3)],
                        "v_mm": [round(float(lo[1]) * 1000.0, 3),
                                 round(float(hi[1]) * 1000.0, 3)],
                        "depth_mm": [round(d0 * 1000.0, 3), round(d1 * 1000.0, 3)]}

    # World bbox: the intersection of every view's implied slab.  Lower bounds
    # start at -inf and upper at +inf, then each view tightens them.
    lo = np.full(3, -np.inf)
    hi = np.full(3, np.inf)
    for key, loop, d0, d1 in prepared:
        ua, va, da = _view_axes(key)
        ulo, uhi = float(loop[:, 0].min()), float(loop[:, 0].max())
        vlo, vhi = float(loop[:, 1].min()), float(loop[:, 1].max())
        lo[ua] = max(lo[ua], ulo)
        hi[ua] = min(hi[ua], uhi)
        lo[va] = max(lo[va], vlo)
        hi[va] = min(hi[va], vhi)
        lo[da] = max(lo[da], d0)
        hi[da] = min(hi[da], d1)
    if not np.isfinite(lo).all() or not np.isfinite(hi).all() \
            or np.any(hi <= lo):
        raise AttaError("form_inconsistent",
                        "the views do not overlap in a common bounding box",
                        path="views",
                        fix="check that every outline uses the same mm origin and "
                            "that depth_mm spans the same axis")

    res = int(resolution) if resolution else 0
    if res > 0:
        span = float(np.linalg.norm(hi - lo)) or 1e-3
        spacing = span / float(max(8, min(_MAX_RES, res)))
    else:
        span = float(np.linalg.norm(hi - lo)) or 1e-3
        spacing = span / 96.0

    # For rectangular projections the hull is exactly three orthogonal
    # slabs. Merge repeated bounds before smoothing: smooth-max(d, d, k)
    # would otherwise shift a shared flat face by k/4 and keep its crease.
    slab_hull = smooth > 0 and len(prepared) > 1 and all(
        len(loop) == 4 and np.all(np.any(loop == np.roll(loop, 1, axis=0), axis=1))
        for _, loop, _, _ in prepared)

    def field(*coords, owners=None):
        if owners is not None:
            owners.fill(0)
        if slab_hull:
            x, y, z = (np.maximum(a - p, p - b) for p, a, b in zip(coords, lo, hi))
            return -_smin(_smin(-x, -y, smooth), -z, smooth)
        phi = None
        for key, loop, d0, d1 in prepared:
            ua, va, da = _view_axes(key)
            u, v, w = coords[ua], coords[va], coords[da]
            d2 = _signed_poly_distance(u, v, loop)
            slab = np.maximum(d0 - w, w - d1)
            view_phi = np.maximum(d2, slab)
            if phi is None:
                phi = view_phi
            elif smooth > 0.0:
                phi = -_smin(-phi, -view_phi, smooth)
            else:
                phi = np.maximum(phi, view_phi)
        return phi

    out, extraction = _extract_form(field, lo, hi, voxel_size or spacing, "silhouette",
                                    backend, tags=[tag] if tag else [])
    if tag:
        out.meta["face_tags"] = [tag] * len(out.faces)
    if smooth:
        extraction["smooth_mm"] = round(smooth * 1000, 4)
    info = {
        "views": [k for k, _, _, _ in prepared],
        "hull": "visual",
        "extents": extents,
        **extraction,
    }
    return out, info


# ---------------------------------------------------------------- agreement

def _rasterize_loop_like(loop_mm, mesh, view, res):
    """Rasterise ``loop_mm`` on the same pixel frame as ``mesh``'s silhouette.

    ``probe.silhouette`` frames each view from the mesh's own projected extent
    (centred, square span).  To compare pixel-for-pixel the target loop has to
    use that same frame, so project the mesh, derive the frame, and map the
    loop into it.
    """
    right, up = probe._basis(view)
    v = np.asarray(mesh.verts, dtype=np.float64)
    u = v @ right
    vv = v @ up
    umin, umax = float(u.min()), float(u.max())
    vmin, vmax = float(v.min()), float(v.max())
    uc, vc = (umin + umax) * 0.5, (vmin + vmax) * 0.5
    span = max(umax - umin, vmax - vmin, 1e-12)

    p = np.asarray(loop_mm, dtype=np.float64) * 1e-3
    px = (p[:, 0] - uc) / span * (res - 1) + (res - 1) * 0.5
    # probe flips the vertical axis when rasterising.
    py = -(p[:, 1] - vc) / span * (res - 1) + (res - 1) * 0.5

    occ = np.zeros((res, res), dtype=bool)
    n = len(px)
    ys = np.arange(res, dtype=np.float64)
    for i in range(n):
        x1, y1 = float(px[i]), float(py[i])
        x2, y2 = float(px[(i + 1) % n]), float(py[(i + 1) % n])
        cond = (y1 > ys) != (y2 > ys)
        if not cond.any():
            continue
        xint = (x2 - x1) * (ys - y1) / ((y2 - y1) or 1e-15) + x1
        for row in np.nonzero(cond)[0]:
            lo = int(math.ceil(xint[row] - 0.5))
            if lo < 0:
                lo = 0
            if lo < res:
                occ[row, lo:] ^= True
    return occ


def form_agreement(mesh, target, *, res=32, views=("front", "top", "right")):
    """Measure how well a built mesh matches a target form.

    ``target`` may be:

    * ``{"views": {name: {"outline_mm": [[u,v],...]}}}`` — compare silhouettes
      to the given outlines (IoU per view, plus a signed occupancy error);
    * ``{"skeleton": {"joints": [...], "bones": [...]}}`` — grow the skeleton
      and compare the two solids;
    * a ``Mesh`` — compare directly.

    Returns per-view ``iou``, a ``score`` (mean IoU) and ``worst_view``, so "it
    looks wrong from the side" is a locatable fact rather than a feeling.  The
    ASCII overlay marks ``+`` where the model is fatter than the target and
    ``-`` where it is thinner.  This is a judgement aid, not a verdict.
    """
    res = max(8, min(64, int(res)))
    view_list = [str(v).lower() for v in (views or ("front", "top", "right"))]

    if isinstance(target, M.Mesh):
        ref = target
        target_kind = "mesh"
        target_views = None
    elif isinstance(target, dict) and "skeleton" in target:
        sk = target.get("skeleton") or {}
        ref, _ = skeleton_solid(sk.get("joints") or [], sk.get("bones") or [],
                                segments=int(sk.get("segments", 32)),
                                blend=float(sk.get("blend", 0.0)))
        target_kind = "skeleton"
        target_views = None
    elif isinstance(target, dict) and "views" in target:
        ref = None
        target_kind = "views"
        target_views = target.get("views") or {}
    else:
        raise AttaError("bad_arg",
                        "target must be a Mesh, {views:...} or {skeleton:...}",
                        path="target",
                        fix='pass {"views":{"front":{"outline":[...]}}}')

    got = probe.silhouette(mesh, views=tuple(view_list), res=res)
    out_views = {}
    for name in view_list:
        mine = got["views"].get(name) or {}
        mb = np.array([[c == "1" for c in row] for row in (mine.get("bitmap") or [])],
                      dtype=bool)
        if target_views is not None:
            raw = target_views.get(name)
            if not isinstance(raw, dict) or raw.get("outline") is None:
                out_views[name] = {"iou": None,
                                   "note": "target has no %s outline" % name}
                continue
            loop = _clean_loop(raw.get("outline"), "views.%s.outline" % name,
                               "views.%s.outline" % name)
            tb = _rasterize_loop_like(loop, mesh, name, res)
        else:
            rb = probe.silhouette(ref, views=(name,), res=res)
            rv = rb["views"].get(name) or {}
            tb = np.array([[c == "1" for c in row] for row in (rv.get("bitmap") or [])],
                          dtype=bool)
        if mb.shape != tb.shape:
            out_views[name] = {"iou": None, "note": "bitmap shape mismatch"}
            continue
        inter = int((mb & tb).sum())
        union = int((mb | tb).sum())
        iou = round(inter / union, 4) if union else 1.0
        rows = []
        for i in range(res):
            row = []
            for j in range(res):
                if mb[i, j] and tb[i, j]:
                    row.append("#")
                elif mb[i, j]:
                    row.append("+")
                elif tb[i, j]:
                    row.append("-")
                else:
                    row.append(".")
            rows.append("".join(row))
        out_views[name] = {
            "iou": iou,
            "pixels_model": int(mb.sum()),
            "pixels_target": int(tb.sum()),
            "occupancy_delta": int(mb.sum()) - int(tb.sum()),
            "verdict": ("matches" if iou >= 0.90
                        else "close" if iou >= 0.75
                        else "differs"),
            "ascii": rows,
            "legend": "# both, + model only (too fat), - target only (too thin)",
        }

    scores = [v["iou"] for v in out_views.values() if v.get("iou") is not None]
    score = round(float(np.mean(scores)), 4) if scores else None
    worst = None
    if scores:
        worst = min((kv for kv in out_views.items() if kv[1].get("iou") is not None),
                    key=lambda kv: kv[1]["iou"])[0]

    b_got = M.bbox(mesh)
    payload = {
        "schema": "atta.form_agreement/v1",
        "target_kind": target_kind,
        "views": out_views,
        "score": score,
        "worst_view": worst,
        "bbox_model_mm": [round(float(x) * 1000.0, 3) for x in b_got["size"]],
        "volume_model_mm3": round(float(mesh.volume()) * 1e9, 3),
        "res": res,
        "units": "mm",
        "exact": False,
        "method": METHOD,
    }
    if ref is not None:
        b_ref = M.bbox(ref)
        payload["bbox_target_mm"] = [round(float(x) * 1000.0, 3) for x in b_ref["size"]]
        payload["volume_target_mm3"] = round(float(ref.volume()) * 1e9, 3)
        vr = float(ref.volume())
        payload["volume_ratio"] = (round(float(mesh.volume()) / vr, 4)
                                   if vr > 0 else None)
        payload["bbox_delta_mm"] = [
            round(float(a - b) * 1000.0, 3)
            for a, b in zip(b_got["size"], b_ref["size"])]
    return payload
