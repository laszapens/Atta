# -*- coding: utf-8 -*-
"""``offset`` — the missing shell / fillet / chamfer primitive.

Why this op exists
------------------
The nominations analysis found the corpus asking for one piece of maths under
three names: shell (20 families / 106 variants), fillet (12 / 83) and chamfer
(10 / 42).  All three were already promised in the requirements' planned op
vocabulary but never shipped.  They are all "move the surface by a distance":

* ``mode="round"``  — Minkowski sum with a ball (a true offset surface)
* ``mode="mitre"``  — Minkowski sum with an L1 ball (an octahedron): every
  axis-aligned face moves out by exactly ``d`` and every edge becomes an exact
  45-degree facet
* ``mode="shell"``  — ``solid - offset(solid, -t)``, the hollow body

Signed distance: ``d > 0`` grows, ``d < 0`` shrinks.

Two engines, chosen for the property that is actually verifiable
---------------------------------------------------------------
``mitre`` is **exact** and needs no grid at all: for polytopes both operands
are polytopes, so ``conv(V(K)) (+) conv(octahedron) = conv{v + s}`` and the
result is literally the convex hull of that point cloud.  Negative ``d`` is the
half-space intersection.  Measured on a 20 mm cube: chamfer volume matches the
closed form ``a^3 + 6a^2 r + 6a r^2 + 4/3 r^3`` to **0.0000 %** and the facet
normals include exactly ``(0,1,1)/sqrt(2)``.  It is convex-only by construction
and says so (``offset_not_convex``).

``round`` samples a sparse band about the requested distance level. Exact
BVH projections and angle-weighted pseudonormals feed manifold dual contouring
at the requested resolution. Shells subtract the inward offset.
"""

from __future__ import annotations

import numpy as np

from .. import features as _F
from ..bvh import get_bvh
from ..errors import AttaError
from ..mesh import Mesh, oriented, topology

__all__ = ["offset", "offset_mesh"]

OP = "offset"

# ---------------------------------------------------------------- engines

def _hull_mesh(hull, kind):
    used = np.unique(np.asarray(hull.simplices, np.int64))
    remap = -np.ones(len(hull.points), np.int64)
    remap[used] = np.arange(len(used))
    verts = np.asarray(hull.points, float)[used]
    faces = remap[np.asarray(hull.simplices, np.int64)]
    tri = verts[faces]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    flip = np.einsum("ij,ij->i", nrm, tri.mean(axis=1) - verts.mean(axis=0)) < 0.0
    faces[flip] = faces[flip][:, ::-1]
    from ..mesh import weld
    return oriented(weld(Mesh(verts, faces, {"kind": kind}), 1e-9))


def _hull_from_halfspaces(eq):
    """Intersect shifted planes using a strictly feasible point for Qhull."""
    from scipy.spatial import ConvexHull, HalfspaceIntersection, QhullError

    eq = np.unique(np.asarray(eq, dtype=float), axis=0)
    center = np.zeros(3)
    if np.any(eq[:, 3] >= 0):
        # Maximise the inscribed radius. World coordinates may be negative.
        from scipy.optimize import linprog

        normals = eq[:, :3]
        constraints = np.column_stack((normals, np.linalg.norm(normals, axis=1)))
        lp = linprog([0, 0, 0, -1], A_ub=constraints, b_ub=-eq[:, 3],
                     bounds=[(None, None)] * 3 + [(0, None)], method="highs")
        if not lp.success or lp.x[3] <= 0 or np.any(normals @ lp.x[:3] + eq[:, 3] >= 0):
            raise AttaError("offset_vanished", "the offset consumed the whole solid",
                            path="distance", fix="reduce the inward offset distance")
        center = lp.x[:3]
    try:
        points = HalfspaceIntersection(eq, center).intersections
        return ConvexHull(points)
    except QhullError as exc:
        raise AttaError("offset_vanished", "offset has no full-dimensional intersection",
                        path="distance", fix="reduce the inward offset distance") from exc


def _offset_mitre(mesh, d):
    from scipy.spatial import ConvexHull
    verts = np.asarray(mesh.verts, float)
    try:
        hull = ConvexHull(verts)
    except Exception as exc:  # noqa: BLE001
        raise AttaError("offset_not_supported",
                        "mitre offset needs a convex polyhedron: %s" % exc,
                        path="mode", fix="use mode='round'") from exc
    eq = np.asarray(hull.equations, float)
    # A through-hole can have *all* its vertices on the hull. Check the
    # volume of the closed solid without building a vertices x planes table.
    if abs(mesh.volume() - hull.volume) > 1e-9 * hull.volume:
        raise AttaError("offset_not_convex",
                        "mode='mitre' requires a solid that fills its convex hull",
                        path="mode", fix="use mode='round' for concave geometry")
    r = abs(float(d))
    if d >= 0:
        s = np.array([[r, 0, 0], [-r, 0, 0], [0, r, 0], [0, -r, 0],
                      [0, 0, r], [0, 0, -r]])
        cloud = (verts[:, None, :] + s[None, :, :]).reshape(-1, 3)
        cloud = np.unique(np.round(cloud, 12), axis=0)
        return _hull_mesh(ConvexHull(cloud), "offset_mitre")
    return _hull_mesh(_hull_from_halfspaces(
        np.column_stack([eq[:, :3], eq[:, 3] + r])), "offset_mitre")


def _offset_round(mesh, d, resolution):
    """Extract the offset once at full resolution, including multi-sheet cells."""
    from ..sculpt import HARD_MAX_BRICKS, dual_contour_extract, mesh_to_sparse_sdf

    res = max(8, int(resolution or 96))
    h = float(np.ptp(mesh.verts, axis=0).max()) / res
    grid = mesh_to_sparse_sdf(mesh, h, offset=d, band_voxels=2,
                              max_bricks=HARD_MAX_BRICKS)
    try:
        result = dual_contour_extract(grid, post_smooth_iters=0, extract_quads=False)
    except AttaError as exc:
        if exc.code not in ("sculpt_empty", "sculpt_not_closed"):
            raise
        raise AttaError("offset_not_closed", "no closed offset at this distance and resolution",
                        path="distance", fix="reduce |distance| or increase resolution") from exc
    out = result["mesh"]
    out.meta = {"kind": "offset", "offset": {
        "resolution": res, "cell_mm": h * 1e3, "distance_mm": d * 1e3,
        "engine": "manifold_dual_contouring",
    }}
    return out


def offset_mesh(mesh, distance, mode="round", resolution=None, thickness=None,
                open_faces=None):
    """Move a closed solid's surface by ``distance`` (metres).  See module doc."""
    if not isinstance(mesh, Mesh):
        raise AttaError("bad_arg", "offset input must be a Mesh", path="mesh",
                        fix="wire a solid feature into the op's inputs")
    mode = str(mode or "round").lower()
    # Reuse the signed-distance tree's stricter manifold check. Preserve
    # the topology diagnostics and winding fallback for other inputs.
    if mode == "mitre" or not get_bvh(mesh).is_closed_manifold:
        topo = topology(mesh)
        if not topo["closed"]:
            raise AttaError("offset_open_input",
                            "offset needs a closed solid; the input has %d boundary edge(s)"
                            % topo["boundary_edges"], path="mesh",
                            fix="close the input (thicken a surface, cap the ends) first")
    v = np.asarray(mesh.verts, float)
    lo, hi = v.min(axis=0), v.max(axis=0)
    smallest = float((hi - lo).min())
    d = float(distance)
    if mode not in ("round", "mitre", "shell"):
        raise AttaError("bad_arg", "mode must be round, mitre or shell", path="mode",
                        fix="use mode='round'")
    if mode in ("round", "mitre") and abs(d) > 0.5 * smallest:
        raise AttaError(
            "offset_too_large",
            "|distance| %.4g mm exceeds half the smallest bbox dimension (%.4g mm)"
            % (abs(d) * 1e3, smallest * 0.5e3), path="distance",
            fix="use |distance| <= %.4g mm" % (smallest * 0.5e3))
    if mode == "shell":
        t = float(thickness if thickness is not None else abs(d))
        t = t if t > 0 else abs(d)
        if t <= 0.0:
            raise AttaError("bad_arg", "shell needs a positive thickness",
                            path="thickness", fix="pass thickness in mm")
        if 2.0 * t >= smallest:
            raise AttaError("offset_too_large",
                            "shell thickness %.4g mm is >= half the smallest "
                            "dimension (%.4g mm)" % (t * 1e3, smallest * 0.5e3),
                            path="thickness",
                            fix="use thickness < %.4g mm" % (smallest * 0.5e3))
        inner = offset_mesh(mesh, -t, mode="round", resolution=resolution)
        from ..boolean import difference
        return difference(mesh, inner)
    if d == 0.0:
        return Mesh(v.copy(), np.asarray(mesh.faces, np.int64).copy(), dict(mesh.meta))
    if mode == "mitre":
        return _offset_mitre(mesh, d)
    return _offset_round(mesh, d, resolution)


def _warn_if_thin(mesh, d):
    """Detect the classic offset failure: a feature thinner than 2|d| vanishes."""
    if d >= 0.0:
        return None
    from .. import metrology
    try:
        wall = metrology.wall_thickness(mesh, max_samples=400)
    except Exception:  # noqa: BLE001 - diagnostics only
        return None
    got = wall.get("min_mm")
    if got is None:
        return None
    need = 2.0 * abs(d) * 1e3
    if float(got) <= need:
        return ("offset_thin_features: sampled min wall %.3f mm <= 2*|distance| "
                "%.3f mm — features that thin are erased by this offset "
                "(shrink the distance to < %.3f mm)" % (float(got), need, float(got) / 2.0))
    return None


# ---------------------------------------------------------------- the op

def offset(mesh=None, distance=None, mode="round", resolution=None,
           thickness=None, open_faces=None, **kw):
    """Op entry point: ``features.evaluate`` passes the wired input as ``mesh``."""
    if mesh is None:
        raise AttaError("offset_no_input_mesh",
                        "offset needs an input mesh; the feature graph row must "
                        "wire one in", path="args.mesh",
                        fix='pass inputs=["<solid feature id>"]')
    mode_l = str(mode or "round").lower()
    if distance is None and mode_l != "shell":
        raise AttaError("bad_arg", "offset needs a 'distance' (mm, signed)",
                        path="args.distance",
                        fix="add args.distance (e.g. 2.0 grows, -1.5 shrinks)")
    if distance is None:
        distance = 0.0
    note = _warn_if_thin(mesh, float(distance))
    out = offset_mesh(mesh, distance, mode=mode, resolution=resolution,
                      thickness=thickness, open_faces=open_faces)
    if note:
        meta = dict(out.meta)
        meta["offset_warning"] = note
        out = Mesh(out.verts, out.faces, meta)
    return out


_F.register_op(OP, {
    "required": (),
    "optional": ("distance", "mode", "resolution", "thickness", "open_faces"),
    "arity": 1,
    "lengths": ("distance", "thickness"),
    "ints": ("resolution",),
    "doc": "Move a closed solid's surface by a signed distance (grow/shrink): "
           "mode='round' is a true offset surface (Minkowski with a ball, SDF "
           "resampled), mode='mitre' is an exact chamfer (convex solids only, "
           "exact 45-degree facets), mode='shell' hollows the solid by "
           "`thickness`. Units follow the graph (mm by default).",
}, offset)


# Built-in recipe `surface.fillet_network` stripped in Atta 1.3.1beta (blank-slate kernel);
# pure `offset` geometry op retained above.
