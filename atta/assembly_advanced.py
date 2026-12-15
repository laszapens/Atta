# -*- coding: utf-8 -*-
"""Monster-grade assembly analysis & synthesis (Atta 1.3.1beta).

Pure NumPy + SciPy + Manifold3D engines built on top of :mod:`atta.assembly`
and :mod:`atta.assembly_perception`:

1. ``mass_properties`` — Exact tetrahedral divergence-theorem mass, 3D center
   of mass, 3x3 inertia tensor, and ground convex-hull tip-over stability.
2. ``sweep_motion`` — Warm-started closed-loop SE(3) kinematic motion sweep
   with per-frame dynamic collision, minimum swept clearance, and motion envelope.
3. ``tolerance_stack`` — Jacobian Worst-Case + RSS + Monte-Carlo tolerance
   stack-up propagation through the real SE(3) assembly solver.
4. ``seat_contact`` & ``resolve_collisions`` — Perception-guided auto-seating
   and nullspace-preserving collision-free pose repair.
"""

from __future__ import annotations

import copy
import math
import os
import time
from collections.abc import Mapping
from typing import Any

import numpy as np

from . import probe
from .errors import AttaError
from .mesh import Mesh

# Physical densities in g / cm^3 (= 1e-3 g / mm^3)
MATERIAL_DENSITY_G_CM3: dict[str, float] = {
    "steel": 7.85,
    "brushed_steel": 7.85,
    "stainless": 8.00,
    "powder_steel": 7.85,
    "aluminum": 2.70,
    "aluminium": 2.70,
    "brass": 8.50,
    "copper": 8.96,
    "gold": 19.32,
    "titanium": 4.50,
    "plastic": 1.05,
    "abs": 1.05,
    "pla": 1.24,
    "petg": 1.27,
    "nylon": 1.15,
    "ceramic": 2.40,
    "porcelain": 2.40,
    "quartz": 2.65,
    "glass": 2.50,
    "glass_frosted": 2.50,
    "wood": 0.65,
    "dark": 1.20,
    "default": 1.20,
}


# ------------------------------------------------------------------ exact mass & stability

def _mesh_mass_props(mesh: Mesh, density_g_cm3: float) -> dict:
    """Exact closed-mesh volume, CoM, and 3x3 inertia tensor via tetrahedral decomposition."""
    v = np.asarray(mesh.verts, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    if len(v) == 0 or len(f) == 0:
        return _mass_report(0., density_g_cm3, np.zeros(3), np.zeros((3, 3)))
    # Shift origin to mesh mean for numerical precision
    ref = v.mean(axis=0)
    p0 = v[f[:, 0]] - ref
    p1 = v[f[:, 1]] - ref
    p2 = v[f[:, 2]] - ref

    cross = np.cross(p1, p2)
    det = np.einsum("ij,ij->i", p0, cross)  # 6 * signed tet volume (m^3)
    vol_m3 = float(np.sum(det) / 6.0)
    if vol_m3 < 0.0:
        det = -det
        vol_m3 = -vol_m3
    if vol_m3 < 1e-18:
        return _mass_report(0., density_g_cm3, ref, np.zeros((3, 3)))

    # Exact centroid of each tetrahedron is (0 + p0 + p1 + p2) / 4
    tet_vol = det / 6.0
    com_rel = np.sum(tet_vol[:, None] * (p0 + p1 + p2) * 0.25, axis=0) / vol_m3

    # Exact canonical covariance matrix C = integral (x x^T) dV about `ref`
    # For a tet with vertices (0, a, b, c):
    # C_tet = (V_tet / 20) * (2(aa^T + bb^T + cc^T) + ab^T + ba^T + ac^T + ca^T + bc^T + cb^T)
    #       = (V_tet / 20) * ((a+b+c)(a+b+c)^T + aa^T + bb^T + cc^T)
    s = p0 + p1 + p2
    w = (tet_vol / 20.0)[:, None, None]
    C = np.sum(
        w * (
            s[:, :, None] * s[:, None, :]
            + p0[:, :, None] * p0[:, None, :]
            + p1[:, :, None] * p1[:, None, :]
            + p2[:, :, None] * p2[:, None, :]
        ),
        axis=0,
    )
    # Parallel-axis shift to exact CoM
    C_com = C - vol_m3 * np.outer(com_rel, com_rel)
    # Inertia tensor I = rho * (tr(C) I - C)
    density_g_m3 = float(density_g_cm3) * 1e6
    I_g_m2 = density_g_m3 * (float(np.trace(C_com)) * np.eye(3) - C_com)
    return _mass_report(vol_m3, density_g_cm3, ref + com_rel, I_g_m2)


def _mass_report(vol_m3, density_g_cm3, com_m, I_g_m2):
    """Keep SI values at full precision through placement and aggregation."""
    I_g_mm2 = I_g_m2 * 1e6
    com_world_mm = com_m * 1000.0
    vol_mm3 = vol_m3 * 1e9
    mass_g = vol_mm3 * float(density_g_cm3) * 1e-3
    return {
        "volume_mm3": round(float(vol_mm3), 4),
        "mass_g": round(float(mass_g), 4),
        "com_mm": [round(float(x), 4) for x in com_world_mm],
        "inertia_g_mm2": [[round(float(val), 4) for val in row] for row in I_g_mm2],
        "_vol_m3": vol_m3,
        "_mass_g": mass_g,
        "_com_m": com_m,
        "_I_g_m2": I_g_m2,
    }


def _point_in_convex_hull_margin(pt_xy: np.ndarray, pts_xy: np.ndarray) -> dict:
    """Signed distance margin (mm) of 2D CoM projection inside support convex hull."""
    if len(pts_xy) < 3:
        return {"supported": False, "margin_mm": -1e6, "support_area_mm2": 0.0,
                "note": "insufficient ground contact points"}
    from scipy.spatial import ConvexHull, QhullError

    try:
        hull = ConvexHull(pts_xy)
    except QhullError:
        # Collinear / degenerate footprint
        span = np.ptp(pts_xy, axis=0)
        return {"supported": False, "margin_mm": 0.0, "support_area_mm2": 0.0,
                "note": "degenerate/collinear support footprint",
                "footprint_span_mm": [round(float(x * 1000.0), 3) for x in span]}

    # Equations are [nx, ny, offset] with nx*x + ny*y + offset <= 0 inside hull
    eq = hull.equations
    signed = eq[:, 0] * float(pt_xy[0]) + eq[:, 1] * float(pt_xy[1]) + eq[:, 2]
    # Inside hull => all signed <= 0; positive margin = min(-signed)
    margin_m = float(np.min(-signed))
    return {
        "supported": bool(margin_m >= -1e-6),
        "margin_mm": round(margin_m * 1000.0, 4),
        "support_area_mm2": round(float(hull.volume) * 1e6, 3),  # in 2D, hull.volume is area
        "hull_vertices": int(len(hull.vertices)),
    }


def mass_properties(
    built: Mapping[str, Any],
    *,
    densities: Mapping[str, float] | None = None,
    gravity_axis: tuple[float, float, float] = (0.0, 0.0, -1.0),
    support_band_mm: float = 1.0,
    _part_keys: Mapping[str, str] | None = None,
) -> dict:
    """Compute exact per-part & total mass, CoM, inertia tensor, and tip-over stability."""
    part_meshes: Mapping[str, Mesh] = built.get("part_meshes") or {}
    parts_obj = built.get("parts") or {}
    dens_override = dict(densities or {})

    per_part: dict[str, dict] = {}
    total_mass = 0.0
    total_vol = 0.0
    weighted_com = np.zeros(3, dtype=np.float64)
    raw_items = []
    all_verts = []
    local_props = {}

    for pid, mesh in part_meshes.items():
        part = parts_obj.get(pid)
        mat = (getattr(part, "material", None) or "default") if part is not None else "default"
        mat_key = str(mat).strip().lower()
        rho = float(dens_override.get(pid, MATERIAL_DENSITY_G_CM3.get(mat_key, MATERIAL_DENSITY_G_CM3["default"])))
        if _part_keys is None:
            mp = _mesh_mass_props(mesh, rho)
        else:
            # Integrate once per shape at unit density. The centroid moves
            # with the pose, and inertia about it only rotates and scales.
            key = _part_keys[pid]
            if key not in local_props:
                local_props[key] = _mesh_mass_props(part.mesh, 1.)
            local = local_props[key]
            R = part.pose.R
            mp = _mass_report(local["_vol_m3"], rho, part.pose.point(local["_com_m"]),
                              rho * (R @ local["_I_g_m2"] @ R.T))
        total_mass += mp["_mass_g"]
        total_vol += mp["volume_mm3"]
        weighted_com += mp["_mass_g"] * mp["_com_m"]
        raw_items.append(mp)
        if len(mesh.verts):
            all_verts.append(np.asarray(mesh.verts, dtype=np.float64))
        per_part[pid] = {
            "material": mat_key,
            "density_g_cm3": rho,
            "volume_mm3": mp["volume_mm3"],
            "mass_g": mp["mass_g"],
            "com_mm": mp["com_mm"],
            "inertia_g_mm2": mp["inertia_g_mm2"],
        }

    if total_mass > 1e-12:
        total_com_m = weighted_com / total_mass
    else:
        total_com_m = np.zeros(3, dtype=np.float64)

    # Parallel-axis theorem to assemble total inertia tensor about total CoM
    I_tot_g_m2 = np.zeros((3, 3), dtype=np.float64)
    for mp in raw_items:
        d = mp["_com_m"] - total_com_m
        I_tot_g_m2 += mp["_I_g_m2"] + mp["_mass_g"] * (float(np.dot(d, d)) * np.eye(3) - np.outer(d, d))
    I_tot_g_mm2 = I_tot_g_m2 * 1e6

    # Static tip-over stability along gravity axis (default -Z => ground is z_min)
    stability: dict[str, Any] = {"supported": False, "margin_mm": None}
    if all_verts:
        V = np.vstack(all_verts)
        g_vec = np.asarray(gravity_axis, dtype=np.float64).reshape(3)
        gn = float(np.linalg.norm(g_vec))
        g_dir = g_vec / gn if gn > 1e-12 else np.array([0.0, 0.0, -1.0])
        up = -g_dir
        # Build orthonormal horizontal basis (ex, ey) perpendicular to `up`
        h = np.array([1.0, 0.0, 0.0]) if abs(float(up[0])) < 0.9 else np.array([0.0, 1.0, 0.0])
        ex = np.cross(h, up)
        ex /= max(float(np.linalg.norm(ex)), 1e-12)
        ey = np.cross(up, ex)
        heights = V @ up
        z_min = float(heights.min())
        band_m = max(1e-4, float(support_band_mm) / 1000.0)
        contact = V[heights <= z_min + band_m]
        pts_2d = np.column_stack([contact @ ex, contact @ ey])
        com_2d = np.array([float(total_com_m @ ex), float(total_com_m @ ey)], dtype=np.float64)
        stability = _point_in_convex_hull_margin(com_2d, pts_2d)
        stability["com_height_mm"] = round(float((total_com_m @ up - z_min) * 1000.0), 4)
        if stability.get("margin_mm") is not None and stability["com_height_mm"] > 1e-6:
            tilt_deg = math.degrees(math.atan2(float(stability["margin_mm"]),
                                               float(stability["com_height_mm"])))
            stability["tip_angle_deg"] = round(tilt_deg, 2)

    return {
        "schema": "atta.assembly.mass/v1",
        "total_mass_g": round(float(total_mass), 4),
        "total_volume_mm3": round(float(total_vol), 4),
        "com_mm": [round(float(x * 1000.0), 4) for x in total_com_m],
        "inertia_g_mm2": [[round(float(val), 4) for val in row] for row in I_tot_g_mm2],
        "stability": stability,
        "parts": per_part,
    }


# ------------------------------------------------------------------ kinematic motion sweep

def _solid(mesh):
    """Build and validate a double-precision native solid once per input mesh."""
    import manifold3d as mf

    raw = mf.Mesh64(vert_properties=np.ascontiguousarray(mesh.verts, dtype=np.float64),
                    tri_verts=np.ascontiguousarray(mesh.faces, dtype=np.uint64))
    raw.merge()
    solid = mf.Manifold(raw)
    if solid.status() != mf.Error.NoError or solid.is_empty():
        raise ValueError("mesh is not a closed manifold")
    return solid


def _volume(a, b):
    import manifold3d as mf

    overlap = a ^ b
    volume = abs(float(overlap.volume())) * 1e9
    if overlap.status() != mf.Error.NoError or not math.isfinite(volume):
        raise ValueError("invalid manifold intersection")
    return volume


def _gap(a, b, bound):
    # min_gap clamps to the specified radius. A pair of actual vertices
    # provides an upper bound independent of the contact configuration.
    limit = bound + max(1e-8, bound * 1e-6)
    gap = float(a.min_gap(b, limit))
    if not 0 <= gap < limit:
        raise ValueError("manifold distance failed to resolve")
    return gap


def _world_mesh(part):
    return Mesh(part.mesh.verts @ part.pose.R.T + part.pose.t, part.mesh.faces,
                dict(part.mesh.meta))


class _MotionSolids:
    """Local solids survive all frames. Unchanged world transforms are reused."""

    def __init__(self):
        self.local = {}
        self.world = {}

    def get(self, part):
        pid = part.id
        if pid not in self.local:
            self.local[pid] = _solid(part.mesh)
        M = part.pose.matrix()[:3]
        if pid not in self.world or not np.array_equal(self.world[pid][0], M):
            self.world[pid] = M, self.local[pid].transform(M)
        return self.world[pid][1]

    def check(self, placed, meshes, allow, collision, clearance, threshold):
        from . import assembly as asm

        col = (asm.collision_report(meshes, allow=allow, _handles=lambda pid: self.get(placed[pid]))
               if collision else {"has_collision": False, "collisions": [], "complete": True, "unresolved": []})
        minimum = None
        if clearance:
            boxes = {pid: asm._bbox_of(mesh) for pid, mesh in meshes.items()}
            for a, b in asm.broadphase(boxes, margin_mm=threshold):
                if asm._bbox_gap_mm(boxes[a], boxes[b]) > threshold + 1e-6:
                    continue
                try:
                    bound = math.dist(meshes[a].verts[0], meshes[b].verts[0])
                    gap = _gap(self.get(placed[a]), self.get(placed[b]), bound) * 1000
                    minimum = gap if minimum is None else min(minimum, gap)
                except Exception as exc:
                    col["complete"] = False
                    col["unresolved"].append({"a": a, "b": b, "error": str(exc)})
        return col, minimum


def _tangent_step(parts, mates, *, parameter=None):
    """First-order continuation, solving Jx dx = -Jq dq at the previous pose."""
    from . import assembly as asm

    equations = mates
    if parameter is not None:
        i, field, previous, value = parameter
        if previous == value:
            return parts
        equations = list(mates)
        equations[i] = dict(mates[i], **{field: previous})
    sys = asm._MateSystem(parts, equations)
    if not sys.free or not mates:
        return parts
    if parameter is None:
        # A prescribed part was already moved. The change of its incident
        # equations is Jq dq to first order, including translation about a pivot.
        rhs, J, _ = sys.evaluate(weighted=True)
    else:
        _, J, spans = sys.evaluate(weighted=True, report=True)
        rhs = np.zeros(J.shape[0])
        lo, hi = spans[i]["span"]
        grad = _parameter_column(parts, equations[i], field, sys.L)
        if grad is None or len(grad) != hi - lo:
            return parts
        rhs[lo:hi] = grad * (value - previous)
    if np.any(rhs):
        t, R = sys.t[sys.free], sys.R[sys.free]
        dx = np.linalg.lstsq(J.toarray(), -rhs, rcond=1e-10)[0]
        if (parameter is not None and field in ("angle_deg", "value_deg")
                and equations[i]["type"] == "hinge" and 3 < abs(value - previous) < 150
                and any(len(edges) > 1 for edges, _ in sys.blocks())):
            # A finite hinge step traces a curved path in a closed linkage.
            # Integrate the tangent in the starting exponential chart (RK4).
            # On that path the log relative to the old target is exactly
            # delta-angle times Z, so the right-hand side stays constant.
            def tangent(x):
                sys.perturb(sys.free, t, R, x)
                chart = [asm.right_jacobian(w) for w in x.reshape(-1, 6)[:, 3:]]
                _, jac, _ = sys.evaluate(weighted=True, chart=chart)
                return np.linalg.lstsq(jac.toarray(), -rhs, rcond=1e-10)[0]

            k2 = tangent(dx * .5)
            k3 = tangent(k2 * .5)
            dx = (dx + 2*k2 + 2*k3 + tangent(k3)) / 6.
        sys.perturb(sys.free, t, R, dx)
        return list(sys.placed().values())
    return parts


def _parameter_column(parts, mate, field, scale):
    """Differentiate just the affected port equation, in public mm or degrees."""
    from . import assembly as asm

    value = float(mate.get(field, 0.))
    h = max(1e-5, abs(value) * 1e-6)
    def sample(x):
        m = dict(mate, **{field: x})
        return asm._MateSystem(parts, [m], scale).evaluate(weighted=True, jacobian=False)[0]

    plus, minus = sample(value + h), sample(value - h)
    if plus.shape != minus.shape:
        return None
    return (plus - minus) / (2. * h)


def sweep_motion(
    spec: Mapping[str, Any],
    driver: Mapping[str, Any],
    *,
    quality: str = "draft",
    check_collision: bool = True,
    check_clearance: bool = True,
    clearance_threshold_mm: float = 5.0,
    max_nfev: int = 200,
    tol_mm: float = 0.02,
    root=None,
) -> dict:
    """Warm-started closed-loop SE(3) kinematic motion sweep + dynamic clash check.

    ``driver`` forms:
    * Mate parameter driver:
      ``{"mate_id": "crank_angle", "field": "value_deg", "values": [0, 30, 60, ...]}``
      or ``{"mate_id": "slide", "field": "offset_mm", "start": 0, "stop": 50, "steps": 11}``.
    * Part-pose actuator driver (locks one part along a prescribed motion while
      solving all downstream coupled parts through closed-loop mates):
      ``{"part": "crank", "kind": "rotate", "axis": [0, 0, 1], "pivot_mm": [0, 0, 0], "values": [...]}``
      or ``{"part": "piston", "kind": "translate", "axis": [1, 0, 0], "values": [...]}``.
    """
    from . import assembly as asm_mod

    t0 = time.perf_counter()
    if "values" in driver and driver["values"] is not None:
        values = [float(v) for v in driver["values"]]
    elif "start" in driver and "stop" in driver:
        steps = max(2, int(driver.get("steps", 11)))
        values = [float(v) for v in np.linspace(float(driver["start"]), float(driver["stop"]), steps)]
    else:
        raise AttaError("bad_driver", "sweep_motion driver needs 'values' or 'start'/'stop'",
                        path="driver", fix='pass {"mate_id": "...", "field": "value_deg", "values": [0, 45, 90]}')

    # Build base meshes once (zero repeated mesh builds during motion sweep!)
    base_built = asm_mod.build(spec, quality=quality, root=root, solve=True,
                               max_nfev=max_nfev, tol_mm=tol_mm)
    base_parts: dict[str, asm_mod.Part] = base_built["parts"]
    base_mates = base_built["_mates"]
    allow = {tuple(pair) for pair in base_built["assembly"]["allow_interference"]}
    solids = _MotionSolids()
    complete = True
    previous_value = None

    is_mate_driver = "mate_id" in driver
    mate_id = str(driver.get("mate_id") or "")
    mate_field = str(driver.get("field") or "value_deg")
    part_id = str(driver.get("part") or "")
    part_kind = str(driver.get("kind") or "rotate").strip().lower()
    part_axis = np.asarray(driver.get("axis") or (0.0, 0.0, 1.0), dtype=np.float64).reshape(3)
    part_axis = part_axis / max(float(np.linalg.norm(part_axis)), 1e-12)
    pivot_m = np.asarray(driver.get("pivot_mm") or (0.0, 0.0, 0.0), dtype=np.float64).reshape(3) / 1000.0

    # Continuation state: previous frame's solved poses seed the next frame!
    prev_poses = {pid: asm_mod.Pose(p.pose.t.copy(), p.pose.R.copy()) for pid, p in base_parts.items()}
    orig_part_pose = (asm_mod.Pose(base_parts[part_id].pose.t.copy(), base_parts[part_id].pose.R.copy())
                      if (not is_mate_driver and part_id in base_parts) else None)

    frames = []
    collision_frames = []
    min_clearance_global = None
    closest_frame = None
    max_residual = 0.0
    env_min = np.full(3, np.inf)
    env_max = np.full(3, -np.inf)

    for step_i, val in enumerate(values):
        step_mates = [dict(m) for m in base_mates]
        step_parts: list[asm_mod.Part] = []
        for pid, p in base_parts.items():
            pose_seed = asm_mod.Pose(prev_poses[pid].t.copy(), prev_poses[pid].R.copy())
            is_fixed = bool(p.fixed)
            if not is_mate_driver and pid == part_id and orig_part_pose is not None:
                is_fixed = True
                if part_kind == "rotate":
                    R_inc = asm_mod.rotvec_matrix(part_axis * math.radians(val))
                    t_new = pivot_m + R_inc @ (orig_part_pose.t - pivot_m)
                    R_new = R_inc @ orig_part_pose.R
                    pose_seed = asm_mod.Pose(t_new, R_new)
                else:
                    t_new = orig_part_pose.t + part_axis * (val / 1000.0)
                    pose_seed = asm_mod.Pose(t_new, orig_part_pose.R.copy())
            step_parts.append(asm_mod.Part(
                p.id, p.mesh, p.local_bbox, p.ports, pose_seed,
                is_fixed, p.spec, p.material, p.quality,
            ))

        parameter = None
        if is_mate_driver:
            index = next((i for i, m in enumerate(step_mates) if str(m.get("id")) == mate_id), None)
            if index is None:
                raise AttaError("unknown_mate", "driver mate_id %r not found" % mate_id,
                                path="driver.mate_id", fix="use an existing mate id")
            if previous_value is None:
                previous_value = step_mates[index].get(mate_field)
            if previous_value is not None:
                parameter = (index, mate_field, float(previous_value), val)
            step_mates[index][mate_field] = val

        step_parts = _tangent_step(step_parts, step_mates, parameter=parameter)
        solved = asm_mod.solve_poses(step_parts, step_mates, max_nfev=max_nfev, tol_mm=tol_mm,
                                     _allow_conflict_analysis=False, _continuation=parameter is not None or step_i > 0)
        placed = solved["parts"]
        # Update continuation seed when solve converged cleanly
        if solved["worst_residual_mm"] <= max(tol_mm * 10.0, 1.0):
            previous_value = val
            prev_poses = {pid: asm_mod.Pose(p.pose.t.copy(), p.pose.R.copy()) for pid, p in placed.items()}

        max_residual = max(max_residual, float(solved["worst_residual_mm"]))
        world_meshes: dict[str, Mesh] = {}
        frame_poses: dict[str, dict] = {}
        for pid, part in placed.items():
            wm = _world_mesh(part)
            world_meshes[pid] = wm
            if len(wm.verts):
                env_min = np.minimum(env_min, wm.verts.min(axis=0))
                env_max = np.maximum(env_max, wm.verts.max(axis=0))
            frame_poses[pid] = {
                "translate_mm": [round(float(x * 1000.0), 4) for x in part.pose.t],
                "rotate_deg": asm_mod._euler_deg(part.pose.R),
            }

        col, c_min = solids.check(placed, world_meshes, allow, check_collision,
                                  check_clearance, clearance_threshold_mm)
        complete &= col["complete"]
        if col.get("has_collision"):
            collision_frames.append({"step": step_i, "value": val, "collisions": col["collisions"]})
        if c_min is not None and (min_clearance_global is None or float(c_min) < min_clearance_global):
            min_clearance_global = float(c_min)
            closest_frame = {"step": step_i, "value": val, "min_mm": round(float(c_min), 4)}

        frames.append({
            "step": step_i,
            "value": val,
            "status": solved["status"],
            "nfev": solved["solver"]["nfev"],
            "complete": col["complete"],
            "unresolved": col["unresolved"],
            "worst_residual_mm": solved["worst_residual_mm"],
            "has_collision": bool(col.get("has_collision")),
            "min_clearance_mm": c_min,
            "poses": frame_poses,
        })

    envelope = None
    if np.all(np.isfinite(env_min)) and np.all(np.isfinite(env_max)):
        envelope = {
            "min_mm": [round(float(x * 1000.0), 3) for x in env_min],
            "max_mm": [round(float(x * 1000.0), 3) for x in env_max],
            "size_mm": [round(float(x * 1000.0), 3) for x in (env_max - env_min)],
        }

    return {
        "schema": "atta.assembly.motion/v1",
        "ok": (complete and len(collision_frames) == 0 and max_residual <= max(tol_mm * 5.0, 0.1)),
        "complete": complete,
        "steps": len(frames),
        "max_residual_mm": round(float(max_residual), 6),
        "has_dynamic_collision": len(collision_frames) > 0,
        "collision_frames": collision_frames,
        "min_swept_clearance_mm": round(min_clearance_global, 4) if min_clearance_global is not None else None,
        "closest_frame": closest_frame,
        "swept_envelope_mm": envelope,
        "frames": frames,
        "ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


# ------------------------------------------------------------------ tolerance stack-up

class _ToleranceTrials:
    """Nominal geometry and factorization shared by all trials in one process."""

    def __init__(self, spec, tolerances, measurement, quality, root):
        from . import assembly as asm_mod

        cache = {}
        nominal_build = asm_mod.build(spec, quality=quality, root=root, cache=cache)
        nominal_parts = nominal_build["parts"]
        base_mates = nominal_build["_mates"]
        indices = {str(m.get("id")): i for i, m in enumerate(base_mates)}
        self.solids = _MotionSolids()

        self.spec, self.quality, self.root = spec, quality, root
        self.measurement, self.cache = measurement, cache
        self.nominal_parts, self.base_mates = nominal_parts, base_mates
        self.nominal = self.measure(nominal_parts)
        active = []
        for idx, item in enumerate(tolerances):
            tol = abs(float(item.get("tol_mm", item.get("tol", 0.))))
            if tol <= 1e-12:
                continue
            mid = item.get("mate_id")
            mi = indices.get(str(mid)) if mid is not None else None
            if mid is not None and mi is None:
                raise AttaError("unknown_mate", f"unknown tolerance mate {mid!r}", path="tolerances",
                                fix="use an existing mate id")
            active.append((str(item.get("id") or f"tol_{idx}"), item, tol, mi))

        # Multiple right-hand sides, one factorization: dx/dp = -Jx^+ Jp.
        # Limits or a parameter changing the row count need a pose-only re-solve.
        system = asm_mod._MateSystem(nominal_parts.values(), base_mates)
        free = system.free
        nominal_t, nominal_R = system.t[free], system.R[free]
        _, J, spans = system.evaluate(weighted=True, report=True)
        rhs = np.zeros((J.shape[0], len(active)))
        implicit = set()
        for j, (_, item, _, mi) in enumerate(active):
            if mi is None:
                continue
            mate = base_mates[mi]
            field = str(item.get("field") or "offset_mm")
            lo, hi = spans[mi]["span"]
            grad = _parameter_column(system.parts, mate, field, system.L)
            if grad is not None and len(grad) == hi - lo:
                rhs[lo:hi, j] = -grad
                implicit.add(j)
        slopes = (np.linalg.lstsq(J.toarray(), rhs, rcond=1e-10)[0] if implicit
                  else np.zeros((J.shape[1], len(active))))

        self.active, self.implicit, self.slopes = active, implicit, slopes
        self.system, self.nominal_t, self.nominal_R = system, nominal_t, nominal_R

    def __getstate__(self):
        # Native solid handles are process-local. Recreate them lazily.
        return dict(vars(self), solids=_MotionSolids())

    @staticmethod
    def _apply_delta(base_spec: Mapping, item: Mapping, delta: float) -> dict:
        doc = copy.deepcopy(dict(base_spec))
        model = doc.setdefault("model", {})
        if "mate_id" in item:
            mid = str(item["mate_id"])
            fld = str(item.get("field") or "offset_mm")
            for m in model.get("mates") or []:
                if str(m.get("id")) == mid:
                    m[fld] = float(m.get(fld, 0.0)) + float(delta)
                    break
        elif "part" in item and "param" in item:
            pid = str(item["part"])
            pname = str(item["param"])
            for p in model.get("parts") or []:
                if str(p.get("id")) == pid:
                    if isinstance(p.get("graph"), Mapping) and "params" not in p:
                        p["graph"].setdefault("params", {})
                        p["graph"]["params"][pname] = float(p["graph"]["params"].get(pname, 0.0)) + float(delta)
                    else:
                        p.setdefault("params", {})
                        p["params"][pname] = float(p["params"].get(pname, 0.0)) + float(delta)
                    break
        return doc

    def measure(self, parts):
        from . import assembly as asm_mod

        measurement = self.measurement
        kind = str(measurement.get("kind") or "port_distance").strip().lower()
        ax = measurement.get("axis")
        if kind == "port_distance":
            pa, pb = parts[str(measurement["a"])], parts[str(measurement["b"])]
            fa = asm_mod._frame_for(pa, str(measurement.get("port_a") or "center"))
            fb = asm_mod._frame_for(pb, str(measurement.get("port_b") or "center"))
            d = (fb.origin - fa.origin) * 1000.
            if isinstance(ax, str) and ax.lower() in ("x", "y", "z"):
                return float(d["xyz".index(ax.lower())])
            if isinstance(ax, (list, tuple)) and len(ax) == 3:
                u = np.asarray(ax, dtype=float)
                return float(d @ u) / max(math.hypot(*u), 1e-12)
            return math.hypot(*d)
        if kind == "bbox":
            k = "xyz".index(str(ax or "z").lower())
            coords = [p.mesh.verts @ p.pose.R[k] + p.pose.t[k] for p in parts.values()]
            return float(max(map(np.max, coords)) - min(map(np.min, coords))) * 1000.
        if kind == "clearance":
            a, b = parts[str(measurement["a"])], parts[str(measurement["b"])]
            try:
                unchanged = (a.mesh is self.nominal_parts[a.id].mesh and
                             b.mesh is self.nominal_parts[b.id].mesh)
                handles = self.solids if unchanged else _MotionSolids()
                bound = math.dist(a.pose.point(a.mesh.verts[0]), b.pose.point(b.mesh.verts[0]))
                return 1000. * _gap(handles.get(a), handles.get(b), bound)
            except (ImportError, RuntimeError, ValueError):
                return float(probe.clearance(_world_mesh(a), _world_mesh(b), max_samples=400)["min_mm"])
        raise AttaError("bad_measurement", "unknown measurement kind %r" % kind,
                        path="measurement.kind", fix="use port_distance, clearance, or bbox")

    def predicted(self, delta):
        self.system.perturb(self.system.free, self.nominal_t, self.nominal_R, self.slopes @ delta)
        return self.system.placed()

    def __call__(self, delta):
        from . import assembly as asm_mod

        active = self.active
        # A geometry change can move ports or change attachment transforms.
        # Only that case requires a rebuild. Unchanged part meshes stay cached.
        if any(mi is None and d != 0 for d, (_, _, _, mi) in zip(delta, active)):
            doc = self.spec
            for d, (_, item, _, _) in zip(delta, active):
                if d:
                    doc = self._apply_delta(doc, item, d)
            built = asm_mod.build(doc, quality=self.quality, root=self.root, cache=self.cache)
            return self.measure(built["parts"])
        mates = [dict(m) for m in self.base_mates]
        for d, (_, item, _, mi) in zip(delta, active):
            if d and mi is not None:
                key = str(item.get("field") or "offset_mm")
                mates[mi][key] = float(mates[mi].get(key, 0.)) + d
        seed = self.predicted(delta)
        solved = asm_mod.solve_poses(list(seed.values()), mates, _diagnostics=False,
                                     _allow_conflict_analysis=False, _multi_start=False)
        return self.measure(solved["parts"])


def tolerance_stack(
    spec: Mapping[str, Any],
    tolerances: list[Mapping[str, Any]],
    measurement: Mapping[str, Any],
    *,
    monte_carlo: int = 0,
    seed: int = 42,
    quality: str = "draft",
    root=None,
    workers: int | None = None,
) -> dict:
    """Worst-Case + RSS (3-sigma) + optional Monte-Carlo tolerance stack-up.

    Set workers (or ATTA_WORKERS) for one independent SeedSequence per
    trial. Omitting both preserves the original single-stream serial samples.

    Each tolerance row:
    * Mate tolerance: ``{"id": "t1", "mate_id": "m1", "field": "offset_mm", "tol_mm": 0.2}``
    * Part param tolerance: ``{"id": "t2", "part": "shaft", "param": "radius", "tol_mm": 0.05}``

    ``measurement``:
    * Port distance: ``{"kind": "port_distance", "a": "p1", "port_a": "face_z+", "b": "p2", "port_b": "face_z-", "axis": "z"}``
    * Part clearance: ``{"kind": "clearance", "a": "p1", "b": "p2"}``
    * Bounding box extent: ``{"kind": "bbox", "axis": "z"}``
    """
    t0 = time.perf_counter()
    trials = _ToleranceTrials(spec, tolerances, measurement, quality, root)
    nominal, active = trials.nominal, trials.active
    sens_rows = []
    wc_half = rss_sq = 0.
    for j, (tid, item, tol, mi) in enumerate(active):
        # Use unrounded measurements. The differential step is independent
        # of the specified manufacturing spread.
        h = 1e-4 if mi is not None else 1e-3
        delta = np.zeros(len(active))
        delta[j] = h
        if j in trials.implicit:
            vp, vm = trials.measure(trials.predicted(delta)), trials.measure(trials.predicted(-delta))
        else:
            vp, vm = trials(delta), trials(-delta)
        slope = (vp - vm) / (2. * h)
        contrib = abs(slope) * tol
        wc_half += contrib
        rss_sq += contrib * contrib
        sens_rows.append({
            "id": tid,
            "tol_mm": round(tol, 6),
            "sensitivity": round(float(slope), 6),
            "contribution_mm": round(float(contrib), 6),
            "variance_share_pct": 0.0,
        })

    rss_half = math.sqrt(rss_sq)
    for row in sens_rows:
        c = float(row["contribution_mm"])
        row["variance_share_pct"] = round(100.0 * (c * c) / rss_sq, 2) if rss_sq > 1e-18 else 0.0
    sens_rows.sort(key=lambda r: r["contribution_mm"], reverse=True)

    # Normal interference probability (when gap < min_limit, default 0.0 mm)
    min_limit = float(measurement.get("min_limit_mm", 0.0))
    sigma = rss_half / 3.0
    if sigma > 1e-12:
        z_score = (nominal - min_limit) / sigma
        # P(X < min_limit) = 0.5 * erfc(z / sqrt(2))
        fail_prob = 0.5 * math.erfc(z_score / math.sqrt(2.0))
    else:
        fail_prob = 0.0 if nominal >= min_limit else 1.0

    mc_report = None
    if int(monte_carlo) > 0:
        count = int(monte_carlo)
        trial_sigma = np.array([row[2] / 3. for row in active])
        if workers is None and "ATTA_WORKERS" not in os.environ:
            rng = np.random.default_rng(int(seed))
            samples = [trials(rng.normal(size=len(active)) * trial_sigma) for _ in range(count)]
        else:
            from .solve import _ProcessBatches

            seeds = np.random.SeedSequence(int(seed)).spawn(count)
            deltas = [np.random.default_rng(child).normal(size=len(active)) * trial_sigma
                      for child in seeds]
            with _ProcessBatches(trials, workers) as pool:
                samples = list(pool.map(deltas))
        arr = np.asarray(samples, dtype=np.float64)
        mc_report = {
            "n": len(samples),
            "mean_mm": round(float(arr.mean()), 5),
            "std_mm": round(float(arr.std()), 5),
            "min_mm": round(float(arr.min()), 5),
            "max_mm": round(float(arr.max()), 5),
            "below_limit_pct": round(100.0 * float(np.mean(arr < min_limit)), 2),
        }

    return {
        "schema": "atta.assembly.tolerance_stack/v1",
        "nominal_mm": round(float(nominal), 5),
        "worst_case": {
            "half_band_mm": round(float(wc_half), 5),
            "min_mm": round(float(nominal - wc_half), 5),
            "max_mm": round(float(nominal + wc_half), 5),
        },
        "rss_3sigma": {
            "half_band_mm": round(float(rss_half), 5),
            "sigma_mm": round(float(sigma), 5),
            "min_mm": round(float(nominal - rss_half), 5),
            "max_mm": round(float(nominal + rss_half), 5),
        },
        "min_limit_mm": min_limit,
        "below_limit_prob_pct": round(100.0 * fail_prob, 3),
        "contributors": sens_rows,
        "monte_carlo": mc_report,
        "ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


# ------------------------------------------------------------------ perceptual seating & repair

def seat_contact(
    mesh_fixed: Mesh,
    mesh_moving: Mesh,
    axis: tuple[float, float, float] = (0.0, 0.0, -1.0),
    *,
    target_gap_mm: float = 0.0,
    max_travel_mm: float = 200.0,
    tol_mm: float = 0.02,
) -> dict:
    """Seat a translating mesh by conservative advancement on two cached solids."""
    u = np.array(axis, dtype=float).reshape(3)
    norm = math.hypot(*u)
    if not math.isfinite(norm) or norm < 1e-12:
        raise AttaError("bad_axis", "seat axis must be nonzero", path="axis",
                        fix="use a finite direction vector")
    u /= norm
    target_m = float(target_gap_mm) / 1000.
    max_m = max(0., float(max_travel_mm) / 1000.)
    tol_m = max(1e-10, float(tol_mm) / 1000.)

    def failure(reason, complete=True):
        return {"ok": False, "complete": complete, "shift_mm": 0., "reason": reason}

    # Intersect the swept AABB slabs with the permitted travel. This also
    # brackets contacts with sheets thinner than the old uniform step.
    enter, leave = -max_m, max_m
    lower = mesh_fixed.verts.min(axis=0) - mesh_moving.verts.max(axis=0)
    upper = mesh_fixed.verts.max(axis=0) - mesh_moving.verts.min(axis=0)
    for a, b, speed in zip(lower, upper, u):
        if abs(speed) < 1e-14:
            if a > 0 or b < 0:
                return failure("no_contact_within_max_travel")
        else:
            x, y = a / speed, b / speed
            enter, leave = max(enter, min(x, y)), min(leave, max(x, y))
    if enter > leave or leave < 0.:
        return failure("no_contact_within_max_travel")

    try:
        a, b = _solid(mesh_fixed), _solid(mesh_moving)
        def shifted(d):
            return b.translate(tuple(u * d))

        def hit(d):
            return _volume(a, shifted(d)) > 1e-3

        def gap(d):
            bound = math.dist(mesh_fixed.verts[0], mesh_moving.verts[0] + u * d)
            return _gap(a, shifted(d), bound)

        if enter < 0 and hit(0.):
            lo, hi = enter, 0.
            if hit(lo):
                return failure("could_not_separate_within_max_travel")
        else:
            lo = max(enter, 0.)
            hi = lo
            # Translation by the measured gap cannot cross first contact.
            # min_gap uses the native BVH and does not reconstruct the mesh.
            for _ in range(128):
                distance = gap(lo)
                if distance <= tol_m * .25:
                    hi = lo
                    break
                if lo + distance > leave + 1e-12:
                    return failure("no_contact_within_max_travel")
                hi = min(leave, lo + distance)
                if hit(hi):
                    break
                lo = hi
            else:
                return failure("contact_search_did_not_converge", False)

        while hi - lo > tol_m:
            mid = (lo + hi) * .5
            if hit(mid):
                hi = mid
            else:
                lo = mid

        final = lo - target_m
        if abs(final) > max_m + 1e-12:
            return failure("target_gap_exceeds_max_travel")
        intersects = hit(final)
        final_gap = gap(final)
    except Exception as exc:  # backend failure cannot certify contact
        return failure("manifold: %s" % exc, False)

    movement = u * final
    return {"ok": not intersects, "complete": True, "intersects": intersects,
            "shift_mm": round(float(final * 1000.), 4),
            "translate_mm": np.round(movement * 1000., 4).tolist(),
            "final_gap_mm": round(final_gap * 1000., 4),
            "mesh": Mesh(mesh_moving.verts + movement, mesh_moving.faces.copy(), dict(mesh_moving.meta))}


def resolve_collisions(
    built: Mapping[str, Any],
    *,
    target_clearance_mm: float = 0.2,
    max_iters: int = 8,
) -> dict:
    """Move along feasible separation directions and reproject nonlinear mates."""
    from . import assembly as asm
    from ._constraint_graph import rank_svd
    from ._mate_math import skew

    t0 = time.perf_counter()
    original = built["parts"]
    mates = built.get("_mates", [])
    report = built.get("assembly", {})
    allow = {tuple(sorted(p)) for p in report.get("allow_interference", [])}
    parts = dict(original)
    meshes = {pid: _world_mesh(p) for pid, p in parts.items()}
    col = asm.collision_report(meshes, allow=allow)
    complete = col["complete"]
    if report.get("mates") and not mates:
        complete = False  # no equations to certify a projected move

    def volume(check):
        return sum(float(c["volume_mm3"] or 0.) for c in check["collisions"])

    initial_volume = current_volume = volume(col)
    initial_r, _ = asm.mate_residuals(mates, parts, weighted=False)
    gap = max(0., target_clearance_mm / 1000.)
    iters = 0

    def directions(sys, row, null, scale):
        """Project relative separation gradients. Try both signs of each
        axis, since the shallowest penetration may be fully constrained.
        """
        a, b = row["a"], row["b"]
        va, vb = meshes[a].verts, meshes[b].verts
        lo_a, hi_a = va.min(axis=0), va.max(axis=0)
        lo_b, hi_b = vb.min(axis=0), vb.max(axis=0)
        contact = .5 * (np.maximum(lo_a, lo_b) + np.minimum(hi_a, hi_b))
        candidates = []
        for use_contact in (False, True):
            G = np.zeros((3, len(scale)))
            for pid, sign in ((a, -1.), (b, 1.)):
                idx = sys.index[pid]
                if idx in sys.fixed:
                    continue
                k = sys.free.index(idx) * 6
                p = parts[pid]
                local = (p.pose.R.T @ (contact - p.pose.t) if use_contact
                         else p.mesh.verts.mean(axis=0))
                G[:, k:k+3] = sign * np.eye(3)
                G[:, k+3:k+6] = -sign * p.pose.R @ skew(local)
            for axis, grad in enumerate(G / scale):
                projected = null.T @ (null @ grad)
                gain = float(grad @ projected)
                if gain <= 1e-12:
                    continue
                for travel in (hi_a[axis] - lo_b[axis] + gap, lo_a[axis] - hi_b[axis] - gap):
                    dx = projected * (travel / gain)
                    candidates.append((math.hypot(*dx), dx / scale))
        return sorted(candidates, key=lambda pair: pair[0])

    def polish(sys, scale):
        # Re-linearize after finite rotations. Never accept a step that
        # worsens a previously satisfied row, including unilateral limits.
        for _ in range(6):
            r, J, _ = sys.evaluate()
            if np.all(abs(r) <= np.maximum(1e-10, abs(initial_r) + 1e-12)):
                return True
            correction = np.linalg.lstsq(J.toarray() / scale, -r, rcond=1e-10)[0] / scale
            sys.perturb(sys.free, sys.t[sys.free], sys.R[sys.free], correction)
        return False

    while complete and col["has_collision"] and iters < int(max_iters):
        sys = asm._MateSystem(parts.values(), mates)
        if not sys.free:
            break
        _, J, _ = sys.evaluate()
        scale = np.tile([1., 1., 1., sys.L, sys.L, sys.L], len(sys.free))
        # Rotations are scaled by a characteristic length before projection.
        _, _, null, _ = rank_svd(J.multiply(1. / scale))
        if not len(null):
            break
        iters += 1
        base_t, base_R = sys.t[sys.free], sys.R[sys.free]
        moved = False
        for row in col["collisions"]:
            for _, dx in directions(sys, row, null, scale):
                sys.perturb(sys.free, base_t, base_R, dx)
                if not polish(sys, scale):
                    continue
                trial = sys.placed()
                world = {pid: _world_mesh(p) for pid, p in trial.items()}
                check = asm.collision_report(world, allow=allow)
                if not check["complete"] or volume(check) >= current_volume:
                    continue
                current_volume = volume(check)
                parts, meshes, col = trial, world, check
                moved = True
                break
            if moved:
                break
        if not moved:
            break

    adjustments, rotations = {}, {}
    for pid, part in parts.items():
        diff = 1000. * (part.pose.t - original[pid].pose.t)
        if math.hypot(*diff) > 1e-6:
            adjustments[pid] = np.round(diff, 6).tolist()
        if not np.allclose(part.pose.R, original[pid].pose.R, atol=1e-10, rtol=0.):
            rotations[pid] = asm._euler_deg(part.pose.R)
    final_r, _ = asm.mate_residuals(mates, parts, weighted=False)
    ok = complete and not col["has_collision"]
    return {
        "ok": ok, "complete": complete, "repaired": bool(ok and initial_volume > 0.),
        "iterations": iters,
        "initial_collision_mm3": round(initial_volume, 4),
        "final_collision_mm3": round(current_volume, 4),
        "max_mate_residual_mm": float(np.max(abs(final_r), initial=0.)) * 1000.,
        "adjustments_mm": adjustments, "rotations_deg": rotations,
        "parts": parts, "part_meshes": meshes,
        "ms": round((time.perf_counter() - t0) * 1000., 1),
    }
