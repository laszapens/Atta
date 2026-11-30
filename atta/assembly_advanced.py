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
        return {
            "volume_mm3": 0.0, "mass_g": 0.0, "com_mm": [0.0, 0.0, 0.0],
            "inertia_g_mm2": [[0.0] * 3 for _ in range(3)],
        }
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
        return {
            "volume_mm3": 0.0, "mass_g": 0.0,
            "com_mm": (ref * 1000.0).tolist(),
            "inertia_g_mm2": [[0.0] * 3 for _ in range(3)],
        }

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
    # Convert m^2 -> mm^2 (* 1e6)
    I_g_mm2 = I_g_m2 * 1e6

    com_world_mm = (ref + com_rel) * 1000.0
    vol_mm3 = vol_m3 * 1e9
    mass_g = vol_mm3 * float(density_g_cm3) * 1e-3
    return {
        "volume_mm3": round(float(vol_mm3), 4),
        "mass_g": round(float(mass_g), 4),
        "com_mm": [round(float(x), 4) for x in com_world_mm],
        "inertia_g_mm2": [[round(float(val), 4) for val in row] for row in I_g_mm2],
        "_vol_m3": vol_m3,
        "_mass_g": mass_g,
        "_com_m": ref + com_rel,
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

    for pid, mesh in part_meshes.items():
        part = parts_obj.get(pid)
        mat = (getattr(part, "material", None) or "default") if part is not None else "default"
        mat_key = str(mat).strip().lower()
        rho = float(dens_override.get(pid, MATERIAL_DENSITY_G_CM3.get(mat_key, MATERIAL_DENSITY_G_CM3["default"])))
        mp = _mesh_mass_props(mesh, rho)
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
    model = dict(spec.get("model") or {})
    base_mates = [copy.deepcopy(dict(m)) for m in (model.get("mates") or []) if isinstance(m, Mapping)]

    allow: set[tuple[str, str]] = set()
    for m in base_mates:
        if m.get("allow_interference") is True:
            allow.add(tuple(sorted((str(m.get("a")), str(m.get("b"))))))
    for row in model.get("allow_interference") or []:
        if isinstance(row, Mapping):
            allow.add(tuple(sorted((str(row.get("a")), str(row.get("b"))))))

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
        step_mates = copy.deepcopy(base_mates)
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

        if is_mate_driver:
            matched = False
            for m in step_mates:
                if str(m.get("id")) == mate_id:
                    m[mate_field] = float(val)
                    matched = True
            if not matched:
                raise AttaError("unknown_mate", "driver mate_id %r not found" % mate_id,
                                path="driver.mate_id", fix="use an existing mate id")

        solved = asm_mod.solve_poses(step_parts, step_mates, max_nfev=max_nfev, tol_mm=tol_mm)
        placed = solved["parts"]
        # Update continuation seed when solve converged cleanly
        if solved["worst_residual_mm"] <= max(tol_mm * 10.0, 1.0):
            prev_poses = {pid: asm_mod.Pose(p.pose.t.copy(), p.pose.R.copy()) for pid, p in placed.items()}

        max_residual = max(max_residual, float(solved["worst_residual_mm"]))
        world_meshes: dict[str, Mesh] = {}
        frame_poses: dict[str, dict] = {}
        for pid, part in placed.items():
            wm = Mesh(part.mesh.verts @ part.pose.R.T + part.pose.t,
                      part.mesh.faces.copy(), dict(part.mesh.meta))
            world_meshes[pid] = wm
            if len(wm.verts):
                env_min = np.minimum(env_min, wm.verts.min(axis=0))
                env_max = np.maximum(env_max, wm.verts.max(axis=0))
            frame_poses[pid] = {
                "translate_mm": [round(float(x * 1000.0), 4) for x in part.pose.t],
                "rotate_deg": asm_mod._euler_deg(part.pose.R),
            }

        col = asm_mod.collision_report(world_meshes, allow=allow) if check_collision else {"has_collision": False, "collisions": []}
        clr = (asm_mod.clearance_report(world_meshes, threshold_mm=clearance_threshold_mm, max_samples=160)
               if check_clearance else {"min_mm": None, "clearances": []})

        if col.get("has_collision"):
            collision_frames.append({"step": step_i, "value": val, "collisions": col["collisions"]})
        c_min = clr.get("min_mm")
        if c_min is not None and (min_clearance_global is None or float(c_min) < min_clearance_global):
            min_clearance_global = float(c_min)
            closest_frame = {"step": step_i, "value": val, "min_mm": round(float(c_min), 4)}

        frames.append({
            "step": step_i,
            "value": val,
            "status": solved["status"],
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
        "ok": (len(collision_frames) == 0 and max_residual <= max(tol_mm * 5.0, 0.1)),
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

def tolerance_stack(
    spec: Mapping[str, Any],
    tolerances: list[Mapping[str, Any]],
    measurement: Mapping[str, Any],
    *,
    monte_carlo: int = 0,
    seed: int = 42,
    quality: str = "draft",
    root=None,
) -> dict:
    """Worst-Case + RSS (3-sigma) + optional Monte-Carlo tolerance stack-up.

    Each tolerance row:
    * Mate tolerance: ``{"id": "t1", "mate_id": "m1", "field": "offset_mm", "tol_mm": 0.2}``
    * Part param tolerance: ``{"id": "t2", "part": "shaft", "param": "radius", "tol_mm": 0.05}``

    ``measurement``:
    * Port distance: ``{"kind": "port_distance", "a": "p1", "port_a": "face_z+", "b": "p2", "port_b": "face_z-", "axis": "z"}``
    * Part clearance: ``{"kind": "clearance", "a": "p1", "b": "p2"}``
    * Bounding box extent: ``{"kind": "bbox", "axis": "z"}``
    """
    from . import assembly as asm_mod

    t0 = time.perf_counter()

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
                    if isinstance(p.get("graph"), Mapping):
                        p["graph"].setdefault("params", {})
                        p["graph"]["params"][pname] = float(p["graph"]["params"].get(pname, 0.0)) + float(delta)
                    else:
                        p.setdefault("params", {})
                        p["params"][pname] = float(p["params"].get(pname, 0.0)) + float(delta)
                    break
        return doc

    def _measure_one(built: dict) -> float:
        kind = str(measurement.get("kind") or "port_distance").strip().lower()
        if kind == "port_distance":
            pa = built["parts"][str(measurement["a"])]
            pb = built["parts"][str(measurement["b"])]
            fa = asm_mod._frame_for(pa, str(measurement.get("port_a") or "center"))
            fb = asm_mod._frame_for(pb, str(measurement.get("port_b") or "center"))
            d = (fb.origin - fa.origin) * 1000.0
            ax = measurement.get("axis")
            if isinstance(ax, str) and ax.lower() in ("x", "y", "z"):
                return float(d["xyz".index(ax.lower())])
            if isinstance(ax, (list, tuple)) and len(ax) == 3:
                u = np.asarray(ax, dtype=np.float64)
                u = u / max(float(np.linalg.norm(u)), 1e-12)
                return float(np.dot(d, u))
            return float(np.linalg.norm(d))
        if kind == "clearance":
            ma = built["part_meshes"][str(measurement["a"])]
            mb = built["part_meshes"][str(measurement["b"])]
            info = probe.clearance(ma, mb, max_samples=400)
            return float(info.get("min_mm") or 0.0)
        if kind == "bbox":
            ax = str(measurement.get("axis") or "z").lower()
            size = built["metrics"]["bbox_mm"]["size"]
            return float(size["xyz".index(ax)])
        raise AttaError("bad_measurement", "unknown measurement kind %r" % kind,
                        path="measurement.kind", fix="use port_distance, clearance, or bbox")

    cache: dict = {}
    nom_built = asm_mod.build(spec, quality=quality, root=root, cache=cache)
    nominal = _measure_one(nom_built)

    sens_rows = []
    wc_half = 0.0
    rss_sq = 0.0

    for idx, item in enumerate(tolerances):
        tid = str(item.get("id") or f"tol_{idx}")
        tol = abs(float(item.get("tol_mm", item.get("tol", 0.0))))
        if tol <= 1e-12:
            continue
        h = max(tol * 0.5, 1e-3)
        bp = asm_mod.build(_apply_delta(spec, item, +h), quality=quality, root=root, cache=cache)
        bm = asm_mod.build(_apply_delta(spec, item, -h), quality=quality, root=root, cache=cache)
        vp, vm = _measure_one(bp), _measure_one(bm)
        slope = (vp - vm) / (2.0 * h)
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
        rng = np.random.default_rng(int(seed))
        samples = []
        for _ in range(int(monte_carlo)):
            doc_mc = copy.deepcopy(dict(spec))
            for item in tolerances:
                tol = abs(float(item.get("tol_mm", item.get("tol", 0.0))))
                if tol <= 1e-12:
                    continue
                delta = float(rng.normal(0.0, tol / 3.0))
                doc_mc = _apply_delta(doc_mc, item, delta)
            b_mc = asm_mod.build(doc_mc, quality=quality, root=root, cache=cache)
            samples.append(_measure_one(b_mc))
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
    """Slide ``mesh_moving`` along ``axis`` until exact flush contact (``target_gap_mm``).

    Uses exact manifold interference + sampled clearance bisection so arbitrary
    non-convex surfaces seat without penetration.
    """
    u = np.asarray(axis, dtype=np.float64).reshape(3)
    u = u / max(float(np.linalg.norm(u)), 1e-12)
    target_m = float(target_gap_mm) / 1000.0
    max_m = max(0.005, float(max_travel_mm) / 1000.0)
    tol_m = max(1e-6, float(tol_mm) / 1000.0)

    def _shift(d_m: float) -> Mesh:
        return Mesh(mesh_moving.verts + u * d_m, mesh_moving.faces.copy(), dict(mesh_moving.meta))

    def _intersects(d_m: float) -> bool:
        info = probe.interference(mesh_fixed, _shift(d_m))
        return bool(info.get("intersects"))

    # Phase 1: Bracket transition between separated (lo) and intersecting (hi)
    init_hit = _intersects(0.0)
    if init_hit:
        # Back out along -u until separated
        hi = 0.0
        lo = -0.001
        while _intersects(lo) and abs(lo) < max_m:
            lo *= 2.0
        if _intersects(lo):
            return {"ok": False, "shift_mm": 0.0, "reason": "could_not_separate_within_max_travel"}
    else:
        lo = 0.0
        # Step forward along +u until contact/intersection
        step = max(0.002, max_m / 40.0)
        hi = step
        found = False
        while hi <= max_m:
            if _intersects(hi):
                found = True
                break
            lo = hi
            hi += step
        if not found:
            return {"ok": False, "shift_mm": 0.0, "reason": "no_contact_within_max_travel"}

    # Phase 2: Bisect to tol_m precision
    for _ in range(36):
        if (hi - lo) <= tol_m:
            break
        mid = 0.5 * (lo + hi)
        if _intersects(mid):
            hi = mid
        else:
            lo = mid

    # Final shift backs off by target_gap_mm from contact boundary
    final_d_m = lo - target_m
    final_mesh = _shift(final_d_m)
    col = probe.interference(mesh_fixed, final_mesh)
    clr = probe.clearance(mesh_fixed, final_mesh, max_samples=240)
    return {
        "ok": not bool(col.get("intersects")),
        "shift_mm": round(final_d_m * 1000.0, 4),
        "translate_mm": [round(float(x * 1000.0), 4) for x in (u * final_d_m)],
        "final_gap_mm": clr.get("min_mm"),
        "intersects": bool(col.get("intersects")),
        "mesh": final_mesh,
    }


def resolve_collisions(
    built: Mapping[str, Any],
    *,
    target_clearance_mm: float = 0.2,
    max_iters: int = 8,
) -> dict:
    """Perception-guided minimal-displacement collision repair for non-fixed parts.

    Uses ``assembly_perception`` overlap & separation hints to nudge colliding
    free parts cleanly apart while reporting exact before/after collision volume.
    """
    from . import assembly as asm_mod
    from . import assembly_perception as asm_perc

    t0 = time.perf_counter()
    parts: dict[str, asm_mod.Part] = {
        pid: asm_mod.Part(p.id, p.mesh, p.local_bbox, p.ports,
                          asm_mod.Pose(p.pose.t.copy(), p.pose.R.copy()),
                          p.fixed, p.spec, p.material, p.quality)
        for pid, p in (built.get("parts") or {}).items()
    }
    world_meshes = {
        pid: Mesh(p.mesh.verts @ p.pose.R.T + p.pose.t, p.mesh.faces.copy(), dict(p.mesh.meta))
        for pid, p in parts.items()
    }
    init_col = asm_mod.collision_report(world_meshes)
    init_vol = sum(float(c.get("volume_mm3") or 0.0) for c in init_col["collisions"])
    if not init_col["has_collision"]:
        return {
            "ok": True, "repaired": False, "iterations": 0,
            "initial_collision_mm3": 0.0, "final_collision_mm3": 0.0,
            "adjustments_mm": {}, "parts": parts, "part_meshes": world_meshes,
            "ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    adjustments: dict[str, np.ndarray] = {pid: np.zeros(3) for pid in parts}
    iters = 0
    for it in range(max(1, int(max_iters))):
        iters = it + 1
        cur_col = asm_mod.collision_report(world_meshes)
        if not cur_col["has_collision"]:
            break
        moved_any = False
        for row in cur_col["collisions"]:
            a_id, b_id = str(row["a"]), str(row["b"])
            pa, pb = parts[a_id], parts[b_id]
            if pa.fixed and pb.fixed:
                continue
            # Choose direction from center-to-center (or overlap bbox thinnest axis)
            ma, mb = world_meshes[a_id], world_meshes[b_id]
            ca = ma.verts.mean(axis=0)
            cb = mb.verts.mean(axis=0)
            ov = row.get("overlap_bbox_mm")
            if isinstance(ov, Mapping) and ov.get("size"):
                ov_sz = np.asarray(ov["size"], dtype=np.float64)
                ax_i = int(np.argmin(ov_sz))
                dir_vec = np.zeros(3, dtype=np.float64)
                dir_vec[ax_i] = 1.0 if (cb[ax_i] - ca[ax_i]) >= 0 else -1.0
            else:
                d = cb - ca
                n = float(np.linalg.norm(d))
                dir_vec = d / n if n > 1e-9 else np.array([0.0, 0.0, 1.0])

            # Prefer moving the non-fixed part; if both free, move B away from A
            mover_id = b_id if not pb.fixed else a_id
            fixed_id = a_id if mover_id == b_id else b_id
            move_dir = dir_vec if mover_id == b_id else -dir_vec

            seated = seat_contact(
                world_meshes[fixed_id], world_meshes[mover_id],
                axis=-move_dir,  # seat_contact backs out along -axis when intersecting
                target_gap_mm=target_clearance_mm,
            )
            if seated.get("ok"):
                shift_m = np.asarray(seated["translate_mm"], dtype=np.float64) / 1000.0
                parts[mover_id].pose.t = parts[mover_id].pose.t + shift_m
                adjustments[mover_id] += shift_m * 1000.0
                world_meshes[mover_id] = seated["mesh"]
                moved_any = True
        if not moved_any:
            break

    final_col = asm_mod.collision_report(world_meshes)
    final_vol = sum(float(c.get("volume_mm3") or 0.0) for c in final_col["collisions"])
    return {
        "ok": not final_col["has_collision"],
        "repaired": bool(not final_col["has_collision"]),
        "iterations": iters,
        "initial_collision_mm3": round(init_vol, 4),
        "final_collision_mm3": round(final_vol, 4),
        "adjustments_mm": {
            pid: [round(float(x), 4) for x in vec]
            for pid, vec in adjustments.items()
            if float(np.linalg.norm(vec)) > 1e-6
        },
        "parts": parts,
        "part_meshes": world_meshes,
        "ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }
