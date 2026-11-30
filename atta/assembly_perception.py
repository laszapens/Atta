# -*- coding: utf-8 -*-
"""Perceptually-enhanced Assembly Protocol diagnostics (pure NumPy/SciPy).

Combines Atta's three non-visual 3D perception engines to supercharge multi-part
assemblies:

1. **Multi-Part Assembly X-Ray** (``xray``):
   Part-ID spatial layout (``A``/``B``/``C``), exact 3D interference hotspots
   (``!``), flush contacts (``=``), and inter-part ray air gaps across views.
2. **Mate-Interface Radial & Axial Sonar** (``interface_sonar``):
   Places a virtual radial + axial pulse sonar at each mated PortFrame origin to
   measure radial clearance/interference uniformity, axial engagement depth, and
   directional separation hints.
3. **Assembly Pheromone Topology Graph** (``pheromone_graph``):
   Unifies declared mates, measured physical contacts/overlaps, kinematic ground
   reachability (floating islands), ghost mates, and per-part cavity/bottleneck
   traits into an LLM-readable road-map with actionable ``fix`` recommendations.
4. **Perceptual Auto-Ports** (``discover_perceptual_ports``):
   Uses internal cavity sonar to lazily synthesize ``cavity_center`` and
   ``bore_{x,y,z}{+,-}`` ports with real measured inner radii.
"""

from __future__ import annotations

import math
import time
from collections import deque
from typing import Mapping, Sequence

import numpy as np

from . import mesh as M
from . import perception_pheromone as pphero
from . import perception_radar as pradar
from . import perception_xray as pxray

METHOD = "atta.assembly.perceive/v1"


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000.0, 1)


def _ortho_basis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = np.asarray(axis, dtype=np.float64)
    nz = float(np.linalg.norm(z))
    z = z / nz if nz > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    ref = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
    x = np.cross(ref, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return x, y, z


# -------------------------------------------- 1. Perceptual Auto-Port Discovery

def discover_perceptual_ports(mesh: M.Mesh) -> dict[str, dict]:
    """Discover cavity/bore ports with measured radii using internal sonar.

    Returns dict mapping port_name -> {origin_m, axis, normal, radius_m, kind, source}.
    """
    sonar = pradar.internal_sonar(mesh, n_rays=96)
    if not sonar.get("found_cavity"):
        return {}

    seed_m = np.asarray(sonar["seed_mm"], dtype=np.float64) * 1e-3
    inner_r_m = float((sonar.get("echo1_inner_mm") or {}).get("min") or 0.0) * 1e-3
    med_r_m = float((sonar.get("echo1_inner_mm") or {}).get("median") or 0.0) * 1e-3
    rad_m = inner_r_m if inner_r_m > 1e-5 else med_r_m

    bbox = M.bbox(mesh)
    lo = np.asarray(bbox["min"], dtype=np.float64)
    hi = np.asarray(bbox["max"], dtype=np.float64)

    ports: dict[str, dict] = {
        "cavity_center": {
            "origin_m": seed_m,
            "axis": np.array([0.0, 0.0, 1.0], dtype=np.float64),
            "normal": np.array([0.0, 0.0, 1.0], dtype=np.float64),
            "radius_m": rad_m,
            "kind": "cavity",
            "source": "internal_sonar",
        }
    }

    escapes = set(sonar.get("escape_directions") or [])
    for idx, name in enumerate(("x", "y", "z")):
        for sign, s_lbl in ((1.0, "+"), (-1.0, "-")):
            tag = s_lbl + name.upper()
            if tag in escapes:
                o = seed_m.copy()
                o[idx] = hi[idx] if sign > 0 else lo[idx]
                ax = np.zeros(3, dtype=np.float64)
                ax[idx] = sign
                ports[f"bore_{name}{s_lbl}"] = {
                    "origin_m": o,
                    "axis": ax,
                    "normal": ax.copy(),
                    "radius_m": rad_m,
                    "kind": "bore",
                    "source": "internal_sonar",
                }
    return ports


# -------------------------------------------- 2. Mate-Interface Radial/Axial Sonar

def _probe_mate_interface(mate_row: Mapping, parts: Mapping,
                          world_meshes: Mapping[str, M.Mesh], *,
                          n_radial: int = 16) -> dict:
    """Fire radial & axial sonar at a mated PortFrame to inspect seating & clearance."""
    pa_id = str(mate_row.get("a") or "")
    pb_id = str(mate_row.get("b") or "")
    if pa_id not in world_meshes or pb_id not in world_meshes:
        return {"id": mate_row.get("id"), "a": pa_id, "b": pb_id, "status": "missing_part"}

    ma = world_meshes[pa_id]
    mb = world_meshes[pb_id]

    # Locate probe origin & axis from mate's world port frame if available, else midpoint of bboxes
    origin_m = None
    axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if pa_id in parts:
        part_a = parts[pa_id]
        port_name = str(mate_row.get("port_a") or "center")
        if hasattr(part_a, "ports") and port_name in part_a.ports:
            p = part_a.ports[port_name]
            origin_m = part_a.pose.point(p.origin)
            axis = part_a.pose.direction(p.axis)

    if origin_m is None:
        ba = M.bbox(ma)
        bb = M.bbox(mb)
        ca = 0.5 * (np.asarray(ba["min"]) + np.asarray(ba["max"]))
        cb = 0.5 * (np.asarray(bb["min"]) + np.asarray(bb["max"]))
        origin_m = 0.5 * (ca + cb)
        diff = cb - ca
        if float(np.linalg.norm(diff)) > 1e-6:
            axis = diff / np.linalg.norm(diff)

    ux, uy, uz = _ortho_basis(axis)
    angles = np.linspace(0.0, 2.0 * math.pi, n_radial, endpoint=False)
    rad_dirs = np.array([math.cos(a) * ux + math.sin(a) * uy for a in angles], dtype=np.float64)
    ax_dirs = np.array([uz, -uz], dtype=np.float64)
    all_dirs = np.vstack([rad_dirs, ax_dirs])
    origins = np.tile(origin_m, (len(all_dirs), 1))

    hits_a = pradar.raycast_multi_hits(ma, origins, all_dirs)
    hits_b = pradar.raycast_multi_hits(mb, origins, all_dirs)

    # Radial gap analysis: for each radial ray, check first surface of A vs B
    radial_gaps_mm = []
    radial_overlaps_mm = []
    for i in range(n_radial):
        ha = hits_a[i]
        hb = hits_b[i]
        if not ha or not hb:
            continue
        # Convert hits into solid intervals along ray
        ia = _hits_to_intervals(ha)
        ib = _hits_to_intervals(hb)
        if not ia or not ib:
            continue
        # Check minimum gap or max overlap between closest intervals of A and B
        best_gap = float("inf")
        worst_ov = 0.0
        for a0, a1 in ia:
            for b0, b1 in ib:
                ov = min(a1, b1) - max(a0, b0)
                if ov > 1e-5:
                    worst_ov = max(worst_ov, ov * 1000.0)
                else:
                    g = max(a0, b0) - min(a1, b1)
                    if g >= 0.0:
                        best_gap = min(best_gap, g * 1000.0)
        if worst_ov > 0.0:
            radial_overlaps_mm.append(worst_ov)
        elif math.isfinite(best_gap):
            radial_gaps_mm.append(best_gap)

    # Axial overlap / engagement along +/- axis
    ba = M.bbox(ma)
    bb = M.bbox(mb)
    va = np.asarray(ma.verts, dtype=np.float64) @ uz
    vb = np.asarray(mb.verts, dtype=np.float64) @ uz
    axial_engagement_mm = max(0.0, (min(float(va.max()), float(vb.max()))
                                    - max(float(va.min()), float(vb.min()))) * 1000.0)

    if radial_overlaps_mm:
        status = "radial_interference"
    elif radial_gaps_mm and min(radial_gaps_mm) <= 0.25:
        status = "seated_contact"
    elif radial_gaps_mm:
        status = "clearance_fit"
    else:
        status = "axial_only"

    return {
        "id": mate_row.get("id"),
        "type": mate_row.get("type"),
        "a": pa_id,
        "b": pb_id,
        "mate_ok": bool(mate_row.get("ok", True)),
        "residual_mm": round(float(mate_row.get("residual_mm") or 0.0), 4),
        "origin_mm": [round(float(x) * 1000.0, 2) for x in origin_m],
        "axis": [round(float(x), 3) for x in uz],
        "status": status,
        "radial_gap_mm": {
            "min": round(min(radial_gaps_mm), 3) if radial_gaps_mm else None,
            "median": round(float(np.median(radial_gaps_mm)), 3) if radial_gaps_mm else None,
            "max": round(max(radial_gaps_mm), 3) if radial_gaps_mm else None,
        },
        "radial_interference_max_mm": round(max(radial_overlaps_mm), 3) if radial_overlaps_mm else 0.0,
        "axial_engagement_mm": round(axial_engagement_mm, 2),
    }


def _hits_to_intervals(hits: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Convert ray hits (t, nd) starting from origin (which may be inside solid!) to intervals."""
    if not hits:
        return []
    ivs: list[tuple[float, float]] = []
    # If first hit has nd > 0, the ray origin itself starts INSIDE the solid!
    in_t = 0.0 if hits[0][1] > 0 else None
    for t, nd in hits:
        if nd < 0:
            if in_t is None:
                in_t = t
        else:
            if in_t is not None and t > in_t:
                ivs.append((in_t, t))
            in_t = None
    return ivs


# -------------------------------------------- 3. Assembly Pheromone Topology

def _build_assembly_pheromone_graph(built: Mapping, xray_views: Mapping[str, dict],
                                    interface_probes: list[dict]) -> dict:
    """Build unified Assembly Pheromone Graph linking mates, physical contacts, islands, and fixes."""
    asm = built.get("assembly") or {}
    parts = built.get("parts") or {}
    world_meshes: Mapping[str, M.Mesh] = built.get("part_meshes") or {}
    part_ids = list(world_meshes.keys())

    # 1. Per-part topological nodes (fast pheromone + sonar traits)
    nodes = []
    fixed_ids = set()
    for pid in part_ids:
        p_obj = parts.get(pid)
        is_fixed = bool(getattr(p_obj, "fixed", False)) if p_obj is not None else False
        if is_fixed:
            fixed_ids.add(pid)
        wm = world_meshes[pid]
        bb = M.bbox(wm)
        size_mm = [round(float(x) * 1000.0, 2) for x in bb["size"]]
        center_mm = [round(float(x) * 1000.0, 2) for x in bb["center"]]
        # Fast lightweight sonar cavity check per part
        sn = pradar.internal_sonar(wm, n_rays=64)
        nodes.append({
            "id": pid,
            "fixed": is_fixed,
            "center_mm": center_mm,
            "size_mm": size_mm,
            "cavity": sn.get("enclosure_kind", "solid_core"),
            "cavity_inner_mm": (sn.get("echo1_inner_mm") or {}).get("min"),
        })

    # 2. Aggregate X-Ray physical overlap/gap measurements across all scanned views
    phys_pairs: dict[tuple[str, str], dict] = {}
    for vname, vx in xray_views.items():
        for row in vx.get("pairs") or []:
            pk = tuple(sorted(row["pair"]))
            rec = phys_pairs.setdefault(pk, {
                "overlap_pixels": 0, "overlap_max_mm": 0.0,
                "ray_gap_min_mm": None, "views_overlapping": [],
            })
            rec["overlap_pixels"] += int(row.get("overlap_pixels") or 0)
            ov_m = float(row.get("overlap_max_mm") or 0.0)
            if ov_m > rec["overlap_max_mm"]:
                rec["overlap_max_mm"] = ov_m
            if row.get("overlap_pixels", 0) > 0:
                rec["views_overlapping"].append(vname)
            g = row.get("ray_gap_min_mm")
            if g is not None:
                rec["ray_gap_min_mm"] = g if rec["ray_gap_min_mm"] is None else min(rec["ray_gap_min_mm"], g)

    # Also include exact boolean collisions from assembly receipt
    bool_cols: dict[tuple[str, str], dict] = {}
    for col in (asm.get("collision") or {}).get("collisions") or []:
        pk = tuple(sorted((str(col.get("a")), str(col.get("b")))))
        bool_cols[pk] = col

    # 3. Kinematic connectivity (which parts are grounded via mates to a fixed part?)
    mate_adj: dict[str, set[str]] = {pid: set() for pid in part_ids}
    declared_pairs: dict[tuple[str, str], list[dict]] = {}
    for m in asm.get("mates") or []:
        a, b = str(m.get("a") or ""), str(m.get("b") or "")
        if a in mate_adj and b in mate_adj:
            mate_adj[a].add(b)
            mate_adj[b].add(a)
            declared_pairs.setdefault(tuple(sorted((a, b))), []).append(m)

    grounded: set[str] = set()
    q = deque(fixed_ids)
    grounded.update(fixed_ids)
    while q:
        cur = q.popleft()
        for nb in mate_adj.get(cur, ()):
            if nb not in grounded:
                grounded.add(nb)
                q.append(nb)

    floating_parts = sorted(pid for pid in part_ids if pid not in grounded)

    # 4. Edges + Diagnostics (collisions, ghost mates, floating islands, directional fixes)
    edges = []
    diagnostics = []
    all_pairs = sorted(set(declared_pairs.keys()) | set(phys_pairs.keys()) | set(bool_cols.keys()))

    for a, b in all_pairs:
        ms = declared_pairs.get((a, b)) or []
        ph = phys_pairs.get((a, b)) or {}
        bc = bool_cols.get((a, b))
        mate_types = [str(m.get("type")) for m in ms]
        all_mates_ok = all(bool(m.get("ok", True)) for m in ms) if ms else None

        ov_mm = float(ph.get("overlap_max_mm") or 0.0)
        has_col = (bc is not None) or (ov_mm > 0.05)
        gap_mm = ph.get("ray_gap_min_mm")

        if has_col:
            relation = "COLLIDING"
        elif ms and gap_mm is not None and gap_mm <= 0.25:
            relation = "MATED_CONTACT"
        elif ms:
            relation = "MATED_CLEARANCE"
        elif gap_mm is not None and gap_mm <= 0.25:
            relation = "UNMATED_CONTACT"
        else:
            relation = "SEPARATED"

        edges.append({
            "pair": [a, b],
            "relation": relation,
            "mates": mate_types,
            "mates_ok": all_mates_ok,
            "xray_overlap_mm": round(ov_mm, 3),
            "boolean_overlap_mm3": round(float(bc.get("volume_mm3") or 0.0), 3) if bc else 0.0,
            "ray_gap_min_mm": round(gap_mm, 3) if gap_mm is not None else None,
        })

        # Compute directional separation vector for colliding pairs
        if has_col and a in world_meshes and b in world_meshes:
            ca = np.asarray(M.bbox(world_meshes[a])["center"], dtype=np.float64)
            cb = np.asarray(M.bbox(world_meshes[b])["center"], dtype=np.float64)
            sep = cb - ca
            snorm = float(np.linalg.norm(sep))
            if snorm > 1e-6:
                sep_dir = sep / snorm
            else:
                sep_dir = np.array([0.0, 0.0, 1.0])
            ax_idx = int(np.argmax(np.abs(sep_dir)))
            ax_lbl = ("+" if sep_dir[ax_idx] >= 0 else "-") + ("X", "Y", "Z")[ax_idx]
            shift_hint = round(max(ov_mm, 0.2), 2)
            diagnostics.append({
                "severity": "error",
                "code": "perceptual_collision",
                "pair": [a, b],
                "overlap_max_mm": round(ov_mm, 3),
                "views": ph.get("views_overlapping") or [],
                "fix": (
                    f"Parts {a} and {b} interfere (X-Ray overlap ~{ov_mm:.2f} mm). "
                    f"Translate {b} along {ax_lbl} by >= {shift_hint} mm or add radial clearance / allow_interference."
                ),
            })

        # Flag ghost mate: mate claims ok=True with residual ~0 yet large physical gap > 5 mm
        if ms and all_mates_ok and not has_col and gap_mm is not None and gap_mm > 5.0:
            if not any(t in ("distance", "gear", "parallel", "perpendicular") for t in mate_types):
                diagnostics.append({
                    "severity": "warn",
                    "code": "ghost_mate_gap",
                    "pair": [a, b],
                    "ray_gap_min_mm": round(gap_mm, 3),
                    "fix": (
                        f"Mate ({','.join(mate_types)}) between {a} and {b} solved mathematically "
                        f"but parts remain {gap_mm:.2f} mm apart along X-Ray rays; check port origins."
                    ),
                })

    if floating_parts:
        diagnostics.append({
            "severity": "warn",
            "code": "floating_island",
            "parts": floating_parts,
            "fix": (
                f"Part(s) {', '.join(floating_parts)} are not connected by any mate chain to a fixed part; "
                f"add mates or mark one anchor part fixed=true."
            ),
        })

    # Include radial interference alerts from interface sonar
    for ip in interface_probes:
        if ip.get("status") == "radial_interference":
            diagnostics.append({
                "severity": "error",
                "code": "interface_radial_interference",
                "mate_id": ip.get("id"),
                "pair": [ip.get("a"), ip.get("b")],
                "interference_mm": ip.get("radial_interference_max_mm"),
                "fix": (
                    f"Radial sonar at mate {ip.get('id')} ({ip.get('a')}<->{ip.get('b')}) measured "
                    f"{ip.get('radial_interference_max_mm')} mm radial interference; shrink shaft/pin "
                    f"or enlarge bore radius."
                ),
            })

    roadmap = []
    for ed in edges:
        m_str = ",".join(ed["mates"]) if ed["mates"] else "no_mate"
        roadmap.append(
            f"{ed['pair'][0]} <--[{m_str} | {ed['relation']}]--> {ed['pair'][1]} "
            f"(ov={ed['xray_overlap_mm']}mm, gap={ed['ray_gap_min_mm']}mm)"
        )
    if floating_parts:
        roadmap.append(f"FLOATING: {', '.join(floating_parts)}")

    return {
        "nodes": nodes,
        "edges": edges,
        "floating_parts": floating_parts,
        "roadmap": roadmap,
        "diagnostics": diagnostics,
    }


# ----------------------------------------------------------- Public Orchestrator

def perceive_assembly(built: Mapping, *, views: Sequence[str] = ("front", "top", "iso"),
                      width: int = 44, include_part_pheromone: bool = False) -> dict:
    """Full perceptual diagnostics for a built Atta assembly."""
    t0 = time.perf_counter()
    world_meshes: Mapping[str, M.Mesh] = built.get("part_meshes") or {}
    asm = built.get("assembly") or {}
    parts = built.get("parts") or {}

    # 1. Multi-part X-Ray across requested views
    xray_views = {}
    total_ov_px = 0
    max_ov_mm = 0.0
    for v in views:
        key = str(v).strip().lower()
        if key not in pxray.VIEW_BASIS:
            continue
        xv = pxray.scan_assembly_xray(world_meshes, view=key, width=width)
        xray_views[key] = xv
        tel = xv.get("telemetry") or {}
        total_ov_px += int(tel.get("overlap_pixels") or 0)
        max_ov_mm = max(max_ov_mm, float(tel.get("overlap_max_mm") or 0.0))

    # 2. Mate-interface radial & axial sonar
    interface_sonar = [
        _probe_mate_interface(m, parts, world_meshes)
        for m in (asm.get("mates") or [])
    ]

    # 3. Unified Assembly Pheromone Topology & Diagnostics
    pgraph = _build_assembly_pheromone_graph(built, xray_views, interface_sonar)

    # 4. Optional full per-part pheromone skeletons (for deep inspection)
    part_skeletons = None
    if include_part_pheromone:
        part_skeletons = {
            pid: pphero.pheromone_perceive(wm, max_dim=28)
            for pid, wm in world_meshes.items()
        }

    # 5. Composite adaptive Z-tomography across the whole assembly
    composite = built.get("mesh")
    tomo = pradar.adaptive_tomography(composite, axis="z", n_slices=40) if composite is not None else None

    n_diag = len(pgraph["diagnostics"])
    summary = (
        f"AssemblyPerceive({len(world_meshes)} parts, {len(interface_sonar)} mates): "
        f"xray_overlap_px={total_ov_px} (max={max_ov_mm:.2f}mm), "
        f"floating={len(pgraph['floating_parts'])}, diagnostics={n_diag}"
    )

    out = {
        "schema": METHOD,
        "summary": summary,
        "xray_views": xray_views,
        "interface_sonar": interface_sonar,
        "pheromone_graph": pgraph,
        "tomography": tomo,
        "diagnostics": pgraph["diagnostics"],
        "units": "mm",
        "exact": False,
        "ms": _ms(t0),
    }
    if part_skeletons is not None:
        out["part_skeletons"] = part_skeletons
    return out
