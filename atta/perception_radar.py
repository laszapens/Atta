# -*- coding: utf-8 -*-
"""Omnidirectional Pulse Radar, Internal Cavity Sonar, and Adaptive Tomography.

Pure NumPy non-visual 3D perception without Blender or rtree:

1. **Event-Triggered Adaptive Tomography** (``adaptive_tomography``):
   Sweeps exact triangle-plane intersections along Z/X/Y to compute exact Green's
   theorem cross-sectional area ``A(s)`` and exact closed loop count ``L(s)``,
   reporting only structural transition planes (steps, cavities, holes, bosses).
2. **Internal Cavity Sonar** (``internal_sonar``):
   Automatically locates interior void seed(s) and fires a Fibonacci-sphere burst
   of rays outward to measure cavity enclosure (``sealed_cavity`` / ``open_cavity``
   / ``through_passage``), escape directions, inner-wall radius echoes, immediate
   wall thickness echoes, and an 8-sector equatorial distance ring.
3. **Angular Symmetry & Roughness Spectrum** (``angular_spectrum``):
   Fires multi-elevation inward radar rings and applies azimuthal FFT to detect
   rotational symmetry order (``C_inf``, ``C6``, ``C4``, ``C2``, ``C1``) and
   high-frequency surface roughness.
"""

from __future__ import annotations

import math
import time
from typing import Sequence

import numpy as np

from . import mesh as M
from .bvh import MeshBVH, _BVH_CACHE, get_bvh as _get_bvh

METHOD = "atta.perceive.radar/v1"
_BVH_MIN_TRIS = 128


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000.0, 1)


def _fibonacci_sphere(n: int) -> np.ndarray:
    """Deterministic uniform unit directions on the unit sphere."""
    n = max(16, int(n))
    idx = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n)
    theta = math.pi * (1.0 + math.sqrt(5.0)) * idx
    x = np.sin(phi) * np.cos(theta)
    y = np.sin(phi) * np.sin(theta)
    z = np.cos(phi)
    dirs = np.column_stack([x, y, z])
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    return dirs


def raycast_multi_hits(mesh: M.Mesh, origins: np.ndarray, dirs: np.ndarray, *,
                       t_min: float = 1e-6, chunk_tris: int = 2048):
    """Sorted (t, normal dot direction) echoes, grouped by ray."""
    # A single leaf keeps the small-mesh/reference path exhaustive. The
    # kernel chunks its Cartesian product just like other leaf packets.
    if len(mesh.faces) < _BVH_MIN_TRIS:
        tree = MeshBVH(mesh, leaf_size=max(1, len(mesh.faces)))
    else:
        tree = _get_bvh(mesh)
    ids, t, nd = tree.raycast_all(origins, dirs, t_min, dedup_tol=1e-6)
    offsets = np.cumsum(np.bincount(ids, minlength=len(origins)))
    hits = list(zip(t.tolist(), nd.tolist()))
    return [hits[a:b] for a, b in zip(np.r_[0, offsets[:-1]], offsets)]


# ------------------------------------------------------ 1. Adaptive Tomography

def _slice_area_and_loops(verts: np.ndarray, faces: np.ndarray, fn: np.ndarray | None,
                          axis_idx: int, coord: float) -> tuple[float, int]:
    """Signed Green integral and topological loops on a half-open plane cut.

    Each oriented triangle has exactly one rising and one falling crossing.
    This determines segment orientation directly from winding, including the
    reversed walls of a cavity. The fn argument is retained for callers.
    """
    if not len(faces):
        return 0.0, 0
    z = verts[:, axis_idx]
    below = z[faces] < coord
    nxt = below[:, [1, 2, 0]]
    rows, up = np.nonzero(below & ~nxt)
    if not len(rows):
        return 0.0, 0
    _, down = np.nonzero(~below & nxt)
    # Always interpolate in vertex ID order. A point on a shared edge has
    # identical coordinates in both incident faces, including at a vertex.
    cols = np.column_stack((up, down))
    a = faces[rows[:, None], cols]
    b = faces[rows[:, None], (cols + 1) % 3]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    edge_ids = lo * len(verts) + hi
    t = (coord - z[lo]) / (z[hi] - z[lo])
    u, v = [i for i in range(3) if i != axis_idx]
    origin = verts[lo[0, 0]]
    xy = []
    for axis in (u, v):
        start = verts[lo, axis]
        xy.append((start - origin[axis]) + t * (verts[hi, axis] - start))
    x, y = xy
    cross = x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]

    # Each cut mesh edge is an endpoint ID. Follow the directed segments,
    # including zero-length connectors at on-plane vertices. Open chains
    # contribute neither a closed contour nor a spurious area.
    links = dict(zip(edge_ids[:, 0].tolist(), zip(edge_ids[:, 1].tolist(), cross.tolist())))
    loops = 0
    area2 = 0.0
    while links:
        start, (end, total) = links.popitem()
        while end in links:
            end, term = links.pop(end)
            total += term
        if end == start and total != 0:
            loops += 1
            area2 += total
    return 0.5 * abs(area2), loops


def adaptive_tomography(mesh: M.Mesh, *, axis: str = "z", n_slices: int = 48,
                        area_jump_ratio: float = 0.12) -> dict:
    """Event-triggered adaptive tomography along one axis.

    Scans cross-sectional area & loop counts and reports only structural transitions.
    """
    t0 = time.perf_counter()
    axis_key = str(axis or "z").strip().lower()
    axis_idx = {"x": 0, "y": 1, "z": 2}.get(axis_key, 2)

    verts = np.asarray(mesh.verts, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(verts) == 0 or len(faces) == 0:
        return {"axis": axis_key, "transitions": [], "max_area_mm2": 0.0,
                "max_loops": 0, "ms": _ms(t0)}

    # Sort once. At a plane c the active faces satisfy min(z) < c <= max(z).
    # Each expired face is removed once, all other work visits only active cuts.
    heights = verts[:, axis_idx][faces]
    low, high = heights.min(axis=1), heights.max(axis=1)
    order = np.lexsort((high, low))

    c_lo = float(verts[:, axis_idx].min())
    c_hi = float(verts[:, axis_idx].max())
    span = max(c_hi - c_lo, 1e-9)

    n_slices = max(12, min(96, int(n_slices)))
    # Small interior margin avoids coplanar cap faces at exact c_lo / c_hi
    fracs = np.linspace(0.015, 0.985, n_slices)
    coords = c_lo + fracs * span

    areas_mm2 = []
    loops = []
    active = np.empty(0, dtype=np.intp)
    first = 0
    for c, last in zip(coords, np.searchsorted(low[order], coords, side="left")):
        active = np.concatenate((active, order[first:last]))
        active = active[high[active] >= c]
        first = last
        a_m2, n_l = _slice_area_and_loops(verts, faces[active], None, axis_idx, float(c))
        areas_mm2.append(a_m2 * 1e6)
        loops.append(n_l)

    max_area = max(areas_mm2) if areas_mm2 else 0.0
    max_loops = max(loops) if loops else 0
    thresh = max(max_area * area_jump_ratio, 1.0)

    transitions = [{
        "coord_mm": round(c_lo * 1000.0, 2),
        "fraction": 0.0,
        "event": "solid_start",
        "area_mm2": round(areas_mm2[0], 1),
        "loops": loops[0],
    }]

    for i in range(1, n_slices):
        da = areas_mm2[i] - areas_mm2[i - 1]
        dl = loops[i] - loops[i - 1]
        if dl != 0 or abs(da) >= thresh:
            if dl > 0:
                ev = "cavity_or_hole_open"
            elif dl < 0:
                ev = "cavity_or_hole_close"
            elif da > 0:
                ev = "step_expand"
            else:
                ev = "step_shrink"
            c_mid = float(0.5 * (coords[i - 1] + coords[i]))
            transitions.append({
                "coord_mm": round(c_mid * 1000.0, 2),
                "fraction": round(float(0.5 * (fracs[i - 1] + fracs[i])), 3),
                "event": ev,
                "area_before_mm2": round(float(areas_mm2[i - 1]), 1),
                "area_after_mm2": round(float(areas_mm2[i]), 1),
                "loops_before": int(loops[i - 1]),
                "loops_after": int(loops[i]),
            })

    transitions.append({
        "coord_mm": round(c_hi * 1000.0, 2),
        "fraction": 1.0,
        "event": "solid_end",
        "area_mm2": round(areas_mm2[-1], 1),
        "loops": loops[-1],
    })

    # Compact downsampled profile (12 points) for trend visibility
    sample_idx = np.linspace(0, n_slices - 1, min(12, n_slices)).astype(int)
    profile = [
        {"mm": round(float(coords[k]) * 1000.0, 1),
         "area_mm2": round(areas_mm2[k], 1),
         "loops": loops[k]}
        for k in sample_idx
    ]

    return {
        "axis": axis_key,
        "span_mm": [round(c_lo * 1000.0, 2), round(c_hi * 1000.0, 2)],
        "max_area_mm2": round(max_area, 1),
        "max_loops": max_loops,
        "transition_count": len(transitions),
        "transitions": transitions,
        "profile": profile,
        "ms": _ms(t0),
    }


# --------------------------------------------------- 2. Internal Cavity Sonar

def _direction_label(vec: np.ndarray) -> str:
    idx = int(np.argmax(np.abs(vec)))
    sign = "+" if vec[idx] >= 0 else "-"
    return sign + ("X", "Y", "Z")[idx]


def internal_sonar(mesh: M.Mesh, *, n_rays: int = 192,
                   seed_mm: Sequence[float] | None = None) -> dict:
    """Fire an omnidirectional pulse burst from inside the best internal void seed."""
    t0 = time.perf_counter()
    bbox = M.bbox(mesh)
    lo = np.asarray(bbox["min"], dtype=np.float64)
    hi = np.asarray(bbox["max"], dtype=np.float64)
    size = hi - lo
    center = 0.5 * (lo + hi)

    if seed_mm is not None:
        candidates = [np.asarray(seed_mm, dtype=np.float64) * 1e-3]
    else:
        # Probe bbox center + shifted points along +/-Z, +/-X, +/-Y to locate cavities
        candidates = [
            center,
            center + np.array([0.0, 0.0, 0.18 * size[2]]),
            center - np.array([0.0, 0.0, 0.18 * size[2]]),
            center + np.array([0.15 * size[0], 0.0, 0.0]),
            center - np.array([0.15 * size[0], 0.0, 0.0]),
            center + np.array([0.0, 0.15 * size[1], 0.0]),
            center - np.array([0.0, 0.15 * size[1], 0.0]),
        ]

    # Quick 24-ray screening to find an empty seed point that is most enclosed by the mesh
    probe_dirs = _fibonacci_sphere(24)
    best_seed = center
    best_score = -1.0
    best_is_empty = False

    # Use one batch raycast for all candidate seeds
    all_o = np.repeat(np.asarray(candidates), len(probe_dirs), axis=0)
    all_d = np.tile(probe_dirs, (len(candidates), 1))
    screen_hits = raycast_multi_hits(mesh, all_o, all_d)

    for ci, cand in enumerate(candidates):
        sub = screen_hits[ci * len(probe_dirs):(ci + 1) * len(probe_dirs)]
        # Parity check across rays: even hit count => point is outside solid (in void/cavity)
        even_votes = sum(1 for h in sub if (len(h) % 2) == 0)
        is_empty = even_votes >= (len(probe_dirs) // 2)
        hit_frac = sum(1 for h in sub if len(h) > 0) / float(len(probe_dirs))
        # Prefer empty cavity points with highest enclosure
        score = (2.0 if is_empty else 0.0) + hit_frac
        if score > best_score:
            best_score = score
            best_seed = cand
            best_is_empty = is_empty

    if not best_is_empty:
        return {
            "found_cavity": False,
            "seed_mm": [round(float(x) * 1000.0, 2) for x in best_seed],
            "enclosure_kind": "solid_core",
            "escape_ratio": 0.0,
            "ms": _ms(t0),
        }

    # Full spherical pulse burst from best cavity seed
    dirs = _fibonacci_sphere(n_rays)
    origins = np.tile(best_seed, (len(dirs), 1))
    hits = raycast_multi_hits(mesh, origins, dirs)

    echo1_mm = []
    wall_mm = []
    escape_dirs = []
    multi_bounce_rays = 0

    for d_vec, h in zip(dirs, hits):
        if not h:
            escape_dirs.append(d_vec)
            continue
        t1, _ = h[0]
        echo1_mm.append(t1 * 1000.0)
        if len(h) >= 2:
            wall_mm.append((h[1][0] - h[0][0]) * 1000.0)
        if len(h) >= 4:
            multi_bounce_rays += 1

    escape_ratio = len(escape_dirs) / float(len(dirs))
    escape_labels: dict[str, int] = {}
    for ev in escape_dirs:
        lbl = _direction_label(ev)
        escape_labels[lbl] = escape_labels.get(lbl, 0) + 1
    top_escapes = sorted(escape_labels.items(), key=lambda x: -x[1])
    escape_summary = [k for k, cnt in top_escapes if cnt >= max(2, len(dirs) // 48)]

    # Axial escape check (only count rays strongly aligned with +/-X, +/-Y, +/-Z)
    axial_escapes = set()
    if escape_dirs:
        ev_arr = np.asarray(escape_dirs, dtype=np.float64)
        for ax_i, ax_name in enumerate(("X", "Y", "Z")):
            if int((ev_arr[:, ax_i] > 0.88).sum()) >= 2:
                axial_escapes.add("+" + ax_name)
            if int((ev_arr[:, ax_i] < -0.88).sum()) >= 2:
                axial_escapes.add("-" + ax_name)

    if escape_ratio == 0.0:
        kind = "sealed_cavity"
    elif (("+Z" in axial_escapes and "-Z" in axial_escapes)
          or ("+X" in axial_escapes and "-X" in axial_escapes)
          or ("+Y" in axial_escapes and "-Y" in axial_escapes)):
        kind = "through_passage"
    elif escape_ratio <= 0.45:
        kind = "open_cavity"
    else:
        kind = "exterior_open"

    # 8-sector equatorial distance readout around Z (0°, 45°, ..., 315°)
    sector_names = ("E(+X)", "NE", "N(+Y)", "NW", "W(-X)", "SW", "S(-Y)", "SE")
    eq_angles = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
    eq_dirs = np.column_stack([np.cos(eq_angles), np.sin(eq_angles), np.zeros(8)])
    eq_hits = _get_bvh(mesh).raycast_first(np.tile(best_seed, (8, 1)), eq_dirs, t_min=1e-6)
    sectors = {name: round(float(t) * 1000.0, 2) if np.isfinite(t) else None
               for name, t in zip(sector_names, eq_hits)}

    return {
        "found_cavity": kind != "exterior_open",
        "seed_mm": [round(float(x) * 1000.0, 2) for x in best_seed],
        "enclosure_kind": kind,
        "escape_ratio": round(escape_ratio, 3),
        "escape_directions": escape_summary,
        "multi_wall_ratio": round(multi_bounce_rays / float(len(dirs)), 3),
        "echo1_inner_mm": {
            "min": round(float(min(echo1_mm)), 2) if echo1_mm else None,
            "p10": round(float(np.percentile(echo1_mm, 10)), 2) if echo1_mm else None,
            "median": round(float(np.median(echo1_mm)), 2) if echo1_mm else None,
            "p90": round(float(np.percentile(echo1_mm, 90)), 2) if echo1_mm else None,
        },
        "echo2_wall_mm": {
            "min": round(float(min(wall_mm)), 2) if wall_mm else None,
            "median": round(float(np.median(wall_mm)), 2) if wall_mm else None,
            "p90": round(float(np.percentile(wall_mm, 90)), 2) if wall_mm else None,
        },
        "equatorial_sectors_mm": sectors,
        "ms": _ms(t0),
    }


# -------------------------------------------- 3. Angular Symmetry & Roughness

def angular_spectrum(mesh: M.Mesh, *, n_angles: int = 96) -> dict:
    """Inward multi-elevation radar rings + azimuthal FFT rotational symmetry spectrum."""
    t0 = time.perf_counter()
    bbox = M.bbox(mesh)
    lo = np.asarray(bbox["min"], dtype=np.float64)
    hi = np.asarray(bbox["max"], dtype=np.float64)
    center = 0.5 * (lo + hi)
    size = hi - lo
    r_outer = max(float(np.linalg.norm(size)) * 0.75, 1e-3)

    angles = np.linspace(0.0, 2.0 * math.pi, n_angles, endpoint=False)
    z_fracs = (0.25, 0.50, 0.75)

    ring = np.column_stack((-np.cos(angles), -np.sin(angles), np.zeros(n_angles)))
    dirs = np.tile(ring, (len(z_fracs), 1))
    origins = center - r_outer * dirs
    origins[:, 2] = np.repeat(lo[2] + np.asarray(z_fracs) * size[2], n_angles)
    hits = _get_bvh(mesh).raycast_first(origins, dirs, t_min=1e-6)
    radii = np.where(np.isfinite(hits), np.maximum(0, r_outer - hits) * 1000.0, np.nan)
    ring_radii = radii.reshape(len(z_fracs), n_angles)

    valid_cols = np.any(~np.isnan(ring_radii), axis=0)
    if not valid_cols.any():
        return {"dominant_symmetry": "unknown", "roughness": 0.0, "ms": _ms(t0)}

    # Fill any missed angles with ring mean so FFT stays clean (avoid empty-slice warnings)
    valid_counts = np.sum(~np.isnan(ring_radii), axis=0)
    col_sums = np.nansum(ring_radii, axis=0)
    r_prof = np.where(valid_counts > 0, col_sums / np.maximum(valid_counts, 1), np.nan)
    mean_r = float(np.nanmean(r_prof))
    r_prof = np.where(np.isnan(r_prof), mean_r, r_prof)

    # Azimuthal FFT
    centered = r_prof - mean_r
    spec = np.abs(np.fft.rfft(centered)) ** 2
    total_ac = float(np.sum(spec[1:]))

    if mean_r <= 1e-6 or total_ac / max(mean_r * mean_r * n_angles * n_angles, 1e-9) < 2e-5:
        dom_sym = "C_inf (axisymmetric)"
        dom_order = 0
        dom_ratio = 1.0
        hf_rough = 0.0
        top_modes = []
    else:
        # Harmonic energies for m = 1..36 (captures bolts AND gear tooth counts)
        max_m = min(36, len(spec) - 1)
        m_energies = [(m, float(spec[m]) / total_ac) for m in range(1, max_m + 1)]
        m_energies.sort(key=lambda x: -x[1])
        dom_order, dom_ratio = m_energies[0]
        dom_sym = f"C{dom_order}" if dom_ratio >= 0.30 else "asymmetric"
        hf_cut = min(len(spec) - 1, max(13, dom_order + 2))
        hf_rough = float(np.sum(spec[hf_cut:])) / total_ac
        top_modes = [{"order": m, "energy_ratio": round(er, 3)} for m, er in m_energies[:4]]

    return {
        "mean_outer_radius_mm": round(mean_r, 2),
        "radius_min_max_mm": [round(float(r_prof.min()), 2), round(float(r_prof.max()), 2)],
        "dominant_symmetry": dom_sym,
        "dominant_order": dom_order,
        "dominant_energy_ratio": round(dom_ratio, 3),
        "high_freq_roughness": round(hf_rough, 4),
        "top_harmonics": top_modes,
        "ms": _ms(t0),
    }


# ----------------------------------------------------------- Public Orchestrator

def radar_perceive(mesh: M.Mesh, *, axis: str = "z", n_slices: int = 48,
                   n_rays: int = 192, n_angles: int = 96) -> dict:
    """Full radar pulse perception pack: adaptive tomography + internal sonar + angular spectrum."""
    t0 = time.perf_counter()
    tomo = adaptive_tomography(mesh, axis=axis, n_slices=n_slices)
    sonar = internal_sonar(mesh, n_rays=n_rays)
    harm = angular_spectrum(mesh, n_angles=n_angles)

    summary = (
        f"Radar: {tomo['transition_count']} {axis.upper()}-transitions "
        f"(max_loops={tomo['max_loops']}), "
        f"cavity={sonar['enclosure_kind']} "
        f"(escape={sonar['escape_ratio'] * 100:.0f}%), "
        f"sym={harm['dominant_symmetry']}"
    )
    return {
        "schema": METHOD,
        "summary": summary,
        "tomography": tomo,
        "internal_sonar": sonar,
        "angular_spectrum": harm,
        "units": "mm",
        "exact": False,
        "ms": _ms(t0),
    }
