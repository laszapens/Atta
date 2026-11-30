# -*- coding: utf-8 -*-
"""SEM Edge-Depth & X-Ray Multi-Layer Penetration perception (pure NumPy).

Zero Blender, zero rtree/embree. Uses a chunked vectorized orthographic A-buffer
to extract exact multi-hit ray-surface intervals for every grid cell:

* **SEM Edge-Depth Field**: secondary-electron grazing contrast ``(1 - |N·V|)^0.8``
  combined with depth proximity and directional relief, plus optional 2x4 Unicode
  Braille feature-edge rendering.
* **X-Ray Multi-Layer Penetration**: exact enter/exit solid interval pairing per
  ray yielding Beer-Lambert + CT Window/Level thickness maps, layer count maps
  (``1`` solid, ``2`` hollow double-wall, ``3+`` multi-cavity), and cavity spans.
* **Multi-Part Assembly X-Ray**: tracks per-part solid intervals along every ray
  to pinpoint 3D inter-part overlap hotspots (``!``), visible part-ID layouts,
  and inter-part air-gap distributions.
"""

from __future__ import annotations

import math
import time
from typing import Mapping, Sequence

import numpy as np

from . import mesh as M

METHOD = "atta.perceive.sem_xray/v1"
ASSEMBLY_METHOD = "atta.perceive.assembly_xray/v1"

SEM_RAMP = " .:-=+*#%@"
XRAY_RAMP = " .:-=+*#%@"
LAYER_CHARS = " 123456789+"
PART_SYMBOLS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"

VIEW_BASIS = {
    "front":  (np.array([0.0, 1.0, 0.0]),   np.array([0.0, 0.0, 1.0])),
    "back":   (np.array([0.0, -1.0, 0.0]),  np.array([0.0, 0.0, 1.0])),
    "right":  (np.array([-1.0, 0.0, 0.0]),  np.array([0.0, 0.0, 1.0])),
    "left":   (np.array([1.0, 0.0, 0.0]),   np.array([0.0, 0.0, 1.0])),
    "top":    (np.array([0.0, 0.0, -1.0]),  np.array([0.0, 1.0, 0.0])),
    "bottom": (np.array([0.0, 0.0, 1.0]),   np.array([0.0, 1.0, 0.0])),
    "iso":    (np.array([-1.0, 1.0, -0.75]), np.array([0.0, 0.0, 1.0])),
}

# Braille dot bit offsets for (dy in 0..3, dx in 0..1)
_BRAILLE_BITS = (
    (0x01, 0x08),
    (0x02, 0x10),
    (0x04, 0x20),
    (0x40, 0x80),
)


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000.0, 1)


def _camera_frame(view: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    key = str(view or "front").strip().lower()
    if key not in VIEW_BASIS:
        raise ValueError("unknown view %r (expected one of %s)" % (
            view, ", ".join(sorted(VIEW_BASIS))))
    d_raw, up_raw = VIEW_BASIS[key]
    d = d_raw / np.linalg.norm(d_raw)
    u = np.cross(d, up_raw)
    if np.linalg.norm(u) < 1e-8:
        u = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        u = u / np.linalg.norm(u)
    v = np.cross(u, d)
    v = v / np.linalg.norm(v)
    return u, v, d


def _prepare_mesh_arrays(mesh: M.Mesh):
    verts = np.asarray(mesh.verts, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(verts) == 0 or len(faces) == 0:
        return verts, faces[:0], np.zeros((0, 3), dtype=np.float64)
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
    valid = fn_len[:, 0] > 1e-15
    faces = faces[valid]
    fn = fn[valid] / fn_len[valid]
    return verts, faces, fn


def _rasterize_abuffer(verts: np.ndarray, faces: np.ndarray, fn: np.ndarray,
                       u_ax: np.ndarray, v_ax: np.ndarray, d_ax: np.ndarray,
                       u_lo: float, u_hi: float, v_lo: float, v_hi: float,
                       cols: int, rows: int,
                       chunk_pairs: int = 1_500_000):
    """Vectorized chunked orthographic A-buffer returning sorted hits."""
    if len(faces) == 0:
        empty_i = np.zeros(0, dtype=np.int64)
        empty_f = np.zeros(0, dtype=np.float64)
        return empty_i, empty_f, empty_i, empty_f

    u_full = max(u_hi - u_lo, 1e-9)
    v_full = max(v_hi - v_lo, 1e-9)
    du = u_full / cols
    dv = v_full / rows

    # Tiny deterministic sub-pixel jitter avoids exact edge/vertex ties
    px_u = u_lo + (np.arange(cols, dtype=np.float64) + 0.4837) * du
    px_v = v_hi - (np.arange(rows, dtype=np.float64) + 0.5173) * dv

    P_u = verts @ u_ax
    P_v = verts @ v_ax
    P_w = verts @ d_ax

    tu = P_u[faces]
    tv = P_v[faces]
    tw = P_w[faces]

    ax, ay = tu[:, 0], tv[:, 0]
    bx, by = tu[:, 1], tv[:, 1]
    cx, cy = tu[:, 2], tv[:, 2]
    denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
    non_deg = np.abs(denom) > 1e-16

    c0 = np.clip(np.floor((tu.min(axis=1) - u_lo) / du).astype(np.int64), 0, cols - 1)
    c1 = np.clip(np.ceil((tu.max(axis=1) - u_lo) / du).astype(np.int64), 0, cols - 1)
    r0 = np.clip(np.floor((v_hi - tv.max(axis=1)) / dv).astype(np.int64), 0, rows - 1)
    r1 = np.clip(np.ceil((v_hi - tv.min(axis=1)) / dv).astype(np.int64), 0, rows - 1)

    nd = fn @ d_ax

    active = np.nonzero(non_deg)[0]
    nr = r1[active] - r0[active] + 1
    nc = c1[active] - c0[active] + 1
    ok = (nr > 0) & (nc > 0)
    active = active[ok]
    if len(active) == 0:
        empty_i = np.zeros(0, dtype=np.int64)
        empty_f = np.zeros(0, dtype=np.float64)
        return empty_i, empty_f, empty_i, empty_f

    r0_a = r0[active]
    c0_a = c0[active]
    nr = nr[ok]
    nc = nc[ok]
    counts = nr * nc

    pix_chunks = []
    w_chunks = []
    tri_chunks = []
    nd_chunks = []

    # Process in bounded-memory chunks over triangles
    n_act = len(active)
    start_t = 0
    while start_t < n_act:
        cum = np.cumsum(counts[start_t:])
        # Always take at least 1 triangle
        cut = int(np.searchsorted(cum, chunk_pairs, side="right"))
        end_t = start_t + max(1, cut)

        c_sub = counts[start_t:end_t]
        total = int(c_sub.sum())
        if total > 0:
            c_cum = np.cumsum(c_sub)
            c_starts = c_cum - c_sub
            t_local = np.repeat(np.arange(end_t - start_t, dtype=np.int64), c_sub)
            local_idx = np.arange(total, dtype=np.int64) - np.repeat(c_starts, c_sub)
            nc_rep = np.repeat(nc[start_t:end_t], c_sub)
            rr = np.repeat(r0_a[start_t:end_t], c_sub) + (local_idx // nc_rep)
            cc = np.repeat(c0_a[start_t:end_t], c_sub) + (local_idx % nc_rep)

            tri_ids = active[start_t + t_local]
            gu = px_u[cc]
            gv = px_v[rr]

            inv_d = 1.0 / denom[tri_ids]
            l0 = ((by[tri_ids] - cy[tri_ids]) * (gu - cx[tri_ids])
                  + (cx[tri_ids] - bx[tri_ids]) * (gv - cy[tri_ids])) * inv_d
            l1 = ((cy[tri_ids] - ay[tri_ids]) * (gu - cx[tri_ids])
                  + (ax[tri_ids] - cx[tri_ids]) * (gv - cy[tri_ids])) * inv_d
            l2 = 1.0 - l0 - l1

            inside = (l0 >= -1e-9) & (l1 >= -1e-9) & (l2 >= -1e-9)
            if inside.any():
                ti_in = tri_ids[inside]
                pix_in = rr[inside] * cols + cc[inside]
                w_in = (l0[inside] * tw[ti_in, 0]
                        + l1[inside] * tw[ti_in, 1]
                        + l2[inside] * tw[ti_in, 2])
                pix_chunks.append(pix_in)
                w_chunks.append(w_in)
                tri_chunks.append(ti_in)
                nd_chunks.append(nd[ti_in])

        start_t = end_t

    if not pix_chunks:
        empty_i = np.zeros(0, dtype=np.int64)
        empty_f = np.zeros(0, dtype=np.float64)
        return empty_i, empty_f, empty_i, empty_f

    all_pix = np.concatenate(pix_chunks)
    all_w = np.concatenate(w_chunks)
    all_tri = np.concatenate(tri_chunks)
    all_nd = np.concatenate(nd_chunks)

    order = np.lexsort((all_w, all_pix))
    return all_pix[order], all_w[order], all_tri[order], all_nd[order]


def _pair_intervals(ws: np.ndarray, nds: np.ndarray,
                    eps_w: float = 1e-6) -> list[tuple[float, float]]:
    """Pair sorted ray hits into solid (w_in, w_out) intervals."""
    cw: list[float] = []
    cnd: list[float] = []
    for k in range(len(ws)):
        wk = float(ws[k])
        ndk = float(nds[k])
        if cw and abs(wk - cw[-1]) < eps_w and (ndk * cnd[-1] > 0):
            continue
        cw.append(wk)
        cnd.append(ndk)

    intervals: list[tuple[float, float]] = []
    in_w = None
    for wk, ndk in zip(cw, cnd):
        if ndk < 0:
            if in_w is None:
                in_w = wk
        else:
            if in_w is not None:
                if wk > in_w:
                    intervals.append((in_w, wk))
                in_w = None

    if not intervals and len(cw) >= 2:
        for k in range(0, len(cw) - 1, 2):
            if cw[k + 1] > cw[k]:
                intervals.append((cw[k], cw[k + 1]))
    return intervals


def _render_braille_edges(edge_grid: np.ndarray, hit_mask: np.ndarray,
                          threshold: float = 0.42) -> list[str]:
    """Pack a high-res binary edge grid into 2x4 Unicode Braille characters."""
    h, w = edge_grid.shape
    # Silhouette boundary OR strong SEM grazing edge
    padded = np.pad(hit_mask, 1, mode="constant", constant_values=False)
    sil_edge = hit_mask & ~(
        padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    )
    bits_map = sil_edge | (hit_mask & (edge_grid >= threshold))

    out_h = (h + 3) // 4
    out_w = (w + 1) // 2
    lines = []
    for by in range(out_h):
        row_chars = []
        for bx in range(out_w):
            code = 0
            for dy in range(4):
                yy = by * 4 + dy
                if yy >= h:
                    continue
                for dx in range(2):
                    xx = bx * 2 + dx
                    if xx >= w:
                        continue
                    if bits_map[yy, xx]:
                        code |= _BRAILLE_BITS[dy][dx]
            row_chars.append(chr(0x2800 + code) if code else " ")
        lines.append("".join(row_chars))
    return lines


def scan_sem_xray(mesh: M.Mesh, *, view: str = "front", width: int = 44,
                  char_aspect: float = 2.0,
                  braille_edges: bool = False) -> dict:
    """Single-view SEM Edge-Depth + X-Ray Multi-Layer Penetration scan."""
    t0 = time.perf_counter()
    verts, faces, fn = _prepare_mesh_arrays(mesh)
    u_ax, v_ax, d_ax = _camera_frame(view)

    width = max(12, min(96, int(width)))
    if len(verts) == 0 or len(faces) == 0:
        return {
            "view": view, "grid": f"{width}x0", "sem_ascii": [],
            "xray_thickness_ascii": [], "xray_layers_ascii": [],
            "telemetry": {"coverage": 0.0, "max_layers": 0, "hollow_ratio": 0.0},
            "ms": _ms(t0),
        }

    P_u = verts @ u_ax
    P_v = verts @ v_ax
    u_min, u_max = float(P_u.min()), float(P_u.max())
    v_min, v_max = float(P_v.min()), float(P_v.max())
    u_span = max(u_max - u_min, 1e-9)
    v_span = max(v_max - v_min, 1e-9)

    pad = 0.04
    u_lo, u_hi = u_min - u_span * pad, u_max + u_span * pad
    v_lo, v_hi = v_min - v_span * pad, v_max + v_span * pad

    cols = width
    rows = max(8, min(36, int(round(cols * ((v_hi - v_lo) / (u_hi - u_lo)) / char_aspect))))

    all_pix, all_w, all_tri, all_nd = _rasterize_abuffer(
        verts, faces, fn, u_ax, v_ax, d_ax, u_lo, u_hi, v_lo, v_hi, cols, rows
    )

    light_dir = (-0.55 * d_ax - 0.45 * u_ax + 0.70 * v_ax)
    light_dir /= np.linalg.norm(light_dir)

    hit_mask = np.zeros((rows, cols), dtype=bool)
    first_w = np.full((rows, cols), np.nan, dtype=np.float64)
    first_edge = np.zeros((rows, cols), dtype=np.float64)
    first_key = np.zeros((rows, cols), dtype=np.float64)
    thick_mm = np.zeros((rows, cols), dtype=np.float64)
    cavity_mm = np.zeros((rows, cols), dtype=np.float64)
    n_layers = np.zeros((rows, cols), dtype=np.int32)

    if len(all_pix) > 0:
        uniq_pix, split_idx = np.unique(all_pix, return_index=True)
        ends = np.append(split_idx[1:], len(all_pix))
        for pi, s, e in zip(uniq_pix, split_idx, ends):
            r, c = divmod(int(pi), cols)
            ws = all_w[s:e]
            tis = all_tri[s:e]
            nds = all_nd[s:e]

            hit_mask[r, c] = True
            w0 = float(ws[0])
            ti0 = int(tis[0])
            nd0 = float(nds[0])
            n0 = fn[ti0]
            if nd0 > 0:
                n0 = -n0
                nd0 = -nd0

            first_w[r, c] = w0
            cos_theta = min(1.0, abs(nd0))
            first_edge[r, c] = (1.0 - cos_theta) ** 0.80
            first_key[r, c] = max(0.0, float(np.dot(n0, light_dir)))

            intervals = _pair_intervals(ws, nds)
            n_layers[r, c] = len(intervals)
            if intervals:
                thick_mm[r, c] = sum(b - a for a, b in intervals) * 1000.0
                if len(intervals) >= 2:
                    cavity_mm[r, c] = sum(
                        intervals[k + 1][0] - intervals[k][1]
                        for k in range(len(intervals) - 1)
                    ) * 1000.0

    # --- Channel 1: SEM Edge-Depth Field ---
    sem_vals = np.zeros((rows, cols), dtype=np.float64)
    if hit_mask.any():
        w_valid = first_w[hit_mask]
        w_min, w_max = float(w_valid.min()), float(w_valid.max())
        w_rng = max(w_max - w_min, 1e-9)
        depth_prox = np.where(hit_mask, 1.0 - (first_w - w_min) / w_rng, 0.0)
        sem_vals = np.clip(0.46 * first_edge + 0.30 * depth_prox + 0.24 * first_key, 0.0, 1.0)
        sv = sem_vals[hit_mask]
        s_lo, s_hi = float(np.percentile(sv, 2)), float(np.percentile(sv, 98))
        if s_hi - s_lo > 1e-6:
            sem_vals = np.clip((sem_vals - s_lo) / (s_hi - s_lo), 0.0, 1.0)

    sem_lines = []
    for r in range(rows):
        row_c = []
        for c in range(cols):
            if not hit_mask[r, c]:
                row_c.append(" ")
            else:
                idx = 1 + int(round(sem_vals[r, c] * (len(SEM_RAMP) - 2)))
                row_c.append(SEM_RAMP[idx])
        sem_lines.append("".join(row_c))

    # --- Channel 2A: X-Ray Beer-Lambert + CT Window/Level Thickness Map ---
    xray_lines = []
    t_pos = thick_mm[thick_mm > 0]
    t_min = float(t_pos.min()) if len(t_pos) else 0.0
    t_p98 = float(np.percentile(t_pos, 98)) if len(t_pos) else 1.0
    t_max = float(t_pos.max()) if len(t_pos) else 0.0
    span_t = max(t_p98 - t_min, 1e-6)
    use_window = (t_p98 - t_min) > 0.05

    for r in range(rows):
        row_c = []
        for c in range(cols):
            tm = thick_mm[r, c]
            if tm <= 0.0:
                row_c.append(" ")
            elif not use_window:
                row_c.append(XRAY_RAMP[-2])
            else:
                norm = min(1.0, max(0.0, (tm - t_min) / span_t))
                att = (1.0 - math.exp(-1.8 * norm)) / (1.0 - math.exp(-1.8))
                idx = 1 + int(round(att * (len(XRAY_RAMP) - 2)))
                row_c.append(XRAY_RAMP[idx])
        xray_lines.append("".join(row_c))

    # --- Channel 2B: X-Ray Layer Count Map ---
    layer_lines = []
    for r in range(rows):
        row_c = []
        for c in range(cols):
            nl = int(n_layers[r, c])
            if nl <= 0:
                row_c.append(" ")
            elif nl < len(LAYER_CHARS) - 1:
                row_c.append(LAYER_CHARS[nl])
            else:
                row_c.append("+")
        layer_lines.append("".join(row_c))

    # Optional 2x4 Unicode Braille high-res edge map
    braille_lines = None
    if braille_edges:
        b_cols = min(128, cols * 2)
        b_rows = min(96, rows * 4)
        bp, bw, bt, bnd = _rasterize_abuffer(
            verts, faces, fn, u_ax, v_ax, d_ax, u_lo, u_hi, v_lo, v_hi, b_cols, b_rows
        )
        b_hit = np.zeros((b_rows, b_cols), dtype=bool)
        b_edge = np.zeros((b_rows, b_cols), dtype=np.float64)
        if len(bp) > 0:
            up, sp = np.unique(bp, return_index=True)
            for pi, s in zip(up, sp):
                rr, cc = divmod(int(pi), b_cols)
                b_hit[rr, cc] = True
                b_edge[rr, cc] = (1.0 - min(1.0, abs(float(bnd[s])))) ** 0.80
        braille_lines = _render_braille_edges(b_edge, b_hit)

    hit_count = int(hit_mask.sum())
    hollow_count = int((n_layers >= 2).sum())
    cav_pos = cavity_mm[cavity_mm > 0]
    edge_salience = float((first_edge[hit_mask] > 0.55).mean()) if hit_count else 0.0

    telemetry = {
        "coverage": round(hit_count / float(rows * cols), 4),
        "max_layers": int(n_layers.max()) if hit_count else 0,
        "hollow_ratio": round(hollow_count / max(1, hit_count), 4),
        "edge_salience": round(edge_salience, 4),
        "thickness_mm": {
            "min": round(t_min, 2),
            "p10": round(float(np.percentile(t_pos, 10)), 2) if len(t_pos) else 0.0,
            "median": round(float(np.median(t_pos)), 2) if len(t_pos) else 0.0,
            "p95": round(float(np.percentile(t_pos, 95)), 2) if len(t_pos) else 0.0,
            "max": round(t_max, 2),
        },
        "cavity_mm": {
            "median": round(float(np.median(cav_pos)), 2) if len(cav_pos) else 0.0,
            "max": round(float(cav_pos.max()), 2) if len(cav_pos) else 0.0,
        },
        "window_mm": [round(t_min, 2), round(t_p98, 2)],
    }

    out = {
        "view": view,
        "grid": f"{cols}x{rows}",
        "sem_ascii": sem_lines,
        "sem_legend": "space=empty, .:-=+*#%@ = dark/recessed -> bright/grazing-edge",
        "xray_thickness_ascii": xray_lines,
        "xray_thickness_legend": f"space=void, .:-=+*#%@ = thin({t_min:.2f}mm) -> thick({t_p98:.2f}mm)",
        "xray_layers_ascii": layer_lines,
        "xray_layers_legend": "space=0(void/hole), 1=solid, 2=hollow double-wall, 3+=multi-wall",
        "telemetry": telemetry,
        "ms": _ms(t0),
    }
    if braille_lines is not None:
        out["braille_edges"] = braille_lines
    return out


def scan_sem_xray_views(mesh: M.Mesh, *, views: Sequence[str] = ("front", "top", "right"),
                        width: int = 40, char_aspect: float = 2.0,
                        braille_edges: bool = False) -> dict:
    """Multi-view SEM + X-Ray pack with compact LLM summary."""
    t0 = time.perf_counter()
    v_out = {}
    max_layers_all = 0
    max_hollow = 0.0
    max_cav = 0.0
    for v in views:
        key = str(v).strip().lower()
        if key not in VIEW_BASIS:
            continue
        s = scan_sem_xray(mesh, view=key, width=width, char_aspect=char_aspect,
                          braille_edges=braille_edges)
        v_out[key] = s
        tel = s["telemetry"]
        max_layers_all = max(max_layers_all, int(tel["max_layers"]))
        max_hollow = max(max_hollow, float(tel["hollow_ratio"]))
        max_cav = max(max_cav, float(tel["cavity_mm"]["max"]))

    summary = (
        f"SEM+XRay({','.join(v_out.keys())}): max_layers={max_layers_all}, "
        f"hollow_peak={max_hollow * 100:.1f}%, cavity_max={max_cav:.1f}mm"
    )
    return {
        "schema": METHOD,
        "views": v_out,
        "summary": summary,
        "units": "mm",
        "exact": False,
        "ms": _ms(t0),
    }


def scan_assembly_xray(part_meshes: Mapping[str, M.Mesh], *,
                       view: str = "front", width: int = 44,
                       char_aspect: float = 2.0) -> dict:
    """Multi-part Assembly X-Ray: Part-ID layout + exact 3D overlap hotspots (!) + inter-part gaps."""
    t0 = time.perf_counter()
    part_ids = list(part_meshes.keys())
    if not part_ids:
        return {
            "schema": ASSEMBLY_METHOD, "view": view, "part_map": [],
            "overlap_map": [], "legend": {}, "telemetry": {}, "ms": _ms(t0),
        }

    u_ax, v_ax, d_ax = _camera_frame(view)
    width = max(12, min(96, int(width)))

    # Global projected bounds across all parts
    prepped = []
    u_min, u_max = float("inf"), float("-inf")
    v_min, v_max = float("inf"), float("-inf")
    for pid in part_ids:
        verts, faces, fn = _prepare_mesh_arrays(part_meshes[pid])
        prepped.append((pid, verts, faces, fn))
        if len(verts) > 0:
            pu = verts @ u_ax
            pv = verts @ v_ax
            u_min = min(u_min, float(pu.min()))
            u_max = max(u_max, float(pu.max()))
            v_min = min(v_min, float(pv.min()))
            v_max = max(v_max, float(pv.max()))

    if not math.isfinite(u_min):
        return {
            "schema": ASSEMBLY_METHOD, "view": view, "part_map": [],
            "overlap_map": [], "legend": {}, "telemetry": {}, "ms": _ms(t0),
        }

    u_span = max(u_max - u_min, 1e-9)
    v_span = max(v_max - v_min, 1e-9)
    pad = 0.04
    u_lo, u_hi = u_min - u_span * pad, u_max + u_span * pad
    v_lo, v_hi = v_min - v_span * pad, v_max + v_span * pad

    cols = width
    rows = max(8, min(36, int(round(cols * ((v_hi - v_lo) / (u_hi - u_lo)) / char_aspect))))

    # Per-pixel list of (w_in, w_out, part_idx)
    pix_intervals: dict[int, list[tuple[float, float, int]]] = {}
    for p_idx, (pid, verts, faces, fn) in enumerate(prepped):
        ap, aw, _, ands = _rasterize_abuffer(
            verts, faces, fn, u_ax, v_ax, d_ax, u_lo, u_hi, v_lo, v_hi, cols, rows
        )
        if len(ap) == 0:
            continue
        up, sp = np.unique(ap, return_index=True)
        ends = np.append(sp[1:], len(ap))
        for pi, s, e in zip(up, sp, ends):
            ivs = _pair_intervals(aw[s:e], ands[s:e])
            if ivs:
                bucket = pix_intervals.setdefault(int(pi), [])
                for a, b in ivs:
                    bucket.append((a, b, p_idx))

    part_chars = [[" " for _ in range(cols)] for _ in range(rows)]
    overlap_chars = [[" " for _ in range(cols)] for _ in range(rows)]
    layer_chars = [[" " for _ in range(cols)] for _ in range(rows)]

    overlap_pixels = 0
    contact_pixels = 0
    multi_part_pixels = 0
    max_overlap_mm = 0.0
    gap_samples_mm: list[float] = []
    pair_overlaps: dict[tuple[str, str], dict] = {}
    pair_gaps: dict[tuple[str, str], list[float]] = {}

    overlap_eps = 1e-5   # 0.01 mm
    contact_tol = 2e-4   # 0.20 mm

    for pi, ivs in pix_intervals.items():
        r, c = divmod(pi, cols)
        ivs.sort(key=lambda x: x[0])

        front_part = ivs[0][2]
        sym = PART_SYMBOLS[front_part % len(PART_SYMBOLS)]
        part_chars[r][c] = sym
        overlap_chars[r][c] = "."
        distinct_parts = {x[2] for x in ivs}
        nl = len(distinct_parts)
        layer_chars[r][c] = LAYER_CHARS[min(nl, len(LAYER_CHARS) - 1)]

        if nl >= 2:
            multi_part_pixels += 1

        # Pairwise interval overlap & air gap check along this ray
        has_overlap = False
        has_contact = False
        for i in range(len(ivs)):
            a0, a1, pa = ivs[i]
            for j in range(i + 1, len(ivs)):
                b0, b1, pb = ivs[j]
                if pa == pb:
                    continue
                pair_key = (part_ids[min(pa, pb)], part_ids[max(pa, pb)])
                ov = min(a1, b1) - max(a0, b0)
                if ov > overlap_eps:
                    has_overlap = True
                    ov_mm = ov * 1000.0
                    max_overlap_mm = max(max_overlap_mm, ov_mm)
                    rec = pair_overlaps.setdefault(
                        pair_key, {"pixels": 0, "max_depth_mm": 0.0}
                    )
                    rec["pixels"] += 1
                    rec["max_depth_mm"] = max(rec["max_depth_mm"], ov_mm)
                else:
                    gap = max(a0, b0) - min(a1, b1)
                    if gap >= 0.0:
                        gap_mm = gap * 1000.0
                        gap_samples_mm.append(gap_mm)
                        pair_gaps.setdefault(pair_key, []).append(gap_mm)
                        if gap <= contact_tol:
                            has_contact = True

        if has_overlap:
            overlap_pixels += 1
            part_chars[r][c] = "!"
            overlap_chars[r][c] = "!"
        elif has_contact:
            contact_pixels += 1
            overlap_chars[r][c] = "="

    legend = {PART_SYMBOLS[i % len(PART_SYMBOLS)]: pid for i, pid in enumerate(part_ids)}
    legend["!"] = "3D inter-part overlap (collision)"
    legend["="] = "flush contact (<=0.2mm)"

    pair_summary = []
    all_pairs = sorted(set(pair_overlaps.keys()) | set(pair_gaps.keys()))
    for pk in all_pairs:
        ov_info = pair_overlaps.get(pk)
        gs = pair_gaps.get(pk) or []
        pair_summary.append({
            "pair": [pk[0], pk[1]],
            "overlap_pixels": ov_info["pixels"] if ov_info else 0,
            "overlap_max_mm": round(ov_info["max_depth_mm"], 3) if ov_info else 0.0,
            "ray_gap_min_mm": round(min(gs), 3) if gs else None,
            "ray_gap_median_mm": round(float(np.median(gs)), 3) if gs else None,
        })

    return {
        "schema": ASSEMBLY_METHOD,
        "view": view,
        "grid": f"{cols}x{rows}",
        "part_map": ["".join(row) for row in part_chars],
        "overlap_map": ["".join(row) for row in overlap_chars],
        "part_depth_layers": ["".join(row) for row in layer_chars],
        "legend": legend,
        "pairs": pair_summary,
        "telemetry": {
            "hit_pixels": len(pix_intervals),
            "multi_part_pixels": multi_part_pixels,
            "overlap_pixels": overlap_pixels,
            "contact_pixels": contact_pixels,
            "overlap_max_mm": round(max_overlap_mm, 3),
            "ray_gap_min_mm": round(min(gap_samples_mm), 3) if gap_samples_mm else None,
            "ray_gap_median_mm": round(float(np.median(gap_samples_mm)), 3) if gap_samples_mm else None,
        },
        "ms": _ms(t0),
    }
