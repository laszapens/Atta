# -*- coding: utf-8 -*-
"""2.5D Surface Sculpting Canvas (STM Tangent Space <-> 3D Geometry).

Bridges 2D raster/vector surface authoring and 3D curved geometry with ZERO
Blender or OpenGL dependencies (pure NumPy + SciPy + Pillow):

1. ``export_stm_canvas``: Flattens a curved mesh ROI via Discrete Exponential
   Maps (Schmidt et al., SIGGRAPH 2006) into ``[-radius, +radius]^2`` and
   renders a calibrated 2D guide PNG (surface shading + creases + mm grid +
   center crosshair + red-hatched ``freeze_ports`` keepouts) alongside a
   JSON-serializable ``canvas_spec``.
2. ``rasterize_2d_strokes``: Fast vectorized renderer for LLM-friendly 2D
   vector commands (``line``, ``polyline``, ``arc``, ``circle``, ``rect``,
   ``polygon``, ``noise``) in millimetres onto a ``float32`` heightmap in
   ``[-1, +1]``.
3. ``load_heightmap_or_vdm``: Unified loader accepting a PNG path (grayscale
   heightmap or RGB tangent-space VDM), 2D/3D numeric arrays, or declarative
   vector ``strokes``.
4. ``apply_canvas_to_mesh``: Maps a 2D heightmap or RGB VDM back onto any 3D
   curved surface via either:
   - ``mode="mesh"``: Crack-free adaptive local 1-2-3 Red-Green subdivision
     inside the ROI + DEM tangent-frame displacement + smooth circular edge
     falloff + exact ``freeze_ports`` keepout protection.
   - ``mode="sdf"``: Lazy-imported ``atta.sculpt`` sparse narrow-band SDF
     ``relief_2d`` execution inside the ROI.

Units
-----
Internal geometry arguments (``center``, ``radius``, ``freeze_ports`` origins/
radii/heights) are in **metres** and **degrees** (``+Z`` up). Public canvas
metadata (``canvas_spec``), 2D vector strokes (``rasterize_2d_strokes``),
``depth_mm``, and ``max_edge_mm`` are explicitly labelled in **millimetres**.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import mesh as M
from . import perception_micro as pmicro
from ._raster import expanded_indices
from .errors import AttaError

__all__ = [
    "CANVAS_EXPORT_SCHEMA",
    "evaluate_freeze_mask",
    "export_stm_canvas",
    "rasterize_2d_strokes",
    "load_heightmap_or_vdm",
    "apply_canvas_to_mesh",
]

CANVAS_EXPORT_SCHEMA = "atta.canvas2d.export/v1"


# --------------------------------------------------------------------------- #
# Utilities
# --------------------------------------------------------------------------- #

def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000.0, 1)


def _load_font(size: int = 11):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _parse_port(port: dict) -> dict:
    """Normalize a freeze_port dict into internal metres.

    Accepts metres keys (``origin``/``center``, ``axis``, ``radius``,
    ``height``, ``falloff``) as well as optional ``*_mm`` aliases.
    """
    if not isinstance(port, dict):
        raise AttaError(
            "bad_freeze_port", f"freeze_port must be a dict, got {type(port).__name__}",
            path="freeze_ports",
            fix="pass {'origin': [x,y,z], 'axis': [dx,dy,dz], 'radius': r, 'height': h, 'falloff': f}",
        )
    if "origin" in port:
        orig = np.asarray(port["origin"], dtype=np.float64).reshape(3)
    elif "center" in port:
        orig = np.asarray(port["center"], dtype=np.float64).reshape(3)
    elif "origin_mm" in port:
        orig = np.asarray(port["origin_mm"], dtype=np.float64).reshape(3) * 1e-3
    elif "center_mm" in port:
        orig = np.asarray(port["center_mm"], dtype=np.float64).reshape(3) * 1e-3
    else:
        raise AttaError(
            "bad_freeze_port", "freeze_port missing 'origin' (or 'center')",
            path="freeze_ports", fix="include 'origin': [x, y, z] in metres",
        )

    if "radius" in port:
        radius = float(port["radius"])
    elif "radius_mm" in port:
        radius = float(port["radius_mm"]) * 1e-3
    else:
        raise AttaError(
            "bad_freeze_port", "freeze_port missing 'radius'",
            path="freeze_ports", fix="include positive 'radius' in metres",
        )
    if not math.isfinite(radius) or radius <= 0.0:
        raise AttaError("bad_freeze_port", "freeze_port radius must be > 0",
                        path="freeze_ports", fix="use positive radius")

    axis = None
    if port.get("axis") is not None:
        ax = np.asarray(port["axis"], dtype=np.float64).reshape(3)
        n = float(np.linalg.norm(ax))
        if n > 1e-12:
            axis = ax / n

    height = None
    if "height" in port and port["height"] is not None:
        height = float(port["height"])
    elif "height_mm" in port and port["height_mm"] is not None:
        height = float(port["height_mm"]) * 1e-3
    elif axis is not None:
        height = 2.0 * radius

    if "falloff" in port and port["falloff"] is not None:
        falloff = max(0.0, float(port["falloff"]))
    elif "falloff_mm" in port and port["falloff_mm"] is not None:
        falloff = max(0.0, float(port["falloff_mm"]) * 1e-3)
    else:
        falloff = max(0.25 * radius, 0.002)

    return {
        "origin": orig,
        "axis": axis,
        "radius": radius,
        "height": height,
        "falloff": falloff,
        "name": port.get("name"),
    }


def evaluate_freeze_mask(points_m: np.ndarray,
                         freeze_ports: Sequence[dict] | None) -> np.ndarray:
    """Evaluate smooth C2 Wendland protection mask ``M(p) in [0, 1]`` on 3D points (metres).

    Returns ``1.0`` inside any frozen port keepout zone (zero displacement allowed),
    smoothly transitioning via ``(1 - t)^4 * (4*t + 1)`` to ``0.0`` outside ``falloff``.
    """
    pts = np.asarray(points_m, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, 3)
    mask = np.zeros(len(pts), dtype=np.float64)
    if not freeze_ports:
        return mask

    for raw_port in freeze_ports:
        p = _parse_port(raw_port)
        rel = pts - p["origin"][None, :]
        r = p["radius"]
        ax = p["axis"]
        if ax is not None:
            hh = 0.5 * float(p["height"])
            z_proj = rel @ ax
            perp = rel - z_proj[:, None] * ax[None, :]
            r_perp = np.linalg.norm(perp, axis=1)
            dr = r_perp - r
            dz = np.abs(z_proj) - hh
            d_ext = np.hypot(np.maximum(dr, 0.0), np.maximum(dz, 0.0))
            d_int = np.minimum(np.maximum(dr, dz), 0.0)
            sd = d_ext + d_int
        else:
            sd = np.linalg.norm(rel, axis=1) - r

        falloff = p["falloff"]
        if falloff <= 1e-12:
            m_port = np.where(sd <= 0.0, 1.0, 0.0)
        else:
            t = np.clip(sd / falloff, 0.0, 1.0)
            # Wendland C2 compact-support kernel: M(0)=1, M'(0)=0, M(1)=0, M'(1)=0
            m_port = ((1.0 - t) ** 4) * (4.0 * t + 1.0)
        mask = np.maximum(mask, m_port)

    return np.clip(mask, 0.0, 1.0)


def _serialize_ports(freeze_ports: Sequence[dict] | None) -> list[dict]:
    if not freeze_ports:
        return []
    out = []
    for raw in freeze_ports:
        p = _parse_port(raw)
        rec: dict[str, Any] = {
            "origin": [round(float(x), 6) for x in p["origin"]],
            "radius": round(float(p["radius"]), 6),
            "falloff": round(float(p["falloff"]), 6),
        }
        if p["axis"] is not None:
            rec["axis"] = [round(float(x), 6) for x in p["axis"]]
        if p["height"] is not None:
            rec["height"] = round(float(p["height"]), 6)
        if p["name"] is not None:
            rec["name"] = str(p["name"])
        out.append(rec)
    return out


# --------------------------------------------------------------------------- #
# 1. Export Calibrated STM Sculpting Canvas
# --------------------------------------------------------------------------- #

def export_stm_canvas(
    mesh: M.Mesh,
    *,
    center: Sequence[float] | None = None,
    radius: float = 0.02,
    res: int = 256,
    out_png: str | Path | None = None,
    freeze_ports: Sequence[dict] | None = None,
    up_hint: Sequence[float] | None = None,
) -> dict:
    """Flatten a curved mesh ROI via STM Exponential Map into a calibrated 2D sculpting canvas.

    Parameters
    ----------
    mesh : atta.mesh.Mesh
        Target triangle mesh (metres).
    center : 3-sequence or None
        3D seed point in metres (projected to nearest surface point).
    radius : float
        Canvas half-extent in metres (stage covers ``[-radius, +radius]^2``).
    res : int
        Guide canvas resolution in pixels (default ``256``).
    out_png : str | Path | None
        Optional path to write the calibrated 2D guide PNG (surface shading,
        creases, mm grid, center crosshair, and red-hatched ``freeze_ports``).
    freeze_ports : sequence[dict] or None
        Optional keepout port regions to visualize and store in ``canvas_spec``.
    up_hint : 3-sequence or None
        Preferred ``+v`` orientation hint.
    """
    t0 = time.perf_counter()
    verts, _ = pmicro._validate_mesh(mesh)
    res_i = max(32, min(1024, int(res)))

    dem = pmicro.compute_discrete_exp_map(
        mesh, center=center, radius=radius, up_hint=up_hint, margin=1.25
    )
    roi_vids = dem["roi_vert_ids"]
    roi_verts = verts[roi_vids]
    local_faces = dem["local_faces"]
    uv = dem["uv"]
    roi_n = dem["normals"]
    r_m = float(dem["radius"])
    r_mm = r_m * 1000.0

    # Compute vertex curvature for crease visualization on the guide canvas
    curv = pmicro.compute_discrete_curvatures(mesh)
    roi_H = curv["H"][roi_vids]

    # Rasterize 3D positions (x, y, z), normals (nx, ny, nz), and curvature H into (u, v)
    attrs = [
        roi_verts[:, 0], roi_verts[:, 1], roi_verts[:, 2],
        roi_n[:, 0], roi_n[:, 1], roi_n[:, 2],
        roi_H,
    ]
    grids, cov = pmicro._rasterize_uv_attributes(uv, local_faces, attrs, r_m, res_i)
    pos_3d = np.stack([grids[0], grids[1], grids[2]], axis=-1)   # (res, res, 3)
    n_3d = np.stack([grids[3], grids[4], grids[5]], axis=-1)     # (res, res, 3)
    H_grid = grids[6]

    # Evaluate freeze_ports directly in 3D at every covered canvas pixel
    freeze_mask_2d = np.zeros((res_i, res_i), dtype=np.float64)
    freeze_regions_2d: list[dict] = []
    px_u_mm = np.linspace(-r_mm, r_mm, res_i)
    px_v_mm = np.linspace(r_mm, -r_mm, res_i)
    uu_mm, vv_mm = np.meshgrid(px_u_mm, px_v_mm)

    if freeze_ports and cov.any():
        cov_pts = pos_3d[cov]
        for pidx, raw_port in enumerate(freeze_ports):
            m_flat = evaluate_freeze_mask(cov_pts, [raw_port])
            m_2d = np.zeros((res_i, res_i), dtype=np.float64)
            m_2d[cov] = m_flat
            freeze_mask_2d = np.maximum(freeze_mask_2d, m_2d)
            inside = m_2d > 0.05
            if inside.any():
                u_in = uu_mm[inside]
                v_in = vv_mm[inside]
                freeze_regions_2d.append({
                    "port_index": pidx,
                    "name": raw_port.get("name"),
                    "u_min_mm": round(float(u_in.min()), 3),
                    "u_max_mm": round(float(u_in.max()), 3),
                    "v_min_mm": round(float(v_in.min()), 3),
                    "v_max_mm": round(float(v_in.max()), 3),
                    "center_uv_mm": [round(float(u_in.mean()), 3), round(float(v_in.mean()), 3)],
                    "pixel_coverage": round(float(inside.mean()), 4),
                })

    center_mm = [round(float(x) * 1000.0, 3) for x in dem["center"]]
    normal_list = [round(float(x), 6) for x in dem["normal"]]
    e1_list = [round(float(x), 6) for x in dem["e1"]]
    e2_list = [round(float(x), 6) for x in dem["e2"]]

    canvas_spec: dict[str, Any] = {
        "center_mm": center_mm,
        "normal": normal_list,
        "e1": e1_list,
        "e2": e2_list,
        "radius_mm": round(r_mm, 3),
        "res": res_i,
        "bounds_mm": [round(-r_mm, 3), round(r_mm, 3), round(-r_mm, 3), round(r_mm, 3)],
        "freeze_regions_2d": freeze_regions_2d,
        "freeze_ports": _serialize_ports(freeze_ports),
    }

    images_out: list[dict] = []
    if out_png is not None:
        out_path = Path(out_png)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        # Render underlying clay-neutral surface shading + crease highlights
        rgb = np.full((res_i, res_i, 3), 0.14, dtype=np.float64)
        if cov.any():
            n_cov = n_3d[cov]
            n_len = np.linalg.norm(n_cov, axis=1, keepdims=True)
            n_cov = n_cov / np.where(n_len > 1e-12, n_len, 1.0)
            # Light angled slightly from upper-left in the STM frame
            light_w = pmicro._normalize(
                -0.45 * dem["e1"] + 0.50 * dem["e2"] + 0.74 * dem["normal"]
            )
            ndotl = np.clip(n_cov @ light_w, 0.0, 1.0)
            h_cov = np.abs(H_grid[cov])
            h_p95 = max(float(np.percentile(h_cov, 95)), 1.0)
            crease_hi = np.clip((h_cov / h_p95 - 0.55) / 0.45, 0.0, 1.0)

            base_lum = 0.34 + 0.46 * ndotl
            # Subtle warm-neutral paper-clay shade with brighter crease ridges
            col = np.column_stack([
                base_lum * 0.96 + 0.18 * crease_hi,
                base_lum * 0.95 + 0.16 * crease_hi,
                base_lum * 0.98 + 0.10 * crease_hi,
            ])
            rgb[cov] = np.clip(col, 0.0, 1.0)

        # Overlay red diagonal-hatched freeze_ports keepout zones
        if freeze_mask_2d.any():
            rr_i, cc_i = np.meshgrid(np.arange(res_i), np.arange(res_i), indexing="ij")
            hatch = ((rr_i + cc_i) % 8) < 2
            f_core = freeze_mask_2d >= 0.95
            f_band = (freeze_mask_2d > 0.05) & ~f_core

            red_fill = np.array([0.86, 0.18, 0.18], dtype=np.float64)
            red_stripe = np.array([1.0, 0.42, 0.36], dtype=np.float64)
            alpha = np.where(f_core, np.where(hatch, 0.68, 0.34), np.where(f_band, 0.22 * freeze_mask_2d, 0.0))
            tint = np.where(hatch[..., None], red_stripe, red_fill)
            rgb = rgb * (1.0 - alpha[..., None]) + tint * alpha[..., None]

        img = Image.fromarray(np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8), mode="RGB")
        draw = ImageDraw.Draw(img)

        # Millimeter grid lines
        raw_step = max(r_mm / 4.0, 0.5)
        exp = math.floor(math.log10(raw_step))
        base = 10.0 ** exp
        grid_step_mm = base
        for m in (1.0, 2.0, 5.0, 10.0):
            if m * base >= raw_step * 0.8:
                grid_step_mm = m * base
                break

        def _uv_to_px(u_val: float, v_val: float) -> tuple[float, float]:
            x = (u_val + r_mm) / (2.0 * r_mm) * (res_i - 1)
            y = (r_mm - v_val) / (2.0 * r_mm) * (res_i - 1)
            return x, y

        k_max = int(math.floor(r_mm / grid_step_mm))
        for k in range(-k_max, k_max + 1):
            coord = k * grid_step_mm
            col_grid = (165, 195, 220) if k == 0 else (96, 106, 118)
            gx, _ = _uv_to_px(coord, 0.0)
            _, gy = _uv_to_px(0.0, coord)
            draw.line([(gx, 0), (gx, res_i - 1)], fill=col_grid, width=1)
            draw.line([(0, gy), (res_i - 1, gy)], fill=col_grid, width=1)

        # Circular ROI boundary & center crosshair
        draw.ellipse([1, 1, res_i - 2, res_i - 2], outline=(210, 220, 232), width=1)
        mid = (res_i - 1) * 0.5
        ch = max(6, res_i // 24)
        draw.line([(mid - ch, mid), (mid + ch, mid)], fill=(255, 235, 120), width=2)
        draw.line([(mid, mid - ch), (mid, mid + ch)], fill=(255, 235, 120), width=2)

        font = _load_font(10)
        hdr = f"STM Canvas R={r_mm:.1f}mm grid={grid_step_mm:g}mm"
        draw.rectangle([4, 4, min(res_i - 4, 12 + len(hdr) * 6), 19], fill=(16, 18, 22))
        draw.text((7, 6), hdr, fill=(235, 240, 248), font=font)

        img.save(out_path, format="PNG")
        images_out.append({
            "mode": "stm_canvas_guide",
            "path": str(out_path),
            "abs_path": str(out_path.resolve()),
            "width": res_i,
            "height": res_i,
        })

    return {
        "ok": True,
        "schema": CANVAS_EXPORT_SCHEMA,
        "canvas_spec": canvas_spec,
        "images": images_out,
        "ms": _ms(t0),
    }


# --------------------------------------------------------------------------- #
# 2. Vector 2D Stroke Rasterizer (Pure NumPy)
# --------------------------------------------------------------------------- #

def _profile_curve(d: np.ndarray, half_width: float, profile: str) -> np.ndarray:
    """Evaluate cross-sectional stroke profile in ``[0, 1]`` for distance ``d`` (mm)."""
    hw = max(float(half_width), 1e-6)
    t = np.clip(d / hw, 0.0, 1.0)
    p = str(profile or "round").strip().lower()
    if p in ("v", "v_groove", "linear", "sharp"):
        return 1.0 - t
    if p in ("u", "u_groove", "semi", "semicircle"):
        return np.sqrt(np.maximum(0.0, 1.0 - t * t))
    if p in ("flat", "bevel", "channel"):
        return np.clip((1.0 - t) / 0.25, 0.0, 1.0)
    # Default: "round" / "smooth" raised cosine
    return 0.5 * (1.0 + np.cos(math.pi * t))


def _stroke_path(st, op, idx):
    """Compile a line, polyline or sampled arc to consecutive segment ends."""
    if op == "line":
        if st.get("a") is None or st.get("b") is None:
            raise AttaError("bad_stroke", "line stroke requires 'a' and 'b'",
                            path=f"strokes[{idx}]", fix="provide a=[u0,v0], b=[u1,v1]")
        pts = np.asarray([st["a"], st["b"]], dtype=float)
    elif op == "arc":
        center = np.asarray(st.get("center", [0., 0.]), dtype=float)
        a0, a1 = float(st.get("start_deg", 0.)), float(st.get("end_deg", 180.))
        steps = max(8, math.ceil(abs(a1 - a0) / 4.))
        angle = np.deg2rad(np.linspace(a0, a1, steps + 1))
        pts = center + float(st.get("radius_mm", 5.)) * np.column_stack((np.cos(angle), np.sin(angle)))
    else:
        pts = np.asarray(st.get("points"), dtype=float)
        if pts.ndim == 2 and len(pts) >= 2 and st.get("closed"):
            pts = np.vstack((pts, pts[0]))
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 2 or not np.isfinite(pts).all():
        raise AttaError("bad_stroke", f"{op} requires at least two finite [u, v] points",
                        path=f"strokes[{idx}]", fix="pass points=[[u0,v0],[u1,v1],...]")
    return pts


def _capsule_distances(paths, widths, u, v):
    """Nearest centreline distance within each path's compact support.

    Pack the clipped stroke rectangles into one buffer. Expand only scanlines
    within a segment's radius, then only columns within its swept x interval
    on that scanline. Bound scratch memory independently of the segment count.
    """
    a = np.concatenate([p[:-1] for p in paths])
    b = np.concatenate([p[1:] for p in paths])
    owner = np.repeat(np.arange(len(paths)), [len(p) - 1 for p in paths])
    hw = np.asarray(widths)[owner]
    left = np.searchsorted(u, np.minimum(a[:, 0], b[:, 0]) - hw)
    right = np.searchsorted(u, np.maximum(a[:, 0], b[:, 0]) + hw, side="right")
    top = np.searchsorted(-v, -np.maximum(a[:, 1], b[:, 1]) - hw)
    bottom = np.searchsorted(-v, -np.minimum(a[:, 1], b[:, 1]) + hw, side="right")
    first = np.r_[0, np.cumsum([len(p) - 1 for p in paths])[:-1]]
    x0, y0 = np.minimum.reduceat(left, first), np.minimum.reduceat(top, first)
    w = np.maximum.reduceat(right, first) - x0
    h = np.maximum.reduceat(bottom, first) - y0
    ends = np.cumsum(w * h)
    starts = ends - w * h
    distances = np.full(ends[-1], np.inf)
    ax, ay = a.T
    dx, dy = (b - a).T
    length2 = dx * dx + dy * dy
    inv_dy = np.divide(1., dy, out=np.zeros_like(dy), where=dy != 0.)
    for seg, off in expanded_indices(bottom - top, 32768):
        row = top[seg] + off
        # Parameter range where the segment is within hw vertically.
        mid = (v[row] - ay[seg]) * inv_dy[seg]
        span = hw[seg] * np.abs(inv_dy[seg])
        x = ax[seg] + dx[seg] * np.clip(mid - span, 0., 1.)
        z = ax[seg] + dx[seg] * np.clip(mid + span, 0., 1.)
        lo = np.searchsorted(u, np.minimum(x, z) - hw[seg])
        hi = np.searchsorted(u, np.maximum(x, z) + hw[seg], side="right")
        flat = dy[seg] == 0.
        lo[flat], hi[flat] = left[seg[flat]], right[seg[flat]]
        lo = np.maximum(lo, left[seg])
        hi = np.minimum(hi, right[seg])
        for line, col in expanded_indices(np.maximum(hi - lo, 0), 131072):
            j, iy, ix = seg[line], row[line], lo[line] + col
            x, y = u[ix], v[iy]
            dot = (x - ax[j]) * dx[j] + (y - ay[j]) * dy[j]
            t = np.divide(dot, length2[j], out=np.zeros_like(dot), where=length2[j] > 1e-18)
            np.clip(t, 0., 1., out=t)
            dist = np.hypot(x - (ax[j] + t * dx[j]), y - (ay[j] + t * dy[j]))
            k = owner[j]
            target = starts[k] + (iy - y0[k]) * w[k] + ix - x0[k]
            np.minimum.at(distances, target, dist)
    for i, start in enumerate(starts):
        roi = np.s_[y0[i]:y0[i]+h[i], x0[i]:x0[i]+w[i]]
        yield roi, distances[start:ends[i]].reshape(h[i], w[i])


def _paint_paths(canvas, batch, u, v):
    paths, widths, styles = zip(*batch)
    for (roi, distance), half, (depth, profile, blend) in zip(
            _capsule_distances(paths, widths, u, v), widths, styles):
        delta = depth * _profile_curve(distance, half, profile)
        # Sequential compositing is significant, including the zero outside
        # a min/max layer, which can clear an earlier stroke of opposite sign.
        patch = _blend_layer(canvas[roi], delta, blend)
        if blend == "min":
            np.minimum(canvas, 0., out=canvas)
        elif blend == "max":
            np.maximum(canvas, 0., out=canvas)
        canvas[roi] = patch


def _polygon_inside(points, u, v):
    """Even-odd scanline fill with one toggle per ray/edge crossing."""
    a, b = points, np.roll(points, -1, axis=0)
    top = np.searchsorted(-v, -np.maximum(a[:, 1], b[:, 1]), side="right")
    end = np.searchsorted(-v, -np.minimum(a[:, 1], b[:, 1]), side="right")
    toggles = np.zeros((len(v), len(u) + 1), dtype=np.uint8)
    for seg, off in expanded_indices(end - top, 131072):
        row = top[seg] + off
        x, y = a[seg].T
        cross = (b[seg, 0] - x) * (v[row] - y) / (b[seg, 1] - y) + x
        np.bitwise_xor.at(toggles, (row, np.searchsorted(u, cross)), 1)
    rev = toggles[:, ::-1]
    np.bitwise_xor.accumulate(rev, axis=1, out=rev)
    return toggles[:, 1:].view(bool)


def _value_noise_2d(uu: np.ndarray, vv: np.ndarray, freq: float,
                    rng: np.random.Generator) -> np.ndarray:
    """Smooth bilinear-quintic 2D value noise in ``[-1, +1]`` (pure NumPy)."""
    x = uu * freq + float(rng.uniform(-100.0, 100.0))
    y = vv * freq + float(rng.uniform(-100.0, 100.0))
    ix = np.floor(x).astype(np.int64)
    iy = np.floor(y).astype(np.int64)
    fx = x - ix
    fy = y - iy
    # Quintic Perlin fade
    ux = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
    uy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)

    # Deterministic integer hash table (256-periodic permutation)
    perm = rng.permutation(256).astype(np.int64)
    vals = rng.uniform(-1.0, 1.0, size=256)

    def _h(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
        return vals[perm[(perm[gx & 255] + (gy & 255)) & 255]]

    n00 = _h(ix, iy)
    n10 = _h(ix + 1, iy)
    n01 = _h(ix, iy + 1)
    n11 = _h(ix + 1, iy + 1)
    nx0 = n00 * (1.0 - ux) + n10 * ux
    nx1 = n01 * (1.0 - ux) + n11 * ux
    return nx0 * (1.0 - uy) + nx1 * uy


def _worley_noise_2d(uu: np.ndarray, vv: np.ndarray, scale_mm: float,
                     rng: np.random.Generator) -> np.ndarray:
    """2D Worley/Voronoi cellular distance field normalized to ``[-1, +1]``."""
    s = max(float(scale_mm), 1e-3)
    x = uu / s
    y = vv / s
    ix = np.floor(x).astype(np.int64)
    iy = np.floor(y).astype(np.int64)

    perm = rng.permutation(256).astype(np.int64)
    jx_tbl = rng.uniform(0.1, 0.9, size=256)
    jy_tbl = rng.uniform(0.1, 0.9, size=256)

    d1 = np.full_like(x, 1e9, dtype=np.float64)
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            cx = ix + ox
            cy = iy + oy
            h = perm[(perm[cx & 255] + (cy & 255)) & 255]
            px = cx + jx_tbl[h]
            py = cy + jy_tbl[h]
            dist = np.hypot(x - px, y - py)
            d1 = np.minimum(d1, dist)
    # Map typical F1 in [0, 0.9] -> [-1, +1] (cells form raised domes or pitted scales)
    return np.clip(1.0 - 2.2 * d1, -1.0, 1.0)


def _blend_layer(canvas: np.ndarray, delta: np.ndarray, blend: str) -> np.ndarray:
    b = str(blend or "add").strip().lower()
    if b == "min":
        return np.minimum(canvas, delta)
    if b == "max":
        return np.maximum(canvas, delta)
    if b == "replace":
        return np.where(np.abs(delta) > 1e-7, delta, canvas)
    if b == "max_abs":
        return np.where(np.abs(delta) > np.abs(canvas), delta, canvas)
    return canvas + delta


def rasterize_2d_strokes(
    strokes: Sequence[dict],
    *,
    res: int = 256,
    radius_mm: float = 20.0,
    clamp: bool = True,
) -> np.ndarray:
    """Rasterize declarative 2D vector commands in mm onto a ``float32`` heightmap.

    Coordinates span ``u in [-radius_mm, +radius_mm]`` (left -> right) and
    ``v in [+radius_mm, -radius_mm]`` (top -> bottom), matching ``stm_scan`` and
    ``export_stm_canvas``.

    Supported ops: ``line``, ``polyline``, ``arc``, ``circle``, ``rect``,
    ``polygon``, ``noise``.
    """
    res_i = max(8, min(2048, int(res)))
    r_mm = float(radius_mm)
    if not math.isfinite(r_mm) or r_mm <= 0.0:
        raise AttaError("bad_arg", "radius_mm must be finite and > 0",
                        path="radius_mm", fix="pass positive radius_mm")

    u_lin = np.linspace(-r_mm, r_mm, res_i, dtype=np.float64)
    v_lin = np.linspace(r_mm, -r_mm, res_i, dtype=np.float64)
    uu, vv = np.broadcast_arrays(u_lin[None, :], v_lin[:, None])
    px_mm = (2.0 * r_mm) / max(1, res_i - 1)
    canvas = np.zeros((res_i, res_i), dtype=np.float64)
    batch = []
    batch_limit = max(1, 1048576 // canvas.size)
    for idx, st in enumerate(strokes or ()):
        if not isinstance(st, dict):
            raise AttaError("bad_stroke", f"stroke[{idx}] must be a dict",
                            path=f"strokes[{idx}]", fix="pass {'op': 'line', ...}")
        op = str(st.get("op", "")).strip().lower()
        depth = float(st.get("depth", -1.0))
        blend = str(st.get("blend", "add")).strip().lower()
        if op in ("line", "polyline", "arc"):
            pts = _stroke_path(st, op, idx)
            half = max(.5 * float(st.get("width_mm", 2.)), 1e-6)
            batch.append((pts, half, (depth, str(st.get("profile", "round")), blend)))
            if len(batch) >= batch_limit:
                _paint_paths(canvas, batch, u_lin, v_lin)
                batch.clear()
            continue

        if batch:
            _paint_paths(canvas, batch, u_lin, v_lin)
            batch.clear()
        if op == "circle":
            c = st.get("center", [0.0, 0.0])
            rad = float(st.get("radius_mm", 5.0))
            ring_w = st.get("ring_width_mm")
            softness = max(0.0, min(1.0, float(st.get("softness", 0.3))))
            dist = np.hypot(uu - float(c[0]), vv - float(c[1]))
            if ring_w is not None and float(ring_w) > 0.0:
                d_ring = np.abs(dist - rad)
                prof = _profile_curve(d_ring, 0.5 * float(ring_w), str(st.get("profile", "round")))
            else:
                sd = dist - rad
                band = max(softness * rad, px_mm)
                t = np.clip(-sd / band, 0.0, 1.0)
                prof = t * t * (3.0 - 2.0 * t)
            delta = depth * prof
            canvas = _blend_layer(canvas, delta, blend)

        elif op == "rect":
            c = st.get("center", [0.0, 0.0])
            size = st.get("size_mm", [6.0, 6.0])
            ang = math.radians(float(st.get("angle_deg", 0.0)))
            round_r = max(0.0, float(st.get("round_mm", 0.0)))
            softness = max(0.0, min(1.0, float(st.get("softness", 0.15))))
            hw = max(0.5 * float(size[0]), 1e-6)
            hh = max(0.5 * float(size[1]), 1e-6)
            rr = min(round_r, hw, hh)
            du = uu - float(c[0])
            dv = vv - float(c[1])
            ca, sa = math.cos(ang), math.sin(ang)
            lu = ca * du + sa * dv
            lv = -sa * du + ca * dv
            qx = np.abs(lu) - (hw - rr)
            qy = np.abs(lv) - (hh - rr)
            sd = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) + np.minimum(np.maximum(qx, qy), 0.0) - rr
            band = max(softness * min(hw, hh), px_mm)
            t = np.clip(-sd / band, 0.0, 1.0)
            prof = t * t * (3.0 - 2.0 * t)
            delta = depth * prof
            canvas = _blend_layer(canvas, delta, blend)

        elif op == "polygon":
            pts = np.asarray(st.get("points", []), dtype=np.float64)
            if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
                raise AttaError("bad_stroke", "polygon requires >= 3 [u, v] points",
                                path=f"strokes[{idx}]", fix="pass points=[[u0,v0], ...]")
            softness = max(0.0, min(1.0, float(st.get("softness", 0.2))))
            span = max(float(np.linalg.norm(np.ptp(pts, axis=0))) * 0.25, px_mm)
            band = max(softness * span, px_mm)
            inside = _polygon_inside(pts, u_lin, v_lin)
            path = np.vstack((pts, pts[0]))
            roi, distance = next(_capsule_distances([path], [band], u_lin, v_lin))
            t = np.zeros_like(canvas)
            t[roi] = np.where(inside[roi], np.minimum(distance / band, 1.), 0.)
            prof = t * t * (3.0 - 2.0 * t)
            delta = depth * prof
            canvas = _blend_layer(canvas, delta, blend)

        elif op == "noise":
            kind = str(st.get("kind", "fbm")).strip().lower()
            scale_mm = max(float(st.get("scale_mm", 4.0)), 0.1)
            seed = int(st.get("seed", 0))
            octaves = max(1, min(6, int(st.get("octaves", 4))))
            rng = np.random.default_rng(seed)

            if kind == "fbm":
                acc = np.zeros((res_i, res_i), dtype=np.float64)
                amp = 1.0
                norm_a = 0.0
                freq = 1.0 / scale_mm
                for _ in range(octaves):
                    acc += amp * _value_noise_2d(uu, vv, freq, rng)
                    norm_a += amp
                    amp *= 0.5
                    freq *= 2.03
                n_val = acc / max(norm_a, 1e-9)
            elif kind == "ridged":
                acc = np.zeros((res_i, res_i), dtype=np.float64)
                amp = 1.0
                norm_a = 0.0
                freq = 1.0 / scale_mm
                for _ in range(octaves):
                    v = 1.0 - np.abs(_value_noise_2d(uu, vv, freq, rng))
                    acc += amp * (v * v)
                    norm_a += amp
                    amp *= 0.5
                    freq *= 2.05
                n_val = (acc / max(norm_a, 1e-9)) * 2.0 - 1.0
            elif kind == "worley":
                n_val = _worley_noise_2d(uu, vv, scale_mm, rng)
            else:
                raise AttaError(
                    "bad_stroke", f"unknown noise kind {kind!r} (expected fbm, ridged, worley)",
                    path=f"strokes[{idx}].kind", fix="use kind='fbm', 'ridged', or 'worley'",
                )
            delta = depth * n_val
            canvas = _blend_layer(canvas, delta, blend)

        else:
            raise AttaError(
                "bad_stroke",
                f"unknown stroke op {op!r} (expected line, polyline, arc, circle, rect, polygon, noise)",
                path=f"strokes[{idx}].op",
                fix="use a supported 2D canvas stroke op",
            )

    if batch:
        _paint_paths(canvas, batch, u_lin, v_lin)
    if clamp:
        np.clip(canvas, -1., 1., out=canvas)
    return canvas.astype(np.float32)


# --------------------------------------------------------------------------- #
# 3. Unified Heightmap / VDM Loader
# --------------------------------------------------------------------------- #

def load_heightmap_or_vdm(
    source: str | Path | np.ndarray | Sequence[Any],
    *,
    res: int | None = None,
    radius_mm: float = 20.0,
    vdm: bool = False,
) -> tuple[np.ndarray, bool]:
    """Load a 2D heightmap ``(H, W)`` or 3-channel tangent-space VDM ``(H, W, 3)``.

    Values are normalized to ``float32`` in ``[-1.0, +1.0]``. Accepts:
    - Image file path (PNG/etc.; grayscale -> heightmap, RGB with ``vdm=True`` -> VDM)
    - 2D or 3D ``np.ndarray`` or nested numeric list
    - Declarative vector ``strokes`` list (``list[dict]``)
    """
    if isinstance(source, (str, Path)):
        p = Path(source)
        if not p.is_file():
            raise AttaError(
                "file_not_found", f"canvas source image not found: {p}",
                path="source", fix="pass an existing PNG path, numpy array, or strokes list",
            )
        img = Image.open(p)
        if res is not None:
            r_i = max(8, int(res))
            img = img.resize((r_i, r_i), resample=Image.Resampling.BILINEAR)
        if vdm:
            arr = np.asarray(img.convert("RGB"), dtype=np.float32)
            arr = (arr / 127.5) - 1.0
            return np.clip(arr, -1.0, 1.0), True
        if img.mode in ("I;16", "I;16B", "I;16L", "I"):
            arr = np.asarray(img, dtype=np.float32)
            arr = (arr / 32767.5) - 1.0
        else:
            arr = np.asarray(img.convert("L"), dtype=np.float32)
            arr = (arr / 127.5) - 1.0
        return np.clip(arr, -1.0, 1.0), False

    if isinstance(source, (list, tuple)) and (len(source) == 0 or isinstance(source[0], dict)):
        r_i = int(res) if res is not None else 256
        hmap = rasterize_2d_strokes(source, res=r_i, radius_mm=radius_mm)
        return hmap, False

    try:
        arr = np.asarray(source, dtype=np.float32)
    except Exception as exc:
        raise AttaError(
            "bad_canvas_source", f"cannot interpret canvas source: {exc}",
            path="source", fix="pass a PNG path, 2D/3D array, or list of stroke dicts",
        ) from exc

    if arr.ndim == 2:
        if arr.size == 0:
            raise AttaError("bad_canvas_source", "heightmap array is empty", path="source")
        if float(arr.max()) > 1.5 and float(arr.min()) >= 0.0:
            arr = (arr / 127.5) - 1.0
        if res is not None and (arr.shape[0] != int(res) or arr.shape[1] != int(res)):
            r_i = max(8, int(res))
            im = Image.fromarray(np.clip((arr * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8), mode="L")
            im = im.resize((r_i, r_i), resample=Image.Resampling.BILINEAR)
            arr = (np.asarray(im, dtype=np.float32) / 127.5) - 1.0
        return arr.astype(np.float32), False

    if arr.ndim == 3 and arr.shape[2] == 3:
        if float(arr.max()) > 1.5 and float(arr.min()) >= 0.0:
            arr = (arr / 127.5) - 1.0
        return arr.astype(np.float32), True

    raise AttaError(
        "bad_canvas_source",
        f"unsupported canvas array shape {arr.shape} (expected (H, W) or (H, W, 3))",
        path="source",
        fix="pass a 2D heightmap, 3-channel VDM, PNG path, or strokes list",
    )


# --------------------------------------------------------------------------- #
# 4. Crack-Free Adaptive Local 1-2-3 Red-Green Triangle Subdivision
# --------------------------------------------------------------------------- #

def _subdivide_roi_red_green(
    mesh: M.Mesh,
    center_m: np.ndarray,
    roi_radius_m: float,
    max_edge_m: float,
    *,
    max_passes: int = 8,
    max_verts: int = 60_000,
) -> tuple[M.Mesh, int]:
    """Adaptive local crack-free 1-2-3 Red-Green subdivision strictly inside ROI.

    Guarantees closed, manifold, consistently-oriented topology with ZERO
    T-junctions by making edge splits a pure function of undirected edge keys.
    Returns ``(refined_mesh, n_verts_added)``.
    """
    verts, faces = mesh.verts, mesh.faces
    orig_nv = len(verts)
    c = np.asarray(center_m, dtype=np.float64).reshape(3)
    r_sub = float(roi_radius_m)
    r_sub2 = r_sub * r_sub
    max_e2 = max(float(max_edge_m), 1e-5) ** 2

    for _ in range(max_passes):
        nv = len(verts)
        if nv >= max_verts:
            break
        # Reject faces whose three vertices are outside the same box plane.
        # A six-bit code per vertex avoids gathering all triangle coordinates.
        x, y, z = verts.T
        lo, hi = c - r_sub, c + r_sub
        code = ((x < lo[0]).astype(np.uint8) | ((x > hi[0]).astype(np.uint8) << 1)
                | ((y < lo[1]).astype(np.uint8) << 2) | ((y > hi[1]).astype(np.uint8) << 3)
                | ((z < lo[2]).astype(np.uint8) << 4) | ((z > hi[2]).astype(np.uint8) << 5))
        i, j, k = faces.T
        candidates = faces[(code[i] & code[j] & code[k]) == 0]
        if not len(candidates):
            break
        a, b, d = verts[candidates.T]
        ab, bd, da = b - a, d - b, a - d
        long = np.column_stack((np.einsum("ij,ij->i", ab, ab),
                                np.einsum("ij,ij->i", bd, bd),
                                np.einsum("ij,ij->i", da, da))) > max_e2
        active = np.flatnonzero(long.any(axis=1))
        if not len(active):
            break
        # Only long-edge candidates need the exact sphere/triangle test.
        _, dist2, _ = pmicro._closest_point_on_triangles_vec(
            np.broadcast_to(c, (len(active), 3)), a[active], b[active], d[active])
        active = active[dist2 <= r_sub2]
        if not len(active):
            break
        row, col = np.nonzero(long[active])
        ids = active[row]
        u, v = candidates[ids, col], candidates[ids, (col + 1) % 3]
        split_keys = np.unique(np.minimum(u, v) * nv + np.maximum(u, v))
        if nv + len(split_keys) > max_verts:
            break

        u, v = np.divmod(split_keys, nv)
        verts = np.vstack((verts, .5 * (verts[u] + verts[v])))
        # Propagate each split to *all* incident faces, even outside the ROI.
        # An edge with either endpoint unmarked cannot be a split edge.
        marked = np.zeros(nv, dtype=bool)
        marked[u] = marked[v] = True
        eligible = marked[faces]
        row, col = np.nonzero(eligible & eligible[:, [1, 2, 0]])
        u, v = faces[row, col], faces[row, (col + 1) % 3]
        keys = np.minimum(u, v) * nv + np.maximum(u, v)
        pos = np.minimum(np.searchsorted(split_keys, keys), len(split_keys) - 1)
        found = split_keys[pos] == keys
        mids = np.full_like(faces, -1)
        mids[row[found], col[found]] = nv + pos[found]
        m0, m1, m2 = mids.T
        s0, s1, s2 = m0 >= 0, m1 >= 0, m2 >= 0
        n_split = s0.astype(np.int8) + s1 + s2
        new_face_parts: list[np.ndarray] = []

        # Case 0: Untouched triangles
        k0 = n_split == 0
        if k0.any():
            new_face_parts.append(faces[k0])

        # Case 3: Red 1-to-4 split
        k3 = n_split == 3
        if k3.any():
            f3 = faces[k3]
            a3, b3, c3 = f3[:, 0], f3[:, 1], f3[:, 2]
            x0, x1, x2 = m0[k3], m1[k3], m2[k3]
            new_face_parts.append(np.column_stack([a3, x0, x2]))
            new_face_parts.append(np.column_stack([x0, b3, x1]))
            new_face_parts.append(np.column_stack([x2, x1, c3]))
            new_face_parts.append(np.column_stack([x0, x1, x2]))

        # Rotate green triangles cyclically to put the split edge first
        # (one split), or the unsplit edge opposite vertex a (two splits).
        one = np.flatnonzero(n_split == 1)
        if len(one):
            j = np.argmax(mids[one] >= 0, axis=1)
            a1 = faces[one, j]
            b1 = faces[one, (j + 1) % 3]
            c1 = faces[one, (j + 2) % 3]
            xm = mids[one, j]
            new_face_parts.append(np.column_stack([a1, xm, c1]))
            new_face_parts.append(np.column_stack([xm, b1, c1]))

        two = np.flatnonzero(n_split == 2)
        if len(two):
            j = np.argmin(mids[two], axis=1)
            a2 = faces[two, (j + 2) % 3]
            b2 = faces[two, j]
            c2 = faces[two, (j + 1) % 3]
            mab = mids[two, (j + 2) % 3]
            mca = mids[two, (j + 1) % 3]

            # Tip triangle (a2, mab, mca)
            new_face_parts.append(np.column_stack([a2, mab, mca]))

            # Split quad (mab, b2, c2, mca) along shorter diagonal
            d_mc = np.sum((verts[mab] - verts[c2]) ** 2, axis=1)
            d_bm = np.sum((verts[b2] - verts[mca]) ** 2, axis=1)
            use_mc = d_mc <= d_bm
            if use_mc.any():
                new_face_parts.append(np.column_stack([mab[use_mc], b2[use_mc], c2[use_mc]]))
                new_face_parts.append(np.column_stack([mab[use_mc], c2[use_mc], mca[use_mc]]))
            use_bm = ~use_mc
            if use_bm.any():
                new_face_parts.append(np.column_stack([mab[use_bm], b2[use_bm], mca[use_bm]]))
                new_face_parts.append(np.column_stack([b2[use_bm], c2[use_bm], mca[use_bm]]))

        faces = np.vstack(new_face_parts)

    refined = mesh.copy() if len(verts) == orig_nv else M.Mesh(verts, faces, dict(mesh.meta))
    return refined, int(len(verts) - orig_nv)


def _bilinear_sample(grid: np.ndarray, u_norm: np.ndarray, v_norm: np.ndarray) -> np.ndarray:
    """Bilinear sample ``grid`` ``(H, W)`` or ``(H, W, C)`` for ``u_norm, v_norm in [-1, 1]``."""
    h, w = grid.shape[0], grid.shape[1]
    col_f = np.clip((u_norm + 1.0) * 0.5 * (w - 1), 0.0, w - 1.0)
    row_f = np.clip((1.0 - v_norm) * 0.5 * (h - 1), 0.0, h - 1.0)

    c0 = np.floor(col_f).astype(np.int64)
    r0 = np.floor(row_f).astype(np.int64)
    c1 = np.minimum(c0 + 1, w - 1)
    r1 = np.minimum(r0 + 1, h - 1)

    wc = col_f - c0
    wr = row_f - r0
    if grid.ndim == 3:
        wc = wc[:, None]
        wr = wr[:, None]

    v00 = grid[r0, c0]
    v10 = grid[r0, c1]
    v01 = grid[r1, c0]
    v11 = grid[r1, c1]
    top = v00 * (1.0 - wc) + v10 * wc
    bot = v01 * (1.0 - wc) + v11 * wc
    return top * (1.0 - wr) + bot * wr


# --------------------------------------------------------------------------- #
# 5. Apply 2D Heightmap / VDM Back to 3D Mesh
# --------------------------------------------------------------------------- #

def apply_canvas_to_mesh(
    mesh: M.Mesh,
    canvas_spec: dict,
    source: str | Path | np.ndarray | Sequence[Any],
    *,
    depth_mm: float = 2.0,
    mode: str = "mesh",
    vdm: bool = False,
    max_edge_mm: float | None = None,
    freeze_ports: Sequence[dict] | None = None,
    edge_falloff: float = 0.15,
) -> tuple[M.Mesh, dict]:
    """Project a 2D heightmap, vector strokes, or RGB VDM back onto a 3D curved mesh.

    Parameters
    ----------
    mesh : atta.mesh.Mesh
        Base triangle mesh (metres).
    canvas_spec : dict
        Stage metadata returned by ``export_stm_canvas`` or ``stm_scan["canvas_frame"]``
        containing ``center_mm``, ``normal``, ``e1``, ``e2``, ``radius_mm``.
    source : str | Path | np.ndarray | list[dict]
        PNG file path, 2D/3D numeric array, or declarative 2D vector ``strokes``.
    depth_mm : float
        Maximum displacement amplitude (mm) corresponding to heightmap value ``+/-1.0``.
    mode : {"mesh", "sdf"}
        ``"mesh"`` runs adaptive local crack-free Red-Green refinement + DEM
        displacement in pure NumPy. ``"sdf"`` lazily delegates to ``atta.sculpt``.
    vdm : bool
        Set ``True`` to treat a 3-channel RGB PNG/array as a tangent-space
        Vector Displacement Map ``(dx*t_u + dy*t_v + dz*n)``.
    max_edge_mm : float or None
        Target maximum edge length (mm) inside the STM ROI during refinement
        (defaults to ``radius_mm / 18.0``).
    freeze_ports : sequence[dict] or None
        Optional protected port zones (merged with any in ``canvas_spec``).
        Vertices inside frozen ports receive strictly ZERO displacement.
    edge_falloff : float
        Fraction of canvas radius at outer boundary smoothly faded to 0
        (default ``0.15``).

    Returns
    -------
    tuple[atta.mesh.Mesh, dict]
        ``(sculpted_mesh, report)`` with honest displacement and topology telemetry.
    """
    t0 = time.perf_counter()
    pmicro._validate_mesh(mesh)

    if not isinstance(canvas_spec, dict):
        raise AttaError("bad_arg", "canvas_spec must be a dict", path="canvas_spec",
                        fix="pass output of export_stm_canvas()['canvas_spec'] or stm_scan()['canvas_frame']")

    # Support passing either full export_stm_canvas() dict or inner canvas_spec dict
    spec = canvas_spec.get("canvas_spec", canvas_spec)
    if "center_mm" not in spec or "radius_mm" not in spec:
        raise AttaError(
            "bad_arg", "canvas_spec missing 'center_mm' or 'radius_mm'",
            path="canvas_spec", fix="pass canvas_spec from export_stm_canvas or stm_scan",
        )

    center_m = np.asarray(spec["center_mm"], dtype=np.float64).reshape(3) * 1e-3
    radius_mm = float(spec["radius_mm"])
    radius_m = radius_mm * 1e-3
    if not math.isfinite(radius_m) or radius_m <= 0.0:
        raise AttaError("bad_arg", "canvas_spec.radius_mm must be > 0", path="canvas_spec.radius_mm")

    frame = None
    if all(k in spec for k in ("e1", "e2", "normal")):
        frame = (spec["e1"], spec["e2"], spec["normal"])

    # Merge freeze_ports from canvas_spec and explicit argument
    merged_ports: list[dict] = []
    if spec.get("freeze_ports"):
        merged_ports.extend(spec["freeze_ports"])
    if freeze_ports:
        merged_ports.extend(freeze_ports)

    grid_res = int(spec.get("res", 256))
    field, is_vdm = load_heightmap_or_vdm(
        source, res=grid_res if isinstance(source, (list, tuple)) else None,
        radius_mm=radius_mm, vdm=bool(vdm),
    )

    mode_key = str(mode or "mesh").strip().lower()
    if mode_key == "sdf":
        return _apply_canvas_sdf(
            mesh, spec, field, is_vdm=is_vdm, depth_mm=float(depth_mm),
            freeze_ports=merged_ports, edge_falloff=float(edge_falloff), t0=t0,
        )
    if mode_key != "mesh":
        raise AttaError(
            "bad_arg", f"unknown mode {mode!r} (expected 'mesh' or 'sdf')",
            path="mode", fix="use mode='mesh' or mode='sdf'",
        )

    # Adaptive local crack-free Red-Green subdivision strictly inside ROI
    target_edge_mm = float(max_edge_mm) if max_edge_mm is not None else max(radius_mm / 18.0, 0.25)
    if not math.isfinite(target_edge_mm) or target_edge_mm <= 0.0:
        raise AttaError("bad_arg", "max_edge_mm must be > 0", path="max_edge_mm")

    refined, n_added = _subdivide_roi_red_green(
        mesh, center_m, radius_m * 1.15, target_edge_mm * 1e-3
    )

    # Discrete Exponential Map on refined mesh locked to exact canvas frame
    dem = pmicro.compute_discrete_exp_map(
        refined, center=center_m, radius=radius_m, margin=1.18,
        frame=frame, smooth_transport_iters=1,
    )
    roi_vids = dem["roi_vert_ids"]
    uv = dem["uv"]
    t_u = dem["t_u"]
    t_v = dem["t_v"]
    v_n = dem["normals"]

    new_verts = refined.verts.copy()

    r_uv = np.hypot(uv[:, 0], uv[:, 1])
    in_disk = r_uv <= radius_m
    idx_in = np.nonzero(in_disk)[0]

    max_disp_mm = 0.0
    min_disp_mm = 0.0
    rms_disp_mm = 0.0
    port_protected_verts = 0

    if len(idx_in) > 0:
        u_norm = uv[idx_in, 0] / radius_m
        v_norm = uv[idx_in, 1] / radius_m
        r_norm = r_uv[idx_in] / radius_m

        # Smooth C1 circular edge falloff
        ef = max(0.0, min(0.95, float(edge_falloff)))
        if ef > 1e-6:
            r_start = 1.0 - ef
            t_fade = np.clip((r_norm - r_start) / ef, 0.0, 1.0)
            fade = 1.0 - (t_fade * t_fade * (3.0 - 2.0 * t_fade))
        else:
            fade = np.ones_like(r_norm)

        # Exact freeze_ports protection (M=1 => strictly 0.0 displacement)
        active_ids = roi_vids[idx_in]
        weight = fade
        if merged_ports:
            freeze_m = evaluate_freeze_mask(new_verts[active_ids], merged_ports)
            port_protected_verts = int(np.count_nonzero(freeze_m > 1e-6))
            weight *= 1.0 - freeze_m
            weight[freeze_m >= 1.0 - 1e-12] = 0.

        depth_m = float(depth_mm) * 1e-3
        # Float64 interpolation weights promote just the sampled pixels.
        sampled = _bilinear_sample(field, u_norm, v_norm)
        normals = v_n[idx_in]
        if is_vdm:
            # Tangent-space vector displacement: dx*t_u + dy*t_v + dz*n
            scale_v = (depth_m * weight)[:, None]
            disp_vec = scale_v * (
                sampled[:, 0:1] * t_u[idx_in]
                + sampled[:, 1:2] * t_v[idx_in]
                + sampled[:, 2:3] * normals
            )
            signed_disp_mm = np.einsum("ij,ij->i", disp_vec, normals) * 1000.0
        else:
            signed_disp_m = sampled * depth_m * weight
            disp_vec = signed_disp_m[:, None] * normals
            signed_disp_mm = signed_disp_m * 1000.0

        new_verts[active_ids] += disp_vec
        max_disp_mm = float(signed_disp_mm.max())
        min_disp_mm = float(signed_disp_mm.min())
        rms_disp_mm = float(np.sqrt(np.mean(signed_disp_mm ** 2)))

    sculpted = M.Mesh(new_verts, refined.faces, dict(mesh.meta))
    topo = M.topology(sculpted)
    report = {
        "ok": True,
        "mode": "mesh",
        "vdm": bool(is_vdm),
        "roi_verts_refined": int(n_added),
        "roi_verts_active": int(len(idx_in)),
        "max_disp_mm": round(max_disp_mm, 4),
        "min_disp_mm": round(min_disp_mm, 4),
        "rms_disp_mm": round(rms_disp_mm, 4),
        "port_protected_verts": int(port_protected_verts),
        "watertight": bool(topo["closed"]),
        "n_verts": int(topo["n_vertices"]),
        "n_tris": int(topo["n_tris"]),
        "ms": _ms(t0),
    }
    return sculpted, report


def _apply_canvas_sdf(
    mesh: M.Mesh,
    spec: dict,
    field: np.ndarray,
    *,
    is_vdm: bool,
    depth_mm: float,
    freeze_ports: Sequence[dict],
    edge_falloff: float,
    t0: float,
) -> tuple[M.Mesh, dict]:
    """Lazy-import bridge to ``atta.sculpt`` SparseBrickSDF ``relief_2d`` op."""
    try:
        import importlib
        S = importlib.import_module("atta.sculpt")
        if S is None:
            raise ImportError("atta.sculpt is disabled")
    except ImportError as exc:
        raise AttaError(
            "sculpt_unavailable",
            "mode='sdf' requires atta.sculpt (not available in this installation)",
            path="mode",
            fix="use mode='mesh' for pure-NumPy adaptive surface displacement",
        ) from exc

    center_m = np.asarray(spec["center_mm"], dtype=np.float64) * 1e-3
    radius_m = float(spec["radius_mm"]) * 1e-3
    depth_m = float(depth_mm) * 1e-3
    pad = radius_m + abs(depth_m) * 2.0
    roi_bbox = [
        (center_m - pad).tolist(),
        (center_m + pad).tolist(),
    ]
    voxel_size = max(radius_m / 20.0, 0.0008)

    op_spec = {
        "op": "relief_2d",
        "heightmap": field,
        "mapping": "tangent_frame",
        "origin": center_m.tolist(),
        "u_axis": spec.get("e1", [1.0, 0.0, 0.0]),
        "v_axis": spec.get("e2", [0.0, 1.0, 0.0]),
        "normal": spec.get("normal", [0.0, 0.0, 1.0]),
        "size_u": 2.0 * radius_m,
        "size_v": 2.0 * radius_m,
        "depth": depth_m,
        "edge_falloff": float(edge_falloff),
    }
    res = S.sculpt_mesh_roi(
        mesh,
        [op_spec],
        voxel_size=voxel_size,
        roi_bbox=roi_bbox,
        freeze_ports=freeze_ports,
    )
    sculpted = res["mesh"]
    topo = M.topology(sculpted)
    report = {
        "ok": True,
        "mode": "sdf",
        "vdm": bool(is_vdm),
        "voxel_size_mm": round(voxel_size * 1000.0, 4),
        "watertight": bool(topo["closed"]),
        "n_verts": int(topo["n_vertices"]),
        "n_tris": int(topo["n_tris"]),
        "sculpt": res.get("info"),
        "ms": _ms(t0),
    }
    return sculpted, report
