# -*- coding: utf-8 -*-
"""Independent lightweight pure-NumPy + PIL preview rasterizer (gauss-core).

Zero Blender, zero GPU, zero SciPy, zero ``perception_micro``.
Produces crisp inspection PNGs in milliseconds via a two-tier vectorized
barycentric z-buffer with deferred shading and crease-split vertex normals.
"""

from __future__ import annotations

import math
import tempfile
import time
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .. import mesh as mesh_mod
from .._raster import depth_winners, expanded_indices, face_and_corner_normals
from ..errors import AttaError

__all__ = ["PREVIEW_MODES", "render_preview"]

PREVIEW_MODES: tuple[str, ...] = ("quad", "lit", "zebra", "curvature", "normal", "depth", "matcap")

_CAM_DIRS: dict[str, tuple[float, float, float]] = {
    "iso": (0.68, -0.78, 0.60), "iso_l": (-0.68, -0.78, 0.60),
    "front": (0.0, -1.0, 0.0), "back": (0.0, 1.0, 0.0),
    "right": (1.0, 0.0, 0.0), "left": (-1.0, 0.0, 0.0),
    "top": (0.0, 0.0, 1.0), "bottom": (0.0, 0.0, -1.0),
}
_SINGLE_CLAY_RGB = np.array([0.81, 0.78, 0.73], dtype=np.float32)
_ASSEMBLY_PALETTE = np.array([
    [0.34, 0.50, 0.67], [0.78, 0.56, 0.34], [0.68, 0.71, 0.74], [0.35, 0.60, 0.56],
    [0.74, 0.42, 0.38], [0.48, 0.46, 0.64], [0.64, 0.66, 0.42], [0.44, 0.47, 0.52],
], dtype=np.float32)
_CURV_T = np.array([-1.0, -0.38, 0.0, 0.38, 1.0], dtype=np.float32)
_CURV_RGB = np.array([
    [0.05, 0.72, 0.78], [0.24, 0.56, 0.76], [0.45, 0.50, 0.58],
    [0.93, 0.66, 0.22], [0.86, 0.19, 0.16],
], dtype=np.float32)


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n > 1e-18, n, 1.0)


def _camera_basis(view: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vdir = _unit(np.asarray(_CAM_DIRS.get(str(view or "iso").strip().lower(), _CAM_DIRS["iso"]), dtype=np.float64))
    ref = np.array([0.0, 1.0 if vdir[2] >= 0.0 else -1.0, 0.0] if abs(float(vdir[2])) > 0.99 else [0.0, 0.0, 1.0])
    right = _unit(np.cross(ref, vdir))
    return right, _unit(np.cross(vdir, right)), vdir


def _collect_scene(mesh: mesh_mod.Mesh | None, parts, *, material=None, material_map=None,
                   bake_ao=False, with_color=True) -> dict:
    from .export import _bake_parts, _has_appearance, _normalize_parts

    part_list = _normalize_parts(mesh, parts=parts, material=material)
    if with_color and bake_ao:
        part_list = _bake_parts(part_list)
    colored = with_color and _has_appearance(part_list, material_map)
    albedos, factors = [], []

    verts_all, faces_all, part_ids = [], [], []
    offset, total_vol_m3, all_pos = 0, 0.0, True
    for idx, part in enumerate(part_list):
        pm = part["mesh"]
        if colored:
            from ..appearance import resolve_face_colors, vertex_factors

            rgba, _ = resolve_face_colors(pm, material=part["material"],
                                          material_map=part.get("material_map", material_map))
            albedos.append(rgba)
            factors.append(vertex_factors(pm))
        v, f = np.asarray(pm.verts, dtype=np.float64), np.asarray(pm.faces, dtype=np.int64)
        verts_all.append(v)
        faces_all.append(f + offset if offset else f)
        part_ids.append(np.full(len(f), idx, dtype=np.int32))
        offset += len(v)
        # The footer needs volume only. Translate once per vertex, avoiding
        # the three per-face translations and the first moment calculation.
        rel = v - v[f[0, 0]]
        a, b, c = np.take(rel, f.T, axis=0)
        sv = float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.
        total_vol_m3 += abs(sv)
        # Signed volume alone can be positive for an open or mixed shell.
        if all_pos:
            # Pack winding in the low bit. Sorted pairs must have the same
            # edge key and opposite directions, exactly once per direction.
            a, b = f.ravel(), f[:, [1, 2, 0]].ravel()
            key = np.minimum(a, b) * len(v) + np.maximum(a, b)
            key = (key << 1) | (a < b)
            key.sort()
            all_pos = bool(sv > 0 and len(key) % 2 == 0
                           and np.all((key[::2] ^ 1) == key[1::2]))

    single = len(part_list) == 1
    verts = verts_all[0] if single else np.vstack(verts_all)
    faces = faces_all[0] if single else np.vstack(faces_all)
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    size_m = hi - lo
    vertex_rgba = None
    if any(f is not None for f in factors):
        vertex_rgba = np.vstack([f if f is not None else np.ones((len(v), 4), np.float32)
                                 for f, v in zip(factors, verts_all)])
    return {
        "verts": verts, "faces": faces, "tri_part": part_ids[0] if single else np.concatenate(part_ids),
        "face_rgba": np.vstack(albedos) if colored else None, "vertex_rgba": vertex_rgba,
        "n_parts": len(part_list), "bbox_min_m": lo, "bbox_max_m": hi,
        "size_mm": (size_m * 1000.0).tolist(), "center": 0.5 * (lo + hi),
        "diag": max(float(np.linalg.norm(size_m)), 1e-9),
        "volume_cm3": total_vol_m3 * 1e6, "cull_backfaces": all_pos,
    }


def _interior_edge_pairs(faces: np.ndarray, nv: int, *, manifold_only: bool = False):
    """Return ``(u, v, f0, f1)`` for shared undirected edges in pure NumPy."""
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0)
    ef = np.tile(np.arange(len(faces), dtype=np.int64), 3)
    lo, hi = np.minimum(e[:, 0], e[:, 1]), np.maximum(e[:, 0], e[:, 1])
    key = lo * max(1, nv) + hi
    order = np.argsort(key, kind="mergesort")
    ks, fs, ls, hs = key[order], ef[order], lo[order], hi[order]
    p = np.nonzero(ks[:-1] == ks[1:])[0]
    if len(p) == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, empty, empty
    if manifold_only:
        prev_eq = np.r_[False, ks[p[1:]] == ks[p[:-1]]]
        next_eq = np.r_[ks[p[:-1]] == ks[p[1:]], False]
        p = p[~(prev_eq | next_eq)]
    return ls[p], hs[p], fs[p], fs[p + 1]


def _face_and_corner_normals(verts: np.ndarray, faces: np.ndarray,
                             crease_angle_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute unit face normals, raw cross vectors, and exact crease-split corner normals."""
    return face_and_corner_normals(verts, faces, crease_angle_deg)


def _vertex_mean_curvature(verts: np.ndarray, faces: np.ndarray,
                           fn: np.ndarray, fn_raw: np.ndarray, diag: float) -> np.ndarray:
    """Discrete signed mean curvature via Steiner edge dihedral angles (pure NumPy)."""
    nv = len(verts)
    u, v, f0, f1 = _interior_edge_pairs(faces, nv, manifold_only=True)
    if nv == 0 or len(u) == 0:
        return np.zeros(nv, dtype=np.float32)

    v_area = np.zeros(nv, dtype=np.float64)
    third_a = np.linalg.norm(fn_raw, axis=1) / 6.0
    for k in range(3):
        np.add.at(v_area, faces[:, k], third_a)

    centroids = (verts[faces[:, 0]] + verts[faces[:, 1]] + verts[faces[:, 2]]) / 3.0
    theta = np.arccos(np.clip(np.einsum("ij,ij->i", fn[f0], fn[f1]), -1.0, 1.0))
    sv = np.einsum("ij,ij->i", fn[f1] - fn[f0], centroids[f1] - centroids[f0])
    w = np.where(sv > 1e-12, 1.0, np.where(sv < -1e-12, -1.0, 0.0)) * theta * np.linalg.norm(verts[v] - verts[u], axis=1)

    h_acc = np.zeros(nv, dtype=np.float64)
    np.add.at(h_acc, u, w); np.add.at(h_acc, v, w)
    h_norm = np.where(v_area > 1e-18, (0.25 * h_acc / np.where(v_area > 1e-18, v_area, 1.0)) * diag, 0.0)
    active = np.abs(h_norm)[np.abs(h_norm) > 1e-3]
    if len(active) == 0:
        return np.zeros(nv, dtype=np.float32)
    return np.tanh(1.35 * h_norm / max(2.2, float(np.percentile(active, 85)))).astype(np.float32)


def _rasterize_view(
    verts: np.ndarray, faces: np.ndarray, center: np.ndarray,
    right: np.ndarray, up: np.ndarray, vdir: np.ndarray, width: int, height: int,
    *, scale_override: float | None = None, cull_backfaces: bool = True, pad: float = 0.13,
) -> dict:
    """Two-tier vectorized barycentric orthographic z-buffer rasterizer."""
    rel = verts - center
    u, v, z = rel @ right, rel @ up, rel @ vdir
    uc, vc = 0.5 * (float(u.min()) + float(u.max())), 0.5 * (float(v.min()) + float(v.max()))
    scale = (float(scale_override) if (scale_override and scale_override > 0.0) else
             min((width * (1.0 - 2.0 * pad)) / max(float(u.max() - u.min()), 1e-9),
                 (height * (1.0 - 2.0 * pad)) / max(float(v.max() - v.min()), 1e-9)))
    px, py = (u - uc) * scale + 0.5 * width, 0.5 * height - (v - vc) * scale

    f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
    x0, x1, x2 = px[f0], px[f1], px[f2]
    y0, y1, y2 = py[f0], py[f1], py[f2]
    e01x, e01y, e02x, e02y = x1 - x0, y1 - y0, x2 - x0, y2 - y0
    area2 = e01x * e02y - e01y * e02x
    keep = (area2 < -1e-6) if cull_backfaces else (np.abs(area2) > 1e-6)
    if cull_backfaces and not keep.any():
        keep = np.abs(area2) > 1e-6

    zbuf = np.full((height, width), -np.inf, dtype=np.float32)
    tribuf = np.full((height, width), -1, dtype=np.int32)
    b0buf = np.zeros((height, width), dtype=np.float32)
    b1buf = np.zeros((height, width), dtype=np.float32)
    tri_ids = np.nonzero(keep)[0]
    if len(tri_ids) == 0:
        return {"zbuf": zbuf, "tribuf": tribuf, "b0": b0buf, "b1": b1buf, "scale": scale}

    x0, y0 = x0[tri_ids], y0[tri_ids]
    x1, y1 = x1[tri_ids], y1[tri_ids]
    x2, y2 = x2[tri_ids], y2[tri_ids]
    z0, z1, z2 = z[faces[tri_ids].T]
    z1 -= z0
    z2 -= z0
    e01x, e01y, e02x, e02y, inv_a = e01x[tri_ids], e01y[tri_ids], e02x[tri_ids], e02y[tri_ids], 1.0 / area2[tri_ids]

    xmin, xmax = np.minimum(np.minimum(x0, x1), x2), np.maximum(np.maximum(x0, x1), x2)
    ymin, ymax = np.minimum(np.minimum(y0, y1), y2), np.maximum(np.maximum(y0, y1), y2)
    minx = np.clip(np.floor(xmin).astype(np.intp), 0, width)
    maxx = np.clip(np.ceil(xmax).astype(np.intp), 0, width)
    miny = np.clip(np.floor(ymin).astype(np.intp), 0, height)
    maxy = np.clip(np.ceil(ymax).astype(np.intp), 0, height)
    bw, bh = maxx - minx, maxy - miny
    npix = bw * bh
    valid = (bw > 0) & (bh > 0)
    large_idx = np.flatnonzero(valid & (npix > 64))

    keys = np.zeros(width * height, dtype=np.uint64)
    eps = 1e-5
    depth_out, tri_out = zbuf.ravel(), tribuf.ravel()
    bary0, bary1 = b0buf.ravel(), b1buf.ravel()

    def scatter(rep, ix, iy):
        dx, dy = ix + 0.5 - x0[rep], iy + 0.5 - y0[rep]
        w1 = (dx * e02y[rep] - dy * e02x[rep]) * inv_a[rep]
        w2 = (e01x[rep] * dy - e01y[rep] * dx) * inv_a[rep]
        w0 = 1.0 - w1 - w2
        inside = np.flatnonzero((w0 >= -eps) & (w1 >= -eps) & (w2 >= -eps))
        if not len(inside):
            return
        p = iy[inside] * width + ix[inside]
        t = rep[inside]
        depth = (z0[t] + w1[inside] * z1[t] + w2[inside] * z2[t]).astype(np.float32)
        win = depth_winners(keys, p, depth)
        dst = p[win]
        src = inside[win]
        depth_out[dst] = depth[win]
        tri_out[dst] = tri_ids[t[win]]
        bary0[dst] = w0[src]
        bary1[dst] = w1[src]

    # Tier 1 needs only pixel centres within the box. Keep the original
    # tier and traversal order for ties. Two negative barycentric weights
    # can extend a bound by at most twice eps times the axis span.
    ex, ey = 2 * eps * (xmax - xmin), 2 * eps * (ymax - ymin)
    sx = np.maximum(minx, np.ceil(xmin - .5 - ex).astype(np.intp))
    sy = np.maximum(miny, np.ceil(ymin - .5 - ey).astype(np.intp))
    sw = np.minimum(maxx, np.floor(xmax + .5 + ex).astype(np.intp)) - sx
    sh = np.minimum(maxy, np.floor(ymax + .5 + ey).astype(np.intp)) - sy
    small_idx = np.flatnonzero((npix <= 64) & (sw > 0) & (sh > 0))
    for idx, off in expanded_indices(sw[small_idx] * sh[small_idx], 65536):
        rep = small_idx[idx]
        row, col = np.divmod(off, sw[rep])
        scatter(rep, sx[rep] + col, sy[rep] + row)

    # Tier 2 clips each scanline against the three barycentric half-spaces
    # before expanding it into pixels, including either winding of open shells.
    for idx, off in expanded_indices(bh[large_idx], 65536):
        t = large_idx[idx]
        row = miny[t] + off
        dy = row + 0.5 - y0[t]
        slope1, slope2 = e02y[t] * inv_a[t], -e01y[t] * inv_a[t]
        c1, c2 = -dy * e02x[t] * inv_a[t], dy * e01x[t] * inv_a[t]
        left, right = minx[t].astype(float), maxx[t].astype(float) - 1
        for slope, intercept in ((slope1, c1), (slope2, c2), (-slope1 - slope2, 1 - c1 - c2)):
            bound = x0[t] - 0.5 + np.divide(-eps - intercept, slope,
                                            out=np.zeros_like(slope), where=slope != 0)
            np.maximum(left, bound, out=left, where=slope > 0)
            np.minimum(right, bound, out=right, where=slope < 0)
            right[(slope == 0) & (intercept < -eps)] = -1
        x_start = np.ceil(np.clip(left - 1e-9, 0, width)).astype(int)
        count = np.maximum(0, np.floor(right + 1e-9).clip(-1, width - 1).astype(int) + 1 - x_start)
        for line, dx in expanded_indices(count, 65536):
            scatter(t[line], x_start[line] + dx, row[line])

    return {"zbuf": zbuf, "tribuf": tribuf, "b0": b0buf, "b1": b1buf, "scale": scale}


def _studio_gradient(height: int, width: int) -> np.ndarray:
    """Quantize one background column before expanding it to the image."""
    t = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    grad = np.array([0.96, 0.97, 0.985], dtype=np.float32) * (1.0 - t) + np.array([0.89, 0.91, 0.935], dtype=np.float32) * t
    return np.repeat((grad * 255.).astype(np.uint8), width, axis=1)


def _interpolate_cam_normals(rast: dict, corner_normals: np.ndarray,
                             right: np.ndarray, up: np.ndarray, vdir: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hit = rast["tribuf"] >= 0
    ncam = np.zeros((*hit.shape, 3), dtype=np.float32)
    pixels = np.flatnonzero(hit)
    basis = np.stack([right, up, vdir], axis=1).astype(np.float32)
    for start in range(0, len(pixels), 32768):
        p = pixels[start:start + 32768]
        tri = rast["tribuf"].ravel()[p]
        w0, w1 = rast["b0"].ravel()[p], rast["b1"].ravel()[p]
        w2 = 1. - w0 - w1
        # Bound the gather to a block of hits. Interpolate each component
        # in the original order before rotating into camera coordinates.
        cn = np.take(corner_normals, tri, axis=0)
        normal = np.empty((len(p), 3), dtype=cn.dtype)
        for k in range(3):
            normal[:, k] = w0 * cn[:, 0, k] + w1 * cn[:, 1, k] + w2 * cn[:, 2, k]
        nc = normal @ basis
        x, y, z = nc.T
        length = np.sqrt(x*x + y*y + z*z)
        bad = ~(length > 1e-8)
        length[bad] = 1.
        length[z < 0.] *= -1.
        nc /= length[:, None]
        nc[bad] = (0., 0., 1.)
        ncam.reshape(-1, 3)[p] = nc
    return hit, ncam


def _edge_darken_mask(hit: np.ndarray, zbuf: np.ndarray, ncam: np.ndarray) -> np.ndarray:
    """Screen-space silhouette, depth-jump, and crease contour mask."""
    result = np.zeros(hit.shape, dtype=np.float32)
    rows = np.flatnonzero(hit.any(axis=1))
    if not len(rows):
        return result
    cols = np.flatnonzero(hit.any(axis=0))
    roi = np.s_[rows[0]:rows[-1]+1, cols[0]:cols[-1]+1]
    edge, hit, zbuf, ncam = result[roi], hit[roi], zbuf[roi], ncam[roi]
    zv = zbuf[hit]
    dz_thresh = 0.045 * max(float(zv.max() - zv.min()), 1e-6)
    edge[[0, -1], :] = 0.58 * hit[[0, -1], :]
    edge[:, [0, -1]] = 0.58 * hit[:, [0, -1]]
    # Reuse scalar scratch for both axes. Only subtract finite hit depths.
    scratch = np.empty_like(zbuf)
    for a, b in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
        both = hit[a] & hit[b]
        tmp = scratch[a]
        np.einsum("ijk,ijk->ij", ncam[a], ncam[b], out=tmp)
        crease = both & (tmp < 0.72)
        np.subtract(zbuf[a], zbuf[b], out=tmp, where=both)
        for src, dst, nearer in ((a, b, tmp > dz_thresh), (b, a, tmp < -dz_thresh)):
            np.maximum(edge[src], 0.24, out=edge[src], where=crease)
            np.maximum(edge[src], 0.42, out=edge[src], where=nearer & both)
            edge[src][hit[src] & ~hit[dst]] = 0.58
    return result


def _composite(img, rgb, pixels, edge, ink):
    """Blend contours only at edge hits, then scatter quantized foreground."""
    weight = edge.ravel()[pixels]
    contour = np.flatnonzero(weight)
    alpha = weight[contour, None]
    rgb[contour] = rgb[contour] * (1. - alpha) + np.asarray(ink, dtype=np.float32) * alpha
    rgb *= 255.
    img.reshape(-1, 3)[pixels] = rgb
    return img


def _shade_matcap(rast: dict, hit: np.ndarray, ncam: np.ndarray,
                  tri_part: np.ndarray, n_parts: int) -> np.ndarray:
    img = _studio_gradient(*hit.shape)
    pixels = np.flatnonzero(hit)
    if not len(pixels):
        return img
    n = np.take(ncam.reshape(-1, 3), pixels, axis=0)
    l_key = _unit(np.array([-0.46, 0.62, 0.635], dtype=np.float32))
    l_fill = _unit(np.array([0.66, 0.22, 0.718], dtype=np.float32))
    h_key = _unit(l_key + np.array([0.0, 0.0, 1.0], dtype=np.float32))
    ndotl_k = n @ l_key
    diff_k = 0.58 * np.maximum(ndotl_k, 0.0) + 0.42 * (0.5 * ndotl_k + 0.5)
    diff_k *= .76
    fill = np.maximum(n @ l_fill, 0.0) * .22
    spec = (np.maximum(n @ h_key, 0.0) ** 36.0) * 0.26 * .95
    rim = ((1.0 - np.clip(n[:, 2], 0.0, 1.0)) ** 2.6) * 0.22
    hemi = 0.5 + 0.5 * n[:, 1]
    if n_parts > 1:
        part = tri_part[rast["tribuf"].ravel()[pixels]]
        albedo = _ASSEMBLY_PALETTE[part % len(_ASSEMBLY_PALETTE)]
    else:
        albedo = _SINGLE_CLAY_RGB[None, :]
    # Work one channel at a time to avoid multiple full RGB temporaries.
    rgb = np.empty_like(n)
    for k, (low, high, key, bounce, rim_color) in enumerate((
            (.74, .96, 1.02, .84, .88), (.72, .98, .99, .91, .93), (.70, 1., .95, 1., 1.))):
        light = .24 * (low * (1. - hemi) + high * hemi)
        light += diff_k * key
        light += fill * bounce
        rgb[:, k] = albedo[:, k] * light + spec + rim * rim_color
    np.clip(rgb, 0., 1., out=rgb)
    np.power(rgb, 1. / 2.2, out=rgb)
    edge = _edge_darken_mask(hit, rast["zbuf"], ncam)
    return _composite(img, rgb, pixels, edge, (.13, .15, .19))


def _shade_lit(rast: dict, hit: np.ndarray, ncam: np.ndarray, scene: dict) -> np.ndarray:
    """Three studio lights in view space, evaluated only on visible pixels."""
    img = _studio_gradient(*hit.shape)
    pixels = np.flatnonzero(hit)
    if not len(pixels):
        return img
    key = _unit(np.array([-.48, .68, .65], np.float32))
    fill = _unit(np.array([.75, .1, .62], np.float32))
    rim = _unit(np.array([.4, .72, -.55], np.float32))
    half = _unit(key + np.array([0., 0., 1.], np.float32))
    edge = _edge_darken_mask(hit, rast["zbuf"], ncam)
    for start in range(0, len(pixels), 65536):
        p = pixels[start:start + 65536]
        tri = rast["tribuf"].ravel()[p]
        if scene["face_rgba"] is None:
            rgba = np.ones((len(p), 4), dtype=np.float32)
            part = scene["tri_part"][tri]
            rgba[:, :3] = (_SINGLE_CLAY_RGB if scene["n_parts"] == 1 else
                           _ASSEMBLY_PALETTE[part % len(_ASSEMBLY_PALETTE)])
        else:
            rgba = scene["face_rgba"][tri]
        colors = scene["vertex_rgba"]
        if colors is not None:
            a, b, c = scene["faces"][tri].T
            w = rast["b0"].ravel()[p, None]
            v = rast["b1"].ravel()[p, None]
            rgba *= colors[a] * w + colors[b] * v + colors[c] * (1. - w - v)
        n = ncam.reshape(-1, 3)[p]
        diffuse = (.21 + .06 * n[:, 1] + .71 * np.maximum(n @ key, 0.)
                   + .25 * np.maximum(n @ fill, 0.) + .42 * np.maximum(n @ rim, 0.))
        fresnel = .04 + .96 * (1. - np.clip(n[:, 2], 0., 1.)) ** 5
        gloss = .16 * np.maximum(n @ half, 0.) ** 42 + .22 * fresnel
        rgb = rgba[:, :3] * diffuse[:, None] + gloss[:, None]
        np.clip(rgb, 0., 1., out=rgb)
        np.power(rgb, 1. / 2.2, out=rgb)
        if np.any(rgba[:, 3] < 1.):
            alpha = rgba[:, 3:4]
            rgb = rgb * alpha + img.reshape(-1, 3)[p] * ((1. - alpha) / 255.)
        _composite(img, rgb, p, edge, (.13, .15, .19))
    return img


def _shade_zebra(hit: np.ndarray, ncam: np.ndarray, zebra_freq: float) -> np.ndarray:
    """Class-A reflection zebra stripes: R = reflect(-V, N) = 2(N.V)N - V."""
    img = np.full((*hit.shape, 3), (24, 27, 33), dtype=np.uint8)
    if not hit.any():
        return img
    n = ncam[hit]
    nz = n[:, 2]
    ax = _unit(np.array([0.20, 0.955, 0.22], dtype=np.float32))
    rdota = np.clip((2.0 * n[:, 0] * nz) * ax[0] + (2.0 * n[:, 1] * nz) * ax[1] + (2.0 * nz * nz - 1.0) * ax[2], -1.0, 1.0)
    stripe = 0.5 + 0.5 * np.tanh(6.5 * np.sin(2.0 * math.pi * max(1.0, float(zebra_freq)) * (np.arccos(rdota) / math.pi)))
    val = np.clip((0.06 + 0.92 * stripe) * (0.86 + 0.14 * ((1.0 - np.clip(nz, 0.0, 1.0)) ** 2.0)), 0.0, 1.0)
    img[hit] = (np.stack([val * 0.97, val * 0.99, val], axis=1) * 255.0).astype(np.uint8)
    return img


def _shade_curvature(rast: dict, hit: np.ndarray, ncam: np.ndarray,
                     faces: np.ndarray, v_curv: np.ndarray) -> np.ndarray:
    img = _studio_gradient(*hit.shape)
    if not hit.any():
        return img
    w0, w1 = rast["b0"][hit], rast["b1"][hit]
    fc = faces[rast["tribuf"][hit]]
    cval = np.clip(w0 * v_curv[fc[:, 0]] + w1 * v_curv[fc[:, 1]] + (1.0 - w0 - w1) * v_curv[fc[:, 2]], -1.0, 1.0)
    base = np.stack([np.interp(cval, _CURV_T, _CURV_RGB[:, k]) for k in range(3)], axis=1).astype(np.float32)
    l_dir = _unit(np.array([-0.40, 0.55, 0.73], dtype=np.float32))
    base *= (0.68 + 0.32 * np.maximum(ncam[hit] @ l_dir, 0.0))[:, None]
    np.clip(base, 0., 1., out=base)
    edge = _edge_darken_mask(hit, rast["zbuf"], ncam)
    edge *= .65
    return _composite(img, base, np.flatnonzero(hit), edge, (.14, .16, .20))


def _shade_normal(hit: np.ndarray, ncam: np.ndarray) -> np.ndarray:
    img = np.full((*hit.shape, 3), (18, 20, 26), dtype=np.uint8)
    if hit.any():
        img[hit] = (np.clip(ncam[hit] * 0.5 + 0.5, 0.0, 1.0) * 255.0).astype(np.uint8)
    return img


def _shade_depth(rast: dict, hit: np.ndarray) -> np.ndarray:
    img = np.zeros((*hit.shape, 3), dtype=np.uint8)
    if not hit.any():
        return img
    z = rast["zbuf"][hit]
    span = float(z.max() - z.min())
    d = np.full_like(z, 0.80) if span < 1e-8 else (0.14 + 0.84 * ((z - float(z.min())) / span))
    img[hit] = (np.clip(d, 0.0, 1.0) * 255.0).astype(np.uint8)[:, None]
    return img


def _font(size: int):
    try:
        return ImageFont.load_default(size=max(9, int(size)))
    except TypeError:
        return ImageFont.load_default()


def _draw_badge(draw: ImageDraw.ImageDraw, x: int, y: int, text: str, font) -> None:
    bb = draw.textbbox((0, 0), text, font=font)
    draw.rectangle([x, y, x + (bb[2] - bb[0]) + 12, y + (bb[3] - bb[1]) + 6], fill=(28, 33, 42))
    draw.text((x + 6, y + 3 - bb[1]), text, fill=(242, 245, 249), font=font)


def _draw_curvature_legend(img: Image.Image) -> None:
    w, h = img.size
    bar_w, bar_h = max(84, min(140, w // 4)), 10
    x0, y0 = w - bar_w - 14, h - bar_h - 24
    draw = ImageDraw.Draw(img)
    draw.rectangle([x0 - 8, y0 - 8, x0 + bar_w + 8, y0 + bar_h + 18], fill=(28, 33, 42))
    ts = np.linspace(-1.0, 1.0, bar_w, dtype=np.float32)
    cols = [(np.interp(ts, _CURV_T, _CURV_RGB[:, k]) * 255).astype(np.uint8) for k in range(3)]
    for i in range(bar_w):
        draw.line([(x0 + i, y0), (x0 + i, y0 + bar_h)], fill=(int(cols[0][i]), int(cols[1][i]), int(cols[2][i])))
    fnt = _font(max(10, w // 46))
    draw.text((x0, y0 + bar_h + 2), "concave", fill=(140, 225, 232), font=fnt)
    draw.text((x0 + bar_w // 2 - 10, y0 + bar_h + 2), "flat", fill=(205, 212, 222), font=fnt)
    draw.text((x0 + bar_w - 36, y0 + bar_h + 2), "convex", fill=(245, 178, 120), font=fnt)


def _render_quad(scene: dict, corner_normals: np.ndarray, res: int, title: str | None) -> Image.Image:
    footer_h = max(28, res // 16)
    pw, ph = max(64, res // 2), max(64, (res - footer_h) // 2)
    cw, ch = pw * 2, ph * 2 + footer_h
    canvas = Image.new("RGB", (cw, ch), (236, 239, 244))
    ortho_scale = (min(pw, ph) * 0.72) / max(float(max(scene["bbox_max_m"] - scene["bbox_min_m"])), 1e-9)
    fnt_lbl = _font(max(10, res // 42))
    for vname, col, row, sc in (("iso", 0, 0, None), ("front", 1, 0, ortho_scale),
                                ("top", 0, 1, ortho_scale), ("right", 1, 1, ortho_scale)):
        right, up, vdir = _camera_basis(vname)
        rast = _rasterize_view(scene["verts"], scene["faces"], scene["center"], right, up, vdir, pw, ph,
                               scale_override=sc, cull_backfaces=scene["cull_backfaces"])
        hit, ncam = _interpolate_cam_normals(rast, corner_normals, right, up, vdir)
        x0, y0 = col * pw, row * ph
        rgb = (_shade_lit(rast, hit, ncam, scene) if scene["face_rgba"] is not None else
               _shade_matcap(rast, hit, ncam, scene["tri_part"], scene["n_parts"]))
        canvas.paste(Image.fromarray(rgb, mode="RGB"), (x0, y0))
        _draw_badge(ImageDraw.Draw(canvas), x0 + 8, y0 + 8, vname.upper(), fnt_lbl)
    draw = ImageDraw.Draw(canvas)
    draw.line([(pw, 0), (pw, ph * 2)], fill=(196, 202, 212), width=1)
    draw.line([(0, ph), (cw, ph)], fill=(196, 202, 212), width=1)
    draw.rectangle([0, ph * 2, cw, ch], fill=(24, 29, 38))
    sx, sy, sz = scene["size_mm"]
    dim = "%.1f x %.1f x %.1f mm | V=%.2f cm3" % (sx, sy, sz, scene["volume_cm3"])
    if scene["n_parts"] > 1:
        dim += " | %d parts" % scene["n_parts"]
    if title:
        dim = "%s  |  %s" % (str(title).strip(), dim)
    fnt = _font(max(11, footer_h // 2))
    bb = draw.textbbox((0, 0), dim, font=fnt)
    draw.text((12, ph * 2 + (footer_h - (bb[3] - bb[1])) // 2 - bb[1]), dim, fill=(236, 240, 246), font=fnt)
    return canvas


def _normalize_modes(modes) -> list[str]:
    if modes is None:
        return ["quad"]
    raw = ([m.strip().lower() for m in modes.split(",") if m.strip()] if isinstance(modes, str)
           else [str(m).strip().lower() for m in modes if str(m).strip()] if isinstance(modes, Iterable)
           else [str(modes).strip().lower()])
    out = []
    for m in raw:
        if m == "albedo":
            m = "lit"
        if m not in PREVIEW_MODES:
            raise AttaError("unknown_preview_mode", "unknown preview mode %r" % m,
                            path="modes", fix="use one or more of: %s" % ", ".join(PREVIEW_MODES))
        if m not in out:
            out.append(m)
    return out or ["quad"]


def render_preview(
    mesh: mesh_mod.Mesh | None, *, modes=("quad",), res: int = 512, outdir=None,
    stem: str = "preview", parts=None, zebra_freq: float = 10.0,
    crease_angle_deg: float = 40.0, view: str = "iso", title: str | None = None,
    material=None, material_map: Mapping | None = None, bake_ao: bool = False,
) -> dict:
    """Render lightweight zero-Blender CAD inspection PNGs via pure NumPy + PIL."""
    t0 = time.perf_counter()
    mode_list = _normalize_modes(modes)
    res_px = max(128, min(2048, int(res)))
    scene = _collect_scene(mesh, parts, material=material, material_map=material_map, bake_ao=bake_ao,
                           with_color="lit" in mode_list or "quad" in mode_list)
    out = Path(outdir).expanduser().resolve() if outdir is not None else Path(tempfile.mkdtemp(prefix="atta_preview_"))
    out.mkdir(parents=True, exist_ok=True)
    safe_stem = (str(stem or "preview").replace("/", "_").replace("\\", "_").strip()) or "preview"

    fn, fn_raw, corner_normals = _face_and_corner_normals(scene["verts"], scene["faces"], float(crease_angle_deg))
    v_curv = _vertex_mean_curvature(scene["verts"], scene["faces"], fn, fn_raw, scene["diag"]) if "curvature" in mode_list else None

    s_rast = s_hit = s_ncam = None
    if any(m != "quad" for m in mode_list):
        right, up, vdir = _camera_basis(view)
        s_rast = _rasterize_view(scene["verts"], scene["faces"], scene["center"], right, up, vdir,
                                 res_px, res_px, cull_backfaces=scene["cull_backfaces"])
        s_hit, s_ncam = _interpolate_cam_normals(s_rast, corner_normals, right, up, vdir)

    images: list[dict] = []
    fnt_badge = _font(max(11, res_px // 40))
    for mode in mode_list:
        tm0 = time.perf_counter()
        if mode == "quad":
            pil_img = _render_quad(scene, corner_normals, res_px, title)
        elif mode == "lit":
            pil_img = Image.fromarray(_shade_lit(s_rast, s_hit, s_ncam, scene))
            _draw_badge(ImageDraw.Draw(pil_img), 10, 10, (title or view).upper(), fnt_badge)
        elif mode == "matcap":
            pil_img = Image.fromarray(_shade_matcap(s_rast, s_hit, s_ncam, scene["tri_part"], scene["n_parts"]), mode="RGB")
            _draw_badge(ImageDraw.Draw(pil_img), 10, 10, (title or view).upper(), fnt_badge)
        elif mode == "zebra":
            pil_img = Image.fromarray(_shade_zebra(s_hit, s_ncam, zebra_freq), mode="RGB")
            _draw_badge(ImageDraw.Draw(pil_img), 10, 10, "ZEBRA f=%.1f" % float(zebra_freq), fnt_badge)
        elif mode == "curvature":
            pil_img = Image.fromarray(_shade_curvature(s_rast, s_hit, s_ncam, scene["faces"], v_curv), mode="RGB")
            _draw_badge(ImageDraw.Draw(pil_img), 10, 10, "CURVATURE", fnt_badge)
            _draw_curvature_legend(pil_img)
        elif mode == "normal":
            pil_img = Image.fromarray(_shade_normal(s_hit, s_ncam), mode="RGB")
        else:
            pil_img = Image.fromarray(_shade_depth(s_rast, s_hit), mode="RGB")

        fpath = out / f"{safe_stem}_{mode}.png"
        pil_img.save(str(fpath), format="PNG", compress_level=3)
        images.append({
            "mode": mode, "path": str(fpath), "width": int(pil_img.width),
            "height": int(pil_img.height), "bytes": int(fpath.stat().st_size),
            "ms": round((time.perf_counter() - tm0) * 1000.0, 2),
        })

    return {
        "ok": True, "backend": "native_numpy", "images": images,
        "summary": {
            "bbox_mm": [round(x, 3) for x in scene["size_mm"]],
            "volume_cm3": round(float(scene["volume_cm3"]), 4),
            "n_parts": scene["n_parts"], "n_verts": int(len(scene["verts"])),
            "n_tris": int(len(scene["faces"])),
            "crease_angle_deg": float(crease_angle_deg), "view": str(view),
        },
        "ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
