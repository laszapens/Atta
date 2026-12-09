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
from ..errors import AttaError

__all__ = ["PREVIEW_MODES", "render_preview"]

PREVIEW_MODES: tuple[str, ...] = ("quad", "zebra", "curvature", "normal", "depth", "matcap")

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


def _collect_scene(mesh: mesh_mod.Mesh | None, parts) -> dict:
    part_list: list[tuple[str, mesh_mod.Mesh]] = []
    if parts is not None:
        raw = [{"id": str(k), "mesh": v} for k, v in parts.items()] if isinstance(parts, Mapping) else list(parts)
        for idx, item in enumerate(raw):
            pm = item.get("mesh") if isinstance(item, Mapping) else (item if isinstance(item, mesh_mod.Mesh) else None)
            pid = str(item.get("id") or item.get("name") or f"part_{idx}") if isinstance(item, Mapping) else f"part_{idx}"
            if pm is not None and len(pm.faces) > 0 and len(pm.verts) > 0:
                part_list.append((pid, pm))
    elif mesh is not None and len(mesh.faces) > 0 and len(mesh.verts) > 0:
        part_list.append(("model", mesh))
    if not part_list:
        raise AttaError("empty_mesh", "cannot render preview of empty geometry",
                        path="mesh", fix="pass a non-empty atta.mesh.Mesh or parts list")

    verts_all, faces_all, part_ids = [], [], []
    offset, total_vol_m3, all_pos = 0, 0.0, True
    for idx, (_pid, pm) in enumerate(part_list):
        v, f = np.asarray(pm.verts, dtype=np.float64), np.asarray(pm.faces, dtype=np.int64)
        verts_all.append(v); faces_all.append(f + offset)
        part_ids.append(np.full(len(f), idx, dtype=np.int32))
        offset += len(v)
        sv, _ = mesh_mod._signed_volume_and_centroid(pm)
        total_vol_m3 += abs(sv)
        all_pos = all_pos and (sv > 0.0)

    verts, faces = np.vstack(verts_all), np.vstack(faces_all)
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    size_m = hi - lo
    return {
        "verts": verts, "faces": faces, "tri_part": np.concatenate(part_ids),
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
    fn_raw = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
    fn_len = np.linalg.norm(fn_raw, axis=1)
    fn = np.where((fn_len > 1e-18)[:, None], fn_raw / np.where(fn_len > 1e-18, fn_len, 1.0)[:, None], (0.0, 0.0, 1.0))

    nv, nf = len(verts), len(faces)
    if crease_angle_deg <= 0.0:
        return fn, fn_raw, np.broadcast_to(fn[:, None, :], (nf, 3, 3)).astype(np.float32).copy()

    vn = np.zeros((nv, 3), dtype=np.float64)
    for k in range(3):
        np.add.at(vn, faces[:, k], fn_raw)
    corners = _unit(vn)[faces].astype(np.float32)
    if crease_angle_deg >= 180.0 or nf <= 1:
        return fn, fn_raw, corners

    cos_t = math.cos(math.radians(float(crease_angle_deg)))
    u, v, f0, f1 = _interior_edge_pairs(faces, nv)
    sharp = (np.einsum("ij,ij->i", fn[f0], fn[f1]) < cos_t) if len(u) else np.empty(0, dtype=bool)
    if not sharp.any():
        return fn, fn_raw, corners

    is_crease = np.zeros(nv, dtype=bool)
    is_crease[np.unique(np.concatenate([u[sharp], v[sharp]]))] = True
    c_vert = faces.ravel()
    c_idx = np.nonzero(is_crease[c_vert])[0]
    cv, cf, cc = c_vert[c_idx], c_idx // 3, c_idx % 3
    ord_c = np.argsort(cv, kind="mergesort")
    cv_s, cf_s, cc_s = cv[ord_c], cf[ord_c], cc[ord_c]
    _, starts, counts = np.unique(cv_s, return_index=True, return_counts=True)
    for st, ct in zip(starts, counts):
        f_sub, c_sub = cf_s[st:st + ct], cc_s[st:st + ct]
        fn_sub = fn[f_sub]
        acc = ((fn_sub @ fn_sub.T) >= cos_t).astype(np.float64) @ fn_raw[f_sub]
        al = np.linalg.norm(acc, axis=1, keepdims=True)
        corners[f_sub, c_sub] = np.where(al > 1e-18, acc / np.where(al > 1e-18, al, 1.0), fn_sub).astype(np.float32)
    return fn, fn_raw, corners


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
    x0, y0, z0, x1, y1, z1, x2, y2, z2 = px[f0], py[f0], z[f0], px[f1], py[f1], z[f1], px[f2], py[f2], z[f2]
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

    x0, y0, z0 = x0[tri_ids], y0[tri_ids], z0[tri_ids]
    x1, y1, z1 = x1[tri_ids], y1[tri_ids], z1[tri_ids]
    x2, y2, z2 = x2[tri_ids], y2[tri_ids], z2[tri_ids]
    e01x, e01y, e02x, e02y, inv_a = e01x[tri_ids], e01y[tri_ids], e02x[tri_ids], e02y[tri_ids], 1.0 / area2[tri_ids]

    minx = np.clip(np.floor(np.minimum(np.minimum(x0, x1), x2)).astype(np.int32), 0, width)
    maxx = np.clip(np.ceil(np.maximum(np.maximum(x0, x1), x2)).astype(np.int32), 0, width)
    miny = np.clip(np.floor(np.minimum(np.minimum(y0, y1), y2)).astype(np.int32), 0, height)
    maxy = np.clip(np.ceil(np.maximum(np.maximum(y0, y1), y2)).astype(np.int32), 0, height)
    bw, bh = maxx - minx, maxy - miny
    npix = bw * bh
    valid = (bw > 0) & (bh > 0)
    small_idx, large_idx = np.nonzero(valid & (npix <= 64))[0], np.nonzero(valid & (npix > 64))[0]

    # Tier 1: batched vectorized scatter for small triangles (<= 64 px bbox).
    if len(small_idx):
        zf, tf, b0f, b1f = zbuf.ravel(), tribuf.ravel(), b0buf.ravel(), b1buf.ravel()
        for start in range(0, len(small_idx), 8192):
            sel = small_idx[start:start + 8192]
            counts = npix[sel]
            total = int(counts.sum())
            if not total:
                continue
            rep = np.repeat(sel, counts)
            off = np.arange(total, dtype=np.int32) - np.repeat(np.cumsum(counts, dtype=np.int32) - counts, counts)
            iy, ix = miny[rep] + (off // bw[rep]), minx[rep] + (off % bw[rep])
            dx, dy, ia = (ix + 0.5) - x0[rep], (iy + 0.5) - y0[rep], inv_a[rep]
            w1, w2 = (dx * e02y[rep] - dy * e02x[rep]) * ia, (e01x[rep] * dy - e01y[rep] * dx) * ia
            w0 = 1.0 - w1 - w2
            inside = (w0 >= -1e-5) & (w1 >= -1e-5) & (w2 >= -1e-5)
            if not inside.any():
                continue
            rep = rep[inside]
            fidx = (iy[inside] * width + ix[inside]).astype(np.int64)
            w0i, w1i = w0[inside].astype(np.float32), w1[inside].astype(np.float32)
            zi = (w0i * z0[rep] + w1i * z1[rep] + w2[inside].astype(np.float32) * z2[rep]).astype(np.float32)
            closer = zi > zf[fidx]
            if not closer.any():
                continue
            fidx, zi, rep, w0i, w1i = fidx[closer], zi[closer], rep[closer], w0i[closer], w1i[closer]
            ord_z = np.lexsort((zi, fidx))
            fidx = fidx[ord_z]
            last = np.r_[fidx[:-1] != fidx[1:], True]
            win, wf = ord_z[last], fidx[last]
            zf[wf], tf[wf], b0f[wf], b1f[wf] = zi[win], tri_ids[rep[win]], w0i[win], w1i[win]

    # Tier 2: direct slice rasterization for large triangles (> 64 px bbox).
    for i in large_idx:
        ix0, ix1, iy0, iy1 = int(minx[i]), int(maxx[i]), int(miny[i]), int(maxy[i])
        xs = np.arange(ix0, ix1, dtype=np.float64)[None, :] + 0.5 - x0[i]
        ys = np.arange(iy0, iy1, dtype=np.float64)[:, None] + 0.5 - y0[i]
        w1, w2 = (xs * e02y[i] - ys * e02x[i]) * inv_a[i], (e01x[i] * ys - e01y[i] * xs) * inv_a[i]
        w0 = 1.0 - w1 - w2
        inside = (w0 >= -1e-5) & (w1 >= -1e-5) & (w2 >= -1e-5)
        if not inside.any():
            continue
        z_tri = (w0 * z0[i] + w1 * z1[i] + w2 * z2[i]).astype(np.float32)
        z_sl = zbuf[iy0:iy1, ix0:ix1]
        upd = inside & (z_tri > z_sl)
        if upd.any():
            z_sl[upd] = z_tri[upd]
            tribuf[iy0:iy1, ix0:ix1][upd] = tri_ids[i]
            b0buf[iy0:iy1, ix0:ix1][upd] = w0[upd].astype(np.float32)
            b1buf[iy0:iy1, ix0:ix1][upd] = w1[upd].astype(np.float32)

    return {"zbuf": zbuf, "tribuf": tribuf, "b0": b0buf, "b1": b1buf, "scale": scale}


def _studio_gradient(height: int, width: int) -> np.ndarray:
    t = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    grad = np.array([0.96, 0.97, 0.985], dtype=np.float32) * (1.0 - t) + np.array([0.89, 0.91, 0.935], dtype=np.float32) * t
    return np.broadcast_to(grad, (height, width, 3)).copy()


def _interpolate_cam_normals(rast: dict, corner_normals: np.ndarray,
                             right: np.ndarray, up: np.ndarray, vdir: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hit = rast["tribuf"] >= 0
    ncam = np.zeros((*hit.shape, 3), dtype=np.float32)
    if not hit.any():
        return hit, ncam
    w0, w1 = rast["b0"][hit][:, None], rast["b1"][hit][:, None]
    cn = corner_normals[rast["tribuf"][hit]]
    nc = (w0 * cn[:, 0] + w1 * cn[:, 1] + (1.0 - w0 - w1) * cn[:, 2]) @ np.stack([right, up, vdir], axis=1).astype(np.float32)
    nlen = np.linalg.norm(nc, axis=1, keepdims=True)
    nc = np.where(nlen > 1e-8, nc / np.where(nlen > 1e-8, nlen, 1.0), np.array([0.0, 0.0, 1.0], dtype=np.float32))
    nc[nc[:, 2] < 0.0] *= -1.0
    ncam[hit] = nc
    return hit, ncam


def _edge_darken_mask(hit: np.ndarray, zbuf: np.ndarray, ncam: np.ndarray) -> np.ndarray:
    """Screen-space silhouette, depth-jump, and crease contour mask (warning-free)."""
    h, w = hit.shape
    edge = np.zeros((h, w), dtype=np.float32)
    if not hit.any():
        return edge
    z_clean = np.where(hit, zbuf, 0.0).astype(np.float32)
    zv = zbuf[hit]
    dz_thresh = 0.045 * max(float(zv.max() - zv.min()), 1e-6)
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        h_nb, z_nb, n_nb = np.zeros_like(hit), np.zeros_like(z_clean), np.zeros_like(ncam)
        sy0, sy1, sx0, sx1 = max(0, -dy), h - max(0, dy), max(0, -dx), w - max(0, dx)
        ty0, ty1, tx0, tx1 = max(0, dy), h - max(0, -dy), max(0, dx), w - max(0, -dx)
        h_nb[ty0:ty1, tx0:tx1] = hit[sy0:sy1, sx0:sx1]
        z_nb[ty0:ty1, tx0:tx1] = z_clean[sy0:sy1, sx0:sx1]
        n_nb[ty0:ty1, tx0:tx1] = ncam[sy0:sy1, sx0:sx1]
        both = hit & h_nb
        edge = np.maximum(edge, np.where(hit & (~h_nb), 0.58, 0.0).astype(np.float32))
        edge = np.maximum(edge, np.where(both & ((z_clean - z_nb) > dz_thresh), 0.42, 0.0).astype(np.float32))
        edge = np.maximum(edge, np.where(both & (np.einsum("ijk,ijk->ij", ncam, n_nb) < 0.72), 0.24, 0.0).astype(np.float32))
    return edge


def _shade_matcap(rast: dict, hit: np.ndarray, ncam: np.ndarray,
                  tri_part: np.ndarray, n_parts: int) -> np.ndarray:
    img = _studio_gradient(*hit.shape)
    if not hit.any():
        return (img * 255.0).astype(np.uint8)
    n = ncam[hit]
    l_key = _unit(np.array([-0.46, 0.62, 0.635], dtype=np.float32))
    l_fill = _unit(np.array([0.66, 0.22, 0.718], dtype=np.float32))
    h_key = _unit(l_key + np.array([0.0, 0.0, 1.0], dtype=np.float32))
    ndotl_k = n @ l_key
    diff_k = 0.58 * np.maximum(ndotl_k, 0.0) + 0.42 * (0.5 * ndotl_k + 0.5)
    ndotl_f = np.maximum(n @ l_fill, 0.0)
    spec = (np.maximum(n @ h_key, 0.0) ** 36.0) * 0.26
    rim = ((1.0 - np.clip(n[:, 2], 0.0, 1.0)) ** 2.6) * 0.22
    hemi = (0.5 + 0.5 * n[:, 1])[:, None]
    albedo = _ASSEMBLY_PALETTE[tri_part[rast["tribuf"][hit]] % len(_ASSEMBLY_PALETTE)] if n_parts > 1 else _SINGLE_CLAY_RGB[None, :]
    amb = np.array([0.74, 0.72, 0.70], dtype=np.float32) * (1.0 - hemi) + np.array([0.96, 0.98, 1.00], dtype=np.float32) * hemi
    light = (0.24 * amb + 0.76 * diff_k[:, None] * np.array([1.02, 0.99, 0.95], dtype=np.float32)
             + 0.22 * ndotl_f[:, None] * np.array([0.84, 0.91, 1.00], dtype=np.float32))
    rgb = albedo * light + spec[:, None] * 0.95 + rim[:, None] * np.array([0.88, 0.93, 1.0], dtype=np.float32)
    img[hit] = np.clip(rgb, 0.0, 1.0) ** (1.0 / 2.2)
    edge = _edge_darken_mask(hit, rast["zbuf"], ncam)[:, :, None]
    img = img * (1.0 - edge) + np.array([0.13, 0.15, 0.19], dtype=np.float32) * edge
    return (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)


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
        return (img * 255.0).astype(np.uint8)
    w0, w1 = rast["b0"][hit], rast["b1"][hit]
    fc = faces[rast["tribuf"][hit]]
    cval = np.clip(w0 * v_curv[fc[:, 0]] + w1 * v_curv[fc[:, 1]] + (1.0 - w0 - w1) * v_curv[fc[:, 2]], -1.0, 1.0)
    base = np.stack([np.interp(cval, _CURV_T, _CURV_RGB[:, k]) for k in range(3)], axis=1).astype(np.float32)
    l_dir = _unit(np.array([-0.40, 0.55, 0.73], dtype=np.float32))
    img[hit] = np.clip(base * (0.68 + 0.32 * np.maximum(ncam[hit] @ l_dir, 0.0))[:, None], 0.0, 1.0)
    edge = (_edge_darken_mask(hit, rast["zbuf"], ncam) * 0.65)[:, :, None]
    img = img * (1.0 - edge) + np.array([0.14, 0.16, 0.20], dtype=np.float32) * edge
    return (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)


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
        canvas.paste(Image.fromarray(_shade_matcap(rast, hit, ncam, scene["tri_part"], scene["n_parts"]), mode="RGB"), (x0, y0))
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
) -> dict:
    """Render lightweight zero-Blender CAD inspection PNGs via pure NumPy + PIL."""
    t0 = time.perf_counter()
    mode_list = _normalize_modes(modes)
    res_px = max(128, min(2048, int(res)))
    scene = _collect_scene(mesh, parts)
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
