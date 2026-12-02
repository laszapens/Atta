# -*- coding: utf-8 -*-
"""Scheme 4: Local ROI Sparse Narrow-Band SDF Sculpting & Hermite QEF Dual Contouring.

Architecture
------------
* **Narrow-band sparse brick grid** (``SparseBrickSDF``): allocates 8x8x8
  ``float32`` bricks strictly within ``±band_voxels`` of the zero isosurface,
  while deep interior/exterior space is represented by a lightweight coarse
  brick sign map. Effective resolution scales far beyond dense regular grids
  at a fraction of the RAM.
* **Exact mesh-to-SDF** (``mesh_to_sparse_sdf``): converts any closed Atta
  triangle ``Mesh`` into a full or local-ROI narrow-band sparse SDF using
  exact Ericson point-to-triangle distance + vectorized +Z ray-parity sign.
* **Assembly Port Protection** (``FreezeMask``): compact-support Wendland C2
  masks lock mating ports, boxes, and spheres so sculpting never drifts
  mechanical interfaces.
* **Declarative Sculpt Brushes** (``apply_sculpt_ops``): ``smooth_union``,
  ``smooth_subtract``, ``smooth_intersect``, ``curve_carve``, ``curve_ridge``,
  ``clay_blob``, ``inflate``, ``dent``, ``pinch_crease``, ``local_smooth``,
  ``procedural_micro`` (FBM / Ridged / Worley-Voronoi), and ``relief_2d``.
* **Sharp-Feature Extraction** (``dual_contour_extract``): Ju et al. (2002)
  batched 3x3 SVD QEF Dual Contouring with Tikhonov mass-point regularization
  and cell clamping — preserves crisp edges/corners AND emits all-quad faces
  plus automatic sharp crease edges.

Units: internal lengths are **metres**, angles are **degrees**, ``+Z`` up.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from scipy.spatial import cKDTree

from . import curves as _curves
from . import sdfkit
from .errors import AttaError
from .mesh import Mesh, oriented, topology, weld

__all__ = [
    "BRICK_SIZE",
    "DEFAULT_MAX_BRICKS",
    "HARD_MAX_BRICKS",
    "SparseBrickSDF",
    "FreezeMask",
    "mesh_to_sparse_sdf",
    "apply_sculpt_op",
    "apply_sculpt_ops",
    "dual_contour_extract",
    "sculpt_mesh_roi",
    "port_drift_check",
]

BRICK_SIZE = 8
DEFAULT_MAX_BRICKS = 16_000
HARD_MAX_BRICKS = 65_536
_EPS = 1e-12


# --------------------------------------------------------------------------- #
# Exact Point-to-Triangle Distance & Fast Vectorized Ray-Parity Sign
# --------------------------------------------------------------------------- #

def _point_tri_dist_vec(p: np.ndarray, a: np.ndarray, b: np.ndarray,
                        c: np.ndarray) -> np.ndarray:
    """Exact Ericson closest-point distance from points ``p`` to triangles ``(a,b,c)``.

    Supports arbitrary leading broadcast dimensions ``(..., 3)``.
    """
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = np.einsum("...j,...j->...", ab, ap)
    d2 = np.einsum("...j,...j->...", ac, ap)

    bp = p - b
    d3 = np.einsum("...j,...j->...", ab, bp)
    d4 = np.einsum("...j,...j->...", ac, bp)

    cp = p - c
    d5 = np.einsum("...j,...j->...", ab, cp)
    d6 = np.einsum("...j,...j->...", ac, cp)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    # Default interior projection
    denom = va + vb + vc
    safe_den = np.where(np.abs(denom) > 1e-30, denom, 1.0)
    v_bary = vb / safe_den
    w_bary = vc / safe_den
    closest = a + ab * v_bary[..., None] + ac * w_bary[..., None]

    # Edge BC
    edge_bc_den = (d4 - d3) + (d5 - d6)
    safe_bc = np.where(np.abs(edge_bc_den) > 1e-30, edge_bc_den, 1.0)
    mask_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    closest = np.where(mask_bc[..., None],
                       b + ((d4 - d3) / safe_bc)[..., None] * (c - b), closest)

    # Edge AC
    safe_ac = np.where(np.abs(d2 - d6) > 1e-30, d2 - d6, 1.0)
    mask_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    closest = np.where(mask_ac[..., None],
                       a + (d2 / safe_ac)[..., None] * ac, closest)

    # Edge AB
    safe_ab = np.where(np.abs(d1 - d3) > 1e-30, d1 - d3, 1.0)
    mask_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    closest = np.where(mask_ab[..., None],
                       a + (d1 / safe_ab)[..., None] * ab, closest)

    # Vertex regions
    mask_c = (d6 >= 0.0) & (d5 <= d6)
    closest = np.where(mask_c[..., None], c, closest)
    mask_b = (d3 >= 0.0) & (d4 <= d3)
    closest = np.where(mask_b[..., None], b, closest)
    mask_a = (d1 <= 0.0) & (d2 <= 0.0)
    closest = np.where(mask_a[..., None], a, closest)

    diff = p - closest
    return np.sqrt(np.einsum("...j,...j->...", diff, diff))


def _unsigned_mesh_distance(points: np.ndarray, mesh: Mesh,
                            k_near: int = 20) -> np.ndarray:
    """Exact unsigned distance from ``(N, 3)`` points to triangle ``mesh``."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) == 0:
        return np.zeros((0,), dtype=np.float64)
    v = np.asarray(mesh.verts, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    n_tri = len(f)
    if n_tri == 0:
        return np.full(len(pts), np.inf, dtype=np.float64)
    tri = v[f]  # (T, 3, 3)
    out = np.empty(len(pts), dtype=np.float64)

    # Exact brute-force for small/coarse CAD meshes (immune to huge triangles!)
    if n_tri <= 256:
        chunk = max(64, min(4096, 262144 // max(n_tri, 1)))
        a, b, c = tri[:, 0][None, :, :], tri[:, 1][None, :, :], tri[:, 2][None, :, :]
        for s in range(0, len(pts), chunk):
            p = pts[s:s + chunk]
            dd = _point_tri_dist_vec(p[:, None, :], a, b, c)
            out[s:s + chunk] = dd.min(axis=1)
        return out

    # For dense meshes: 7 sample points per triangle (3 verts, 3 edge mids, centroid)
    # ensures large triangles near small ones are still discovered by cKDTree.
    v0, v1, v2 = tri[:, 0], tri[:, 1], tri[:, 2]
    m01 = 0.5 * (v0 + v1)
    m12 = 0.5 * (v1 + v2)
    m20 = 0.5 * (v2 + v0)
    cen = (v0 + v1 + v2) / 3.0
    samples = np.vstack([v0, v1, v2, m01, m12, m20, cen])
    tri_id_of = np.tile(np.arange(n_tri, dtype=np.int64), 7)
    tree = cKDTree(samples)
    kk = min(max(k_near, 12), len(samples))
    _, idx = tree.query(pts, k=kk, workers=-1)
    if kk == 1:
        idx = idx[:, None]
    cand_tris = tri_id_of[idx]

    # Also find any abnormally large triangles (> 4x median edge) and always test them
    e_len = np.maximum(
        np.linalg.norm(v1 - v0, axis=1),
        np.maximum(np.linalg.norm(v2 - v1, axis=1), np.linalg.norm(v0 - v2, axis=1)),
    )
    med_e = float(np.median(e_len))
    large_ids = np.nonzero(e_len > max(med_e * 4.0, 1e-9))[0]
    if len(large_ids) > 128:
        large_ids = large_ids[np.argsort(e_len[large_ids])[-128:]]

    chunk = 2048
    for s in range(0, len(pts), chunk):
        p = pts[s:s + chunk]
        ii = cand_tris[s:s + chunk]
        dd = _point_tri_dist_vec(p[:, None, :], tri[ii, 0], tri[ii, 1], tri[ii, 2])
        best = dd.min(axis=1)
        if len(large_ids) > 0:
            ld = _point_tri_dist_vec(
                p[:, None, :],
                tri[large_ids, 0][None, :, :],
                tri[large_ids, 1][None, :, :],
                tri[large_ids, 2][None, :, :],
            )
            best = np.minimum(best, ld.min(axis=1))
        out[s:s + chunk] = best
    return out


def _points_inside_ray_parity(points: np.ndarray, mesh: Mesh,
                              voxel_size: float) -> np.ndarray:
    """Exact inside/outside test for ``(N, 3)`` points via grouped +Z ray parity.

    Groups points sharing identical ``(x, y)`` columns (which is natural on a
    voxel grid) so each column only intersects triangles once.
    """
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n == 0:
        return np.zeros((0,), dtype=bool)
    v = np.asarray(mesh.verts, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    if len(f) == 0:
        return np.zeros((n,), dtype=bool)

    tri = v[f]
    v0, v1, v2 = tri[:, 0], tri[:, 1], tri[:, 2]
    e0x, e0y = v1[:, 0] - v0[:, 0], v1[:, 1] - v0[:, 1]
    e1x, e1y = v2[:, 0] - v0[:, 0], v2[:, 1] - v0[:, 1]
    den = e0x * e1y - e1x * e0y
    ok = np.abs(den) > 1e-24
    if not ok.any():
        return np.zeros((n,), dtype=bool)

    v0 = v0[ok]
    v1 = v1[ok]
    v2 = v2[ok]
    e0x, e0y = e0x[ok], e0y[ok]
    e1x, e1y = e1x[ok], e1y[ok]
    inv_den = 1.0 / den[ok]
    tx_lo = np.minimum(v0[:, 0], np.minimum(v1[:, 0], v2[:, 0]))
    tx_hi = np.maximum(v0[:, 0], np.maximum(v1[:, 0], v2[:, 0]))
    ty_lo = np.minimum(v0[:, 1], np.minimum(v1[:, 1], v2[:, 1]))
    ty_hi = np.maximum(v0[:, 1], np.maximum(v1[:, 1], v2[:, 1]))
    dz1 = v1[:, 2] - v0[:, 2]
    dz2 = v2[:, 2] - v0[:, 2]

    # Quantize (x, y) to group vertical columns cleanly
    q_scale = max(voxel_size * 1e-3, 1e-10)
    qx = np.round(pts[:, 0] / q_scale).astype(np.int64)
    qy = np.round(pts[:, 1] / q_scale).astype(np.int64)
    # Sort by (qx, qy) to iterate unique columns in contiguous slices
    order = np.lexsort((qy, qx))
    qx_s, qy_s = qx[order], qy[order]
    change = np.empty(n, dtype=bool)
    change[0] = True
    change[1:] = (qx_s[1:] != qx_s[:-1]) | (qy_s[1:] != qy_s[:-1])
    starts = np.nonzero(change)[0]
    ends = np.append(starts[1:], n)

    inside = np.zeros(n, dtype=bool)
    nudge_scale = max(voxel_size * 1e-5, 1e-11)
    for ci, (s0, s1) in enumerate(zip(starts, ends)):
        idx_slice = order[s0:s1]
        # Deterministic sub-cell irrational nudge avoids hitting mesh vertices/edges
        rx = float(pts[idx_slice[0], 0]) + nudge_scale * (((ci * 37 + 11) % 13) - 6.317)
        ry = float(pts[idx_slice[0], 1]) + nudge_scale * (((ci * 53 + 17) % 11) - 5.173)
        cand = (rx >= tx_lo) & (rx <= tx_hi) & (ry >= ty_lo) & (ry <= ty_hi)
        if not cand.any():
            continue
        px = rx - v0[cand, 0]
        py = ry - v0[cand, 1]
        idn = inv_den[cand]
        uu = (px * e1y[cand] - e1x[cand] * py) * idn
        vv = (e0x[cand] * py - px * e0y[cand]) * idn
        hit = (uu >= 0.0) & (vv >= 0.0) & (uu + vv <= 1.0)
        if not hit.any():
            continue
        c_idx = np.nonzero(cand)[0][hit]
        z_hits = v0[c_idx, 2] + uu[hit] * dz1[c_idx] + vv[hit] * dz2[c_idx]
        z_hits.sort()
        zs = pts[idx_slice, 2]
        ahead = len(z_hits) - np.searchsorted(z_hits, zs, side="right")
        inside[idx_slice] = (ahead & 1) == 1
    return inside


# --------------------------------------------------------------------------- #
# Wendland C2 Compact Falloff & FreezeMask
# --------------------------------------------------------------------------- #

def _wendland_c2(dist: np.ndarray, falloff: float) -> np.ndarray:
    """Compact C2 weight: 1.0 for dist <= 0, smooth decay to 0.0 at dist >= falloff."""
    if falloff <= 1e-12:
        return (dist <= 0.0).astype(np.float64)
    r = np.clip(dist / float(falloff), 0.0, 1.0)
    one_m = 1.0 - r
    return (one_m ** 4) * (4.0 * r + 1.0)


@dataclass
class FreezeMask:
    """Assembly port and region protection mask (all lengths in metres).

    Evaluates to ``1.0`` strictly inside keepout volumes (zero sculpt delta),
    decaying with C2 continuity to ``0.0`` over ``falloff``.
    """

    ports: list[dict[str, Any]] = field(default_factory=list)
    boxes: list[dict[str, Any]] = field(default_factory=list)
    spheres: list[dict[str, Any]] = field(default_factory=list)
    roi_fade_box: tuple[np.ndarray, np.ndarray, float] | None = None

    @classmethod
    def from_specs(
        cls,
        *,
        freeze_ports: Sequence[dict[str, Any]] | None = None,
        freeze_boxes: Sequence[dict[str, Any]] | None = None,
        freeze_spheres: Sequence[dict[str, Any]] | None = None,
        roi_fade_box: tuple[np.ndarray, np.ndarray, float] | None = None,
    ) -> "FreezeMask":
        norm_ports = []
        for i, p in enumerate(freeze_ports or []):
            if not isinstance(p, dict):
                raise AttaError("bad_arg", "freeze_ports[%d] must be a dict" % i,
                                path="freeze_ports[%d]" % i,
                                fix='pass {"origin":[x,y,z],"axis":[0,0,1],"radius":r,"height":h}')
            origin = np.asarray(p.get("origin", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(3)
            axis = np.asarray(p.get("axis", [0.0, 0.0, 1.0]), dtype=np.float64).reshape(3)
            ax_len = float(np.linalg.norm(axis))
            if ax_len <= _EPS:
                raise AttaError("bad_arg", "freeze port axis must be non-zero",
                                path="freeze_ports[%d].axis" % i, fix="use [0,0,1]")
            axis = axis / ax_len
            radius = float(p.get("radius", 0.005))
            height = float(p.get("height", radius * 2.0))
            falloff = float(p.get("falloff", max(radius * 0.5, 0.002)))
            if radius <= 0 or height < 0 or falloff < 0:
                raise AttaError("bad_arg", "freeze port radius/height/falloff invalid",
                                path="freeze_ports[%d]" % i,
                                fix="use positive radius and non-negative height/falloff")
            norm_ports.append({
                "id": str(p.get("id") or f"port_{i}"),
                "origin": origin,
                "axis": axis,
                "radius": radius,
                "height": height,
                "falloff": falloff,
            })

        norm_boxes = []
        for i, b in enumerate(freeze_boxes or []):
            bmin = np.asarray(b["min"], dtype=np.float64).reshape(3)
            bmax = np.asarray(b["max"], dtype=np.float64).reshape(3)
            if np.any(bmax < bmin):
                raise AttaError("bad_arg", "freeze_boxes[%d] must satisfy min <= max" % i,
                                path="freeze_boxes[%d]" % i, fix="order min <= max")
            falloff = float(b.get("falloff", 0.003))
            norm_boxes.append({"min": bmin, "max": bmax, "falloff": max(0.0, falloff)})

        norm_spheres = []
        for i, s in enumerate(freeze_spheres or []):
            center = np.asarray(s["center"], dtype=np.float64).reshape(3)
            radius = float(s["radius"])
            falloff = float(s.get("falloff", max(radius * 0.3, 0.002)))
            norm_spheres.append({"center": center, "radius": max(0.0, radius),
                                 "falloff": max(0.0, falloff)})

        return cls(ports=norm_ports, boxes=norm_boxes, spheres=norm_spheres,
                   roi_fade_box=roi_fade_box)

    @property
    def empty(self) -> bool:
        return (not self.ports and not self.boxes and not self.spheres
                and self.roi_fade_box is None)

    def evaluate(self, points: np.ndarray) -> np.ndarray:
        """Return freeze weight ``M(p)`` in ``[0, 1]`` for ``(N, 3)`` points."""
        pts = np.asarray(points, dtype=np.float64)
        mask = np.zeros(len(pts), dtype=np.float64)
        if len(pts) == 0:
            return mask

        for port in self.ports:
            rel = pts - port["origin"]
            axial = rel @ port["axis"]
            radial_vec = rel - axial[:, None] * port["axis"][None, :]
            r_dist = np.linalg.norm(radial_vec, axis=1) - port["radius"]
            half_h = 0.5 * port["height"]
            h_dist = np.abs(axial) - half_h
            # Exact cylinder exterior distance
            out_r = np.maximum(r_dist, 0.0)
            out_h = np.maximum(h_dist, 0.0)
            ext = np.hypot(out_r, out_h)
            inside_d = np.minimum(np.maximum(r_dist, h_dist), 0.0)
            sd = ext + inside_d
            mask = np.maximum(mask, _wendland_c2(sd, port["falloff"]))

        for box in self.boxes:
            center = 0.5 * (box["min"] + box["max"])
            half = 0.5 * (box["max"] - box["min"])
            q = np.abs(pts - center) - half
            sd = np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(np.max(q, axis=1), 0.0)
            mask = np.maximum(mask, _wendland_c2(sd, box["falloff"]))

        for sph in self.spheres:
            sd = np.linalg.norm(pts - sph["center"], axis=1) - sph["radius"]
            mask = np.maximum(mask, _wendland_c2(sd, sph["falloff"]))

        if self.roi_fade_box is not None:
            lo, hi, fade, active_faces = self.roi_fade_box
            # Only fade near ROI faces that actually slice through the base solid
            # (never freeze open-air faces outside the base mesh bounds!)
            d_in = np.full(len(pts), np.inf, dtype=np.float64)
            for ax in range(3):
                if active_faces[2 * ax]:
                    d_in = np.minimum(d_in, pts[:, ax] - lo[ax])
                if active_faces[2 * ax + 1]:
                    d_in = np.minimum(d_in, hi[ax] - pts[:, ax])
            if np.isfinite(d_in).any():
                mask = np.maximum(mask, _wendland_c2(d_in, fade))

        return np.clip(mask, 0.0, 1.0)


# --------------------------------------------------------------------------- #
# Sparse 8x8x8 Narrow-Band Brick SDF
# --------------------------------------------------------------------------- #

class SparseBrickSDF:
    """8x8x8 narrow-band sparse brick signed distance grid (metres).

    Only bricks intersecting ``|phi| <= band_voxels * voxel_size`` store dense
    8x8x8 ``float32`` arrays. Deep interior/exterior bricks are tracked by
    ``brick_signs`` (``-1`` inside, default ``+1`` outside).
    """

    def __init__(
        self,
        origin: Sequence[float],
        voxel_size: float,
        *,
        band_voxels: int = 3,
        max_bricks: int = DEFAULT_MAX_BRICKS,
        base_tag: str = "base",
    ):
        org = np.asarray(origin, dtype=np.float64).reshape(3)
        if not np.isfinite(org).all():
            raise AttaError("bad_arg", "origin must be 3 finite metres", path="origin",
                            fix="pass finite [x, y, z]")
        h = float(voxel_size)
        if not math.isfinite(h) or h <= 0.0:
            raise AttaError("bad_arg", "voxel_size must be positive and finite",
                            path="voxel_size", fix="pass voxel_size > 0")
        bv = int(band_voxels)
        if bv < 2 or bv > 12:
            raise AttaError("bad_arg", "band_voxels must be in [2, 12]",
                            path="band_voxels", fix="use band_voxels=3")
        mb = int(max_bricks)
        if mb < 1 or mb > HARD_MAX_BRICKS:
            raise AttaError("bad_arg", f"max_bricks must be in [1, {HARD_MAX_BRICKS}]",
                            path="max_bricks", fix=f"use max_bricks <= {HARD_MAX_BRICKS}")
        self.origin = org
        self.voxel_size = h
        self.band_voxels = bv
        self.band_dist = float(bv) * h
        self.brick_size = BRICK_SIZE
        self.max_bricks = mb
        self.bricks: dict[tuple[int, int, int], np.ndarray] = {}
        self.brick_signs: dict[tuple[int, int, int], int] = {}
        self.base_tag: str = str(base_tag or "base").strip() or "base"
        # Sparse semantic tag weight fields: tag_name -> {brick_key -> (8,8,8) float32 in [0,1]}
        self.tag_fields: dict[str, dict[tuple[int, int, int], np.ndarray]] = {}
        self._domain_min_brick: np.ndarray | None = None
        self._domain_max_brick: np.ndarray | None = None

    def _update_domain(self, bkey: tuple[int, int, int]) -> None:
        arr = np.array(bkey, dtype=np.int64)
        if self._domain_min_brick is None:
            self._domain_min_brick = arr.copy()
            self._domain_max_brick = arr.copy()
        else:
            self._domain_min_brick = np.minimum(self._domain_min_brick, arr)
            self._domain_max_brick = np.maximum(self._domain_max_brick, arr)

    def ensure_brick(self, bkey: tuple[int, int, int]) -> np.ndarray:
        """Return existing brick array or allocate initialized from background sign."""
        arr = self.bricks.get(bkey)
        if arr is not None:
            return arr
        if len(self.bricks) >= self.max_bricks:
            raise AttaError(
                "sculpt_budget",
                f"sparse SDF brick count exceeded max_bricks={self.max_bricks}",
                path="max_bricks",
                fix="increase voxel_size, narrow roi_bbox, or raise max_bricks",
                details={"n_bricks": len(self.bricks), "max_bricks": self.max_bricks},
            )
        sign = self.brick_signs.get(bkey, 1)
        arr = np.full((BRICK_SIZE, BRICK_SIZE, BRICK_SIZE),
                      float(sign) * self.band_dist, dtype=np.float32)
        self.bricks[bkey] = arr
        self._update_domain(bkey)
        return arr

    def allocate_bbox(self, lo: np.ndarray, hi: np.ndarray,
                      pad: float | None = None) -> list[tuple[int, int, int]]:
        """Allocate all bricks intersecting ``[lo - pad, hi + pad]``."""
        p = self.band_dist if pad is None else float(pad)
        blo = np.floor((lo - p - self.origin) / (self.voxel_size * BRICK_SIZE)).astype(np.int64)
        bhi = np.floor((hi + p - self.origin) / (self.voxel_size * BRICK_SIZE)).astype(np.int64)
        keys = []
        est = int(np.prod(bhi - blo + 1))
        if est > self.max_bricks:
            raise AttaError(
                "sculpt_budget",
                f"operation bbox requires {est} bricks, exceeding max_bricks={self.max_bricks}",
                path="voxel_size",
                fix="increase voxel_size or restrict operation size",
            )
        for bx in range(int(blo[0]), int(bhi[0]) + 1):
            for by in range(int(blo[1]), int(bhi[1]) + 1):
                for bz in range(int(blo[2]), int(bhi[2]) + 1):
                    k = (bx, by, bz)
                    self.ensure_brick(k)
                    keys.append(k)
        return keys

    def brick_world_coords(self, bkey: tuple[int, int, int]) -> np.ndarray:
        """Return ``(512, 3)`` world coordinates of all voxels in brick ``bkey``."""
        bx, by, bz = bkey
        ix = bx * BRICK_SIZE + np.arange(BRICK_SIZE, dtype=np.float64)
        iy = by * BRICK_SIZE + np.arange(BRICK_SIZE, dtype=np.float64)
        iz = bz * BRICK_SIZE + np.arange(BRICK_SIZE, dtype=np.float64)
        gx, gy, gz = np.meshgrid(ix, iy, iz, indexing="ij")
        pts = np.empty((BRICK_SIZE ** 3, 3), dtype=np.float64)
        pts[:, 0] = self.origin[0] + gx.ravel() * self.voxel_size
        pts[:, 1] = self.origin[1] + gy.ravel() * self.voxel_size
        pts[:, 2] = self.origin[2] + gz.ravel() * self.voxel_size
        return pts

    def active_voxel_coords(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(ijk_int64 (M,3), world_pts (M,3))`` for all allocated bricks."""
        if not self.bricks:
            return np.zeros((0, 3), dtype=np.int64), np.zeros((0, 3), dtype=np.float64)
        local = np.mgrid[0:BRICK_SIZE, 0:BRICK_SIZE, 0:BRICK_SIZE].reshape(3, -1).T  # (512, 3)
        keys = list(self.bricks.keys())
        b_arr = np.asarray(keys, dtype=np.int64) * BRICK_SIZE
        ijk = (b_arr[:, None, :] + local[None, :, :]).reshape(-1, 3)
        pts = self.origin[None, :] + ijk.astype(np.float64) * self.voxel_size
        return ijk, pts

    def values_at_ijk(self, ijk: np.ndarray) -> np.ndarray:
        """Vectorized lookup of grid values at integer coordinates ``(N, 3)``."""
        coords = np.asarray(ijk, dtype=np.int64)
        n = len(coords)
        if n == 0:
            return np.zeros((0,), dtype=np.float64)
        b_coords = np.floor_divide(coords, BRICK_SIZE)
        l_coords = coords - b_coords * BRICK_SIZE
        out = np.full(n, self.band_dist, dtype=np.float64)

        # Group by brick key via packed int64 keys (supports negative bricks via offset)
        bmin = b_coords.min(axis=0)
        rel = b_coords - bmin
        span = rel.max(axis=0) + 1
        sy, sz = int(span[1]), int(span[2])
        packed = (rel[:, 0] * sy + rel[:, 1]) * sz + rel[:, 2]
        order = np.argsort(packed)
        p_sorted = packed[order]
        change = np.empty(n, dtype=bool)
        change[0] = True
        change[1:] = p_sorted[1:] != p_sorted[:-1]
        starts = np.nonzero(change)[0]
        ends = np.append(starts[1:], n)

        bricks = self.bricks
        signs = self.brick_signs
        bd = self.band_dist
        for s0, s1 in zip(starts, ends):
            sl = order[s0:s1]
            first = sl[0]
            bk = (int(b_coords[first, 0]), int(b_coords[first, 1]), int(b_coords[first, 2]))
            arr = bricks.get(bk)
            if arr is not None:
                lc = l_coords[sl]
                out[sl] = arr[lc[:, 0], lc[:, 1], lc[:, 2]]
            else:
                out[sl] = float(signs.get(bk, 1)) * bd
        return out

    def sample(self, points: np.ndarray) -> np.ndarray:
        """Trilinear interpolation of sparse SDF at arbitrary world points ``(N, 3)``."""
        pts = np.asarray(points, dtype=np.float64)
        if len(pts) == 0:
            return np.zeros((0,), dtype=np.float64)
        g = (pts - self.origin[None, :]) / self.voxel_size
        i0 = np.floor(g).astype(np.int64)
        f = g - i0
        fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]

        # Batch all 8 corner lookups in one vectorized call
        offsets = np.array([
            [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
            [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
        ], dtype=np.int64)
        all_ijk = (i0[:, None, :] + offsets[None, :, :]).reshape(-1, 3)
        vals = self.values_at_ijk(all_ijk).reshape(len(pts), 8)

        c00 = vals[:, 0] * (1.0 - fx) + vals[:, 1] * fx
        c10 = vals[:, 2] * (1.0 - fx) + vals[:, 3] * fx
        c01 = vals[:, 4] * (1.0 - fx) + vals[:, 5] * fx
        c11 = vals[:, 6] * (1.0 - fx) + vals[:, 7] * fx
        c0 = c00 * (1.0 - fy) + c10 * fy
        c1 = c01 * (1.0 - fy) + c11 * fy
        return c0 * (1.0 - fz) + c1 * fz

    def gradient(self, points: np.ndarray, eps: float | None = None) -> np.ndarray:
        """Central-difference gradient ``∇φ`` at ``(N, 3)`` world points."""
        pts = np.asarray(points, dtype=np.float64)
        n = len(pts)
        if n == 0:
            return np.zeros((0, 3), dtype=np.float64)
        e = 0.5 * self.voxel_size if eps is None else float(eps)
        probes = np.empty((6 * n, 3), dtype=np.float64)
        for ax in range(3):
            p_plus = pts.copy()
            p_plus[:, ax] += e
            p_minus = pts.copy()
            p_minus[:, ax] -= e
            probes[(2 * ax) * n:(2 * ax + 1) * n] = p_plus
            probes[(2 * ax + 1) * n:(2 * ax + 2) * n] = p_minus
        vals = self.sample(probes).reshape(6, n)
        inv2e = 1.0 / (2.0 * e)
        return np.column_stack([
            (vals[0] - vals[1]) * inv2e,
            (vals[2] - vals[3]) * inv2e,
            (vals[4] - vals[5]) * inv2e,
        ])

    def paint_tag_brick(
        self,
        tag: str | None,
        bkey: tuple[int, int, int],
        weights_flat: np.ndarray,
        *,
        mode: str = "max",
        attenuate_others: bool = False,
    ) -> None:
        """Paint/diffuse a semantic weight channel ``[0, 1]`` into sparse brick ``bkey``."""
        if not tag:
            return
        tname = str(tag).strip()
        if not tname:
            return
        w = np.clip(np.asarray(weights_flat, dtype=np.float64).ravel(), 0.0, 1.0)
        if len(w) != BRICK_SIZE ** 3 or float(w.max()) <= 1e-6:
            return
        w3 = w.reshape(BRICK_SIZE, BRICK_SIZE, BRICK_SIZE)
        if attenuate_others:
            inv_w3 = (1.0 - w3).astype(np.float32)
            for other_tag, other_bricks in self.tag_fields.items():
                if other_tag == tname:
                    continue
                ob = other_bricks.get(bkey)
                if ob is not None:
                    other_bricks[bkey] = ob * inv_w3
        tbricks = self.tag_fields.setdefault(tname, {})
        cur = tbricks.get(bkey)
        if cur is None:
            tbricks[bkey] = w3.astype(np.float32)
        elif mode == "blend":
            # Exact smooth partition-of-unity blend: cur*(1 - w) + w
            tbricks[bkey] = (cur.astype(np.float64) * (1.0 - w3) + w3).astype(np.float32)
        else:
            tbricks[bkey] = np.maximum(cur, w3.astype(np.float32))

    def tag_values_at_ijk(self, tag: str, ijk: np.ndarray) -> np.ndarray:
        """Vectorized lookup of sparse semantic tag weights in ``[0, 1]`` at integer ``(N, 3)``."""
        coords = np.asarray(ijk, dtype=np.int64)
        n = len(coords)
        if n == 0:
            return np.zeros((0,), dtype=np.float64)
        tbricks = self.tag_fields.get(tag)
        if not tbricks:
            return np.zeros(n, dtype=np.float64)
        b_coords = np.floor_divide(coords, BRICK_SIZE)
        l_coords = coords - b_coords * BRICK_SIZE
        out = np.zeros(n, dtype=np.float64)

        bmin = b_coords.min(axis=0)
        rel = b_coords - bmin
        span = rel.max(axis=0) + 1
        sy, sz = int(span[1]), int(span[2])
        packed = (rel[:, 0] * sy + rel[:, 1]) * sz + rel[:, 2]
        order = np.argsort(packed)
        p_sorted = packed[order]
        change = np.empty(n, dtype=bool)
        change[0] = True
        change[1:] = p_sorted[1:] != p_sorted[:-1]
        starts = np.nonzero(change)[0]
        ends = np.append(starts[1:], n)

        for s0, s1 in zip(starts, ends):
            sl = order[s0:s1]
            first = sl[0]
            bk = (int(b_coords[first, 0]), int(b_coords[first, 1]), int(b_coords[first, 2]))
            arr = tbricks.get(bk)
            if arr is not None:
                lc = l_coords[sl]
                out[sl] = arr[lc[:, 0], lc[:, 1], lc[:, 2]]
        return out

    def sample_tag(self, tag: str, points: np.ndarray) -> np.ndarray:
        """Trilinear interpolation of sparse semantic tag weight ``[0, 1]`` at ``(N, 3)`` points."""
        pts = np.asarray(points, dtype=np.float64)
        if len(pts) == 0:
            return np.zeros((0,), dtype=np.float64)
        if tag not in self.tag_fields or not self.tag_fields[tag]:
            return np.zeros(len(pts), dtype=np.float64)
        g = (pts - self.origin[None, :]) / self.voxel_size
        i0 = np.floor(g).astype(np.int64)
        f = g - i0
        fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]
        offsets = np.array([
            [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
            [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
        ], dtype=np.int64)
        all_ijk = (i0[:, None, :] + offsets[None, :, :]).reshape(-1, 3)
        vals = self.tag_values_at_ijk(tag, all_ijk).reshape(len(pts), 8)
        c00 = vals[:, 0] * (1.0 - fx) + vals[:, 1] * fx
        c10 = vals[:, 2] * (1.0 - fx) + vals[:, 3] * fx
        c01 = vals[:, 4] * (1.0 - fx) + vals[:, 5] * fx
        c11 = vals[:, 6] * (1.0 - fx) + vals[:, 7] * fx
        c0 = c00 * (1.0 - fy) + c10 * fy
        c1 = c01 * (1.0 - fy) + c11 * fy
        return np.clip(c0 * (1.0 - fz) + c1 * fz, 0.0, 1.0)

    def prune_far_bricks(self, keep_margin: float | None = None) -> int:
        """Drop bricks entirely outside narrow band, preserving their interior/exterior sign."""
        thr = self.band_dist if keep_margin is None else float(keep_margin)
        removed = 0
        for bk in list(self.bricks.keys()):
            arr = self.bricks[bk]
            if float(np.min(np.abs(arr))) > thr:
                self.brick_signs[bk] = -1 if float(arr.flat[0]) < 0.0 else 1
                del self.bricks[bk]
                for tbricks in self.tag_fields.values():
                    tbricks.pop(bk, None)
                removed += 1
        return removed

    def memory_stats(self) -> dict[str, Any]:
        """Honest sparse allocation and effective resolution metrics."""
        n_bricks = len(self.bricks)
        alloc_voxels = n_bricks * (BRICK_SIZE ** 3)
        if self._domain_min_brick is not None and self._domain_max_brick is not None:
            b_span = (self._domain_max_brick - self._domain_min_brick + 1).astype(int)
            total_bricks = int(np.prod(b_span))
            vshape = [int(b_span[i] * BRICK_SIZE) for i in range(3)]
        else:
            total_bricks = max(n_bricks, 1)
            vshape = [0, 0, 0]
        return {
            "brick_size": BRICK_SIZE,
            "n_bricks": n_bricks,
            "total_virtual_bricks": total_bricks,
            "allocated_voxels": alloc_voxels,
            "virtual_grid_shape": vshape,
            "effective_resolution": max(vshape) if vshape else 0,
            "sparsity_ratio": round(n_bricks / max(total_bricks, 1), 4),
            "voxel_size_mm": round(self.voxel_size * 1000.0, 4),
            "band_voxels": self.band_voxels,
            "memory_mb": round((alloc_voxels * 4) / (1024.0 * 1024.0), 3),
            "semantic_tags": sorted(self.tag_fields.keys()),
        }


# --------------------------------------------------------------------------- #
# Exact Mesh -> Narrow-Band SparseBrickSDF Conversion
# --------------------------------------------------------------------------- #

def mesh_to_sparse_sdf(
    mesh: Mesh,
    voxel_size: float,
    *,
    roi_bbox: Sequence[Sequence[float]] | None = None,
    band_voxels: int = 3,
    max_bricks: int = DEFAULT_MAX_BRICKS,
    base_tag: str = "base",
) -> SparseBrickSDF:
    """Convert any closed triangle ``Mesh`` into a narrow-band ``SparseBrickSDF``.

    Only bricks whose padded bounding boxes intersect mesh triangles are
    evaluated with exact Ericson point-to-triangle distances and ray parity.
    Deep interior bricks receive ``brick_signs = -1`` without allocating 8^3 data.
    """
    if not isinstance(mesh, Mesh) or len(mesh.faces) == 0:
        raise AttaError("bad_arg", "mesh_to_sparse_sdf requires a non-empty Mesh",
                        path="mesh", fix="build a closed solid mesh first")
    h = float(voxel_size)
    if not math.isfinite(h) or h <= 0.0:
        raise AttaError("bad_arg", "voxel_size must be positive and finite",
                        path="voxel_size", fix="pass voxel_size > 0 in metres")

    verts = np.asarray(mesh.verts, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    band_dist = float(band_voxels) * h
    pad = band_dist + 2.0 * h

    if roi_bbox is not None:
        rb = np.asarray(roi_bbox, dtype=np.float64)
        if rb.shape != (2, 3) or not np.isfinite(rb).all() or np.any(rb[1] <= rb[0]):
            raise AttaError("bad_arg", "roi_bbox must be [[xmin,ymin,zmin],[xmax,ymax,zmax]]",
                            path="roi_bbox", fix="order min < max")
        dom_lo = rb[0] - pad
        dom_hi = rb[1] + pad
    else:
        dom_lo = verts.min(axis=0) - pad
        dom_hi = verts.max(axis=0) + pad

    # Align origin cleanly to a voxel multiple slightly below dom_lo
    origin = dom_lo - h
    grid = SparseBrickSDF(origin, h, band_voxels=band_voxels, max_bricks=max_bricks,
                          base_tag=base_tag)

    b_span = np.floor((dom_hi - origin) / (h * BRICK_SIZE)).astype(np.int64)
    b_lo_dom = np.zeros(3, dtype=np.int64)
    b_hi_dom = np.maximum(b_span, 0)
    grid._domain_min_brick = b_lo_dom.copy()
    grid._domain_max_brick = b_hi_dom.copy()

    # Step 1: Rasterize every triangle's band-padded AABB into brick indices
    tri = verts[faces]
    t_lo = tri.min(axis=1) - (band_dist + h)
    t_hi = tri.max(axis=1) + (band_dist + h)
    # Keep triangles overlapping the domain
    overlap = np.all(t_hi >= dom_lo, axis=1) & np.all(t_lo <= dom_hi, axis=1)
    tri_lo = t_lo[overlap]
    tri_hi = t_hi[overlap]

    brick_step = h * BRICK_SIZE
    cand_set: set[tuple[int, int, int]] = set()
    if len(tri_lo) > 0:
        tb_lo = np.maximum(b_lo_dom, np.floor((tri_lo - origin) / brick_step).astype(np.int64))
        tb_hi = np.minimum(b_hi_dom, np.floor((tri_hi - origin) / brick_step).astype(np.int64))
        for i in range(len(tb_lo)):
            x0, y0, z0 = int(tb_lo[i, 0]), int(tb_lo[i, 1]), int(tb_lo[i, 2])
            x1, y1, z1 = int(tb_hi[i, 0]), int(tb_hi[i, 1]), int(tb_hi[i, 2])
            for bx in range(x0, x1 + 1):
                for by in range(y0, y1 + 1):
                    for bz in range(z0, z1 + 1):
                        cand_set.add((bx, by, bz))
                        if len(cand_set) > max_bricks * 2:
                            raise AttaError(
                                "sculpt_budget",
                                f"surface touches > {max_bricks * 2} candidate bricks",
                                path="voxel_size",
                                fix="increase voxel_size or restrict roi_bbox",
                            )

    # Step 2: Classify coarse interior signs for unallocated bricks in domain
    total_dom_bricks = int(np.prod(b_hi_dom - b_lo_dom + 1))
    if total_dom_bricks <= 200_000:
        bx_g, by_g, bz_g = np.meshgrid(
            np.arange(b_lo_dom[0], b_hi_dom[0] + 1, dtype=np.int64),
            np.arange(b_lo_dom[1], b_hi_dom[1] + 1, dtype=np.int64),
            np.arange(b_lo_dom[2], b_hi_dom[2] + 1, dtype=np.int64),
            indexing="ij",
        )
        all_b = np.column_stack([bx_g.ravel(), by_g.ravel(), bz_g.ravel()])
        centers = origin[None, :] + (all_b.astype(np.float64) + 0.5) * brick_step
        in_b = _points_inside_ray_parity(centers, mesh, h)
        for bk_row in all_b[in_b]:
            bk = (int(bk_row[0]), int(bk_row[1]), int(bk_row[2]))
            if bk not in cand_set:
                grid.brick_signs[bk] = -1

    # Step 3: Evaluate exact signed distance for all voxels in candidate bricks
    cand_list = sorted(cand_set)
    if not cand_list:
        return grid

    local = np.mgrid[0:BRICK_SIZE, 0:BRICK_SIZE, 0:BRICK_SIZE].reshape(3, -1).T  # (512, 3)
    # Process in chunks of bricks to bound scratch memory and prune far bricks early
    brick_chunk = 256
    for s in range(0, len(cand_list), brick_chunk):
        batch = cand_list[s:s + brick_chunk]
        b_arr = np.asarray(batch, dtype=np.int64) * BRICK_SIZE
        ijk = (b_arr[:, None, :] + local[None, :, :]).reshape(-1, 3)
        pts = origin[None, :] + ijk.astype(np.float64) * h
        udist = _unsigned_mesh_distance(pts, mesh)
        inside = _points_inside_ray_parity(pts, mesh, h)
        sdist = np.where(inside, -udist, udist).astype(np.float32)
        blocks = sdist.reshape(len(batch), BRICK_SIZE, BRICK_SIZE, BRICK_SIZE)
        # Keep only bricks genuinely intersecting the narrow band
        keep_thr = band_dist
        for bi, bk in enumerate(batch):
            blk = blocks[bi]
            if float(np.min(np.abs(blk))) <= keep_thr:
                if len(grid.bricks) >= max_bricks:
                    raise AttaError(
                        "sculpt_budget",
                        f"narrow-band bricks exceeded max_bricks={max_bricks}",
                        path="max_bricks",
                        fix="increase voxel_size or raise max_bricks",
                    )
                grid.bricks[bk] = blk.copy()
                grid._update_domain(bk)
            else:
                if float(blk.flat[0]) < 0.0:
                    grid.brick_signs[bk] = -1

    return grid


# --------------------------------------------------------------------------- #
# Primitive SDF Evaluators & Procedural 3D Noise (FBM / Ridged / Worley)
# --------------------------------------------------------------------------- #

def _eval_primitive_sdf(spec: dict[str, Any], pts: np.ndarray,
                        input_meshes: dict[str, Mesh] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate a primitive or referenced mesh SDF at ``pts`` and return ``(val, lo, hi)``."""
    if "mesh_ref" in spec and spec["mesh_ref"]:
        ref = str(spec["mesh_ref"])
        if not input_meshes or ref not in input_meshes:
            raise AttaError("unknown_input", f"unknown mesh_ref {ref!r}",
                            path="mesh_ref", fix="provide mesh_ref in input_meshes")
        m = input_meshes[ref]
        bb = m.bbox()
        lo, hi = np.asarray(bb["min"], dtype=np.float64), np.asarray(bb["max"], dtype=np.float64)
        if len(pts) == 0:
            return np.zeros((0,), dtype=np.float64), lo, hi
        ud = _unsigned_mesh_distance(pts, m)
        ins = _points_inside_ray_parity(pts, m, max(float(bb["diag"]) * 1e-3, 1e-5))
        return np.where(ins, -ud, ud), lo, hi

    kind = str(spec.get("primitive") or spec.get("shape") or spec.get("kind") or "sphere").lower()
    center = np.asarray(spec.get("center", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(3)
    if kind == "sphere":
        r = float(spec.get("radius", 0.01))
        lo, hi = center - r, center + r
        if len(pts) == 0:
            return np.zeros((0,), dtype=np.float64), lo, hi
        return np.linalg.norm(pts - center, axis=1) - r, lo, hi

    if kind == "box":
        size = np.asarray(spec.get("size", [0.02, 0.02, 0.02]), dtype=np.float64).reshape(3)
        rnd = float(spec.get("round", 0.0))
        lo, hi = center - 0.5 * size, center + 0.5 * size
        if len(pts) == 0:
            return np.zeros((0,), dtype=np.float64), lo, hi
        return sdfkit.box(pts[:, 0], pts[:, 1], pts[:, 2], size=size, center=center, round_r=rnd), lo, hi

    if kind == "cylinder":
        r = float(spec.get("radius", 0.01))
        h = float(spec.get("height", 0.02))
        ax = str(spec.get("axis", "z")).lower()
        ext = np.array([r, r, 0.5 * h])
        if ax == "x":
            ext = np.array([0.5 * h, r, r])
        elif ax == "y":
            ext = np.array([r, 0.5 * h, r])
        lo, hi = center - ext, center + ext
        if len(pts) == 0:
            return np.zeros((0,), dtype=np.float64), lo, hi
        return sdfkit.cylinder(pts[:, 0], pts[:, 1], pts[:, 2], radius=r, height=h, center=center, axis=ax), lo, hi

    if kind == "capsule":
        a = np.asarray(spec.get("a", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(3)
        b = np.asarray(spec.get("b", [0.0, 0.0, 0.02]), dtype=np.float64).reshape(3)
        r = float(spec.get("radius", 0.005))
        lo = np.minimum(a, b) - r
        hi = np.maximum(a, b) + r
        if len(pts) == 0:
            return np.zeros((0,), dtype=np.float64), lo, hi
        ab = b - a
        ab2 = float(ab @ ab)
        if ab2 <= 1e-24:
            return np.linalg.norm(pts - a, axis=1) - r, lo, hi
        t = np.clip(((pts - a) @ ab) / ab2, 0.0, 1.0)
        proj = a[None, :] + t[:, None] * ab[None, :]
        return np.linalg.norm(pts - proj, axis=1) - r, lo, hi

    if kind == "torus":
        major = float(spec.get("major_radius", 0.02))
        minor = float(spec.get("minor_radius", 0.005))
        ax = str(spec.get("axis", "z")).lower()
        ext = np.array([major + minor, major + minor, minor])
        if ax == "x":
            ext = np.array([minor, major + minor, major + minor])
        elif ax == "y":
            ext = np.array([major + minor, minor, major + minor])
        lo, hi = center - ext, center + ext
        if len(pts) == 0:
            return np.zeros((0,), dtype=np.float64), lo, hi
        return sdfkit.torus(pts[:, 0], pts[:, 1], pts[:, 2], major=major, minor=minor, center=center, axis=ax), lo, hi

    if kind == "cone":
        r_bot = float(spec.get("r_bottom", spec.get("radius", 0.01)))
        r_top = float(spec.get("r_top", 0.0))
        h = float(spec.get("height", 0.02))
        r_max = max(r_bot, r_top)
        ext = np.array([r_max, r_max, 0.5 * h])
        lo, hi = center - ext, center + ext
        if len(pts) == 0:
            return np.zeros((0,), dtype=np.float64), lo, hi
        return sdfkit.cone(pts[:, 0], pts[:, 1], pts[:, 2], r_bottom=r_bot, r_top=r_top, height=h, center=center), lo, hi

    raise AttaError("bad_arg", f"unknown sculpt primitive {kind!r}",
                    path="primitive", fix="use sphere, box, cylinder, capsule, torus, cone, or mesh_ref")


def _worley_3d(x: np.ndarray, y: np.ndarray, z: np.ndarray, seed: int = 0) -> np.ndarray:
    """Vectorized 3D Worley / cellular Voronoi F1 distance in ``[0, ~1.2]``."""
    ix = np.floor(x).astype(np.int64)
    iy = np.floor(y).astype(np.int64)
    iz = np.floor(z).astype(np.int64)
    min_d2 = np.full(len(x), 1e9, dtype=np.float64)
    s = np.uint64(int(seed) & 0xFFFFFFFF)
    for dx in (-1, 0, 1):
        cx = ix + dx
        hx = (cx.astype(np.uint64) * np.uint64(73856093)) ^ s
        for dy in (-1, 0, 1):
            cy = iy + dy
            hxy = hx ^ (cy.astype(np.uint64) * np.uint64(19349663))
            for dz in (-1, 0, 1):
                cz = iz + dz
                h = hxy ^ (cz.astype(np.uint64) * np.uint64(83492791))
                # SplitMix-like deterministic hash into [0, 1) jitter per cell
                h1 = ((h ^ (h >> np.uint64(16))) * np.uint64(0x45D9F3B)) & np.uint64(0xFFFFFFFF)
                h2 = ((h1 ^ (h1 >> np.uint64(13))) * np.uint64(0x27D4EB2D)) & np.uint64(0xFFFFFFFF)
                h3 = ((h2 ^ (h2 >> np.uint64(15))) * np.uint64(0x165667B1)) & np.uint64(0xFFFFFFFF)
                px = cx.astype(np.float64) + (h1.astype(np.float64) / 4294967296.0)
                py = cy.astype(np.float64) + (h2.astype(np.float64) / 4294967296.0)
                pz = cz.astype(np.float64) + (h3.astype(np.float64) / 4294967296.0)
                d2 = (x - px) ** 2 + (y - py) ** 2 + (z - pz) ** 2
                min_d2 = np.minimum(min_d2, d2)
    return np.sqrt(min_d2)


def _eval_mask_dict(mask_spec: dict[str, Any] | None, pts: np.ndarray,
                    grid: SparseBrickSDF) -> np.ndarray:
    """Evaluate optional spatial/normal mask in ``[0, 1]`` for procedural/smooth ops."""
    w = np.ones(len(pts), dtype=np.float64)
    if not mask_spec:
        return w
    if "sphere" in mask_spec or ("center" in mask_spec and "radius" in mask_spec):
        sp = mask_spec.get("sphere", mask_spec)
        c = np.asarray(sp["center"], dtype=np.float64).reshape(3)
        r = float(sp["radius"])
        fall = float(sp.get("falloff", max(r * 0.25, grid.voxel_size * 2.0)))
        d = np.linalg.norm(pts - c, axis=1) - r
        w *= _wendland_c2(d, fall)
    if "bbox" in mask_spec:
        bb = np.asarray(mask_spec["bbox"], dtype=np.float64)
        c = 0.5 * (bb[0] + bb[1])
        half = 0.5 * (bb[1] - bb[0])
        fall = float(mask_spec.get("falloff", grid.voxel_size * 2.0))
        q = np.abs(pts - c) - half
        sd = np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(np.max(q, axis=1), 0.0)
        w *= _wendland_c2(sd, fall)
    if "normal_dir" in mask_spec:
        nd = np.asarray(mask_spec["normal_dir"], dtype=np.float64).reshape(3)
        nd = nd / max(float(np.linalg.norm(nd)), _EPS)
        g = grid.gradient(pts)
        gn = np.linalg.norm(g, axis=1, keepdims=True)
        nrm = g / np.where(gn > _EPS, gn, 1.0)
        dot = nrm @ nd
        min_dot = float(mask_spec.get("normal_min_dot", 0.2))
        w *= np.clip((dot - min_dot) / max(1.0 - min_dot, 1e-6), 0.0, 1.0)
    return w


# --------------------------------------------------------------------------- #
# Declarative Sculpt Operations
# --------------------------------------------------------------------------- #

def _polyline_closest(pts: np.ndarray, poly: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(dist, t_global in [0,1], closest_pt)`` from ``(N,3)`` pts to polyline ``(K,3)``."""
    seg_a = poly[:-1]  # (S, 3)
    seg_b = poly[1:]
    ab = seg_b - seg_a
    seg_len = np.linalg.norm(ab, axis=1)
    ab2 = np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-24)
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    total = max(float(cum[-1]), 1e-12)

    n = len(pts)
    best_d2 = np.full(n, np.inf, dtype=np.float64)
    best_t = np.zeros(n, dtype=np.float64)
    best_c = np.zeros((n, 3), dtype=np.float64)
    for si in range(len(seg_a)):
        a = seg_a[si]
        v = ab[si]
        t_loc = np.clip(((pts - a) @ v) / ab2[si], 0.0, 1.0)
        c = a[None, :] + t_loc[:, None] * v[None, :]
        d2 = np.einsum("ij,ij->i", pts - c, pts - c)
        better = d2 < best_d2
        if better.any():
            best_d2[better] = d2[better]
            best_t[better] = (cum[si] + t_loc[better] * seg_len[si]) / total
            best_c[better] = c[better]
    return np.sqrt(best_d2), best_t, best_c


def _bricks_in_bbox(grid: SparseBrickSDF, lo: np.ndarray, hi: np.ndarray,
                    *, allocate: bool = False) -> list[tuple[int, int, int]]:
    """Return brick keys overlapping ``[lo, hi]`` (existing only unless ``allocate=True``)."""
    step = grid.voxel_size * BRICK_SIZE
    blo = np.floor((lo - grid.origin) / step).astype(np.int64)
    bhi = np.floor((hi - grid.origin) / step).astype(np.int64)
    if allocate:
        return grid.allocate_bbox(lo, hi, pad=0.0)
    out = []
    for bk in grid.bricks:
        if (blo[0] <= bk[0] <= bhi[0]
                and blo[1] <= bk[1] <= bhi[1]
                and blo[2] <= bk[2] <= bhi[2]):
            out.append(bk)
    return out


def apply_sculpt_op(
    grid: SparseBrickSDF,
    op_spec: dict[str, Any],
    *,
    freeze_mask: FreezeMask | None = None,
    input_meshes: dict[str, Mesh] | None = None,
) -> dict[str, Any]:
    """Apply one declarative sculpt brush operation to ``grid`` in place (metres)."""
    if not isinstance(op_spec, dict) or not op_spec.get("op"):
        raise AttaError("bad_arg", "sculpt op must be a dict with 'op'",
                        path="ops", fix='pass {"op": "curve_carve", ...}')
    op = str(op_spec["op"]).strip().lower()
    fm = freeze_mask if (freeze_mask is not None and not freeze_mask.empty) else None
    raw_tag = op_spec.get("tag") or op_spec.get("label") or op_spec.get("weight_name")
    tag = str(raw_tag).strip() if raw_tag else None

    # ---- 1. Smooth / Hard CSG (union / subtract / intersect) ----
    if op in ("smooth_union", "smooth_subtract", "smooth_intersect",
              "union", "subtract", "intersect"):
        prim = op_spec.get("target") or op_spec
        k = float(op_spec.get("blend", op_spec.get("k", op_spec.get("smooth_radius", 0.0))))
        if op.startswith("smooth_") and k <= 0.0:
            # Allow 'radius' as blend only when primitive spec is nested under 'target'
            if "target" in op_spec and "radius" in op_spec:
                k = float(op_spec["radius"])
            else:
                k = max(grid.voxel_size * 3.0, 0.002)
        _, p_lo, p_hi = _eval_primitive_sdf(prim, np.zeros((0, 3)), input_meshes)
        pad = grid.band_dist + k + grid.voxel_size * 2.0
        # Allocate bricks overlapping the added/modified region
        if op in ("smooth_union", "union", "smooth_subtract", "subtract"):
            keys = grid.allocate_bbox(p_lo, p_hi, pad=pad)
        else:
            keys = list(grid.bricks.keys())

        k_tag = max(k, grid.voxel_size * 1.5)
        touched = 0
        for bk in keys:
            pts = grid.brick_world_coords(bk)
            old_v = grid.bricks[bk].ravel().astype(np.float64)
            other, _, _ = _eval_primitive_sdf(prim, pts, input_meshes)
            if op in ("smooth_union", "union"):
                res = sdfkit.smooth_union(old_v, other, k) if k > 0 else sdfkit.union(old_v, other)
            elif op in ("smooth_subtract", "subtract"):
                res = sdfkit.smooth_subtract(old_v, other, k) if k > 0 else sdfkit.subtract(old_v, other)
            else:
                res = sdfkit.smooth_intersect(old_v, other, k) if k > 0 else sdfkit.intersect(old_v, other)
            m = fm.evaluate(pts) if fm is not None else None
            if m is not None:
                res = old_v * m + res * (1.0 - m)
            grid.bricks[bk] = res.reshape(BRICK_SIZE, BRICK_SIZE, BRICK_SIZE).astype(np.float32)
            if tag:
                if op in ("smooth_union", "union"):
                    # Exact smin blend fraction: 1.0 deep in new part, 0.0 in base, smooth C1 across fillet
                    w_tag = np.clip(0.5 + 0.5 * (old_v - other) / k_tag, 0.0, 1.0)
                    if m is not None:
                        w_tag = w_tag * (1.0 - m)
                    grid.paint_tag_brick(tag, bk, w_tag, mode="blend", attenuate_others=True)
                elif op in ("smooth_subtract", "subtract"):
                    # Tag the newly carved/cut boundary where -other dominates old_v
                    w_tag = np.clip(0.5 + 0.5 * (-other - old_v) / k_tag, 0.0, 1.0)
                    if m is not None:
                        w_tag = w_tag * (1.0 - m)
                    grid.paint_tag_brick(tag, bk, w_tag, mode="max", attenuate_others=False)
                else:
                    w_tag = np.clip(0.5 + 0.5 * (other - old_v) / k_tag, 0.0, 1.0)
                    if m is not None:
                        w_tag = w_tag * (1.0 - m)
                    grid.paint_tag_brick(tag, bk, w_tag, mode="max", attenuate_others=False)
            touched += 1
        rep = {"op": op, "bricks_touched": touched, "blend_mm": round(k * 1000.0, 4)}
        if tag:
            rep["tag"] = tag
        return rep

    # ---- 2. 3D Spline Stroke Sculpting (curve_carve / curve_ridge) ----
    if op in ("curve_carve", "curve_ridge"):
        raw_pts = np.asarray(op_spec.get("points"), dtype=np.float64)
        if raw_pts.ndim != 2 or raw_pts.shape[1] != 3 or len(raw_pts) < 2:
            raise AttaError("bad_arg", f"{op}.points must be (K>=2, 3)",
                            path="points", fix="pass [[x,y,z], ...] with at least 2 points")
        width = float(op_spec.get("width", 0.004))
        depth = float(op_spec.get("depth", 0.002))
        if width <= 0 or depth <= 0:
            raise AttaError("bad_arg", f"{op} width and depth must be > 0",
                            path="width", fix="pass positive width and depth")
        profile = str(op_spec.get("profile", "v_groove")).lower()
        taper_s = float(np.clip(op_spec.get("taper_start", 0.1), 0.0, 0.49))
        taper_e = float(np.clip(op_spec.get("taper_end", 0.1), 0.0, 0.49))
        # Resample via Catmull-Rom when >= 3 control points
        if len(raw_pts) >= 3:
            poly = _curves.catmull_rom(raw_pts, samples_per_seg=max(6, int(op_spec.get("samples_per_seg", 10))))
        else:
            poly = raw_pts
        half_w = 0.5 * width
        pad = half_w + depth + grid.band_dist + grid.voxel_size * 2.0
        lo = poly.min(axis=0) - pad
        hi = poly.max(axis=0) + pad
        # Allocate bricks inside the tight stroke bbox so deep carves crossing into
        # previously unallocated interior bricks never create brick-boundary seams.
        keys = _bricks_in_bbox(grid, lo, hi, allocate=True)
        sign = +1.0 if op == "curve_carve" else -1.0

        touched = 0
        for bk in keys:
            pts = grid.brick_world_coords(bk)
            old_v = grid.bricks[bk].ravel().astype(np.float64)
            d_curve, t_param, _ = _polyline_closest(pts, poly)
            # Measure cross-sectional distance tangent to the surface so a groove
            # of depth D carves uniformly down to D into the surface!
            # Perpendicular radius approx: sqrt(max(0, d_curve^2 - old_v^2)) inside surface band
            d_tang = np.sqrt(np.maximum(0.0, d_curve ** 2 - np.minimum(old_v, 0.0) ** 2))
            u = np.clip(d_tang / max(half_w, _EPS), 0.0, 1.0)
            if profile in ("v", "v_groove"):
                prof = 1.0 - u
            elif profile in ("u", "u_groove", "round"):
                prof = np.sqrt(np.maximum(0.0, 1.0 - u * u))
            elif profile in ("bevel", "flat"):
                prof = np.clip((1.0 - u) / 0.35, 0.0, 1.0)
            else:
                prof = _wendland_c2(d_tang, half_w)

            # Smooth longitudinal taper at ends
            taper = np.ones_like(t_param)
            if taper_s > 1e-6:
                ts = np.clip(t_param / taper_s, 0.0, 1.0)
                taper *= ts * ts * (3.0 - 2.0 * ts)
            if taper_e > 1e-6:
                te = np.clip((1.0 - t_param) / taper_e, 0.0, 1.0)
                taper *= te * te * (3.0 - 2.0 * te)

            # Restrict influence along depth envelope so opposite thin wall isn't punctured blindly
            depth_env = _wendland_c2(np.abs(old_v) - depth, max(depth + grid.voxel_size * 2.0, half_w))
            w_eff = prof * taper * depth_env
            if fm is not None:
                w_eff = w_eff * (1.0 - fm.evaluate(pts))
            delta = sign * depth * w_eff
            if np.any(delta != 0.0):
                grid.bricks[bk] = (old_v + delta).reshape(BRICK_SIZE, BRICK_SIZE, BRICK_SIZE).astype(np.float32)
                if tag:
                    grid.paint_tag_brick(tag, bk, w_eff, mode="max")
                touched += 1
        rep = {"op": op, "bricks_touched": touched, "width_mm": round(width * 1000.0, 3),
               "depth_mm": round(depth * 1000.0, 3), "profile": profile}
        if tag:
            rep["tag"] = tag
        return rep

    # ---- 3. Localized Radial / Ellipsoidal Clay Blob / Inflate / Dent ----
    if op in ("clay_blob", "inflate", "dent"):
        center = np.asarray(op_spec.get("center", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(3)
        if "radii" in op_spec and op_spec["radii"] is not None:
            radii = np.asarray(op_spec["radii"], dtype=np.float64).reshape(3)
        else:
            r = float(op_spec.get("radius", 0.01))
            radii = np.array([r, r, r], dtype=np.float64)
        if np.any(radii <= 0.0):
            raise AttaError("bad_arg", f"{op} radius/radii must be > 0",
                            path="radius", fix="pass positive radius")
        strength = float(op_spec.get("strength", op_spec.get("depth", float(radii.min()) * 0.3)))
        sign = +1.0 if op == "dent" else -1.0
        if "sign" in op_spec:
            sign = -float(op_spec["sign"])  # +1 additive -> negative SDF delta
        pad = radii + abs(strength) + grid.band_dist
        lo, hi = center - pad, center + pad
        # Allocate bricks for both additive blobs and deep subtractive dents so
        # newly exposed interior surfaces never stop at an unallocated brick wall.
        keys = _bricks_in_bbox(grid, lo, hi, allocate=True)
        touched = 0
        for bk in keys:
            pts = grid.brick_world_coords(bk)
            old_v = grid.bricks[bk].ravel().astype(np.float64)
            q = (pts - center[None, :]) / radii[None, :]
            r_norm = np.linalg.norm(q, axis=1)
            w = _wendland_c2(r_norm, 1.0)
            if fm is not None:
                w = w * (1.0 - fm.evaluate(pts))
            delta = sign * strength * w
            if np.any(delta != 0.0):
                grid.bricks[bk] = (old_v + delta).reshape(BRICK_SIZE, BRICK_SIZE, BRICK_SIZE).astype(np.float32)
                if tag:
                    grid.paint_tag_brick(tag, bk, w, mode="max")
                touched += 1
        rep = {"op": op, "bricks_touched": touched, "strength_mm": round(strength * 1000.0, 3)}
        if tag:
            rep["tag"] = tag
        return rep

    # ---- 4. Pinch Crease (sharpens organic/mecha ridge along 3D spline) ----
    if op == "pinch_crease":
        raw_pts = np.asarray(op_spec.get("points"), dtype=np.float64)
        if raw_pts.ndim != 2 or raw_pts.shape[1] != 3 or len(raw_pts) < 2:
            raise AttaError("bad_arg", "pinch_crease.points must be (K>=2, 3)",
                            path="points", fix="pass [[x,y,z], ...]")
        width = float(op_spec.get("width", 0.008))
        strength = float(op_spec.get("strength", 0.002))
        poly = _curves.catmull_rom(raw_pts, samples_per_seg=8) if len(raw_pts) >= 3 else raw_pts
        pad = width + abs(strength) + grid.band_dist
        keys = _bricks_in_bbox(grid, poly.min(axis=0) - pad, poly.max(axis=0) + pad, allocate=True)
        touched = 0
        for bk in keys:
            pts = grid.brick_world_coords(bk)
            old_v = grid.bricks[bk].ravel().astype(np.float64)
            d_curve, _, _ = _polyline_closest(pts, poly)
            # Mexican-hat / sharp-ridge kernel: lifts center sharply, pinches flanks slightly inward
            u = np.clip(d_curve / max(width, _EPS), 0.0, 1.0)
            ridge = ((1.0 - u) ** 3) * (1.0 - 2.2 * u)
            fm_w = (1.0 - fm.evaluate(pts)) if fm is not None else 1.0
            delta = -strength * ridge * fm_w
            if np.any(delta != 0.0):
                grid.bricks[bk] = (old_v + delta).reshape(BRICK_SIZE, BRICK_SIZE, BRICK_SIZE).astype(np.float32)
                if tag:
                    grid.paint_tag_brick(tag, bk, ((1.0 - u) ** 2) * fm_w, mode="max")
                touched += 1
        rep = {"op": op, "bricks_touched": touched, "width_mm": round(width * 1000.0, 3)}
        if tag:
            rep["tag"] = tag
        return rep

    # ---- 5. Narrow-Band Local Laplacian / Curvature Flow Smoothing ----
    if op == "local_smooth":
        iters = max(1, min(20, int(op_spec.get("iterations", 3))))
        lam = float(np.clip(op_spec.get("strength", 0.35), 0.01, 0.5))
        mask_spec = op_spec.get("mask")
        if mask_spec is None and ("center" in op_spec or "bbox" in op_spec):
            mask_spec = op_spec
        if mask_spec and "bbox" in mask_spec:
            bb = np.asarray(mask_spec["bbox"], dtype=np.float64)
            keys = _bricks_in_bbox(grid, bb[0] - grid.voxel_size * 2, bb[1] + grid.voxel_size * 2)
        elif mask_spec and "center" in mask_spec and "radius" in mask_spec:
            c = np.asarray(mask_spec["center"], dtype=np.float64).reshape(3)
            r = float(mask_spec["radius"]) + float(mask_spec.get("falloff", grid.voxel_size * 3))
            keys = _bricks_in_bbox(grid, c - r, c + r)
        else:
            keys = list(grid.bricks.keys())

        local = np.mgrid[0:BRICK_SIZE, 0:BRICK_SIZE, 0:BRICK_SIZE].reshape(3, -1).T
        nbr_offs = np.array([
            [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
        ], dtype=np.int64)
        for _ in range(iters):
            next_vals: dict[tuple[int, int, int], np.ndarray] = {}
            for bk in keys:
                base_ijk = np.array(bk, dtype=np.int64) * BRICK_SIZE + local
                cur = grid.bricks[bk].ravel().astype(np.float64)
                pts = grid.origin[None, :] + base_ijk.astype(np.float64) * grid.voxel_size
                w = _eval_mask_dict(mask_spec, pts, grid)
                if fm is not None:
                    w *= (1.0 - fm.evaluate(pts))
                if not np.any(w > 1e-6):
                    continue
                nbr_ijk = (base_ijk[:, None, :] + nbr_offs[None, :, :]).reshape(-1, 3)
                nbr_v = grid.values_at_ijk(nbr_ijk).reshape(len(base_ijk), 6)
                avg = nbr_v.mean(axis=1)
                updated = cur + (lam * w) * (avg - cur)
                next_vals[bk] = updated.reshape(BRICK_SIZE, BRICK_SIZE, BRICK_SIZE).astype(np.float32)
            for bk, arr in next_vals.items():
                grid.bricks[bk] = arr
        return {"op": op, "bricks_touched": len(keys), "iterations": iters}

    # ---- 6. Procedural 3D Micro-Relief (FBM / Ridged / Worley Scales) ----
    if op == "procedural_micro":
        pattern = str(op_spec.get("pattern", "fbm")).lower()
        amp = float(op_spec.get("amplitude", 0.0015))
        wl = float(op_spec.get("wavelength", 0.008))
        octaves = max(1, min(6, int(op_spec.get("octaves", 3))))
        seed = int(op_spec.get("seed", 0))
        mask_spec = op_spec.get("mask")
        if wl <= 0.0:
            raise AttaError("bad_arg", "procedural_micro.wavelength must be > 0",
                            path="wavelength", fix="pass wavelength > 0")
        keys = list(grid.bricks.keys())
        if mask_spec and "bbox" in mask_spec:
            bb = np.asarray(mask_spec["bbox"], dtype=np.float64)
            keys = _bricks_in_bbox(grid, bb[0] - grid.voxel_size * 2, bb[1] + grid.voxel_size * 2)
        elif mask_spec and "center" in mask_spec and "radius" in mask_spec:
            c = np.asarray(mask_spec["center"], dtype=np.float64).reshape(3)
            r = float(mask_spec["radius"]) + float(mask_spec.get("falloff", grid.voxel_size * 3))
            keys = _bricks_in_bbox(grid, c - r, c + r)

        touched = 0
        for bk in keys:
            pts = grid.brick_world_coords(bk)
            old_v = grid.bricks[bk].ravel().astype(np.float64)
            w = _eval_mask_dict(mask_spec, pts, grid)
            if fm is not None:
                w *= (1.0 - fm.evaluate(pts))
            if not np.any(w > 1e-6):
                continue
            q = pts / wl
            if pattern == "worley":
                # Scale-like pebble relief: high in cell centers, grooved at cell walls
                f1 = _worley_3d(q[:, 0], q[:, 1], q[:, 2], seed=seed)
                noise = (0.5 - np.clip(f1, 0.0, 1.0)) * 2.0
            elif pattern == "ridged":
                raw = sdfkit.fbm(q[:, 0], q[:, 1], q[:, 2], octaves=octaves, seed=seed)
                noise = (1.0 - np.abs(raw)) * 2.0 - 1.0
            else:
                noise = sdfkit.fbm(q[:, 0], q[:, 1], q[:, 2], octaves=octaves, seed=seed)
            # Negative SDF delta pushes surface outward where noise > 0
            delta = -amp * noise * w
            grid.bricks[bk] = (old_v + delta).reshape(BRICK_SIZE, BRICK_SIZE, BRICK_SIZE).astype(np.float32)
            if tag:
                grid.paint_tag_brick(tag, bk, np.clip(w * np.abs(noise), 0.0, 1.0), mode="max")
            touched += 1
        rep = {"op": op, "pattern": pattern, "bricks_touched": touched,
               "amplitude_mm": round(amp * 1000.0, 3)}
        if tag:
            rep["tag"] = tag
        return rep

    # ---- 7. 2.5D Surface Relief / VDM Projection into Sparse SDF ----
    if op == "relief_2d":
        height_arr = np.asarray(op_spec.get("heightmap"), dtype=np.float64)
        if height_arr.ndim not in (2, 3) or height_arr.shape[0] < 2 or height_arr.shape[1] < 2:
            raise AttaError("bad_arg", "relief_2d.heightmap must be (H>=2, W>=2) or (H, W, 3)",
                            path="heightmap", fix="pass 2D heightmap or 3-channel VDM array")
        is_vdm = height_arr.ndim == 3 and height_arr.shape[2] >= 3
        h_scalar = height_arr[:, :, 2] if is_vdm else height_arr
        H, W = h_scalar.shape
        depth = float(op_spec.get("depth", 0.002))
        mapping = str(op_spec.get("mapping", "tangent_frame")).lower()
        edge_fade = float(np.clip(op_spec.get("edge_falloff", 0.15), 0.0, 0.49))

        def _bilinear_sample(u01: np.ndarray, v01: np.ndarray) -> np.ndarray:
            x = np.clip(u01, 0.0, 1.0) * (W - 1)
            y = np.clip(v01, 0.0, 1.0) * (H - 1)
            x0 = np.floor(x).astype(np.int64)
            y0 = np.floor(y).astype(np.int64)
            x1 = np.minimum(x0 + 1, W - 1)
            y1 = np.minimum(y0 + 1, H - 1)
            tx = x - x0
            ty = y - y0
            v00 = h_scalar[y0, x0]
            v10 = h_scalar[y0, x1]
            v01_ = h_scalar[y1, x0]
            v11 = h_scalar[y1, x1]
            return ((v00 * (1 - tx) + v10 * tx) * (1 - ty)
                    + (v01_ * (1 - tx) + v11 * tx) * ty)

        if mapping == "triplanar":
            tile = float(op_spec.get("tile_size", 0.05))
            keys = list(grid.bricks.keys())
            touched = 0
            for bk in keys:
                pts = grid.brick_world_coords(bk)
                old_v = grid.bricks[bk].ravel().astype(np.float64)
                g = grid.gradient(pts)
                gn = np.linalg.norm(g, axis=1, keepdims=True)
                nrm = np.abs(g / np.where(gn > _EPS, gn, 1.0)) ** 4.0
                nrm /= np.maximum(nrm.sum(axis=1, keepdims=True), 1e-6)
                q = np.mod(pts / max(tile, _EPS), 1.0)
                hx = _bilinear_sample(q[:, 1], q[:, 2])
                hy = _bilinear_sample(q[:, 0], q[:, 2])
                hz = _bilinear_sample(q[:, 0], q[:, 1])
                hval = nrm[:, 0] * hx + nrm[:, 1] * hy + nrm[:, 2] * hz
                fm_w = (1.0 - fm.evaluate(pts)) if fm is not None else 1.0
                delta = -depth * hval * fm_w
                grid.bricks[bk] = (old_v + delta).reshape(BRICK_SIZE, BRICK_SIZE, BRICK_SIZE).astype(np.float32)
                if tag:
                    grid.paint_tag_brick(tag, bk, np.clip(np.abs(hval) * fm_w, 0.0, 1.0), mode="max")
                touched += 1
            rep = {"op": op, "mapping": mapping, "bricks_touched": touched}
            if tag:
                rep["tag"] = tag
            return rep

        # tangent_frame or planar projection
        origin = np.asarray(op_spec.get("origin", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(3)
        u_ax = np.asarray(op_spec.get("u_axis", [1.0, 0.0, 0.0]), dtype=np.float64).reshape(3)
        v_ax = np.asarray(op_spec.get("v_axis", [0.0, 1.0, 0.0]), dtype=np.float64).reshape(3)
        n_ax = np.asarray(op_spec.get("normal", np.cross(u_ax, v_ax)), dtype=np.float64).reshape(3)
        u_ax = u_ax / max(float(np.linalg.norm(u_ax)), _EPS)
        v_ax = v_ax / max(float(np.linalg.norm(v_ax)), _EPS)
        n_ax = n_ax / max(float(np.linalg.norm(n_ax)), _EPS)
        su = float(op_spec.get("size_u", 0.04))
        sv = float(op_spec.get("size_v", su))
        max_n = float(op_spec.get("normal_depth", max(abs(depth) * 3.0, 0.5 * max(su, sv))))
        # Bounding box of tangent patch
        corners = np.array([
            origin + a * (0.5 * su) * u_ax + b * (0.5 * sv) * v_ax + c * max_n * n_ax
            for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)
        ])
        keys = _bricks_in_bbox(grid, corners.min(axis=0) - grid.band_dist,
                               corners.max(axis=0) + grid.band_dist, allocate=True)
        touched = 0
        for bk in keys:
            pts = grid.brick_world_coords(bk)
            old_v = grid.bricks[bk].ravel().astype(np.float64)
            rel = pts - origin[None, :]
            pu = (rel @ u_ax) / max(su, _EPS) + 0.5
            pv = (rel @ v_ax) / max(sv, _EPS) + 0.5
            pn = rel @ n_ax
            inside_uv = (pu >= 0.0) & (pu <= 1.0) & (pv >= 0.0) & (pv <= 1.0) & (np.abs(pn) <= max_n)
            if not inside_uv.any():
                continue
            hval = np.zeros(len(pts), dtype=np.float64)
            hval[inside_uv] = _bilinear_sample(pu[inside_uv], pv[inside_uv])
            # Smooth rectangular/circular border fade
            if edge_fade > 1e-6:
                d_edge = np.minimum(np.minimum(pu, 1.0 - pu), np.minimum(pv, 1.0 - pv))
                fade = np.clip(d_edge / edge_fade, 0.0, 1.0)
                fade = fade * fade * (3.0 - 2.0 * fade)
            else:
                fade = inside_uv.astype(np.float64)
            n_fade = _wendland_c2(np.abs(pn) - 0.5 * max_n, 0.5 * max_n)
            fm_w = (1.0 - fm.evaluate(pts)) if fm is not None else 1.0
            delta = -depth * hval * fade * n_fade * fm_w
            if np.any(delta != 0.0):
                grid.bricks[bk] = (old_v + delta).reshape(BRICK_SIZE, BRICK_SIZE, BRICK_SIZE).astype(np.float32)
                if tag:
                    grid.paint_tag_brick(tag, bk, np.clip(np.abs(hval) * fade * n_fade * fm_w, 0.0, 1.0), mode="max")
                touched += 1
        rep = {"op": op, "mapping": mapping, "bricks_touched": touched,
               "depth_mm": round(depth * 1000.0, 3)}
        if tag:
            rep["tag"] = tag
        return rep

    raise AttaError(
        "bad_arg", f"unknown sculpt op {op!r}", path="op",
        fix="use smooth_union, smooth_subtract, smooth_intersect, curve_carve, "
            "curve_ridge, clay_blob, inflate, dent, pinch_crease, local_smooth, "
            "procedural_micro, or relief_2d",
    )


def apply_sculpt_ops(
    grid: SparseBrickSDF,
    ops: Sequence[dict[str, Any]],
    *,
    freeze_mask: FreezeMask | None = None,
    input_meshes: dict[str, Mesh] | None = None,
) -> list[dict[str, Any]]:
    """Apply a sequence of declarative sculpt operations to ``grid``."""
    return [
        apply_sculpt_op(grid, op, freeze_mask=freeze_mask, input_meshes=input_meshes)
        for op in (ops or [])
    ]


# --------------------------------------------------------------------------- #
# Hermite QEF + Batched SVD Dual Contouring (Ju et al. 2002)
# --------------------------------------------------------------------------- #

_CUBE_CORNERS = np.array([
    [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
    [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
], dtype=np.int64)

_CUBE_EDGES = np.array([
    [0, 1], [2, 3], [4, 5], [6, 7],  # X edges
    [0, 2], [1, 3], [4, 6], [5, 7],  # Y edges
    [0, 4], [1, 5], [2, 6], [3, 7],  # Z edges
], dtype=np.int64)


def _ensure_watertight_manifold(verts: np.ndarray, tris: np.ndarray) -> Mesh:
    """Orient and ensure a closed 2-manifold triangle mesh (cleaning rare DC saddle pinches)."""
    m = oriented(weld(Mesh(verts, tris, {"kind": "dual_contour"}), 1e-9))
    topo = topology(m)
    if topo["closed"] and topo["non_manifold_edges"] == 0 and topo["degenerate_faces"] == 0:
        return m
    # Fallback cleanup via manifold3d (resolves rare sub-voxel checkerboard saddle edges)
    try:
        import manifold3d
        mf = manifold3d.Manifold(
            manifold3d.Mesh(
                vert_properties=np.asarray(m.verts, dtype=np.float32),
                tri_verts=np.asarray(m.faces, dtype=np.uint32),
            )
        )
        out_m = mf.to_mesh()
        v_out = np.asarray(out_m.vert_properties[:, :3], dtype=np.float64)
        f_out = np.asarray(out_m.tri_verts, dtype=np.int64)
        if len(f_out) > 0:
            cleaned = oriented(Mesh(v_out, f_out, dict(m.meta)))
            if topology(cleaned)["closed"]:
                return cleaned
    except Exception:
        pass
    return m


def _extract_quad_creases(
    verts: np.ndarray,
    quads: np.ndarray,
    sharp_angle_deg: float,
) -> tuple[dict[tuple[int, int], float], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized dihedral sharp-crease detection & unique edge graph for all-quad DC meshes."""
    n_v = len(verts)
    q_n0 = np.cross(verts[quads[:, 1]] - verts[quads[:, 0]], verts[quads[:, 2]] - verts[quads[:, 0]])
    q_n1 = np.cross(verts[quads[:, 2]] - verts[quads[:, 0]], verts[quads[:, 3]] - verts[quads[:, 0]])
    qn = q_n0 + q_n1
    qn_len = np.linalg.norm(qn, axis=1, keepdims=True)
    qn = qn / np.where(qn_len > _EPS, qn_len, 1.0)

    e0 = np.concatenate([quads[:, 0], quads[:, 1], quads[:, 2], quads[:, 3]])
    e1 = np.concatenate([quads[:, 1], quads[:, 2], quads[:, 3], quads[:, 0]])
    u = np.minimum(e0, e1)
    v_ = np.maximum(e0, e1)
    q_idx = np.tile(np.arange(len(quads), dtype=np.int64), 4)

    ek_int = u * max(n_v, 1) + v_
    order = np.argsort(ek_int)
    ek_s = ek_int[order]
    q_s = q_idx[order]
    u_s = u[order]
    v_s = v_[order]

    change = np.empty(len(ek_s) + 1, dtype=bool)
    change[0] = True
    change[-1] = True
    if len(ek_s) > 1:
        change[1:-1] = ek_s[1:] != ek_s[:-1]
    breaks = np.nonzero(change)[0]
    starts = breaks[:-1]
    counts = np.diff(breaks)

    two_mask = counts == 2
    s2 = starts[two_mask]
    cos_thr = math.cos(math.radians(float(sharp_angle_deg)))
    if len(s2) > 0:
        dots = np.einsum("ij,ij->i", qn[q_s[s2]], qn[q_s[s2 + 1]])
        sharp = dots < cos_thr
        sharp_u = u_s[s2[sharp]]
        sharp_v = v_s[s2[sharp]]
    else:
        sharp_u = np.zeros(0, dtype=np.int64)
        sharp_v = np.zeros(0, dtype=np.int64)

    creases: dict[tuple[int, int], float] = {
        (int(a), int(b)): 1.0 for a, b in zip(sharp_u.tolist(), sharp_v.tolist())
    }
    bad_s = starts[~two_mask]
    if len(bad_s) > 0:
        bad_verts = np.unique(np.concatenate([u_s[bad_s], v_s[bad_s]]))
    else:
        bad_verts = np.zeros(0, dtype=np.int64)
    uniq_u = u_s[starts]
    uniq_v = v_s[starts]
    return creases, uniq_u, uniq_v, sharp_u, sharp_v, bad_verts


def _fair_dual_contour_verts(
    verts: np.ndarray,
    quads: np.ndarray,
    uniq_u: np.ndarray,
    uniq_v: np.ndarray,
    sharp_u: np.ndarray,
    sharp_v: np.ndarray,
    bad_verts: np.ndarray,
    grid: SparseBrickSDF,
    *,
    iters: int = 2,
    reproject_sdf: bool = False,
    freeze_mask: FreezeMask | None = None,
) -> np.ndarray:
    """Feature-preserving pure tangential fairing for all-quad Dual Contouring meshes.

    Relaxes quad vertices strictly within their local tangent planes to erase
    Manhattan voxel contour staircasing and improve quad aspect ratios &
    planarity with zero volume shrinkage and zero checkerboard oscillation.
    Sharp corners (crease degree >= 3), crease dart tips, boundary/non-manifold
    vertices, and frozen assembly ports are pinned; sharp ridges (degree 2)
    slide only along their 1D crease curves.
    """
    n_v = len(verts)
    if n_v == 0 or iters <= 0 or len(uniq_u) == 0:
        return verts

    h = grid.voxel_size
    v_init = verts.copy()
    cur = verts.copy()

    crease_deg = np.zeros(n_v, dtype=np.int64)
    if len(sharp_u) > 0:
        crease_deg += np.bincount(sharp_u, minlength=n_v)
        crease_deg += np.bincount(sharp_v, minlength=n_v)

    smooth_mask = crease_deg == 0
    crease_line_mask = crease_deg == 2
    if len(bad_verts) > 0:
        smooth_mask[bad_verts] = False
        crease_line_mask[bad_verts] = False

    free_w = np.ones(n_v, dtype=np.float64)
    if freeze_mask is not None and not freeze_mask.empty:
        free_w = np.clip(1.0 - freeze_mask.evaluate(cur), 0.0, 1.0)
        smooth_mask &= free_w > 0.05
        crease_line_mask &= free_w > 0.05

    if not smooth_mask.any() and not crease_line_mask.any():
        return verts

    deg = np.bincount(uniq_u, minlength=n_v) + np.bincount(uniq_v, minlength=n_v)
    deg_safe = np.maximum(deg, 1).astype(np.float64)
    has_cl = bool(crease_line_mask.any() and len(sharp_u) > 0)
    max_disp = 0.38 * h
    sm_idx = np.nonzero(smooth_mask)[0]
    lam = 0.35

    for _ in range(int(iters)):
        if len(sm_idx) > 0:
            # Area-weighted quad vertex normals (smoother than finite-diff voxel gradients)
            qn = (
                np.cross(cur[quads[:, 1]] - cur[quads[:, 0]], cur[quads[:, 2]] - cur[quads[:, 0]])
                + np.cross(cur[quads[:, 2]] - cur[quads[:, 0]], cur[quads[:, 3]] - cur[quads[:, 0]])
            )
            vn = np.zeros_like(cur)
            for ci in range(4):
                np.add.at(vn, quads[:, ci], qn)
            vnn = np.linalg.norm(vn[sm_idx], axis=1, keepdims=True)
            n_sm = vn[sm_idx] / np.where(vnn > 1e-12, vnn, 1.0)

            acc = np.zeros_like(cur)
            np.add.at(acc, uniq_u, cur[uniq_v])
            np.add.at(acc, uniq_v, cur[uniq_u])
            lap_sm = (acc[sm_idx] / deg_safe[sm_idx, None]) - cur[sm_idx]
            # Strict tangential projection: zero dome flattening / zero volume shrinkage
            lap_t = lap_sm - np.einsum("ij,ij->i", lap_sm, n_sm)[:, None] * n_sm
            cur[sm_idx] += (lam * free_w[sm_idx, None]) * lap_t

        if has_cl:
            c_acc = np.zeros_like(cur)
            np.add.at(c_acc, sharp_u, cur[sharp_v])
            np.add.at(c_acc, sharp_v, cur[sharp_u])
            c_lap = (0.5 * c_acc) - cur
            cur[crease_line_mask] += (0.25 * free_w[crease_line_mask, None]) * c_lap[crease_line_mask]

        dv = cur - v_init
        dv_len = np.linalg.norm(dv, axis=1)
        over = dv_len > max_disp
        if over.any():
            cur[over] = v_init[over] + dv[over] * (max_disp / dv_len[over, None])

    if reproject_sdf and len(sm_idx) > 0:
        max_proj_disp = 0.45 * h
        fw_m = free_w[sm_idx]
        for _ in range(2):
            p = cur[sm_idx]
            phi = grid.sample(p)
            g = grid.gradient(p, eps=0.5 * h)
            g2 = np.einsum("ij,ij->i", g, g)
            valid_g = g2 > 1e-10
            step_n = np.where(valid_g, phi / np.where(valid_g, g2, 1.0), 0.0)
            step_n = np.clip(step_n, -0.25 * h, 0.25 * h) * fw_m
            cur[sm_idx] = p - step_n[:, None] * g
            dv = cur[sm_idx] - v_init[sm_idx]
            dv_len = np.linalg.norm(dv, axis=1)
            over = dv_len > max_proj_disp
            if over.any():
                oid = sm_idx[over]
                cur[oid] = v_init[oid] + dv[over] * (max_proj_disp / dv_len[over, None])

    return cur


def dual_contour_extract(
    grid: SparseBrickSDF,
    *,
    qef_lambda: float = 0.05,
    svd_tol_ratio: float = 0.1,
    sharp_angle_deg: float = 35.0,
    clamp_margin: float = 0.0,
    post_smooth_iters: int = 2,
    reproject_sdf: bool = False,
    freeze_mask: FreezeMask | None = None,
    make_watertight: bool = True,
    extract_quads: bool = True,
) -> dict[str, Any]:
    """Extract a sharp-feature-preserving all-quad & triangle mesh via Hermite QEF Dual Contouring.

    Returns dict ``{mesh, quads, quad_mesh, info}``.
    """
    if not grid.bricks:
        raise AttaError("sculpt_empty", "sparse SDF has no allocated bricks",
                        path="grid", fix="convert a mesh or add a solid primitive first")

    h = grid.voxel_size
    origin = grid.origin
    local = np.mgrid[0:BRICK_SIZE, 0:BRICK_SIZE, 0:BRICK_SIZE].reshape(3, -1).T  # (512, 3)

    # 1. Gather candidate cells (each voxel ijk in allocated bricks is the min-corner of a cell)
    keys = list(grid.bricks.keys())
    b_arr = np.asarray(keys, dtype=np.int64) * BRICK_SIZE
    cell_ijk = (b_arr[:, None, :] + local[None, :, :]).reshape(-1, 3)

    # Fetch 8 corner values for all candidate cells in one vectorized query
    c_ijk = (cell_ijk[:, None, :] + _CUBE_CORNERS[None, :, :]).reshape(-1, 3)
    c_vals = grid.values_at_ijk(c_ijk).reshape(len(cell_ijk), 8)
    inside = c_vals < 0.0
    active_mask = inside.any(axis=1) & (~inside.all(axis=1))
    if not active_mask.any():
        raise AttaError("sculpt_empty", "sparse SDF contains no zero-isosurface crossing",
                        path="grid", fix="check sculpt ops or increase solid radius")

    a_ijk = cell_ijk[active_mask]      # (C, 3)
    a_vals = c_vals[active_mask]       # (C, 8)
    a_in = inside[active_mask]         # (C, 8)
    n_cells = len(a_ijk)

    # 2. Compute Hermite zero-crossings (p_k, n_k) for all sign-changing edges of active cells
    e0 = _CUBE_EDGES[:, 0]
    e1 = _CUBE_EDGES[:, 1]
    v0 = a_vals[:, e0]                 # (C, 12)
    v1 = a_vals[:, e1]                 # (C, 12)
    cross_mask = (a_in[:, e0] != a_in[:, e1])  # (C, 12)

    ci_idx, ei_idx = np.nonzero(cross_mask)
    fa = v0[ci_idx, ei_idx]
    fb = v1[ci_idx, ei_idx]
    denom = fa - fb
    t_cross = np.clip(fa / np.where(np.abs(denom) > 1e-24, denom, 1.0), 1e-4, 1.0 - 1e-4)

    p0_ijk = a_ijk[ci_idx] + _CUBE_CORNERS[e0[ei_idx]]
    p1_ijk = a_ijk[ci_idx] + _CUBE_CORNERS[e1[ei_idx]]
    p0_w = origin[None, :] + p0_ijk.astype(np.float64) * h
    p1_w = origin[None, :] + p1_ijk.astype(np.float64) * h
    p_cross = p0_w + t_cross[:, None] * (p1_w - p0_w)  # (K, 3)

    # Evaluate Hermite normals at exact zero-crossing points
    grad = grid.gradient(p_cross, eps=0.5 * h)
    gn = np.linalg.norm(grad, axis=1, keepdims=True)
    n_cross = grad / np.where(gn > 1e-12, gn, 1.0)

    # 3. Solve crossing-normalized batched 3x3 QEF per active cell (mass-point SVD + Tikhonov)
    mass_sum = np.zeros((n_cells, 3), dtype=np.float64)
    counts = np.zeros(n_cells, dtype=np.float64)
    np.add.at(mass_sum, ci_idx, p_cross)
    np.add.at(counts, ci_idx, 1.0)
    inv_cnt = 1.0 / np.maximum(counts, 1.0)
    mass_pt = mass_sum * inv_cnt[:, None]

    # Accumulate mean ATA = (1/K)*sum(n n^T) and ATb = (1/K)*sum(n * (n . (p - mass_pt)))
    # Normalizing by crossing count K keeps qef_lambda scale-invariant across 3..12 edge cells.
    rel_p = p_cross - mass_pt[ci_idx]
    rhs_scalar = np.einsum("ij,ij->i", n_cross, rel_p)
    ata = np.zeros((n_cells, 3, 3), dtype=np.float64)
    atb = np.zeros((n_cells, 3), dtype=np.float64)
    outer = n_cross[:, :, None] * n_cross[:, None, :]  # (K, 3, 3)
    np.add.at(ata, ci_idx, outer)
    np.add.at(atb, ci_idx, n_cross * rhs_scalar[:, None])
    ata *= inv_cnt[:, None, None]
    atb *= inv_cnt[:, None]

    # Batched eigendecomposition of symmetric PSD 3x3 ATA matrices (exact SVD equivalent!)
    eigvals, eigvecs = np.linalg.eigh(ata)  # ascending eigenvalues (C, 3), cols are V (C, 3, 3)
    max_ev = np.maximum(eigvals[:, 2:3], 1e-12)
    # Truncate singular values below svd_tol_ratio * sigma_max -> eigenvalues below ratio^2 * max_ev
    ev_thr = (float(svd_tol_ratio) ** 2) * max_ev
    # Scale Tikhonov damping by 0.25 to match crossing-normalized ATA (typical K~4 crossings)
    lam = float(max(qef_lambda, 0.0)) * 0.25
    inv_ev = np.where(eigvals >= ev_thr, eigvals / (eigvals * eigvals + lam * lam + 1e-24), 0.0)
    # dx = V @ diag(inv_ev) @ V^T @ atb
    proj = np.einsum("cji,cj->ci", eigvecs, atb)
    dx = np.einsum("cij,cj->ci", eigvecs, proj * inv_ev)

    verts = mass_pt + dx
    # Safe inner cell clamping (default 0.0 -> 1% interior inset) stops adjacent-cell vertex
    # crossing & micro self-intersections inside narrow grooves.
    cm = float(clamp_margin)
    margin_eff = -0.01 if abs(cm) < 1e-12 else cm
    cell_lo = origin[None, :] + a_ijk.astype(np.float64) * h - margin_eff * h
    cell_hi = origin[None, :] + (a_ijk.astype(np.float64) + 1.0) * h + margin_eff * h
    verts = np.clip(verts, cell_lo, cell_hi)

    # 4. Build fast cell coordinate -> vertex index map using packed int64 keys
    cmin = a_ijk.min(axis=0)
    crel = a_ijk - cmin
    cspan = crel.max(axis=0) + 3
    sy, sz = int(cspan[1]), int(cspan[2])

    def _pack(ijk_arr: np.ndarray) -> np.ndarray:
        r = ijk_arr - cmin
        valid = (
            (r[:, 0] >= 0) & (r[:, 0] < cspan[0])
            & (r[:, 1] >= 0) & (r[:, 1] < cspan[1])
            & (r[:, 2] >= 0) & (r[:, 2] < cspan[2])
        )
        pk = (r[:, 0] * sy + r[:, 1]) * sz + r[:, 2]
        return np.where(valid, pk, -1)

    cell_keys = _pack(a_ijk)
    sort_idx = np.argsort(cell_keys)
    sorted_keys = cell_keys[sort_idx]

    def _lookup(ijk_arr: np.ndarray) -> np.ndarray:
        pk = _pack(ijk_arr)
        pos = np.searchsorted(sorted_keys, pk)
        pos_c = np.clip(pos, 0, max(len(sorted_keys) - 1, 0))
        ok = (pk >= 0) & (sorted_keys[pos_c] == pk)
        return np.where(ok, sort_idx[pos_c], -1)

    # 5. Emit one dual quad for every sign-changing canonical edge owned by each active cell:
    quad_arrays = []
    axis_specs = [
        (1, [(0, 0, 0), (0, -1, 0), (0, -1, -1), (0, 0, -1)]),  # X edge: 0 -> 1
        (2, [(0, 0, 0), (0, 0, -1), (-1, 0, -1), (-1, 0, 0)]),  # Y edge: 0 -> 2
        (4, [(0, 0, 0), (-1, 0, 0), (-1, -1, 0), (0, -1, 0)]),  # Z edge: 0 -> 4
    ]
    for other_corner, offsets in axis_specs:
        s0 = a_in[:, 0]
        s1 = a_in[:, other_corner]
        chg = s0 != s1
        if not chg.any():
            continue
        base = a_ijk[chg]
        c_ids = [
            _lookup(base + np.array(off, dtype=np.int64)[None, :])
            for off in offsets
        ]
        all_ok = (c_ids[0] >= 0) & (c_ids[1] >= 0) & (c_ids[2] >= 0) & (c_ids[3] >= 0)
        if not all_ok.any():
            continue
        q = np.column_stack([c[all_ok] for c in c_ids])
        flip = (~s0[chg])[all_ok]
        q[flip] = q[flip][:, ::-1]
        quad_arrays.append(q)

    if not quad_arrays:
        raise AttaError("sculpt_empty", "dual contouring emitted no quads",
                        path="grid", fix="decrease voxel_size so features span >= 2 voxels")
    quads = np.vstack(quad_arrays)  # (Q, 4)

    # 6. Extract sharp creases & run feature-preserving Taubin fairing + SDF zero-set projection
    creases, uniq_u, uniq_v, sharp_u, sharp_v, bad_verts = _extract_quad_creases(
        verts, quads, sharp_angle_deg
    )
    ps_iters = max(0, min(10, int(post_smooth_iters)))
    if ps_iters > 0:
        verts = _fair_dual_contour_verts(
            verts, quads, uniq_u, uniq_v, sharp_u, sharp_v, bad_verts, grid,
            iters=ps_iters, reproject_sdf=bool(reproject_sdf), freeze_mask=freeze_mask,
        )
        # Re-extract sharp creases on the faired geometry so crease weights stay exact
        creases, _, _, _, _, _ = _extract_quad_creases(verts, quads, sharp_angle_deg)

    # 7. Anti-fold quad triangulation: align both split triangle normals with SDF gradient,
    #    breaking ties by shorter diagonal to avoid groove fold-over self-intersections.
    p0 = verts[quads[:, 0]]
    p1 = verts[quads[:, 1]]
    p2 = verts[quads[:, 2]]
    p3 = verts[quads[:, 3]]
    q_cen = 0.25 * (p0 + p1 + p2 + p3)
    g_q = grid.gradient(q_cen, eps=0.5 * h)
    g_qn = np.linalg.norm(g_q, axis=1, keepdims=True)
    g_q = g_q / np.where(g_qn > 1e-12, g_qn, 1.0)

    c_a0 = np.cross(p1 - p0, p2 - p0)
    c_a1 = np.cross(p2 - p0, p3 - p0)
    c_b0 = np.cross(p1 - p0, p3 - p0)
    c_b1 = np.cross(p2 - p1, p3 - p1)
    min_a = np.minimum(np.einsum("ij,ij->i", c_a0, g_q), np.einsum("ij,ij->i", c_a1, g_q))
    min_b = np.minimum(np.einsum("ij,ij->i", c_b0, g_q), np.einsum("ij,ij->i", c_b1, g_q))
    ok_a = min_a > 0.0
    ok_b = min_b > 0.0

    d02 = np.linalg.norm(p2 - p0, axis=1)
    d13 = np.linalg.norm(p3 - p1, axis=1)
    use_02 = (ok_a & (~ok_b)) | (ok_a & ok_b & (d02 <= d13)) | ((~ok_a) & (~ok_b) & (min_a >= min_b))

    t_list = []
    if use_02.any():
        q02 = quads[use_02]
        t_list.append(q02[:, [0, 1, 2]])
        t_list.append(q02[:, [0, 2, 3]])
    if (~use_02).any():
        q13 = quads[~use_02]
        t_list.append(q13[:, [0, 1, 3]])
        t_list.append(q13[:, [1, 2, 3]])
    tris = np.vstack(t_list)

    if make_watertight:
        tri_mesh = _ensure_watertight_manifold(verts, tris)
    else:
        tri_mesh = oriented(Mesh(verts, tris, {"kind": "dual_contour"}))

    # 8. Extract sparse semantic weights & dominant per-quad face_tags (if any ops used tag/label)
    weights_dict: dict[str, np.ndarray] = {}
    face_tags: list[str] | None = None
    semantic_summary: dict[str, Any] | None = None
    if grid.tag_fields:
        sorted_tags = sorted(grid.tag_fields.keys())
        other_sum = np.zeros(len(verts), dtype=np.float64)
        for tname in sorted_tags:
            w_arr = grid.sample_tag(tname, verts)
            weights_dict[tname] = w_arr
            if tname != grid.base_tag:
                other_sum += w_arr
        if grid.base_tag not in weights_dict:
            weights_dict[grid.base_tag] = np.clip(1.0 - other_sum, 0.0, 1.0)
        ordered_names = [grid.base_tag] + [t for t in sorted_tags if t != grid.base_tag]
        # Per-quad mean weight across its 4 vertices -> dominant semantic face tag
        q_w_mat = np.column_stack([
            0.25 * (
                weights_dict[t][quads[:, 0]]
                + weights_dict[t][quads[:, 1]]
                + weights_dict[t][quads[:, 2]]
                + weights_dict[t][quads[:, 3]]
            )
            for t in ordered_names
        ])
        dom_idx = np.argmax(q_w_mat, axis=1)
        face_tags = [ordered_names[int(i)] for i in dom_idx]
        face_counts: dict[str, int] = {}
        for t in face_tags:
            face_counts[t] = face_counts.get(t, 0) + 1
        semantic_summary = {
            "base_tag": grid.base_tag,
            "tags": ordered_names,
            "face_counts": face_counts,
        }

    topo = topology(tri_mesh)
    quad_faces_list = [tuple(int(x) for x in row) for row in quads]
    quad_mesh_obj = None
    if extract_quads:
        try:
            from .quadmesh import QuadMesh
            quad_mesh_obj = QuadMesh(
                verts=verts.copy(),
                faces=quad_faces_list,
                creases=dict(creases),
                weights=weights_dict,
                face_tags=face_tags,
                meta={
                    "kind": "dual_contour",
                    "sharp_angle_deg": float(sharp_angle_deg),
                    **({"semantic_tags": semantic_summary} if semantic_summary else {}),
                },
            )
        except Exception:
            quad_mesh_obj = None

    info = {
        "method": "hermite_qef_dual_contouring",
        "exact": False,
        "n_active_cells": int(n_cells),
        "n_quads": int(len(quads)),
        "n_tris": int(len(tri_mesh.faces)),
        "n_creases": int(len(creases)),
        "sharp_angle_deg": float(sharp_angle_deg),
        "qef_lambda": float(qef_lambda),
        "post_smooth_iters": int(ps_iters),
        "reproject_sdf": bool(reproject_sdf),
        "watertight": bool(topo["closed"]),
        "non_manifold_edges": int(topo["non_manifold_edges"]),
        "sharp_preserved": bool(len(creases) > 0),
        "sparse_stats": grid.memory_stats(),
    }
    if semantic_summary is not None:
        info["semantic_tags"] = semantic_summary
    tri_mesh.meta.update({
        "kind": "sculpt_field",
        "op": "sculpt_field",
        "sculpt": info,
        "quad_topology": {
            "n_quads": len(quad_faces_list),
            "n_tris_orig": 0,
            "quad_ratio": 1.0,
            "n_creases": len(creases),
        },
    })
    if semantic_summary is not None:
        tri_mesh.meta["semantic_tags"] = semantic_summary
    if quad_mesh_obj is not None:
        tri_mesh.meta["_quadmesh"] = quad_mesh_obj

    quads_payload: dict[str, Any] = {
        "verts": verts,
        "faces": quad_faces_list,
        "creases": creases,
        "stats": {
            "n_verts": int(len(verts)),
            "n_quads": int(len(quad_faces_list)),
            "quad_ratio": 1.0,
            "n_creases": int(len(creases)),
        },
    }
    if weights_dict:
        quads_payload["weights"] = weights_dict
    if face_tags is not None:
        quads_payload["face_tags"] = face_tags

    return {
        "mesh": tri_mesh,
        "quads": quads_payload,
        "quad_mesh": quad_mesh_obj,
        "info": info,
    }


# --------------------------------------------------------------------------- #
# High-Level ROI Sculpting Pipeline & Port Drift Guard
# --------------------------------------------------------------------------- #

def port_drift_check(
    base_mesh: Mesh,
    sculpted_mesh: Mesh,
    freeze_ports: Sequence[dict[str, Any]] | None,
    *,
    tol_m: float = 5e-4,
) -> dict[str, Any]:
    """Measure exact surface drift inside every frozen port keepout zone.

    Samples all vertices and face centroids of ``base_mesh`` falling inside
    each port cylinder and computes their exact distance to ``sculpted_mesh``.
    """
    fm = FreezeMask.from_specs(freeze_ports=freeze_ports)
    if not fm.ports:
        return {"passed": True, "max_drift_mm": 0.0, "tol_mm": round(float(tol_m) * 1000.0, 4),
                "ports": []}

    bv = np.asarray(base_mesh.verts, dtype=np.float64)
    bf = np.asarray(base_mesh.faces, dtype=np.int64)
    # Combine vertices + face centroids + edge midpoints for dense port coverage
    tri = bv[bf]
    centroids = tri.mean(axis=1)
    m01 = 0.5 * (tri[:, 0] + tri[:, 1])
    m12 = 0.5 * (tri[:, 1] + tri[:, 2])
    m20 = 0.5 * (tri[:, 2] + tri[:, 0])
    probe_pts = np.vstack([bv, centroids, m01, m12, m20])

    port_reports = []
    worst_drift = 0.0
    all_ok = True
    for port in fm.ports:
        rel = probe_pts - port["origin"]
        axial = rel @ port["axis"]
        rad = np.linalg.norm(rel - axial[:, None] * port["axis"][None, :], axis=1)
        inside = (rad <= port["radius"] + 1e-9) & (np.abs(axial) <= 0.5 * port["height"] + 1e-9)
        pts_in = probe_pts[inside]
        if len(pts_in) == 0:
            port_reports.append({
                "id": port["id"],
                "n_samples": 0,
                "max_drift_mm": 0.0,
                "mean_drift_mm": 0.0,
                "ok": True,
                "note": "no base surface samples fell inside keepout cylinder",
            })
            continue
        # Cap samples deterministically for speed on huge meshes
        if len(pts_in) > 2000:
            step = max(1, len(pts_in) // 2000)
            pts_in = pts_in[::step]
        dists = _unsigned_mesh_distance(pts_in, sculpted_mesh)
        dmax = float(dists.max())
        dmean = float(dists.mean())
        ok = dmax <= float(tol_m)
        worst_drift = max(worst_drift, dmax)
        if not ok:
            all_ok = False
        port_reports.append({
            "id": port["id"],
            "n_samples": int(len(pts_in)),
            "max_drift_mm": round(dmax * 1000.0, 4),
            "mean_drift_mm": round(dmean * 1000.0, 4),
            "ok": bool(ok),
        })

    return {
        "passed": bool(all_ok),
        "max_drift_mm": round(worst_drift * 1000.0, 4),
        "tol_mm": round(float(tol_m) * 1000.0, 4),
        "ports": port_reports,
    }


def sculpt_mesh_roi(
    base_mesh: Mesh,
    ops: Sequence[dict[str, Any]],
    *,
    voxel_size: float | None = None,
    roi_bbox: Sequence[Sequence[float]] | None = None,
    freeze_ports: Sequence[dict[str, Any]] | None = None,
    freeze_boxes: Sequence[dict[str, Any]] | None = None,
    freeze_spheres: Sequence[dict[str, Any]] | None = None,
    qef_lambda: float = 0.05,
    sharp_angle_deg: float = 35.0,
    clamp_margin: float = 0.0,
    post_smooth_iters: int = 2,
    reproject_sdf: bool = False,
    base_tag: str = "base",
    band_voxels: int = 3,
    max_bricks: int = DEFAULT_MAX_BRICKS,
    input_meshes: dict[str, Mesh] | None = None,
    port_tol_m: float = 5e-4,
) -> dict[str, Any]:
    """High-level Scheme 4 sculpting pipeline (full part or local ROI + watertight stitch).

    When ``roi_bbox`` is given, only the local region is voxelized at fine
    ``voxel_size`` with a smooth C2 boundary fade mask, sculpted, extracted via
    QEF Dual Contouring, and stitched back into ``base_mesh`` using exact
    ``manifold3d`` CSG replacement so the outside stays crisp and watertight.
    """
    from . import boolean as _B
    from . import primitives as _P

    bb = base_mesh.bbox()
    diag = float(bb["diag"])
    if diag <= _EPS:
        raise AttaError("bad_arg", "base_mesh has zero extent", path="base_mesh",
                        fix="pass a non-degenerate 3D solid")
    h = float(voxel_size) if voxel_size is not None else max(diag / 48.0, 2e-4)

    roi_fade = None
    roi_arr = None
    if roi_bbox is not None:
        roi_arr = np.asarray(roi_bbox, dtype=np.float64)
        if roi_arr.shape != (2, 3) or np.any(roi_arr[1] <= roi_arr[0]):
            raise AttaError("bad_arg", "roi_bbox must be [[xmin,ymin,zmin],[xmax,ymax,zmax]]",
                            path="roi_bbox", fix="ensure min < max")
        span = roi_arr[1] - roi_arr[0]
        fade = max(float(span.min()) * 0.15, h * 2.5)
        b_lo = np.asarray(bb["min"], dtype=np.float64)
        b_hi = np.asarray(bb["max"], dtype=np.float64)
        active_faces = (
            bool(roi_arr[0, 0] > b_lo[0] + h),
            bool(roi_arr[1, 0] < b_hi[0] - h),
            bool(roi_arr[0, 1] > b_lo[1] + h),
            bool(roi_arr[1, 1] < b_hi[1] - h),
            bool(roi_arr[0, 2] > b_lo[2] + h),
            bool(roi_arr[1, 2] < b_hi[2] - h),
        )
        roi_fade = (roi_arr[0], roi_arr[1], fade, active_faces)

    fmask = FreezeMask.from_specs(
        freeze_ports=freeze_ports,
        freeze_boxes=freeze_boxes,
        freeze_spheres=freeze_spheres,
        roi_fade_box=roi_fade,
    )

    grid = mesh_to_sparse_sdf(
        base_mesh, h, roi_bbox=roi_arr, band_voxels=band_voxels,
        max_bricks=max_bricks, base_tag=base_tag,
    )
    op_reports = apply_sculpt_ops(grid, ops, freeze_mask=fmask, input_meshes=input_meshes)

    if roi_arr is not None:
        # Close the ROI SDF cleanly slightly outside roi_arr so DC produces a watertight solid
        clip_lo = roi_arr[0] - h
        clip_hi = roi_arr[1] + h
        clip_c = 0.5 * (clip_lo + clip_hi)
        clip_sz = clip_hi - clip_lo
        for bk in list(grid.bricks.keys()):
            pts = grid.brick_world_coords(bk)
            old_v = grid.bricks[bk].ravel().astype(np.float64)
            box_d = sdfkit.box(pts[:, 0], pts[:, 1], pts[:, 2], size=clip_sz, center=clip_c)
            grid.bricks[bk] = np.maximum(old_v, box_d).reshape(BRICK_SIZE, BRICK_SIZE, BRICK_SIZE).astype(np.float32)

    extracted = dual_contour_extract(
        grid, qef_lambda=qef_lambda, sharp_angle_deg=sharp_angle_deg,
        clamp_margin=clamp_margin, post_smooth_iters=post_smooth_iters,
        reproject_sdf=reproject_sdf, freeze_mask=fmask,
        make_watertight=True, extract_quads=True,
    )
    result_mesh = extracted["mesh"]

    roi_stitched = False
    if roi_arr is not None:
        # Stitch high-res sculpted ROI back into exact base_mesh via manifold3d boolean replacement
        inner_size = roi_arr[1] - roi_arr[0]
        inner_center = 0.5 * (roi_arr[0] + roi_arr[1])
        clip_box = _P.box(tuple(inner_size), center=tuple(inner_center))
        # Slight overlap (0.25*h) ensures clean manifold union without coplanar sliver gaps
        outer_box = _P.box(tuple(inner_size - 0.25 * h), center=tuple(inner_center))
        base_outside = _B.difference(base_mesh, outer_box)
        sculpt_inside = _B.intersection(result_mesh, clip_box)
        result_mesh = _B.union(base_outside, sculpt_inside)
        roi_stitched = True
        if extracted["info"].get("semantic_tags"):
            result_mesh.meta["semantic_tags"] = extracted["info"]["semantic_tags"]

    drift = port_drift_check(base_mesh, result_mesh, freeze_ports, tol_m=max(port_tol_m, 1.5 * h))
    info = dict(extracted["info"])
    info.update({
        "ops": op_reports,
        "roi_mode": roi_arr is not None,
        "roi_stitched": roi_stitched,
        "port_drift": drift,
    })
    result_mesh.meta.update({"sculpt": info})
    return {
        "mesh": result_mesh,
        "quads": extracted["quads"],
        "quad_mesh": extracted["quad_mesh"],
        "info": info,
        "port_drift": drift,
    }
