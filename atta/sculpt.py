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
  exact BVH projections and angle-weighted pseudonormals on closed meshes.
* **Assembly Port Protection** (``FreezeMask``): compact-support Wendland C2
  masks lock mating ports, boxes, and spheres so sculpting never drifts
  mechanical interfaces.
* **Declarative Sculpt Brushes** (``apply_sculpt_ops``): ``smooth_union``,
  ``smooth_subtract``, ``smooth_intersect``, ``curve_carve``, ``curve_ridge``,
  ``clay_blob``, ``inflate``, ``dent``, ``pinch_crease``, ``local_smooth``,
  ``procedural_micro`` (FBM / Ridged / Worley-Voronoi), ``relief_2d``, and
  distance-preserving ``paint_tag`` / ``tag_region``.
* **Sharp-Feature Extraction** (``dual_contour_extract``): Ju et al. (2002)
  and Schaefer, Ju & Warren (2007). Each sheet gets a box-constrained
  Hermite QEF vertex, with a mass-point regularizer and automatic creases.

Units: internal lengths are **metres**, angles are **degrees**, ``+Z`` up.
"""

from __future__ import annotations

import math
from collections.abc import MutableMapping
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import product
from typing import Any, Sequence

import numpy as np

from . import curves as _curves
from . import sdfkit
from .errors import AttaError
from .bvh import get_bvh
from .mesh import Mesh, topology

__all__ = [
    "BRICK_SIZE",
    "DEFAULT_MAX_BRICKS",
    "HARD_MAX_BRICKS",
    "SparseBrickSDF",
    "FreezeMask",
    "mesh_to_sparse_sdf",
    "reinitialize_sdf",
    "morph_offset",
    "morph_open",
    "morph_close",
    "mean_curvature_smooth",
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

class _Index3:
    """Map signed lattice sites to row IDs. Out-of-range sites return -1."""

    def __init__(self, coords):
        self.coords = np.asarray(coords, dtype=np.int64).reshape(-1, 3)
        self.dense = None
        if not len(self.coords):
            return
        self.lo = self.coords.min(axis=0)
        self.hi = self.coords.max(axis=0)
        span = [int(b) - int(a) + 1 for a, b in zip(self.lo, self.hi)]
        size = math.prod(span)
        self.strides = (np.array([span[1] * span[2], span[2], 1], np.int64)
                        if size <= np.iinfo(np.int64).max else None)
        packed = self.pack(self.coords)
        if size <= min(4_000_000, 16 * len(coords)):
            self.dense = np.full(size, -1, dtype=np.int32)
            self.dense[packed] = np.arange(len(coords))
        else:
            self.order = np.argsort(packed)
            self.keys = packed[self.order]

    def pack(self, coords):
        if self.strides is None:
            # Extremely distant disjoint regions need more than 64 bits.
            return np.ascontiguousarray(coords).view("V24").ravel()
        return (coords - self.lo) @ self.strides

    def lookup(self, coords):
        result = np.full(len(coords), -1, dtype=np.int64)
        if not len(self.coords) or not len(coords):
            return result
        valid = ((coords >= self.lo) & (coords <= self.hi)).all(axis=1)
        packed = self.pack(coords[valid])
        if self.dense is not None:
            result[valid] = self.dense[packed]
        else:
            pos = np.minimum(np.searchsorted(self.keys, packed), len(self.keys) - 1)
            result[valid] = np.where(self.keys[pos] == packed, self.order[pos], -1)
        return result


class _BrickMap(MutableMapping):
    """Cache locations and array references, so in-place edits remain visible."""

    def __init__(self):
        self.data = {}
        self.index = None

    def __getitem__(self, key):
        return self.data[key]

    def __setitem__(self, key, value):
        self.data[key] = value
        self.index = None

    def __delitem__(self, key):
        del self.data[key]
        self.index = None

    def __iter__(self):
        return iter(self.data)

    def __len__(self):
        return len(self.data)

    def rows(self, coords):
        if self.index is None:
            self.index = _Index3(list(self.data))
            self.refs = np.fromiter(self.data.values(), dtype=object, count=len(self))
        return self.index.lookup(coords)


def _compact_rows(ids):
    """Linear-time inverse map for dense, non-negative row IDs."""
    used = np.flatnonzero(np.bincount(ids))
    remap = np.empty(used[-1] + 1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return used, remap[ids]


_NEIGHBORS = np.array(list(product((-1, 0, 1), repeat=3)), dtype=np.int64)
_LOCAL = np.indices((BRICK_SIZE,) * 3).reshape(3, -1).T


def _halo_layout(offsets):
    src = (slice(-1, None), slice(None), slice(0, 1))
    dst = (slice(0, 1), slice(1, -1), slice(-1, None))
    slices = tuple((tuple(src[i + 1] for i in off), (slice(None),) + tuple(dst[i + 1] for i in off))
                   for off in offsets)
    return offsets, slices


_FULL_HALO = _halo_layout(_NEIGHBORS)
_AXIAL_HALO = _halo_layout(_NEIGHBORS[np.count_nonzero(_NEIGHBORS, axis=1) <= 1])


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
        self.bricks = _BrickMap()
        self.brick_signs = _BrickMap()
        self.base_tag: str = str(base_tag or "base").strip() or "base"
        # Sparse semantic tag weight fields: tag_name -> {brick_key -> (8,8,8) float32 in [0,1]}
        self.tag_fields: dict[str, _BrickMap] = {}
        self._domain_min_brick: np.ndarray | None = None
        self._domain_max_brick: np.ndarray | None = None
        self._mesh_signature = None

    def clone(self, *, max_bricks=None) -> "SparseBrickSDF":
        """Copy the field for a graph branch, rebuilding lookup caches on demand."""
        other = SparseBrickSDF(self.origin.copy(), self.voxel_size,
                               band_voxels=self.band_voxels, base_tag=self.base_tag,
                               max_bricks=self.max_bricks if max_bricks is None else max_bricks)
        if len(self.bricks) > other.max_bricks:
            raise AttaError("sculpt_budget", "input SDF exceeds max_bricks", path="max_bricks",
                            fix="increase max_bricks or resample at a larger voxel_size")
        other.bricks.update((key, tile.copy()) for key, tile in self.bricks.items())
        other.brick_signs.update(self.brick_signs)
        for name, tiles in self.tag_fields.items():
            field = other.tag_fields[name] = _BrickMap()
            field.update((key, tile.copy()) for key, tile in tiles.items())
        if self._domain_min_brick is not None:
            other._domain_min_brick = self._domain_min_brick.copy()
            other._domain_max_brick = self._domain_max_brick.copy()
        return other

    @staticmethod
    def _geometry_signature(mesh):
        # Mesh.transform and Mesh.copy carry metadata forward, even after an edit.
        from hashlib import blake2b

        digest = blake2b(digest_size=16)
        digest.update(np.ascontiguousarray(mesh.verts))
        digest.update(np.ascontiguousarray(mesh.faces))
        return digest.digest()

    def _attach(self, mesh):
        self._mesh_signature = self._geometry_signature(mesh)
        mesh.meta["_sparse_sdf"] = self

    def _matches(self, mesh, voxel_size):
        return (bool(self.bricks)
                and (voxel_size is None or math.isclose(self.voxel_size, voxel_size))
                and (self._mesh_signature is None
                     or self._mesh_signature == self._geometry_signature(mesh)))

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
        return self.origin + (np.asarray(bkey) * BRICK_SIZE + _LOCAL) * self.voxel_size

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

    def _tile_refs(self, keys, tag=None):
        """Resolve tile references once while keeping in-place updates visible."""
        field = self.bricks if tag is None else self.tag_fields[tag]
        ids = field.rows(keys)
        matched = ids >= 0
        # Two constant tiles encode exterior/interior without expanding deep bricks.
        outside = np.full((BRICK_SIZE,) * 3, self.band_dist if tag is None else 0, np.float32)
        refs = [outside, -outside]
        if matched.any():
            used, local = _compact_rows(ids[matched])
            refs.extend(field.refs[used].tolist())
            ids[matched] = local + 2
        ids[~matched] = 0
        if tag is None and self.brick_signs and not matched.all():
            missing = np.flatnonzero(~matched)
            signs = self.brick_signs.rows(keys[missing])
            found = signs >= 0
            ids[missing[found]] = self.brick_signs.refs[signs[found]] == -1
        return refs, ids

    def _tiles(self, keys, tag=None):
        """Return compact tiles and one row index per request, including backgrounds."""
        refs, ids = self._tile_refs(keys, tag)
        return np.asarray(refs), ids

    def _values(self, ijk, tag=None):
        coords = np.asarray(ijk, dtype=np.int64).reshape(-1, 3)
        if not len(coords):
            return np.empty(0)
        tiles, ids = self._tiles(coords // BRICK_SIZE, tag)
        x, y, z = (coords % BRICK_SIZE).T
        out = tiles[ids, x, y, z].astype(np.float64)
        if tag is None:
            out[ids == 0] = self.band_dist
            out[ids == 1] = -self.band_dist
        return out

    def values_at_ijk(self, ijk: np.ndarray) -> np.ndarray:
        """Vectorized lookup of grid values at integer coordinates (N, 3)."""
        return self._values(ijk)

    def _halo_reader(self, keys, layout=_FULL_HALO):
        """Reuse the neighbor map during a Jacobi solve with fixed brick membership."""
        offsets, slices = layout
        neighbors = (keys[:, None, :] + offsets).reshape(-1, 3)
        refs, ids = self._tile_refs(neighbors)
        rows = ids.reshape(-1, len(offsets)).T
        shape = (len(keys),) + (BRICK_SIZE + 2,) * 3
        # The six-point stencil leaves ghost edges and corners untouched.
        # Initialize those cells before passing a full buffer to a backend.
        allocate = np.empty if layout is _FULL_HALO else np.zeros

        def read(dtype=None):
            tiles = np.asarray(refs)
            out = allocate(shape, dtype=dtype or tiles.dtype)
            for (source, dest), indices in zip(slices, rows):
                out[dest] = tiles[(indices,) + source]
            return out

        return read

    def _halo(self, keys):
        """Assemble one ghost voxel on every face, edge and corner by tile slices."""
        return self._halo_reader(keys)()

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
        if e != 0.5 * self.voxel_size:
            offsets = e * np.eye(3)
            return np.column_stack([(self.sample(pts + d) - self.sample(pts - d)) / (2 * e)
                                    for d in offsets])
        # A +/- half-voxel probe lies at most one sample away from the
        # nearest lattice site. Share a halo across all probes in each brick.
        g = (pts - self.origin) / self.voxel_size
        ijk = np.floor(g + 0.5).astype(np.int64)
        rows = self.bricks.rows(ijk // BRICK_SIZE)
        result = np.empty_like(pts)
        missing = rows < 0
        if missing.any():
            p = pts[missing]
            for axis, d in enumerate(e * np.eye(3)):
                result[missing, axis] = (self.sample(p + d) - self.sample(p - d)) / (2 * e)
        if missing.all():
            return result

        used, local = _compact_rows(rows[~missing])
        tiles = self._halo(self.bricks.index.coords[used]).ravel()
        width = BRICK_SIZE + 2
        strides = np.array([width * width, width, 1])
        base = local * width**3 + (ijk[~missing] % BRICK_SIZE + 1) @ strides
        frac = g[~missing] - ijk[~missing]
        shift = np.where(frac >= 0, strides, -strides)
        w = np.abs(frac)
        for axis, stride in enumerate(strides):
            j, k = (axis + 1) % 3, (axis + 2) % 3
            t = frac[:, axis]
            diff = np.zeros(len(local))
            for a, b in product((0, 1), repeat=2):
                idx = base + a * shift[:, j] + b * shift[:, k]
                weight = (w[:, j] if a else 1 - w[:, j]) * (w[:, k] if b else 1 - w[:, k])
                diff += weight * ((0.5 + t) * tiles[idx + stride] - 2 * t * tiles[idx]
                                  - (0.5 - t) * tiles[idx - stride])
            result[~missing, axis] = diff / self.voxel_size
        return result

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
        tbricks = self.tag_fields.setdefault(tname, _BrickMap())
        cur = tbricks.get(bkey)
        if cur is None:
            tbricks[bkey] = w3.astype(np.float32)
        elif mode == "blend":
            # Exact smooth partition-of-unity blend: cur*(1 - w) + w
            tbricks[bkey] = (cur.astype(np.float64) * (1.0 - w3) + w3).astype(np.float32)
        else:
            tbricks[bkey] = np.maximum(cur, w3.astype(np.float32))

    def tag_values_at_ijk(self, tag: str, ijk: np.ndarray) -> np.ndarray:
        """Look up sparse semantic weights, with zero outside painted tiles."""
        if not self.tag_fields.get(tag):
            return np.zeros(len(ijk))
        return self._values(ijk, tag)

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
    offset: float = 0.0,
    mirror_x: bool = False,
    mirror_y: bool = False,
) -> SparseBrickSDF:
    """Convert any closed triangle ``Mesh`` into a narrow-band ``SparseBrickSDF``.

    Store exact BVH samples around the requested signed-distance level.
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
    level = float(offset)
    if not math.isfinite(level):
        raise AttaError("bad_arg", "offset must be finite", path="offset")
    band_dist = float(band_voxels) * h
    pad = band_dist + 2.0 * h + max(0.0, level)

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

    # With symmetry enabled, place the mirror plane on a brick boundary,
    # halfway between lattice samples. Preserve the unmirrored origin.
    origin = dom_lo - h
    for axis, enabled in enumerate((mirror_x, mirror_y)):
        if enabled:
            brick = math.floor((origin[axis] / h - .5) / BRICK_SIZE)
            origin[axis] = (brick * BRICK_SIZE + .5) * h
    grid = SparseBrickSDF(origin, h, band_voxels=band_voxels, max_bricks=max_bricks,
                          base_tag=base_tag)

    b_span = np.floor((dom_hi - origin) / (h * BRICK_SIZE)).astype(np.int64)
    b_lo_dom = np.zeros(3, dtype=np.int64)
    b_hi_dom = np.maximum(b_span, 0)
    grid._domain_min_brick = b_lo_dom.copy()
    grid._domain_max_brick = b_hi_dom.copy()

    tree = get_bvh(mesh)
    step = BRICK_SIZE * h
    shape = tuple(int(x) + 1 for x in b_hi_dom)
    if math.prod(shape) > np.iinfo(np.int64).max:
        raise AttaError("sculpt_budget", "brick domain exceeds the index range",
                        path="voxel_size", fix="increase voxel_size or restrict roi_bbox")
    candidates = None
    if not level:
        candidates = _rasterize_bricks(tree, origin, step, shape, band_dist + h, max_bricks)

    # Outside the padded mesh bounds the sign is known. Scan the remaining
    # virtual domain in packets even if it contains millions of deep bricks.
    lo = np.maximum(0, np.floor((tree.bmin[0] - pad - origin) / step).astype(np.int64))
    hi = np.minimum(b_hi_dom, np.floor((tree.bmax[0] + pad - origin) / step).astype(np.int64))
    if (hi < lo).any():
        return grid
    span = tuple(hi - lo + 1)
    total = math.prod(map(int, span))
    radius = math.sqrt(3) * (BRICK_SIZE - 1) * 0.5 * h
    # A retained brick has at least one sample in the band. Every other
    # sample is within one brick diagonal of that witness, so this limit
    # preserves even the full, unclipped distances stored outside the band.
    limit = abs(level) + band_dist + 2 * radius
    for start in range(0, total, 65536):
        flat = np.arange(start, min(total, start + 65536))
        keys = lo + np.column_stack(np.unravel_index(flat, span))
        centers = origin + (keys * BRICK_SIZE + (BRICK_SIZE - 1) * 0.5) * h
        if candidates is None:
            # Distance is 1-Lipschitz. An entire brick outside this interval
            # cannot touch the offset band, even for a large inward offset.
            dist = _signed_samples(tree, centers, max_dist=limit) - level
            near = np.abs(dist) <= band_dist + radius
            deep = dist < -(band_dist + radius)
        else:
            packed = np.ravel_multi_index(keys.T, shape)
            near = np.isin(packed, candidates, assume_unique=True)
            deep = np.zeros(len(keys), dtype=bool)
            deep[~near] = tree.is_inside(centers[~near])
        for bk in map(tuple, keys[deep].tolist()):
            grid.brick_signs[bk] = -1

        selected = keys[near]
        for batch in _brick_packets(selected):
            values = tree.signed_distance_bricks(origin, h, batch, BRICK_SIZE, max_dist=limit)
            values = values.reshape(len(batch), -1) - level
            keep = np.min(np.abs(values), axis=1) <= band_dist
            inside = values[:, 0] < 0
            unknown = ~keep & ~np.isfinite(values[:, 0])
            if unknown.any():
                mid = origin + (batch[unknown] * BRICK_SIZE + (BRICK_SIZE - 1) * 0.5) * h
                inside[unknown] = tree.is_inside(mid)
            for bk in map(tuple, batch[~keep & inside].tolist()):
                grid.brick_signs[bk] = -1
            for bk, block in zip(map(tuple, batch[keep].tolist()), values[keep]):
                grid.ensure_brick(bk).flat[:] = block
    return grid


def _signed_samples(tree, points, *, max_dist=np.inf):
    """Signed coarse samples. A pruned brick still needs its interior sign."""
    dist = tree.signed_distance(points, max_dist=max_dist)
    missed = np.flatnonzero(~np.isfinite(dist))
    if len(missed):
        dist[missed[tree.is_inside(points[missed])]] = -np.inf
    return dist


def _brick_packets(keys):
    """Bound temporary scan grids to 128 cubed, even for distant components."""
    if not len(keys):
        return
    tiles = (keys - keys.min(axis=0)) // 16
    order = np.lexsort(tiles.T)
    cuts = np.flatnonzero(np.any(np.diff(tiles[order], axis=0), axis=1)) + 1
    yield from np.split(keys[order], cuts)


def _rasterize_bricks(tree, origin, step, shape, pad, max_bricks):
    """Expand triangle AABBs into packed brick ranges in bounded packets."""
    lo = np.maximum(0, np.floor((tree.tmin - pad - origin) / step).astype(np.int64))
    hi = np.minimum(np.array(shape) - 1,
                    np.floor((tree.tmax + pad - origin) / step).astype(np.int64))
    sizes = np.maximum(hi - lo + 1, 0)
    ends = np.cumsum(np.prod(sizes, axis=1))
    starts = np.r_[0, ends[:-1]]
    result = np.empty(0, np.int64)
    for start in range(0, int(ends[-1]), 65536):
        flat = np.arange(start, min(start + 65536, ends[-1]))
        tri = np.searchsorted(ends, flat, side="right")
        _, sy, sz = sizes[tri].T
        xy, z = np.divmod(flat - starts[tri], sz)
        x, y = np.divmod(xy, sy)
        sites = lo[tri] + np.column_stack((x, y, z))
        result = np.union1d(result, np.ravel_multi_index(sites.T, shape))
        if len(result) > 2 * max_bricks:
            raise AttaError("sculpt_budget", "surface candidate brick budget exceeded",
                            path="voxel_size", fix="increase voxel_size or restrict roi_bbox")
    return result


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
        tree = get_bvh(m)
        dist = tree.closest_points(pts)[0]
        dist[tree.is_inside(pts)] *= -1
        return dist, lo, hi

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
                    grid: SparseBrickSDF, reflection=None) -> np.ndarray:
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
        g = grid.gradient(pts) if reflection is None else grid.gradient(pts * reflection) * reflection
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
    # Bound the temporary point x segment products for long brush strokes.
    chunk = max(1, 131072 // max(1, len(seg_a)))
    for start in range(0, n, chunk):
        sl = slice(start, start + chunk)
        rel = pts[sl, None, :] - seg_a
        t = np.clip(np.einsum("ijk,jk->ij", rel, ab) / ab2, 0.0, 1.0)
        rel -= t[..., None] * ab
        d2 = np.einsum("ijk,ijk->ij", rel, rel)
        idx = d2.argmin(axis=1)
        row = np.arange(len(idx))
        u = t[row, idx]
        best_d2[sl] = d2[row, idx]
        best_t[sl] = (cum[idx] + u * seg_len[idx]) / total
        best_c[sl] = seg_a[idx] + u[:, None] * ab[idx]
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


def _brush_keys(grid, lo, hi, reflections, *, allocate=True):
    """Visit the union of reflected boxes once, leaving the space between them sparse."""
    if len(reflections) == 1:
        return _bricks_in_bbox(grid, lo, hi, allocate=allocate)
    keys = {}
    h = grid.voxel_size
    for sign in reflections:
        a, b = lo * sign, hi * sign
        # Snap *inward* to the first and last sample. Flooring a lower
        # half-voxel gap can otherwise allocate a spurious negative-side
        # brick, which later global brushes will visit on only one side.
        first = np.ceil((np.minimum(a, b) - grid.origin) / h - 1e-9)
        last = np.floor((np.maximum(a, b) - grid.origin) / h + 1e-9)
        if np.any(last < first):
            continue
        low = grid.origin + (first + .5) * h
        high = grid.origin + (last + .5) * h
        for key in _bricks_in_bbox(grid, low, high, allocate=allocate):
            keys[key] = None
    return list(keys)


def _brush_points(points, reflections):
    # Reflect samples into brush space. Sizes, winding-independent primitive
    # parameters and user dictionaries remain unchanged. Freeze in world space.
    yield points
    for sign in reflections[1:]:
        yield points * sign


def _masked_keys(grid, mask, reflections):
    if mask and "bbox" in mask:
        lo, hi = np.asarray(mask["bbox"], dtype=np.float64)
        pad = float(mask.get("falloff", grid.voxel_size * 2))
        return _brush_keys(grid, lo - pad, hi + pad, reflections, allocate=False)
    if mask and "center" in mask and "radius" in mask:
        c = np.asarray(mask["center"], dtype=np.float64).reshape(3)
        r = float(mask["radius"]) + float(mask.get("falloff", grid.voxel_size * 3))
        return _brush_keys(grid, c - r, c + r, reflections, allocate=False)
    return list(grid.bricks)


def _brush_mask(grid, mask, pts, reflections):
    weights = _eval_mask_dict(mask, pts, grid)
    if mask:
        for sign in reflections[1:]:
            np.maximum(weights, _eval_mask_dict(mask, pts * sign, grid, sign), out=weights)
    return weights


def _paint_region(spec):
    """Accept a primitive target, a named region, or inline brush arguments."""
    region = dict(spec)
    for key in ("mask", "target", "region"):
        value = region.get(key)
        if isinstance(value, dict):
            region.update(value)
        elif isinstance(value, str):
            region["shape"] = value
    for name in ("sphere", "box", "cylinder", "curve"):
        if isinstance(region.get(name), dict):
            region.update(region[name], shape=name)
        elif name == "box" and name in region:
            region.update(shape="box", bbox=region[name])
    return region


def _paint_tag(grid, spec, tag, fm, reflections):
    """Paint only existing semantic tiles. Distances and brick membership stay fixed."""
    if not isinstance(tag, str) or not tag.strip():
        raise AttaError("bad_arg", "paint_tag requires a non-empty string tag", path="tag")
    tag = tag.strip()
    region = _paint_region(spec)
    kind = str(region.get("primitive") or region.get("shape") or region.get("kind") or "").lower()
    if not kind:
        if "points" in region:
            kind = "curve"
        elif any(k in region for k in ("bbox", "min", "size")):
            kind = "box"
        elif "radius" in region:
            kind = "cylinder" if "height" in region else "sphere"

    def vector(name, shape, default=None):
        try:
            value = np.asarray(region.get(name, default), dtype=np.float64)
        except (TypeError, ValueError, OverflowError):
            value = np.empty(0)
        if value.shape != shape or not np.isfinite(value).all():
            raise AttaError("bad_arg", f"invalid paint_tag {name}", path=name)
        return value

    def length(name, default=None):
        value = _finite_scalar(region.get(name, default), name)
        if value <= 0:
            raise AttaError("bad_arg", f"{name} must be positive", path=name)
        return value

    falloff = _finite_scalar(region.get("falloff", 0.0), "falloff")
    if falloff < 0:
        raise AttaError("bad_arg", "falloff must be non-negative", path="falloff")
    normal = z_range = None
    if "normal_dir" in region:
        normal = vector("normal_dir", (3,))
        norm = np.linalg.norm(normal)
        threshold = _finite_scalar(region.get("normal_min_dot", region.get("min_dot", .2)),
                                   "normal_min_dot")
        if norm <= _EPS or not -1 <= threshold <= 1:
            raise AttaError("bad_arg", "use a nonzero normal_dir and a dot threshold in [-1,1]",
                            path="normal_dir")
        normal = normal / norm
    if "z_range" in region:
        z_range = vector("z_range", (2,))
        if z_range[0] > z_range[1]:
            raise AttaError("bad_arg", "z_range must be ordered", path="z_range")

    distance = None
    if kind in ("curve", "tube"):
        points = region.get("points")
        if not isinstance(points, (list, tuple, np.ndarray)) or len(points) < 2:
            raise AttaError("bad_arg", "curve needs at least two points", path="points")
        poly = vector("points", (len(points), 3))
        radius = length("radius")
        lo, hi = poly.min(axis=0) - radius, poly.max(axis=0) + radius

        def distance(pts):
            return _polyline_closest(pts, poly)[0] - radius

    elif kind in ("sphere", "box", "cylinder"):
        primitive = {"primitive": kind, "center": vector("center", (3,), [0, 0, 0])}
        if kind == "box":
            if "bbox" in region or "min" in region or "max" in region:
                low, high = vector("bbox", (2, 3), [region.get("min"), region.get("max")])
                primitive.update(center=(low + high) * .5, size=high - low)
            else:
                primitive["size"] = vector("size", (3,))
            if np.any(primitive["size"] <= 0):
                raise AttaError("bad_arg", "box size must be positive", path="size")
        else:
            primitive["radius"] = length("radius")
            if kind == "cylinder":
                axis = str(region.get("axis", "z")).lower()
                if axis not in ("x", "y", "z"):
                    raise AttaError("bad_arg", "use cylinder axis x, y or z", path="axis")
                primitive.update(height=length("height"), axis=axis)
        _, lo, hi = _eval_primitive_sdf(primitive, np.empty((0, 3)))

        def distance(pts):
            return _eval_primitive_sdf(primitive, pts)[0]

    elif kind not in ("", "normal_dir", "z_range") or (normal is None and z_range is None):
        raise AttaError("bad_arg", "paint_tag needs a sphere, box, cylinder, curve, normal_dir or z_range",
                        path="region")

    keys = (list(grid.bricks) if distance is None else
            _brush_keys(grid, lo - falloff, hi + falloff, reflections, allocate=False))
    touched = 0
    for batch in _batches(keys):
        sites = batch[:, None, :] * BRICK_SIZE + _LOCAL
        world = grid.origin + sites.reshape(-1, 3) * grid.voxel_size
        if normal is not None:
            gradients = grid.gradient(world)
            norms = np.linalg.norm(gradients, axis=1)
        weights = np.zeros(len(world))
        for sign, pts in zip(reflections, _brush_points(world, reflections)):
            w = _wendland_c2(distance(pts), falloff) if distance else np.ones(len(pts))
            if normal is not None:
                w *= (norms > _EPS) & ((gradients @ (normal * sign)) >= threshold * norms)
            np.maximum(weights, w, out=weights)
        if z_range is not None:
            weights *= (world[:, 2] >= z_range[0]) & (world[:, 2] <= z_range[1])
        if fm is not None:
            weights *= 1.0 - fm.evaluate(world)
        for bk, w in zip(batch, weights.reshape(len(batch), -1)):
            if w.max() > 1e-6:
                grid.paint_tag_brick(tag, tuple(bk), w, mode="blend", attenuate_others=True)
                touched += 1
    return {"op": spec["op"], "tag": tag, "bricks_touched": touched}


def _batches(keys):
    for start in range(0, len(keys), 256):
        yield np.asarray(keys[start:start + 256], dtype=np.int64)


def _mobility(grid, batch, mask):
    if mask is None or mask.empty:
        return 1.
    ijk = batch[:, None, :] * BRICK_SIZE + _LOCAL
    pts = grid.origin + ijk.reshape(-1, 3) * grid.voxel_size
    return (1 - mask.evaluate(pts)).reshape((-1,) + (BRICK_SIZE,) * 3)


def _stencil(halo):
    center = halo[:, 1:-1, 1:-1, 1:-1]
    neighbors = []
    for axis in range(1, 4):
        view = halo.swapaxes(1, axis)
        neighbors.append(tuple(view[:, side, 1:-1, 1:-1].swapaxes(1, axis)
                               for side in (slice(None, -2), slice(2, None))))
    return center, neighbors


def _grad_error(center, neighbors, h):
    # Measure the same six-neighbor interface layer before and after the solve.
    near = center == 0
    norm2 = 0.
    for left, right in neighbors:
        near |= (left * center <= 0) | (right * center <= 0)
        norm2 += ((right - left) * .5)**2
    norm = np.sqrt(norm2)
    return near, norm, float(np.abs(norm[near] / h - 1).sum()), int(near.sum())


def _iterate_band(grid, keys, iterations, mask, step, batches):
    """Jacobi updates across all batches, retaining the original brick arrays."""
    pending = np.empty((len(keys),) + (BRICK_SIZE,) * 3, np.float32)
    batches = [(len(batch), read, _mobility(grid, batch, mask)) for batch, read in batches]
    for _ in range(iterations):
        start = 0
        for count, read, weight in batches:
            halo = read(np.float64)
            center, neighbors = _stencil(halo)
            rows = slice(start, start + count)
            target = step(rows, center, neighbors, halo)
            np.clip(target, -grid.band_dist, grid.band_dist, out=target)
            if np.isscalar(weight):
                pending[rows] = target
            else:
                pending[rows] = weight * target + (1 - weight) * center
            start += count
        for key, values in zip(keys, pending):
            grid.bricks[key][...] = values


def _finite_scalar(value, name):
    if isinstance(value, (bool, np.bool_, str)) or not np.isscalar(value):
        raise AttaError("bad_arg", "expected a finite number", path=name)
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        value = math.nan
    if not math.isfinite(value):
        raise AttaError("bad_arg", "expected a finite number", path=name)
    return value


def _check_steps(iterations, value, name, cap):
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise AttaError("bad_arg", "expected nonnegative integer iterations", path="iterations")
    value = _finite_scalar(value, name)
    if value <= 0:
        raise AttaError("bad_arg", "expected a finite positive time step", path=name)
    return min(value, cap)


def reinitialize_sdf(grid: SparseBrickSDF, *, iterations: int = 6, cfl: float = 0.45,
                     freeze_mask: FreezeMask | None = None) -> dict:
    """Re-distance the allocated band with fixed subcell interface data."""
    from ._accel import eikonal_step_narrowband

    cfl = _check_steps(iterations, cfl, "cfl", .5)
    keys = list(grid.bricks)
    h = grid.voxel_size
    speed = np.empty((len(keys),) + (BRICK_SIZE,) * 3, dtype=np.float64)
    fixed = np.full(speed.shape, np.nan, dtype=np.float32)
    before = after = 0.
    count = count_after = start = 0
    # Only face neighbors enter the six-point gradient and upwind stencil.
    batches = [(batch, grid._halo_reader(batch, _AXIAL_HALO)) for batch in _batches(keys)]
    for batch, read in batches:
        center, neighbors = _stencil(read(np.float64))
        # Freeze the smoothed sign once, before any brick is modified.
        # dtau = cfl*h cancels the denominator in the Godunov norm.
        speed[start:start + len(batch)] = cfl * (center / np.hypot(center, h))
        near, norm, error, n = _grad_error(center, neighbors, h)
        before += error
        count += n
        # Russo-Smereka subcell fix. Bound the central norm from below
        # by each axial jump so an edge crossing stays within one voxel.
        for left, right in neighbors:
            norm = np.maximum(norm, np.maximum(abs(center - left), abs(right - center)))
        fixed[start:start + len(batch)][near] = h * center[near] / np.maximum(norm[near], h * 1e-12)
        start += len(batch)

    def upwind(rows, center, neighbors, halo):
        return eikonal_step_narrowband(halo, speed[rows], fixed[rows], h)

    _iterate_band(grid, keys, iterations, freeze_mask, upwind, batches)
    for _, read in batches:
        _, _, error, n = _grad_error(*_stencil(read(np.float64)), h)
        after += error
        count_after += n
    return {"op": "reinitialize", "bricks": len(keys), "iterations": iterations,
            "mean_grad_error_before": before / max(count, 1),
            "mean_grad_error_after": after / max(count_after, 1)}


def _expand_band(grid, distance):
    """Reserve neighboring tiles along moving faces, edges and corners."""
    needed = set()
    limit = min(grid.band_dist - .5 * grid.voxel_size, abs(distance) + grid.voxel_size)
    sides = (slice(0, 1), slice(None), slice(-1, None))
    for batch in _batches(list(grid.bricks)):
        data = np.asarray([grid.bricks[tuple(k)] for k in batch])
        for off in _NEIGHBORS:
            if not off.any():
                continue
            edge = data[(slice(None),) + tuple(sides[i + 1] for i in off)]
            close = (np.abs(edge) <= limit).any(axis=(1, 2, 3))
            needed.update(tuple(k) for k in batch[close] + off if tuple(k) not in grid.bricks)
    if len(grid.bricks) + len(needed) > grid.max_bricks:
        raise AttaError("sculpt_budget", "offset exceeds sparse brick budget", path="max_bricks",
                        fix="increase voxel_size or max_bricks")
    for key in sorted(needed):
        grid.ensure_brick(key)
    return len(needed)


def morph_offset(grid: SparseBrickSDF, distance: float, *, reinitialize: bool = True,
                 freeze_mask: FreezeMask | None = None) -> dict:
    """Offset in metres. Positive distances expand the negative region."""
    distance = _finite_scalar(distance, "distance")
    ratio = abs(distance) / grid.band_dist
    if not math.isfinite(ratio / .4):
        raise AttaError("bad_arg", "offset is not representable in voxels", path="distance")
    steps = math.ceil(ratio / .4) if ratio > .5 else int(distance != 0)
    expanded = removed = 0
    for index in range(steps):
        if not grid.bricks:
            break
        delta = distance / steps
        expanded += _expand_band(grid, delta)
        for batch in _batches(list(grid.bricks)):
            values = np.asarray([grid.bricks[tuple(k)] for k in batch], dtype=float)
            weight = _mobility(grid, batch, freeze_mask)
            shifted = np.clip(values - delta, -grid.band_dist, grid.band_dist)
            for key, tile in zip(batch, weight * shifted + (1 - weight) * values):
                grid.bricks[tuple(key)][...] = tile
        # Intermediate re-distancing keeps large offsets away from the clip.
        if reinitialize or index + 1 < steps:
            reinitialize_sdf(grid, iterations=max(8, 3 * grid.band_voxels), freeze_mask=freeze_mask)
        # Only exact background tiles can be discarded. Frozen samples can
        # legitimately exceed the band or have mixed signs within a tile.
        band = np.float32(grid.band_dist)
        for key in list(grid.bricks):
            tile = grid.bricks[key]
            if abs(tile.flat[0]) == band and np.all(tile == tile.flat[0]):
                grid.brick_signs[key] = -1 if tile.flat[0] < 0 else 1
                del grid.bricks[key]
                for tags in grid.tag_fields.values():
                    tags.pop(key, None)
                removed += 1
    return {"op": "morph_offset", "distance": distance, "substeps": steps,
            "bricks": len(grid.bricks), "expanded": expanded, "pruned": removed}


def _morph_pair(grid, radius, mask, op, direction):
    radius = _finite_scalar(radius, "radius")
    if radius < 0:
        raise AttaError("bad_arg", "expected finite nonnegative radius", path="radius")
    reports = [morph_offset(grid, sign * radius, freeze_mask=mask) for sign in (direction, -direction)]
    return {"op": op, "radius": radius, "bricks": len(grid.bricks), "offsets": reports}


def morph_open(grid: SparseBrickSDF, radius: float, *, freeze_mask: FreezeMask | None = None) -> dict:
    """Erode then dilate to remove narrow protrusions."""
    return _morph_pair(grid, radius, freeze_mask, "morph_open", -1)


def morph_close(grid: SparseBrickSDF, radius: float, *, freeze_mask: FreezeMask | None = None) -> dict:
    """Dilate then erode to fill narrow gaps."""
    return _morph_pair(grid, radius, freeze_mask, "morph_close", 1)


def mean_curvature_smooth(grid: SparseBrickSDF, *, iterations: int = 4, dt: float = .12,
                          freeze_mask: FreezeMask | None = None) -> dict:
    """Mean curvature flow with time measured in squared voxel widths."""
    dt = _check_steps(iterations, dt, "dt", .2)
    keys = list(grid.bricks)

    def flow(rows, center, neighbors, halo):
        # |grad| div(grad/|grad|) = trace(H) - n.T H n in voxel units.
        grad = [(b - a) * .5 for a, b in neighbors]
        norm = np.sqrt(sum(g*g for g in grad))
        normal = [g / np.maximum(norm, grid.voxel_size * 1e-10) for g in grad]
        change = sum((1 - n*n) * (a + b - 2*center)
                     for n, (a, b) in zip(normal, neighbors))
        for i, j in ((0, 1), (1, 2), (0, 2)):
            view = np.moveaxis(halo, (i+1, j+1), (1, 2))
            mixed = (view[:, 2:, 2:, 1:-1] + view[:, :-2, :-2, 1:-1]
                     - view[:, 2:, :-2, 1:-1] - view[:, :-2, 2:, 1:-1]) * .25
            change -= 2 * normal[i] * normal[j] * np.moveaxis(mixed, (1, 2), (i+1, j+1))
        return center + dt * np.clip(change, -grid.voxel_size, grid.voxel_size)

    batches = [(batch, grid._halo_reader(batch)) for batch in _batches(keys)]
    _iterate_band(grid, keys, iterations, freeze_mask, flow, batches)
    if iterations:
        reinitialize_sdf(grid, iterations=2, freeze_mask=freeze_mask)
    return {"op": "curvature_smooth", "iterations": iterations, "dt": dt, "bricks": len(keys)}


def apply_sculpt_op(
    grid: SparseBrickSDF,
    op_spec: dict[str, Any],
    *,
    freeze_mask: FreezeMask | None = None,
    input_meshes: dict[str, Mesh] | None = None,
    mirror_x: bool = False,
    mirror_y: bool = False,
) -> dict[str, Any]:
    """Apply one declarative sculpt brush operation to ``grid`` in place (metres)."""
    if not isinstance(op_spec, dict) or not op_spec.get("op"):
        raise AttaError("bad_arg", "sculpt op must be a dict with 'op'",
                        path="ops", fix='pass {"op": "curve_carve", ...}')
    op = str(op_spec["op"]).strip().lower()
    fm = freeze_mask if (freeze_mask is not None and not freeze_mask.empty) else None
    raw_tag = op_spec.get("tag") or op_spec.get("label") or op_spec.get("weight_name")
    tag = str(raw_tag).strip() if raw_tag else None
    reflections = np.array(list(product((1, -1) if mirror_x else (1,),
                                        (1, -1) if mirror_y else (1,), (1,))))

    if op in ("paint_tag", "tag_region"):
        return _paint_tag(grid, op_spec, raw_tag, fm, reflections)
    if op == "reinitialize":
        return reinitialize_sdf(grid, iterations=op_spec.get("iterations", 6),
                                cfl=op_spec.get("cfl", .45), freeze_mask=fm)
    if op == "curvature_smooth":
        return mean_curvature_smooth(grid, iterations=op_spec.get("iterations", 4),
                                     dt=op_spec.get("dt", .12), freeze_mask=fm)
    if op == "morph_offset":
        return morph_offset(grid, op_spec.get("distance"),
                            reinitialize=op_spec.get("reinitialize", True), freeze_mask=fm)
    if op in ("morph_open", "morph_close"):
        method = morph_open if op == "morph_open" else morph_close
        return method(grid, op_spec.get("radius"), freeze_mask=fm)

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
            keys = _brush_keys(grid, p_lo - pad, p_hi + pad, reflections)
        else:
            keys = list(grid.bricks.keys())
            # An intersection can expose a target wholly inside the coarse
            # negative region. Retain only tiles along the new boundary.
            keys.extend(bk for bk, value in grid.brick_signs.items()
                        if value < 0 and bk not in grid.bricks)

        k_tag = max(k, grid.voxel_size * 1.5)
        touched = 0
        for bk in keys:
            pts = grid.brick_world_coords(bk)
            # Combine copies before blending. A centred target must only
            # affect the field once, including for subtract and intersect.
            other = np.minimum.reduce([_eval_primitive_sdf(prim, p, input_meshes)[0]
                                       for p in _brush_points(pts, reflections)])
            m = fm.evaluate(pts) if fm is not None else None
            if bk not in grid.bricks:
                if other.max() <= -grid.band_dist - k or (m is not None and m.min() == 1):
                    continue
                if other.min() > grid.band_dist and (m is None or not m.any()):
                    del grid.brick_signs[bk]
                    continue
                grid.ensure_brick(bk)
            old_v = grid.bricks[bk].ravel().astype(np.float64)
            if op in ("smooth_union", "union"):
                res = sdfkit.smooth_union(old_v, other, k) if k > 0 else sdfkit.union(old_v, other)
            elif op in ("smooth_subtract", "subtract"):
                res = sdfkit.smooth_subtract(old_v, other, k) if k > 0 else sdfkit.subtract(old_v, other)
            else:
                res = sdfkit.smooth_intersect(old_v, other, k) if k > 0 else sdfkit.intersect(old_v, other)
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
                    grid.paint_tag_brick(tag, bk, w_tag, mode="max", attenuate_others=True)
                else:
                    w_tag = np.clip(0.5 + 0.5 * (other - old_v) / k_tag, 0.0, 1.0)
                    if m is not None:
                        w_tag = w_tag * (1.0 - m)
                    grid.paint_tag_brick(tag, bk, w_tag, mode="max", attenuate_others=True)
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
        keys = _brush_keys(grid, lo, hi, reflections)
        sign = +1.0 if op == "curve_carve" else -1.0

        def stroke_weight(pts, old_v):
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
            return prof * taper

        touched = 0
        for bk in keys:
            pts = grid.brick_world_coords(bk)
            old_v = grid.bricks[bk].ravel().astype(np.float64)
            # A crossing stroke can be its own reflection with reversed
            # taper. Combine influences, including both end profiles.
            weight = np.maximum.reduce([stroke_weight(p, old_v)
                                        for p in _brush_points(pts, reflections)])
            # Restrict influence along depth envelope so opposite thin wall isn't punctured blindly
            depth_env = _wendland_c2(np.abs(old_v) - depth, max(depth + grid.voxel_size * 2.0, half_w))
            w_eff = weight * depth_env
            if fm is not None:
                w_eff = w_eff * (1.0 - fm.evaluate(pts))
            delta = sign * depth * w_eff
            if np.any(delta != 0.0):
                grid.bricks[bk] = (old_v + delta).reshape(BRICK_SIZE, BRICK_SIZE, BRICK_SIZE).astype(np.float32)
                if tag:
                    grid.paint_tag_brick(tag, bk, w_eff, mode="max", attenuate_others=True)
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
        keys = _brush_keys(grid, lo, hi, reflections)
        touched = 0
        for bk in keys:
            pts = grid.brick_world_coords(bk)
            old_v = grid.bricks[bk].ravel().astype(np.float64)
            r_norm = np.minimum.reduce([np.linalg.norm((p - center) / radii, axis=1)
                                        for p in _brush_points(pts, reflections)])
            w = _wendland_c2(r_norm, 1.0)
            if fm is not None:
                w = w * (1.0 - fm.evaluate(pts))
            delta = sign * strength * w
            if np.any(delta != 0.0):
                grid.bricks[bk] = (old_v + delta).reshape(BRICK_SIZE, BRICK_SIZE, BRICK_SIZE).astype(np.float32)
                if tag:
                    grid.paint_tag_brick(tag, bk, w, mode="max", attenuate_others=True)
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
        keys = _brush_keys(grid, poly.min(axis=0) - pad, poly.max(axis=0) + pad, reflections)
        touched = 0
        for bk in keys:
            pts = grid.brick_world_coords(bk)
            old_v = grid.bricks[bk].ravel().astype(np.float64)
            d_curve = np.minimum.reduce([_polyline_closest(p, poly)[0]
                                         for p in _brush_points(pts, reflections)])
            # Mexican-hat / sharp-ridge kernel: lifts center sharply, pinches flanks slightly inward
            u = np.clip(d_curve / max(width, _EPS), 0.0, 1.0)
            ridge = ((1.0 - u) ** 3) * (1.0 - 2.2 * u)
            fm_w = (1.0 - fm.evaluate(pts)) if fm is not None else 1.0
            delta = -strength * ridge * fm_w
            if np.any(delta != 0.0):
                grid.bricks[bk] = (old_v + delta).reshape(BRICK_SIZE, BRICK_SIZE, BRICK_SIZE).astype(np.float32)
                if tag:
                    grid.paint_tag_brick(tag, bk, ((1.0 - u) ** 2) * fm_w, attenuate_others=True)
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
        keys = _masked_keys(grid, mask_spec, reflections)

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
                w = _brush_mask(grid, mask_spec, pts, reflections)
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
        keys = _masked_keys(grid, mask_spec, reflections)

        # Mirrored normal masks must see the same pre-stroke gradients on
        # either side of a brick boundary, independent of traversal order.
        defer = len(reflections) > 1 and mask_spec and "normal_dir" in mask_spec
        updates = {} if defer else grid.bricks
        touched = 0
        for bk in keys:
            pts = grid.brick_world_coords(bk)
            old_v = grid.bricks[bk].ravel().astype(np.float64)
            w = _brush_mask(grid, mask_spec, pts, reflections)
            if fm is not None:
                w *= (1.0 - fm.evaluate(pts))
            if not np.any(w > 1e-6):
                continue
            q = pts / wl
            if mirror_x:
                q[:, 0] = np.abs(q[:, 0])
            if mirror_y:
                q[:, 1] = np.abs(q[:, 1])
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
            updates[bk] = (old_v + delta).reshape(BRICK_SIZE, BRICK_SIZE, BRICK_SIZE).astype(np.float32)
            if tag:
                grid.paint_tag_brick(tag, bk, np.clip(w * np.abs(noise), 0.0, 1.0),
                                     attenuate_others=True)
            touched += 1
        if defer:
            grid.bricks.update(updates)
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
            updates = {} if len(reflections) > 1 else grid.bricks
            touched = 0
            for bk in keys:
                pts = grid.brick_world_coords(bk)
                old_v = grid.bricks[bk].ravel().astype(np.float64)
                g = grid.gradient(pts)
                gn = np.linalg.norm(g, axis=1, keepdims=True)
                nrm = np.abs(g / np.where(gn > _EPS, gn, 1.0)) ** 4.0
                nrm /= np.maximum(nrm.sum(axis=1, keepdims=True), 1e-6)
                q = pts / max(tile, _EPS)
                if mirror_x:
                    q[:, 0] = np.abs(q[:, 0])
                if mirror_y:
                    q[:, 1] = np.abs(q[:, 1])
                q = np.mod(q, 1.0)
                hx = _bilinear_sample(q[:, 1], q[:, 2])
                hy = _bilinear_sample(q[:, 0], q[:, 2])
                hz = _bilinear_sample(q[:, 0], q[:, 1])
                hval = nrm[:, 0] * hx + nrm[:, 1] * hy + nrm[:, 2] * hz
                fm_w = (1.0 - fm.evaluate(pts)) if fm is not None else 1.0
                delta = -depth * hval * fm_w
                updates[bk] = (old_v + delta).reshape(BRICK_SIZE, BRICK_SIZE, BRICK_SIZE).astype(np.float32)
                if tag:
                    grid.paint_tag_brick(tag, bk, np.clip(np.abs(hval) * fm_w, 0.0, 1.0),
                                         attenuate_others=True)
                touched += 1
            if len(reflections) > 1:
                grid.bricks.update(updates)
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
        keys = _brush_keys(grid, corners.min(axis=0) - grid.band_dist,
                           corners.max(axis=0) + grid.band_dist, reflections)

        def projection(points):
            rel = points - origin[None, :]
            pu = (rel @ u_ax) / max(su, _EPS) + 0.5
            pv = (rel @ v_ax) / max(sv, _EPS) + 0.5
            pn = rel @ n_ax
            inside_uv = (pu >= 0.0) & (pu <= 1.0) & (pv >= 0.0) & (pv <= 1.0) & (np.abs(pn) <= max_n)
            hval = np.zeros(len(points), dtype=np.float64)
            if not inside_uv.any():
                return hval
            hval[inside_uv] = _bilinear_sample(pu[inside_uv], pv[inside_uv])
            # Smooth rectangular/circular border fade
            if edge_fade > 1e-6:
                d_edge = np.minimum(np.minimum(pu, 1.0 - pu), np.minimum(pv, 1.0 - pv))
                fade = np.clip(d_edge / edge_fade, 0.0, 1.0)
                fade = fade * fade * (3.0 - 2.0 * fade)
            else:
                fade = inside_uv.astype(np.float64)
            n_fade = _wendland_c2(np.abs(pn) - 0.5 * max_n, 0.5 * max_n)
            return hval * fade * n_fade

        touched = 0
        for bk in keys:
            pts = grid.brick_world_coords(bk)
            old_v = grid.bricks[bk].ravel().astype(np.float64)
            hval = projection(pts)
            for reflection in reflections[1:]:
                other = projection(pts * reflection)
                hval = np.where(np.abs(other) > np.abs(hval), other, hval)
            fm_w = (1.0 - fm.evaluate(pts)) if fm is not None else 1.0
            delta = -depth * hval * fm_w
            if np.any(delta != 0.0):
                grid.bricks[bk] = (old_v + delta).reshape(BRICK_SIZE, BRICK_SIZE, BRICK_SIZE).astype(np.float32)
                if tag:
                    grid.paint_tag_brick(tag, bk, np.clip(np.abs(hval) * fm_w, 0.0, 1.0),
                                         attenuate_others=True)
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
            "procedural_micro, relief_2d, reinitialize, morph_offset, morph_open, "
            "morph_close, curvature_smooth, paint_tag or tag_region",
    )


def apply_sculpt_ops(
    grid: SparseBrickSDF,
    ops: Sequence[dict[str, Any]],
    *,
    freeze_mask: FreezeMask | None = None,
    input_meshes: dict[str, Mesh] | None = None,
    mirror_x: bool = False,
    mirror_y: bool = False,
) -> list[dict[str, Any]]:
    """Apply declarative sculpt operations to ``grid``, in metres.

    Mirror flags reflect local brush coordinates across the selected world
    planes. Global operations run once. For semantic paint, supply a string
    ``tag`` and a sphere, box, cylinder, curve (``points`` and ``radius``),
    ``normal_dir`` with optional ``normal_min_dot``, or ``z_range``. Direction
    and height predicates may also restrict a geometric region.
    """
    return [
        apply_sculpt_op(grid, op, freeze_mask=freeze_mask, input_meshes=input_meshes,
                        mirror_x=mirror_x, mirror_y=mirror_y)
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


# Edges on each of the six faces, indexed by 2 * axis + side.
_FACE_EDGES = np.array([
    np.flatnonzero((_CUBE_CORNERS[_CUBE_EDGES, axis] == side).all(axis=1))
    for axis in range(3) for side in (0, 1)
])


@lru_cache(maxsize=1024)
def _sheet_labels(code, flipped=0):
    """Connect face arcs into disjoint vertex links on the cube boundary.

    Each crossing has degree two, one incident arc on either face. Pair
    checkerboards around negative corners by default. Both incident cells
    must agree on any reversal of that pairing.
    """
    inside = (code & (1 << np.arange(8))) != 0
    crosses = inside[_CUBE_EDGES[:, 0]] != inside[_CUBE_EDGES[:, 1]]
    links = [[] for _ in range(12)]
    for face, edges in enumerate(_FACE_EDGES):
        active = edges[crosses[edges]]
        if not len(active):
            continue
        if len(active) == 4:
            ends = _CUBE_EDGES[active]
            corners = ends[inside[ends] != bool(flipped & (1 << face))]
            active = active[np.argsort(corners)]
        for a, b in active.reshape(-1, 2):
            links[a].append(b)
            links[b].append(a)

    labels = np.full(12, -1, dtype=np.int8)
    sheet = 0
    for edge in np.flatnonzero(crosses):
        if labels[edge] >= 0:
            continue
        stack = [edge]
        while stack:
            i = stack.pop()
            if labels[i] < 0:
                labels[i] = sheet
                stack.extend(links[i])
        sheet += 1
    return labels


_CELL_SHEETS = np.stack([_sheet_labels(code) for code in range(256)])


def _active_cells(grid):
    """Read boundary samples once per brick, retaining only mixed-sign cells."""
    keys = np.asarray(list(grid.bricks), dtype=np.int64)
    sites, values = [], []
    for start in range(0, len(keys), 256):
        batch = keys[start:start + 256]
        tiles = grid._halo(batch)
        negative = tiles < 0
        low = negative[:, :-1, :-1, :-1]
        mixed = np.zeros_like(low)
        for x, y, z in _CUBE_CORNERS[1:]:
            mixed |= low != negative[:, x:x + BRICK_SIZE + 1, y:y + BRICK_SIZE + 1,
                                     z:z + BRICK_SIZE + 1]
        rows, x, y, z = np.nonzero(mixed)
        if not len(rows):
            continue
        # Include cells anchored just outside a brick. This also closes
        # fields painted right up to an otherwise unallocated brick face.
        local = np.column_stack((x, y, z))
        sites.append(batch[rows] * BRICK_SIZE + local - 1)
        i, j, k = (local[:, None] + _CUBE_CORNERS).transpose(2, 0, 1)
        values.append(tiles[rows[:, None], i, j, k])
    if not sites:
        raise AttaError("sculpt_empty", "sparse SDF contains no zero-isosurface crossing",
                        path="grid", fix="check sculpt ops or increase solid radius")
    sites = np.concatenate(sites)
    # Shared halo cells have identical corner samples.
    _, first = np.unique(sites.view("V24").ravel(), return_index=True)
    return sites[first], np.concatenate(values)[first].astype(np.float64)


def _resolve_sheets(codes, cells):
    """Split parallel dual edges without introducing a T-junction.

    Two arcs on a shared checkerboard face can belong to one loop on
    *both* sides. Reversing that face splits each of those loops in two.
    Process disjoint pairs together. Splits cannot create new parallel
    edges, so one pass over the six axis/parity classes suffices.
    """
    labels = _CELL_SHEETS[codes]
    flips = np.zeros(len(codes), dtype=np.uint8)
    for axis in range(3):
        left, right = _FACE_EDGES[2 * axis:2 * axis + 2]
        edge = labels[:, right]
        same = (edge[:, 0] >= 0) & (edge == edge[:, :1]).all(axis=1)
        if not same.any():
            continue
        for parity in (0, 1):
            i = np.flatnonzero(same & ((cells.coords[:, axis] & 1) == parity))
            if not len(i):
                continue
            other = cells.coords[i].copy()
            other[:, axis] += 1
            j = cells.lookup(other)
            a, b = labels[i][:, right], labels[j][:, left]
            split = (j >= 0) & (a == a[:, :1]).all(axis=1) & (b == b[:, :1]).all(axis=1)
            if not split.any():
                continue
            i, j = i[split], j[split]
            flips[i] |= 1 << (2 * axis + 1)
            flips[j] |= 1 << (2 * axis)
            for row in np.concatenate((i, j)):
                labels[row] = _sheet_labels(int(codes[row]), int(flips[row]))
    return labels


def _dual_edges(grid, sites, values):
    """One Hermite sample and one oriented quad per crossed lattice edge."""
    cells = _Index3(sites)
    inside = values < 0
    codes = inside @ (1 << np.arange(8))
    labels = _resolve_sheets(codes, cells)
    count = labels.max(axis=1).astype(np.int64) + 1
    first = np.cumsum(count) - count
    owners = np.repeat(np.arange(len(sites)), count)
    quads, crossings = [], []
    for axis, edge_ids in enumerate(((0, 1, 3, 2), (4, 6, 7, 5), (8, 9, 11, 10))):
        end = 1 << axis
        rows = np.flatnonzero(inside[:, 0] != inside[:, end])
        if not len(rows):
            continue
        edges = np.array(edge_ids)
        offsets = _CUBE_CORNERS[_CUBE_EDGES[edges, 0]]
        base = sites[rows]
        incident = cells.lookup((base[:, None] - offsets).reshape(-1, 3)).reshape(-1, 4)
        if (incident < 0).any():
            raise AttaError("sculpt_not_closed", "missing dual cells at a band boundary",
                            path="grid", fix="allocate a band around the entire surface")
        q = first[incident] + labels[incident, edges]
        flip = ~inside[rows, 0]
        q[flip] = q[flip, ::-1]
        quads.append(q)
        fa = values[rows, 0]
        t = fa / (fa - values[rows, end])
        point = base.astype(np.float64)
        point[:, axis] += t
        crossings.append(point)
    points = np.concatenate(crossings)
    gradient = grid.gradient(grid.origin + points * grid.voxel_size)
    length = np.linalg.norm(gradient, axis=1, keepdims=True)
    normals = gradient / np.where(length > _EPS, length, 1.0)
    return sites[owners], np.concatenate(quads), points, normals


def _damped_inverse(a, lam, tol):
    """Batched damped pseudoinverse of the rectangular Hermite matrix."""
    u, sigma, vt = np.linalg.svd(a, full_matrices=False)
    threshold = max(tol, np.finfo(float).eps * a.shape[1]) * sigma[:, :1]
    keep = (sigma >= threshold) & (sigma > 0)
    gain = np.divide(sigma, sigma**2 + lam**2, where=keep, out=np.zeros_like(sigma))
    return vt.transpose(0, 2, 1) @ (gain[:, :, None] * u.transpose(0, 2, 1))


def _solve_box_qef(a, b, lo, hi, lam, tol=0.0):
    """Minimise ||A x - b||² + lam² ||x||² in a 3D box, relative to the mass point."""
    x = np.einsum("nij,nj->ni", _damped_inverse(a, lam, tol), b)
    outside = ((x < lo) | (x > hi)).any(axis=1)
    if not outside.any():
        return x

    # The constrained optimum lies in the relative interior of a face,
    # edge or corner. For each set of free axes, factor just once and
    # reuse the factorisation across all lower/upper bound combinations.
    a, b, lo, hi = a[outside], b[outside], lo[outside], hi[outside]
    best = np.full(len(a), np.inf)
    solution = np.empty_like(lo)
    for mask in range(1, 8):
        fixed = (mask & np.array([1, 2, 4])) != 0
        free = ~fixed
        bound_matrix = a[:, :, fixed]
        if free.any():
            inverse = _damped_inverse(a[:, :, free], lam, 0.0)
        for side in product((False, True), repeat=int(fixed.sum())):
            candidate = np.empty_like(lo)
            bound = np.where(side, hi[:, fixed], lo[:, fixed])
            candidate[:, fixed] = bound
            if free.any():
                rhs = b - np.einsum("nij,nj->ni", bound_matrix, bound)
                candidate[:, free] = np.einsum("nij,nj->ni", inverse, rhs)
            feasible = ((candidate >= lo) & (candidate <= hi)).all(axis=1)
            residual = np.einsum("nij,nj->ni", a, candidate) - b
            error = np.sum(residual**2, axis=1) + lam**2 * np.sum(candidate**2, axis=1)
            use = feasible & (error < best)
            best[use], solution[use] = error[use], candidate[use]
    x[outside] = solution
    return x


def _sheet_vertices(owners, quads, points, normals, lam, tol, margin):
    """Group shared Hermite samples into normalized K x 3 systems, one per sheet."""
    vertices = quads.ravel()
    counts = np.bincount(vertices, minlength=len(owners))
    ends = counts.cumsum()
    edge_ids = np.argsort(vertices, kind="stable") // 4
    result = np.empty_like(owners, dtype=np.float64)
    for start in range(0, len(owners), 16384):
        sl = slice(start, start + 16384)
        n = counts[sl, None]
        col = np.arange(n.max())
        valid = col < n
        ids = edge_ids[ends[sl, None] - n + np.where(valid, col, 0)]
        # Work in local voxel coordinates. Normalisation makes the damping
        # independent of edge count, world translation and voxel size.
        p = points[ids] - owners[sl, None, :]
        mass = np.sum(p * valid[..., None], axis=1) / n
        a = normals[ids] * (valid / np.sqrt(n))[..., None]
        b = np.einsum("nij,nij->ni", a, p - mass[:, None, :])
        dx = _solve_box_qef(a, b, -margin - mass, 1 + margin - mass, lam, tol)
        result[sl] = owners[sl] + (mass + dx)
    return result


def _ensure_watertight_manifold(verts, tris):
    """Last-resort double-precision repair. Rebuild *both* outputs together."""
    try:
        import manifold3d

        fixed = manifold3d.Manifold(manifold3d.Mesh64(
            vert_properties=np.asarray(verts, dtype=np.float64),
            tri_verts=np.asarray(tris, dtype=np.uint64),
        )).to_mesh64()
        v = np.asarray(fixed.vert_properties[:, :3], dtype=np.float64)
        f = np.asarray(fixed.tri_verts, dtype=np.int64)
        if len(f):
            # Split each repaired triangle into three quads. Neighbours
            # share a midpoint and all subdivisions stay on the triangle.
            edges = np.stack((f, np.roll(f, -1, axis=1)), axis=-1).reshape(-1, 2)
            edges, inv = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True)
            mid = len(v) + inv.reshape(-1, 3)
            center = len(v) + len(edges) + np.arange(len(f))
            vertices = np.vstack((v, v[edges].mean(axis=1), v[f].mean(axis=1)))
            quads = np.stack((f, mid, np.broadcast_to(center[:, None], f.shape),
                              np.roll(mid, 1, axis=1)), axis=2).reshape(-1, 4)
            faces = quads[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
            mesh = Mesh(vertices, faces, {"kind": "dual_contour"})
            topo = topology(mesh)
            if topo["closed"] and not topo["degenerate_faces"]:
                return mesh, quads, topo
    except (ImportError, AttributeError, RuntimeError, ValueError, TypeError):
        pass
    raise AttaError("sculpt_not_closed", "failed to extract a closed manifold",
                    path="grid", fix="decrease voxel_size or enlarge the band")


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

    from scipy.sparse import csr_matrix

    def adjacency(u, v):
        rows, cols = np.r_[u, v], np.r_[v, u]
        return csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_v, n_v))

    if len(sm_idx):
        neighbors = adjacency(uniq_u, uniq_v)[sm_idx]
        incidence = csr_matrix((np.ones(quads.size),
                                (quads.ravel(), np.repeat(np.arange(len(quads)), 4))),
                               shape=(n_v, len(quads)))[sm_idx]
    if has_cl:
        ridges = adjacency(sharp_u, sharp_v)[crease_line_mask]

    for _ in range(int(iters)):
        if len(sm_idx) > 0:
            # Area-weighted quad vertex normals (smoother than finite-diff voxel gradients)
            qn = (
                np.cross(cur[quads[:, 1]] - cur[quads[:, 0]], cur[quads[:, 2]] - cur[quads[:, 0]])
                + np.cross(cur[quads[:, 2]] - cur[quads[:, 0]], cur[quads[:, 3]] - cur[quads[:, 0]])
            )
            vn = incidence @ qn
            vnn = np.linalg.norm(vn, axis=1, keepdims=True)
            n_sm = vn / np.where(vnn > 1e-12, vnn, 1.0)
            lap_sm = (neighbors @ cur) / deg_safe[sm_idx, None] - cur[sm_idx]
            # Strict tangential projection: zero dome flattening / zero volume shrinkage
            lap_t = lap_sm - np.einsum("ij,ij->i", lap_sm, n_sm)[:, None] * n_sm
            cur[sm_idx] += (lam * free_w[sm_idx, None]) * lap_t

        if has_cl:
            c_lap = 0.5 * (ridges @ cur) - cur[crease_line_mask]
            cur[crease_line_mask] += (0.25 * free_w[crease_line_mask, None]) * c_lap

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


def _surface_weights(grid, verts):
    weights = {}
    remaining = np.ones(len(verts))
    for name in sorted(grid.tag_fields):
        if name != grid.base_tag:
            weights[name] = grid.sample_tag(name, verts)
            remaining -= weights[name]
    base = np.maximum(0., remaining)
    if grid.base_tag in grid.tag_fields:
        base = np.maximum(base, grid.sample_tag(grid.base_tag, verts))
    return {grid.base_tag: base, **weights}


def _dominant_face_tags(weights, faces=None):
    """Classify centroid samples or average vertex weights on the final faces."""
    count = len(next(iter(weights.values()))) if faces is None else len(faces)
    best = np.full(count, -1.)
    names = np.empty(count, dtype=object)
    for name, values in weights.items():
        score = values if faces is None else values[faces].mean(axis=1)
        wins = score > best
        names[wins] = name
        best[wins] = score[wins]
    return names.tolist()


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
    sites, values = _active_cells(grid)
    n_cells = len(sites)
    owners, quads, points, normals = _dual_edges(grid, sites, values)
    # Keep the existing 1% default inset so adjacent grooves stay separate.
    margin = float(clamp_margin)
    if abs(margin) < 1e-12:
        margin = -0.01
    if not math.isfinite(margin) or margin <= -0.5:
        raise AttaError("bad_arg", "clamp_margin must leave a nonempty cell", path="clamp_margin")
    local = _sheet_vertices(owners, quads, points, normals, max(0., float(qef_lambda)),
                            float(svd_tol_ratio), margin)
    verts = grid.origin + local * h

    # Use the pre-fairing creases to constrain tangential smoothing.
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

    # Anti-fold quad triangulation: align both split triangle normals with SDF gradient,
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

    tri_mesh = Mesh(verts, tris, {"kind": "dual_contour"})
    topo = topology(tri_mesh)
    if make_watertight and (not topo["closed"] or topo["degenerate_faces"]):
        tri_mesh, quads, topo = _ensure_watertight_manifold(verts, tris)
        verts = tri_mesh.verts
        creases, _, _, _, _, _ = _extract_quad_creases(verts, quads, sharp_angle_deg)

    # Semantic sampling follows any topology changes.
    weights_dict: dict[str, np.ndarray] = {}
    face_tags: list[str] | None = None
    semantic_summary: dict[str, Any] | None = None
    if grid.tag_fields:
        weights_dict = _surface_weights(grid, verts)
        face_tags = _dominant_face_tags(weights_dict, quads)
        tri_mesh.meta["face_tags"] = _dominant_face_tags(weights_dict, tri_mesh.faces)
        face_counts: dict[str, int] = {}
        for t in face_tags:
            face_counts[t] = face_counts.get(t, 0) + 1
        semantic_summary = {
            "base_tag": grid.base_tag,
            "tags": list(weights_dict),
            "face_counts": face_counts,
        }
    else:
        tri_mesh.meta["face_tags"] = [grid.base_tag] * len(tri_mesh.faces)

    quad_faces_list = [tuple(int(x) for x in row) for row in quads]
    quad_mesh_obj = None
    if extract_quads:
        from .quadmesh import QuadMesh

        quad_mesh_obj = QuadMesh(
            verts=verts.copy(), faces=quad_faces_list, creases=dict(creases),
            weights=weights_dict, face_tags=face_tags,
            meta={"kind": "dual_contour", "sharp_angle_deg": float(sharp_angle_deg),
                  **({"semantic_tags": semantic_summary} if semantic_summary else {})},
        )

    info = {
        "method": "hermite_qef_dual_contouring",
        "exact": False,
        "n_active_cells": int(n_cells),
        "n_sheet_vertices": int(len(owners)),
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
    tree = get_bvh(sculpted_mesh)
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
        dists = tree.closest_points(pts_in)[0]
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


def _clip_roi(grid, lo, hi):
    """Intersect the grid with a box, including cuts through the coarse interior."""
    if grid.brick_signs:
        keys = np.asarray(list(grid.brick_signs), dtype=np.int64)
        lower = grid.origin + keys * (BRICK_SIZE * grid.voxel_size)
        upper = lower + (BRICK_SIZE - 1) * grid.voxel_size
        outside = ((upper < lo - grid.band_dist) | (lower > hi + grid.band_dist)).any(axis=1)
        deep = ((lower > lo + grid.band_dist) & (upper < hi - grid.band_dist)).all(axis=1)
        for key in map(tuple, keys[outside].tolist()):
            del grid.brick_signs[key]
        for key in map(tuple, keys[~outside & ~deep].tolist()):
            if grid.brick_signs[key] < 0:
                grid.ensure_brick(key)
            del grid.brick_signs[key]
    center, size = (lo + hi) * 0.5, hi - lo
    for bk, block in grid.bricks.items():
        pts = grid.brick_world_coords(bk)
        wall = sdfkit.box(*pts.T, size=size, center=center)
        np.maximum(block, wall.reshape(block.shape), out=block)


def _transfer_face_tags(mesh, grid):
    """Recover labels from the nearest input triangle when a resample is necessary."""
    tags = mesh.meta.get("face_tags")
    if not isinstance(tags, (list, tuple)) or len(tags) != len(mesh.faces) or not tags:
        return
    names, ids = np.unique(np.asarray(tags, dtype=str), return_inverse=True)
    if len(names) == 1:
        if names[0] != grid.base_tag:
            weights = np.ones(BRICK_SIZE ** 3)
            for key in grid.bricks:
                grid.paint_tag_brick(names[0], key, weights)
        return
    tree = get_bvh(mesh)
    for batch in _batches(list(grid.bricks)):
        sites = batch[:, None, :] * BRICK_SIZE + _LOCAL
        pts = grid.origin + sites.reshape(-1, 3) * grid.voxel_size
        nearest = tree.closest_points(pts)[2]
        for key, labels in zip(batch, ids[nearest].reshape(len(batch), -1)):
            for label in np.unique(labels):
                grid.paint_tag_brick(names[label], tuple(key), labels == label)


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
    base_tag: str | None = None,
    band_voxels: int = 3,
    max_bricks: int = DEFAULT_MAX_BRICKS,
    input_meshes: dict[str, Mesh] | None = None,
    port_tol_m: float = 5e-4,
    reuse_sdf: bool = True,
    mirror_x: bool = False,
    mirror_y: bool = False,
) -> dict[str, Any]:
    """High-level Scheme 4 sculpting pipeline (full part or local ROI + watertight stitch).

    When ``roi_bbox`` is given, only the local region is voxelized at fine
    ``voxel_size`` with a smooth C2 boundary fade mask, sculpted, extracted via
    QEF Dual Contouring, and stitched back into ``base_mesh`` using exact
    ``manifold3d`` CSG replacement so the outside stays crisp and watertight.

    Full-part edits clone compatible sparse inputs, report ``info["reused_sdf"]``
    and retain the new grid in ``mesh.meta["_sparse_sdf"]``. A stitched ROI
    covers only part of the resulting mesh, so its grid stays local.
    Mirroring reflects brush footprints while keeping freeze regions fixed.
    """
    from . import boolean as _B
    from . import primitives as _P

    bb = base_mesh.bbox()
    diag = float(bb["diag"])
    if diag <= _EPS:
        raise AttaError("bad_arg", "base_mesh has zero extent", path="base_mesh",
                        fix="pass a non-degenerate 3D solid")
    source = base_mesh.meta.get("_sparse_sdf")
    requested = float(voxel_size) if voxel_size is not None else None
    reused = bool(reuse_sdf and roi_bbox is None and isinstance(source, SparseBrickSDF)
                  and source._matches(base_mesh, requested))
    h = source.voxel_size if reused else requested
    if h is None:
        h = max(diag / 48.0, 2e-4)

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

    if reused:
        grid = source.clone(max_bricks=max_bricks)
        if base_tag:
            grid.base_tag = str(base_tag).strip() or grid.base_tag
    else:
        grid = mesh_to_sparse_sdf(
            base_mesh, h, roi_bbox=roi_arr, band_voxels=band_voxels,
            max_bricks=max_bricks, base_tag=base_tag or "base",
            mirror_x=mirror_x, mirror_y=mirror_y,
        )
        _transfer_face_tags(base_mesh, grid)
    op_reports = apply_sculpt_ops(grid, ops, freeze_mask=fmask, input_meshes=input_meshes,
                                 mirror_x=mirror_x, mirror_y=mirror_y)

    if roi_arr is not None:
        # Close the ROI SDF cleanly slightly outside roi_arr so DC produces a watertight solid
        _clip_roi(grid, roi_arr[0] - h, roi_arr[1] + h)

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
        # Boolean stitching changes the triangle order. A clipped grid cannot
        # be reused as a complete solid on the next graph node.
        result_mesh.meta.pop("_sparse_sdf", None)
        # Coplanar triangles can merge across the entire painted patch.
        # Sample final centroids even when all three vertices lie outside it.
        centers = result_mesh.verts[result_mesh.faces].mean(axis=1)
        outside = ((centers < roi_arr[0]) | (centers > roi_arr[1])).any(axis=1)
        tags = np.full(len(centers), grid.base_tag, dtype=object)
        if not outside.all():
            tags[~outside] = _dominant_face_tags(_surface_weights(grid, centers[~outside]))
        original = base_mesh.meta.get("face_tags")
        if outside.any() and isinstance(original, (list, tuple)) and len(original) == len(base_mesh.faces):
            nearest = get_bvh(base_mesh).closest_points(centers[outside])[2]
            tags[outside] = np.asarray(original, dtype=object)[nearest]
        result_mesh.meta["face_tags"] = tags.tolist()
    else:
        grid._attach(result_mesh)

    drift = port_drift_check(base_mesh, result_mesh, freeze_ports, tol_m=max(port_tol_m, 1.5 * h))
    info = dict(extracted["info"])
    info.update({
        "ops": op_reports,
        "reused_sdf": reused,
        "mirror_x": bool(mirror_x),
        "mirror_y": bool(mirror_y),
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
