# -*- coding: utf-8 -*-
"""Design-rule checks: does the form read, and can it be made?

``verify`` answers "is this a valid solid".  It does not answer "does this look
like a thing, and could a factory build it".  That gap is why a model could
pass every geometric check and still be wrong: the numbers matched and the
shape did not.

This module encodes the checks professional modellers apply by eye, as
measurable predicates on a triangle mesh:

Readability
    ``silhouette_readability`` — IoU between the silhouette at full resolution
    and at 32 px.  If a form does not survive being shrunk, it will not read at
    game distance.  This is the "squint test", made numeric.
    ``negative_space`` — how much of the bounding box is empty, and whether the
    empty regions are large enough to read as gaps rather than noise.
    ``form_hierarchy`` — the distribution of feature sizes.  Good form has
    three scales (primary / secondary / tertiary); a single scale reads as a
    blob, a flat distribution reads as noise.

Proportion
    ``proportion`` — aspect ratios against the archetype's canonical ratios.
    ``symmetry_report`` — which axes are symmetric, and how exactly.

Manufacturability
    ``printability`` — minimum wall, overhangs and unsupported islands.
    ``moldability`` — draft and occlusion along the two mold pull directions.
    ``machinability`` — sharp internal corners and spindle access.
    ``stability`` — center of mass relative to the support footprint.
    ``structural`` — section area, bending inertia and slenderness.

Every check returns ``{"id", "ok", "value", "advice"}`` — never a bare number,
because the point is to tell the agent what to change.  ``ok=None`` means "not
applicable" (e.g. structural checks on an empty mesh), which is different from a
failure.
"""

from __future__ import annotations

import math
from functools import cached_property

import numpy as np

from . import mesh as M

__all__ = [
    "RULE_NAMES",
    "design_report",
    "silhouette_readability",
    "negative_space",
    "form_hierarchy",
    "proportion",
    "symmetry_report",
    "printability",
    "moldability",
    "machinability",
    "stability",
    "structural",
    "METHOD",
]

METHOD = "atta.design/v1"

RULE_NAMES = (
    "readability",
    "negative_space",
    "form_hierarchy",
    "proportion",
    "symmetry",
    "printability",
    "moldability",
    "machinability",
    "stability",
    "structural",
)


def _check(cid, ok, value, advice, *, detail=None):
    return {"id": cid, "ok": ok, "value": value, "advice": advice,
            "detail": detail or {}}


# ---------------------------------------------------------------- readability

def _silhouette_mask(mesh, axes, pixels):
    """Filled projected triangles on one shared pixel-centre coordinate frame.

    Unlike vertex splatting, polygon union does not depend on face subdivision.
    A supersampled mask supplies area coverage for the coarser grid.
    """
    from ._raster import expanded_indices

    v = np.asarray(mesh.verts, dtype=np.float64)
    if not len(v) or not len(mesh.faces):
        return None, None
    p = v[:, axes]
    lo, hi = p.min(axis=0), p.max(axis=0)
    extent = hi - lo
    span = float(extent.max())
    if span <= 0 or not np.isfinite(p).all():
        return None, None
    xy = (p - (lo + hi) * 0.5) / span * (pixels - 2) + (pixels - 1) * 0.5
    # Sort each triangle by y. At each covered row one intersection is on
    # the longest vertical span, the other on one of the two shorter spans.
    # Accumulate inclusive intervals so shared edges do not cancel.
    faces = mesh.faces
    ids = np.take_along_axis(faces, np.argsort(xy[faces, 1], axis=1), axis=1)
    (ax, ay), (bx, by), (cx, cy) = (xy[col].T for col in ids.T)
    start = np.ceil(ay).astype(int)
    counts = np.maximum(0, np.floor(cy).astype(int) + 1 - start)
    counts[cy == ay] = 0
    spans = np.zeros((pixels, pixels + 1), dtype=np.int32)
    for i, offset in expanded_indices(counts, 131072):
        row = start[i] + offset
        x1 = ax[i] + (cx[i] - ax[i]) * ((row - ay[i]) / (cy[i] - ay[i]))
        lower = (row < by[i]) | (by[i] == cy[i])
        x = np.where(lower, ax[i], cx[i])
        y = np.where(lower, ay[i], cy[i])
        x2 = x + (bx[i] - x) * ((row - y) / (by[i] - y))
        left = np.ceil(np.minimum(x1, x2) - 1e-10).astype(int)
        right = np.floor(np.maximum(x1, x2) + 1e-10).astype(int) + 1
        np.add.at(spans, (row, left), 1)
        np.add.at(spans, (row, right), -1)
    return np.cumsum(spans[:, :-1], axis=1, dtype=np.int32) > 0, extent / span


def silhouette_readability(mesh, *, res=64, small=32, threshold=0.90):
    """Sampling heuristic, not a claim that an object is recognizable.

    Compare a filled reference silhouette with its area-downsampled binary
    reconstruction in the SAME frame. Ignore displacement within half a coarse
    pixel (the quantization budget). Views thinner than two coarse pixels are
    explicitly unresolved, rather than evidence of poor modelling.
    """
    from scipy.ndimage import distance_transform_edt

    if not (isinstance(res, (int, np.integer)) and isinstance(small, (int, np.integer))
            and 4 <= small <= res <= 512):
        raise ValueError("readability requires 4 <= small <= res <= 512")
    if not math.isfinite(float(threshold)) or not 0 <= threshold <= 1:
        raise ValueError("readability threshold must be between 0 and 1")
    factor = max(4, int(math.ceil(res / small)))
    pixels = small * factor
    out = {}
    for view, axes in (("front", (0, 2)), ("top", (0, 1)), ("right", (1, 2))):
        b, aspect = _silhouette_mask(mesh, axes, pixels)
        if b is None:
            out[view] = {"iou": None, "status": "empty"}
            continue
        width = float(aspect.min() * small)
        if width < 2.0:
            out[view] = {"iou": None, "status": "unresolved",
                         "projected_short_axis_px": round(width, 4)}
            continue
        coverage = b.reshape(small, factor, small, factor).mean(axis=(1, 3))
        # Exact 50% ties retain a feature instead of deleting a centred rod.
        coarse = coverage >= 0.5
        reconstructed = np.repeat(np.repeat(coarse, factor, axis=0), factor, axis=1)
        union = int((b | reconstructed).sum())
        intersection = int((b & reconstructed).sum())
        tolerance = factor * 0.5
        lost = b & (distance_transform_edt(~reconstructed) > tolerance)
        gained = reconstructed & (distance_transform_edt(~b) > tolerance)
        residual = int(lost.sum() + gained.sum())
        out[view] = {
            "iou": round(1.0 - residual / max(1, union), 4),
            "raw_iou": round(intersection / max(1, union), 4),
            "status": "measured", "projected_short_axis_px": round(width, 4),
            "coverage_big": round(float(b.mean()), 4),
            "coverage_small": round(float(coarse.mean()), 4),
        }
    vals = [v["iou"] for v in out.values() if v.get("iou") is not None]
    score = round(float(np.mean(vals)), 4) if vals else None
    ok = None if score is None else bool(score >= threshold)
    worst = min((k for k, v in out.items() if v.get("iou") is not None),
                key=lambda k: out[k]["iou"], default=None)
    unresolved = [k for k, v in out.items() if v["status"] == "unresolved"]
    advice = ("resolved silhouettes survive sampling within the pixel uncertainty budget"
              if ok else "resolved silhouettes lose area beyond pixel uncertainty; inspect fine features")
    if ok is None:
        advice = "no view can support a readability judgement at this pixel size"
    if unresolved:
        advice += "; unresolved thin views: " + ", ".join(unresolved)
    return _check("readability", ok, {"score": score, "views": out, "worst_view": worst},
                  advice, detail={"threshold": threshold, "res": res, "small": small,
                                  "method": "shared_frame_area_sampling",
                                  "boundary_tolerance_px": 0.5, "heuristic": True,
                                  "recognition_test": False})


def _bitmap(view):
    if not view:
        return None
    rows = view.get("bitmap") or []
    if not rows:
        return None
    return np.array([[c == "1" for c in row] for row in rows], dtype=bool)


def negative_space(mesh, *, res=48):
    """How much of the bbox is empty, and are the gaps readable?

    A good form has *deliberate* negative space: gaps big enough to see.  Many
    tiny holes read as noise; no holes at all reads as a brick.
    """
    from . import probe

    sil = probe.silhouette(mesh, views=("front", "top"), res=res)
    out = {}
    for view in ("front", "top"):
        b = _bitmap(sil["views"].get(view))
        if b is None:
            continue
        empty = ~b
        # Connected empty regions that do not touch the border are "holes".
        try:
            from scipy import ndimage
            labels, n = ndimage.label(empty)
            border = set(labels[0, :]) | set(labels[-1, :]) \
                | set(labels[:, 0]) | set(labels[:, -1])
            border.discard(0)
            interior = [int((labels == k).sum()) for k in range(1, n + 1)
                        if k not in border]
        except Exception:  # noqa: BLE001 - a trait, not a gate
            interior = []
        total = float(b.size)
        out[view] = {
            "fill_ratio": round(float(b.mean()), 4),
            "interior_gaps": len(interior),
            "largest_gap_ratio": round(max(interior) / total, 4) if interior else 0.0,
        }
    fills = [v["fill_ratio"] for v in out.values()]
    mean_fill = round(float(np.mean(fills)), 4) if fills else None
    # A brick (fill > 0.92) has no negative space to read; a lace (fill < 0.15)
    # has no mass.  Both are advice, not failures.
    advice = []
    if mean_fill is not None:
        if mean_fill > 0.92:
            advice.append("the silhouette is nearly solid: add a cut-out or a "
                          "gap so the eye can separate the parts")
        elif mean_fill < 0.15:
            advice.append("the silhouette is very thin: add mass to the primary "
                          "form before adding detail")
        else:
            advice.append("fill ratio is in a readable range")
    return _check("negative_space", None,
                  {"mean_fill": mean_fill, "views": out},
                  "; ".join(advice) or "not measured")


def form_hierarchy(mesh, *, bins=12):
    """Connected coplanar patch areas, an advisory hard-surface proxy.

    A triangle is a discretization element, not a design feature. Merge only
    genuinely coplanar neighbours before looking at areas. Smooth regions do
    not have a mesh-independent feature partition; report that limitation and
    never turn this proxy into an aesthetic pass/fail or a demand for detail.
    """
    if not isinstance(bins, (int, np.integer)) or not 1 <= bins <= 128:
        raise ValueError("bins must be an integer between 1 and 128")
    m = M.weld(mesh)
    v, f = m.verts, m.faces
    if not len(f):
        return _check("form_hierarchy", None, {}, "empty mesh",
                      detail={"heuristic": True, "method": "coplanar_patch_area"})
    normals = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    lengths = np.linalg.norm(normals, axis=1)
    valid = lengths > max(float(lengths.max()) * 1e-14, 1e-30)
    normals = normals / np.where(lengths[:, None] > 0, lengths[:, None], 1.0)
    edges = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    face_ids = np.tile(np.arange(len(f)), 3)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges, face_ids = edges[order], face_ids[order]
    _, starts, counts = np.unique(edges, axis=0, return_index=True, return_counts=True)
    starts = starts[counts == 2]
    a, b = face_ids[starts], face_ids[starts + 1]
    coplanar = (np.einsum("ij,ij->i", normals[a], normals[b]) > 1.0 - 1e-10)
    coplanar &= valid[a] & valid[b]
    parent = np.arange(len(f))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in zip(a[coplanar], b[coplanar]):
        ri, rj = root(i), root(j)
        if ri != rj:
            parent[rj] = ri
    roots = np.array([root(i) for i in range(len(f))])
    patch_areas = np.bincount(roots, weights=lengths * 0.5)
    areas = patch_areas[patch_areas > 0]
    if not len(areas):
        return _check("form_hierarchy", None, {"tris": len(f)}, "zero-area mesh",
                      detail={"heuristic": True, "method": "coplanar_patch_area"})
    loga = np.log10(areas)
    span = float(np.ptp(loga))
    # Near-constant floating point areas must not produce zero-width bins.
    if span < 1e-8:
        hist = np.zeros(bins, dtype=np.int64)
        hist[bins // 2] = len(areas)
        modes = 1
    else:
        hist, _ = np.histogram(loga, bins=bins)
        above = hist > 0.25 * hist.max()
        modes = int(np.count_nonzero(above & ~np.r_[False, above[:-1]]))
    ratio = float(areas.max() / areas.min())
    largest = np.sort(areas)[-min(12, len(areas)):].sum() / areas.sum()
    status = "planar_proxy" if largest >= 0.5 else "curved_or_fragmented"
    return _check(
        "form_hierarchy", None,
        {"modes": modes, "area_ratio": round(ratio, 2), "tris": int(len(f)),
         "patches": int(len(areas)), "histogram": hist.tolist(), "status": status},
        ("coplanar patches span %d area mode(s); this is an advisory geometric "
         "proxy, not evidence of primary/secondary/tertiary design hierarchy" % modes)
        + ("; curved regions have no stable planar feature partition"
           if status == "curved_or_fragmented" else ""),
        detail={"heuristic": True, "method": "coplanar_patch_area",
                "aesthetic_gate": False, "coplanar_angle_tolerance_deg": 0.00081})


# ---------------------------------------------------------------- proportion

def proportion(mesh, *, target=None):
    """Aspect ratios vs a target, and the classic proportion systems.

    ``target`` may be a 3-vector of sizes (mm) or a conjure result's
    ``size_mm``.  Reports the golden-ratio and root-2 proximity of the two
    largest dimensions, which is the quickest check that a form is not
    accidentally awkward.
    """
    b = M.bbox(mesh)
    size = np.asarray(b["size"], dtype=np.float64) * 1000.0
    order = np.argsort(size)[::-1]
    s = size[order]
    longest = float(s[0]) if s[0] > 0 else 1e-9
    aspect = [round(float(v) / longest, 4) for v in size]
    out = {"size_mm": [round(float(v), 3) for v in size], "aspect": aspect}
    ok = None
    advice = []
    if s[1] > 0:
        r = float(s[0] / s[1])
        out["long_over_mid"] = round(r, 4)
        out["near_golden"] = bool(abs(r - 1.618) < 0.12)
        out["near_root2"] = bool(abs(r - 1.414) < 0.10)
        if r > 12.0:
            advice.append("the form is %.1f:1 long-to-wide: it will read as a "
                          "stick. Break it into segments or thicken the middle"
                          % r)
        elif 1.0 < r < 1.08:
            advice.append("the two largest dimensions are nearly equal (%.2f:1): "
                          "the form has no clear long axis" % r)
    if target is not None:
        t = np.asarray(target, dtype=np.float64).reshape(-1)
        if t.shape == (3,) and np.all(t > 0):
            delta = [round(float(a - b2), 3) for a, b2 in zip(size, t)]
            rel = [round(float((a - b2) / b2), 4) for a, b2 in zip(size, t)]
            out["target_mm"] = [round(float(v), 3) for v in t]
            out["delta_mm"] = delta
            out["relative_error"] = rel
            worst = max(abs(v) for v in rel)
            ok = bool(worst <= 0.15)
            advice.append(
                "largest axis error vs target is %.1f%%%s"
                % (worst * 100.0, "" if ok else
                   "; adjust the dominant dimension first, then the "
                   "cross-sections"))
    return _check("proportion", ok, out,
                  "; ".join(advice) or "aspect ratios are within a neutral range")


def symmetry_report(mesh):
    """Which axes are mirror-symmetric, and how exactly."""
    v = np.asarray(mesh.verts, dtype=np.float64)
    b = M.bbox(mesh)
    c = np.asarray(b["center"], dtype=np.float64)
    diag = max(float(b["diag"]), 1e-12)
    out = {}
    try:
        from scipy.spatial import cKDTree
        tree = cKDTree(v)
        for axis, name in enumerate(("x", "y", "z")):
            mirrored = v.copy()
            mirrored[:, axis] = 2.0 * c[axis] - v[:, axis]
            dist, _ = tree.query(mirrored, k=1)
            p95 = float(np.percentile(dist, 95)) / diag
            out[name] = {"symmetric": bool(p95 <= 0.01),
                         "p95_error_ratio": round(p95, 5)}
    except Exception:  # noqa: BLE001
        return _check("symmetry", None, {}, "symmetry needs scipy")
    axes = [k for k, v2 in out.items() if v2["symmetric"]]
    return _check("symmetry", None,
                  {"axes": axes, "detail": out},
                  ("symmetric about %s" % ", ".join(axes)) if axes
                  else "no mirror symmetry: fine for organic forms, unusual "
                       "for mechanical parts")


# ---------------------------------------------------------------- making

class _Surface:
    """Share geometry across the rules of one report, never across mesh edits."""

    def __init__(self, mesh):
        from .metrology import _face_normals

        self.mesh = mesh
        self.v = mesh.verts
        self.f = mesh.faces
        self.n, self.areas = _face_normals(self.v, self.f)
        valid = self.areas > 0.0
        if not valid.all():
            self.f = self.f[valid]
            self.n = self.n[valid]
            self.areas = self.areas[valid]
        self.area = float(self.areas.sum())
        # Unreferenced vertices cannot support a part or set its cut planes.
        used = np.zeros(len(self.v), dtype=bool)
        used[self.f] = True
        points = self.v[used]
        self.lo = points.min(axis=0) if len(points) else np.zeros(3)
        self.span = points.max(axis=0) - self.lo if len(points) else np.zeros(3)
        self.diag = float(np.linalg.norm(self.span))
        self.plate_z = self.lo[2] + max(1e-6, self.diag * 1e-4)

    def area_fraction(self, mask):
        return float(self.areas[mask].sum()) / self.area if self.area else 0.0

    @cached_property
    def plate(self):
        return (self.n[:, 2] < -0.95) & (self.v[self.f, 2].max(axis=1) <= self.plate_z)

    @cached_property
    def centers(self):
        a, b, c = (self.v[col] for col in self.f.T)
        return a + ((b - a) + (c - a)) / 3.0

    @cached_property
    def tree(self):
        from .bvh import get_bvh
        return get_bvh(self.mesh)

    def blocked(self, ids, direction):
        """Test outward-offset face centers, including grazing side-mill paths."""
        if not len(ids):
            return np.zeros(0, dtype=bool)
        eps = max(1e-6, self.diag * 2e-5)
        origins = self.centers[ids] + eps * (self.n[ids] + 0.5 * direction)
        rays = np.broadcast_to(direction, origins.shape)
        return np.isfinite(self.tree.raycast_first(origins, rays, t_min=1e-9))

    @cached_property
    def bends(self):
        """Return normal cosines and signed plane distances on interior edges."""
        from .metrology import _edge_table

        edges, counts, order, starts, owners = _edge_table(self.v, self.f)
        two = counts == 2
        u, v = edges[two].T
        pos = starts[two]
        a, b = owners[order[pos]], owners[order[pos + 1]]
        # The second half-edge must run back from v to u.
        paired = self.f[b, order[pos + 1] // len(self.f)] == v
        tol = max(1e-12, self.diag * 1e-10)
        keep = paired & (np.linalg.norm(self.v[v] - self.v[u], axis=1) > tol)
        a, b = a[keep], b[keep]
        cosine = np.einsum("ij,ij->i", self.n[a], self.n[b])
        # A neighbour above the outward face plane makes a re-entrant corner.
        side = np.einsum("ij,ij->i", self.centers[b] - self.centers[a], self.n[a])
        return cosine, side

    def sharp_edges(self, degrees):
        cosine, side = self.bends
        sharp = cosine < math.cos(math.radians(degrees)) - 1e-12
        return (int(np.count_nonzero(sharp & (side > 0))),
                int(np.count_nonzero(sharp & (side < 0))), len(cosine))


def _surface(mesh):
    return mesh if isinstance(mesh, _Surface) else _Surface(mesh)


def _unsupported_islands(surface):
    """Connected one-ring minima with a non-negligible downward surface."""
    z, f = surface.v[:, 2], surface.f
    local = z > surface.plate_z
    # Each triangle contributes both other vertices to each vertex's ring.
    heights = z[f]
    local[f[heights > heights.min(axis=1, keepdims=True) + 1e-9]] = False
    incident = local[f].any(axis=1)
    if not incident.any():
        return 0

    # Merge only adjacent minima. A supported root at the same height must
    # not join separate cantilever tips into one component.
    faces = f[incident]
    u, v = faces.ravel(), faces[:, [1, 2, 0]].ravel()
    both = local[u] & local[v]
    u, v = u[both], v[both]
    parent = np.arange(len(z))
    while len(u):
        a, b = parent[u], parent[v]
        if np.array_equal(a, b):
            break
        np.minimum.at(parent, np.maximum(a, b), np.minimum(a, b))
        parent = parent[parent]

    # All minima on one triangle are connected. Count its area once, even
    # at a single pointed minimum. Flat upward cap interiors have no underside.
    seed = faces[np.arange(len(faces)), local[faces].argmax(axis=1)]
    weights = surface.areas[incident] * (surface.n[incident, 2] < 0.0)
    areas = np.bincount(parent[seed], weights=weights)
    return int(np.count_nonzero(areas >= 1e-10))


def printability(mesh, *, min_wall_mm=0.8, max_overhang_deg=45.0):
    """Check sampled walls, unsupported minima and overhangs above the bed."""
    from . import metrology

    surface = _surface(mesh)
    min_wall_mm = float(min_wall_mm)
    wall = metrology.wall_thickness(surface.mesh, max_samples=400) if surface.area else {}
    got_wall = wall.get("min_mm")
    nz = surface.n[:, 2]
    limit = abs(math.cos(math.radians(float(max_overhang_deg))))
    overhang = (nz < -limit) & ~surface.plate
    overhang_area = float(surface.areas[overhang].sum())
    frac = overhang_area / surface.area if surface.area else 0.0
    # A downward horizontal face is at zero degrees from -Z.
    min_cos = float((-nz[overhang]).min(initial=1.0))
    angle = math.degrees(math.acos(min_cos))
    islands = _unsupported_islands(surface) if surface.area else 0
    wall_ok = got_wall is None or got_wall >= min_wall_mm
    ok = bool(wall_ok and not islands and frac <= 0.25) if surface.area else None
    advice = []
    if not surface.area:
        advice.append("No printable surface to evaluate.")
    elif got_wall is None:
        advice.append("No measurable wall for the thickness check.")
    else:
        advice.append("Minimum wall %.2f mm %s the %.2f mm print limit."
                      % (got_wall, "meets" if wall_ok else "is below", min_wall_mm))
    if islands:
        label = "island" if islands == 1 else "islands"
        advice.append("Support %d floating %s or reorient the part." % (islands, label))
    if frac > 0.25:
        advice.append("Overhangs cover %.1f%% of the surface. Add chamfers or reorient the part."
                      % (frac * 100.0))
    return _check(
        "printability", ok,
        {"min_wall_mm": got_wall, "overhang_fraction": metrology._display(frac, 4),
         "build_plate_area_mm2": metrology._display(surface.areas[surface.plate].sum() * 1e6, 6),
         "overhang_area_mm2": metrology._display(overhang_area * 1e6, 6),
         "unsupported_islands": islands, "max_overhang_angle_deg": round(angle, 4),
         "limits": {"min_wall_mm": min_wall_mm,
                    "max_overhang_deg": float(max_overhang_deg)}},
        " ".join(advice))


def moldability(mesh, *, min_draft_deg=1.0, pull_axis=(0.0, 0.0, 1.0)):
    """Check two-part mold draft and visibility toward each face's pull side."""
    from .metrology import _display

    d = np.asarray(pull_axis, dtype=np.float64)
    if d.shape != (3,) or not np.isfinite(d).all() or not np.any(d):
        raise ValueError("pull_axis must be a finite nonzero 3-vector")
    # Scale first so even very large or small finite directions normalize.
    d = d / np.max(np.abs(d))
    d /= np.linalg.norm(d)
    surface = _surface(mesh)
    need = float(min_draft_deg)
    sin_need = math.sin(math.radians(need))
    nd = surface.n @ d
    vertical = np.abs(nd) < sin_need
    blocked = np.zeros(len(nd), dtype=bool)
    for sign in (1, -1):
        ids = np.flatnonzero(sign * nd >= sin_need)
        blocked[ids] |= surface.blocked(ids, sign * d)

    draft_frac = surface.area_fraction(vertical)
    undercut_frac = surface.area_fraction(blocked)
    ok = bool(draft_frac <= 0.05 and undercut_frac <= 0.01) if surface.area else None
    advice = []
    if not surface.area:
        advice.append("No mold surface to evaluate.")
    if draft_frac > 0.05:
        advice.append("Add at least %.1f degrees of draft to the %.1f%% of the surface "
                      "that would drag during release." % (need, draft_frac * 100.0))
    if undercut_frac > 0.01:
        advice.append("Undercuts block %.1f%% of the surface. Change the pull axis, "
                      "remove the obstruction or use a side action." % (undercut_frac * 100.0))
    return _check(
        "moldability", ok,
        {"vertical_area_fraction": _display(draft_frac, 4), "min_draft_deg": need,
         "undercut_area_fraction": _display(undercut_frac, 4),
         "undercut_faces": int(blocked.sum()), "pull_axis": d.tolist()},
        " ".join(advice) or "Draft and undercut areas are within the two-part mold limits.")


def machinability(mesh, *, tool_radius_mm=3.0, axes_mode="3axis"):
    """Check re-entrant corners and spindle lines of sight at face centers."""
    from .metrology import _display

    if axes_mode not in ("3axis", "3+2", "6axis"):
        raise ValueError("axes_mode must be '3axis', '3+2' or '6axis'")
    surface = _surface(mesh)
    sharp, convex, total = surface.sharp_edges(30) if surface.area else (0, 0, 0)
    frac = sharp / total if total else 0.0
    if axes_mode == "3axis":
        # A vertical wall can be side-milled if its offset ray clears the roof.
        inaccessible = (surface.n[:, 2] < -0.05) & ~surface.plate
        ids = np.flatnonzero(~(inaccessible | surface.plate))
        inaccessible[ids] = surface.blocked(ids, np.array([0., 0., 1.]))
    else:
        inaccessible = np.ones(len(surface.f), dtype=bool)
        for direction in np.vstack((np.eye(3), -np.eye(3))):
            ids = np.flatnonzero(inaccessible & (surface.n @ direction > 0.01))
            inaccessible[ids] = surface.blocked(ids, direction)
            if not inaccessible.any():
                break
    blocked_frac = surface.area_fraction(inaccessible)
    ok = bool(frac <= 0.15 and blocked_frac <= 0.02) if surface.area else None
    advice = []
    if not surface.area:
        advice.append("No machining surface to evaluate.")
    if frac > 0.15:
        advice.append("Fillet the %d sharp internal edges to fit a cutter of radius %.2f mm."
                      % (sharp, float(tool_radius_mm)))
    if blocked_frac > 0.02:
        advice.append("The spindle cannot reach %.1f%% of the surface in %s mode. "
                      "Change the setup or open the obstructed features."
                      % (blocked_frac * 100.0, axes_mode))
    return _check(
        "machinability", ok,
        {"sharp_edge_fraction": round(frac, 4), "sharp_edges": sharp,
         "total_edges": total, "tool_radius_mm": float(tool_radius_mm),
         "concave_sharp_edges": sharp, "concave_sharp_fraction": round(frac, 4),
         "convex_sharp_edges": convex, "inaccessible_area_fraction": _display(blocked_frac, 4),
         "axes_mode": axes_mode},
        " ".join(advice) or "Internal corners and spindle access are within the machining limits.")


# ---------------------------------------------------------------- structural

def _section_moments(z, uv, faces, cut):
    """Integrate oriented segments from triangles straddling a half-open cut."""
    if len(faces) < 3:
        return None
    below = z[faces] < cut
    nxt = below[:, [1, 2, 0]]
    # Winding gives exactly one falling and one rising edge per triangle.
    # Interpolate both from low to high for identical shared endpoints.
    down = (~below & nxt).argmax(axis=1)
    up = (below & ~nxt).argmax(axis=1)
    rows = np.arange(len(faces))[:, None]
    lo = faces[rows, np.column_stack(((down + 1) % 3, up))]
    hi = faces[rows, np.column_stack((down, (up + 1) % 3))]
    # Every starting edge must also end a segment. This tests closure for
    # all loops at once, including holes and connectors at on-plane vertices.
    keys = lo * len(z) + hi
    if not np.array_equal(np.sort(keys[:, 0]), np.sort(keys[:, 1])):
        return None
    t = (cut - z[lo]) / (z[hi] - z[lo])
    points = uv[lo] + t[:, :, None] * (uv[hi] - uv[lo])
    u0, v0 = points[:, 0].T
    u1, v1 = points[:, 1].T
    cross = u0 * v1 - u1 * v0
    twice_area = float(cross.sum())
    area = abs(twice_area) / 2.0
    if area <= 1e-12:
        return None
    uc = float(((u0 + u1) * cross).sum()) / (3.0 * twice_area)
    vc = float(((v0 + v1) * cross).sum()) / (3.0 * twice_area)

    # Integrate about the centroid directly. Keep opposite signs on inner
    # contours so voids subtract both area and inertia from the section.
    u0, u1 = u0 - uc, u1 - uc
    v0, v1 = v0 - vc, v1 - vc
    cross = (u0 * v1 - u1 * v0) * math.copysign(1.0, twice_area)
    iuu = float(((v0**2 + v0 * v1 + v1**2) * cross).sum()) / 12.0
    ivv = float(((u0**2 + u0 * u1 + u1**2) * cross).sum()) / 12.0
    iuv = float(((2 * u0 * v0 + u0 * v1 + u1 * v0 + 2 * u1 * v1) * cross).sum()) / 24.0
    polar = iuu + ivv
    # Equivalent to half the trace minus the Mohr circle radius, without
    # subtracting two large, nearly equal values for thin rectangles.
    inertia = min(iuu, ivv)
    if iuv:
        delta = abs(iuu - ivv) * 0.5
        inertia -= iuv * iuv / (delta + math.hypot(delta, iuv))
    if inertia <= 0.0:
        return None
    return area, inertia, uc, vc, iuu, ivv, polar


def structural(mesh, *, slices=24, slenderness_limit=15.0):
    """Screen the longest bounding-box axis for necks and Euler slenderness.

    The section integrals are exact for the cut polygons. The minimum over
    sampled planes is a geometric screen and assumes no loads or material.
    """
    from .metrology import _display

    if not isinstance(slices, (int, np.integer)) or slices < 1:
        raise ValueError("slices must be a positive integer")
    limit = float(slenderness_limit)
    if not math.isfinite(limit) or limit < 0.0:
        raise ValueError("slenderness_limit must be finite and >= 0")
    surface = _surface(mesh)
    if not surface.area or surface.span.min() <= 1e-12:
        return _check("structural", None, {}, "A solid with measurable thickness is required.")
    axis = int(surface.span.argmax())
    name = "xyz"[axis]
    length = float(surface.span[axis])
    # Work in a local frame to preserve precision on translated assemblies.
    axes = [(axis + 1) % 3, (axis + 2) % 3]
    origin = surface.lo[axes] + 0.5 * surface.span[axes]
    uv = surface.v[:, axes] - origin
    z = surface.v[:, axis] - surface.lo[axis]
    heights = z[surface.f]
    low, high = heights.min(axis=1), heights.max(axis=1)
    cuts = np.linspace(0.06, 0.94, slices) if slices > 1 else np.array([0.5])
    sections = []
    for cut in cuts * length:
        faces = surface.f[(low < cut) & (high >= cut)]
        moments = _section_moments(z, uv, faces, cut)
        if moments is not None:
            sections.append((cut, *moments))
    if not sections:
        return _check("structural", None, {},
                      "No closed sections with measurable area and inertia.")

    positions, area, inertia, uc, vc, iuu, ivv, polar = np.asarray(sections).T
    min_a, median_a = float(area.min()), float(np.median(area))
    min_i, median_i = float(inertia.min()), float(np.median(inertia))
    area_ratio, inertia_ratio = min_a / median_a, min_i / median_i
    slenderness = length / math.sqrt(min_i / min_a)
    # Prefer the least bending inertia among equally narrow sections. Pick a
    # real sample near the middle of a flat neck, never a gap between cuts.
    narrow = np.flatnonzero(np.isclose(area, min_a, rtol=1e-10, atol=0.0))
    weakest = narrow[np.isclose(inertia[narrow], inertia[narrow].min(), rtol=1e-10, atol=0.0)]
    k = weakest[len(weakest) // 2]
    position = float((surface.lo[axis] + positions[k]) * 1e3)
    risers, _, _ = surface.sharp_edges(45)
    ok = bool(area_ratio >= 0.25 and slenderness <= limit)
    advice = []
    if not ok:
        advice.append("Weakest section at %s = %.3f mm." % (name, position))
    if area_ratio < 0.25:
        advice.append("Widen the neck or add ribs there to restore section area.")
    if slenderness > limit:
        advice.append("Slenderness %.2f exceeds %.2f. Increase the minor dimension "
                      "or shorten the unsupported span." % (slenderness, limit))
    return _check(
        "structural", ok,
        {"min_area_mm2": _display(min_a * 1e6, 6), "median_area_mm2": _display(median_a * 1e6, 6),
         "area_bottleneck_ratio": _display(area_ratio, 8),
         "min_inertia_mm4": _display(min_i * 1e12, 6),
         "median_inertia_mm4": _display(median_i * 1e12, 6),
         "inertia_bottleneck_ratio": _display(inertia_ratio, 8),
         "weakest_section_pos_mm": _display(position, 6), "dominant_axis": name,
         "slenderness_ratio": _display(slenderness, 6), "concave_stress_riser_edges": risers},
        " ".join(advice) or "Section area and slenderness are within the screening limits.",
        detail={"slices": int(slices), "valid_slices": len(sections), "slenderness_limit": limit,
                "weakest_section": {
                    "uv_axes": ["xyz"[i] for i in axes],
                    "centroid_uv_mm": np.round((origin + [uc[k], vc[k]]) * 1e3, 6).tolist(),
                    "I_uu_mm4": _display(iuu[k] * 1e12, 6), "I_vv_mm4": _display(ivv[k] * 1e12, 6),
                    "I_min_mm4": _display(inertia[k] * 1e12, 6),
                    "J_mm4": _display(polar[k] * 1e12, 6)}})


# ---------------------------------------------------------------- stability

def _support_margin(points, com):
    """Return signed distance, hull area and vertex count in the XY plane."""
    from scipy.spatial import ConvexHull, QhullError

    # Work near the origin even for parts far from the assembly origin.
    xy = points - points[0]
    pt = com - points[0]
    try:
        hull = ConvexHull(xy)
    except QhullError:
        # A point or a line still has a meaningful distance to the support.
        axis = np.ptp(xy, axis=0).argmax()
        ends = xy[:, axis]
        ring = xy[[ends.argmin(), ends.argmax()]]
        if np.array_equal(ring[0], ring[1]):
            return -float(np.linalg.norm(pt - ring[0])), 0., 1
        area = 0.
    else:
        ring = xy[hull.vertices]  # CCW in two dimensions
        area = float(hull.volume)

    edge = np.roll(ring, -1, axis=0) - ring
    delta = pt - ring
    side = edge[:, 0] * delta[:, 1] - edge[:, 1] * delta[:, 0]
    # Outside a corner the closest point can be an endpoint of two edges.
    # Distances to the infinite supporting lines would underestimate it.
    t = np.einsum("ij,ij->i", delta, edge) / np.einsum("ij,ij->i", edge, edge)
    nearest = delta - np.clip(t, 0., 1.)[:, None] * edge
    distance = math.sqrt(np.einsum("ij,ij->i", nearest, nearest).min())
    inside = area > 1e-6 and np.all(side >= 0.)
    return distance if inside else -distance, area, len(ring)


def stability(mesh, *, margin_mm: float = 1.0):
    """Static resting stability: CoM XY projection vs bottom support convex hull.

    Computes the volumetric center of mass (assuming uniform density) and
    projects it onto XY, then measures its signed distance to the 2D convex
    hull of the mesh's bottom contact footprint (``z <= z_min + tol``).
    Positive clearance means inside the support hull; negative means outside.
    """
    margin = float(margin_mm)
    if not math.isfinite(margin) or margin < 0.0:
        raise ValueError("margin_mm must be finite and >= 0")
    v = np.asarray(mesh.verts, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    if len(v) == 0 or len(f) == 0:
        return _check("stability", None, {}, "empty mesh",
                      detail={"method": "com_xy_vs_z_min_convex_hull",
                              "margin_mm": margin})
    volume, com = M._signed_volume_and_centroid(mesh)
    if abs(volume) <= 1e-18:
        return _check("stability", None, {}, "zero-volume mesh; center of mass undefined",
                      detail={"method": "com_xy_vs_z_min_convex_hull",
                              "margin_mm": margin})

    com_mm = com * 1000.
    com_xy = com_mm[:2]
    z = v[:, 2] * 1000.
    # Only face-referenced ground contacts support the body. Use a rounding
    # tolerance in mm so elevated overhangs never widen a tall part's base.
    used = np.zeros(len(v), dtype=bool)
    used[f] = True
    z_min = float(z[used].min())
    tol = max(1e-6, 32 * np.finfo(float).eps * abs(z_min))
    bottom_xy = v[used & (z <= z_min + tol), :2] * 1000.
    clearance, hull_area, vertices = _support_margin(bottom_xy, com_xy)
    degenerate = vertices < 3 or hull_area <= 1e-6

    ok = False if degenerate else bool(clearance >= margin)
    if degenerate:
        advice = ("bottom contact footprint has zero support area: flatten or "
                  "widen the base so the part can rest stably")
    elif ok:
        advice = ("center of mass XY projection lies %.2f mm inside the support "
                  "convex hull (margin %.2f mm)" % (clearance, margin))
    elif clearance < 0.0:
        advice = ("center of mass XY projection falls %.2f mm outside the "
                  "support footprint: widen the base or shift overhanging mass "
                  "back over the support" % abs(clearance))
    else:
        advice = ("center of mass XY projection is only %.2f mm inside the "
                  "support footprint (< %.2f mm margin): widen the base or "
                  "center the mass" % (clearance, margin))

    return _check(
        "stability", ok,
        {
            "com_xy_mm": [round(float(com_xy[0]), 4), round(float(com_xy[1]), 4)],
            "clearance_to_hull_mm": round(float(clearance), 4),
            "margin_mm": margin,
            "support_points": int(len(bottom_xy)),
            "hull_vertices": vertices,
            "z_min_mm": round(z_min, 4),
        },
        advice,
        detail={
            "method": "com_xy_vs_z_min_convex_hull",
            "margin_mm": margin,
            "z_tol_mm": round(tol, 6),
            "hull_area_mm2": round(hull_area, 4),
            "com_mm": [round(float(x), 4) for x in com_mm],
            "degenerate_footprint": bool(degenerate),
        },
    )


# ---------------------------------------------------------------- report

def design_report(mesh, *, target_size_mm=None, rules=None,
                  min_wall_mm=0.8, max_overhang_deg=45.0,
                  min_draft_deg=1.0, tool_radius_mm=3.0,
                  readability_threshold=0.90,
                  margin_mm: float = 1.0, slenderness_limit: float = 15.0,
                  pull_axis=(0.0, 0.0, 1.0), axes_mode="3axis") -> dict:
    """Run the design rules and return one report.

    ``rules`` selects a subset by id; the default runs all of them.  Every
    entry is ``{"id", "ok", "value", "advice"}``; ``ok=None`` means the rule
    did not apply, which is not a failure.

    This is **not** a verdict.  ``verify`` decides whether the solid is valid;
    this report tells the agent whether the form reads and whether it can be
    made.  A model can pass ``verify`` and still fail here, and that is the
    point.
    """
    wanted = set(rules) if rules else None

    def want(cid):
        return wanted is None or cid in wanted

    checks = []
    if want("readability"):
        checks.append(silhouette_readability(
            mesh, threshold=readability_threshold))
    if want("negative_space"):
        checks.append(negative_space(mesh))
    if want("form_hierarchy"):
        checks.append(form_hierarchy(mesh))
    if want("proportion"):
        checks.append(proportion(mesh, target=target_size_mm))
    if want("symmetry"):
        checks.append(symmetry_report(mesh))
    surface_rules = {"printability", "moldability", "machinability", "structural"}
    surface = _Surface(mesh) if wanted is None or wanted & surface_rules else None
    if want("printability"):
        checks.append(printability(surface, min_wall_mm=min_wall_mm,
                                   max_overhang_deg=max_overhang_deg))
    if want("moldability"):
        checks.append(moldability(surface, min_draft_deg=min_draft_deg, pull_axis=pull_axis))
    if want("machinability"):
        checks.append(machinability(surface, tool_radius_mm=tool_radius_mm, axes_mode=axes_mode))
    if want("stability"):
        checks.append(stability(mesh, margin_mm=margin_mm))
    if want("structural"):
        checks.append(structural(surface, slenderness_limit=slenderness_limit))

    failed = [c for c in checks if c["ok"] is False]
    passed = [c for c in checks if c["ok"] is True]
    na = [c for c in checks if c["ok"] is None]
    return {
        "schema": "atta.design/v1",
        "checks": checks,
        "summary": {
            "passed": len(passed),
            "failed": len(failed),
            "not_applicable": len(na),
            "failed_ids": [c["id"] for c in failed],
        },
        "advice": [c["advice"] for c in failed],
        "units": "mm",
        "exact": False,
        "method": METHOD,
    }
