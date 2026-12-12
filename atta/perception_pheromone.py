# -*- coding: utf-8 -*-
"""Pheromone Topological Skeleton & Surface Geodesic Diffusion (pure NumPy/SciPy).

Compresses a 3D mesh into an LLM-native topological road-map without Blender:

1. **Volumetric Medial / Reeb Skeleton** (``extract_pheromone_skeleton``):
   Voxelizes the mesh via exact Z-ray A-buffer parity, computes 3D Euclidean
   Distance Transform (local inscribed radius ``r_mm``), tracks slice-to-slice
   connected-component evolution into a pruned Reeb graph, and extracts:
   * Critical nodes (endpoints, junctions/splits/merges, hollow-transition nodes)
   * Edges (branches with arc length, inscribed radius min/mean/max, hollow flag)
   * Explicit topological cycles (handles, arches, through-hole bridges)
   * Structural bottlenecks (narrowest necks/walls with exact 3D mm coordinates)
2. **Surface Geodesic Pheromone Diffusion** (``geodesic_diffusion``):
   Runs sparse surface-graph Dijkstra sweeps to estimate surface-crawling
   geodesic diameter, tortuosity ratio (``geodesic / euclidean``), connected
   shell count, and thin-wall/fold hotspots (points close in 3D space but far
   apart along the surface).
"""

from __future__ import annotations

import math
import time
from collections import deque

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

from . import mesh as M
from . import perception_xray as pxray

METHOD = "atta.perceive.pheromone/v1"


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000.0, 1)


# -------------------------------------------- 1. Fast Exact A-Buffer Voxelizer

def voxelize_mesh(mesh: M.Mesh, *, max_dim: int = 36) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact watertight voxelization using vectorized +Z orthographic A-buffer.

    Returns ``(occ[nx, ny, nz], origin_m[3], voxel_size_m)``.
    """
    verts, faces, fn = pxray._prepare_mesh_arrays(mesh)
    if len(verts) == 0 or len(faces) == 0:
        return np.zeros((1, 1, 1), dtype=bool), np.zeros(3, dtype=np.float64), 1e-3

    lo = verts.min(axis=0)
    hi = verts.max(axis=0)
    span = np.maximum(hi - lo, 1e-6)
    max_span = float(span.max())
    max_dim = max(12, min(64, int(max_dim)))
    voxel = max_span / float(max_dim)

    dims = np.maximum(np.ceil(span / voxel).astype(int), 2)
    nx, ny, nz = int(dims[0]), int(dims[1]), int(dims[2])
    origin = lo.copy()

    # Cast +Z rays across (nx, ny) grid: u=+X, v=+Y, d=+Z
    u_ax = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    v_ax = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    d_ax = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    u_lo, u_hi = float(origin[0]), float(origin[0] + nx * voxel)
    v_lo, v_hi = float(origin[1]), float(origin[1] + ny * voxel)

    # Note: _rasterize_abuffer maps row 0 -> v_hi, col 0 -> u_lo
    ap, aw, _, ands = pxray._rasterize_abuffer(
        verts, faces, fn, u_ax, v_ax, d_ax, u_lo, u_hi, v_lo, v_hi, nx, ny
    )

    p, a, b = pxray._intervals(ap, aw, ands)
    # Rasterize half-open spans with a difference array. Two disjoint
    # intervals may cover the same coarse voxel, so accumulate counts.
    k0 = np.clip(np.floor((a - origin[2]) / voxel).astype(int), 0, nz)
    k1 = np.clip(np.ceil((b - origin[2]) / voxel).astype(int), 0, nz)
    col = ((p % nx) * ny + ny - 1 - p // nx) * (nz + 1)
    size = nx * ny * (nz + 1)
    delta = (np.bincount(col + k0, minlength=size)
             - np.bincount(col + k1, minlength=size))
    occ = delta.reshape(nx, ny, nz + 1)[:, :, :-1].cumsum(axis=2) > 0

    return occ, origin, voxel


# ------------------------------------ 2. Reeb + Medial EDT Topological Skeleton

def _slice_holes(labels: np.ndarray, count: int) -> np.ndarray:
    """Holes per 8-connected component, ignoring one-pixel voids.

    Each 2x2 window belongs to at most one foreground component. The
    quarter-Euler weights are +1 for a single occupied corner, -1 for
    three, and -2 for a diagonal pair (4-connected background).
    """
    x = np.pad(labels, 1)
    a, b, c, d = x[:-1, :-1], x[:-1, 1:], x[1:, :-1], x[1:, 1:]
    ids = np.maximum(np.maximum(a, b), np.maximum(c, d))
    code = (a > 0) + 2 * (b > 0) + 4 * (c > 0) + 8 * (d > 0)
    lut = np.array([0, 1, 1, 0, 1, 0, -2, -1, 1, -2, 0, -1, 0, -1, -1, 0])
    chi = np.bincount(ids.ravel(), lut[code.ravel()], minlength=count + 1) / 4
    up = x[:-2, 1:-1]
    single = ((labels == 0) & (up != 0) & (up == x[2:, 1:-1])
              & (up == x[1:-1, :-2]) & (up == x[1:-1, 2:]))
    return 1 - chi.astype(int) - np.bincount(up[single], minlength=count + 1)


def _count_slice_holes(mask_2d: np.ndarray) -> int:
    """Count enclosed four-connected voids larger than one pixel."""
    labels, n = ndimage.label(mask_2d, structure=np.ones((3, 3)))
    return int(_slice_holes(labels, n)[1:].sum())


def _extract_reeb_axis(
    occ: np.ndarray,
    edt_mm: np.ndarray,
    origin: np.ndarray,
    voxel: float,
    axis_name: str,
) -> dict:
    """Extract a pruned Reeb graph by slicing ``occ`` along ``axis_name`` ('x'|'y'|'z')."""
    perm_map = {"x": (1, 2, 0), "y": (0, 2, 1), "z": (0, 1, 2)}
    perm = perm_map[axis_name]
    u_ax, v_ax, s_ax = perm

    occ_p = np.transpose(occ, perm)
    edt_p = np.transpose(edt_mm, perm)
    nu, nv, ns = occ_p.shape
    voxel_mm = voxel * 1000.0

    slice_nodes: list[dict] = []
    slice_labels: list[np.ndarray] = []
    struct2d = np.ones((3, 3), dtype=int)
    for is_ in range(ns):
        sl = occ_p[:, :, is_]
        lbl, n_cc = ndimage.label(sl, structure=struct2d)
        offset = len(slice_nodes)
        slice_labels.append(np.where(sl, lbl + offset - 1, -1))
        if not n_cc:
            continue
        us, vs = np.nonzero(sl)
        ids = lbl[us, vs]
        counts = np.bincount(ids)[1:]
        pos = np.empty((n_cc, 3))
        pos[:, u_ax] = origin[u_ax] + (np.bincount(ids, us)[1:] / counts + 0.5) * voxel
        pos[:, v_ax] = origin[v_ax] + (np.bincount(ids, vs)[1:] / counts + 0.5) * voxel
        pos[:, s_ax] = origin[s_ax] + (is_ + 0.5) * voxel
        radii = np.zeros(n_cc + 1)
        np.maximum.at(radii, ids, edt_p[us, vs, is_])
        areas = counts * voxel_mm**2
        holes = _slice_holes(lbl, n_cc)[1:]
        for j, xyz in enumerate(np.round(pos * 1000, 2).tolist()):
            slice_nodes.append({
                "id": offset + j, "iz": is_, "pos_mm": xyz,
                "inscribed_r_mm": round(float(radii[j + 1]), 2),
                "equiv_r_mm": round(math.sqrt(areas[j] / math.pi), 2),
                "area_mm2": round(float(areas[j]), 1),
                "hollow": bool(holes[j]), "holes": int(holes[j]),
                "voxels": int(counts[j]),
            })

    adj: dict[int, set[int]] = {n["id"]: set() for n in slice_nodes}
    for l0, l1 in zip(slice_labels, slice_labels[1:]):
        both = (l0 >= 0) & (l1 >= 0)
        if both.any():
            pairs = l0[both].astype(np.int64) * len(adj) + l1[both]
            for key in np.unique(pairs).tolist():
                u, v = divmod(key, len(adj))
                adj[u].add(v)
                adj[v].add(u)

    # Follow each leaf at most two slices, stopping at the first junction.
    leaves = deque((u,) for u, nbrs in adj.items() if len(nbrs) == 1)
    threshold = max(6, nu * nv // 40)
    while leaves:
        chain = leaves.popleft()
        tail = chain[-1]
        if tail not in adj:
            continue
        ahead = adj[tail].difference(chain)
        if len(ahead) != 1:
            continue
        cur = ahead.pop()
        if len(adj[cur]) == 2 and len(chain) < 2:
            leaves.append((*chain, cur))
        elif len(adj[cur]) >= 3 and sum(slice_nodes[k]["voxels"] for k in chain) < threshold:
            adj[cur].remove(tail)
            for k in chain:
                del adj[k]

    active_ids = list(adj)
    clean_adj = {u: list(nbrs) for u, nbrs in adj.items()}

    critical: set[int] = set()
    for u in active_ids:
        deg = len(clean_adj[u])
        if deg != 2:
            critical.add(u)
        else:
            a, b = clean_adj[u]
            if slice_nodes[u]["hollow"] != slice_nodes[a]["hollow"] or slice_nodes[u]["hollow"] != slice_nodes[b]["hollow"]:
                if slice_nodes[a]["iz"] < slice_nodes[u]["iz"] < slice_nodes[b]["iz"] or slice_nodes[b]["iz"] < slice_nodes[u]["iz"] < slice_nodes[a]["iz"]:
                    if slice_nodes[u]["hollow"] != slice_nodes[min(a, b, key=lambda k: slice_nodes[k]["iz"])]["hollow"]:
                        critical.add(u)

    visited_cc: set[int] = set()
    for u in active_ids:
        if u in visited_cc:
            continue
        comp = []
        q = deque([u])
        visited_cc.add(u)
        while q:
            cur = q.popleft()
            comp.append(cur)
            for nb in clean_adj[cur]:
                if nb not in visited_cc:
                    visited_cc.add(nb)
                    q.append(nb)
        if not any(x in critical for x in comp):
            lo_n = min(comp, key=lambda k: slice_nodes[k]["iz"])
            hi_n = max(comp, key=lambda k: slice_nodes[k]["iz"])
            critical.add(lo_n)
            critical.add(hi_n)

    macro_id_map = {orig_id: f"N{i}" for i, orig_id in enumerate(sorted(critical, key=lambda k: slice_nodes[k]["iz"]))}
    macro_nodes = []
    node_pos_map: dict[str, list[float]] = {}
    for orig_id, mid in macro_id_map.items():
        sn = slice_nodes[orig_id]
        deg = len(clean_adj[orig_id])
        if deg == 0:
            kind = "isolated"
        elif deg == 1:
            kind = "endpoint"
        elif deg == 2:
            kind = "hollow_transition"
        else:
            kind = "junction"
        node_pos_map[mid] = sn["pos_mm"]
        macro_nodes.append({
            "id": mid,
            "kind": kind,
            "degree": deg,
            "pos_mm": sn["pos_mm"],
            "inscribed_r_mm": sn["inscribed_r_mm"],
            "hollow": sn["hollow"],
            "holes": sn["holes"],
        })

    visited_half_edges: set[tuple[int, int]] = set()
    macro_edges = []
    edge_centers: list[np.ndarray] = []
    edge_counter = 0

    for u in sorted(critical):
        for nxt in clean_adj[u]:
            if (u, nxt) in visited_half_edges:
                continue
            path = [u, nxt]
            prev, cur = u, nxt
            while cur not in critical:
                nbs = [x for x in clean_adj[cur] if x != prev]
                if not nbs:
                    break
                prev, cur = cur, nbs[0]
                path.append(cur)
            visited_half_edges.add((path[0], path[1]))
            visited_half_edges.add((path[-1], path[-2]))

            pts = np.array([slice_nodes[k]["pos_mm"] for k in path], dtype=np.float64)
            seg_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1) if len(pts) > 1 else np.zeros(0)
            arc_len = float(seg_lens.sum())
            radii = [slice_nodes[k]["inscribed_r_mm"] for k in path]
            min_idx = int(np.argmin(radii))
            hollow_frac = sum(1 for k in path if slice_nodes[k]["hollow"]) / float(len(path))
            max_holes = max(slice_nodes[k]["holes"] for k in path)

            eid = f"E{edge_counter}"
            edge_counter += 1
            edge_centers.append(pts.mean(axis=0))
            macro_edges.append({
                "id": eid,
                "from": macro_id_map[path[0]],
                "to": macro_id_map[path[-1]],
                "arc_len_mm": round(arc_len, 2),
                "min_r_mm": round(min(radii), 2),
                "mean_r_mm": round(float(np.mean(radii)), 2),
                "max_r_mm": round(max(radii), 2),
                "hollow_ratio": round(hollow_frac, 2),
                "max_holes": int(max_holes),
                "bottleneck_pos_mm": slice_nodes[path[min_idx]]["pos_mm"],
                "in_cycle": False,
            })

    madj: dict[str, list[tuple[str, int]]] = {n["id"]: [] for n in macro_nodes}
    for ei, ed in enumerate(macro_edges):
        madj[ed["from"]].append((ed["to"], ei))
        madj[ed["to"]].append((ed["from"], ei))

    cycles = []
    seen_n: set[str] = set()
    parent_n: dict[str, str | None] = {}
    parent_e: dict[str, int | None] = {}
    tree_edges: set[int] = set()

    for n in macro_nodes:
        nid = n["id"]
        if nid in seen_n:
            continue
        seen_n.add(nid)
        parent_n[nid] = None
        parent_e[nid] = None
        q = deque([nid])
        while q:
            cur = q.popleft()
            for nb, ei in madj[cur]:
                if nb not in seen_n:
                    seen_n.add(nb)
                    parent_n[nb] = cur
                    parent_e[nb] = ei
                    tree_edges.add(ei)
                    q.append(nb)

    for ei, ed in enumerate(macro_edges):
        if ei in tree_edges:
            continue
        u, v = ed["from"], ed["to"]
        anc_u = []
        x = u
        while x is not None:
            anc_u.append(x)
            x = parent_n.get(x)
        anc_set = set(anc_u)
        y = v
        while y is not None and y not in anc_set:
            y = parent_n.get(y)
        lca = y
        cyc_edges = [ei]
        x = u
        while x != lca and x is not None:
            pe = parent_e.get(x)
            if pe is not None:
                cyc_edges.append(pe)
            x = parent_n.get(x)
        y = v
        while y != lca and y is not None:
            pe = parent_e.get(y)
            if pe is not None:
                cyc_edges.append(pe)
            y = parent_n.get(y)

        for ce in cyc_edges:
            macro_edges[ce]["in_cycle"] = True
        perim = sum(macro_edges[ce]["arc_len_mm"] for ce in cyc_edges)
        min_r = min(macro_edges[ce]["min_r_mm"] for ce in cyc_edges)
        cyc_center = np.mean([edge_centers[ce] for ce in cyc_edges], axis=0)
        cycles.append({
            "id": f"C{len(cycles)}",
            "axis": axis_name,
            "edges": [macro_edges[ce]["id"] for ce in cyc_edges],
            "perimeter_mm": round(perim, 2),
            "min_r_mm": round(min_r, 2),
            "center_mm": [round(float(c), 2) for c in cyc_center],
        })

    bottlenecks = sorted(
        [{
            "edge": ed["id"],
            "axis": axis_name,
            "min_r_mm": ed["min_r_mm"],
            "approx_thickness_mm": round(ed["min_r_mm"] * 2.0, 2),
            "pos_mm": ed["bottleneck_pos_mm"],
            "hollow": ed["hollow_ratio"] >= 0.5,
        } for ed in macro_edges],
        key=lambda x: x["min_r_mm"],
    )[:4]

    return {
        "axis": axis_name,
        "nodes": macro_nodes,
        "edges": macro_edges,
        "cycles": cycles,
        "bottlenecks": bottlenecks,
    }


def extract_pheromone_skeleton(mesh: M.Mesh, *, max_dim: int = 36,
                               axis: str = "auto") -> dict:
    """Extract pruned tri-axis fused Reeb + medial inscribed-radius topological skeleton.

    When ``axis="auto"`` (default), slices the shared 3D voxel & EDT volume along
    Z, X, and Y, selects the topologically richest primary axis (preferring Z on
    ties for backward compatibility), and fuses spatially distinct orthogonal
    cycles and narrower bottlenecks so horizontal arches/handles are never missed.
    Pass ``axis="z"``/``"x"``/``"y"`` for single-axis extraction.
    """
    t0 = time.perf_counter()
    occ, origin, voxel = voxelize_mesh(mesh, max_dim=max_dim)
    voxel_mm = voxel * 1000.0

    if not occ.any():
        return {
            "primary_axis": "z",
            "nodes": [], "edges": [], "cycles": [], "bottlenecks": [],
            "voxel_mm": round(voxel_mm, 3), "ms": _ms(t0),
        }

    # Exact 3D Euclidean distance transform (in voxels) on padded volume -> inscribed radius
    padded = np.pad(occ, 1, mode="constant", constant_values=False)
    edt_vox = ndimage.distance_transform_edt(padded)[1:-1, 1:-1, 1:-1]
    edt_mm = edt_vox * voxel_mm

    ax_req = str(axis or "auto").strip().lower()
    if ax_req in ("x", "y", "z"):
        single = _extract_reeb_axis(occ, edt_mm, origin, voxel, ax_req)
        return {
            "primary_axis": ax_req,
            "nodes": single["nodes"],
            "edges": single["edges"],
            "cycles": single["cycles"],
            "bottlenecks": single["bottlenecks"],
            "voxel_mm": round(voxel_mm, 3),
            "ms": _ms(t0),
        }

    # Tri-axis Reeb extraction on shared (occ, edt_mm)
    per_axis = {
        ax: _extract_reeb_axis(occ, edt_mm, origin, voxel, ax)
        for ax in ("z", "x", "y")
    }

    def _axis_score(ax: str) -> tuple:
        g = per_axis[ax]
        n_cyc = len(g["cycles"])
        n_junc = sum(1 for n in g["nodes"] if n["kind"] == "junction")
        prefer_z = 1 if ax == "z" else 0
        return (n_cyc, n_junc, prefer_z, len(g["edges"]))

    primary_ax = max(("z", "x", "y"), key=_axis_score)
    prim = per_axis[primary_ax]

    # Fuse spatially distinct cycles from secondary axes (e.g. orthogonal handles/arches)
    fused_cycles = list(prim["cycles"])
    for ax in ("z", "x", "y"):
        if ax == primary_ax:
            continue
        for cy in per_axis[ax]["cycles"]:
            c_pt = np.asarray(cy["center_mm"], dtype=np.float64)
            c_perim = max(float(cy["perimeter_mm"]), 1.0)
            is_dup = False
            for ex in fused_cycles:
                ex_pt = np.asarray(ex["center_mm"], dtype=np.float64)
                ex_perim = max(float(ex["perimeter_mm"]), 1.0)
                dist = float(np.linalg.norm(c_pt - ex_pt))
                ratio = max(c_perim, ex_perim) / min(c_perim, ex_perim)
                if dist <= max(4.0 * voxel_mm, 0.35 * max(c_perim, ex_perim)) and ratio <= 2.2:
                    is_dup = True
                    break
            if not is_dup:
                fused_cycles.append({
                    **cy,
                    "id": f"C{len(fused_cycles)}",
                    "edges": [f"{ax}:{eid}" for eid in cy["edges"]],
                })

    # Merge & spatially deduplicate structural bottlenecks across all 3 axes
    all_bns = []
    for ax in (primary_ax, *(a for a in ("z", "x", "y") if a != primary_ax)):
        for bn in per_axis[ax]["bottlenecks"]:
            entry = dict(bn)
            if ax != primary_ax:
                entry["edge"] = f"{ax}:{bn['edge']}"
            all_bns.append(entry)
    all_bns.sort(key=lambda x: x["min_r_mm"])

    dedup_bns: list[dict] = []
    min_sep = max(3.0 * voxel_mm, 2.0)
    for bn in all_bns:
        pt = np.asarray(bn["pos_mm"], dtype=np.float64)
        if any(float(np.linalg.norm(pt - np.asarray(ex["pos_mm"], dtype=np.float64))) < min_sep
               for ex in dedup_bns):
            continue
        dedup_bns.append(bn)
        if len(dedup_bns) >= 4:
            break

    tri_summary = {
        "primary": primary_ax,
        "axes": {
            ax: {
                "nodes": len(g["nodes"]),
                "edges": len(g["edges"]),
                "cycles": len(g["cycles"]),
                "min_r_mm": g["bottlenecks"][0]["min_r_mm"] if g["bottlenecks"] else None,
            }
            for ax, g in per_axis.items()
        },
    }

    return {
        "primary_axis": primary_ax,
        "nodes": prim["nodes"],
        "edges": prim["edges"],
        "cycles": fused_cycles,
        "bottlenecks": dedup_bns,
        "tri_axis": tri_summary,
        "voxel_mm": round(voxel_mm, 3),
        "ms": _ms(t0),
    }


# ----------------------------------------- 3. Surface Pheromone Geodesics

def geodesic_diffusion(mesh: M.Mesh) -> dict:
    """Surface-crawling geodesic pheromone diffusion via sparse Dijkstra sweeps."""
    t0 = time.perf_counter()
    verts = np.asarray(mesh.verts, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    n_v = len(verts)
    if n_v < 3 or len(faces) == 0:
        return {
            "geodesic_diameter_mm": 0.0, "euclidean_span_mm": 0.0,
            "tortuosity": 1.0, "surface_components": 0,
            "thin_fold_hotspots": [], "ms": _ms(t0),
        }

    # CSR sums duplicate entries. Count each edge once, even at a seam
    # where more than two incident triangles share the same endpoints.
    edges = np.stack((faces.ravel(), faces[:, [1, 2, 0]].ravel()), axis=1)
    edges.sort(axis=1)
    u, v = np.divmod(np.unique(edges[:, 0] * n_v + edges[:, 1]), n_v)
    lens = np.linalg.norm(verts[v] - verts[u], axis=1)

    rows = np.concatenate([u, v])
    cols = np.concatenate([v, u])
    data = np.concatenate([lens, lens])
    graph = csr_matrix((data, (rows, cols)), shape=(n_v, n_v))

    n_comp, comp_labels = connected_components(graph, directed=False)

    # Pick largest component for geodesic sweep
    counts = np.bincount(comp_labels)
    main_comp = int(np.argmax(counts))
    in_main = np.nonzero(comp_labels == main_comp)[0]

    # 2-sweep geodesic diameter: start at min-Z vertex -> farthest A -> farthest B
    seed0 = int(in_main[np.argmin(verts[in_main, 2])])
    d0 = dijkstra(graph, directed=False, indices=seed0)
    finite0 = np.where(np.isfinite(d0), d0, -1.0)
    node_a = int(np.argmax(finite0))

    da = dijkstra(graph, directed=False, indices=node_a)
    finite_a = np.where(np.isfinite(da), da, -1.0)
    node_b = int(np.argmax(finite_a))

    geo_diam_m = float(da[node_b])
    euc_span_m = float(np.linalg.norm(verts[node_b] - verts[node_a]))
    tortuosity = geo_diam_m / max(euc_span_m, 1e-9)

    # Farthest-point sampling in the surface metric. Retain the best
    # encounter per vertex so several seeds can reveal different folds.
    points = verts[in_main]
    scale = max(float(np.linalg.norm(np.ptp(points, axis=0))), 1e-6)
    nearest = np.full(len(points), np.inf)
    best = np.zeros(len(points))
    chord = np.zeros(len(points))
    source = node_a
    for _ in range(min(8, len(points))):
        distances = da if source == node_a else dijkstra(graph, indices=source)
        geo = distances[in_main]
        euc = np.linalg.norm(points - verts[source], axis=1)
        near = (euc > 0.015 * scale) & (euc < 0.25 * scale)
        ratios = np.divide(geo, euc, out=np.zeros_like(geo), where=near)
        better = ratios > best
        best[better], chord[better] = ratios[better], euc[better]
        np.minimum(nearest, geo, out=nearest)
        farthest = np.argmax(nearest)
        if nearest[farthest] <= 0:
            break
        source = in_main[farthest]

    hotspots = []
    for _ in range(3):
        i = int(np.argmax(best))
        if best[i] < 2.8:
            break
        hotspots.append({
            "pos_mm": np.round(points[i] * 1000.0, 2).tolist(),
            "euclidean_mm": round(float(chord[i]) * 1000.0, 2),
            "geodesic_mm": round(float(chord[i] * best[i]) * 1000.0, 2),
            "fold_ratio": round(float(best[i]), 2),
        })
        best[np.linalg.norm(points - points[i], axis=1) < 0.03 * scale] = 0.0

    return {
        "geodesic_diameter_mm": round(geo_diam_m * 1000.0, 2),
        "euclidean_span_mm": round(euc_span_m * 1000.0, 2),
        "tortuosity": round(tortuosity, 3),
        "surface_components": int(n_comp),
        "antipodes_mm": [
            [round(float(x) * 1000.0, 2) for x in verts[node_a]],
            [round(float(x) * 1000.0, 2) for x in verts[node_b]],
        ],
        "thin_fold_hotspots": hotspots,
        "ms": _ms(t0),
    }


# ----------------------------------------------------------- Public Orchestrator

def _roadmap_text(skel: dict, geo: dict) -> list[str]:
    """Compact LLM-readable road-map lines."""
    lines = []
    for ed in skel["edges"]:
        tag = "HOLLOW" if ed["hollow_ratio"] >= 0.5 else "SOLID"
        cyc = " [CYCLE]" if ed["in_cycle"] else ""
        lines.append(
            f"{ed['id']}: {ed['from']}<->{ed['to']} "
            f"len={ed['arc_len_mm']}mm r={ed['min_r_mm']}..{ed['max_r_mm']}mm "
            f"({tag}{cyc})"
        )
    if skel["cycles"]:
        for cy in skel["cycles"]:
            lines.append(
                f"LOOP {cy['id']}: {'-'.join(cy['edges'])} "
                f"perim={cy['perimeter_mm']}mm min_r={cy['min_r_mm']}mm"
            )
    lines.append(
        f"GEODESIC: diam={geo['geodesic_diameter_mm']}mm "
        f"(euc={geo['euclidean_span_mm']}mm, tortuosity={geo['tortuosity']}x)"
    )
    return lines


def pheromone_perceive(mesh: M.Mesh, *, max_dim: int = 36) -> dict:
    """Full pheromone perception pack: Reeb/medial skeleton + surface geodesic diffusion."""
    t0 = time.perf_counter()
    skel = extract_pheromone_skeleton(mesh, max_dim=max_dim)
    geo = geodesic_diffusion(mesh)
    roadmap = _roadmap_text(skel, geo)

    min_bn = skel["bottlenecks"][0]["approx_thickness_mm"] if skel["bottlenecks"] else None
    summary = (
        f"Pheromone: {len(skel['nodes'])} nodes, {len(skel['edges'])} branches, "
        f"{len(skel['cycles'])} cycles, tortuosity={geo['tortuosity']}x"
        + (f", min_neck~{min_bn}mm" if min_bn is not None else "")
    )
    return {
        "schema": METHOD,
        "summary": summary,
        "roadmap": roadmap,
        "skeleton": skel,
        "geodesic": geo,
        "units": "mm",
        "exact": False,
        "ms": _ms(t0),
    }
