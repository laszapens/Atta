# -*- coding: utf-8 -*-
"""Subdivision surfaces: turn a coarse control cage into a smooth limit surface.

Units: **metres**, **degrees** (``+Z`` up).

Schemes
-------
``catmull_clark_quad``
    True DeRose-Kass-Truong (1998) / OpenSubdiv semi-sharp Catmull-Clark on
    :class:`~atta.quadmesh.QuadMesh`.  Preserves 100% quads across every level
    (never triangulates between levels), applies exact semi-sharp crease decay
    (``w_{k+1} = max(0, w_k - 1)``), smooth / dart / crease / corner / boundary
    vertex masks, linear bilinear UV subdivision, and weight-map interpolation.
``catmull_clark``
    Public :class:`~atta.mesh.Mesh` entry point routed through ``QuadMesh`` +
    ``catmull_clark_quad``, triangulating only once at the end and attaching
    the subdivided ``QuadMesh`` in ``meta["_quadmesh"]``.
``loop``
    Triangle-based (3/8-3/8-1/8 stencil).  Cheaper, keeps triangles.
``simple``
    Linear midpoint split: no smoothing, just four times the triangles.

Pure ``numpy`` (plus :mod:`atta.quadmesh`), zero heavy dependencies.
"""

from __future__ import annotations

import math
from typing import Mapping

import numpy as np

from .errors import AttaError
from .mesh import Mesh
from .quadmesh import QuadMesh

SCHEMES = ("catmull_clark", "loop", "simple")

__all__ = [
    "catmull_clark",
    "catmull_clark_quad",
    "loop",
    "subdivide",
    "SCHEMES",
    "crease_from_angle",
]


# ---------------------------------------------------------------- topology

def _edge_arrays(faces):
    """Unique undirected edges and the per-face edge ids.

    Returns ``(edges, face_edges)`` where ``edges`` is ``(E, 2)`` sorted pairs
    and ``face_edges`` is ``(F, n)`` with the edge id of face corner ``k``
    (between ``f[k]`` and ``f[k+1]``).
    """
    n = faces.shape[1]
    starts = faces
    ends = np.roll(faces, -1, axis=1)
    pairs = np.stack([starts, ends], axis=2)          # (F, n, 2)
    flat = pairs.reshape(-1, 2)
    key = np.sort(flat, axis=1)
    edges, inverse = np.unique(key, axis=0, return_inverse=True)
    return edges, inverse.reshape(faces.shape[0], n)


def _edge_adjacency(edges, face_edges, n_faces):
    """For each edge: first face, second face (-1 if boundary), use count."""
    flat = face_edges.ravel()
    face_of = np.repeat(np.arange(n_faces), face_edges.shape[1])
    order = np.argsort(flat, kind="stable")
    e_sorted = flat[order]
    f_sorted = face_of[order]
    counts = np.bincount(e_sorted, minlength=len(edges))
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    first = np.full(len(edges), -1, dtype=np.int64)
    second = np.full(len(edges), -1, dtype=np.int64)
    has = counts > 0
    first[has] = f_sorted[starts[has]]
    two = counts >= 2
    if two.any():
        second[two] = f_sorted[starts[two] + 1]
    return first, second, counts


def _opposite_vertex(faces, edge, face):
    """The vertex of ``face`` that is neither endpoint of ``edge``."""
    a, b = int(edge[0]), int(edge[1])
    for v in faces[face]:
        v = int(v)
        if v != a and v != b:
            return v
    return -1


# ---------------------------------------------------------------- quad catmull-clark

def _build_poly_edges(faces: list[tuple[int, ...]]):
    """Build undirected edge table and adjacency for arbitrary-valence polygon faces."""
    n_f = len(faces)
    if n_f == 0:
        return (np.zeros((0, 2), dtype=np.int64), [],
                np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=np.int64), {})

    # Fast vectorized path when all faces share the same corner count (e.g. pure quads/tris).
    k0 = len(faces[0])
    if all(len(f) == k0 for f in faces):
        f_arr = np.asarray(faces, dtype=np.int64)
        edges, face_edges_arr = _edge_arrays(f_arr)
        e_f0, e_f1, e_cnt = _edge_adjacency(edges, face_edges_arr, n_f)
        edge_map = {(int(edges[i, 0]), int(edges[i, 1])): i for i in range(len(edges))}
        return edges, face_edges_arr, e_f0, e_f1, e_cnt, edge_map

    # General polygon path (mixed tris/quads/n-gons).
    edge_map: dict[tuple[int, int], int] = {}
    edge_list: list[tuple[int, int]] = []
    face_edges: list[list[int]] = []
    e_faces: list[list[int]] = []
    for fi, f in enumerate(faces):
        k = len(f)
        fe = []
        for c in range(k):
            a, b = f[c], f[(c + 1) % k]
            key = (a, b) if a < b else (b, a)
            ei = edge_map.get(key)
            if ei is None:
                ei = len(edge_list)
                edge_map[key] = ei
                edge_list.append(key)
                e_faces.append([fi])
            else:
                e_faces[ei].append(fi)
            fe.append(ei)
        face_edges.append(fe)

    n_e = len(edge_list)
    edges = np.asarray(edge_list, dtype=np.int64)
    e_f0 = np.full(n_e, -1, dtype=np.int64)
    e_f1 = np.full(n_e, -1, dtype=np.int64)
    e_cnt = np.zeros(n_e, dtype=np.int64)
    for ei, inc in enumerate(e_faces):
        e_cnt[ei] = len(inc)
        if len(inc) >= 1:
            e_f0[ei] = inc[0]
        if len(inc) >= 2:
            e_f1[ei] = inc[1]
    return edges, face_edges, e_f0, e_f1, e_cnt, edge_map


def _cc_quad_once(qm: QuadMesh) -> QuadMesh:
    """Single level of DeRose-Kass-Truong (1998) semi-sharp Catmull-Clark on ``QuadMesh``."""
    verts = qm.verts
    faces = qm.faces
    n_v = len(verts)
    n_f = len(faces)

    edges, face_edges, e_f0, e_f1, e_cnt, edge_map = _build_poly_edges(faces)
    n_e = len(edges)
    uniform_faces = isinstance(face_edges, np.ndarray)

    # 1. Face points (and weight face values)
    weight_names = list(qm.weights.keys())
    if uniform_faces:
        f_arr = np.asarray(faces, dtype=np.int64)
        face_pts = verts[f_arr].mean(axis=1)
        face_w = {g: qm.weights[g][f_arr].mean(axis=1) for g in weight_names}
    else:
        face_pts = np.empty((n_f, 3), dtype=np.float64)
        face_w = {g: np.empty(n_f, dtype=np.float64) for g in weight_names}
        for fi, f in enumerate(faces):
            idx = list(f)
            face_pts[fi] = verts[idx].mean(axis=0)
            for g in weight_names:
                face_w[g][fi] = float(qm.weights[g][idx].mean())

    # 2. Edge crease weights array (n_e,)
    ew = np.zeros(n_e, dtype=np.float64)
    if qm.creases:
        for ek, w in qm.creases.items():
            ei = edge_map.get(ek)
            if ei is not None and w > 0.0:
                ew[ei] = min(10.0, float(w))

    # 3. Edge points (DeRose semi-sharp edge mask)
    u_idx = edges[:, 0]
    v_idx = edges[:, 1]
    e_sharp = 0.5 * (verts[u_idx] + verts[v_idx])
    edge_pts = e_sharp.copy()
    inter = (e_cnt == 2)
    boundary = (e_cnt < 2)
    w_eff_inter = np.clip(ew[inter], 0.0, 1.0) if inter.any() else np.zeros(0)
    if inter.any():
        e_smooth = 0.25 * (verts[u_idx[inter]] + verts[v_idx[inter]]
                           + face_pts[e_f0[inter]] + face_pts[e_f1[inter]])
        edge_pts[inter] = ((1.0 - w_eff_inter[:, None]) * e_smooth
                           + w_eff_inter[:, None] * e_sharp[inter])

    edge_w: dict[str, np.ndarray] = {}
    for g in weight_names:
        wg = qm.weights[g]
        ew_sharp = 0.5 * (wg[u_idx] + wg[v_idx])
        ew_out = ew_sharp.copy()
        if inter.any():
            ew_smooth = 0.25 * (wg[u_idx[inter]] + wg[v_idx[inter]]
                                + face_w[g][e_f0[inter]] + face_w[g][e_f1[inter]])
            ew_out[inter] = (1.0 - w_eff_inter) * ew_smooth + w_eff_inter * ew_sharp[inter]
        edge_w[g] = ew_out

    # 4. Vectorized smooth Catmull-Clark vertex positions & weight stencils
    F_sum = np.zeros((n_v, 3), dtype=np.float64)
    F_cnt = np.zeros(n_v, dtype=np.int64)
    F_w_sum = {g: np.zeros(n_v, dtype=np.float64) for g in weight_names}
    if uniform_faces:
        k_c = f_arr.shape[1]
        for c in range(k_c):
            col = f_arr[:, c]
            np.add.at(F_sum, col, face_pts)
            np.add.at(F_cnt, col, 1)
            for g in weight_names:
                np.add.at(F_w_sum[g], col, face_w[g])
    else:
        for fi, f in enumerate(faces):
            for v in f:
                F_sum[v] += face_pts[fi]
                F_cnt[v] += 1
                for g in weight_names:
                    F_w_sum[g][v] += face_w[g][fi]

    R_sum = np.zeros((n_v, 3), dtype=np.float64)
    E_cnt = np.zeros(n_v, dtype=np.int64)
    np.add.at(R_sum, u_idx, e_sharp)
    np.add.at(R_sum, v_idx, e_sharp)
    np.add.at(E_cnt, u_idx, 1)
    np.add.at(E_cnt, v_idx, 1)

    R_w_sum = {}
    for g in weight_names:
        wg = qm.weights[g]
        mids_w = 0.5 * (wg[u_idx] + wg[v_idx])
        rw = np.zeros(n_v, dtype=np.float64)
        np.add.at(rw, u_idx, mids_w)
        np.add.at(rw, v_idx, mids_w)
        R_w_sum[g] = rw

    v_new = verts.copy()
    v_w_new = {g: qm.weights[g].copy() for g in weight_names}

    reg_mask = (F_cnt >= 3) & (E_cnt > 0)
    if reg_mask.any():
        n_f_reg = F_cnt[reg_mask].astype(np.float64)
        n_e_reg = E_cnt[reg_mask].astype(np.float64)
        F_avg = F_sum[reg_mask] / n_f_reg[:, None]
        R_avg = R_sum[reg_mask] / n_e_reg[:, None]
        v_new[reg_mask] = (F_avg + 2.0 * R_avg + (n_f_reg[:, None] - 3.0) * verts[reg_mask]) / n_f_reg[:, None]
        for g in weight_names:
            Fw = F_w_sum[g][reg_mask] / n_f_reg
            Rw = R_w_sum[g][reg_mask] / n_e_reg
            v_w_new[g][reg_mask] = (Fw + 2.0 * Rw + (n_f_reg - 3.0) * qm.weights[g][reg_mask]) / n_f_reg

    low_mask = (F_cnt > 0) & (F_cnt < 3) & (E_cnt > 0)
    if low_mask.any():
        F_avg = F_sum[low_mask] / F_cnt[low_mask, None].astype(np.float64)
        R_avg = R_sum[low_mask] / E_cnt[low_mask, None].astype(np.float64)
        v_new[low_mask] = 0.5 * (F_avg + R_avg)
        for g in weight_names:
            Fw = F_w_sum[g][low_mask] / F_cnt[low_mask].astype(np.float64)
            Rw = R_w_sum[g][low_mask] / E_cnt[low_mask].astype(np.float64)
            v_w_new[g][low_mask] = 0.5 * (Fw + Rw)

    # 5. Apply DeRose semi-sharp boundary / corner / crease / dart vertex masks
    bnd_edge_ids = np.nonzero(boundary)[0]
    sharp_edge_ids = np.nonzero(ew > 0.0)[0]
    nonman_edge_ids = np.nonzero(e_cnt > 2)[0]

    special: set[int] = set()
    for ei in bnd_edge_ids:
        special.add(int(u_idx[ei]))
        special.add(int(v_idx[ei]))
    for ei in sharp_edge_ids:
        special.add(int(u_idx[ei]))
        special.add(int(v_idx[ei]))
    for ei in nonman_edge_ids:
        special.add(int(u_idx[ei]))
        special.add(int(v_idx[ei]))
    for vid, vc in qm.vertex_creases.items():
        if vc > 0.0:
            special.add(int(vid))

    if special:
        special_edges: dict[int, list[int]] = {v: [] for v in special}
        for ei in range(n_e):
            a, b = int(u_idx[ei]), int(v_idx[ei])
            if a in special_edges:
                special_edges[a].append(ei)
            if b in special_edges:
                special_edges[b].append(ei)

        for v in special:
            inc_e = special_edges[v]
            if not inc_e:
                continue
            v_smooth_pos = v_new[v].copy()
            v_smooth_w = {g: float(v_w_new[g][v]) for g in weight_names}
            v_crease = float(qm.vertex_creases.get(v, 0.0))

            bnd_inc = [ei for ei in inc_e if boundary[ei]]
            nonman_inc = [ei for ei in inc_e if e_cnt[ei] > 2]

            if nonman_inc:
                # Pin non-manifold junctions for stability.
                v_new[v] = verts[v]
                for g in weight_names:
                    v_w_new[g][v] = float(qm.weights[g][v])
                continue

            if bnd_inc:
                # Boundary vertex rule:
                # - Valence-2 topological corner (1 incident face) or != 2 boundary edges -> pinned.
                # - Smooth boundary edge (2 boundary edges, >= 2 incident faces): (6*v + b1 + b2)/8,
                #   blended toward pinned corner if vertex_crease > 0 or interior sharp edge arrives.
                if len(bnd_inc) != 2 or int(F_cnt[v]) <= 1:
                    v_new[v] = verts[v]
                    for g in weight_names:
                        v_w_new[g][v] = float(qm.weights[g][v])
                    continue
                others = []
                for ei in bnd_inc:
                    a, b = int(u_idx[ei]), int(v_idx[ei])
                    others.append(b if a == v else a)
                b1, b2 = others[0], others[1]
                v_bnd = (6.0 * verts[v] + verts[b1] + verts[b2]) / 8.0
                w_bnd = {g: (6.0 * qm.weights[g][v] + qm.weights[g][b1] + qm.weights[g][b2]) / 8.0
                         for g in weight_names}

                int_sharp_w = [float(ew[ei]) for ei in inc_e if (not boundary[ei]) and ew[ei] > 0.0]
                corner_w = max([v_crease] + int_sharp_w) if (v_crease > 0.0 or int_sharp_w) else 0.0
                if corner_w > 0.0:
                    alpha = min(1.0, corner_w)
                    v_new[v] = (1.0 - alpha) * v_bnd + alpha * verts[v]
                    for g in weight_names:
                        v_w_new[g][v] = (1.0 - alpha) * w_bnd[g] + alpha * float(qm.weights[g][v])
                else:
                    v_new[v] = v_bnd
                    for g in weight_names:
                        v_w_new[g][v] = w_bnd[g]
                continue

            # Interior vertex: gather incident sharp edges (ew > 0).
            sharp_inc = [(ei, float(ew[ei])) for ei in inc_e if ew[ei] > 0.0]
            k_sharp = len(sharp_inc)

            if v_crease >= 1.0 or k_sharp >= 3:
                # Corner rule (pinned v_sharp = verts[v]), blended by effective weight.
                if v_crease >= 1.0:
                    alpha = 1.0
                else:
                    mean_w = sum(w for _, w in sharp_inc) / float(k_sharp)
                    alpha = min(1.0, max(v_crease, mean_w))
                v_new[v] = (1.0 - alpha) * v_smooth_pos + alpha * verts[v]
                for g in weight_names:
                    v_w_new[g][v] = (1.0 - alpha) * v_smooth_w[g] + alpha * float(qm.weights[g][v])
            elif k_sharp == 2:
                # Crease curve rule: (6*v + u1 + u2) / 8 blended by min(1, 0.5*(w1 + w2)).
                (e1, w1), (e2, w2) = sharp_inc
                a1, b1 = int(u_idx[e1]), int(v_idx[e1])
                a2, b2 = int(u_idx[e2]), int(v_idx[e2])
                o1 = b1 if a1 == v else a1
                o2 = b2 if a2 == v else a2
                v_cr = (6.0 * verts[v] + verts[o1] + verts[o2]) / 8.0
                alpha_e = min(1.0, 0.5 * (w1 + w2))
                v_mid = (1.0 - alpha_e) * v_smooth_pos + alpha_e * v_cr
                if v_crease > 0.0:
                    av = min(1.0, v_crease)
                    v_new[v] = (1.0 - av) * v_mid + av * verts[v]
                else:
                    v_new[v] = v_mid
                for g in weight_names:
                    wg = qm.weights[g]
                    w_cr = (6.0 * wg[v] + wg[o1] + wg[o2]) / 8.0
                    w_mid = (1.0 - alpha_e) * v_smooth_w[g] + alpha_e * w_cr
                    if v_crease > 0.0:
                        av = min(1.0, v_crease)
                        v_w_new[g][v] = (1.0 - av) * w_mid + av * float(wg[v])
                    else:
                        v_w_new[g][v] = w_mid
            else:
                # Dart (k_sharp == 1) or smooth (k_sharp == 0): smooth rule, optionally
                # blended toward pinned corner when 0 < v_crease < 1.
                if v_crease > 0.0:
                    av = min(1.0, v_crease)
                    v_new[v] = (1.0 - av) * v_smooth_pos + av * verts[v]
                    for g in weight_names:
                        v_w_new[g][v] = (1.0 - av) * v_smooth_w[g] + av * float(qm.weights[g][v])

    # 6. Assemble subdivided vertex buffer & weight maps
    all_verts = np.vstack([v_new, edge_pts, face_pts])
    new_weights = {
        g: np.clip(np.concatenate([v_w_new[g], edge_w[g], face_w[g]]), 0.0, 1.0)
        for g in weight_names
    }

    # 7. Assemble 100% pure quad faces (every k-gon splits into k quads) + face_tags
    new_faces: list[tuple[int, int, int, int]] = []
    new_tags: list[str] | None = [] if qm.face_tags is not None else None
    face_base = n_v + n_e

    if uniform_faces:
        k_c = f_arr.shape[1]
        fe_arr = face_edges
        fp_ids = face_base + np.arange(n_f, dtype=np.int64)
        for fi in range(n_f):
            f = faces[fi]
            fe = fe_arr[fi]
            fp = int(fp_ids[fi])
            tag = qm.face_tags[fi] if new_tags is not None else None
            for c in range(k_c):
                new_faces.append((f[c], n_v + int(fe[c]), fp, n_v + int(fe[(c - 1) % k_c])))
                if new_tags is not None:
                    new_tags.append(tag)
    else:
        for fi, f in enumerate(faces):
            k_c = len(f)
            fe = face_edges[fi]
            fp = face_base + fi
            tag = qm.face_tags[fi] if new_tags is not None else None
            for c in range(k_c):
                new_faces.append((f[c], n_v + fe[c], fp, n_v + fe[(c - 1) % k_c]))
                if new_tags is not None:
                    new_tags.append(tag)

    # 8. Child crease & vertex crease decay: w_{k+1} = max(0, w_k - 1)
    new_creases: dict[tuple[int, int], float] = {}
    for ei in sharp_edge_ids:
        w_child = float(ew[ei]) - 1.0
        if w_child > 0.0:
            a, b = int(u_idx[ei]), int(v_idx[ei])
            ev = n_v + int(ei)
            new_creases[(min(a, ev), max(a, ev))] = w_child
            new_creases[(min(b, ev), max(b, ev))] = w_child

    new_vcreases: dict[int, float] = {}
    for vid, vc in qm.vertex_creases.items():
        vc_child = float(vc) - 1.0
        if vc_child > 0.0:
            new_vcreases[int(vid)] = vc_child

    # 9. Linear bilinear UV subdivision (preserves UV seams cleanly)
    new_uvs = None
    new_uv_faces = None
    if qm.uvs is not None and qm.uv_faces is not None:
        uvs = qm.uvs
        uv_faces = qm.uv_faces
        n_uv = len(uvs)

        uv_edge_map: dict[tuple[int, int], int] = {}
        uv_edge_list: list[tuple[int, int]] = []
        uv_face_edges: list[list[int]] = []
        uv_face_pts = np.empty((n_f, 2), dtype=np.float64)

        for fi, uf in enumerate(uv_faces):
            k_c = len(uf)
            uv_face_pts[fi] = uvs[list(uf)].mean(axis=0)
            ufe = []
            for c in range(k_c):
                ua, ub = uf[c], uf[(c + 1) % k_c]
                ek = (ua, ub) if ua < ub else (ub, ua)
                uei = uv_edge_map.get(ek)
                if uei is None:
                    uei = len(uv_edge_list)
                    uv_edge_map[ek] = uei
                    uv_edge_list.append(ek)
                ufe.append(uei)
            uv_face_edges.append(ufe)

        n_uve = len(uv_edge_list)
        if n_uve > 0:
            uv_edges_arr = np.asarray(uv_edge_list, dtype=np.int64)
            uv_edge_pts = 0.5 * (uvs[uv_edges_arr[:, 0]] + uvs[uv_edges_arr[:, 1]])
        else:
            uv_edge_pts = np.zeros((0, 2), dtype=np.float64)

        new_uvs = np.vstack([uvs, uv_edge_pts, uv_face_pts])
        uv_face_base = n_uv + n_uve
        new_uv_faces = []
        for fi, uf in enumerate(uv_faces):
            k_c = len(uf)
            ufe = uv_face_edges[fi]
            ufp = uv_face_base + fi
            for c in range(k_c):
                new_uv_faces.append((uf[c], n_uv + ufe[c], ufp, n_uv + ufe[(c - 1) % k_c]))

    out_meta = dict(qm.meta)
    out_meta["subdiv_scheme"] = "catmull_clark"
    out_meta["subdiv_level"] = int(out_meta.get("subdiv_level", 0)) + 1

    return QuadMesh(
        verts=all_verts,
        faces=new_faces,
        creases=new_creases,
        vertex_creases=new_vcreases,
        weights=new_weights,
        uvs=new_uvs,
        uv_faces=new_uv_faces,
        face_tags=new_tags,
        meta=out_meta,
    )


def catmull_clark_quad(qmesh: QuadMesh, levels: int = 2, *,
                       crease_angle_deg: float | None = None,
                       crease_weight: float = 10.0) -> QuadMesh:
    """DeRose-Kass-Truong (1998) semi-sharp Catmull-Clark on a :class:`QuadMesh`.

    Never triangulates between levels: after level 1, 100% of faces are pure
    quads. Edge and vertex crease weights decay linearly by ``1.0`` per level
    (``w_{k+1} = max(0, w_k - 1)``), producing exact smooth, semi-sharp bevel,
    sharp crease, and pinned corner behavior.

    Parameters
    ----------
    qmesh:
        Input :class:`~atta.quadmesh.QuadMesh` control cage (metres).
    levels:
        Number of subdivision levels (``>= 0``).
    crease_angle_deg:
        Optional dihedral angle threshold in **degrees** on the initial control
        cage; edges with dihedral ``>= crease_angle_deg`` receive ``crease_weight``.
    crease_weight:
        Crease weight in ``[0.0, 10.0]`` assigned to angle-extracted creases.
    """
    if not isinstance(qmesh, QuadMesh):
        raise AttaError("bad_arg", "qmesh must be a QuadMesh", path="qmesh",
                        fix="pass an atta.quadmesh.QuadMesh instance")
    levels = int(levels)
    if levels < 0:
        raise AttaError("bad_arg", "levels must be >= 0", path="levels",
                        fix="use levels: 2")
    if len(qmesh.faces) == 0:
        raise AttaError("bad_arg", "cannot subdivide an empty QuadMesh", path="qmesh",
                        fix="build geometry first")

    out = qmesh.copy()
    if crease_angle_deg is not None:
        cw = float(np.clip(float(crease_weight), 0.0, 10.0))
        if cw > 0.0:
            for ek in out.extract_sharp_edges(float(crease_angle_deg)):
                prev = out.creases.get(ek, 0.0)
                if cw > prev:
                    out.creases[ek] = cw

    if levels == 0:
        return out

    for _ in range(levels):
        out = _cc_quad_once(out)
    return out


# ---------------------------------------------------------------- catmull-clark (Mesh)

def catmull_clark(mesh: Mesh, levels: int = 1, *, crease_angle_deg=None,
                  creases=None, crease_weight=None,
                  preserve_quads: bool = True) -> Mesh:
    """Catmull-Clark subdivision on a :class:`~atta.mesh.Mesh`.

    Routes through :class:`~atta.quadmesh.QuadMesh` + :func:`catmull_clark_quad`
    so coplanar quads are recovered (when ``preserve_quads=True``), kept as pure
    quads across all subdivision levels with DeRose-Kass-Truong semi-sharp
    edge/vertex crease rules, and triangulated only once at output.  The
    subdivided ``QuadMesh`` is attached in ``meta["_quadmesh"]``.

    Parameters
    ----------
    mesh:
        Input triangle :class:`~atta.mesh.Mesh` (metres).
    levels:
        Subdivision levels (``>= 0``).
    crease_angle_deg:
        Optional sharp-edge dihedral threshold in **degrees** extracted from
        the control cage.
    creases:
        Optional explicit creases: either a ``dict[(u, v), weight]`` or an
        iterable of ``(u, v)`` / ``(u, v, weight)`` entries.
    crease_weight:
        Crease weight in ``[0.0, 10.0]`` used for ``crease_angle_deg`` and
        unweighted ``(u, v)`` crease pairs (default ``10.0`` = sharp across
        practical subdivision levels).
    preserve_quads:
        If ``True`` (default), reuse ``mesh.meta["_quadmesh"]`` when valid or
        recover quads from coplanar triangle pairs before subdividing.
    """
    levels = int(levels)
    if levels < 0:
        raise AttaError("bad_arg", "levels must be >= 0", path="levels",
                        fix="use levels: 2")
    if levels == 0:
        return mesh.copy()
    if len(mesh.faces) == 0:
        raise AttaError("bad_arg", "cannot subdivide an empty mesh", path="mesh",
                        fix="build geometry first")

    w_default = 10.0 if crease_weight is None else float(crease_weight)
    if not math.isfinite(w_default):
        raise AttaError("bad_arg", "crease_weight must be finite", path="crease_weight",
                        fix="pass a finite crease_weight in [0.0, 10.0]")
    w_default = float(np.clip(w_default, 0.0, 10.0))

    existing_qm = mesh.meta.get("_quadmesh") if preserve_quads else None
    if (isinstance(existing_qm, QuadMesh)
            and len(existing_qm.verts) == len(mesh.verts)
            and (len(mesh.verts) == 0 or np.allclose(existing_qm.verts, mesh.verts, atol=1e-12))):
        qm = existing_qm.copy()
        # Preserve caller mesh metadata keys (except stale _quadmesh)
        for k, v in mesh.meta.items():
            if k != "_quadmesh":
                qm.meta[k] = v
        if crease_angle_deg is not None and w_default > 0.0:
            for ek in qm.extract_sharp_edges(float(crease_angle_deg)):
                qm.creases[ek] = max(qm.creases.get(ek, 0.0), w_default)
    else:
        qm = QuadMesh.from_tri_mesh(
            mesh,
            crease_angle_deg=float(crease_angle_deg) if crease_angle_deg is not None else None,
            pair_quads=bool(preserve_quads),
            default_crease_weight=w_default,
        )

    # Merge explicit creases if provided
    if creases is not None:
        n_v = len(qm.verts)
        if isinstance(creases, Mapping):
            for key, raw_w in creases.items():
                a, b = int(key[0]), int(key[1])
                if a != b and 0 <= a < n_v and 0 <= b < n_v:
                    ek = (a, b) if a < b else (b, a)
                    w = float(np.clip(float(raw_w), 0.0, 10.0))
                    qm.creases[ek] = max(qm.creases.get(ek, 0.0), w)
        else:
            for item in creases:
                t = tuple(item)
                a, b = int(t[0]), int(t[1])
                w = float(np.clip(float(t[2]), 0.0, 10.0)) if len(t) >= 3 else w_default
                if a != b and 0 <= a < n_v and 0 <= b < n_v:
                    ek = (a, b) if a < b else (b, a)
                    qm.creases[ek] = max(qm.creases.get(ek, 0.0), w)

    sub_qm = catmull_clark_quad(qm, levels=levels)
    return sub_qm.to_tri_mesh(keep_quad_meta=True)


# ---------------------------------------------------------------- loop

def loop(mesh: Mesh, levels: int = 1) -> Mesh:
    """Loop subdivision for triangle meshes (3/8-3/8-1/8 stencil)."""
    levels = int(levels)
    if levels < 0:
        raise AttaError("bad_arg", "levels must be >= 0", path="levels",
                        fix="use levels: 2")
    out = mesh.copy()
    for _ in range(levels):
        out = _loop_once(out)
    return out


def _loop_once(mesh: Mesh) -> Mesh:
    verts = np.asarray(mesh.verts, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    n_v = len(verts)
    edges, face_edges = _edge_arrays(faces)
    e_first, e_second, e_counts = _edge_adjacency(edges, face_edges, len(faces))
    boundary = e_counts < 2

    edge_pts = np.empty((len(edges), 3), dtype=np.float64)
    inter = ~boundary
    if inter.any():
        ei = np.nonzero(inter)[0]
        e = edges[ei]
        opp = np.zeros((len(ei), 3), dtype=np.float64)
        for k, j in enumerate(ei):
            a = _opposite_vertex(faces, edges[j], int(e_first[j]))
            b = _opposite_vertex(faces, edges[j], int(e_second[j]))
            if a >= 0 and b >= 0:
                opp[k] = verts[a] + verts[b]
            elif a >= 0:
                opp[k] = verts[a] * 2.0
            elif b >= 0:
                opp[k] = verts[b] * 2.0
        edge_pts[ei] = (verts[e[:, 0]] + verts[e[:, 1]]) * 0.375 + opp * 0.125
    if boundary.any():
        e = edges[boundary]
        edge_pts[boundary] = (verts[e[:, 0]] + verts[e[:, 1]]) * 0.5

    vert_edges = [[] for _ in range(n_v)]
    for ei, (a, b) in enumerate(edges):
        vert_edges[int(a)].append(ei)
        vert_edges[int(b)].append(ei)
    bnd_verts = set()
    for ei in np.nonzero(boundary)[0]:
        bnd_verts.add(int(edges[ei, 0]))
        bnd_verts.add(int(edges[ei, 1]))

    new_verts = np.empty((n_v + len(edges), 3), dtype=np.float64)
    new_verts[:n_v] = verts
    new_verts[n_v:] = edge_pts
    for v in range(n_v):
        inc = vert_edges[v]
        if not inc:
            continue
        if v in bnd_verts:
            mids = []
            for ei in inc:
                if boundary[ei]:
                    a, b = int(edges[ei, 0]), int(edges[ei, 1])
                    mids.append(b if a == v else a)
            if len(mids) >= 2:
                new_verts[v] = (verts[v] * 6.0
                                + verts[mids[:2]].sum(axis=0)) / 8.0
            continue
        neigh = []
        for ei in inc:
            a, b = int(edges[ei, 0]), int(edges[ei, 1])
            neigh.append(b if a == v else a)
        n = len(neigh)
        beta = (1.0 / n) * (5.0 / 8.0
                            - (3.0 / 8.0 + 0.25 * np.cos(2.0 * np.pi / n)) ** 2)
        new_verts[v] = ((1.0 - n * beta) * verts[v]
                        + beta * verts[neigh].sum(axis=0))

    tris = []
    for fi in range(len(faces)):
        a, b, c = (int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2]))
        ab = n_v + int(face_edges[fi, 0])
        bc = n_v + int(face_edges[fi, 1])
        ca = n_v + int(face_edges[fi, 2])
        tris.extend([(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)])
    return Mesh(new_verts, np.asarray(tris, dtype=np.int64), dict(mesh.meta))


# ---------------------------------------------------------------- simple

def _simple(mesh: Mesh, levels: int = 1) -> Mesh:
    """Linear midpoint split: no smoothing, just four times the triangles."""
    out = mesh.copy()
    for _ in range(int(levels)):
        verts = np.asarray(out.verts, dtype=np.float64)
        faces = np.asarray(out.faces, dtype=np.int64)
        n_v = len(verts)
        edges, face_edges = _edge_arrays(faces)
        mids = (verts[edges[:, 0]] + verts[edges[:, 1]]) * 0.5
        new_verts = np.vstack([verts, mids])
        tris = []
        for fi in range(len(faces)):
            a, b, c = (int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2]))
            ab = n_v + int(face_edges[fi, 0])
            bc = n_v + int(face_edges[fi, 1])
            ca = n_v + int(face_edges[fi, 2])
            tris.extend([(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)])
        out = Mesh(new_verts, np.asarray(tris, dtype=np.int64), dict(out.meta))
    return out


# ---------------------------------------------------------------- dispatch

def subdivide(mesh: Mesh, scheme: str = "catmull_clark", levels: int = 1,
              **kwargs) -> Mesh:
    """Subdivide with the named scheme."""
    name = str(scheme or "catmull_clark").lower()
    if name in ("catmull_clark", "catmull-clark", "cc", "quad"):
        return catmull_clark(mesh, levels=levels, **kwargs)
    if name in ("loop", "tri", "triangle"):
        return loop(mesh, levels=levels)
    if name in ("simple", "linear", "midpoint"):
        return _simple(mesh, levels=levels)
    raise AttaError("bad_arg", "unknown subdivision scheme %r" % scheme,
                    path="scheme", fix="use catmull_clark, loop or simple")


def crease_from_angle(mesh: Mesh, angle_deg: float = 40.0):
    """Edges whose adjacent faces meet at more than ``angle_deg``.

    The bridge from a hard-surface cage to a subdivided result: crease the
    sharp edges and a box keeps its edges while its corners round off.
    """
    verts = np.asarray(mesh.verts, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(faces) == 0:
        return []
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    n = np.cross(v1 - v0, v2 - v0)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = n / np.where(ln > 0.0, ln, 1.0)

    edges, face_edges = _edge_arrays(faces)
    f1, f2, counts = _edge_adjacency(edges, face_edges, len(faces))
    cos_lim = float(np.cos(np.deg2rad(float(angle_deg))))
    out = []
    for ei in range(len(edges)):
        if counts[ei] < 2:
            out.append((int(edges[ei, 0]), int(edges[ei, 1])))
            continue
        if float(n[f1[ei]] @ n[f2[ei]]) < cos_lim:
            out.append((int(edges[ei, 0]), int(edges[ei, 1])))
    return out
