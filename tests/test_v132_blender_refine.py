# -*- coding: utf-8 -*-
"""End-to-end tests for Atta 1.3.2beta Blender quad refinement backend."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree

from atta import boolean, primitives
from atta.blender.runtime import BlenderRuntime, available
from atta.mesh import Mesh, topology

needs_blender = pytest.mark.skipif(
    not available(), reason="Blender is not installed"
)


@pytest.fixture(scope="module")
def rt(tmp_path_factory):
    inst = BlenderRuntime(root=str(tmp_path_factory.mktemp("atta-refine")))
    try:
        yield inst
    finally:
        inst.close()


def _bracket_mesh() -> Mesh:
    """Closed booleaned box + cylinder boss bracket in metres (+Z up)."""
    base = primitives.box((0.060, 0.040, 0.016), center=(0.0, 0.0, 0.008))
    boss = primitives.cylinder(
        0.014, 0.016, center=(0.0, 0.0, 0.020), axis="z", segments=32
    )
    return boolean.union(base, boss)


def _point_to_mesh_surface_dist(pts: np.ndarray, ref: Mesh) -> np.ndarray:
    """Exact point-to-triangle distance from ``pts`` (K,3) to ``ref`` (metres)."""
    if len(pts) == 0:
        return np.zeros(0, dtype=np.float64)
    tris = ref.verts[ref.faces]  # (M, 3, 3)
    # Use dense triangle centroids + vertices for fast nearest candidates, then exact tri distance.
    v0 = tris[:, 0, :]
    v1 = tris[:, 1, :]
    v2 = tris[:, 2, :]
    # Sample 7 barycentric points per tri for tight candidate shortlist via cKDTree.
    samples = np.concatenate(
        [
            v0,
            v1,
            v2,
            (v0 + v1 + v2) / 3.0,
            0.5 * (v0 + v1),
            0.5 * (v1 + v2),
            0.5 * (v2 + v0),
        ],
        axis=0,
    )
    tree = cKDTree(samples)
    _, idx = tree.query(pts, k=min(12, len(samples)))
    if idx.ndim == 1:
        idx = idx[:, None]
    tri_idx = idx % len(tris)  # (K, k)

    best = np.full(len(pts), np.inf, dtype=np.float64)
    for col in range(tri_idx.shape[1]):
        t = tris[tri_idx[:, col]]
        d = _points_to_tris_dist(pts, t[:, 0], t[:, 1], t[:, 2])
        best = np.minimum(best, d)
    return best


def _points_to_tris_dist(
    p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> np.ndarray:
    """Vectorized exact Euclidean distance from points ``p`` to triangles ``(a,b,c)``."""
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)

    bp = p - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)

    cp = p - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    # Project onto triangle plane as fallback, then clamp edges/verts cleanly.
    n = np.cross(ab, ac)
    nn = np.einsum("ij,ij->i", n, n)
    inside = (va >= 0.0) & (vb >= 0.0) & (vc >= 0.0) & (nn > 1e-24)

    dist_sq = np.full(len(p), np.inf, dtype=np.float64)
    if np.any(inside):
        denom = va[inside] + vb[inside] + vc[inside]
        v = vb[inside] / denom
        w = vc[inside] / denom
        proj = a[inside] + v[:, None] * ab[inside] + w[:, None] * ac[inside]
        diff = p[inside] - proj
        dist_sq[inside] = np.einsum("ij,ij->i", diff, diff)

    out = ~inside
    if np.any(out):
        for p0, p1 in ((a[out], b[out]), (b[out], c[out]), (c[out], a[out])):
            seg = p1 - p0
            seg_len2 = np.einsum("ij,ij->i", seg, seg)
            t = np.where(
                seg_len2 > 1e-24,
                np.clip(
                    np.einsum("ij,ij->i", p[out] - p0, seg)
                    / np.maximum(seg_len2, 1e-24),
                    0.0,
                    1.0,
                ),
                0.0,
            )
            closest = p0 + t[:, None] * seg
            d2_seg = np.einsum("ij,ij->i", p[out] - closest, p[out] - closest)
            dist_sq[out] = np.minimum(dist_sq[out], d2_seg)

    return np.sqrt(np.maximum(dist_sq, 0.0))


def test_refine_quad_validates_inputs(tmp_path):
    inst = BlenderRuntime(root=str(tmp_path))
    with pytest.raises(TypeError):
        inst.refine_quad("not-a-mesh")  # type: ignore[arg-type]
    empty = Mesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64))
    with pytest.raises(ValueError):
        inst.refine_quad(empty)


@needs_blender
def test_refine_quad_end_to_end_bracket_with_port_freeze(rt, tmp_path):
    bracket = _bracket_mesh()
    assert topology(bracket)["closed"] is True

    # Freeze the circular mounting land on top of the cylinder boss (z = 0.028).
    freeze_ports = [
        {
            "origin": [0.0, 0.0, 0.028],
            "radius": 0.011,
            "height": 0.004,
            "axis": [0.0, 0.0, 1.0],
            "falloff": 0.002,
        }
    ]
    obj_path = tmp_path / "refined_quad.obj"

    res = rt.refine_quad(
        bracket,
        refine={
            "voxel_size_m": 0.002,
            "smooth_iters": 2,
            "quadriflow": True,
            "target_faces": 800,
            "uv_mode": "smart",
            "crease_angle_deg": 35.0,
        },
        freeze_ports=freeze_ports,
        exports={"obj": str(obj_path)},
    )

    stats = res["stats"]
    assert stats["voxel_remeshed"] is True
    assert stats["quadriflow_used"] is True
    assert stats["quadriflow_fallback"] is False
    assert stats["quad_ratio"] >= 0.80
    assert stats["has_uv"] is True
    assert stats["n_creases"] > 0

    # Returned triangle Mesh must be closed / watertight.
    refined_mesh = res["mesh"]
    topo = topology(refined_mesh)
    assert topo["closed"] is True
    assert topo["boundary_edges"] == 0

    # Quad faces and UVs returned cleanly.
    assert len(res["quad_faces"]) == stats["n_polys"]
    assert res["uvs"] is not None and res["uvs"].ndim == 2
    assert res["uvs"].shape[1] == 2

    # OBJ file must exist and contain real 4-vertex quad faces and vt lines.
    assert obj_path.is_file() and obj_path.stat().st_size > 0
    assert res["exports"]["obj"]["ok"] is True
    obj_lines = obj_path.read_text(encoding="utf-8").splitlines()
    vt_lines = [ln for ln in obj_lines if ln.startswith("vt ")]
    f_lines = [ln for ln in obj_lines if ln.startswith("f ")]
    quad_f_lines = [ln for ln in f_lines if len(ln.split()) == 5]
    assert len(vt_lines) > 0
    assert len(quad_f_lines) >= int(0.80 * len(f_lines))

    # Frozen port vertices must remain dimensionally faithful to original surface.
    fw = res["freeze_weights"]
    assert fw.shape == (len(refined_mesh.verts),)
    frozen_idx = np.flatnonzero(fw >= 0.99)
    assert len(frozen_idx) > 0
    frozen_verts = refined_mesh.verts[frozen_idx]
    surf_err = _point_to_mesh_surface_dist(frozen_verts, bracket)
    assert float(surf_err.max()) < 2e-4  # < 0.2 mm surface drift inside frozen port


@needs_blender
def test_refine_quad_angle_uv_subsurf_glb_blend_and_quad_input(rt, tmp_path):
    cube = primitives.box((0.04, 0.04, 0.04), center=(0.0, 0.0, 0.02))
    glb_path = tmp_path / "refined.glb"
    blend_path = tmp_path / "refined.blend"

    # Provide explicit quad faces of the cube as input.
    cube_quads = [
        [0, 3, 2, 1],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [1, 2, 6, 5],
        [2, 3, 7, 6],
        [3, 0, 4, 7],
    ]

    res = rt.refine_quad(
        cube,
        quad_faces=cube_quads,
        refine={
            "voxel_size_m": None,
            "smooth_iters": 0,
            "subsurf_levels": 1,
            "quadriflow": True,
            "target_faces": 200,
            "uv_mode": "angle",
            "crease_angle_deg": 35.0,
        },
        exports={"glb": str(glb_path), "blend": str(blend_path)},
    )

    assert res["stats"]["quad_ratio"] >= 0.80
    assert res["stats"]["has_uv"] is True
    assert res["stats"]["voxel_remeshed"] is False
    assert topology(res["mesh"])["closed"] is True
    assert glb_path.is_file() and glb_path.stat().st_size > 0
    assert blend_path.is_file() and blend_path.stat().st_size > 0
    assert res["exports"]["glb"]["ok"] is True
    assert res["exports"]["blend"]["ok"] is True


@needs_blender
def test_refine_quad_nonmanifold_falls_back_cleanly(rt):
    """Non-manifold T-junction mesh triggers honest tris_convert_to_quads fallback."""
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.04, 0.0, 0.0],
            [0.04, 0.04, 0.0],
            [0.0, 0.04, 0.0],
            [0.02, 0.04, 0.02],
        ],
        dtype=np.float64,
    )
    # Three faces share edge (0, 2) -> non-manifold edge.
    faces = np.array(
        [[0, 1, 2], [0, 2, 3], [0, 2, 4]], dtype=np.int64
    )
    nonmanifold_mesh = Mesh(verts, faces)

    res = rt.refine_quad(
        nonmanifold_mesh,
        refine={
            "voxel_size_m": None,
            "quadriflow": True,
            "target_faces": 100,
            "uv_mode": "box",
        },
    )
    stats = res["stats"]
    assert stats["has_uv"] is True
    assert stats["quadriflow_used"] is False
    assert stats["quadriflow_fallback"] is True
    assert stats["n_polys"] >= 1
    assert any("tris_convert_to_quads" in w for w in res["degraded"])


@needs_blender
def test_quad_pipeline_blender_transfers_semantic_weights_across_retopo(tmp_path):
    """Named semantic weights from sculpt_field smooth_union must survive
    Blender OpenVDB + QuadriFlow retopology into QuadMesh.weights, face_tags
    and Blender Vertex Groups."""
    from atta import quad_pipeline as QP
    from atta import sculpt as S

    body = primitives.sphere(0.016, center=(0.0, 0.0, 0.0))
    ops = [
        {
            "op": "smooth_union",
            "target": {
                "primitive": "cone",
                "center": [0.0, 0.0, 0.021],
                "r_bottom": 0.006,
                "r_top": 0.001,
                "height": 0.016,
            },
            "blend": 0.004,
            "tag": "spines",
        }
    ]
    sc = S.sculpt_mesh_roi(body, ops, voxel_size=0.0015, base_tag="body")
    blend_path = tmp_path / "tagged_quad.blend"
    qa = QP.build_quad_asset(
        sc["mesh"],
        backend="blender",
        refine={
            "voxel_size_m": 0.0016,
            "smooth_iters": 1,
            "quadriflow": True,
            "target_faces": 500,
            "uv_mode": "smart",
        },
        exports={"blend": str(blend_path)},
        outdir=tmp_path,
        name="thorax",
    )
    qm = qa["quad_mesh"]
    assert qa["backend"] == "blender"
    assert blend_path.is_file() and blend_path.stat().st_size > 0
    assert "spines" in qm.weights and "body" in qm.weights
    assert "spines" in (qa["blender_stats"].get("vertex_weight_groups") or [])
    # Verify spatial fidelity after OpenVDB + QuadriFlow transfer
    tip = qm.verts[:, 2] > 0.022
    bot = qm.verts[:, 2] < -0.008
    assert tip.any() and bot.any()
    assert float(qm.weights["spines"][tip].mean()) > 0.85
    assert float(qm.weights["spines"][bot].max()) < 0.10
    assert qm.face_tags is not None and "spines" in set(qm.face_tags) and "body" in set(qm.face_tags)
