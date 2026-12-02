# -*- coding: utf-8 -*-
"""Tests for Atta 1.3.2beta Scheme 4: Sparse Narrow-Band Brick SDF & Hermite QEF Dual Contouring."""

from __future__ import annotations

import numpy as np
import pytest

from atta import primitives as P
from atta import sculpt as S
from atta.errors import AttaError
from atta.mesh import topology


def test_sparse_brick_sdf_sparsity_and_sharp_cube_preservation():
    """A crisp cube converted to sparse SDF and extracted by QEF Dual Contouring
    must allocate only a small fraction of virtual bricks, preserve 90-degree
    sharp edges, emit 100% quads, and produce a closed manifold with accurate volume."""
    cube = P.box((0.08, 0.08, 0.08), center=(0.0, 0.0, 0.04))
    # 80 mm cube with 1.25 mm voxels -> ~72^3 virtual domain -> ~10x10x10 bricks
    grid = S.mesh_to_sparse_sdf(cube, voxel_size=0.00125, band_voxels=2)
    stats = grid.memory_stats()
    assert stats["n_bricks"] > 0
    assert stats["sparsity_ratio"] < 0.70  # sparse narrow-band saves bricks vs dense
    assert stats["effective_resolution"] >= 64

    # High-res sparsity test on a larger virtual grid (160^3+)
    big_cube = P.box((0.20, 0.20, 0.20), center=(0.0, 0.0, 0.10))
    big_grid = S.mesh_to_sparse_sdf(big_cube, voxel_size=0.00125, band_voxels=2)
    big_stats = big_grid.memory_stats()
    assert big_stats["effective_resolution"] >= 160
    assert big_stats["sparsity_ratio"] < 0.38  # > 62% memory saved vs dense grid!

    res = S.dual_contour_extract(grid, qef_lambda=0.02, sharp_angle_deg=35.0)
    mesh = res["mesh"]
    topo = topology(mesh)
    assert topo["closed"], f"DC cube must be watertight, got {topo}"
    assert topo["non_manifold_edges"] == 0
    assert res["quads"]["stats"]["quad_ratio"] == 1.0
    assert res["info"]["sharp_preserved"] is True
    assert res["info"]["n_creases"] >= 12
    assert res["quad_mesh"] is not None

    # Exact volume check: 0.08^3 = 5.12e-4 m^3 (within 2.5% despite coarse 1.25mm voxel!)
    expected_vol = 0.08 ** 3
    rel_err = abs(mesh.volume() - expected_vol) / expected_vol
    assert rel_err < 0.03, f"DC cube volume drift too large: {rel_err:.4%}"

    # Verify sharp corner preservation: bounding box shouldn't shrink/round dramatically
    bb = mesh.bbox()
    for axis_sz in bb["size"]:
        assert abs(axis_sz - 0.08) < 0.0025, f"Sharp cube shrunk to {axis_sz*1e3:.2f} mm"


def test_curve_carve_accurate_groove_depth():
    """Carving a 2.5mm deep V-groove across the top face of a slab should lower
    the surface near the groove center by ~2.5mm while keeping outer top flat."""
    slab = P.box((0.06, 0.04, 0.02), center=(0.0, 0.0, 0.01))
    ops = [
        {
            "op": "curve_carve",
            "points": [[-0.022, 0.0, 0.02], [0.0, 0.0, 0.02], [0.022, 0.0, 0.02]],
            "width": 0.008,
            "depth": 0.0025,
            "profile": "v_groove",
            "taper_start": 0.1,
            "taper_end": 0.1,
        }
    ]
    res = S.sculpt_mesh_roi(slab, ops, voxel_size=0.0012)
    mesh = res["mesh"]
    assert topology(mesh)["closed"]

    verts = mesh.verts
    # Top surface points near groove center (|x| < 8mm, |y| < 1.5mm, z > 13mm)
    groove_pts = verts[(np.abs(verts[:, 0]) < 0.008) & (np.abs(verts[:, 1]) < 0.0015) & (verts[:, 2] > 0.013)]
    assert len(groove_pts) > 0
    min_groove_z = float(groove_pts[:, 2].min())
    measured_depth_mm = (0.02 - min_groove_z) * 1000.0
    assert 1.5 <= measured_depth_mm <= 3.5, f"Expected ~2.5mm groove depth, got {measured_depth_mm:.2f} mm"

    # Untouched flank (|y| > 10mm, z > 15mm) remains at z ~= 20mm
    flank_pts = verts[(np.abs(verts[:, 0]) < 0.015) & (np.abs(verts[:, 1]) > 0.010) & (verts[:, 2] > 0.015)]
    assert len(flank_pts) > 0
    assert abs(float(np.median(flank_pts[:, 2])) - 0.02) < 0.001


def test_smooth_union_clay_pinch_smooth_and_procedural_worley():
    """Exercise smooth_union, clay_blob, pinch_crease, local_smooth, and worley procedural_micro."""
    base = P.box((0.04, 0.04, 0.02), center=(0.0, 0.0, 0.01))
    ops = [
        {
            "op": "smooth_union",
            "target": {"primitive": "sphere", "center": [0.0, 0.0, 0.022], "radius": 0.010},
            "blend": 0.004,
        },
        {
            "op": "clay_blob",
            "center": [0.012, 0.0, 0.020],
            "radii": [0.006, 0.005, 0.005],
            "strength": 0.003,
        },
        {
            "op": "pinch_crease",
            "points": [[-0.014, -0.012, 0.020], [0.014, -0.012, 0.020]],
            "width": 0.006,
            "strength": 0.0015,
        },
        {
            "op": "procedural_micro",
            "pattern": "worley",
            "amplitude": 0.001,
            "wavelength": 0.006,
            "seed": 7,
            "mask": {"bbox": [[-0.018, 0.004, 0.012], [0.018, 0.018, 0.025]]},
        },
        {
            "op": "local_smooth",
            "iterations": 2,
            "strength": 0.3,
            "center": [0.0, 0.0, 0.022],
            "radius": 0.015,
        },
    ]
    res = S.sculpt_mesh_roi(base, ops, voxel_size=0.0015)
    mesh = res["mesh"]
    assert topology(mesh)["closed"]
    # Volume should have grown significantly from smooth_union sphere + clay_blob
    assert mesh.volume() > base.volume() * 1.05
    assert mesh.bbox()["max"][2] > 0.028


def test_relief_2d_tangent_frame_projection():
    """Project a 2D bullseye heightmap onto the top face via relief_2d."""
    slab = P.box((0.05, 0.05, 0.016), center=(0.0, 0.0, 0.008))
    yy, xx = np.mgrid[-1:1:32j, -1:1:32j]
    r = np.hypot(xx, yy)
    hmap = np.exp(-((r - 0.0) / 0.35) ** 2)  # central dome +1
    ops = [
        {
            "op": "relief_2d",
            "heightmap": hmap,
            "mapping": "tangent_frame",
            "origin": [0.0, 0.0, 0.016],
            "u_axis": [1.0, 0.0, 0.0],
            "v_axis": [0.0, 1.0, 0.0],
            "normal": [0.0, 0.0, 1.0],
            "size_u": 0.036,
            "size_v": 0.036,
            "depth": 0.003,
            "edge_falloff": 0.15,
        }
    ]
    res = S.sculpt_mesh_roi(slab, ops, voxel_size=0.0014)
    mesh = res["mesh"]
    assert topology(mesh)["closed"]
    assert mesh.bbox()["max"][2] > 0.0178  # lifted by ~2-3mm at center


def test_freeze_mask_protects_assembly_port_from_heavy_sculpt():
    """Heavy sculpting overlapping a frozen port must keep port drift < 1 voxel
    while unconstrained areas deform by > 3mm."""
    slab = P.box((0.06, 0.04, 0.02), center=(0.0, 0.0, 0.01))
    freeze_ports = [
        {
            "id": "mount_boss",
            "origin": [-0.015, 0.0, 0.02],
            "axis": [0.0, 0.0, 1.0],
            "radius": 0.008,
            "height": 0.008,
            "falloff": 0.004,
        }
    ]
    # Huge clay blob covering BOTH the frozen port (-15mm) and free zone (+15mm)
    ops = [
        {
            "op": "clay_blob",
            "center": [-0.015, 0.0, 0.02],
            "radius": 0.015,
            "strength": 0.006,
        },
        {
            "op": "clay_blob",
            "center": [+0.015, 0.0, 0.02],
            "radius": 0.012,
            "strength": 0.006,
        },
    ]
    res = S.sculpt_mesh_roi(
        slab, ops, voxel_size=0.0014, freeze_ports=freeze_ports, port_tol_m=0.0012
    )
    mesh = res["mesh"]
    assert topology(mesh)["closed"]

    drift = res["port_drift"]
    assert drift["passed"] is True, f"Port drifted under freeze mask: {drift}"
    assert drift["max_drift_mm"] < 1.2

    # Unconstrained side (+15mm) must actually rise by > 3.0 mm (analytical Wendland root ~3.43 mm)!
    free_pts = mesh.verts[(mesh.verts[:, 0] > 0.010) & (mesh.verts[:, 0] < 0.020) & (np.abs(mesh.verts[:, 1]) < 0.005)]
    assert len(free_pts) > 0
    assert float(free_pts[:, 2].max()) > 0.0230


def test_local_roi_sculpt_stitches_watertight_leaving_outside_intact():
    """Local ROI sculpting only refines inside roi_bbox and stitches watertight back to base_mesh."""
    bar = P.box((0.12, 0.04, 0.02), center=(0.0, 0.0, 0.01))
    roi_bbox = [[-0.020, -0.018, 0.002], [0.020, 0.018, 0.024]]
    ops = [
        {
            "op": "clay_blob",
            "center": [0.0, 0.0, 0.020],
            "radius": 0.010,
            "strength": 0.004,
        }
    ]
    res = S.sculpt_mesh_roi(bar, ops, voxel_size=0.0015, roi_bbox=roi_bbox)
    mesh = res["mesh"]
    assert res["info"]["roi_mode"] is True
    assert res["info"]["roi_stitched"] is True
    topo = topology(mesh)
    assert topo["closed"], f"ROI stitched mesh not watertight: {topo}"
    assert topo["non_manifold_edges"] == 0
    # Outer length along X must remain exact 120mm
    assert abs(mesh.bbox()["size"][0] - 0.12) < 1e-4
    # Center sculpted bump rises above 20mm
    assert mesh.bbox()["max"][2] > 0.0225


def test_sculpt_budget_and_invalid_op_errors():
    """Budget exceedance and bad ops fail closed with actionable AttaError."""
    cube = P.box((0.10, 0.10, 0.10), center=(0.0, 0.0, 0.05))
    with pytest.raises(AttaError) as exc_info:
        S.mesh_to_sparse_sdf(cube, voxel_size=0.0005, max_bricks=5)
    assert exc_info.value.code == "sculpt_budget"

    grid = S.mesh_to_sparse_sdf(cube, voxel_size=0.005)
    with pytest.raises(AttaError) as exc_op:
        S.apply_sculpt_op(grid, {"op": "magic_wand"})
    assert exc_op.value.code == "bad_arg"


def test_semantic_tag_smooth_diffusion_across_smooth_union_and_obj_groups(tmp_path):
    """smooth_union with tag='spines' must smoothly diffuse [0..1] weights across
    the fillet root (mimicking mesosoma_body + mesosoma_spines), populate
    QuadMesh.weights & face_tags, and export real 'g' groups in OBJ."""
    body = P.sphere(0.014, center=(0.0, 0.0, 0.0))
    ops = [
        {
            "op": "smooth_union",
            "target": {
                "primitive": "cone",
                "center": [0.0, 0.0, 0.019],
                "r_bottom": 0.0055,
                "r_top": 0.0008,
                "height": 0.016,
            },
            "blend": 0.004,
            "tag": "spines",
        },
        {
            "op": "curve_carve",
            "points": [[-0.010, -0.008, 0.0], [0.0, -0.014, 0.0], [0.010, -0.008, 0.0]],
            "width": 0.004,
            "depth": 0.0015,
            "tag": "suture",
        },
    ]
    res = S.sculpt_mesh_roi(body, ops, voxel_size=0.0012, base_tag="mesosoma_body")
    mesh = res["mesh"]
    qm = res["quad_mesh"]
    assert topology(mesh)["closed"]
    assert qm is not None
    assert "spines" in qm.weights and "mesosoma_body" in qm.weights and "suture" in qm.weights

    v = qm.verts
    w_sp = qm.weights["spines"]
    w_bd = qm.weights["mesosoma_body"]
    # Tip of spine (z > 0.022) must have spine weight near 1.0 and body weight near 0.0
    tip_mask = v[:, 2] > 0.022
    assert tip_mask.any()
    assert float(w_sp[tip_mask].mean()) > 0.90
    assert float(w_bd[tip_mask].mean()) < 0.10

    # Far bottom of body (z < -0.006) must have spine weight ~0.0 and body weight ~1.0
    bot_mask = v[:, 2] < -0.006
    assert bot_mask.any()
    assert float(w_sp[bot_mask].max()) < 0.05
    assert float(w_bd[bot_mask].min()) > 0.90

    # Smooth fillet transition band must have genuine intermediate weights in (0.15, 0.85)
    mid_mask = (w_sp > 0.15) & (w_sp < 0.85)
    assert int(mid_mask.sum()) >= 10, "expected smooth C1 transition band across smooth_union fillet"

    # Dominant face_tags and OBJ export groups
    assert qm.face_tags is not None and len(qm.face_tags) == len(qm.faces)
    assert "spines" in set(qm.face_tags) and "mesosoma_body" in set(qm.face_tags)
    obj_path = tmp_path / "thorax_tagged.obj"
    qm.export_obj(obj_path)
    obj_txt = obj_path.read_text(encoding="utf-8")
    assert "g mesosoma_body" in obj_txt
    assert "g spines" in obj_txt


def test_narrow_grooves_watertight_zero_self_intersection_and_tangential_fairing():
    """Twin narrow V-grooves must extract watertight with zero self-intersections,
    and tangential fairing must improve quad regularity on curved organic forms
    with zero shrinkage."""
    from atta import metrology

    slab = P.box((0.04, 0.04, 0.02), center=(0.0, 0.0, 0.01))
    ops = [
        {
            "op": "curve_carve",
            "points": [[-0.014, -0.003, 0.02], [0.014, -0.003, 0.02]],
            "width": 0.003,
            "depth": 0.0022,
            "profile": "v_groove",
        },
        {
            "op": "curve_carve",
            "points": [[-0.014, +0.003, 0.02], [0.014, +0.003, 0.02]],
            "width": 0.003,
            "depth": 0.0022,
            "profile": "v_groove",
        },
    ]
    res = S.sculpt_mesh_roi(slab, ops, voxel_size=0.001, post_smooth_iters=2)
    mesh = res["mesh"]
    topo = topology(mesh)
    assert topo["closed"] is True
    assert topo["boundary_edges"] == 0
    assert topo["non_manifold_edges"] == 0
    met = metrology.measure(mesh, self_intersect=True)
    assert met["self_intersection"]["self_intersection_ratio"] == 0.0

    # Pure tangential fairing reduces quad aspect ratio on curved organic ellipsoid
    ell = P.sphere(0.025).transform(scale=(1.4, 1.0, 0.75))
    grid = S.mesh_to_sparse_sdf(ell, voxel_size=0.0016, band_voxels=3)
    raw = S.dual_contour_extract(grid, post_smooth_iters=0)
    faired = S.dual_contour_extract(grid, post_smooth_iters=3)

    def _p95_aspect(res_dc):
        q = np.asarray(res_dc["quads"]["faces"], dtype=np.int64)
        v = res_dc["quads"]["verts"]
        e01 = np.linalg.norm(v[q[:, 1]] - v[q[:, 0]], axis=1)
        e12 = np.linalg.norm(v[q[:, 2]] - v[q[:, 1]], axis=1)
        e23 = np.linalg.norm(v[q[:, 3]] - v[q[:, 2]], axis=1)
        e30 = np.linalg.norm(v[q[:, 0]] - v[q[:, 3]], axis=1)
        emax = np.maximum(np.maximum(e01, e12), np.maximum(e23, e30))
        emin = np.maximum(np.minimum(np.minimum(e01, e12), np.minimum(e23, e30)), 1e-12)
        return float(np.percentile(emax / emin, 95))

    assert _p95_aspect(faired) < _p95_aspect(raw)
    assert abs(faired["mesh"].volume() - raw["mesh"].volume()) / raw["mesh"].volume() < 0.005
