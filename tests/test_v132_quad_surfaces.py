# -*- coding: utf-8 -*-
"""Comprehensive tests for Atta 1.3.2beta Module A:
QuadMesh, DeRose semi-sharp Catmull-Clark, Bicubic Hermite Coons,
Cubic Gordon, loft_spline, curve_network_surface, adaptive NURBS & patch stitching.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from atta import nurbs as N
from atta import primitives as P
from atta import subdiv as SD
from atta import surfaces as S
from atta.errors import AttaError
from atta.mesh import Mesh, area, topology, volume
from atta.quadmesh import QuadMesh


# ================================================================ QuadMesh

def test_quadmesh_box_cage_creases_normalization_and_triangulation():
    qm = QuadMesh.box_cage(
        size=[0.1, 0.2, 0.3],
        center=(0.05, -0.02, 0.01),
        creases={(1, 0): 15.0, (2, 3): -2.0, (0, 1): 4.0},
    )
    st = qm.stats()
    assert st["n_verts"] == 8
    assert st["n_faces"] == 6
    assert st["n_quads"] == 6
    assert st["n_tris"] == 0
    assert st["n_ngons"] == 0
    assert st["quad_ratio"] == pytest.approx(1.0)
    assert qm.creases[(0, 1)] == pytest.approx(10.0)  # max(clipped 15, 4) -> 10.0
    assert qm.creases[(2, 3)] == pytest.approx(0.0)   # clipped -2.0 -> 0.0
    assert st["n_creases"] == 1                        # only strictly > 0 counted
    assert qm.face_tags == ["bottom", "top", "front", "back", "left", "right"]

    tri = qm.to_tri_mesh(keep_quad_meta=True)
    assert topology(tri)["closed"] is True
    assert topology(tri)["genus"] == 0
    assert volume(tri) == pytest.approx(0.1 * 0.2 * 0.3, rel=1e-9)
    assert tri.meta["quad_topology"]["quad_ratio"] == pytest.approx(1.0)
    assert tri.meta["_quadmesh"] is qm

    tri_no_meta = qm.to_tri_mesh(keep_quad_meta=False)
    assert "_quadmesh" not in tri_no_meta.meta
    assert "quad_topology" in tri_no_meta.meta


def test_quadmesh_from_grid_open_and_closed_torus():
    # Open 5x4 planar grid
    xs = np.linspace(0.0, 0.2, 5)
    ys = np.linspace(0.0, 0.1, 4)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    grid = np.stack([xx, yy, np.zeros_like(xx)], axis=-1)
    q_open = QuadMesh.from_grid(grid, closed_u=False, closed_v=False)
    st = q_open.stats()
    assert st["n_quads"] == 12
    assert st["quad_ratio"] == pytest.approx(1.0)
    assert st["regular_vert_ratio"] == pytest.approx(1.0)
    assert st["has_uv"] is True
    assert q_open.uvs is not None and np.isfinite(q_open.uvs).all()

    # Closed torus grid (both axes periodic)
    nu, nv = 16, 12
    u = np.linspace(0.0, 2.0 * math.pi, nu, endpoint=False)
    v = np.linspace(0.0, 2.0 * math.pi, nv, endpoint=False)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    R, r = 0.05, 0.015
    t_grid = np.stack([
        (R + r * np.cos(vv)) * np.cos(uu),
        (R + r * np.cos(vv)) * np.sin(uu),
        r * np.sin(vv),
    ], axis=-1)
    q_torus = QuadMesh.from_grid(t_grid, closed_u=True, closed_v=True)
    st_t = q_torus.stats()
    assert st_t["n_quads"] == nu * nv
    assert st_t["quad_ratio"] == pytest.approx(1.0)
    assert st_t["regular_vert_ratio"] == pytest.approx(1.0)
    assert st_t["has_uv"] is True
    # Seam-safe UVs reach 1.0 along both closed axes without wrap distortion.
    assert q_torus.uvs[:, 0].max() == pytest.approx(1.0)
    assert q_torus.uvs[:, 1].max() == pytest.approx(1.0)
    tri_t = q_torus.to_tri_mesh()
    assert topology(tri_t)["closed"] is True
    assert topology(tri_t)["genus"] == 1


def test_quadmesh_from_tri_mesh_recovers_quads_and_creases():
    # Box: 12 triangles -> 6 pure quads + 12 sharp 90° edges
    tri_box = P.box([0.1, 0.15, 0.08])
    qm = QuadMesh.from_tri_mesh(tri_box, crease_angle_deg=35.0, pair_quads=True)
    st = qm.stats()
    assert st["n_quads"] == 6
    assert st["n_tris"] == 0
    assert st["quad_ratio"] == pytest.approx(1.0)
    assert st["n_creases"] == 12
    # Round-trip volume & topology exact
    rt = qm.to_tri_mesh()
    assert topology(rt)["closed"] is True
    assert volume(rt) == pytest.approx(volume(tri_box), rel=1e-9)

    # Multi-cell flat grid: should recover orthogonal rectangles, not skewed parallelograms
    xs = np.linspace(0.0, 0.4, 5)
    ys = np.linspace(0.0, 0.2, 5)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    flat_q = QuadMesh.from_grid(np.stack([xx, yy, np.zeros_like(xx)], axis=-1))
    flat_tri = flat_q.to_tri_mesh(keep_quad_meta=False)
    recovered = QuadMesh.from_tri_mesh(flat_tri, crease_angle_deg=35.0, pair_quads=True)
    assert recovered.stats()["quad_ratio"] == pytest.approx(1.0)
    assert recovered.stats()["n_quads"] == 16
    assert recovered.stats()["n_creases"] == 0

    # pair_quads=False keeps triangles
    tri_only = QuadMesh.from_tri_mesh(tri_box, pair_quads=False)
    assert tri_only.stats()["n_quads"] == 0
    assert tri_only.stats()["n_tris"] == 12


def test_quadmesh_concave_quad_and_ngon_triangulation():
    # Concave dart quad: vertex 2 is pulled inside triangle (0, 1, 3)
    verts = np.array([
        [0.0, 0.0, 0.0],
        [0.1, 0.0, 0.0],
        [0.02, 0.02, 0.0],
        [0.0, 0.1, 0.0],
    ])
    q_dart = QuadMesh(verts=verts, faces=[(0, 1, 2, 3)])
    m_dart = q_dart.to_tri_mesh()
    # Exact dart area = 0.5*0.1*0.02 + 0.5*0.1*0.02 = 0.002 (a folded split would give 0.005 + 0.003 = 0.008)
    assert area(m_dart) == pytest.approx(0.002, rel=1e-9)

    # Regular hexagon n-gon
    ang = np.linspace(0.0, 2.0 * math.pi, 6, endpoint=False)
    hex_v = np.column_stack([0.05 * np.cos(ang), 0.05 * np.sin(ang), np.zeros(6)])
    q_hex = QuadMesh(verts=hex_v, faces=[(0, 1, 2, 3, 4, 5)])
    assert q_hex.stats()["n_ngons"] == 1
    m_hex = q_hex.to_tri_mesh()
    expected_hex_area = 1.5 * math.sqrt(3.0) * 0.05 ** 2
    assert area(m_hex) == pytest.approx(expected_hex_area, rel=1e-9)


def test_quadmesh_box_uv_export_obj_and_weight_transfer(tmp_path):
    qm = QuadMesh.box_cage([0.2, 0.1, 0.1], creases=2.5).compute_box_uv(tile_m=0.1)
    assert qm.stats()["has_uv"] is True
    assert qm.uvs is not None and np.isfinite(qm.uvs).all()

    obj_path = tmp_path / "cage.obj"
    receipt = qm.export_obj(obj_path)
    assert receipt["n_verts"] == 8
    assert receipt["n_faces"] == 6
    assert receipt["n_quads"] == 6
    assert receipt["n_tris"] == 0
    assert receipt["n_creases"] == 12
    assert receipt["has_uv"] is True

    text = obj_path.read_text(encoding="utf-8")
    assert "# atta_crease " in text
    assert "\nvt " in text
    assert "\ng top\n" in text
    face_lines = [ln for ln in text.splitlines() if ln.startswith("f ")]
    assert len(face_lines) == 6
    assert all(len(ln.split()) == 5 for ln in face_lines)  # "f" + 4 v/vt quad tokens

    # Weight transfer via cKDTree
    src_v = np.array([[-0.1, 0.0, 0.0], [0.1, 0.0, 0.0]])
    src_w = {"freeze_ports": np.array([1.0, 0.0])}
    qm_w = qm.transfer_weights_from(src_v, src_w, k=2)
    assert "freeze_ports" in qm_w.stats()["weight_groups"]
    w_arr = qm_w.weights["freeze_ports"]
    # Left vertices (x = -0.1) have higher freeze weight than right vertices (x = +0.1)
    left_mask = qm_w.verts[:, 0] < 0.0
    right_mask = qm_w.verts[:, 0] > 0.0
    assert float(w_arr[left_mask].mean()) > 0.75
    assert float(w_arr[right_mask].mean()) < 0.25


def test_quadmesh_errors_are_actionable():
    with pytest.raises(AttaError) as ei:
        QuadMesh(verts=np.zeros((3, 2)), faces=[(0, 1, 2)])
    assert ei.value.code == "bad_arg" and ei.value.fix

    with pytest.raises(AttaError) as ei:
        QuadMesh.box_cage([0.1, -0.1, 0.1])
    assert ei.value.code == "bad_arg" and ei.value.fix

    with pytest.raises(AttaError) as ei:
        QuadMesh.box_cage(0.1).compute_box_uv(tile_m=0.0)
    assert ei.value.code == "bad_arg" and ei.value.fix


# ================================================================ DeRose Catmull-Clark

def test_catmull_clark_quad_smooth_vs_semisharp_vs_sharp():
    # Smooth cube cage: 6 -> 24 -> 96 -> 384 pure quads, perfect XYZ symmetry
    cage_smooth = QuadMesh.box_cage([0.1, 0.1, 0.1])
    sub_smooth = SD.catmull_clark_quad(cage_smooth, levels=3)
    st_s = sub_smooth.stats()
    assert st_s["n_quads"] == 6 * (4 ** 3)
    assert st_s["n_tris"] == 0
    assert st_s["quad_ratio"] == pytest.approx(1.0)
    assert st_s["regular_vert_ratio"] > 0.95

    m_smooth = sub_smooth.to_tri_mesh()
    assert topology(m_smooth)["closed"] is True
    assert topology(m_smooth)["genus"] == 0
    # Zero diagonal ripple: exact X, Y, Z extents must match to floating-point precision!
    sz = m_smooth.bbox()["size"]
    assert sz[0] == pytest.approx(sz[1], rel=1e-12)
    assert sz[1] == pytest.approx(sz[2], rel=1e-12)

    # Sharp cube cage (w = 5.0 on all 12 edges): corners pinned, exact cube volume preserved!
    cage_sharp = QuadMesh.box_cage([0.1, 0.1, 0.1], creases=5.0)
    sub_sharp1 = SD.catmull_clark_quad(cage_sharp, levels=1)
    assert sub_sharp1.stats()["n_creases"] == 24
    assert all(w == pytest.approx(4.0) for w in sub_sharp1.creases.values())

    sub_sharp3 = SD.catmull_clark_quad(cage_sharp, levels=3)
    assert sub_sharp3.stats()["quad_ratio"] == pytest.approx(1.0)
    assert all(w == pytest.approx(2.0) for w in sub_sharp3.creases.values())
    # All 8 original corner vertices stay pinned within 1e-12 m
    assert np.allclose(sub_sharp3.verts[:8], cage_sharp.verts, atol=1e-12)
    m_sharp = sub_sharp3.to_tri_mesh()
    assert volume(m_sharp) == pytest.approx(0.001, rel=1e-9)

    # Semi-sharp bevel (w = 1.5 on all 12 edges):
    # Level 1 -> child creases = 0.5; Level 2 -> child creases = 0.0; Level 3 -> smooth limit
    cage_semi = QuadMesh.box_cage([0.1, 0.1, 0.1], creases=1.5)
    semi1 = SD.catmull_clark_quad(cage_semi, levels=1)
    assert all(w == pytest.approx(0.5) for w in semi1.creases.values())
    semi2 = SD.catmull_clark_quad(cage_semi, levels=2)
    assert semi2.stats()["n_creases"] == 0
    semi3 = SD.catmull_clark_quad(cage_semi, levels=3)
    m_semi = semi3.to_tri_mesh()
    assert topology(m_semi)["closed"] is True
    # Strictly ordered volumes: smooth < semi-sharp bevel < sharp box
    assert volume(m_smooth) < volume(m_semi) < volume(m_sharp)


def test_catmull_clark_quad_pinned_vertex_uv_weights_and_tags():
    cage = QuadMesh.box_cage([0.1, 0.1, 0.1]).compute_box_uv(tile_m=0.1)
    cage.vertex_creases[0] = 3.0
    cage.weights["freeze_ports"] = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])

    sub = SD.catmull_clark_quad(cage, levels=2)
    assert sub.stats()["quad_ratio"] == pytest.approx(1.0)
    assert sub.stats()["has_uv"] is True
    # Vertex 0 was pinned (3.0 -> 2.0 -> 1.0), opposite vertex 6 smoothed inward
    assert np.allclose(sub.verts[0], cage.verts[0], atol=1e-12)
    assert sub.vertex_creases[0] == pytest.approx(1.0)
    assert np.linalg.norm(sub.verts[6] - cage.verts[6]) > 0.01

    # UVs remain finite and bounded within initial box UV chart extents
    assert sub.uvs is not None and np.isfinite(sub.uvs).all()
    assert sub.uvs[:, 0].min() >= cage.uvs[:, 0].min() - 1e-12
    assert sub.uvs[:, 0].max() <= cage.uvs[:, 0].max() + 1e-12

    # Weights smoothly interpolated and bounded in [0, 1], pinned corner kept at 1.0
    w_sub = sub.weights["freeze_ports"]
    assert len(w_sub) == len(sub.verts)
    assert w_sub[0] == pytest.approx(1.0)
    assert float(w_sub.min()) >= 0.0 and float(w_sub.max()) <= 1.0

    # Face tags propagated: 6 faces * 16 child quads each = 96
    assert sub.face_tags is not None and len(sub.face_tags) == 96
    for tag in ("bottom", "top", "front", "back", "left", "right"):
        assert sub.face_tags.count(tag) == 16


def test_catmull_clark_mesh_api_recovers_quads_and_supports_semisharp():
    tri_box = P.box([0.1, 0.1, 0.1])
    m_smooth = SD.catmull_clark(tri_box, levels=2)
    assert topology(m_smooth)["closed"] is True
    assert "_quadmesh" in m_smooth.meta
    qm_sub = m_smooth.meta["_quadmesh"]
    assert isinstance(qm_sub, QuadMesh)
    assert qm_sub.stats()["quad_ratio"] == pytest.approx(1.0)
    assert qm_sub.stats()["n_quads"] == 96
    # Exact symmetry proves no diagonal triangulation bias between levels!
    sz = m_smooth.bbox()["size"]
    assert sz[0] == pytest.approx(sz[1], rel=1e-12)
    assert sz[1] == pytest.approx(sz[2], rel=1e-12)

    m_semi = SD.catmull_clark(tri_box, levels=2, crease_angle_deg=35.0, crease_weight=1.5)
    m_sharp = SD.catmull_clark(tri_box, levels=2, crease_angle_deg=35.0, crease_weight=5.0)
    assert volume(m_smooth) < volume(m_semi) < volume(m_sharp)
    assert volume(m_sharp) == pytest.approx(0.001, rel=1e-9)


# ================================================================ Surfaces: Coons & Gordon

def test_bicubic_hermite_coons_g1_continuity_across_seam():
    # Two adjacent patches sharing x = 0.1 seam, meeting smoothly with non-zero upward slope dS/dx = [0.1, 0, 0.06]
    n = 17
    s = np.linspace(0.0, 1.0, n)
    t = np.linspace(0.0, 1.0, n)

    # Patch A: x in [0, 0.1], y in [0, 0.1], smooth arch z(x) = 0.03 * sin(pi * x / 0.2)
    xa = 0.1 * s
    za = 0.03 * np.sin(0.5 * math.pi * s)
    # At x = 0.1 (s = 1): dz/ds = 0.03 * (pi/2) * cos(pi/2) = 0 (horizontal apex),
    # or take a tilted cubic profile where dz/dx = 0.4 at x = 0.1!
    # Let z(x) = 0.2 * (x / 0.2) - 0.1 * (x / 0.2)^2  -> smooth parabola over x in [0, 0.2]:
    # At x=0.1: z=0.075, dz/dx = 0.5 -> per unit patch parameter s (dx/ds=0.1): dz/ds = 0.05!
    def z_prof(x):
        u = x / 0.2
        return 0.06 * (u - 0.5 * u * u)

    def dz_ds(x):
        # dx/ds = 0.1 for both Patch A [0,0.1] and Patch B [0.1,0.2]
        u = x / 0.2
        dz_dx = 0.06 * (1.0 - u) / 0.2
        return dz_dx * 0.1

    xa = 0.1 * s
    xb = 0.1 + 0.1 * s
    y_vals = 0.1 * t

    # Add a subtle curved seam along y at x=0.1 to make it truly 3D
    edges_a = [
        np.column_stack([xa, np.zeros(n), z_prof(xa)]),
        np.column_stack([np.full(n, 0.1), y_vals, np.full(n, z_prof(0.1))]),
        np.column_stack([xa[::-1], np.full(n, 0.1), z_prof(xa[::-1])]),
        np.column_stack([np.zeros(n), y_vals[::-1], np.full(n, z_prof(0.0))]),
    ]
    edges_b = [
        np.column_stack([xb, np.zeros(n), z_prof(xb)]),
        np.column_stack([np.full(n, 0.2), y_vals, np.full(n, z_prof(0.2))]),
        np.column_stack([xb[::-1], np.full(n, 0.1), z_prof(xb[::-1])]),
        np.column_stack([np.full(n, 0.1), y_vals[::-1], np.full(n, z_prof(0.1))]),
    ]

    # Match cross-boundary tangent across the shared seam x=0.1 (with a strong upward dome twist!)
    seam_tan = np.array([0.1, 0.0, float(dz_ds(0.1)) + 0.03])
    pa = S.coons(edges_a, 16, 16, tangents={"right": seam_tan})
    pb = S.coons(edges_b, 16, 16, tangents={"left": seam_tan})
    assert pa.meta["coons_mode"] == "bicubic_hermite"

    # Exact boundary interpolation along the seam
    seam_a = pa.verts.reshape(17, 17, 3)[-1]
    seam_b = pb.verts.reshape(17, 17, 3)[0]
    assert np.allclose(seam_a, edges_a[1], atol=1e-12)
    assert np.allclose(seam_b, edges_b[3][::-1], atol=1e-12)

    stitched, report = N.stitch_nurbs_patches([pa, pb], tol=1e-6)
    assert report["n_seams"] == 1
    assert report["max_gap_m"] < 1e-12
    assert report["g1_continuous"] is True
    assert report["max_seam_angle_deg"] < 3.0

    # return_quad returns QuadMesh with UVs
    qa = S.coons(edges_a, 12, 12, tangents={"right": seam_tan}, return_quad=True)
    assert isinstance(qa, QuadMesh)
    assert qa.stats()["quad_ratio"] == pytest.approx(1.0)
    assert qa.stats()["has_uv"] is True


def test_cubic_gordon_exact_curve_interpolation_and_smoothness():
    # 5 u-curves x 5 v-curves on a smooth curved dome z(x, y) = 0.04 * cos(pi*x/0.2) * cos(pi*y/0.2)
    n_pts = 33
    xs = np.linspace(-0.1, 0.1, n_pts)
    ys = np.linspace(-0.1, 0.1, n_pts)
    y_nodes = np.linspace(-0.1, 0.1, 5)
    x_nodes = np.linspace(-0.1, 0.1, 5)

    def dome_z(x, y):
        return 0.04 * np.cos(math.pi * x / 0.2) * np.cos(math.pi * y / 0.2)

    u_curves = [np.column_stack([xs, np.full(n_pts, y), dome_z(xs, y)]) for y in y_nodes]
    v_curves = [np.column_stack([np.full(n_pts, x), ys, dome_z(x, ys)]) for x in x_nodes]

    m_cubic = S.gordon(u_curves, v_curves, u_samples=32, v_samples=32, interpolation="cubic")
    m_lin = S.gordon(u_curves, v_curves, u_samples=32, v_samples=32, interpolation="linear")
    assert m_cubic.meta["interpolation"] == "cubic"
    assert m_lin.meta["interpolation"] == "linear"

    grid_c = m_cubic.verts.reshape(33, 33, 3)
    grid_l = m_lin.verts.reshape(33, 33, 3)

    # Exact interpolation at ALL 5 u-curves (j = 0, 8, 16, 24, 32) and ALL 5 v-curves (i = 0, 8, 16, 24, 32)
    for k, j in enumerate((0, 8, 16, 24, 32)):
        assert np.allclose(grid_c[:, j, :], u_curves[k], atol=1e-10)
    for k, i in enumerate((0, 8, 16, 24, 32)):
        assert np.allclose(grid_c[i, :, :], v_curves[k], atol=1e-10)

    # Measure smoothness (max second-difference jump across interior curve j=16) and accuracy vs analytic dome
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    exact_z = dome_z(xx, yy)
    err_cubic = float(np.max(np.abs(grid_c[:, :, 2] - exact_z)))
    err_lin = float(np.max(np.abs(grid_l[:, :, 2] - exact_z)))
    assert err_cubic < err_lin * 0.25  # Cubic spline is dramatically more accurate & smoother!

    # Curvature smoothness on an INTERIOR column i=12 (between v_curves[1] at i=8 and v_curves[2] at i=16):
    # linear Gordon has sharp C0 ridges (large 3rd-diff curvature jump) along every interior u_curve;
    # cubic Gordon is C2 smooth!
    d2_c = float(np.max(np.abs(np.diff(grid_c[12, :, 2], 2))))
    d2_l = float(np.max(np.abs(np.diff(grid_l[12, :, 2], 2))))
    assert d2_c < d2_l
    d3_c = float(np.max(np.abs(np.diff(grid_c[12, :, 2], 3))))
    d3_l = float(np.max(np.abs(np.diff(grid_l[12, :, 2], 3))))
    assert d3_c < d3_l * 0.25

    # Also test 5 u-curves x 2 boundary v-curves (classic lofted Gordon skin):
    # cubic blending eliminates all interior u-curve creases and gracefully falls back to linear on 2 v-curves.
    m_skin_c = S.gordon(u_curves, [v_curves[0], v_curves[-1]], u_samples=32, v_samples=32, interpolation="cubic")
    m_skin_l = S.gordon(u_curves, [v_curves[0], v_curves[-1]], u_samples=32, v_samples=32, interpolation="linear")
    sc = m_skin_c.verts.reshape(33, 33, 3)
    sl = m_skin_l.verts.reshape(33, 33, 3)
    # Exact interpolation along all 5 u-curves
    for k, j in enumerate((0, 8, 16, 24, 32)):
        assert np.allclose(sc[:, j, :], u_curves[k], atol=1e-10)
    skin_kink_c = float(np.max(np.abs(np.diff(sc[16, :, 2], 2))))
    skin_kink_l = float(np.max(np.abs(np.diff(sl[16, :, 2], 2))))
    assert skin_kink_c < skin_kink_l * 0.25

    # QuadMesh return
    q_g = S.gordon(u_curves, v_curves, u_samples=16, v_samples=16, return_quad=True)
    assert isinstance(q_g, QuadMesh)
    assert q_g.stats()["quad_ratio"] == pytest.approx(1.0)
    assert q_g.stats()["has_uv"] is True


# ================================================================ loft_spline & curve_network_surface

def test_loft_spline_smooth_vase_alignment_and_guide_rails():
    # 4 rings with DIFFERENT vertex counts and rotated start angles!
    specs = [(0.0, 0.03, 16, 0.0), (0.04, 0.05, 24, 0.4), (0.08, 0.025, 20, -0.7), (0.12, 0.04, 24, 1.1)]
    rings = []
    for z, r, n, phase in specs:
        th = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False) + phase
        rings.append(np.column_stack([r * np.cos(th), r * np.sin(th), np.full(n, z)]))

    vase = S.loft_spline(rings, samples_per_seg=6, closed_ring=True, caps=True)
    topo = topology(vase)
    assert topo["closed"] is True
    assert topo["genus"] == 0
    assert volume(vase) > 0.0

    # Compare QuadMesh output with cylindrical UVs
    q_vase = S.loft_spline(rings, samples_per_seg=4, closed_ring=True, caps=False, return_quad=True)
    assert isinstance(q_vase, QuadMesh)
    assert q_vase.stats()["quad_ratio"] == pytest.approx(1.0)
    assert q_vase.stats()["has_uv"] is True

    # Guide rail conforming test: straight 2-ring cylinder deformed by an arched 3D guide rail
    th = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
    r0 = np.column_stack([0.03 * np.cos(th), 0.03 * np.sin(th), np.zeros(24)])
    r1 = np.column_stack([0.03 * np.cos(th), 0.03 * np.sin(th), np.full(24, 0.1)])
    zs = np.linspace(0.0, 0.1, 21)
    # Right rail (+X) bulges outward by +0.02 m at mid-height; left rail (-X) stays straight
    rail_pos_x = np.column_stack([0.03 + 0.02 * np.sin(math.pi * zs / 0.1), np.zeros(21), zs])
    rail_neg_x = np.column_stack([-np.full(21, 0.03), np.zeros(21), zs])

    guided = S.loft_spline([r0, r1], samples_per_seg=10, guide_rails=[rail_pos_x, rail_neg_x])
    assert topology(guided)["closed"] is True
    # Max X must reach 0.03 + 0.02 = 0.05 m (exact conformance to guide rail!)
    assert guided.bbox()["max"][0] == pytest.approx(0.05, abs=1e-4)
    assert guided.bbox()["min"][0] == pytest.approx(-0.03, abs=1e-4)


def test_curve_network_surface_2d_blueprints_and_canopy():
    # Closed 4-rail fuselage from 2D front (XZ) + top (XY) blueprints with pointed nose & tail
    views_fuselage = {
        "front": {
            "top": [[0.0, 0.0], [0.05, 0.025], [0.12, 0.03], [0.20, 0.0]],
            "bottom": [[0.0, 0.0], [0.05, -0.015], [0.12, -0.018], [0.20, 0.0]],
        },
        "top": {
            "left": [[0.0, 0.0], [0.05, -0.02], [0.12, -0.024], [0.20, 0.0]],
            "right": [[0.0, 0.0], [0.05, 0.02], [0.12, 0.024], [0.20, 0.0]],
        },
    }
    shell = S.curve_network_surface(views=views_fuselage, u_samples=24, v_samples=24)
    topo = topology(shell)
    assert topo["closed"] is True
    assert topo["genus"] == 0
    assert volume(shell) > 0.0
    bb = shell.bbox()
    assert bb["min"][0] == pytest.approx(0.0, abs=1e-5)
    assert bb["max"][0] == pytest.approx(0.20, abs=1e-5)
    assert bb["max"][2] >= 0.029
    assert bb["min"][2] <= -0.017
    assert bb["max"][1] >= 0.023
    assert bb["min"][1] <= -0.023

    # QuadMesh output
    q_shell = S.curve_network_surface(views=views_fuselage, u_samples=16, v_samples=16, return_quad=True)
    assert isinstance(q_shell, QuadMesh)
    assert q_shell.stats()["quad_ratio"] == pytest.approx(1.0)
    assert q_shell.stats()["has_uv"] is True

    # Open canopy mode (only front.top + single-sided top.right mirrored -> thickened closed shell)
    views_canopy = {
        "front": {"top": [[0.0, 0.0], [0.05, 0.02], [0.10, 0.0]]},
        "top": {"right": [[0.0, 0.01], [0.05, 0.03], [0.10, 0.01]]},
    }
    canopy_solid = S.curve_network_surface(views=views_canopy, u_samples=16, v_samples=16, thickness=0.002)
    assert topology(canopy_solid)["closed"] is True
    assert volume(canopy_solid) > 0.0


# ================================================================ NURBS adaptive & stitching

def _quarter_cylinder_nurbs(radius=0.03, height=0.05, quadrant=0):
    """Exact rational NURBS quarter-cylinder in quadrant 0..3."""
    ang0 = quadrant * 0.5 * math.pi
    ang1 = ang0 + 0.5 * math.pi
    c0, s0 = math.cos(ang0), math.sin(ang0)
    c1, s1 = math.cos(ang1), math.sin(ang1)
    # Tangent intersection control point for 90-deg rational quadratic arc: (c0+c1, s0+s1) * R
    cp = np.array([
        [[radius * c0, radius * s0, 0.0], [radius * c0, radius * s0, height]],
        [[radius * (c0 + c1), radius * (s0 + s1), 0.0], [radius * (c0 + c1), radius * (s0 + s1), height]],
        [[radius * c1, radius * s1, 0.0], [radius * c1, radius * s1, height]],
    ], dtype=np.float64)
    w = [[1.0, 1.0], [math.sqrt(0.5), math.sqrt(0.5)], [1.0, 1.0]]
    return N.NURBSSurface(cp, degree_u=2, degree_v=1, weights=w)


def test_nurbs_adaptive_tessellate_saves_vertices_and_stays_crack_free():
    # 1. Quarter-cylinder (curved along U, linear along V)
    cyl = _quarter_cylinder_nurbs()
    m_global = N.tessellate(cyl, tolerance=1e-5, adaptive=False)
    m_adapt = N.tessellate(cyl, tolerance=1e-5, adaptive=True)

    assert m_global.meta["nurbs"]["method"] == "knot_span_tensor_grid_global_bisection"
    assert m_adapt.meta["nurbs"]["method"] == "knot_span_tensor_grid_adaptive_bisection"
    assert m_adapt.meta["nurbs"]["target_met"] is True
    assert m_adapt.meta["nurbs"]["sampled_error"] <= 1e-5
    # V-axis is linear, so adaptive keeps ny == 3 while global refined ny -> huge vertex savings!
    assert m_adapt.meta["nurbs"]["grid_shape"][1] == 3
    assert len(m_adapt.verts) < len(m_global.verts) * 0.35

    topo = topology(m_adapt)
    nx, ny = m_adapt.meta["nurbs"]["grid_shape"]
    assert topo["non_manifold_edges"] == 0
    assert topo["inconsistent_winding_edges"] == 0
    assert topo["boundary_edges"] == 2 * (nx + ny - 2)

    # 2. Locally bumped B-spline patch: flat on u in [0, 0.6], curved bump on u in [0.6, 1.0]
    nu, nv = 8, 5
    cp = np.zeros((nu, nv, 3), dtype=np.float64)
    for i in range(nu):
        for j in range(nv):
            cp[i, j, 0] = 0.02 * i
            cp[i, j, 1] = 0.02 * j
    # Localized bump only near high-u, mid-v control points
    cp[6, 2, 2] = 0.015
    cp[7, 2, 2] = 0.008
    bump = N.NURBSSurface(cp, degree_u=3, degree_v=3)
    b_global = N.tessellate(bump, tolerance=5e-5, u_samples=2, v_samples=2, adaptive=False)
    b_adapt = N.tessellate(bump, tolerance=5e-5, u_samples=2, v_samples=2, adaptive=True)
    assert b_adapt.meta["nurbs"]["target_met"] is True
    assert b_adapt.meta["nurbs"]["sampled_error"] <= 5e-5
    assert len(b_adapt.verts) < len(b_global.verts) * 0.75
    topo_b = topology(b_adapt)
    assert topo_b["non_manifold_edges"] == 0
    assert topo_b["inconsistent_winding_edges"] == 0


def test_nurbs_stitch_patches_g1_and_closed_box():
    # 1. Two adjacent quarter-cylinders (smooth G1 seam) — flip second patch to verify auto-orientation!
    p0 = N.tessellate(_quarter_cylinder_nurbs(quadrant=0), tolerance=5e-6, adaptive=True)
    p1 = N.tessellate(_quarter_cylinder_nurbs(quadrant=1), tolerance=5e-6, adaptive=True, flip=True)
    stitched, report = N.stitch_nurbs_patches([p0, p1], tol=1e-6)
    assert report["n_seams"] == 1
    assert report["max_gap_m"] < 1e-12
    assert report["g1_continuous"] is True
    assert report["max_seam_angle_deg"] < 5.0
    assert report["closed"] is False
    topo = topology(stitched)
    assert topo["non_manifold_edges"] == 0
    assert topo["inconsistent_winding_edges"] == 0

    # 2. Six planar NURBS patches forming a closed watertight box (12 sharp 90° seams -> G1 False)
    L = 0.04
    box_cps = [
        # bottom z=0, top z=L
        [[[0, 0, 0], [0, L, 0]], [[L, 0, 0], [L, L, 0]]],
        [[[0, 0, L], [0, L, L]], [[L, 0, L], [L, L, L]]],
        # y=0, y=L
        [[[0, 0, 0], [0, 0, L]], [[L, 0, 0], [L, 0, L]]],
        [[[0, L, 0], [0, L, L]], [[L, L, 0], [L, L, L]]],
        # x=0, x=L
        [[[0, 0, 0], [0, 0, L]], [[0, L, 0], [0, L, L]]],
        [[[L, 0, 0], [L, 0, L]], [[L, L, 0], [L, L, L]]],
    ]
    box_patches = [N.tessellate(N.NURBSSurface(cp), u_samples=3, v_samples=3) for cp in box_cps]
    closed_box, box_rep = N.stitch_nurbs_patches(box_patches, tol=1e-6)
    assert box_rep["closed"] is True
    assert box_rep["n_seams"] == 12
    assert box_rep["max_seam_angle_deg"] == pytest.approx(90.0, abs=1e-6)
    assert box_rep["g1_continuous"] is False
    assert volume(closed_box) == pytest.approx(L ** 3, rel=1e-9)

    # 3. Slight seam gap closed with close_tolerance reports honest nonzero max_gap_m
    p1_shifted = p1.transform(translate=(0.0, 2e-4, 0.0))
    _, gap_rep = N.stitch_nurbs_patches([p0, p1_shifted], tol=1e-6, close_tolerance=5e-4)
    assert gap_rep["n_seams"] == 1
    assert gap_rep["max_gap_m"] == pytest.approx(2e-4, rel=1e-3)

    # 4. Disjoint patches -> 0 seams, g1 False
    p_far = p1.transform(translate=(1.0, 0.0, 0.0))
    _, disj_rep = N.stitch_nurbs_patches([p0, p_far], tol=1e-6)
    assert disj_rep["n_seams"] == 0
    assert disj_rep["g1_continuous"] is False
    assert disj_rep["closed"] is False


def test_catmull_clark_quad_crease_curve_dart_and_boundary_stencils():
    # 1. Open 2x2 planar quad sheet (9 verts, 4 quads):
    # corners (0, 2, 6, 8) pinned; edge mid-boundary verts (1, 3, 5, 7) follow (6*v + b1 + b2)/8;
    # center vert (4) follows smooth interior rule.
    xs = np.array([0.0, 0.1, 0.2])
    ys = np.array([0.0, 0.1, 0.2])
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    zz = np.zeros_like(xx)
    zz[1, 0] = 0.04  # raise boundary mid-vertex (index 3 in ij order: i=1, j=0)
    grid = np.stack([xx, yy, zz], axis=-1)
    q_sheet = QuadMesh.from_grid(grid, closed_u=False, closed_v=False)
    sub_sheet = SD.catmull_clark_quad(q_sheet, levels=1)
    assert sub_sheet.stats()["quad_ratio"] == pytest.approx(1.0)
    assert sub_sheet.stats()["n_quads"] == 16
    # Corner 0=(0,0,0) pinned; boundary mid vert 3=(0.1, 0, 0.04) has neighbors 0=(0,0,0) and 6=(0.2,0,0):
    # (6*0.04 + 0 + 0) / 8 = 0.03!
    assert np.allclose(sub_sheet.verts[0], [0.0, 0.0, 0.0], atol=1e-12)
    assert sub_sheet.verts[3] == pytest.approx([0.1, 0.0, 0.03], abs=1e-12)

    # 2. Crease curve (k_sharp == 2) around the top ring of a box cage:
    # top 4 edges creased (w = 4.0) -> each top corner has k_sharp == 2 -> exact (6*v + u1 + u2)/8!
    cage = QuadMesh.box_cage([0.2, 0.2, 0.2], creases={(4, 5): 4.0, (5, 6): 4.0, (6, 7): 4.0, (7, 4): 4.0})
    sub_ring = SD.catmull_clark_quad(cage, levels=1)
    # Vertex 4 = (-0.1, -0.1, +0.1), crease neighbors 5=(+0.1,-0.1,+0.1) and 7=(-0.1,+0.1,+0.1)
    expected_v4 = (6.0 * cage.verts[4] + cage.verts[5] + cage.verts[7]) / 8.0
    assert np.allclose(sub_ring.verts[4], expected_v4, atol=1e-12)

    # 3. Single dart edge (k_sharp == 1) on a box: vertex uses smooth rule without error
    cage_dart = QuadMesh.box_cage([0.1, 0.1, 0.1], creases={(0, 1): 2.0})
    sub_dart = SD.catmull_clark_quad(cage_dart, levels=2)
    assert sub_dart.stats()["quad_ratio"] == pytest.approx(1.0)
    assert topology(sub_dart.to_tri_mesh())["closed"] is True


def test_loft_spline_smoothness_and_curve_network_direct_3d():
    # Compare longitudinal smoothness of loft_spline vs linear loft on a 4-station hourglass
    th = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
    rings = [
        np.column_stack([r * np.cos(th), r * np.sin(th), np.full(24, z)])
        for z, r in ((0.0, 0.04), (0.04, 0.02), (0.08, 0.05), (0.12, 0.03))
    ]
    q_spl = S.loft_spline(rings, samples_per_seg=8, closed_ring=True, caps=False, return_quad=True)
    # Extract radial profile along theta=0 (col 0)
    radii = np.linalg.norm(q_spl.verts.reshape(-1, 24, 3)[:, 0, :2], axis=1)
    assert len(radii) == 3 * 8 + 1
    # Exact ring interpolation at stations 0, 8, 16, 24
    assert radii[0] == pytest.approx(0.04, abs=1e-12)
    assert radii[8] == pytest.approx(0.02, abs=1e-12)
    assert radii[16] == pytest.approx(0.05, abs=1e-12)
    assert radii[24] == pytest.approx(0.03, abs=1e-12)
    # Smooth curvature: max second difference is small (no sharp corner jumps)
    assert float(np.max(np.abs(np.diff(radii, 2)))) < 0.004

    with pytest.raises(AttaError) as ei:
        S.loft_spline(rings, tension=2.5)
    assert ei.value.code == "bad_arg" and ei.value.fix

    # Direct 3D curve network mode with thickness > 0 (both Mesh and pure-quad QuadMesh!)
    xs = np.linspace(0.0, 0.1, 13)
    ys = np.linspace(0.0, 0.1, 13)
    u_c = [np.column_stack([xs, np.full(13, y), 0.01 * np.sin(math.pi * xs / 0.1)]) for y in (0.0, 0.05, 0.1)]
    v_c = [np.column_stack([np.full(13, x), ys, np.full(13, 0.01 * math.sin(math.pi * x / 0.1))]) for x in (0.0, 0.05, 0.1)]
    solid = S.curve_network_surface(u_curves=u_c, v_curves=v_c, u_samples=12, v_samples=12, thickness=0.003)
    assert topology(solid)["closed"] is True
    assert volume(solid) > 0.0

    q_solid = S.curve_network_surface(u_curves=u_c, v_curves=v_c, u_samples=10, v_samples=10,
                                      thickness=0.003, return_quad=True)
    assert isinstance(q_solid, QuadMesh)
    assert q_solid.stats()["quad_ratio"] == pytest.approx(1.0)
    assert topology(q_solid.to_tri_mesh())["closed"] is True
