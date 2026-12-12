"""Regression tests for intrinsic scans, rasterization and ray intervals."""

import numpy as np
import pytest
from scipy import ndimage
from scipy.spatial.transform import Rotation

from atta import mesh as M, perception_micro as micro, perception_pheromone as pheromone
from atta import perception_xray as xray, primitives as P
from atta._raster import depth_winners, expanded_indices
from atta.core import preview


def test_closed_tetrahedron_counts_each_graph_edge_once():
    # Every vertex pair is a mesh edge with two incident faces.
    mesh = M.Mesh(np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) * .001,
                  [[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]])
    scan = pheromone.geodesic_diffusion(mesh)
    assert scan["geodesic_diameter_mm"] == 2.83
    assert scan["tortuosity"] == 1
    assert not scan["thin_fold_hotspots"]


def test_euler_void_counts_and_voxel_parity():
    mask = np.ones((8, 17), dtype=bool)
    mask[:, 8] = False
    mask[1:4, 1:4] = mask[2, 6] = False
    mask[1:3, 10:12] = mask[4:6, 12:14] = False
    labels, count = ndimage.label(mask, structure=np.ones((3, 3)))
    np.testing.assert_array_equal(pheromone._slice_holes(labels, count)[1:], [1, 2])

    outer = P.box([.04] * 3)
    inner = P.box([.02] * 3)
    occ, _, _ = pheromone.voxelize_mesh(
        M.concat([outer, M.Mesh(inner.verts, inner.faces[:, ::-1])]), max_dim=24)
    assert occ[12, 12, 0] and occ[12, 12, -1] and not occ[12, 12, 12]


def test_intrinsic_log_is_exact_on_a_plane_under_retriangulation():
    v = np.array([[0., 0., 0], [.03, 0., 0], [.03, .02, 0], [0., .02, 0]])
    origin = np.array([.018, .007, 0])
    for f in ([[0, 1, 2], [0, 2, 3]], [[0, 1, 3], [1, 2, 3]]):
        mesh = M.Mesh(v, f)
        # The second plane is closer than many vertices on the first.
        both = M.concat([mesh, mesh.transform(translate=(0, 0, .0001))])
        d = micro.compute_discrete_exp_map(both, origin, .03)
        np.testing.assert_array_equal(d["roi_vert_ids"], np.arange(4))
        np.testing.assert_allclose(d["uv"], (v - origin)[:, :2], atol=1e-12)
        np.testing.assert_allclose(d["geo_dist"], np.linalg.norm(d["uv"], axis=1))


def test_vector_heat_rotates_with_frame_and_tracks_spherical_distance():
    sphere = P.sphere(.025, segments=64, rings=32)
    center = np.array([.025, 0., 0.])
    rot = Rotation.from_rotvec([.34, -.73, 1.1]).as_matrix()
    a = micro.compute_discrete_exp_map(sphere, center, .01)
    b = micro.compute_discrete_exp_map(M.Mesh(sphere.verts @ rot.T, sphere.faces),
                                       rot @ center, .01, up_hint=rot[:, 2])
    np.testing.assert_array_equal(a["roi_vert_ids"], b["roi_vert_ids"])
    np.testing.assert_allclose(a["uv"], b["uv"], atol=1e-11)
    np.testing.assert_allclose(a["t_u"] @ rot.T, b["t_u"], atol=1e-10)
    np.testing.assert_allclose(np.cross(a["t_u"], a["t_v"]), a["normals"], atol=1e-12)
    points = sphere.verts[a["roi_vert_ids"]]
    exact = .025 * np.arccos(np.clip(points[:, 0] / .025, -1, 1))
    np.testing.assert_allclose(a["geo_dist"], exact, atol=.0005)


def test_crease_and_distinct_near_coincident_sections():
    mesh = M.Mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
                  [[0, 1, 2], [1, 0, 3]])
    fn, _, corners = preview._face_and_corner_normals(mesh.verts, mesh.faces, 45)
    np.testing.assert_allclose(corners, np.repeat(fn[:, None], 3, axis=1))
    np.testing.assert_array_equal(micro._compute_corner_normals(mesh.verts, mesh.faces), corners)

    outer = P.box([.02] * 3)
    inner = P.box([.02 - 1e-8] * 3)
    cut = micro.laser_profile(M.concat([outer, inner]), origin=(0, 0, 0), normal=(0, 0, 1))
    assert cut["n_polylines"] == 2
    assert cut["g1_break_count"] == 8


def test_packed_depth_signed_order_ties_and_large_chunks():
    counts = np.array([0, 4, 0, 15, 0, 1])
    ids, offsets = map(np.concatenate, zip(*expanded_indices(counts, 3)))
    np.testing.assert_array_equal(ids, np.repeat(np.arange(len(counts)), counts))
    np.testing.assert_array_equal(offsets, np.hstack([np.arange(x) for x in counts]))
    keys = np.zeros(3, dtype=np.uint64)
    p = np.array([0, 1, 0, 0, 1, 2, 2])
    z = np.array([-4., 3., -1., -1., -3., .0, -.1])
    np.testing.assert_array_equal(depth_winners(keys, p, z), [1, 3, 5])
    np.testing.assert_array_equal(depth_winners(keys, p[:3], [-2., 3., -1.]), [1, 2])


def test_preview_open_shell_and_scanline_depth():
    box = P.box([.02] * 3)
    shell = M.Mesh(box.verts, box.faces[:-1])
    assert not preview._collect_scene(shell, None)["cull_backfaces"]
    assert preview._collect_scene(box, None)["cull_backfaces"]
    # Two slivers of opposite winding plus coincident small triangles.
    xy = np.array([[-24., -20.], [24., 20.], [23., 16.],
                   [24., 20.], [-24., -20.], [-23., -16.],
                   [-2, -2], [2, -2], [0, 2], [-2, -2], [2, -2], [0, 2]])
    v = np.column_stack((xy, np.repeat([-2., -1., 1., 1.], 3)))
    f = np.arange(12).reshape(-1, 3)
    rast = preview._rasterize_view(v, f, np.zeros(3), *preview._camera_basis("top"),
                                   64, 64, scale_override=1., cull_backfaces=False)
    y, x = np.indices((64, 64))
    expected = np.full((64, 64), -np.inf)
    for tri in f:
        a, b, c = xy[tri]
        coeff = np.linalg.inv(np.column_stack((b - a, c - a)))
        u, w = coeff @ (np.stack((x + .5 - 32, 32 - (y + .5))).reshape(2, -1) - a[:, None])
        inside = (u >= -1e-5) & (w >= -1e-5) & (u + w <= 1.00001)
        expected.flat[np.flatnonzero(inside)] = v[tri[0], 2]
    np.testing.assert_array_equal(rast["zbuf"], expected)
    assert np.all(rast["tribuf"][expected == 1] == 3)
    g = micro._rasterize_gbuffer(v, f, np.zeros((4, 3)), *np.eye(3), 64, cull_backfaces=False)
    assert not (g["tri"] == 2).any() and (g["tri"] == 3).any()


def test_interval_parity_front_reduction_and_braille_padding():
    pix = np.array([0, 0, 0, 1, 2, 2, 2, 2])
    w = np.array([0., 1e-9, .1, 1., -1., -.9, .2, .4])
    nd = np.array([-1, -1, 1, 1, -1, 1, -1, 1])
    p, a, b = xray._intervals(pix, w, nd)
    np.testing.assert_array_equal(p, [0, 2, 2])
    np.testing.assert_allclose(b - a, [.1, .1, .2])
    bits = np.zeros((5, 3), dtype=bool)
    bits[3, 1] = bits[4, 2] = True
    assert xray._braille_lines(bits) == [chr(0x2880) + " ", " " + chr(0x2801)]

    args = (*xray._prepare_mesh_arrays(P.box([.01] * 3)), *xray._camera_frame("iso"),
            -.01, .01, -.01, .01, 11, 9)
    hits = xray._rasterize_abuffer(*args)
    first = np.flatnonzero(np.diff(hits[0], prepend=-1))
    front = xray._rasterize_abuffer(*args, chunk_pairs=7, front_only=True)
    for actual, full in zip(front, hits):
        np.testing.assert_allclose(actual, full[first])


def test_assembly_sweep_reports_nested_collisions_and_unobstructed_gaps():
    parts = {key: P.box([.01, depth, .01], center=(0, y, 0)) for key, depth, y in
             [("a", .01, 0), ("b", .005, 0), ("c", .002, 0), ("d", .01, .015)]}
    scan = xray.scan_assembly_xray(parts, width=16)
    pairs = {tuple(pair["pair"]): pair for pair in scan["pairs"]}
    assert pairs["a", "c"]["overlap_max_mm"] == pytest.approx(2)
    assert pairs["b", "c"]["overlap_pixels"] == scan["telemetry"]["hit_pixels"]
    assert pairs["a", "d"]["ray_gap_min_mm"] == pytest.approx(5)
    assert ("b", "d") not in pairs
