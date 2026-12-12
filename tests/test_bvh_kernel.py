# -*- coding: utf-8 -*-
"""Independent geometric oracles and integration checks for the NumPy BVH."""

from __future__ import annotations

import gc
import subprocess
import sys
import time
import weakref

import numpy as np
import pytest

from atta import bvh, metrology, perception_radar as radar, primitives as P
from atta.bvh import MeshBVH, get_bvh
from atta.errors import AttaError
from atta.mesh import Mesh, concat


def test_kernel_keeps_cold_imports_light():
    subprocess.run([sys.executable, "-c", """
import sys
import atta, atta.agent.tools, atta.agent.mcp, atta.bvh
bad = {'scipy', 'trimesh', 'manifold3d', 'build123d', 'ezdxf', 'bpy', 'atta.engine'}
assert not bad.intersection(sys.modules), bad.intersection(sys.modules)
"""], check=True)


def _fillet():
    # A 1 m square and a 0.2 mm quarter round tangent to its lower edge.
    # All seven samples on either large face are far from the query strip.
    plate = Mesh([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
                 [[0, 1, 2], [0, 2, 3]])
    angle = np.linspace(0, np.pi / 2, 161)
    y, z = -0.0002 * np.sin(angle), 0.0002 * (1 - np.cos(angle))
    verts = np.vstack([np.column_stack((np.full_like(y, x), y, z)) for x in (.231, .233)])
    i = np.arange(len(y) - 1)
    j = i + len(y)
    faces = np.vstack((np.column_stack((i, i + 1, j)), np.column_stack((j, i + 1, j + 1))))
    return concat([plate, Mesh(verts, faces)])


def _brute_projection(p, mesh):
    """Project onto every plane and all segments, independently of the BVH."""
    a, b, c = mesh.verts[mesh.faces].transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    plane = p - ((p - a) * normal).sum(axis=1)[:, None] * normal
    inside = np.ones(len(a), dtype=bool)
    candidates = []
    for x, y in ((a, b), (b, c), (c, a)):
        v = y - x
        u = np.clip(((p - x) * v).sum(axis=1) / (v * v).sum(axis=1), 0, 1)
        candidates.append(x + u[:, None] * v)
        inside &= (np.cross(v, plane - x) * normal).sum(axis=1) >= 0
    plane[~inside] = np.inf
    q = np.vstack([plane, *candidates])
    ds = np.linalg.norm(q - p, axis=1)
    i = ds.argmin()
    return ds[i], q[i], i % len(a)


def test_dense_fillet_cannot_hide_a_large_flat_face():
    from atta.perception_micro import closest_points_on_mesh

    m = _fillet()
    rng = np.random.default_rng(881)
    strip = rng.uniform([.2312, .00005, 1e-6], [.2328, .00015, 4e-5], size=(1400, 3))
    assert len(strip) * len(m) > 400_000
    points = np.vstack([strip, rng.uniform([.23, -.0004, 0], [.234, 0, .0004], (24, 3))])
    tree = get_bvh(m)
    d, q, ids, bary = tree.closest_points(points, return_barycentrics=True)
    np.testing.assert_allclose(d[:len(strip)], strip[:, 2], atol=1e-15)
    assert (ids[:len(strip)] == 0).all()
    for i in np.r_[0:20, len(strip):len(points)]:
        dist, pos, face = _brute_projection(points[i], m)
        assert d[i] == pytest.approx(dist, abs=1e-14)
        np.testing.assert_allclose(q[i], pos, atol=1e-14)
        # Multiple triangles can own the same edge projection.
        if i < len(strip):
            assert ids[i] == face
    np.testing.assert_allclose(bary.sum(axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.einsum("ij,ijk->ik", bary, m.verts[m.faces[ids]]), q, atol=1e-14)
    batch = closest_points_on_mesh(points, m)
    np.testing.assert_allclose(batch["distances"], d)
    np.testing.assert_allclose(batch["signed_distances"][:len(strip)], strip[:, 2])
    np.testing.assert_array_equal(batch["face_indices"], ids)
    single = closest_points_on_mesh(points[0], m)
    assert single["face_index"] == 0 and single["distance"] == d[0]
    np.testing.assert_allclose(single["point"], q[0])
    np.testing.assert_allclose(single["bary"], bary[0])


def test_skinny_degenerate_and_coincident_triangles():
    m = Mesh([[0, 0, 0], [1, 0, 0], [1, 1e-12, 0], [2, 0, 0]],
             [[0, 1, 2], [1, 3, 3], [0, 0, 0]])
    tree = MeshBVH(m.verts, m.faces, leaf_size=1)
    d, q, ids, bary = tree.closest_points([[.55, 3e-13, .01], [1.5, .1, 0], [-1, 0, 0]],
                                         return_barycentrics=True)
    np.testing.assert_allclose(bary[0], [.45, .25, .3])
    np.testing.assert_allclose(q[1], [1.5, 0, 0])
    np.testing.assert_allclose(d, [.01, .1, 1])
    np.testing.assert_array_equal(ids, [0, 1, 0])
    repeated = MeshBVH(m.verts, np.tile(m.faces[:1], (137, 1)), leaf_size=8)
    leaves = repeated.left < 0
    assert (repeated.tri_end - repeated.tri_start)[leaves].max() <= 8
    assert repeated.closest_points([.5, 0, 0])[2][0] == 0


def test_cache_checks_mutations_and_releases_buffers(monkeypatch):
    m = P.sphere(.01, segments=20, rings=8)
    monkeypatch.setattr(Mesh, "hash", lambda self: pytest.fail("canonical hash called"))
    tree = get_bvh(m)
    assert get_bvh(m) is tree
    m.verts[23, 1] = 2.0
    edited = get_bvh(m)
    assert edited is not tree and edited.bmax[0, 1] == 2.0
    assert tree.bmax[0, 1] < 1.0
    m.faces[57] = m.faces[57, ::-1]
    changed = get_bvh(m)
    assert changed is not edited
    m.verts = m.verts.copy()
    assert get_bvh(m) is not changed
    ref = weakref.ref(get_bvh(m))
    del m
    gc.collect()
    assert ref() is None


def test_empty_and_invalid_queries():
    tree = get_bvh(concat([]))
    assert tree.raycast_first([[0, 0, 0]], [[0, 0, 1]])[0] == np.inf
    assert all(len(a) == 0 for a in tree.raycast_all([], []))
    assert tree.winding_number([1, 2, 3])[0] == 0
    d, q, ids = tree.closest_points([0, 0, 0])
    assert np.isinf(d[0]) and np.isnan(q).all() and ids[0] == -1
    with pytest.raises(AttaError, match="bad_arg"):
        tree.closest_points([[0, np.nan, 1]])
    with pytest.raises(AttaError, match="bad_arg"):
        tree.raycast_first([[0, 1, 1]], [])


def test_closest_distance_limit_and_box_query(monkeypatch):
    mesh = P.box([2] * 3)
    tree = MeshBVH(mesh, leaf_size=2)
    d, q, ids, weights = tree.closest_points(
        [[1.25, 0, 0], [1.26, 0, 0]], max_dist=.25, return_barycentrics=True)
    assert d[0] == .25 and ids[0] >= 0
    np.testing.assert_allclose(q[0], [1, 0, 0])
    assert np.isinf(d[1]) and ids[1] == -1
    assert np.isnan(q[1]).all() and np.isnan(weights[1]).all()
    assert tree.closest_points([1, 0, 0], max_dist=0)[2][0] == ids[0]
    plane = np.flatnonzero((mesh.verts[mesh.faces, 0] == 1).all(axis=1))
    np.testing.assert_array_equal(np.sort(tree.query_box_triangles([1, 0, 0], [2, .1, .1])), plane)
    with pytest.raises(AttaError):
        tree.closest_points([0, 0, 0], max_dist=-1)
    monkeypatch.setattr(tree, "_expand", lambda *_: pytest.fail("visited a pruned leaf"))
    assert np.isinf(tree.signed_distance([5, 0, 0], max_dist=.25)[0])


def test_pseudonormal_signs_on_faces_edges_corners_and_cavities(monkeypatch):
    inner = P.box([2] * 3)
    mesh = concat([P.box([6] * 3), Mesh(inner.verts, inner.faces[:, ::-1])])
    pts = np.array([[0, 0, 0], [1.2, .3, .5], [1.2, 1.2, .5], [1.2, 1.2, 1.2],
                    [3.5, 0, 0], [3.5, 3.5, 0], [3.5, 3.5, 3.5], [3, 3, 3]])
    expected = [1, -.2, -.2*np.sqrt(2), -.2*np.sqrt(3), .5, .5*np.sqrt(2), .5*np.sqrt(3), 0]
    for faces in (mesh.faces, mesh.faces[:, ::-1]):
        tree = MeshBVH(mesh.verts, faces)
        assert tree.is_closed_manifold
        monkeypatch.setattr(tree, "winding_number", lambda *_: pytest.fail("unneeded winding"))
        np.testing.assert_allclose(tree.signed_distance(pts), expected, atol=1e-15)


def test_open_inconsistent_and_nonmanifold_sign_fallback():
    box = P.box([2] * 3)
    flipped = box.faces.copy()
    flipped[0] = flipped[0, ::-1]
    # Two closed boxes meeting at just one vertex have paired half-edges
    # but the shared vertex has a disconnected link.
    pair = concat([box, P.box([2] * 3, center=(2, 2, 2))])
    i, j = np.flatnonzero((pair.verts == 1).all(axis=1))
    pair.faces[pair.faces == j] = i
    pts = np.array([[0, 0, 0], [.1, .2, .4], [1.2, .3, .1]])
    for mesh in (Mesh(box.verts, box.faces[:-1]), Mesh(box.verts, flipped), pair):
        tree = MeshBVH(mesh)
        assert not tree.is_closed_manifold
        np.testing.assert_array_equal(tree.signed_distance(pts) < 0, tree.is_inside(pts))


def test_brick_samples_match_individual_projections():
    torus = P.torus(.03, .01, seg_major=16, seg_minor=8).transform(rotate_deg=(33, 19, 71))
    tree = MeshBVH(torus)
    keys = np.array([[0, 0, 0], [-1, 1, 0], [1, -1, -1]])
    origin = np.array([.005, -.02, -.01])
    local = np.indices((8, 8, 8)).reshape(3, -1).T
    pts = origin + .002 * (keys[:, None] * 8 + local).reshape(-1, 3)
    d = tree.closest_points(pts)[0]
    expected = np.where(tree.is_inside(pts, np.inf), -d, d)
    expected[d > .012] = np.inf
    got = tree.signed_distance_bricks(origin, .002, keys, 8, max_dist=.012)
    np.testing.assert_allclose(got.ravel(), expected, rtol=0, atol=1e-14)


def _brute_rays(mesh, origins, dirs):
    """Exhaustive Möller-Trumbore with sorted same-facing tie removal."""
    a, b, c = mesh.verts[mesh.faces].transpose(1, 0, 2)
    ab, ac = b - a, c - a
    fn = np.cross(ab, ac)
    fn /= np.linalg.norm(fn, axis=1)[:, None]
    results = []
    for o, d in zip(origins, dirs):
        h = np.cross(d, ac)
        det = (ab * h).sum(axis=1)
        mask = np.abs(det) > 1e-15
        inv = 1 / np.where(mask, det, 1)
        s = o - a
        u = (s * h).sum(axis=1) * inv
        q = np.cross(s, ab)
        v = (q * d).sum(axis=1) * inv
        t = (q * ac).sum(axis=1) * inv
        mask &= (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t >= 1e-9)
        hits = []
        for j in np.flatnonzero(mask)[np.argsort(t[mask])]:
            nd = fn[j] @ d
            if hits and abs(t[j] - hits[-1][0]) < 1e-10 and nd * hits[-1][1] > 0:
                continue
            hits.append((t[j], nd))
        results.append(hits)
    return results


def test_rays_parallel_to_slabs_and_on_the_boundary(monkeypatch):
    m = concat([P.box([2, 2, 2], center=(x, 0, 0)) for x in (-4, 0, 4)])
    tree = MeshBVH(m, leaf_size=3)
    rng = np.random.default_rng(54)
    o = rng.uniform(-2, 2, (70, 3)).tolist()
    d = rng.normal(size=(70, 3)).tolist()
    for axis in range(3):
        for sign in (-1, 1):
            for edge in (-1, 0, 1, 1.001):
                o.append(np.roll([-9 * sign, edge, -1], axis))
                d.append(np.roll([sign, -0.0, 0], axis))
    o, d = np.asarray(o), np.asarray(d)
    reference = _brute_rays(m, o, d)
    # Force splitting of both the ray packet and the expanded leaf products.
    monkeypatch.setattr(bvh, "_PACKET", 13)
    monkeypatch.setattr(bvh, "_PAIR_LIMIT", 19)
    ids, dist, nd = tree.raycast_all(o, d)
    first = tree.raycast_first(o, d)
    for i, expected in enumerate(reference):
        got = np.column_stack((dist[ids == i], nd[ids == i]))
        np.testing.assert_allclose(got, np.array(expected).reshape(-1, 2), atol=1e-12)
        if expected:
            assert first[i] == pytest.approx(expected[0][0])
        else:
            assert np.isinf(first[i])
    assert np.all(ids[1:] >= ids[:-1])


def test_first_hit_limits_and_original_face_normal_filter():
    m = concat([P.box([1, 1, 1], center=(x, 0, 0)) for x in range(0, 20, 2)])
    tree = get_bvh(m)
    o = np.tile([-1.0, 0, .12], (3, 1))
    d = np.tile([1.0, 0, 0], (3, 1))
    fn, _ = metrology._face_normals(m.verts, m.faces)
    fn[12:24] *= -1
    limit = [.49, .5, 10.]
    np.testing.assert_allclose(tree.raycast_first(o, d, t_max=limit), [np.inf, .5, .5])
    fn[:12] = 0
    np.testing.assert_allclose(tree.raycast_first(o, d, normals=fn, min_dot=.8), 2.5)
    a, e1, e2 = metrology._tri_edges(m.verts, m.faces)
    np.testing.assert_allclose(metrology._ray_reduce(o, d, a, e1, e2, normals=fn, min_dot=.8), 2.5)
    np.testing.assert_array_equal(metrology._ray_reduce(o, d, a, e1, e2, mode="count"), [20] * 3)


def test_packet_compaction_and_first_hit_pruning(monkeypatch):
    z = np.arange(128, dtype=float)
    v = np.tile([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], (len(z), 1))
    v[:, 2] = np.repeat(z, 3)
    faces = np.arange(len(v)).reshape(-1, 3)
    tree = MeshBVH(v, faces, leaf_size=4)
    seen = []
    expand = tree._expand

    def record(ids, nodes):
        for ri, ti in expand(ids, nodes):
            seen.extend(ti)
            yield ri, ti

    monkeypatch.setattr(tree, "_expand", record)
    o, d = [[.1, .2, 128]], [[0., 0., -1.]]
    assert tree.raycast_first(o, d)[0] == 1
    assert len(seen) <= tree.leaf_size
    # Many identical hits across leaf chunks should collapse to one echo.
    monkeypatch.setattr(bvh, "_PAIR_LIMIT", 32)
    repeated = MeshBVH(v, np.repeat(faces[-1:], 101, axis=0))
    ids, t, nd = repeated.raycast_all(o, d)
    np.testing.assert_array_equal(ids, [0])
    np.testing.assert_allclose(t, [1.])
    np.testing.assert_allclose(nd, [-1.])
    assert repeated.raycast_count(o, d)[0] == 101


def test_accelerated_wall_thickness_and_unwelded_box_seams():
    outer = P.box([.02] * 3)
    inner = P.box([.016] * 3)
    shell = concat([outer, Mesh(inner.verts, inner.faces[:, ::-1])])
    shells = concat([shell.transform(translate=(i * .03, 0, 0)) for i in range(4)])
    wall = metrology.wall_thickness(shells)
    assert wall["applicable"] and wall["n_hits"] == len(shells) > 64
    assert wall["min_mm"] == pytest.approx(2.0, abs=.05)
    # Like an STL triangle soup, these faces share coordinates only.
    vertices = outer.verts[outer.faces].reshape(-1, 3)
    soup = Mesh(vertices, np.arange(len(vertices)).reshape(-1, 3))
    assert metrology.self_intersection(soup)["intersecting_pairs"] == 0


def _solid_angle(mesh, p):
    rays = mesh.verts[mesh.faces] - p
    rays /= np.linalg.norm(rays, axis=2, keepdims=True)
    a, b, c = rays.transpose(1, 0, 2)
    den = 1 + (a * b + b * c + c * a).sum(axis=1)
    return np.arctan2(np.linalg.det(rays), den).sum() / (2 * np.pi)


@pytest.mark.parametrize("kind", ["convex", "torus", "components", "shell"])
def test_winding_matches_solid_angle_and_parity(kind):
    if kind == "convex":
        m = P.sphere(.02, segments=32, rings=14)
    elif kind == "torus":
        m = P.torus(.025, .006, seg_major=36, seg_minor=18)
    elif kind == "components":
        m = concat([P.sphere(.012, center=(-.02, 0, 0), segments=24, rings=12),
                    P.box([.02] * 3, center=(.02, 0, 0))])
    else:
        inner = P.box([.026] * 3)
        m = concat([P.box([.05] * 3), Mesh(inner.verts, inner.faces[:, ::-1])])
    rng = np.random.default_rng(272)
    points = rng.uniform(-.034, .034, (120, 3))
    points = np.vstack((points, [0, 0, 0], [.024, .002, 0], [-.019, .001, .001]))
    dirs = rng.normal(size=points.shape)
    dirs /= np.linalg.norm(dirs, axis=1)[:, None]
    tree = MeshBVH(m, leaf_size=6)
    exact = np.array([_solid_angle(m, p) for p in points])
    parity = np.array([len(h) % 2 == 1 for h in _brute_rays(m, points, dirs)])
    assert parity.any() and not parity.all()
    fast = tree.winding_number(points)
    np.testing.assert_allclose(tree.winding_number(points, np.inf), exact, atol=2e-12)
    np.testing.assert_allclose(fast, exact, atol=.01)
    np.testing.assert_array_equal(fast > .5, parity)
    np.testing.assert_array_equal(tree.is_inside(points), parity)


def test_multipoles_and_grazing_open_surface():
    m = P.sphere(.03, segments=24, rings=10)
    tree = get_bvh(m)
    a, b, c = m.verts[m.faces].transpose(1, 0, 2)
    normals = .5 * np.cross(b - a, c - a)
    centers = (a + b + c) / 3
    for i in range(len(tree.left)):
        subset = tree.faces_orig_idx[tree.tri_start[i]:tree.tri_end[i]]
        offset = centers[subset] - tree.centroid[i]
        np.testing.assert_allclose(tree.P[i], normals[subset].sum(axis=0), atol=1e-16)
        np.testing.assert_allclose(tree.Q[i], offset.T @ normals[subset], atol=1e-16)
        pts = m.verts[m.faces[subset]]
        assert np.linalg.norm(pts - tree.centroid[i], axis=2).max() <= tree.radius[i] + 1e-16

    box = P.box([2, 2, 2])
    q = np.array([[0, 0, 1 - 1e-10], [0, 0, 1 + 1e-10], [0, 0, 1], [1, 1, 1]])
    w = get_bvh(box).winding_number(q)
    assert np.isfinite(w).all() and w[0] > .99 and w[1] < .01
    assert w[2] == pytest.approx(.5)
    sheet = Mesh(box.verts, box.faces[2:4])
    front, back = get_bvh(sheet).winding_number([[.2, .1, 1.1], [.2, .1, .9]])
    assert -.5 < front < 0 and back == pytest.approx(-front)


def test_self_intersection_world_offset_coplanarity_and_adjacency():
    a = [[0, 0, 0], [.02, 0, 0], [0, .02, 0]]
    b = [[.005, .005, -.001], [.005, .005, .001], [.005, .012, 0]]
    f = [[0, 1, 2], [3, 4, 5]]
    for shift in (0., 1e6):
        m = Mesh(np.array(a + b) + shift, f)
        res = metrology.self_intersection(m)
        assert res["intersecting_pairs"] == res["checked_pairs"] == 1
        assert res["exact"] and res["self_intersection_ratio"] == 1
        assert not metrology.self_intersection(Mesh(m.verts, [[0, 1, 2], [0, 3, 4]]))["checked_pairs"]
    # Coplanar positive area versus a duplicated edge and a tiny strict overlap.
    for dx, expected in ((0.0, 0), (-1e-13, 1)):
        edge = [[.02 + dx, 0, 0], [dx, .02, 0], [.02, .02, 0]]
        assert metrology.self_intersection(Mesh(a + edge, f))["intersecting_pairs"] == expected
    flat = [[0, 0, -1e-18], [.02, 0, 1e-18], [0, .02, 1e-18]]
    assert metrology.self_intersection(Mesh(a + flat, f))["intersecting_pairs"] == 1


def test_dual_traversal_budget_applies_after_adjacency(monkeypatch):
    rng = np.random.default_rng(15)
    m = Mesh(rng.normal(size=(171, 3)), np.arange(171).reshape(-1, 3))
    tri = m.verts[m.faces]
    lo, hi = tri.min(axis=1), tri.max(axis=1)
    overlap = (lo[:, None] <= hi).all(axis=2)
    expected = set(zip(*np.nonzero(np.triu(overlap & overlap.T, 1))))
    monkeypatch.setattr(bvh, "_PACKET", 11)
    monkeypatch.setattr(bvh, "_PAIR_LIMIT", 41)
    pairs = [tuple(sorted(pair)) for a, b in MeshBVH(m, leaf_size=4).overlapping_pairs()
             for pair in zip(a, b)]
    assert len(pairs) == len(expected) and set(pairs) == expected
    full = metrology.self_intersection(m, max_pairs=len(expected))
    assert full["checked_pairs"] == len(expected) and not full["truncated"]
    part = metrology.self_intersection(m, max_pairs=17)
    assert part["checked_pairs"] == 17 and part["truncated"] and not part["exact"]


def test_self_intersection_20k_sphere():
    sphere = P.sphere(.05, segments=322)
    assert len(sphere) == 19964
    start = time.perf_counter()
    result = metrology.self_intersection(sphere)
    elapsed = time.perf_counter() - start
    assert result["intersecting_pairs"] == 0 and result["exact"]
    assert elapsed < .3, f"19,964 faces took {elapsed:.3f}s"


@pytest.mark.parametrize("axis,area", [("x", 600), ("y", 300), ("z", 200)])
def test_box_tomography_all_axes(axis, area):
    m = P.box([.01, .02, .03], center=(1e6, 1e6, 1e6))
    tomo = radar.adaptive_tomography(m, axis=axis)
    assert tomo["max_loops"] == 1 and tomo["max_area_mm2"] == area
    assert all(p["loops"] == 1 and p["area_mm2"] == area for p in tomo["profile"])


def test_torus_and_sub_snap_distance_hollow_tomography():
    torus = P.torus(.025, .005, seg_major=96, seg_minor=32)
    result = radar.adaptive_tomography(torus, n_slices=49)
    annulus = 48 * np.sin(2 * np.pi / 96) * (30**2 - 20**2)
    assert result["max_loops"] == 2
    assert result["max_area_mm2"] == pytest.approx(annulus, abs=.05)
    assert all(row["loops"] == 2 for row in result["profile"])
    # Two loops only 20 microns apart collapse onto the same old 0.1 mm grid.
    outer = P.box([.02] * 3)
    inner = P.box([.01996, .01996, .016])
    hollow = concat([outer, Mesh(inner.verts, inner.faces[:, ::-1])])
    tomo = radar.adaptive_tomography(hollow, n_slices=49)
    assert tomo["max_loops"] == 2 and tomo["max_area_mm2"] == 400
    assert [e["event"] for e in tomo["transitions"]] == [
        "solid_start", "cavity_or_hole_open", "cavity_or_hole_close", "solid_end"]
    assert tomo["transitions"][1]["area_after_mm2"] == pytest.approx(20**2 - 19.96**2, abs=.05)
    # A cut through an open chain cannot enclose a region.
    assert radar._slice_area_and_loops(outer.verts, outer.faces[4:7], None, 2, 0) == (0., 0)
