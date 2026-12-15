"""Form-first modelling, sparse field handoff, symmetry and semantic sculpting."""

from copy import deepcopy

import numpy as np
import pytest

from atta import features, form, sculpt
from atta.errors import AttaError
from atta.families.surface_sculpt_ops import _scale_sculpt_op


def _closed(mesh, components=1):
    topo = mesh.topology()
    assert topo["closed"] and topo["n_components"] == components
    assert topo["boundary_edges"] == topo["non_manifold_edges"] == 0
    assert topo["degenerate_faces"] == topo["inconsistent_winding_edges"] == 0


def _assert_tags(mesh, expected):
    tags = mesh.meta["face_tags"]
    assert isinstance(tags, list) and len(tags) == len(mesh.faces)
    assert all(isinstance(tag, str) for tag in tags)
    assert set(tags) == set(expected)


def _no_resample(*args, **kwargs):
    pytest.fail("unexpected dense grid or triangle resampling")


def _ball(tag=None):
    return form.skeleton_solid([dict(id="center", at=[0, 0, 0], radius=.012, tag=tag)],
                               [], voxel_size=.0015)[0]


def test_legacy_dense_forms_and_neutral_profiles():
    joints = [dict(id="a", at=[0, 0, 0], radius=.010),
              dict(id="b", at=[.03, .005, 0], radius=.006)]
    bone = dict(a="a", b="b")
    original, info = form.skeleton_solid(joints, [bone], blend=.002, resolution=48)
    neutral, same = form.skeleton_solid(
        joints, [dict(bone, profile_scale=[1, 1], roll_deg=45, bulge=0)],
        blend=.002, pose={}, resolution=48, backend="marching_tets")
    assert info == same and info["samples"] == 29187
    np.testing.assert_array_equal(original.verts, neutral.verts)
    np.testing.assert_array_equal(original.faces, neutral.faces)
    views = {"front": {"outline": [[0, 0], [.02, 0], [.02, .02], [0, .02]]}}
    hull, _ = form.silhouette_solid(views, height=.01, resolution=32)
    assert hull.bbox()["size"] == pytest.approx([.02, .01, .02], abs=.0003)
    for mesh in (original, hull):
        _closed(mesh)
        assert "face_tags" not in mesh.meta and "_sparse_sdf" not in mesh.meta


def test_anisotropic_quadratic_profile_and_roll():
    joints = [dict(id="a", at=[0, 0, 0]), dict(id="b", at=[0, 0, .04])]
    bone = dict(a="a", b="b", radius_a=.006, radius_b=.006, profile_scale=[1.8, .7])
    muscle, info = form.skeleton_solid(joints, [dict(bone, bulge=.5)], voxel_size=.001)
    direct, _ = form.skeleton_solid(joints, [dict(bone, radius_mid=.009)], voxel_size=.001)
    rolled, _ = form.skeleton_solid(joints, [dict(bone, radius_mid_mm=9, roll_deg=90)],
                                    backend="sparse_dc", voxel_size_mm=1)
    for mesh in (muscle, direct, rolled):
        _closed(mesh)
    assert info["backend"] == "sparse_dc"
    assert muscle.bbox()["size"] == pytest.approx([.0324, .0126, .052], abs=.0002)
    assert rolled.bbox()["size"] == pytest.approx([.0126, .0324, .052], abs=.0002)
    np.testing.assert_allclose(muscle.verts, direct.verts, atol=1e-12)
    # At t=1/4 the quadratic adds 3/4 of the 3 mm bulge.
    grid = muscle.meta["_sparse_sdf"]
    assert abs(grid.sample([[.00825 * 1.8, 0, .010]])[0]) < .0001


def test_fk_non_origin_pivot_parent_frame_and_unknown_joint():
    joints = [dict(id=jid, at=[x, 0, 0]) for jid, x in
              (("root", .01), ("elbow", .03), ("hand", .05))]
    bones = [dict(a="elbow", b="hand", radius_a=.004, radius_b=.004),
             dict(a="root", b="elbow", radius_a=.004, radius_b=.004)]
    before = deepcopy(joints)
    bent, _ = form.skeleton_solid(joints, bones, voxel_size=.0009,
                                  pose={"elbow": {"rotate_deg": [0, 0, 90]}})
    assert bent.bbox()["min"] == pytest.approx([.006, -.004, -.004], abs=.0002)
    assert bent.bbox()["max"] == pytest.approx([.034, .024, .004], abs=.0002)
    assert bent.centroid() == pytest.approx([.0244, .0056, 0], abs=.0003)
    posed, _ = form.skeleton_solid(joints, bones, voxel_size=.0009, pose={
        "elbow": {"rotate_deg": [0, 0, -90]},
        "root": {"rotate_deg": [0, 0, 90], "translate": [.003, 0, 0]}})
    assert posed.bbox()["max"] == pytest.approx([.037, .024, .004], abs=.0002)
    assert posed.centroid() == pytest.approx([.0186, .0144, 0], abs=.0003)
    assert joints == before
    with pytest.raises(AttaError, match="unknown joint") as exc:
        form.skeleton_solid(joints, bones, pose={"missing": {}})
    assert exc.value.path == "pose.missing"


@pytest.mark.parametrize("backend", ["marching_tets", "sparse_dc"])
def test_exact_triangle_contributors_and_body_fallback(backend):
    joints = [dict(id="a", at=[0, 0, 0], radius=.009),
              dict(id="b", at=[0, 0, .032], radius=.011, tag="head")]
    bone = dict(a="a", b="b", radius_a=.005, radius_b=.005, tag="neck")
    mesh, _ = form.skeleton_solid(joints, [bone], blend=.002, backend=backend, resolution=58)
    _closed(mesh)
    _assert_tags(mesh, {"head", "neck", "body"})
    p = mesh.verts[mesh.faces].mean(axis=1)
    q = p.copy()
    q[:, 2] -= np.clip(q[:, 2], 0, .032)
    distances = [np.linalg.norm(p, axis=1) - .009,
                 np.linalg.norm(p - [0, 0, .032], axis=1) - .011,
                 np.linalg.norm(q, axis=1) - .005]
    expected = np.array(["body", "head", "neck"])[np.argmin(distances, axis=0)]
    np.testing.assert_array_equal(mesh.meta["face_tags"], expected)
    if backend == "sparse_dc":
        grid = mesh.meta["_sparse_sdf"]
        assert isinstance(grid, sculpt.SparseBrickSDF)
        assert set(grid.tag_fields) == {"body", "head", "neck"}


def test_sparse_pruning_skips_empty_space_and_retains_interior_sign(monkeypatch):
    monkeypatch.setattr(form, "_field_grid", _no_resample)
    monkeypatch.setattr(sculpt, "mesh_to_sparse_sdf", _no_resample)
    joints = [dict(id="near", at=[0, 0, 0], radius=.025),
              dict(id="far", at=[5, 7, 8], radius=.006)]
    mesh, info = form.skeleton_solid(joints, [], voxel_size=.001)
    _closed(mesh, components=2)
    grid = mesh.meta["_sparse_sdf"]
    assert grid.memory_stats()["total_virtual_bricks"] > 100_000_000
    assert info["samples"] < 1_000_000 and len(grid.bricks) < 1000
    assert grid.brick_signs[(0, 0, 0)] == -1
    assert (0, 0, 0) not in grid.bricks
    assert grid.sample([[0, 0, 0], [2, 2, 2]]) == pytest.approx([-grid.band_dist, grid.band_dist])


def test_short_steep_taper_does_not_expand_distant_bricks():
    joints = [dict(id="a", at=[0, 0, 0], radius=.020),
              dict(id="b", at=[0, 0, .0001], radius=.005),
              dict(id="c", at=[.08, .08, .08], radius=.008)]
    mesh, info = form.skeleton_solid(joints, [dict(a="a", b="b")], voxel_size=.0015)
    _closed(mesh, components=2)
    assert info["sparse_stats"]["sparsity_ratio"] < .15
    # The tapered bone is fully contained in the first sphere.
    reference, _ = form.skeleton_solid(joints, [], voxel_size=.0015)
    np.testing.assert_array_equal(mesh.verts, reference.verts)
    np.testing.assert_array_equal(mesh.faces, reference.faces)


def _dihedral_p99(mesh):
    edges = np.vstack([mesh.faces[:, [i, (i + 1) % 3]] for i in range(3)])
    u, v = np.sort(edges, axis=1).T
    pairs = np.argsort(u * len(mesh.verts) + v).reshape(-1, 2) % len(mesh.faces)
    a, b, c = mesh.verts[mesh.faces].transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    dots = (n[pairs[:, 0]] * n[pairs[:, 1]]).sum(axis=1)
    return np.percentile(np.degrees(np.arccos(np.clip(dots, -1, 1))), 99)


@pytest.mark.parametrize("rectangular", [False, True])
def test_silhouette_rounds_view_intersections_and_hands_off_field(monkeypatch, rectangular):
    monkeypatch.setattr(form, "_field_grid", _no_resample)
    monkeypatch.setattr(sculpt, "mesh_to_sparse_sdf", _no_resample)
    t = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    outline = ([[-20, -20], [20, -20], [20, 20], [-20, 20]] if rectangular else
               (20 * np.column_stack((np.cos(t), np.sin(t)))).tolist())
    depth = 20 if rectangular else 26
    views = {view: dict(outline_mm=outline, depth_mm=[-depth, depth])
             for view in ("front", "top", "right")}

    def hull(smooth):
        args = dict(views=views, tag="shell", smooth_mm=smooth, voxel_size_mm=1.25,
                    backend="sparse_dc")
        return features.evaluate([dict(id="hull", op="silhouette", args=args)], use_cache=False)

    hard, soft = hull(0), hull(6)
    _closed(hard)
    _closed(soft)
    assert _dihedral_p99(soft) < .65 * _dihedral_p99(hard)
    assert .8 < soft.volume() / hard.volume() < .995
    if rectangular:
        assert soft.bbox()["size"] == pytest.approx([.04] * 3, abs=.0001)
    assert soft.meta["smooth_mm"] == 6
    assert soft.meta["_sparse_sdf"].voxel_size == pytest.approx(.00125)
    _assert_tags(soft, {"shell"})
    painted = sculpt.sculpt_mesh_roi(soft, [dict(op="tag_region", tag="cap",
                                                z_range=[.010, .030])])
    assert painted["info"]["reused_sdf"]
    _assert_tags(painted["mesh"], {"shell", "cap"})
    np.testing.assert_array_equal(soft.verts, painted["mesh"].verts)


def test_posed_creature_graph_symmetry_tags_and_continuous_chaining(monkeypatch):
    from scipy.spatial import cKDTree
    from atta.spec import compile_spec

    monkeypatch.setattr(sculpt, "mesh_to_sparse_sdf", _no_resample)
    monkeypatch.setattr(form, "_field_grid", _no_resample)
    body = dict(id="base", op="skeleton", args={
        "joints": [
            dict(id="hip", at_mm=[0, 0, 0], radius_mm=12, tag="pelvis"),
            dict(id="shoulder", at_mm=[0, 0, 27], radius_mm=12, tag="chest"),
            dict(id="head", at_mm=[0, 0, 48], radius_mm=11, tag="head")],
        "bones": [
            dict(a="hip", b="shoulder", tag="torso", profile_scale=[1.25, .82], radius_mid_mm=14),
            dict(a="shoulder", b="head", tag="neck", radius_a_mm=7, radius_b_mm=6)],
        "pose": {"shoulder": dict(rotate_deg=[-18, 0, 0], translate_mm=[0, 1.5, 0])},
        "backend": "sparse_dc", "voxel_size_mm": 1.2, "blend_mm": 2.5,
    })
    brushes = [
        dict(op="smooth_union", target=dict(primitive="sphere", center=[19, 0, 24], radius=8),
             blend=3, tag="arm"),
        dict(op="curve_carve", points=[[8, -8, 7], [8, -9.8, 14], [8, -8, 21]],
             width=6, depth=2, tag="groove"),
        dict(op="paint_tag", tag="eye", sphere=dict(center=[5, -2, 50], radius=4)),
    ]
    edit = dict(id="sculpt", op="sculpt_field", inputs=["base"],
                args=dict(ops=brushes, reuse_sdf=True, mirror_x=True))
    original = deepcopy([body, edit])
    spec = compile_spec({"schema": "atta.spec/v3", "name": "creature",
                         "model": dict(kind="graph", units="mm", output="sculpt",
                                       features=[body, edit])})
    assert spec["ok"], spec["errors"]
    graph = spec["compiled"]
    mesh = features.evaluate(graph["features"], units=graph["units"], output=graph["output"],
                             use_cache=False)
    assert [body, edit] == original
    _closed(mesh)
    _assert_tags(mesh, {"pelvis", "chest", "torso", "neck", "head", "arm", "groove", "eye"})
    info = mesh.meta["sculpt"]
    assert info["reused_sdf"] and info["mirror_x"] and not info["mirror_y"]
    assert info["sparse_stats"]["voxel_size_mm"] == 1.2
    assert mesh.bbox()["size"][0] == pytest.approx(.054, abs=.0003)
    assert mesh.bbox()["max"][1] == pytest.approx(.0015 + .021 * np.sin(np.deg2rad(18)) + .011,
                                                  abs=.0004)
    errors = cKDTree(mesh.verts).query(mesh.verts * [-1, 1, 1])[0]
    assert errors.max() < 1e-8
    centers = mesh.verts[mesh.faces].mean(axis=1)
    for name in ("arm", "groove", "eye"):
        x = centers[np.asarray(mesh.meta["face_tags"]) == name, 0]
        assert x.min() < -.002 and x.max() > .002

    grid = mesh.meta["_sparse_sdf"]
    again = sculpt.sculpt_mesh_roi(mesh, [dict(op="tag_region", tag="crown",
                                              z_range=[.054, .070])], voxel_size=.0012)
    assert again["info"]["reused_sdf"]
    child = again["mesh"].meta["_sparse_sdf"]
    assert child is not grid and "crown" not in grid.tag_fields
    assert "crown" in again["mesh"].meta["face_tags"]
    np.testing.assert_array_equal(again["mesh"].verts, mesh.verts)
    np.testing.assert_array_equal(again["mesh"].faces, mesh.faces)
    for key in grid.bricks:
        assert not np.shares_memory(child.bricks[key], grid.bricks[key])
        np.testing.assert_array_equal(child.bricks[key], grid.bricks[key])
    for tag, tiles in grid.tag_fields.items():
        assert all(not np.shares_memory(tile, child.tag_fields[tag][k]) for k, tile in tiles.items())


@pytest.mark.parametrize("region", [
    dict(center=[0, 0, 12], radius=5),
    dict(region=dict(box=dict(min=[-4, -4, 9], max=[4, 4, 15]))),
    dict(target=dict(primitive="cylinder", center=[0, 0, 12], axis="y", radius=5, height=9)),
    dict(shape="curve", points=[[-6, 0, 12], [6, 0, 12]], radius=3.5),
    dict(mask=dict(normal_dir=[0, 0, 1], normal_min_dot=.85)),
    dict(z_range=[9, 15]),
])
def test_paint_predicates_preserve_all_distance_samples(region):
    mesh = _ball("skin")
    grid = mesh.meta["_sparse_sdf"]
    before = {k: v.copy() for k, v in grid.bricks.items()}
    raw = dict(op="paint_tag", tag="mark", **region)
    report = sculpt.apply_sculpt_op(grid, _scale_sculpt_op(raw, .001, "brush"))
    assert report["bricks_touched"] > 0
    assert grid.bricks.keys() == before.keys()
    for k, v in before.items():
        np.testing.assert_array_equal(grid.bricks[k], v)
    probes = [[0, 0, .012], [0, 0, -.012]]
    np.testing.assert_allclose(grid.sample_tag("mark", probes), [1, 0], atol=1e-8)
    np.testing.assert_allclose(grid.sample_tag("skin", probes), [0, 1], atol=1e-8)
    result = sculpt.dual_contour_extract(grid)
    _assert_tags(result["mesh"], {"skin", "mark"})
    assert len(result["quad_mesh"].face_tags) == len(result["quad_mesh"].faces)
    np.testing.assert_array_equal(mesh.verts, result["mesh"].verts)


def test_four_way_mirror_world_freeze_and_centred_brush():
    mesh = _ball()
    grid = mesh.meta["_sparse_sdf"]
    center = [.00525, .00525, .01125]
    probes = np.array([[x, y, 1] for x in (1, -1) for y in (1, -1)]) * center
    frozen = sculpt.FreezeMask.from_specs(freeze_spheres=[
        dict(center=probes[2], radius=.005, falloff=0)])
    before = grid.sample(probes)
    assert np.all(before > 0)
    ops = [dict(op="smooth_union", blend=.0015, tag="bump",
                target=dict(primitive="box", center=center, size=[.006, .006, .007])),
           dict(op="tag_region", tag="spot", shape="sphere", center=center, radius=.003)]
    untouched = deepcopy(ops)
    sculpt.apply_sculpt_ops(grid, ops, mirror_x=True, mirror_y=True, freeze_mask=frozen)
    assert ops == untouched
    after = grid.sample(probes)
    assert after[2] == pytest.approx(before[2])
    assert np.all(after[[0, 1, 3]] < 0)
    np.testing.assert_allclose(grid.sample_tag("spot", probes), [1, 1, 0, 1], atol=1e-8)
    _closed(sculpt.dual_contour_extract(grid)["mesh"])

    left = _ball().meta["_sparse_sdf"]
    right = left.clone()
    ops = [dict(op="clay_blob", center=[0, 0, .012], radius=.007, strength=.002)]
    sculpt.apply_sculpt_ops(left, ops)
    sculpt.apply_sculpt_ops(right, ops, mirror_x=True, mirror_y=True)
    for key in left.bricks:
        np.testing.assert_array_equal(left.bricks[key], right.bricks[key])


def test_mirrored_intersection_exposes_coarse_interior_without_a_false_bridge():
    base, _ = form.skeleton_solid([dict(id="center", at=[0, 0, 0], radius=.027)], [],
                                  voxel_size=.001)
    assert base.meta["_sparse_sdf"].brick_signs
    op = dict(op="smooth_intersect", tag="inset",
              target=dict(primitive="sphere", center=[.008, 0, 0], radius=.005))
    mesh = sculpt.sculpt_mesh_roi(base, [op], mirror_x=True)["mesh"]
    _closed(mesh, components=2)
    _assert_tags(mesh, {"inset"})
    assert mesh.bbox()["size"] == pytest.approx([.026, .010, .010], abs=.0002)
    query = [[-.008, 0, 0], [0, 0, 0], [.008, 0, 0]]
    assert (mesh.meta["_sparse_sdf"].sample(query) < 0).tolist() == [True, False, True]


def test_graph_mirror_planes_align_when_resampling_an_ordinary_mesh():
    from scipy.spatial import cKDTree

    box = dict(id="base", op="box", args=dict(size=[44, 33, 21], center=[0, 0, 0]))
    target = dict(primitive="sphere", center=[12, 8, 12], radius=6)
    brush = dict(op="smooth_union", target=target, blend=2, tag="stud")
    args = dict(ops=[brush], mirror_x=True, mirror_y=True, voxel_size=1.3, base_tag="plate")
    edit = dict(id="out", op="sculpt_field", inputs=["base"], args=args)
    mesh = features.evaluate([box, edit], use_cache=False)
    _closed(mesh)
    _assert_tags(mesh, {"plate", "stud"})
    assert not mesh.meta["sculpt"]["reused_sdf"]
    index = cKDTree(mesh.verts)
    for sign in ([-1, 1, 1], [1, -1, 1]):
        assert index.query(mesh.verts * sign)[0].max() < 1e-8


def test_reuse_isolated_from_input_and_fallback_for_stale_or_incompatible_grid(monkeypatch):
    base = _ball("skin")
    source = base.meta["_sparse_sdf"]
    original = {key: tile.copy() for key, tile in source.bricks.items()}
    raw = sculpt.mesh_to_sparse_sdf
    calls = []

    def track(*args, **kwargs):
        calls.append(args[1])
        return raw(*args, **kwargs)

    monkeypatch.setattr(sculpt, "mesh_to_sparse_sdf", track)
    brush = dict(op="inflate", center=[.012, 0, 0], radius=.007, strength=.002, tag="detail")
    result = sculpt.sculpt_mesh_roi(base, [brush])
    assert result["info"]["reused_sdf"] and not calls
    assert result["mesh"].bbox()["max"][0] > base.bbox()["max"][0] + .0005
    assert "detail" not in source.tag_fields
    assert source.bricks.keys() == original.keys()
    for key, tile in original.items():
        np.testing.assert_array_equal(source.bricks[key], tile)

    moved = base.transform(translate=[.04, 0, 0])
    for mesh, kwargs in [(base, dict(reuse_sdf=False, voxel_size=.0015)),
                         (base, dict(voxel_size=.002)),
                         (moved, dict(voxel_size=.0015))]:
        result = sculpt.sculpt_mesh_roi(mesh, [], **kwargs)
        assert not result["info"]["reused_sdf"]
        assert result["mesh"].meta["_sparse_sdf"] is not source
        assert result["mesh"].bbox()["center"] == pytest.approx(mesh.bbox()["center"], abs=.0002)
        _assert_tags(result["mesh"], {"skin"})
    assert calls == [.0015, .002, .0015]


def test_untagged_base_and_legacy_offset_units():
    mesh = _ball()
    out = sculpt.sculpt_mesh_roi(mesh, [dict(op="paint_tag", tag="cap", z_range=[.006, .016])],
                                 base_tag="clay")
    _assert_tags(out["mesh"], {"clay", "cap"})
    for fields in (dict(distance=.0005), dict(distance_mm=.5)):
        op = _scale_sculpt_op(dict(op="morph_offset", **fields), .001, "ops[0]")
        assert op["distance"] == pytest.approx(.0005)


def test_roi_reprojects_tags_after_stitching_without_reusing_a_partial_field():
    views = dict(front=dict(outline=[[-.06, 0], [.06, 0], [.06, .02], [-.06, .02]],
                            depth=[-.02, .02]))
    base, _ = form.silhouette_solid(views, tag="shell", voxel_size=.002)
    roi = [[-.020, -.018, .002], [.020, .018, .024]]
    op = dict(op="paint_tag", tag="mark", center=[0, 0, .02], radius=.014)
    result = sculpt.sculpt_mesh_roi(base, [op], voxel_size=.0015, roi_bbox=roi)
    assert not result["info"]["reused_sdf"] and result["info"]["roi_stitched"]
    mesh = result["mesh"]
    _closed(mesh)
    _assert_tags(mesh, {"shell", "mark"})
    assert "_sparse_sdf" not in mesh.meta
    centers = mesh.verts[mesh.faces].mean(axis=1)
    outside = np.abs(centers[:, 0]) > .020
    assert np.all(np.array(mesh.meta["face_tags"])[outside] == "shell")


def test_mirrored_tapers_and_normal_dependent_strokes_are_order_independent():
    grid = _ball().meta["_sparse_sdf"]
    ops = [
        dict(op="curve_carve", points=[[-.009, 0, .010], [.009, 0, .010]], width=.006,
             depth=.002, taper_start=0, taper_end=.45),
        dict(op="procedural_micro", amplitude=.001,
             mask=dict(center=[.004, .003, .011], radius=.005, normal_dir=[.5, .3, .8])),
        dict(op="relief_2d", mapping="triplanar", heightmap=[[0, .5, 0], [1, -1, .5]], depth=.001),
    ]
    sculpt.apply_sculpt_ops(grid, ops, mirror_x=True, mirror_y=True)
    sites, _ = grid.active_voxel_coords()
    values = grid.values_at_ijk(sites)
    for axis in (0, 1):
        mirror = sites.copy()
        mirror[:, axis] = -1 - mirror[:, axis]
        np.testing.assert_allclose(grid.values_at_ijk(mirror), values, atol=1e-9)


def test_excessive_sparse_resolution_stops_at_the_brick_budget():
    with pytest.raises(AttaError) as exc:
        form.skeleton_solid([dict(id="orb", at=[0, 0, 0], radius=.01)], [], voxel_size=1e-8)
    assert exc.value.code == "sculpt_budget"


@pytest.mark.parametrize("profile", [[1, 0], [-1, 2], [1, np.nan], [1], "wide"])
def test_bad_profiles(profile):
    with pytest.raises(AttaError, match="profile_scale"):
        form.skeleton_solid([dict(id="a", at=[0, 0, 0]), dict(id="b", at=[.03, 0, 0])],
                            [dict(a="a", b="b", radius_a=.005, radius_b=.007,
                                  profile_scale=profile)])


def test_invalid_backend_voxel_size_smoothing_and_paint():
    joint = dict(id="p", at=[0, 0, 0], radius=.01)
    for kwargs in (dict(backend="bad"), dict(voxel_size=0), dict(voxel_size_mm=np.nan)):
        with pytest.raises(AttaError):
            form.skeleton_solid([joint], [], **kwargs)
    with pytest.raises(AttaError, match="smooth"):
        form.silhouette_solid({"front": {}}, smooth=-.001)
    grid = _ball().meta["_sparse_sdf"]
    for brush in (dict(tag=""), dict(tag="missing"), dict(tag="bad", radius=-1),
                  dict(tag="bad", normal_dir=[0, 0, 0]), dict(tag="bad", z_range=[2, 1])):
        with pytest.raises(AttaError):
            sculpt.apply_sculpt_op(grid, dict(op="paint_tag", **brush))
