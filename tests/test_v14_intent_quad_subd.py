"""Intent gates and semantic polygon-cage authoring through Spec v3."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

from atta import features, spec, verify
from atta.core.bevel_policy import check_finish_bevel, recommend_edge_strategy
from atta.errors import AttaError
from atta.mesh import Mesh, concat
from atta.quad_ops import quad_box, quad_cylinder, quad_edit, quad_grid
from atta.quadmesh import QuadMesh


def test_lazy_provider_and_plain_cage_edits_do_not_load_subdivision(tmp_path, monkeypatch):
    monkeypatch.setenv("ATTA_HOME", str(tmp_path))
    script = """
import sys
from atta import features
heavy = {"atta.quad_ops", "atta.subdiv", "scipy"}
assert not (heavy | {"atta.families.quad_modeling_ops"}) & sys.modules.keys()
assert features.ensure_op("quad_edit")
assert not heavy & sys.modules.keys()
features.evaluate([
    {"id": "base", "op": "quad_box", "args": {"size": [50, 50, 20]}},
    {"id": "edit", "op": "quad_edit", "inputs": ["base"],
     "args": {"ops": [{"op": "quad_bevel", "width": 2, "segments": 2}]}},
])
assert "atta.quad_ops" in sys.modules
assert not {"atta.subdiv", "scipy"} & sys.modules.keys()
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=30)


def _spec(op="quad_box", args=None, ops=None, **options):
    args = {"size": [40, 40, 40]} if args is None else args
    rows = [{"id": "base", "op": op, "args": args}]
    if ops is not None:
        rows.append({"id": "result", "op": "quad_edit", "inputs": ["base"],
                     "args": {"ops": ops, **options}})
    return {"schema": "atta.spec/v3", "model": {"kind": "graph", "features": rows}}


def _build(document):
    result = spec.compile_spec(document)
    assert result["ok"], result["errors"]
    c = result["compiled"]
    return features.evaluate(c["features"], params=c["params_display"], units=c["units"],
                             output=c["output"])


def _row(receipt, name):
    return next(c for c in receipt["checks"] if c["id"] == name)


def _cage(mesh, *, closed=True, genus=0, components=1):
    qm = mesh.meta["_quadmesh"]
    assert isinstance(qm, QuadMesh)
    assert all(len(f) == 4 for f in qm.faces)
    np.testing.assert_array_equal(mesh.verts, qm.verts)
    assert set(v for f in qm.faces for v in f) == set(range(len(qm.verts)))
    assert mesh.meta["face_tags"] == [tag for tag in qm.face_tags for _ in range(2)]
    assert len(mesh.meta["face_tags"]) == len(mesh.faces)
    assert all(isinstance(t, str) and t for t in mesh.meta["face_tags"])
    assert np.array_equal(mesh.meta["uvs"], qm.uvs)
    assert np.isfinite(qm.uvs).all()
    uv_faces = np.asarray(mesh.meta["uv_faces"])
    assert uv_faces.shape == mesh.faces.shape
    assert 0 <= uv_faces.min() <= uv_faces.max() < len(qm.uvs)
    # A triangle corner must reference the UV of that polygon corner, even
    # if the shorter diagonal changes or two adjacent faces share a seam.
    for i, (face, uv) in enumerate(zip(qm.faces, qm.uv_faces)):
        lut = dict(zip(face, uv))
        for j in (2 * i, 2 * i + 1):
            assert [lut[v] for v in mesh.faces[j]] == uv_faces[j].tolist()
    topology = mesh.topology()
    assert topology["closed"] == closed
    assert topology["n_components"] == components
    assert topology["genus"] == (genus if closed else None)
    assert topology["degenerate_faces"] == 0
    assert topology["inconsistent_winding_edges"] == topology["non_manifold_edges"] == 0
    if closed:
        assert topology["boundary_edges"] == 0
        assert mesh.volume() > 0
    return qm


def test_default_manufacture_keeps_the_original_gates():
    assert verify.INTENTS == ("manufacture", "asset", "scene", "concept")
    assert spec.compile_spec(_spec())["compiled"]["intent"] == "manufacture"
    box = quad_box([10, 20, 30])
    sheet = quad_grid([10, 10])
    assembly = concat([box, box.transform(translate=[0.05, 0, 0])])
    for m in (box, sheet, assembly):
        assert verify.verify(m) == verify.verify(m, intent="manufacture")
    assert verify.verify(box)["pass"]
    r = verify.verify(sheet)
    assert r["intent"] == "manufacture" and r["verdict"] == "fail"
    assert {"closed", "volume", "flux_enclosure_error"} <= {i["id"] for i in r["issues"]}
    assert verify.verify(assembly)["verdict"] == "degraded"
    assert verify.verify(assembly, level="strict")["verdict"] == "fail"
    with pytest.raises(AttaError) as error:
        verify.verify(box, intent="art")
    assert error.value.path == "intent" and error.value.fix


@pytest.mark.parametrize("intent", verify.INTENTS)
def test_spec_compile_and_appearance(intent):
    palette = {"frame": "wood", "seat": {"base_color": [0.9, 0.1, 0.3], "roughness": 0.8},
               "trim": "#ffffff", "cap": {"color": "#abc", "metallic": 0.9},
               "base": {"rgb": [15, 40, 210]}, "top": {"hex": "#f3af10"}}
    doc = dict(_spec(), intent=intent.upper(), material_map=palette, bake_ao=False,
               constraints={"max_tris": 12, "z_min_mm": {"min": -20}})
    result = spec.compile_spec(doc)
    assert result["ok"], result["errors"]
    c = result["compiled"]
    assert c["intent"] == intent and c["material_map"] == palette and c["bake_ao"] is False
    assert doc["intent"] == intent.upper()
    assert verify.verify(_build(doc), intent=c["intent"], constraints=c["constraints"])["pass"]
    assert set(spec.schema()["intent"]) == set(verify.INTENTS)
    patched = spec.patch_spec(_spec(), {"intent": intent, "material_map": palette, "bake_ao": True})
    assert patched["ok"] and patched["spec"]["intent"] == intent
    assert patched["spec"]["bake_ao"] is True and patched["spec"]["material_map"] == palette


@pytest.mark.parametrize(("key", "value"), [
    ("intent", None), ("intent", []), ("intent", "industrial"),
    ("bake_ao", 1), ("bake_ao", "false"), ("material_map", None), ("material_map", []),
    ("material_map", {"": "wood"}), ("material_map", {2: "wood"}),
    ("material_map", {"cap": "no_such_preset"}), ("material_map", {"rim": 2}),
    ("material_map", {"cap": {"color": "#xyz"}}), ("material_map", {"rim": {"rgb": [1, 2]}}),
    ("material_map", {"rim": {"roughness": -1}}), ("material_map", {"rim": {"metallic": np.nan}}),
    ("material_map", {"rim": {"typo": 1}}), ("constraints", {"z_min_mm": [2, 1]}),
])
def test_invalid_spec_fields_give_a_path_and_fix(key, value):
    r = spec.validate_spec({**_spec(), key: value})
    assert not r["ok"]
    assert any(e["path"].startswith("$." + key) and e["fix"] for e in r["errors"])


@pytest.mark.parametrize("budget", [True, -1, 2.5, "12", None])
def test_triangle_budget_is_an_integer(budget):
    c = {"max_tris": budget}
    assert not spec.validate_spec(dict(_spec(), constraints=c))["ok"]
    r = verify.verify(quad_grid([1, 1]), constraints=c, intent="asset")
    assert r["verdict"] == "fail" and _row(r, "max_tris")["fix"]


@pytest.mark.parametrize("intent", verify.INTENTS)
def test_triangle_budget_is_inclusive_and_applies_at_basic(intent):
    m = quad_box([30, 40, 50])
    assert verify.verify(m, intent=intent, level="basic", constraints={"max_tris": 12})["pass"]
    r = verify.verify(m, intent=intent, level="basic", constraints={"max_tris": 11})
    assert r["verdict"] == "fail" and _row(r, "max_tris")["value"] == 12


@pytest.mark.parametrize("intent", ["asset", "scene", "concept"])
def test_creative_gates_handle_open_disconnected_and_invalid_meshes(intent):
    grid = quad_grid([80, 40], subdiv=[3, 2])
    shell = concat([grid, grid.transform(translate=[0.12, 0, 0])])
    r = verify.verify(shell, intent=intent.upper(), level="strict")
    assert r["pass"] and r["intent"] == intent and r["score"] == 1.0
    assert r["facts"]["components"] == 2 and not r["facts"]["closed"]
    empty = Mesh(np.empty((0, 3)), np.empty((0, 3), dtype=int))
    collapsed = Mesh(np.zeros((3, 3)), [[0, 1, 2]])
    bad_point = grid.copy()
    bad_point.verts[2, 1] = np.nan
    bad_index = grid.copy()
    bad_index.faces[0, 0] = len(grid.verts)
    bad_faces = grid.copy()
    bad_faces.faces = bad_faces.faces.astype(float)
    bad_faces.faces[0, 1] = np.inf
    for m in (empty, collapsed, bad_point, bad_index, bad_faces):
        r = verify.verify(m, intent=intent)
        assert r["verdict"] == "fail" and all(c["fix"] for c in r["issues"])
        json.dumps(r, allow_nan=False)
    if intent != "concept":
        mixed = concat([grid, collapsed])
        assert not _row(verify.verify(mixed, intent=intent), "degenerate_faces")["ok"]


def test_asset_explicit_constraints_and_wall_applicability():
    sheet = quad_grid([40, 30])
    r = verify.verify(sheet, intent="asset", level="strict",
                      constraints={"closed": False, "min_wall_mm": 1, "bbox": {"x": 40}})
    assert r["pass"] and _row(r, "min_wall_mm")["skipped"]
    r = verify.verify(sheet, intent="asset", constraints={"closed": True, "bbox": {"x": 20}})
    assert {"closed.expected", "bbox.x"} == {i["id"] for i in r["issues"]}
    cup = _build(_spec(ops=[
        {"op": "inset_face", "select": {"tag": "top"}, "thickness": 4},
        {"op": "extrude_face", "select": {"tag": "top"}, "distance": -30},
    ]))
    r = verify.verify(cup, intent="asset", level="strict", constraints={"min_wall_mm": 7})
    assert not r["pass"] and _row(r, "min_wall_mm")["value"] == pytest.approx(4, abs=0.01)


def test_asset_explicit_form_gates():
    m = quad_box([40, 40, 40])
    for half, expected in ((20, True), (5, False)):
        outline = [[-half, -half], [half, -half], [half, half], [-half, half]]
        target = m if expected else m.transform(translate=[0.05, 0, 0])
        r = verify.verify(m, intent="asset", level="strict", reference_mesh=target, constraints={
            "silhouette_iou": {"view": "front", "outline_mm": outline, "min_iou": 0.90},
            "mesh_agreement": {"chamfer_max_mm": 0.05},
        })
        assert _row(r, "silhouette_iou")["value"] is not None
        assert _row(r, "silhouette_iou")["ok"] == expected
        assert _row(r, "mesh_agreement.chamfer_mm")["ok"] == expected
        assert r["pass"] == expected


def test_scene_reports_grounding_and_checks_declared_pair_and_envelope_limits():
    floating = quad_grid([20, 20], center=[0, 0, 30])
    r = verify.verify(floating, intent="scene")
    assert r["pass"] and _row(r, "grounding")["severity"] == "info"
    assert _row(r, "grounding")["value"]["z_min_mm"] == 30
    r = verify.verify(floating, intent="scene", constraints={
        "z_min_mm": [-0.1, 0.1], "envelope": {"max": [100, 100, 20]}})
    assert {i["id"] for i in r["issues"]} == {"z_min_mm", "envelope.z"}
    a = quad_box([10, 10, 10], center=[0, 0, 5])
    for x, ok in ((20, True), (6, False)):
        b = quad_box([10, 10, 10], center=[x, 0, 5])
        r = verify.verify(concat([a, b]), parts={"a": a, "b": b}, intent="scene",
                          constraints={"clearance": [{"a": "a", "b": "b", "min": 5}],
                                       "interference": [{"a": "a", "b": "b", "max": 0}]})
        assert r["pass"] == ok
        assert _row(r, "clearance.0")["ok"] == _row(r, "interference.0")["ok"] == ok


def test_concept_skips_manufacturing_work_and_accepts_flat_sketches(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("concept should not run this geometric gate")

    monkeypatch.setattr(verify.metrology, "wall_thickness", unexpected)
    monkeypatch.setattr(verify.metrology, "self_intersection", unexpected)
    monkeypatch.setattr(verify.metrology, "flux_enclosure_error", unexpected)
    monkeypatch.setattr(verify.metrology, "dihedral", unexpected)
    r = verify.verify(quad_grid([10, 20]), intent="concept", expected_genus=2, level="strict",
                      constraints={"closed": True, "min_wall_mm": 20, "n_components": 3})
    assert r["pass"] and _row(r, "bbox_span")["value"] == 20
    assert {i["id"] for i in r["skipped"]} == {"closed", "min_wall_mm", "n_components"}


def test_bevel_guidance_preserves_generic_mesh_guard():
    strategies = recommend_edge_strategy()["strategies"]
    assert set(strategies) == {"hard_surface", "quad_subd", "organic"}
    assert "fillet" in recommend_edge_strategy("cad")["recommended"]["ops"]
    assert "sculpt_field" in recommend_edge_strategy("sdf")["recommended"]["ops"]
    for domain in ("quad", "subd", "quad_subd"):
        rec = recommend_edge_strategy(domain)
        assert {"quad_bevel", "crease_edges"} <= set(rec["recommended"]["ops"])
        assert "DeRose" in rec["summary"]
    with pytest.raises(AttaError, match="mesh_bevel_disallowed"):
        check_finish_bevel({"bevel_mm": 0.3}, strict=True)


def test_mixed_polygon_tags_and_corner_uvs_survive_both_diagonals_and_ear_clipping():
    xyz = [[0, 0], [3, 0], [5, 2], [0, 1], [6, 0], [7, 0], [7, 1],
           [0, 2], [2, 2], [3, 3], [1, 2.8], [0, 4]]
    faces = [(0, 1, 2, 3), (4, 5, 6), (7, 8, 9, 10, 11)]
    uv = [(7, 8, 0, 9), (2, 3, 6), (11, 10, 1, 4, 5)]
    qm = QuadMesh(np.column_stack([xyz, np.zeros(len(xyz))]), faces, uv_faces=uv,
                  uvs=np.arange(24).reshape(-1, 2), face_tags=["kite", "tab", "wing"])
    m = qm.to_mesh(keep_quad_meta=False)
    assert "_quadmesh" not in m.meta
    assert m.meta["face_tags"] == ["kite", "kite", "tab", "wing", "wing", "wing"]
    assert set(m.faces[0]) & set(m.faces[1]) == {1, 3}
    lut = {v: u for f, tex in zip(faces, uv) for v, u in zip(f, tex)}
    assert m.meta["uv_faces"].tolist() == [[lut[v] for v in t] for t in m.faces]
    assert np.array_equal(qm.to_tri_mesh().faces, m.faces)
    m.meta["uvs"][0] = 900
    assert qm.uvs[0, 0] == 0


def test_mesh_recovery_respects_uv_seams_tags_and_current_transform():
    m = quad_box([30, 20, 10], tags={"top": "fabric"})
    moved = m.transform(translate=[0.1, 0.2, 0.3])
    q = _cage(quad_edit(moved, [{"op": "tag_faces", "select": {"tag": "fabric"}, "tag": "pad"}]))
    np.testing.assert_allclose(q.verts, moved.verts)
    assert "fabric" in m.meta["_quadmesh"].face_tags
    assert "pad" in q.face_tags
    m.meta.pop("_quadmesh")
    q = _cage(quad_edit(m))
    assert q.face_tags.count("fabric") == 1
    sheet = quad_grid([10, 10])
    sheet.meta.pop("_quadmesh")
    sheet.meta["face_tags"] = ["a", "b"]
    assert len(QuadMesh.from_tri_mesh(sheet).faces) == 2
    sheet.meta["face_tags"] = ["a", "a"]
    sheet.meta["uvs"] = np.arange(12).reshape(-1, 2)
    sheet.meta["uv_faces"] = [[0, 1, 2], [3, 4, 5]]
    assert len(QuadMesh.from_tri_mesh(sheet).faces) == 2
    plain = features.evaluate([{"id": "box", "op": "box", "args": {"size": [10, 10, 10]}}])
    assert quad_edit(plain, compute_uv=False).meta["_quadmesh"].uvs is None
    _cage(quad_edit(plain, [{"op": "extrude_face", "select": {"tag": "top"}, "distance": 3}]))
    triangle = Mesh([[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0]], [[0, 1, 2]])
    assert len(_cage(quad_edit(triangle), closed=False).faces) == 3


def test_collinear_boundary_sample_never_becomes_a_zero_area_triangle():
    # The shorter diagonal runs through the middle vertex of a straight side.
    q = QuadMesh(np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [1, 4, 0]]), [(0, 1, 2, 3)])
    m = q.to_mesh()
    assert m.topology()["degenerate_faces"] == 0
    assert set(m.faces[0]) & set(m.faces[1]) == {1, 3}


def test_gridded_box_and_single_sided_or_thickened_sheet():
    m = _build(_spec(args={"size": [60, 80, 10], "center": [4, 5, 6],
                           "subdiv": [3, 4, 2], "tags": {"top": "canvas"}}))
    qm = _cage(m)
    assert len(qm.faces) == 2 * (3 * 4 + 4 * 2 + 2 * 3)
    assert qm.face_tags.count("canvas") == 12
    assert set(qm.face_tags) == {"canvas", "bottom", "front", "back", "left", "right"}
    assert m.bbox()["center"] == pytest.approx([0.004, 0.005, 0.006])
    assert m.volume() == pytest.approx(60 * 80 * 10 * 1e-9)
    for thickness in (0, 2):
        m = _build(_spec("quad_grid", {"size": [70, 90], "subdiv": [3, 5], "thickness": thickness}))
        q = _cage(m, closed=thickness > 0)
        assert len(q.faces) == (46 if thickness else 15)
        assert m.bbox()["size"] == pytest.approx([0.07, 0.09, thickness * 0.001])
        if not thickness:
            a, b, c = m.verts[m.faces].transpose(1, 0, 2)
            assert np.all(np.cross(b - a, c - a)[:, 2] > 0)


@pytest.mark.parametrize("axis", list("xyz"))
@pytest.mark.parametrize("segments", [4, 6, 10, 16, 32])
def test_cylinder_quad_cap_grid_orientation_and_volume(axis, segments):
    m = _build(_spec("quad_cylinder", {"radius": 22, "height": 64, "axis": axis,
                                        "segments": segments, "rings": 3, "cap_rings": 2}))
    q = _cage(m)
    assert set(q.face_tags) == {"side", "top", "bottom"}
    assert q.face_tags.count("side") == 3 * segments
    expected = 0.5 * segments * np.sin(2 * np.pi / segments) * 22**2 * 64
    assert m.volume() * 1e9 == pytest.approx(expected)
    a, b, c = m.verts[m.faces].transpose(1, 0, 2)
    assert np.all(np.sum(a * np.cross(b - a, c - a), axis=1) > 0)
    for f, tag in zip(q.faces, q.face_tags):
        if tag != "side":
            assert np.allclose(q.verts[list(f), "xyz".index(axis)], 0.032 if tag == "top" else -0.032)


def test_face_selection_and_local_transform_are_sequential_and_nonmutating():
    m = quad_box([60, 30, 10])
    original = m.verts.copy()
    ops = [
        {"op": "tag_faces", "select": {"tags": ["top", "front"]}, "tag": "panel"},
        {"op": "tag_faces", "select": {"tag": "panel", "normal": [0, 0, 2], "angle_deg": 2},
         "tag": "lid"},
        {"op": "tag_faces", "select": {"indices": [0]}, "tag": "underside"},
        {"op": "transform_faces", "select": {"tag": "lid"}, "translate": [0, 0, 20],
         "scale": [0.5, 0.8, 1], "rotate_deg": [0, 0, 90]},
    ]
    result = quad_edit(m, ops)
    q = _cage(result)
    assert q.face_tags[:3] == ["underside", "lid", "panel"]
    assert np.ptp(q.verts[list(q.faces[1])], axis=0) == pytest.approx([0.024, 0.030, 0])
    assert result.bbox()["max"][2] == pytest.approx(0.025)
    np.testing.assert_array_equal(m.meta["_quadmesh"].verts, original)
    assert "lid" not in m.meta["face_tags"]
    assert quad_edit(m, ops).hash() == result.hash()
    scaled = features.evaluate(_spec(ops=[{"op": "transform_faces", "select": None,
                                            "translate": [2, 0, 0], "pivot": [0, 0, 0]}])
                               ["model"]["features"], units="cm")
    assert scaled.bbox()["center"][0] == pytest.approx(0.02)


def test_region_extrusion_and_inset_use_only_outer_rim_and_preserve_attributes():
    m = quad_box([80, 60, 20], subdiv=[4, 3, 1])
    q = m.meta["_quadmesh"]
    q.weights["cloth"] = np.linspace(0, 1, len(q.verts))
    q.vertex_creases[q.faces[0][0]] = 3
    ops = [
        {"op": "extrude_face", "select": {"normal": "+z"}, "direction": [0, 0, 3],
         "distance": 5, "new_tag": "cap", "side_tag": "raised"},
        {"op": "inset_face", "select": {"tag": "cap"}, "thickness": 12,
         "depth": -2, "inner_tag": "inlay", "rim_tag": "gasket"},
    ]
    result = quad_edit(m, ops)
    out = _cage(result)
    assert out.face_tags.count("raised") == out.face_tags.count("gasket") == 14
    assert out.face_tags.count("inlay") == 12
    inside = [f for f, tag in zip(out.faces, out.face_tags) if tag == "inlay"]
    points = out.verts[np.asarray(inside)].reshape(-1, 3)
    assert np.ptp(points, axis=0) == pytest.approx([0.056, 0.036, 0])
    assert np.allclose(points[:, 2], 0.013)
    assert len(out.weights["cloth"]) == len(out.verts)
    assert list(out.vertex_creases.values()) == [3]
    separate = quad_edit(m, [{"op": "inset_face", "select": {"tag": "top"},
                              "individual": True, "ratio": 0.3, "depth": 2}])
    assert _cage(separate).face_tags.count("rim") == 48


@pytest.mark.parametrize("select", [{"angle_deg": 35}, {"tag": "top"}, "all"])
@pytest.mark.parametrize("segments", [1, 2, 3])
def test_true_quad_bevel_strips_and_closed_junction_patches(select, segments):
    m = quad_box([80, 60, 40], subdiv=[2, 2, 1])
    result = quad_edit(m, [{"op": "quad_bevel", "select": select, "width": 2,
                            "segments": segments, "bevel_tag": "round", "crease": 2.5}])
    q = _cage(result)
    assert q.creases and set(q.creases.values()) == {2.5}
    assert q.face_tags.count("round") >= 8 * segments
    assert result.volume() < m.volume()
    assert result.bbox()["size"] == pytest.approx(m.bbox()["size"])
    if select == {"tag": "top"}:
        assert q.face_tags.count("round") == 8 * segments
        top = [f for f, t in zip(q.faces, q.face_tags) if t == "top"]
        assert np.ptp(q.verts[top].reshape(-1, 3), axis=0) == pytest.approx([0.076, 0.056, 0])
    assert verify.verify(result, intent="asset", level="strict",
                         constraints={"max_self_intersection_ratio": 0})["pass"]


@pytest.mark.parametrize("segments", [1, 2, 3])
def test_bevel_terminations_on_tapered_shoulders(segments):
    m = quad_edit(quad_box([60, 60, 30]), [
        {"op": "extrude_face", "select": {"tag": "top"}, "scale": 0.65, "distance": 20},
        {"op": "quad_bevel", "select": {"angle_deg": 70}, "width": 0.8, "segments": segments},
    ])
    _cage(m)
    assert verify.verify(m, intent="asset", level="strict",
                         constraints={"max_self_intersection_ratio": 0})["pass"]


def test_loop_cut_splits_crease_chains_and_interpolates_uv_and_weight_maps():
    m = quad_box([80, 40, 20])
    m.meta["_quadmesh"].weights["u"] = m.verts[:, 0] / 0.08 + 0.5
    result = quad_edit(m, [
        {"op": "crease_edges", "select": {"boundary": {"tag": "top"}}, "weight": 2.5},
        {"op": "loop_cut", "axis": "x", "at": [15, -10, -10]},
    ])
    q = _cage(result)
    assert len(q.faces) == 14 and q.face_tags.count("top") == 3
    assert len(q.creases) == 8
    assert np.unique(q.verts[:, 0]) == pytest.approx([-0.04, -0.01, 0.015, 0.04])
    np.testing.assert_allclose(q.weights["u"], q.verts[:, 0] / 0.08 + 0.5)
    assert all(q.verts[a, 2] == q.verts[b, 2] == 0.01 for a, b in q.creases)
    for face, tex, tag in zip(q.faces, q.uv_faces, q.face_tags):
        if tag == "top":
            np.testing.assert_allclose(q.uvs[list(tex)], q.verts[list(face), :2] / 0.1)
    sub = _cage(quad_edit(result, [], subdivide_levels=2))
    assert len(sub.creases) == 32 and set(sub.creases.values()) == {0.5}
    assert all(v <= 1 for v in sub.weights["u"])
    assert set(_cage(quad_edit(m, crease_angle_deg=45)).creases.values()) == {10.0}
    assert not _cage(quad_edit(result, [{"op": "crease_edges", "weight": 0}])).creases
    sheet = quad_grid([4, 3], subdiv=[4, 3])
    q = _cage(quad_edit(sheet, [{"op": "crease_edges", "select": "boundary", "weight": 1}]),
              closed=False)
    assert len(q.creases) == 14


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_uniform_loop_cuts_and_mirror_on_axis(axis):
    base = quad_cylinder(22, 60, segments=10, rings=2)
    split = quad_edit(base, [{"op": "loop_cut", "axis": axis, "cuts": 3}])
    _cage(split)
    assert split.volume() == pytest.approx(base.volume())
    center = [0, 0, 0]
    center["xyz".index(axis)] = -10.02
    m = quad_box([20, 20, 20], center=center, subdiv=[2, 3, 2])
    welded = quad_edit(m, [{"op": "crease_edges", "select": "all", "weight": 1.2},
                           {"op": "mirror_weld", "plane": axis, "weld_tol": 0.05}])
    q = _cage(welded)
    assert q.creases and len(np.unique(q.verts, axis=0)) == len(q.verts)
    x = q.verts[:, "xyz".index(axis)]
    assert x.max() == pytest.approx(0.02002) and x.min() == pytest.approx(-x.max())
    assert not any(np.all(x[list(f)] == 0) for f in q.faces)
    _cage(quad_edit(m, [{"op": "mirror_weld", "plane": axis, "weld_tol": 0.01}]), components=2)
    _cage(quad_edit(base, [{"op": "mirror_weld", "plane": axis}]))


def test_bridge_opposite_caps_disjoint_solids_and_explicit_open_boundaries():
    bridge = {"op": "bridge_loops", "segments": 3, "smooth": 0.5, "tag": "tunnel",
              "select_a": {"tag": "top"}, "select_b": {"tag": "bottom"}}
    tube = quad_edit(quad_cylinder(20, 60, rings=2), [bridge])
    assert "tunnel" in _cage(tube, genus=1).face_tags
    assert verify.verify(tube, intent="asset", level="strict",
                         constraints={"max_self_intersection_ratio": 0})["pass"]
    boxes = concat([quad_box([20, 20, 20], [0, 0, z]) for z in (-25, 25)])
    step = dict(bridge, select_a={"bbox": {"min": [-10, -10, -16], "max": [10, 10, -14]}},
                select_b={"bbox": {"min": [-10, -10, 14], "max": [10, 10, 16]}})
    linked = quad_edit(boxes, [step])
    assert _cage(linked).face_tags.count("tunnel") == 12
    assert linked.volume() == pytest.approx(20 * 20 * 70 * 1e-9)
    # Drop the four walls to exercise direct loop selection on an open cage.
    q = quad_box([40, 30, 10]).meta["_quadmesh"]
    disks = QuadMesh(q.verts, q.faces[:2]).to_mesh()
    step = dict(bridge, select_a={"loop": list(q.faces[0])}, select_b={"boundary": 1})
    linked = quad_edit(disks, [step])
    assert _cage(linked).face_tags.count("tunnel") == 12
    assert linked.volume() == pytest.approx(40 * 30 * 10 * 1e-9)


def test_bridge_recovers_tagged_cages_and_interpolates_part_attributes():
    a = quad_box([20, 20, 20], center=[0, 0, -25], tags={"top": "socket_a"})
    b = quad_box([20, 20, 20], center=[0, 0, 25], tags={"bottom": "socket_b"})
    a.meta["_quadmesh"].weights["mask"] = np.ones(len(a.verts))
    a = quad_edit(a, [{"op": "crease_edges", "select": {"tag": "bottom"}, "weight": 2}])
    m = quad_edit(concat([a, b]), [
        {"op": "bridge_loops", "select_a": {"tag": "socket_a"}, "select_b": {"tag": "socket_b"},
         "segments": 4, "tag": "grip"},
    ])
    q = _cage(m)
    assert q.face_tags.count("grip") == 16 and len(q.creases) == 4
    assert np.unique(q.weights["mask"]) == pytest.approx([0, 0.25, 0.5, 0.75, 1])


@pytest.mark.parametrize("doc", [
    _spec("quad_cylinder", {"radius": 5, "height": 20, "segments": 7}),
    _spec("quad_cylinder", {"radius": 5, "height": 20, "segments": 10**350}),
    _spec("quad_cylinder", {"radius": 5, "height": 20, "segments": 1_000_000}),
    _spec("quad_box", {"size": [1, 1, 1], "subdiv": [5000, 5000, 5000]}),
    _spec("quad_box", {"size": [4, 4, 4], "subdiv": [1, 0, 1]}),
    _spec("quad_grid", {"size": [10, 30, 40]}),
    _spec("quad_grid", {"size": [10, 30], "thickness": -1}),
    _spec("quad_edit", {"ops": []}),
    _spec(ops=[{"op": "typo"}]),
    _spec(ops=[{"op": "quad_bevel", "width": 1, "segments": 4}]),
    _spec(ops=[{"op": "crease_edges", "weight": 10.5}]),
    _spec(ops=[{"op": "loop_cut", "axis": "x", "cuts": 9}]),
    _spec(ops=[{"op": "tag_faces", "tag": "bad", "select": {"normal": [0, 0, 0]}}]),
    _spec(ops=[{"op": "inset_face", "ratio": 0.2, "thickness": 0.4}]),
    _spec(ops=[{"op": "transform_faces", "translate": [1, [2], 3]}]),
])
def test_invalid_cages_rejected_before_geometry(doc):
    r = spec.validate_spec(doc)
    assert not r["ok"]
    assert all(e["fix"] and e["path"].startswith("$.model.features") for e in r["errors"])
    with pytest.raises(AttaError) as error:
        features.evaluate(doc["model"]["features"])
    assert error.value.path.startswith("features[") and error.value.fix


def test_deferred_graph_arguments_and_impossible_edits():
    doc = _spec(ops=[{"op": "extrude_face", "select": {"tag": "top"}, "distance": {"$param": "h"}}])
    doc["model"]["params"] = {"h": 15}
    assert _build(doc).bbox()["size"][2] == pytest.approx(0.055)
    box = quad_box([10, 10, 10])
    with pytest.raises(AttaError, match="subdivide_levels"):
        quad_edit(box, subdivide_levels=99)
    for edit in [
        {"op": "quad_bevel", "width": 6, "select": {"tag": "top"}},
        {"op": "tag_faces", "tag": "x", "select": {"indices": [6]}},
        {"op": "inset_face", "thickness": 8, "select": {"tag": "top"}},
        {"op": "bridge_loops", "select_a": {"tag": "top"}, "select_b": {"tag": "left"}},
    ]:
        with pytest.raises(AttaError) as err:
            quad_edit(box, [edit])
        assert err.value.path.startswith("ops[0]") and err.value.fix


def _box_select(tag, lo, hi):
    return {"tag": tag, "bbox": {"min": lo, "max": hi}}


def armchair():
    base = {"size": [760, 680, 110], "center": [0, 0, 345]}
    ops = [
        {"op": "loop_cut", "axis": "x", "at": [-270, 270]},
        {"op": "loop_cut", "axis": "y", "at": [-225, 220]},
        {"op": "tag_faces", "select": _box_select("top", [-380, 220, 399], [380, 340, 401]),
         "tag": "frame"},
    ]
    for x in (-325, 325):
        ops.append({"op": "tag_faces", "tag": "frame",
                    "select": _box_select("top", [x - 55, -340, 399], [x + 55, 220, 401])})
        for y in (-280, 280):
            ops.append({"op": "tag_faces", "tag": "leg_socket",
                        "select": _box_select("bottom", [x - 55, y - 60, 289], [x + 55, y + 60, 291])})
    ops.extend([
        {"op": "extrude_face", "select": {"tag": "leg_socket"}, "individual": True,
         "distance": 290, "scale": [0.60, 0.65], "side_tag": "oak", "new_tag": "foot"},
        {"op": "crease_edges", "select": {"tag": "foot"}, "weight": 2.5},
        {"op": "extrude_face", "select": {"tag": "frame"}, "distance": 220,
         "new_tag": "armrest", "side_tag": "upholstery"},
        {"op": "extrude_face", "distance": 340, "scale": [0.98, 0.86],
         "select": _box_select("armrest", [-380, 220, 619], [380, 340, 621]),
         "new_tag": "crown", "side_tag": "backrest"},
        {"op": "transform_faces", "select": {"tag": "crown"}, "translate": [0, 65, 0]},
        {"op": "quad_bevel", "select": {"tag": "crown"}, "width": 22,
         "segments": 2, "bevel_tag": "piping"},
        {"op": "inset_face", "select": {"tag": "top"}, "thickness": 22, "depth": 6,
         "inner_tag": "seat", "rim_tag": "welt"},
        {"op": "extrude_face", "select": {"tag": "seat"}, "distance": 58,
         "taper": 0.04, "new_tag": "cushion", "side_tag": "upholstery"},
        {"op": "quad_bevel", "select": {"tag": "cushion"}, "width": 14,
         "segments": 2, "bevel_tag": "piping"},
    ])
    return base, ops


def vessel():
    base = {"size": [75, 118, 164], "center": [37.5, 0, 82]}
    ops = [
        {"op": "loop_cut", "axis": "z", "at": [24, 52, 114, 142]},
        {"op": "loop_cut", "axis": "y", "at": [-14, 14]},
    ]
    for z, tag in ((38, "lower"), (128, "upper")):
        ops.append({"op": "extrude_face", "new_tag": tag, "side_tag": "handle",
                    "distance": 16, "scale": 0.9,
                    "select": _box_select("right", [74, -14, z - 14], [76, 14, z + 14])})
    ops.extend([
        {"op": "bridge_loops", "select_a": {"tag": "lower"}, "select_b": {"tag": "upper"},
         "segments": 8, "smooth": 1, "tag": "handle"},
        {"op": "mirror_weld", "plane": "x", "remove_seam_faces": True},
        {"op": "inset_face", "select": {"tag": "top"}, "thickness": 14, "depth": 5,
         "inner_tag": "mouth", "rim_tag": "glaze"},
        {"op": "extrude_face", "select": {"tag": "mouth"}, "distance": -148,
         "scale": [0.85, 0.77], "new_tag": "basin", "side_tag": "lining"},
        {"op": "crease_edges", "select": {"tag": "glaze"}, "weight": 1.75},
        {"op": "crease_edges", "select": {"tag": "bottom"}, "weight": 1.5},
    ])
    return base, ops


@pytest.mark.parametrize(("model", "genus", "required_tags"), [
    (armchair, 0, {"cushion", "piping", "backrest", "oak", "foot"}),
    (vessel, 2, {"glaze", "handle", "lining", "basin"}),
])
def test_stylized_assets_to_subd_and_obj(tmp_path, monkeypatch, model, genus, required_tags):
    from atta.core import kernel

    monkeypatch.setenv("ATTA_HOME", str(tmp_path))
    base, edits = model()
    doc = dict(_spec("quad_box", base, edits, subdivide_levels=2), name=model.__name__,
               intent="asset", bake_ao=True, material_map={tag: "ceramic" for tag in sorted(required_tags)},
               constraints={"max_tris": 6000, "max_self_intersection_ratio": 0})
    built = kernel.model(spec=doc)
    record, mesh, _ = kernel.load_model(built["model_id"])
    assert record["mesh_hash"] == mesh.hash()
    assert record["geometry"]["face_tags"] == mesh.meta["face_tags"]
    np.testing.assert_array_equal(record["geometry"]["uvs"], mesh.meta["uvs"])
    np.testing.assert_array_equal(record["geometry"]["uv_faces"], mesh.meta["uv_faces"])
    for field in ("intent", "bake_ao", "material_map"):
        assert record["spec"][field] == doc[field]
    qm = _cage(mesh, genus=genus)
    assert required_tags <= set(qm.face_tags)
    assert qm.stats()["regular_vert_ratio"] > 0.9
    assert qm.meta["subdiv_level"] == 2
    r = verify.verify(mesh, level="strict", intent=record["spec"]["intent"],
                      constraints=record["constraints"])
    assert r["pass"], r["issues"]
    assert r["facts"]["n_tris"] == 2 * len(qm.faces)
    assert r["metrics"]["flux_enclosure_error"] < 1e-9
    assert mesh.bbox()["min"][2] == pytest.approx(0)
    file = tmp_path / (model.__name__ + ".obj")
    export = qm.to_obj(file)
    assert export["has_uv"] and export["n_quads"] == len(qm.faces)
    lines = file.read_text(encoding="utf-8").splitlines()
    assert sum(s.startswith("vt ") for s in lines) == len(qm.uvs)
    assert sum(s.startswith("# atta_crease ") for s in lines) == len(qm.creases)
    assert {s[2:] for s in lines if s.startswith("g ")} == set(qm.face_tags)
    rows = [s.split()[1:] for s in lines if s.startswith("f ")]
    assert len(rows) == len(qm.faces)
    for row, face, uv in zip(rows, qm.faces, qm.uv_faces):
        assert row == [f"{v + 1}/{t + 1}" for v, t in zip(face, uv)]
    assert mesh.hash() == _build(doc).hash()
