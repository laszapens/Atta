"""Geometry, appearance and end-to-end native delivery contracts for WP16."""

import base64
import json
from pathlib import Path
import re
import struct

import numpy as np
from PIL import Image
import pytest

from atta import appearance, families, features, layout, materials, primitives
from atta.core import export, kernel, preview, viewer
from atta.errors import AttaError
from atta.mesh import Mesh
from atta.quadmesh import QuadMesh


def _tagged_box():
    mesh = primitives.box([.08, .06, .04], center=[.03, -.05, .07])
    mesh.meta["face_tags"] = ["body"] * 2 + ["lid"] * 2 + ["body"] * 8
    return mesh


ZONES = {"body": "#FF0000", "lid": "#0000FF"}


def test_ground_preserves_attributes_and_input():
    m = appearance.apply_appearance(_tagged_box(), material_map=ZONES, compute_uv=True)
    before = m.verts.copy()
    moved = layout.ground_mm(m, z_mm=-12)
    assert moved.bbox()["min"][2] == -.012
    np.testing.assert_array_equal(moved.verts[:, :2], before[:, :2])
    np.testing.assert_array_equal(m.verts, before)
    assert moved.meta is not m.meta
    for field in ("face_tags", "vertex_colors", "uvs", "uv_faces"):
        np.testing.assert_array_equal(moved.meta[field], m.meta[field])


def test_place_on_raycast_hill_offset_and_miss():
    hill = primitives.sphere(1., center=[2., 3., .2], segments=64, rings=32)
    item = _tagged_box()
    out = layout.place_on(item, hill, offset_m=(.6, 0., .025))
    assert out.bbox()["center"][:2] == pytest.approx([2.6, 3.])
    assert out.bbox()["min"][2] == pytest.approx(1.025, abs=.002)
    for opts in ({"align": (5., 5.)}, {"raycast": False, "align": (2.6, 3.)}):
        assert layout.place_on(item, hill, **opts).bbox()["min"][2] == pytest.approx(1.2)


def test_place_on_tangent_and_edge_alignment():
    slope = Mesh([[0, 0, 0], [1, 0, .5], [1, 1, .5], [0, 1, 0]], [[0, 1, 2], [0, 2, 3]])
    item = _tagged_box()
    out = layout.place_on(item, slope, align={"ratio": [.3, .7]}, slope_align=True)
    base = out.verts[:4]
    np.testing.assert_allclose(base.mean(axis=0), [.3, .7, .15])
    np.testing.assert_allclose(base[:, 2], .5 * base[:, 0])
    assert out.volume() == pytest.approx(item.volume())
    for edge in ("min_x", "max_x", "min_y", "max_y"):
        side, axis = edge.split("_")
        i = "xy".index(axis)
        placed = layout.place_on(item, slope, align=edge)
        assert placed.bbox()[side][i] == pytest.approx(slope.bbox()[side][i])


@pytest.mark.parametrize("side", ["+x", "-x", "+y", "-y", "+z", "-z"])
def test_next_to_clearance_and_alignment(side):
    ref = primitives.box([2., 3., 4.], center=[4., 5., 6.])
    axis = "xyz".index(side[1])
    for align, key in (("base", "min"), ("center", "center"), ("top", "max")):
        box = layout.next_to_mm(_tagged_box(), ref, side=side, gap_mm=13, align_z=align).bbox()
        first, second = (box, ref.bbox()) if side[0] == "+" else (ref.bbox(), box)
        assert first["min"][axis] - second["max"][axis] == pytest.approx(.013)
        if axis != 2:
            assert box[key][2] == pytest.approx(ref.bbox()[key][2])


def test_facing_and_sequential_named_layout():
    item = _tagged_box()
    turned = layout.facing(item, item.centroid() + [3., 0., 1.])
    np.testing.assert_allclose(turned.centroid(), item.centroid())
    np.testing.assert_allclose(turned.verts[3] - turned.verts[0], [.06, 0., 0.], atol=1e-12)
    table = primitives.box([1., 2., .5])
    parts = {"table": table, "lamp": {"mesh": item, "material": "gold"}, "pot": item}
    arranged, report = layout.resolve_layout(parts, [
        {"op": "ground", "item": "table", "z_mm": 50},
        {"op": "place_on", "item": "lamp", "surface": "table", "offset_mm": [20, 0, 0]},
        {"op": "next_to", "item": "pot", "ref": "lamp", "gap_m": .01},
        {"op": "facing", "item": "pot", "target": "lamp"},
    ])
    lamp = arranged["lamp"]["mesh"]
    assert arranged["lamp"]["material"] == "gold"
    assert lamp.bbox()["center"] == pytest.approx([.02, 0., .57])
    assert arranged["pot"].bbox()["min"][2] == pytest.approx(.55)
    assert report["grounded"] == ["table"]
    assert report["contacts"][1]["ray_hit"]
    assert len(report["placements"]) == 4
    assert table.bbox()["min"][2] == -.25 and parts["lamp"]["mesh"] is item
    with pytest.raises(AttaError):
        layout.resolve_layout(parts, [{"op": "ground", "item": "missing"}])


def test_scatter_reproducible_spacing_slope_and_indexed_attributes():
    hill = primitives.sphere(1., segments=48, rings=24)
    item = appearance.apply_appearance(_tagged_box(), material_map=ZONES, compute_uv=True)
    opts = dict(count=28, min_dist_m=.11, slope_max_deg=45, z_range_m=(.7, .95), seed=123,
                up_bias=.5, scale_range=(.5, .9))
    scattered, report = layout.scatter_on_surface(hill, item, **opts)
    again, repeat = layout.scatter_on_surface(hill, item, **opts)
    assert report == repeat and report["placed"] == 28
    np.testing.assert_array_equal(scattered.verts, again.verts)
    pts = np.array(report["positions_m"])
    distance = np.linalg.norm(pts[:, None] - pts[None, :], axis=2)
    assert np.min(distance + np.eye(len(pts))) >= .11
    assert np.all((pts[:, 2] >= .7) & (pts[:, 2] <= .95))
    instances = scattered.verts.reshape(len(pts), 8, 3)
    np.testing.assert_allclose(instances[:, :4].mean(axis=1), pts, atol=1e-12)
    for vertices, row in zip(instances, report["placements"]):
        assert row["normal"][2] >= np.cos(np.pi / 4)
        assert row["up"][2] >= row["normal"][2]
        np.testing.assert_allclose(vertices[4] - vertices[0], np.array(row["up"]) * row["scale"] * .04)
    assert scattered.meta["face_tags"] == item.meta["face_tags"] * len(pts)
    np.testing.assert_array_equal(scattered.meta["vertex_colors"], np.tile(item.meta["vertex_colors"], (28, 1)))
    assert scattered.meta["uv_faces"].shape == scattered.faces.shape
    assert scattered.meta["uv_faces"].max() == len(scattered.meta["uvs"]) - 1


def test_scatter_area_weights_and_infeasible_filters():
    surface = Mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [2, 0, 0], [4, 0, 0], [2, 2, 0]],
                   [[0, 1, 2], [3, 4, 5]])
    _, report = layout.scatter_on_surface(surface, _tagged_box(), count=1000, seed=23)
    assert .75 < np.mean(np.array(report["positions_m"])[:, 0] >= 2) < .85
    empty, report = layout.scatter_on_surface(surface, _tagged_box(), z_range_m=(1, 2))
    assert not len(empty.faces) and report["placed"] == 0
    _, report = layout.scatter_on_surface(surface, _tagged_box(), count=4, min_dist_m=10.)
    assert report["placed"] == 1


def test_distribute_arclength_frames_scale_and_closed_seam():
    item = _tagged_box()
    path = [[0., 0., 0.], [.02, 0., 0.], [.4, 0., 0.], [.4, 0., .4]]
    out = layout.distribute_along_curve(path, item, count=5, twist_deg=90., scale_end=2.)
    copies = out.verts.reshape(5, 8, 3)
    np.testing.assert_allclose(copies.mean(axis=1), [[0, 0, 0], [.2, 0, 0], [.4, 0, 0],
                                                     [.4, 0, .2], [.4, 0, .4]], atol=1e-12)
    np.testing.assert_allclose(copies[0, 3] - copies[0, 0], [.06, 0., 0.], atol=1e-12)
    np.testing.assert_allclose(copies[-1, 3] - copies[-1, 0], [0., 0., .12], atol=1e-12)
    assert out.meta["face_tags"] == item.meta["face_tags"] * 5
    sparse = layout.distribute_along_curve(path, item, count=2).verts.reshape(2, 8, 3)
    np.testing.assert_allclose(sparse[:, 3] - sparse[:, 0], [[.06, 0., 0.], [0., 0., .06]], atol=1e-12)
    loop = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 0]]
    closed = layout.distribute_along_curve(loop, item, count=4)
    np.testing.assert_allclose(closed.verts.reshape(4, 8, 3).mean(axis=1), loop[:-1], atol=1e-12)


def test_family_discovery_input_order_and_mm_scale():
    assert "layout_ops" in families.load()
    graph = [{"id": "surface", "op": "box", "args": {"size": [300, 300, 50]}},
             {"id": "item", "op": "box", "args": {"size": [10, 20, 30]}}]

    def run(op, inputs, **args):
        return features.evaluate([*graph, {"id": "out", "op": op, "inputs": inputs, "args": args}])

    placed = run("place_on", ["item", "surface"], offset_mm=[25, 0, 5])
    assert placed.bbox()["center"] == pytest.approx([.025, 0., .045])
    scattered = run("scatter_on", ["surface", "item"], slope_max_deg=0, count=7,
                    z_range_mm=[24, 26], min_dist_mm=40, seed=7)
    assert len(scattered.faces) == 7 * 12
    assert scattered.bbox()["min"][2] == pytest.approx(.025)
    row = run("distribute_along_curve", ["item"], curve_mm=[[0, 0, 0], [120, 0, 0]], count=4)
    assert len(row.faces) == 4 * 12
    assert row.bbox()["size"][0] == pytest.approx(.14)
    with pytest.raises(AttaError):
        run("place_on", ["item", "surface", "item"])


def test_linear_material_resolution_and_fallbacks():
    for name in materials.names():
        rgba, pbr = appearance.resolve_color_rgba(name)
        assert rgba == pytest.approx([*materials.get(name)["base_color"], pbr["alpha"]])
    rgba, pbr = appearance.resolve_color_rgba({"name": "gold", "base_color": "#80800080"})
    assert rgba == pytest.approx([.2158605, .2158605, 0., 128 / 255.])
    assert pbr["metallic"] == materials.get("gold")["metallic"]
    assert appearance.resolve_color_rgba([128, 128, 0])[0][:3] == pytest.approx(rgba[:3])
    inline = export.resolve_pbr_material({"base_color": [128, 128, 0, 128]})
    assert inline["base_color_factor"] == pytest.approx(rgba, abs=1e-6)
    assert appearance.resolve_color_rgba([.5, .5, 0])[0] == [.5, .5, 0., 1.]
    mesh = _tagged_box()
    for key in ("*", "default"):
        colors, slots = appearance.resolve_face_colors(mesh, material="gold",
                                                      material_map={"lid": "#00ff00", key: [255, 0, 0]})
        assert colors.dtype == np.float32 and colors.shape == (12, 4)
        assert set(slots) == {"lid", "body"}
        np.testing.assert_array_equal(colors[2], [0., 1., 0., 1.])
        np.testing.assert_array_equal(colors[8], [1., 0., 0., 1.])
    colors, _ = appearance.resolve_face_colors(mesh, material="steel", material_map={"lid": "gold"})
    np.testing.assert_allclose(colors[0, :3], materials.get("steel")["base_color"])
    with pytest.raises(AttaError):
        appearance.resolve_color_rgba("#ABC")


def test_ao_visibility_and_shallow_appearance():
    corner = Mesh([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1]],
                  [[0, 1, 2], [0, 2, 3], [0, 4, 5], [0, 5, 1], [0, 3, 6], [0, 6, 4]])
    ao = appearance.bake_vertex_ao(corner, rays=64, seed=31)
    assert ao.dtype == np.float32 and ao.shape == (7,)
    assert np.all((ao >= 0.) & (ao <= 1.))
    np.testing.assert_array_equal(ao, appearance.bake_vertex_ao(corner, rays=64, seed=31))
    assert ao[0] + .2 < ao[2]
    assert ao[0] + .2 < appearance.bake_vertex_ao(_tagged_box()).min()
    shaded = appearance.apply_appearance(corner, material="#FFFFFF80", bake_ao=True, compute_uv=True)
    assert shaded.meta is not corner.meta and not corner.meta
    assert shaded.verts is corner.verts and shaded.faces is corner.faces
    colors = shaded.meta["vertex_colors"]
    assert colors.dtype == np.float32 and colors.shape == (7, 4)
    assert colors[0, 0] < colors[2, 0]
    np.testing.assert_allclose(colors[:, 3], 128 / 255.)
    np.testing.assert_array_equal(shaded.meta["uv_faces"], appearance.compute_box_uv(corner)[1])
    uvs, uv_faces = appearance.compute_box_uv(_tagged_box(), tile_m=.04)
    assert uvs.shape == (24, 2) and uv_faces.shape == (12, 3)
    np.testing.assert_allclose(np.ptp(uvs[uv_faces[2:4].ravel()], axis=0), [2., 1.5])


def _glb_json(path):
    data = path.read_bytes()
    length, chunk = struct.unpack_from("<I4s", data, 12)
    assert chunk == b"JSON"
    return json.loads(data[20:20 + length])


def test_glb_true_pbr_slots_vertex_colors_uv_seams_and_assembly(tmp_path):
    import trimesh

    mesh = _tagged_box()
    mesh.meta["vertex_colors"] = np.tile([.5, 1., .25, 1.], (8, 1))
    mapping = {"body": {"name": "enamel", "base_color": [1., 0., 0.], "roughness": .21, "metallic": .15},
               "lid": "gold"}
    colored = appearance.apply_appearance(mesh, material_map=mapping, compute_uv=True)
    path = tmp_path / "assembly.glb"
    receipt = export.export_mesh(None, "glb", path, parts=[
        {"id": "box", "mesh": colored},
        {"id": "base", "mesh": primitives.box([.1, .1, .01]), "material": "steel"}])
    assert receipt["n_parts"] == 2 and receipt["n_tris"] == 24
    scene = trimesh.load(path, force="scene", process=False)
    assert set(scene.geometry) == {"box__body", "box__lid", "base"}
    body = scene.geometry["box__body"].visual.material
    assert isinstance(body, trimesh.visual.material.PBRMaterial)
    assert body.roughnessFactor == pytest.approx(.21) and body.metallicFactor == pytest.approx(.15)
    np.testing.assert_array_equal(body.baseColorFactor, [255, 0, 0, 255])
    lid = scene.geometry["box__lid"].visual.material
    assert lid.name == "gold" and lid.metallicFactor == materials.get("gold")["metallic"]
    np.testing.assert_allclose(lid.baseColorFactor[:3] / 255., materials.get("gold")["base_color"], atol=.002)
    assert scene.geometry["base"].visual.material.name == "steel"
    info = _glb_json(path)
    for part in info["meshes"]:
        attrs = part["primitives"][0]["attributes"]
        if part["name"] == "base":
            assert "COLOR_0" not in attrs
            continue
        assert {"POSITION", "TEXCOORD_0", "COLOR_0"} <= attrs.keys()
        assert len({info["accessors"][attrs[k]]["count"] for k in attrs}) == 1
        color = info["accessors"][attrs["COLOR_0"]]
        assert color["normalized"] and color["componentType"] == 5121
        assert color["min"] == [128, 255, 64, 255]


def test_glb_quadmesh_uv_corner_indices_and_single_slot(tmp_path):
    import trimesh

    quad = QuadMesh.box_cage([.08, .06, .04]).compute_box_uv()
    mesh = quad.to_tri_mesh()
    path = tmp_path / "cube.glb"
    export.export_mesh(mesh, "glb", path, name="cube", material_map={"top": "gold", "*": "gold"})
    scene = trimesh.load(path, force="scene", process=False)
    assert list(scene.geometry) == ["cube"]
    loaded = scene.geometry["cube"]
    assert loaded.visual.material.name == "gold" and len(loaded.visual.uv) == 24
    for i, (face, tex) in enumerate(zip(quad.faces, quad.uv_faces)):
        by_vertex = dict(zip(face, tex))
        for j in (2 * i, 2 * i + 1):
            expected = quad.uvs[[by_vertex[v] for v in mesh.faces[j]]]
            np.testing.assert_allclose(loaded.visual.uv[loaded.faces[j]], expected, atol=1e-6)


def _check_red_blue(path):
    pixels = np.asarray(Image.open(path), dtype=int)
    difference = pixels[..., 0] - pixels[..., 2]
    assert np.count_nonzero(difference > 120) > 300
    assert np.count_nonzero(difference < -120) > 300


def test_lit_alias_and_quad_preserve_distinct_material_regions(tmp_path):
    box = _tagged_box()
    out = preview.render_preview(box, modes=["lit", "albedo", "quad"], res=256, outdir=tmp_path,
                                 material_map=ZONES)
    assert [img["mode"] for img in out["images"]] == ["lit", "quad"]
    for img in out["images"]:
        _check_red_blue(img["path"])
    assert preview._collect_scene(box, None)["face_rgba"] is None
    scene = preview._collect_scene(None, [{"mesh": box, "material": "gold"},
                                         {"mesh": box, "material": "steel"}])
    np.testing.assert_allclose(scene["face_rgba"][0, :3], materials.get("gold")["base_color"])
    np.testing.assert_allclose(scene["face_rgba"][-1, :3], materials.get("steel")["base_color"])


def _viewer_colors(html):
    assert not re.search(r"<script[^>]+\bsrc\s*=|<link[^>]+\bhref\s*=|https?://", html, re.I)
    for label in ("Shaded", "Wireframe", "Normal", "MatCap", "Material"):
        assert f">{label}</button>" in html
    payload = json.loads(re.search(r'<script id="atta-model"[^>]*>(.*?)</script>', html, re.S)[1])
    faces = np.frombuffer(base64.b64decode(payload["indices"]), "<u4").reshape(-1, 3)
    rgba = np.frombuffer(base64.b64decode(payload["colors"]), np.uint8).reshape(-1, 4)
    assert len(rgba) * 12 == len(base64.b64decode(payload["positions"]))
    return rgba[faces]


def test_offline_viewer_tag_boundaries_vertex_colors_and_assembly(tmp_path):
    mesh = _tagged_box()
    colored = appearance.apply_appearance(mesh, material_map=ZONES)
    colors = _viewer_colors(viewer.viewer_html(colored))
    assert np.all(colors[2:4] == [0, 0, 255, 255])
    assert np.all(colors[4:] == [255, 0, 0, 255])
    assert "colors" not in viewer._model_data(mesh, None, None)
    mesh.meta["vertex_colors"] = np.tile(np.uint8([12, 90, 123, 210]), (8, 1))
    assert np.all(_viewer_colors(viewer.viewer_html(mesh)) == [12, 90, 123, 210])
    parts = {"red": {"mesh": _tagged_box(), "material": "#FF0000"},
             "blue": {"mesh": _tagged_box().transform(translate=[.2, 0., 0.]), "material": "#0000FF"}}
    direct = viewer.export_viewer(None, tmp_path / "parts.html", parts=parts)
    assert direct["n_tris"] == 24
    result = export.export_deliverables(None, ["viewer_html"], tmp_path, parts=parts, verify_receipt={})
    assert result["ok"], result["errors"]
    colors = _viewer_colors((tmp_path / "viewer.html").read_text(encoding="utf8"))
    assert np.all(colors[:12] == [255, 0, 0, 255]) and np.all(colors[12:] == [0, 0, 255, 255])


def test_kernel_inspection_delivery_share_spec_and_adapt_verify(tmp_path, monkeypatch):
    from atta import verify

    monkeypatch.setenv("ATTA_HOME", str(tmp_path))
    cage = QuadMesh.box_cage([80., 60., 40.])
    spec = {
        "schema": "atta.spec/v3",
        "name": "Two zones", "material_map": {"top": "#0000FF", "*": "#FF0000"},
        "bake_ao": True, "intent": "asset",
        "model": {"kind": "graph", "features": [
            {"id": "shell", "op": "subd_cage", "args": {
                "verts": cage.verts.tolist(), "faces": [list(f) for f in cage.faces],
                "face_tags": cage.face_tags, "levels": 0,
            }},
        ]},
    }
    mid = kernel.model(spec)["model_id"]
    original_bake, original_verify = appearance.bake_vertex_ao, verify.verify
    bakes, intents = [], []

    def trace_ao(mesh, **kwargs):
        bakes.append(len(mesh.verts))
        return original_bake(mesh, **kwargs)

    def legacy(mesh, **kwargs):
        assert "intent" not in kwargs
        return original_verify(mesh, **kwargs)

    def with_intent(mesh, *, intent=None, **kwargs):
        intents.append(intent)
        return original_verify(mesh, intent=intent, **kwargs)

    monkeypatch.setattr(appearance, "bake_vertex_ao", trace_ao)
    monkeypatch.setattr(verify, "verify", legacy)
    inspected = kernel.inspect(mid, preview=True, preview_modes=["albedo", "quad"], res=256)
    assert inspected["verify"]["verdict"] == "pass"
    for image in inspected["images"]:
        _check_red_blue(image["path"])
    monkeypatch.setattr(verify, "verify", with_intent)
    delivered = kernel.deliver(mid, formats=["viewer_html", "glb"])
    assert delivered["status"] == "ok", delivered.get("errors")
    assert intents == [spec["intent"]]
    assert bakes == [8, 8]
    files = {entry["format"]: Path(entry["path"]) for entry in delivered["files"]}
    colors = _viewer_colors(files["viewer_html"].read_text(encoding="utf8"))
    assert np.all(colors[2:4] == [0, 0, 255, 255])
    assert np.all(colors[:2] == [255, 0, 0, 255])
    glb = _glb_json(files["glb"])
    assert len(glb["materials"]) == 2
    for part in glb["meshes"]:
        assert {"COLOR_0", "TEXCOORD_0"} <= part["primitives"][0]["attributes"].keys()


@pytest.mark.parametrize("assembly", [False, True])
def test_kernel_unassigned_quad_keeps_original_palette(tmp_path, monkeypatch, assembly):
    monkeypatch.setenv("ATTA_HOME", str(tmp_path))
    graph = {"features": [{"id": "box", "op": "box", "args": {"size": [20, 24, 32]}}]}
    model = {"kind": "graph", **graph}
    if assembly:
        model = {"kind": "assembly", "parts": [
            {"id": "a", "fixed": True, "graph": graph},
            {"id": "b", "fixed": True, "graph": graph, "transform": {"translate_mm": [40, 0, 0]}},
        ]}
    spec = {"name": "Palette", "model": model}
    mid = kernel.model(spec)["model_id"]
    _, mesh, _, parts = kernel.load_model_with_parts(mid)
    raw_parts = [entry["mesh"] for entry in parts] if parts else None
    bare = preview.render_preview(mesh, parts=raw_parts, res=192, title="Palette", outdir=tmp_path)
    native = kernel.inspect(mid, verify=False, preview=True, res=192)
    original = np.asarray(Image.open(bare["images"][0]["path"]))
    np.testing.assert_array_equal(np.asarray(Image.open(native["images"][0]["path"])), original)
    painted = kernel.model(spec, material="ceramic")["model_id"]
    colored = kernel.inspect(painted, verify=False, preview=True, res=192)
    assert not np.array_equal(np.asarray(Image.open(colored["images"][0]["path"])), original)
