# -*- coding: utf-8 -*-
"""End-to-end integration tests for Atta 1.3.2beta (sculpt-prism).

Exercises:
  * All 7 new Spec v3 feature-graph ops (subd_cage, loft_spline, curve_network,
    stitch_patches, sculpt_field, canvas_sculpt, surface_displace)
  * 15th MCP tool `atta_sculpt` across all 5 operations (sculpt, canvas_export,
    canvas_apply, micro_scan, quad_asset)
  * MCP multimodal PNG auto-streaming via `tools.images_for_result`
  * Native & Blender 5.2.3 QuadAsset export + Round-Trip Ruler Verification
"""

from __future__ import annotations

from pathlib import Path

import pytest

from atta.agent import tools
from atta.blender import available as blender_available


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("ATTA_HOME", str(tmp_path))
    return tmp_path


def _box_cage_spec():
    # 8-vertex 6-quad control cage (60 x 40 x 30 mm) with top-rim sharp creases
    verts = [
        [-30, -20, 0], [30, -20, 0], [30, 20, 0], [-30, 20, 0],
        [-30, -20, 30], [30, -20, 30], [30, 20, 30], [-30, 20, 30],
    ]
    faces = [
        [0, 3, 2, 1],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [1, 2, 6, 5],
        [2, 3, 7, 6],
        [3, 0, 4, 7],
    ]
    creases = [[0, 1, 4.0], [1, 2, 4.0], [2, 3, 4.0], [3, 0, 4.0]]
    return {
        "schema": "atta.spec/v3",
        "name": "subd_shell_v132",
        "model": {
            "kind": "graph",
            "units": "mm",
            "features": [
                {
                    "id": "body",
                    "op": "subd_cage",
                    "args": {
                        "verts": verts,
                        "faces": faces,
                        "creases": creases,
                        "levels": 2,
                    },
                }
            ],
            "output": "body",
        },
        "quality": "draft",
        "material": "ceramic",
    }


def test_graph_ops_subd_loft_curve_network_and_stitch(isolated_home):
    """Build and verify subd_cage, loft_spline, curve_network, and stitch_patches via atta_model."""
    # 1. subd_cage (also checks _jsonable skips _quadmesh cleanly during commit!)
    r_subd = tools.call_tool("atta_model", {"spec": _box_cage_spec()})
    assert r_subd["ok"] is True, r_subd
    mid = r_subd["data"]["model_id"]
    ver = tools.call_tool("atta_verify", {"model_id": mid, "level": "standard"})
    assert ver["ok"] is True and ver["data"]["verdict"] == "pass", ver

    # 2. loft_spline
    loft_spec = {
        "schema": "atta.spec/v3",
        "name": "fuselage_loft_spline",
        "model": {
            "kind": "graph",
            "units": "mm",
            "features": [
                {
                    "id": "hull",
                    "op": "loft_spline",
                    "args": {
                        "rings": [
                            [[10, 0, 0], [0, 8, 0], [-10, 0, 0], [0, -8, 0]],
                            [[25, 0, 40], [0, 18, 40], [-25, 0, 40], [0, -16, 40]],
                            [[18, 0, 80], [0, 12, 80], [-18, 0, 80], [0, -12, 80]],
                        ],
                        "samples_per_seg": 4,
                        "closed_ring": True,
                        "caps": True,
                    },
                }
            ],
            "output": "hull",
        },
    }
    r_loft = tools.call_tool("atta_model", {"spec": loft_spec})
    assert r_loft["ok"] is True, r_loft
    assert r_loft["data"]["metrics"]["topology"]["closed"] is True

    # 3. curve_network (2D blueprint -> 3D closed fuselage shell)
    cn_spec = {
        "schema": "atta.spec/v3",
        "name": "blueprint_fuselage",
        "model": {
            "kind": "graph",
            "units": "mm",
            "features": [
                {
                    "id": "body",
                    "op": "curve_network",
                    "args": {
                        "views": {
                            "front": {
                                "top": [[0, 2], [40, 18], [80, 14], [100, 3]],
                                "bottom": [[0, -2], [40, -10], [80, -8], [100, -2]],
                            },
                            "top": {
                                "right": [[0, 2], [40, 22], [80, 16], [100, 2]],
                                "left": [[0, -2], [40, -22], [80, -16], [100, -2]],
                            },
                        },
                        "u_samples": 16,
                        "v_samples": 16,
                    },
                }
            ],
            "output": "body",
        },
    }
    r_cn = tools.call_tool("atta_model", {"spec": cn_spec})
    assert r_cn["ok"] is True, r_cn
    assert r_cn["data"]["metrics"]["topology"]["closed"] is True

    # 4. stitch_patches (two NURBS patches sharing an exact seam -> thicken)
    stitch_spec = {
        "schema": "atta.spec/v3",
        "name": "stitched_nurbs_hood",
        "model": {
            "kind": "graph",
            "units": "mm",
            "features": [
                {
                    "id": "p1",
                    "op": "nurbs_surface",
                    "args": {
                        "control_points": [
                            [[0, 0, 0], [0, 30, 0]],
                            [[15, 0, 6], [15, 30, 6]],
                            [[30, 0, 8], [30, 30, 8]],
                        ],
                        "degree_u": 2,
                        "degree_v": 1,
                        "tolerance": 0.2,
                    },
                },
                {
                    "id": "p2",
                    "op": "nurbs_surface",
                    "args": {
                        "control_points": [
                            [[30, 0, 8], [30, 30, 8]],
                            [[45, 0, 6], [45, 30, 6]],
                            [[60, 0, 0], [60, 30, 0]],
                        ],
                        "degree_u": 2,
                        "degree_v": 1,
                        "tolerance": 0.2,
                    },
                },
                {"id": "joined", "op": "stitch_patches", "inputs": ["p1", "p2"], "args": {"tol": 0.1}},
                {"id": "solid", "op": "thicken", "inputs": ["joined"], "args": {"thickness": 2.0}},
            ],
            "output": "solid",
        },
    }
    r_st = tools.call_tool("atta_model", {"spec": stitch_spec})
    assert r_st["ok"] is True, r_st
    assert r_st["data"]["metrics"]["topology"]["closed"] is True


def test_graph_ops_sculpt_field_canvas_sculpt_and_surface_displace(isolated_home):
    """Exercise sculpt_field, canvas_sculpt, and surface_displace directly in Spec v3 graphs."""
    sc_spec = {
        "schema": "atta.spec/v3",
        "name": "sculpted_armor_plate",
        "model": {
            "kind": "graph",
            "units": "mm",
            "features": [
                {"id": "base", "op": "box", "args": {"size": [60, 40, 18], "center": [0, 0, 9]}},
                {
                    "id": "carved",
                    "op": "sculpt_field",
                    "inputs": ["base"],
                    "args": {
                        "voxel_size": 1.6,
                        "freeze_ports": [
                            {"id": "bolt_pad", "origin": [-20, 0, 18], "axis": [0, 0, 1],
                             "radius": 6, "height": 6, "falloff": 3}
                        ],
                        "ops": [
                            {"op": "curve_carve", "points": [[-8, -14, 18], [18, 14, 18]],
                             "width": 6, "depth": 2.2, "profile": "v_groove"},
                            {"op": "clay_blob", "center": [14, -8, 18], "radius": 9, "strength": 3.5},
                        ],
                    },
                },
            ],
            "output": "carved",
        },
    }
    r_sc = tools.call_tool("atta_model", {"spec": sc_spec})
    assert r_sc["ok"] is True, r_sc
    assert r_sc["data"]["metrics"]["topology"]["closed"] is True

    cs_spec = {
        "schema": "atta.spec/v3",
        "name": "canvas_engraved_plate",
        "model": {
            "kind": "graph",
            "units": "mm",
            "features": [
                {"id": "base", "op": "box", "args": {"size": [60, 60, 16], "center": [0, 0, 8]}},
                {
                    "id": "detail",
                    "op": "canvas_sculpt",
                    "inputs": ["base"],
                    "args": {
                        "center": [0, 0, 16],
                        "radius": 22,
                        "depth": 2.0,
                        "max_edge": 3.0,
                        "strokes": [
                            {"op": "line", "a": [-14, 0], "b": [14, 0], "width_mm": 5.0, "depth": -1.0, "profile": "v"},
                        ],
                    },
                },
            ],
            "output": "detail",
        },
    }
    r_cs = tools.call_tool("atta_model", {"spec": cs_spec})
    assert r_cs["ok"] is True, r_cs
    assert r_cs["data"]["metrics"]["topology"]["closed"] is True

    disp_spec = {
        "schema": "atta.spec/v3",
        "name": "micro_displaced_dome",
        "model": {
            "kind": "graph",
            "units": "mm",
            "features": [
                {"id": "base", "op": "sphere", "args": {"radius": 25, "center": [0, 0, 25]}},
                {
                    "id": "scales",
                    "op": "surface_displace",
                    "inputs": ["base"],
                    "args": {
                        "pattern": "worley",
                        "amplitude": 1.2,
                        "wavelength": 8.0,
                        "center": [0, 0, 50],
                        "radius": 18,
                        "max_edge": 3.0,
                    },
                },
            ],
            "output": "scales",
        },
    }
    r_dp = tools.call_tool("atta_model", {"spec": disp_spec})
    assert r_dp["ok"] is True, r_dp
    assert r_dp["data"]["metrics"]["topology"]["closed"] is True


def test_mcp_atta_sculpt_full_closed_loop(isolated_home):
    """Full end-to-end 15th MCP tool `atta_sculpt` loop:
    subd_cage -> sculpt (with freeze_ports + optical PNG) -> canvas_export ->
    canvas_apply -> micro_scan (STM + Laser + 50ms MatCap/Zebra + MCP images) ->
    quad_asset (native + optional Blender OpenVDB/QuadriFlow) + Round-Trip Verify!
    """
    # 1. Start from a clean SubD control cage
    base_res = tools.call_tool("atta_model", {"spec": _box_cage_spec()})
    assert base_res["ok"] is True, base_res
    base_id = base_res["data"]["model_id"]

    freeze_ports = [
        {"id": "base_mount", "origin": [-15, 0, 0], "axis": [0, 0, -1],
         "radius": 8, "height": 6, "falloff": 3}
    ]

    # 2. Scheme 4 Sparse SDF Sculpt + commit + 50ms optical diagnostic PNGs
    sc_res = tools.call_tool("atta_sculpt", {
        "op": "sculpt",
        "model_id": base_id,
        "voxel_size_mm": 1.6,
        "freeze_ports": freeze_ports,
        "ops": [
            {"op": "curve_carve", "points": [[-16, 0, 29], [0, 2, 29], [16, 0, 29]],
             "width": 6.0, "depth": 2.2, "profile": "v_groove"},
            {"op": "smooth_union",
             "target": {"primitive": "sphere", "center": [12, 8, 28], "radius": 8.0},
             "blend": 4.0},
        ],
        "commit": True,
        "optical": True,
        "views": ["iso"],
        "modes": ["matcap", "zebra"],
        "res": 256,
        "name": "hero_sculpted",
    })
    assert sc_res["ok"] is True, sc_res
    sculpt_id = sc_res["data"]["model_id"]
    assert sc_res["data"]["port_drift"]["passed"] is True
    # Confirm MCP multimodal image streaming finds the rendered MatCap + Zebra PNGs
    imgs_sc = tools.images_for_result(sc_res, max_images=3)
    assert len(imgs_sc) >= 2

    # 3. Export calibrated STM 2D canvas PNG
    ce_res = tools.call_tool("atta_sculpt", {
        "op": "canvas_export",
        "model_id": sculpt_id,
        "center_mm": [0, 0, 28],
        "radius_mm": 18,
        "freeze_ports": freeze_ports,
        "res": 128,
    })
    assert ce_res["ok"] is True, ce_res
    assert len(tools.images_for_result(ce_res, max_images=2)) >= 1
    canvas_spec = ce_res["data"]["canvas_spec"]

    # 4. Apply 2D vector strokes back onto the 3D surface
    ca_res = tools.call_tool("atta_sculpt", {
        "op": "canvas_apply",
        "model_id": sculpt_id,
        "canvas_spec": canvas_spec,
        "strokes": [
            {"op": "circle", "center": [-6, 6], "radius_mm": 4.5, "depth": 0.9, "ring_width_mm": 2.0},
        ],
        "depth_mm": 1.6,
        "canvas_mode": "mesh",
        "max_edge_mm": 2.5,
        "freeze_ports": freeze_ports,
        "commit": True,
        "name": "hero_canvas",
    })
    assert ca_res["ok"] is True, ca_res
    canvas_id = ca_res["data"]["model_id"]

    # 5. Scientific micro_scan (STM + Laser Curvature Comb + 50ms Optical MatCap/Zebra)
    ms_res = tools.call_tool("atta_sculpt", {
        "op": "micro_scan",
        "model_id": canvas_id,
        "reference_model_id": base_id,
        "channels": "all",
        "center_mm": [0, 0, 28],
        "radius_mm": 18,
        "plane_origin_mm": [0, 0, 15],
        "plane_normal": [0, 1, 0],
        "views": ["iso"],
        "modes": ["matcap", "zebra"],
        "res": 256,
    })
    assert ms_res["ok"] is True, ms_res
    assert "stm" in ms_res["data"]
    assert "laser" in ms_res["data"]
    assert "optical" in ms_res["data"]
    assert ms_res["data"]["stm"]["groove_depth_mm"] > 0.5
    assert 0.0 <= ms_res["data"]["laser"]["fairness_score"] <= 100.0
    assert len(tools.images_for_result(ms_res, max_images=4)) >= 3

    # 6. Native headless QuadAsset + Round-Trip Verify
    qa_native = tools.call_tool("atta_sculpt", {
        "op": "quad_asset",
        "model_id": canvas_id,
        "reference_model_id": canvas_id,
        "backend": "native",
        "freeze_ports": freeze_ports,
        "uv_mode": "box",
        "commit": True,
        "name": "hero_quad_native",
    })
    assert qa_native["ok"] is True, qa_native
    assert qa_native["data"]["backend"] == "native"
    assert qa_native["data"]["roundtrip"]["verdict"] == "pass"
    assert qa_native["data"]["quad_stats"]["has_uv"] is True
    obj_path = Path(qa_native["data"]["exports"]["obj"]["path"])
    assert obj_path.is_file()
    assert "vt " in obj_path.read_text(encoding="utf-8")

    # 7. Blender 5.2.3 LTS QuadAsset (OpenVDB + QuadriFlow + UV + Port-Freeze + Round-Trip Verify)
    if blender_available():
        qa_bl = tools.call_tool("atta_sculpt", {
            "op": "quad_asset",
            "model_id": base_id,
            "reference_model_id": base_id,
            "backend": "blender",
            "refine": {"voxel_size_mm": 2.0, "smooth_iters": 1, "quadriflow": True, "target_faces": 600},
            "freeze_ports": freeze_ports,
            "port_tol_mm": 1.0,
            "uv_mode": "smart",
            "name": "hero_quad_blender",
        })
        assert qa_bl["ok"] is True, qa_bl
        assert qa_bl["data"]["backend"] == "blender"
        assert qa_bl["data"]["quad_stats"]["quad_ratio"] >= 0.80
        assert qa_bl["data"]["roundtrip"]["watertight"] is True
        assert qa_bl["data"]["roundtrip"]["port_drift"]["passed"] is True


def test_mesh_is_watertight_and_python_sdk_doc():
    """Verify Mesh.is_watertight convenience property and docs/PYTHON_SDK.md presence."""
    import numpy as np
    from atta import primitives as P
    from atta.mesh import Mesh

    cube = P.box((0.02, 0.02, 0.02))
    assert cube.is_watertight is True
    assert cube.topology()["closed"] is True

    open_tri = Mesh(
        np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0]]),
        np.array([[0, 1, 2]]),
    )
    assert open_tri.is_watertight is False
    assert open_tri.topology()["closed"] is False

    sdk_doc = Path(__file__).resolve().parents[1] / "docs" / "PYTHON_SDK.md"
    assert sdk_doc.is_file()
    txt = sdk_doc.read_text(encoding="utf-8")
    assert "is_watertight" in txt and "post_smooth_iters" in txt and "smooth_union" in txt
