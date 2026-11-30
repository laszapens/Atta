# -*- coding: utf-8 -*-
"""Tests for non-visual 3D perception channels & perceptual assembly protocol (Atta 1.3.1beta blank-slate)."""

from __future__ import annotations

import pytest

from atta import (
    assembly,
    boolean,
    engine,
    features,
    perception_pheromone,
    perception_radar,
    perception_xray,
    primitives,
)
from atta.agent import tools


def _blank_slate_mug_spec() -> dict:
    """Thin-walled vessel with swept handle loop, built 100% from Spec v3 graph."""
    return {
        "schema": "atta.spec/v3",
        "model": {
            "kind": "graph",
            "params": {"outer_r": 40.0, "height": 95.0, "wall": 3.5, "base_t": 5.0},
            "vars": {"inner_r": "outer_r - wall"},
            "features": [
                {"id": "outer", "op": "cylinder", "args": {"radius": {"$param": "outer_r"}, "height": {"$param": "height"}, "center": [0, 0, {"$expr": "height / 2"}]}},
                {"id": "cav", "op": "cylinder", "args": {"radius": {"$expr": "inner_r"}, "height": {"$expr": "height"}, "center": [0, 0, {"$expr": "base_t + height / 2"}]}},
                {"id": "cup", "op": "difference", "inputs": ["outer", "cav"]},
                {"id": "handle", "op": "sweep", "args": {
                    "section_xy": {"$expr": "circle(5.0, 14)"},
                    "path": {"$expr": "catmull([[37,0,68],[56,0,70],[66,0,50],[56,0,28],[37,0,30]], 10)"},
                }},
                {"id": "mug", "op": "union", "inputs": ["cup", "handle"]},
            ],
        },
    }


def _blank_slate_flange_graph() -> dict:
    """Flange with central bore (r=16mm) + 6 bolt holes, built 100% from Spec v3 graph."""
    return {
        "params": {"outer_r": 55.0, "hub_r": 26.0, "bore_r": 16.0, "plate_h": 14.0, "hub_h": 28.0, "pcd_r": 42.0},
        "features": [
            {"id": "plate", "op": "cylinder", "args": {"radius": {"$param": "outer_r"}, "height": {"$param": "plate_h"}, "center": [0, 0, {"$expr": "plate_h / 2"}]}},
            {"id": "hub", "op": "cylinder", "args": {"radius": {"$param": "hub_r"}, "height": {"$param": "hub_h"}, "center": [0, 0, {"$expr": "hub_h / 2"}]}},
            {"id": "body", "op": "union", "inputs": ["plate", "hub"]},
            {"id": "bore", "op": "hole", "inputs": ["body"], "args": {"radius": {"$param": "bore_r"}, "center": [0, 0, 14.0], "axis": "z"}},
            {"id": "bolts", "op": "hole", "inputs": ["bore"],
             "repeat": {"var": "i", "count": 6, "combine": "union"},
             "args": {
                 "radius": 4.0,
                 "center": [{"$expr": "pcd_r * cos(2*pi*i/6)"}, {"$expr": "pcd_r * sin(2*pi*i/6)"}, 7.0],
                 "axis": "z",
             }},
        ],
    }


def _build_graph_mesh(graph_dict: dict):
    return features.evaluate(
        graph_dict["features"],
        params=graph_dict.get("params") or {},
        vars=graph_dict.get("vars"),
        macros=graph_dict.get("macros"),
    )


# ------------------------------------------------------------ 1. SEM + X-Ray

def test_sem_xray_mug_reveals_hollow_cavity_and_solid_base():
    mug = _build_graph_mesh(_blank_slate_mug_spec()["model"])
    res = perception_xray.scan_sem_xray(mug, view="front", width=40, braille_edges=True)

    assert len(res["sem_ascii"]) >= 8
    assert len(res["xray_thickness_ascii"]) == len(res["sem_ascii"])
    assert len(res["xray_layers_ascii"]) == len(res["sem_ascii"])
    assert res["braille_edges"] and len(res["braille_edges"]) >= 2

    tel = res["telemetry"]
    assert tel["max_layers"] >= 2
    assert tel["hollow_ratio"] > 0.5
    assert tel["cavity_mm"]["max"] > 50.0
    assert tel["thickness_mm"]["max"] > tel["thickness_mm"]["median"] * 2.0


def test_sem_xray_engraved_plate_reveals_blind_grooves():
    plate = features.evaluate([
        {"id": "p", "op": "rounded_box", "args": {"size": [140.0, 56.0, 6.0], "radius": 5.0, "center": [0, 0, 3.0]}},
        {"id": "t_raw", "op": "text_engrave", "args": {"text": "ATTA", "height": 22.0, "depth": 1.4, "stroke_width": 2.0, "at": [0.0, 0.0]}},
        {"id": "t", "op": "transform", "inputs": ["t_raw"], "args": {"translate": [0.0, 0.0, 6.0]}},
        {"id": "out", "op": "difference", "inputs": ["p", "t"]},
    ])
    res = perception_xray.scan_sem_xray(plate, view="top", width=48)
    tel = res["telemetry"]

    assert tel["thickness_mm"]["min"] < tel["thickness_mm"]["median"] - 0.5
    sem_chars = {c for row in res["sem_ascii"] for c in row if c != " "}
    xray_chars = {c for row in res["xray_thickness_ascii"] for c in row if c != " "}
    assert len(sem_chars) >= 2
    assert len(xray_chars) >= 2


# ------------------------------------------------------------ 2. Radar Pulse

def test_radar_tomography_and_symmetry_on_flange_and_gear():
    flange = _build_graph_mesh(_blank_slate_flange_graph())
    rp_flange = perception_radar.radar_perceive(flange)

    assert rp_flange["tomography"]["max_loops"] >= 7  # outer + center bore + 6 bolt holes
    assert rp_flange["internal_sonar"]["enclosure_kind"] == "through_passage"
    assert "axisymmetric" in rp_flange["angular_spectrum"]["dominant_symmetry"]

    gear = features.evaluate([
        {"id": "g", "op": "gear_solid", "args": {"teeth": 20, "module": 2.0, "thickness": 10.0, "bore_radius": 6.0}},
    ])
    rp_gear = perception_radar.radar_perceive(gear)
    assert rp_gear["internal_sonar"]["enclosure_kind"] == "through_passage"
    assert rp_gear["angular_spectrum"]["dominant_symmetry"] == "C20"


def test_radar_internal_sonar_detects_sealed_vs_open_cavity():
    mug = _build_graph_mesh(_blank_slate_mug_spec()["model"])
    s_mug = perception_radar.internal_sonar(mug)
    assert s_mug["found_cavity"] is True
    assert s_mug["enclosure_kind"] == "open_cavity"
    assert "+Z" in s_mug["escape_directions"]

    outer = primitives.box((0.04, 0.04, 0.04))
    inner = primitives.box((0.028, 0.028, 0.028))
    hollow = boolean.difference(outer, inner)
    s_sealed = perception_radar.internal_sonar(hollow)
    assert s_sealed["found_cavity"] is True
    assert s_sealed["enclosure_kind"] == "sealed_cavity"
    assert s_sealed["escape_ratio"] == 0.0


# ------------------------------------------------------ 3. Pheromone Skeleton

def test_pheromone_skeleton_detects_mug_handle_cycle_and_thin_folds():
    mug = _build_graph_mesh(_blank_slate_mug_spec()["model"])
    pp = perception_pheromone.pheromone_perceive(mug, max_dim=32)

    assert len(pp["skeleton"]["cycles"]) >= 1
    assert len(pp["skeleton"]["bottlenecks"]) >= 1
    assert pp["geodesic"]["tortuosity"] > 3.0
    assert len(pp["geodesic"]["thin_fold_hotspots"]) >= 1
    assert any("LOOP C0:" in line for line in pp["roadmap"])


def test_pheromone_skeleton_extracts_branching_tree():
    # Multi-branch Y-tree built purely from blank-slate sweep ops
    tree = features.evaluate([
        {"id": "trunk", "op": "cylinder", "args": {"radius": 5.0, "height": 30.0, "center": [0, 0, 15.0]}},
        {"id": "b1", "op": "sweep", "args": {"section_xy": {"$expr": "circle(3.5, 10)"}, "path": [[0, 0, 26], [10, 0, 40], [20, 4, 54]]}},
        {"id": "b2", "op": "sweep", "args": {"section_xy": {"$expr": "circle(3.5, 10)"}, "path": [[0, 0, 26], [-10, 4, 40], [-18, 10, 54]]}},
        {"id": "b3", "op": "sweep", "args": {"section_xy": {"$expr": "circle(3.0, 10)"}, "path": [[10, 0, 40], [14, -10, 52], [18, -16, 62]]}},
        {"id": "out", "op": "union", "inputs": ["trunk", "b1", "b2", "b3"]},
    ])
    pp = perception_pheromone.pheromone_perceive(tree, max_dim=32)

    assert len(pp["skeleton"]["nodes"]) >= 4
    assert len(pp["skeleton"]["edges"]) >= 3
    assert len(pp["skeleton"]["cycles"]) == 0


# --------------------------------------------- 4. Unified Perception & Tools

def test_perceive_channels_and_describe_passthrough(tmp_path, monkeypatch):
    monkeypatch.setenv("ATTA_HOME", str(tmp_path))
    m_res = engine.model(spec=_blank_slate_mug_spec(), name="test_mug")
    mid = m_res["model_id"]

    d_plain = engine.describe(model_id=mid, perceive=True)
    assert d_plain["perception"]["schema"] == "atta.perceive/v1"
    assert "sem_xray" not in d_plain["perception"]

    d_full = tools.call_tool("atta_describe", {
        "model_id": mid,
        "perceive": True,
        "views": ["front"],
        "channels": "all",
        "braille": True,
    })
    assert d_full["ok"] is True
    p = d_full["data"]["perception"]
    assert set(p["channels"]) == {"pheromone", "radar", "sem_xray"}
    assert "front" in p["sem_xray"]["views"]
    assert p["sem_xray"]["views"]["front"]["braille_edges"]
    assert p["radar"]["schema"] == "atta.perceive.radar/v1"
    assert p["pheromone"]["schema"] == "atta.perceive.pheromone/v1"


# -------------------------------------------- 5. Perceptual Assembly Protocol

def _flange_pin_assembly_spec(pin_r_mm: float, add_floating: bool = False) -> dict:
    parts = [
        {"id": "flange", "fixed": True, "graph": _blank_slate_flange_graph()},
        {
            "id": "shaft",
            "fixed": False,
            "graph": {
                "features": [
                    {"id": "c", "op": "cylinder", "args": {"radius": pin_r_mm, "height": 60.0}}
                ]
            },
        },
    ]
    if add_floating:
        parts.append({
            "id": "orphan_cube",
            "fixed": False,
            "transform": {"translate_mm": [120.0, 0.0, 0.0]},
            "graph": {
                "features": [
                    {"id": "b", "op": "box", "args": {"size": [15.0, 15.0, 15.0]}}
                ]
            },
        })
    return {
        "schema": "atta.spec/v3",
        "name": f"flange_pin_r{pin_r_mm}",
        "model": {
            "kind": "assembly",
            "parts": parts,
            "mates": [
                {
                    "id": "m_concentric",
                    "type": "concentric",
                    "a": "flange",
                    "port_a": "cavity_center",
                    "b": "shaft",
                    "port_b": "axis_z",
                },
                {
                    "id": "m_seat",
                    "type": "coincident",
                    "a": "flange",
                    "port_a": "cavity_center",
                    "b": "shaft",
                    "port_b": "center",
                },
            ],
        },
    }


def test_assembly_perceptual_ports_clearance_and_collision():
    built_ok = assembly.build(_flange_pin_assembly_spec(12.0))
    ver_ok = assembly.verify(built_ok, perceptual=True)
    assert ver_ok["verdict"] == "pass"
    perc_ok = ver_ok["perceptual"]
    assert perc_ok["schema"] == "atta.assembly.perceive/v1"
    assert perc_ok["xray_views"]["front"]["telemetry"]["overlap_pixels"] == 0
    sonar_ok = perc_ok["interface_sonar"][0]
    assert sonar_ok["status"] == "clearance_fit"
    assert sonar_ok["radial_gap_mm"]["min"] == pytest.approx(4.0, abs=0.35)
    assert perc_ok["diagnostics"] == []

    built_bad = assembly.build(_flange_pin_assembly_spec(22.0, add_floating=True))
    ver_bad = assembly.verify(built_bad, perceptual=True)
    assert ver_bad["verdict"] == "fail"
    perc_bad = ver_bad["perceptual"]
    assert perc_bad["xray_views"]["front"]["telemetry"]["overlap_pixels"] > 0
    assert any("!" in row for row in perc_bad["xray_views"]["front"]["part_map"])
    sonar_bad = perc_bad["interface_sonar"][0]
    assert sonar_bad["status"] == "radial_interference"
    assert sonar_bad["radial_interference_max_mm"] == pytest.approx(6.0, abs=0.35)

    codes = {d["code"] for d in perc_bad["diagnostics"]}
    assert "perceptual_collision" in codes
    assert "interface_radial_interference" in codes
    assert "floating_island" in codes
    assert "orphan_cube" in perc_bad["pheromone_graph"]["floating_parts"]


def test_engine_describe_assembly_attaches_assembly_perception(tmp_path, monkeypatch):
    monkeypatch.setenv("ATTA_HOME", str(tmp_path))
    spec = _flange_pin_assembly_spec(12.0)
    m_res = engine.model(spec=spec)
    desc = engine.describe(model_id=m_res["model_id"], perceive=True,
                           views=["front", "top"], channels="sem_xray")

    assert "assembly_perception" in desc
    ap = desc["assembly_perception"]
    assert ap["schema"] == "atta.assembly.perceive/v1"
    assert "front" in ap["xray_views"]
    assert len(ap["interface_sonar"]) == 2
