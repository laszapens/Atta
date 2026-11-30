# -*- coding: utf-8 -*-
"""Comprehensive verification suite for Atta's pure NumPy/SciPy 2D constraint sketch solver."""

from __future__ import annotations

import math

import pytest

from atta import engine, features, sketch2d, spec
from atta.agent import tools
from atta.errors import AttaError


def _bell_crank_sketch(span_mm=50.0, r1_mm=15.0, r2_mm=9.0, hole1_d=12.0, hole2_d=8.0) -> dict:
    """Two tangent-connected bosses with concentric through-holes."""
    return {
        "entities": [
            {"id": "c1", "type": "point", "x": 0.0, "y": 0.0, "fixed": True},
            {"id": "c2", "type": "point", "x": 52.0, "y": 3.0},
            {"id": "p1", "type": "point", "x": 2.0, "y": 14.0},
            {"id": "p2", "type": "point", "x": 49.0, "y": 8.0},
            {"id": "p3", "type": "point", "x": 49.0, "y": -8.0},
            {"id": "p4", "type": "point", "x": 2.0, "y": -14.0},
            {"id": "a_left", "type": "arc", "center": "c1", "p1": "p1", "p2": "p4", "radius": 15.0, "cw": False, "tag": "boss_l"},
            {"id": "a_right", "type": "arc", "center": "c2", "p1": "p3", "p2": "p2", "radius": 9.0, "cw": False, "tag": "boss_r"},
            {"id": "l_top", "type": "line", "p1": "p1", "p2": "p2", "tag": "top_edge"},
            {"id": "l_bot", "type": "line", "p1": "p4", "p2": "p3", "tag": "bot_edge"},
            {"id": "h1", "type": "circle", "center": [1.0, 1.0], "radius": 6.0, "tag": "bore_l"},
            {"id": "h2", "type": "circle", "center": [48.0, 2.0], "radius": 4.0, "tag": "bore_r"},
        ],
        "constraints": [
            {"id": "c2_h", "type": "horizontal", "a": "c1", "b": "c2"},
            {"id": "span", "type": "distance", "a": "c1", "b": "c2", "value": span_mm},
            {"id": "r1", "type": "radius", "entity": "a_left", "value": r1_mm},
            {"id": "r2", "type": "radius", "entity": "a_right", "value": r2_mm},
            {"id": "t1", "type": "tangent", "a": "l_top", "b": "a_left"},
            {"id": "t2", "type": "tangent", "a": "l_top", "b": "a_right"},
            {"id": "t3", "type": "tangent", "a": "l_bot", "b": "a_left"},
            {"id": "t4", "type": "tangent", "a": "l_bot", "b": "a_right"},
            {"id": "hc1", "type": "concentric", "a": "h1", "b": "a_left"},
            {"id": "hc2", "type": "concentric", "a": "h2", "b": "a_right"},
            {"id": "hd1", "type": "diameter", "entity": "h1", "value": hole1_d},
            {"id": "hd2", "type": "diameter", "entity": "h2", "value": hole2_d},
        ],
    }


def test_tangent_arc_bell_crank_analytic_precision_and_extrusion(tmp_path, monkeypatch):
    monkeypatch.setenv("ATTA_HOME", str(tmp_path))
    sk = _bell_crank_sketch()
    res = sketch2d.solve_sketch(sk, include_ascii=True)

    assert res["ok"] is True
    assert res["status"] == "fully_constrained"
    assert res["dof"]["dof"] == 0
    assert res["max_residual_mm"] < 1e-4
    assert res["n_outer_loops"] == 1
    assert res["n_holes"] == 2
    assert res["ascii"] and any("o" in row for row in res["ascii"])

    # Exact external tangent geometry: sin(alpha) = (15 - 9) / 50 = 0.12
    sin_a = (15.0 - 9.0) / 50.0
    cos_a = math.sqrt(1.0 - sin_a * sin_a)
    assert res["points"]["p1"][0] == pytest.approx(15.0 * sin_a, abs=1e-4)
    assert res["points"]["p1"][1] == pytest.approx(15.0 * cos_a, abs=1e-4)
    assert res["points"]["p2"][0] == pytest.approx(50.0 + 9.0 * sin_a, abs=1e-4)
    assert res["points"]["p2"][1] == pytest.approx(9.0 * cos_a, abs=1e-4)

    # Extrude directly in Spec v3 graph -> closed genus-2 solid!
    doc = {
        "schema": "atta.spec/v3",
        "name": "bell_crank_link",
        "model": {
            "kind": "graph",
            "features": [
                {"id": "link", "op": "extrude", "args": {"sketch": sk, "height": 8.0}},
            ],
        },
    }
    assert spec.validate_spec(doc)["ok"]
    built = engine.model(spec=doc, quality="draft")
    assert built["status"] == "ok"
    assert built["facts"]["closed"] is True
    assert built["facts"]["genus"] == 2  # 2 concentric through-holes!
    assert built["facts"]["size_mm"][2] == pytest.approx(8.0, abs=0.05)

    ver = engine.verify(built["model_id"], level="standard")
    assert ver["verdict"] == "pass"


def test_construction_geometry_symmetry_midpoint_parallel_perp_angle_equal():
    # Symmetric trapezoid bracket with construction centerline, midpoint anchor,
    # equal slanted sides, 60-deg side angle, and a bolt circle construction ring
    sk = {
        "entities": [
            {"id": "o", "type": "point", "x": 0.0, "y": 0.0, "fixed": True},
            {"id": "top_axis", "type": "point", "x": 0.0, "y": 40.0, "fixed": True},
            {"id": "axis_y", "type": "line", "p1": "o", "p2": "top_axis", "construction": True},
            {"id": "p0", "type": "point", "x": -22.0, "y": 1.0},
            {"id": "p1", "type": "point", "x": 21.0, "y": -1.0},
            {"id": "p2", "type": "point", "x": 11.0, "y": 24.0},
            {"id": "p3", "type": "point", "x": -12.0, "y": 26.0},
            {"id": "bot", "type": "line", "p1": "p0", "p2": "p1"},
            {"id": "right", "type": "line", "p1": "p1", "p2": "p2"},
            {"id": "top", "type": "line", "p1": "p2", "p2": "p3"},
            {"id": "left", "type": "line", "p1": "p3", "p2": "p0"},
            # Construction bolt circle + center point constrained on it
            {"id": "bcd", "type": "circle", "center": "o", "radius": 10.0, "construction": True},
            {"id": "hc", "type": "point", "x": 0.0, "y": 12.0},
            {"id": "hole", "type": "circle", "center": "hc", "radius": 3.0},
        ],
        "constraints": [
            {"type": "horizontal", "entity": "bot"},
            {"type": "parallel", "a": "bot", "b": "top"},
            {"type": "midpoint", "point": "o", "line": "bot"},
            {"type": "length", "entity": "bot", "value": 40.0},
            {"type": "symmetric", "a": "p2", "b": "p3", "axis": "axis_y"},
            {"type": "equal", "a": "left", "b": "right"},
            {"type": "distance_y", "a": "p0", "b": "p3", "value": 20.0},
            {"type": "angle", "a": "bot", "b": "right", "value_deg": 120.0},
            {"type": "radius", "entity": "bcd", "value": 10.0},
            {"type": "point_on_line", "point": "hc", "line": "axis_y"},
            {"type": "point_on_circle", "point": "hc", "circle": "bcd"},
            {"type": "radius", "entity": "hole", "value": 3.0},
        ],
    }
    res = sketch2d.solve_sketch(sk)
    assert res["ok"] is True
    assert res["n_outer_loops"] == 1
    assert res["n_holes"] == 1  # construction bcd excluded, real hole kept!
    # bot is [-20, 0] -> [20, 0]
    assert res["points"]["p0"] == pytest.approx([-20.0, 0.0], abs=1e-4)
    assert res["points"]["p1"] == pytest.approx([20.0, 0.0], abs=1e-4)
    # 60-deg inward slant over dy=20 => dx = 20 / tan(60) = 11.547005 => p2.x = 20 - 11.547005
    expected_x2 = 20.0 - 20.0 / math.tan(math.radians(60.0))
    assert res["points"]["p2"][0] == pytest.approx(expected_x2, abs=1e-3)
    assert res["points"]["p3"][0] == pytest.approx(-expected_x2, abs=1e-3)
    assert res["points"]["hc"] == pytest.approx([0.0, 10.0], abs=1e-4)


def test_tangent_circle_circle_collinear_perpendicular_and_point_to_line_distance():
    sk = {
        "entities": [
            {"id": "a", "type": "point", "x": 0.0, "y": 0.0, "fixed": True},
            {"id": "b", "type": "point", "x": 20.0, "y": 0.0},
            {"id": "c", "type": "point", "x": 45.0, "y": 2.0},
            {"id": "d", "type": "point", "x": 45.0, "y": 25.0},
            {"id": "l1", "type": "line", "p1": "a", "p2": "b"},
            {"id": "l2", "type": "line", "p1": "b", "p2": "c"},
            {"id": "l3", "type": "line", "p1": "c", "p2": "d"},
            {"id": "c1", "type": "circle", "center": [10.0, 10.0], "radius": 5.0},
            {"id": "c2", "type": "circle", "center": [24.0, 10.0], "radius": 8.0},
        ],
        "constraints": [
            {"type": "horizontal", "entity": "l1"},
            {"type": "length", "entity": "l1", "value": 20.0},
            {"type": "collinear", "a": "l1", "b": "l2"},
            {"type": "length", "entity": "l2", "value": 25.0},
            {"type": "perpendicular", "a": "l2", "b": "l3"},
            {"type": "length", "entity": "l3", "value": 20.0},
            {"type": "fix", "entity": "c1.center", "x": 10.0, "y": 10.0},
            {"type": "radius", "entity": "c1", "value": 5.0},
            {"type": "radius", "entity": "c2", "value": 8.0},
            {"type": "tangent", "a": "c1", "b": "c2", "mode": "external"},
            {"type": "distance", "a": "c2.center", "b": "l1", "value": 10.0},
        ],
    }
    res = sketch2d.solve_sketch(sk)
    assert res["ok"] is True
    assert res["points"]["c"] == pytest.approx([45.0, 0.0], abs=1e-4)
    assert abs(res["points"]["d"][0] - 45.0) < 1e-4
    assert abs(abs(res["points"]["d"][1]) - 20.0) < 1e-4
    # c1 center=(10,10) r=5, c2 r=8 at y=10 external tangent => c2.x = 23.0
    c2_ctr = res["circles"]["c2"]["center"]
    assert c2_ctr[1] == pytest.approx(10.0, abs=1e-4)
    assert math.hypot(c2_ctr[0] - 10.0, c2_ctr[1] - 10.0) == pytest.approx(13.0, abs=1e-4)


def test_under_constrained_dof_modes_and_conflict_attribution():
    # Under-constrained rectangle (missing width) => exact DOF = 1 along X
    under = {
        "entities": [
            {"id": "p0", "type": "point", "x": 0, "y": 0, "fixed": True},
            {"id": "p1", "type": "point", "x": 30, "y": 0},
            {"id": "p2", "type": "point", "x": 30, "y": 20},
            {"id": "p3", "type": "point", "x": 0, "y": 20},
            {"id": "l0", "type": "line", "p1": "p0", "p2": "p1"},
            {"id": "l1", "type": "line", "p1": "p1", "p2": "p2"},
            {"id": "l2", "type": "line", "p1": "p2", "p2": "p3"},
            {"id": "l3", "type": "line", "p1": "p3", "p2": "p0"},
        ],
        "constraints": [
            {"type": "horizontal", "entity": "l0"},
            {"type": "vertical", "entity": "l1"},
            {"type": "horizontal", "entity": "l2"},
            {"type": "vertical", "entity": "l3"},
            {"type": "length", "entity": "l3", "value": 20.0},
        ],
    }
    ru = sketch2d.solve_sketch(under)
    assert ru["ok"] is True
    assert ru["status"] == "under_constrained"
    assert ru["dof"]["dof"] == 1
    assert len(ru["dof"]["modes"]) == 1
    mode_vars = {c["var"] for c in ru["dof"]["modes"][0]["components"]}
    assert mode_vars <= {"p1.x", "p2.x"}

    # Conflicting constraints => detected + leave-one-out conflict attribution + fail-closed in extrude
    conflict = {
        "entities": [
            {"id": "p0", "type": "point", "x": 0, "y": 0, "fixed": True},
            {"id": "p1", "type": "point", "x": 20, "y": 0},
            {"id": "l0", "type": "line", "p1": "p0", "p2": "p1"},
        ],
        "constraints": [
            {"id": "h", "type": "horizontal", "entity": "l0"},
            {"id": "len_20", "type": "length", "entity": "l0", "value": 20.0},
            {"id": "len_35", "type": "length", "entity": "l0", "value": 35.0},
        ],
    }
    rc = sketch2d.solve_sketch(conflict)
    assert rc["ok"] is False
    assert rc["status"] == "conflicting"
    culprits = {row["constraint_id"] for row in rc["conflict_analysis"] if row["resolves_conflict"]}
    assert {"len_20", "len_35"} <= culprits

    with pytest.raises(AttaError) as ei:
        features.evaluate([{"id": "e", "op": "extrude", "args": {"sketch": conflict, "height": 5.0}}])
    assert ei.value.code == "sketch_conflict"


def test_revolve_and_sweep_with_constrained_sketch():
    # Constrained rectangular ring profile (r in [12, 22], z in [0, 15]) revolved about Z
    rev_sk = {
        "entities": [
            {"id": "p0", "type": "point", "x": 12.0, "y": 0.0, "fixed": True},
            {"id": "p1", "type": "point", "x": 20.0, "y": 1.0},
            {"id": "p2", "type": "point", "x": 21.0, "y": 14.0},
            {"id": "p3", "type": "point", "x": 13.0, "y": 16.0},
            {"id": "b", "type": "line", "p1": "p0", "p2": "p1"},
            {"id": "r", "type": "line", "p1": "p1", "p2": "p2"},
            {"id": "t", "type": "line", "p1": "p2", "p2": "p3"},
            {"id": "l", "type": "line", "p1": "p3", "p2": "p0"},
        ],
        "constraints": [
            {"type": "horizontal", "entity": "b"},
            {"type": "vertical", "entity": "r"},
            {"type": "horizontal", "entity": "t"},
            {"type": "vertical", "entity": "l"},
            {"type": "length", "entity": "b", "value": 10.0},
            {"type": "length", "entity": "l", "value": 15.0},
        ],
    }
    m_rev = features.evaluate([{"id": "ring", "op": "revolve", "args": {"sketch": rev_sk}}])
    assert m_rev.topology()["closed"] is True
    assert m_rev.topology()["genus"] == 1
    expected_vol_mm3 = math.pi * (22.0**2 - 12.0**2) * 15.0
    assert m_rev.volume() * 1e9 == pytest.approx(expected_vol_mm3, rel=0.01)

    # Constrained square section swept along a 3D path
    sq_sk = {
        "entities": [
            {"id": "p0", "type": "point", "x": -3.0, "y": -3.0, "fixed": True},
            {"id": "p1", "type": "point", "x": 3.0, "y": -3.0},
            {"id": "p2", "type": "point", "x": 3.0, "y": 3.0},
            {"id": "p3", "type": "point", "x": -3.0, "y": 3.0},
            {"id": "l0", "type": "line", "p1": "p0", "p2": "p1"},
            {"id": "l1", "type": "line", "p1": "p1", "p2": "p2"},
            {"id": "l2", "type": "line", "p1": "p2", "p2": "p3"},
            {"id": "l3", "type": "line", "p1": "p3", "p2": "p0"},
        ],
        "constraints": [
            {"type": "horizontal", "entity": "l0"},
            {"type": "vertical", "entity": "l1"},
            {"type": "horizontal", "entity": "l2"},
            {"type": "vertical", "entity": "l3"},
            {"type": "length", "entity": "l0", "value": 6.0},
            {"type": "equal", "a": "l0", "b": "l1"},
        ],
    }
    m_sw = features.evaluate([{
        "id": "bar", "op": "sweep",
        "args": {"sketch": sq_sk, "path": [[0, 0, 0], [0, 0, 20], [15, 0, 40]]},
    }])
    assert m_sw.topology()["closed"] is True


def test_mcp_atta_spec_sketch_and_parametric_variant_solving(tmp_path, monkeypatch):
    monkeypatch.setenv("ATTA_HOME", str(tmp_path))

    # 1. Interactive MCP sketch solving via atta_spec(op="sketch")
    sk_call = tools.call_tool("atta_spec", {"op": "sketch", "spec": _bell_crank_sketch()})
    assert sk_call["ok"] is True, sk_call.get("error")
    assert sk_call["data"]["status"] == "fully_constrained"
    assert sk_call["data"]["n_holes"] == 2
    assert sk_call["data"]["ascii"]

    # 2. Parametric optimization via atta_variant directly driving a constrained 2D sketch!
    param_graph = {
        "schema": "atta.spec/v3",
        "name": "param_bell_crank",
        "model": {
            "kind": "graph",
            "params": {"span": 50.0, "thickness": 8.0},
            "features": [
                {
                    "id": "link",
                    "op": "extrude",
                    "args": {
                        "sketch": _bell_crank_sketch(span_mm={"$param": "span"}),
                        "height": {"$param": "thickness"},
                    },
                }
            ],
        },
    }
    solved = tools.call_tool("atta_variant", {
        "spec": param_graph,
        "ranges": {"span": [40.0, 80.0], "thickness": [6.0, 12.0]},
        "targets": {"volume_mm3": [14800.0, 15200.0]},
        "objective": {"bbox_x": "min"},
        "strategy": "auto",
        "count": 6,
        "max_evaluations": 36,
    })
    assert solved["ok"] is True, solved.get("error")
    assert solved["data"]["feasible"] is True
    assert 14800.0 <= solved["data"]["best"]["metrics"]["volume_mm3"] <= 15200.0
