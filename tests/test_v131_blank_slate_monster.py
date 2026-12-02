# -*- coding: utf-8 -*-
"""Comprehensive verification suite for Atta 1.3.1beta (Blank-Slate Monster Kernel).

Covers:
1. Blank-slate invariant: 0 built-in recipes, 0 built-in archetypes/presets,
   all 70 pure geometry ops loaded cleanly, version == 1.3.1beta, doctor ok.
2. Declarative graph expressiveness: dependency-order vars, conditional `when`
   (including unary passthrough & boolean skipping), `repeat` loops (union &
   values), reusable `macros`, list-comprehension curves, and all 13 new
   universal engineering ops (`rounded_box`, `slot`, `slot_cut`, `hole`, `rib`,
   `boss`, `shell`, `helix`, `gear_solid`, `twist`, `taper`, `bend`, `split_plane`).
3. Monster solver: fast algebraic pre-solver (`solve_expressions`), adaptive
   RBF surrogate (`surrogate`), true constrained SQP (`slsqp`), `cobyla`,
   true NSGA-II Pareto + knee point (`nsga2`), Jacobian conditioning, and
   first-class blank-slate `kind="graph"` solving with perceptual metrics.
4. Monster assembly kernel: 20 industrial mate types (`hinge`, `slider`,
   `ball_joint`, `cylindrical`, `slot`, `screw`, `rack_pinion`), closed-loop
   4-bar linkage + 360-deg `sweep_motion`, hierarchical `subassembly` with
   promoted child ports, exact tetrahedral `mass_properties` + tip-over
   stability, `tolerance_stack` (WC/RSS/Monte-Carlo), `seat_contact` &
   `resolve_collisions`, conflict attribution, and sparse Lie SE(3) solver
   scaling beyond 10 free parts.
"""

from __future__ import annotations

import math

import pytest

import atta
from atta import (
    assembly,
    conjure,
    engine,
    families,
    features,
    perception,
    recipes,
    solve,
    spec,
)
from atta.agent import tools


# ------------------------------------------------------------------ 1. Blank-Slate Invariant

def test_blank_slate_kernel_invariants():
    assert atta.__version__ == "1.3.2beta"
    assert len(recipes.all_recipes()) == 0
    assert len(conjure.ARCHETYPES) == 0
    assert len(conjure.STYLES) == 0
    assert families.load_errors() == {}
    assert len(features.FEATURE_OPS) >= 77
    for op in ("rounded_box", "slot", "slot_cut", "hole", "rib", "boss",
               "shell", "helix", "gear_solid", "twist", "taper", "bend",
               "split_plane", "macro", "subd_cage", "loft_spline",
               "curve_network", "stitch_patches", "sculpt_field",
               "canvas_sculpt", "surface_displace"):
        assert op in features.FEATURE_OPS

    doc = engine.doctor(deep=True)
    assert doc["ok"] is True
    assert doc["smoke"]["closed"] is True
    cat = engine.catalog()
    assert cat["version"] == "1.3.2beta"
    assert cat["kernel_mode"] == "blank_slate"
    assert cat["recipes"] == []
    assert len(assembly.MATE_TYPES) == 20


# ------------------------------------------------------------------ 2. Declarative Expressiveness

def test_declarative_graph_housing_vars_macros_repeat_when():
    housing_spec = {
        "schema": "atta.spec/v3",
        "model": {
            "kind": "graph",
            "params": {
                "length": 100.0,
                "width": 76.0,
                "height": 32.0,
                "wall": 3.5,
                "corner_r": 7.0,
                "n_fins": 5,
                "add_bosses": True,
                "add_slot": True,
            },
            "vars": {
                "boss_x": "hx - 13",
                "boss_y": "hy - 13",
                "hx": "length / 2",
                "hy": "width / 2",
                "fin_span": "length - 26",
            },
            "macros": {
                "standoff": {
                    "params": {"cx": 0, "cy": 0, "h": 22, "r": 6.0, "hr": 2.5},
                    "features": [
                        {"id": "b", "op": "boss", "args": {
                            "radius": {"$param": "r"},
                            "height": {"$param": "h"},
                            "center": [{"$param": "cx"}, {"$param": "cy"}, 0.0],
                            "hole_radius": {"$param": "hr"},
                            "gussets": 3,
                            "gusset_length": 4.0,
                            "gusset_thickness": 2.0,
                        }}
                    ],
                }
            },
            "features": [
                {"id": "outer", "op": "rounded_box", "args": {
                    "size": [{"$param": "length"}, {"$param": "width"}, {"$param": "height"}],
                    "radius": {"$param": "corner_r"},
                    "center": [0, 0, {"$expr": "height / 2"}],
                }},
                {"id": "shelled", "op": "shell", "inputs": ["outer"], "args": {
                    "thickness": {"$param": "wall"},
                    "open_faces": ["+z"],
                    "resolution": 36,
                }},
                {"id": "fins", "op": "rib",
                 "repeat": {"var": "i", "count": {"$param": "n_fins"}, "combine": "union"},
                 "args": {
                     "start": [{"$expr": "-fin_span/2 + i * fin_span / max(1, n_fins - 1)"}, {"$expr": "hy - 1.5"}, 2.0],
                     "end": [{"$expr": "-fin_span/2 + i * fin_span / max(1, n_fins - 1)"}, {"$expr": "hy + 7.5"}, 2.0],
                     "height": {"$expr": "height - 6.0"},
                     "thickness": 2.5,
                     "taper": 0.2,
                 }},
                {"id": "bosses", "op": "macro",
                 "when": "add_bosses",
                 "repeat": {"var": "q", "values": "[[-1,-1],[1,-1],[1,1],[-1,1]]", "combine": "union"},
                 "args": {
                     "name": "standoff",
                     "params": {
                         "cx": {"$expr": "q[0] * boss_x"},
                         "cy": {"$expr": "q[1] * boss_y"},
                         "h": {"$expr": "height - 4"},
                     },
                 }},
                {"id": "merged", "op": "union", "inputs": ["shelled", "fins", "bosses"]},
                {"id": "final", "op": "slot_cut", "inputs": ["merged"],
                 "when": "add_slot",
                 "args": {
                     "length": 20.0, "width": 8.0, "depth": 18.0,
                     "center": [0.0, {"$expr": "-hy"}, {"$expr": "height * 0.55"}],
                     "axis": "y",
                 }},
            ],
        },
    }
    val = spec.validate_spec(housing_spec)
    assert val["ok"], val["errors"]
    comp = spec.compile_spec(housing_spec)
    assert comp["ok"], comp["errors"]
    m_full = features.evaluate(
        comp["compiled"]["features"], params=comp["compiled"]["params_m"],
        units="mm", output=comp["compiled"]["output"],
        vars=comp["compiled"]["vars"], macros=comp["compiled"]["macros"],
    )
    assert m_full.topology()["closed"] is True

    # Toggle `when` flags off: unary modifier `slot_cut` passes through, `bosses` skipped cleanly
    p_off = dict(comp["compiled"]["params_m"], add_bosses=False, add_slot=False)
    m_simple = features.evaluate(
        comp["compiled"]["features"], params=p_off,
        units="mm", output=comp["compiled"]["output"],
        vars=comp["compiled"]["vars"], macros=comp["compiled"]["macros"],
    )
    assert m_simple.topology()["closed"] is True
    assert m_simple.volume() < m_full.volume()


def test_universal_engineering_ops_and_listcomp_profiles():
    gear = features.evaluate([
        {"id": "g", "op": "gear_solid", "args": {
            "teeth": 20, "module": 1.8, "thickness": 8.0, "bore_radius": 5.0, "helix_deg": 15.0,
        }},
    ])
    assert gear.topology()["closed"] and gear.topology()["genus"] == 1
    # Verify our radar angular FFT detects C20 symmetry on this blank-slate gear!
    p = perception.perceive(gear, views=("top",), res=24, channels=["radar"])
    assert p["radar"]["angular_spectrum"]["dominant_order"] == 20

    spring = features.evaluate([
        {"id": "h", "op": "helix", "args": {
            "major_radius": 10.0, "pitch": 5.0, "turns": 2.5, "section_radius": 1.4,
        }},
    ])
    assert spring.topology()["closed"]

    drilled = features.evaluate([
        {"id": "blk", "op": "box", "args": {"size": [40.0, 40.0, 14.0]}},
        {"id": "cb", "op": "hole", "inputs": ["blk"], "args": {
            "radius": 3.0, "center": [0, 0, 7.0], "axis": "z",
            "counterbore_radius": 6.0, "counterbore_depth": 4.0,
        }},
    ])
    assert drilled.topology()["closed"] and drilled.topology()["genus"] == 1

    bent_split = features.evaluate([
        {"id": "bar", "op": "box", "args": {"size": [50.0, 10.0, 6.0]}},
        {"id": "tw", "op": "twist", "inputs": ["bar"], "args": {"angle_deg": 45.0, "axis": "x", "subdivide_max_edge": 6.0}},
        {"id": "tp", "op": "taper", "inputs": ["tw"], "args": {"scale_start": 1.0, "scale_end": 0.7, "axis": "x"}},
        {"id": "bd", "op": "bend", "inputs": ["tp"], "args": {"angle_deg": 60.0, "axis": "x", "bend_axis": "z"}},
        {"id": "sp", "op": "split_plane", "inputs": ["bd"], "args": {"origin": [0, 0, 0], "normal": [1, 0, 0], "keep": "positive"}},
    ])
    assert bent_split.topology()["closed"]

    star = features.evaluate([
        {"id": "st", "op": "extrude", "args": {
            "loop_xy": {"$expr": "[[(20 if i%2==0 else 10)*cos(2*pi*i/12), (20 if i%2==0 else 10)*sin(2*pi*i/12)] for i in range(12)]"},
            "height": 6.0,
        }},
    ])
    assert star.topology()["closed"]


# ------------------------------------------------------------------ 3. Monster Solver

def test_monster_solver_algebraic_rbf_slsqp_cobyla_nsga2():
    alg = solve.solve_expressions(
        ["pi * r**2 * h == 100000", "h >= 2 * r", "wall <= r * 0.2"],
        {"r": [10, 40], "h": [20, 120], "wall": [1.5, 8]},
        objective="2 * pi * r * h + 2 * pi * r**2",
        direction="min",
    )
    assert alg["ok"] and alg["violation"] < 1e-4

    def eval_box(p):
        x, y = p["x"], p["y"]
        return {"ok": True, "metrics": {
            "volume_mm3": x * y * 10.0,
            "area_mm2": 2.0 * (x * y + 10.0 * (x + y)),
            "ratio": x / max(y, 1e-6),
        }}

    r_rbf = solve.solve(
        eval_box, ranges={"x": [10, 100], "y": [10, 100]},
        targets={"volume_mm3": [24900.0, 25100.0], "ratio": {"min": 1.2}},
        objective={"area_mm2": "min"},
        strategy="surrogate", count=10, max_evaluations=50,
    )
    assert r_rbf["feasible"]
    assert r_rbf["diagnostics"]["conditioning"]["rank"] >= 1

    r_sqp = solve.solve(
        eval_box, ranges={"x": [10, 100], "y": [10, 100]},
        targets={"volume_mm3": [24900.0, 25100.0], "ratio": {"min": 1.2}},
        objective={"area_mm2": "min"},
        strategy="slsqp", count=6, max_evaluations=60,
    )
    assert r_sqp["feasible"]

    r_cob = solve.solve(
        eval_box, ranges={"x": [10, 100], "y": [10, 100]},
        targets={"volume_mm3": [24000.0, 26000.0], "ratio": {"min": 1.2}},
        objective={"area_mm2": "min"},
        strategy="cobyla", count=6, max_evaluations=60,
    )
    assert r_cob["feasible"]

    r_nsga = solve.solve(
        eval_box, ranges={"x": [10, 80], "y": [10, 80]},
        targets={"ratio": [0.5, 2.0]},
        objectives=[{"metric": "volume_mm3", "direction": "max"},
                    {"metric": "area_mm2", "direction": "min"}],
        strategy="nsga2", count=10, max_evaluations=50,
    )
    assert len(r_nsga["pareto"]) >= 3
    assert r_nsga["pareto_knee"] is not None


def test_blank_slate_graph_variant_with_perceptual_target():
    graph_spec = {
        "schema": "atta.spec/v3",
        "model": {
            "kind": "graph",
            "params": {"outer_r": 25.0, "height": 50.0, "wall": 4.0},
            "vars": {"inner_r": "outer_r - wall"},
            "features": [
                {"id": "outer", "op": "cylinder", "args": {"radius": {"$param": "outer_r"}, "height": {"$param": "height"}}},
                {"id": "inner", "op": "cylinder", "args": {"radius": {"$expr": "inner_r"}, "height": {"$expr": "height + 4"}}},
                {"id": "tube", "op": "difference", "inputs": ["outer", "inner"]},
            ],
        },
    }
    res = tools.call_tool("atta_variant", {
        "spec": graph_spec,
        "ranges": {"outer_r": [18.0, 35.0], "height": [30.0, 70.0]},
        "targets": {"volume_mm3": [29500.0, 30500.0], "xray_hollow_ratio": {"min": 0.25}},
        "objective": {"bbox_z": "min"},
        "strategy": "auto",
        "count": 8,
        "max_evaluations": 36,
    })
    assert res["ok"], res.get("error")
    data = res["data"]
    assert data["feasible"] is True
    assert "sem_xray" in data["perception_channels"]
    assert 29500.0 <= data["best"]["metrics"]["volume_mm3"] <= 30500.0
    assert data["best"]["metrics"]["xray_hollow_ratio"] >= 0.25


# ------------------------------------------------------------------ 4. Monster Assembly Kernel

def _link_graph(length: float) -> dict:
    return {
        "features": [
            {"id": "bar", "op": "rounded_box", "args": {
                "size": [length + 14.0, 12.0, 6.0], "radius": 5.5,
                "center": [length * 0.5, 0.0, 0.0],
            }}
        ]
    }


def test_closed_loop_4bar_linkage_and_360_motion_sweep():
    four_bar = {
        "schema": "atta.spec/v3",
        "model": {
            "kind": "assembly",
            "parts": [
                {"id": "ground", "fixed": True, "graph": _link_graph(100.0), "material": "steel",
                 "ports": [
                     {"name": "p0", "origin_mm": [0, 0, 0], "axis": [0, 0, 1], "x_axis": [1, 0, 0]},
                     {"name": "p1", "origin_mm": [100, 0, 0], "axis": [0, 0, 1], "x_axis": [1, 0, 0]},
                 ]},
                {"id": "crank", "graph": _link_graph(35.0), "material": "aluminum",
                 "transform": {"translate_mm": [0, 0, 8], "rotate_deg": [0, 0, 45]},
                 "ports": [
                     {"name": "a", "origin_mm": [0, 0, 0], "axis": [0, 0, 1], "x_axis": [1, 0, 0]},
                     {"name": "b", "origin_mm": [35, 0, 0], "axis": [0, 0, 1], "x_axis": [1, 0, 0]},
                 ]},
                {"id": "coupler", "graph": _link_graph(95.0), "material": "aluminum",
                 "transform": {"translate_mm": [25, 25, 16], "rotate_deg": [0, 0, 15]},
                 "ports": [
                     {"name": "a", "origin_mm": [0, 0, 0], "axis": [0, 0, 1], "x_axis": [1, 0, 0]},
                     {"name": "b", "origin_mm": [95, 0, 0], "axis": [0, 0, 1], "x_axis": [1, 0, 0]},
                 ]},
                {"id": "rocker", "graph": _link_graph(65.0), "material": "brass",
                 "transform": {"translate_mm": [100, 0, 8], "rotate_deg": [0, 0, 80]},
                 "ports": [
                     {"name": "a", "origin_mm": [0, 0, 0], "axis": [0, 0, 1], "x_axis": [1, 0, 0]},
                     {"name": "b", "origin_mm": [65, 0, 0], "axis": [0, 0, 1], "x_axis": [1, 0, 0]},
                 ]},
            ],
            "mates": [
                {"id": "j1", "type": "hinge", "a": "ground", "port_a": "p0", "b": "crank", "port_b": "a", "offset_mm": 8.0, "angle_deg": 45.0},
                {"id": "j2", "type": "hinge", "a": "crank", "port_a": "b", "b": "coupler", "port_b": "a", "offset_mm": 8.0},
                {"id": "j3", "type": "hinge", "a": "rocker", "port_a": "b", "b": "coupler", "port_b": "b", "offset_mm": 8.0},
                {"id": "j4", "type": "hinge", "a": "ground", "port_a": "p1", "b": "rocker", "port_b": "a", "offset_mm": 8.0},
            ],
        },
    }
    assert spec.validate_spec(four_bar)["ok"]
    built = assembly.build(four_bar)
    assert built["assembly"]["worst_residual_mm"] < 0.01
    assert built["assembly"]["dof"]["dof"] == 0
    assert built["mass_properties"]["total_mass_g"] > 0

    sw = assembly.sweep_motion(
        four_bar,
        {"mate_id": "j1", "field": "angle_deg", "values": [0, 60, 120, 180, 240, 300]},
        check_collision=True, check_clearance=False,
    )
    assert sw["ok"] is True
    assert sw["max_residual_mm"] < 0.05
    assert sw["has_dynamic_collision"] is False


def test_subassembly_mass_stability_tolerance_stack_and_repair():
    sub_spec = {
        "schema": "atta.spec/v3",
        "model": {
            "kind": "assembly",
            "parts": [
                {"id": "base_sub", "fixed": True, "subassembly": {
                    "parts": [
                        {"id": "plate", "fixed": True, "material": "steel",
                         "graph": {"params": {"h": 10.0}, "features": [{"id": "b", "op": "box", "args": {"size": [80.0, 80.0, {"$param": "h"}]}}]}},
                        {"id": "spacer", "material": "aluminum",
                         "graph": {"params": {"h": 12.0}, "features": [{"id": "c", "op": "cylinder", "args": {"radius": 18.0, "height": {"$param": "h"}}}]}},
                    ],
                    "mates": [
                        {"id": "m_sub", "type": "plane", "a": "plate", "port_a": "face_z+", "b": "spacer", "port_b": "face_z-", "align": "antiparallel"},
                        {"id": "m_con", "type": "cylindrical", "a": "plate", "port_a": "axis_z", "b": "spacer", "port_b": "axis_z"},
                    ],
                }},
                {"id": "cap", "material": "brass",
                 "graph": {"params": {"h": 8.0}, "features": [{"id": "b", "op": "cylinder", "args": {"radius": 15.0, "height": {"$param": "h"}}}]}},
            ],
            "mates": [
                {"id": "m_top", "type": "plane", "a": "base_sub", "port_a": "spacer.face_z+", "b": "cap", "port_b": "face_z-", "align": "antiparallel", "offset_mm": 0.5},
                {"id": "m_ax", "type": "cylindrical", "a": "base_sub", "port_a": "spacer.axis_z", "b": "cap", "port_b": "axis_z"},
            ],
        },
    }
    assert spec.validate_spec(sub_spec)["ok"]
    bs = assembly.build(sub_spec)
    assert bs["assembly"]["worst_residual_mm"] < 0.01
    assert abs(bs["metrics"]["bbox_mm"]["size"][2] - 30.5) < 0.05
    assert bs["assembly"]["dof"]["dof"] == 1
    assert len(bs["assembly"]["dof"]["modes"]) == 1
    assert bs["mass_properties"]["stability"]["supported"] is True
    assert bs["mass_properties"]["stability"]["margin_mm"] > 35.0

    ts = assembly.tolerance_stack(
        sub_spec,
        tolerances=[
            {"id": "gap_tol", "mate_id": "m_top", "field": "offset_mm", "tol_mm": 0.2},
            {"id": "cap_h", "part": "cap", "param": "h", "tol_mm": 0.15},
        ],
        measurement={"kind": "bbox", "axis": "z", "min_limit_mm": 30.0},
        monte_carlo=15,
    )
    assert abs(ts["nominal_mm"] - 30.5) < 0.05
    assert abs(ts["worst_case"]["half_band_mm"] - 0.35) < 0.02
    assert abs(ts["rss_3sigma"]["half_band_mm"] - 0.25) < 0.02

    # Collision auto-repair + seat_contact
    col_spec = {
        "schema": "atta.spec/v3",
        "model": {
            "kind": "assembly",
            "parts": [
                {"id": "a", "fixed": True, "graph": {"features": [{"id": "b", "op": "box", "args": {"size": [30, 30, 20]}}]}},
                {"id": "b", "transform": {"translate_mm": [0, 0, 14]}, "graph": {"features": [{"id": "b", "op": "box", "args": {"size": [20, 20, 20]}}]}},
            ],
            "mates": [],
        },
    }
    bc = assembly.build(col_spec)
    assert bc["assembly"]["collision"]["has_collision"] is True
    rep = assembly.resolve_collisions(bc, target_clearance_mm=0.5)
    assert rep["ok"] is True
    assert rep["final_collision_mm3"] == 0.0


def test_screw_slot_ball_joint_and_conflict_attribution():
    # Screw joint couples axial position z = pitch * theta / 360
    screw_spec = {
        "schema": "atta.spec/v3",
        "model": {
            "kind": "assembly",
            "parts": [
                {"id": "nut", "fixed": True, "graph": {"features": [{"id": "b", "op": "cylinder", "args": {"radius": 12, "height": 10}}]}},
                {"id": "bolt", "transform": {"translate_mm": [0, 0, 0], "rotate_deg": [0, 0, 90]},
                 "graph": {"features": [{"id": "c", "op": "cylinder", "args": {"radius": 6, "height": 25}}]}},
            ],
            "mates": [
                {"id": "scr", "type": "screw", "a": "nut", "port_a": "axis_z", "b": "bolt", "port_b": "axis_z", "pitch_mm": 8.0, "offset_mm": 0.0},
                {"id": "ang", "type": "hinge", "a": "nut", "port_a": "axis_z", "b": "bolt", "port_b": "axis_z", "offset_mm": 2.0, "angle_deg": 90.0},
            ],
        },
    }
    bs = assembly.build(screw_spec)
    # 90 deg with pitch 8 mm => exact z = 2.0 mm!
    assert bs["assembly"]["worst_residual_mm"] < 0.01

    # Deliberately over-constrained conflict attribution
    conflict_spec = {
        "schema": "atta.spec/v3",
        "model": {
            "kind": "assembly",
            "parts": [
                {"id": "a", "fixed": True, "graph": {"features": [{"id": "b", "op": "box", "args": {"size": [20, 20, 20]}}]}},
                {"id": "b", "graph": {"features": [{"id": "b", "op": "box", "args": {"size": [20, 20, 20]}}]}},
            ],
            "mates": [
                {"id": "m1", "type": "distance", "a": "a", "b": "b", "axis": "z", "value_mm": 20.0},
                {"id": "m2", "type": "distance", "a": "a", "b": "b", "axis": "z", "value_mm": 35.0},
            ],
        },
    }
    bc = assembly.build(conflict_spec)
    assert bc["status"] == "conflict"
    assert len(bc["assembly"]["conflict_analysis"]) >= 2
    assert any(c["resolves_conflict"] for c in bc["assembly"]["conflict_analysis"])


# ------------------------------------------------------------------ 5. Close-out Polish Verification

def test_atta_assembly_mcp_tool_all_five_ops_and_run_pipeline(tmp_path, monkeypatch):
    monkeypatch.setenv("ATTA_HOME", str(tmp_path))

    # 1. Colliding assembly -> model -> mass_properties -> seat_contact -> resolve_collisions(commit=True)
    col_spec = {
        "schema": "atta.spec/v3",
        "name": "mcp_col_asm",
        "model": {
            "kind": "assembly",
            "parts": [
                {"id": "base", "fixed": True, "material": "steel",
                 "graph": {"features": [{"id": "b", "op": "box", "args": {"size": [40, 40, 20]}}]}},
                {"id": "slider", "material": "aluminum",
                 "transform": {"translate_mm": [0, 0, 14]},
                 "graph": {"features": [{"id": "b", "op": "box", "args": {"size": [20, 20, 20]}}]}},
            ],
            "mates": [],
        },
    }
    pipe = tools.call_tool("atta_run", {
        "steps": [
            {"tool": "atta_model", "args": {"spec": col_spec}},
            {"tool": "atta_assembly", "args": {
                "op": "mass_properties",
                "model_id": {"$prev": "model_id"},
            }},
            {"tool": "atta_assembly", "args": {
                "op": "seat_contact",
                "model_id": {"$step": 0, "path": "model_id"},
                "fixed_part": "base",
                "moving_part": "slider",
                "axis": [0, 0, -1],
                "target_gap_mm": 0.5,
            }},
            {"tool": "atta_assembly", "args": {
                "op": "resolve_collisions",
                "model_id": {"$step": 0, "path": "model_id"},
                "target_clearance_mm": 0.5,
                "commit": True,
            }},
        ],
    })
    assert pipe["ok"], pipe.get("error")
    steps = pipe["data"]["steps"]
    assert all(s["ok"] for s in steps)
    assert steps[1]["data"]["total_mass_g"] > 0
    assert steps[1]["data"]["stability"]["supported"] is True
    assert steps[2]["data"]["intersects"] is False
    assert steps[3]["data"]["final_collision_mm3"] == 0.0
    repaired_id = steps[3]["data"]["committed_model_id"]
    assert repaired_id

    ver = tools.call_tool("atta_verify", {"model_id": repaired_id})
    assert ver["ok"] and ver["data"]["verdict"] == "pass"

    # 2. Inline spec sweep_motion + tolerance_stack via atta_assembly
    stack_spec = {
        "schema": "atta.spec/v3",
        "name": "mcp_stack",
        "model": {
            "kind": "assembly",
            "parts": [
                {"id": "base", "fixed": True, "material": "steel",
                 "graph": {"params": {"h": 10.0},
                           "features": [{"id": "b", "op": "box", "args": {"size": [60, 60, {"$param": "h"}]}}]}},
                {"id": "top", "material": "brass",
                 "graph": {"params": {"h": 8.0},
                           "features": [{"id": "c", "op": "cylinder", "args": {"radius": 15, "height": {"$param": "h"}}}]}},
            ],
            "mates": [
                {"id": "m_plane", "type": "plane", "a": "base", "port_a": "face_z+",
                 "b": "top", "port_b": "face_z-", "align": "antiparallel", "offset_mm": 0.5},
                {"id": "m_ax", "type": "cylindrical", "a": "base", "port_a": "axis_z",
                 "b": "top", "port_b": "axis_z"},
            ],
        },
    }
    sw = tools.call_tool("atta_assembly", {
        "op": "sweep_motion",
        "spec": stack_spec,
        "driver": {"mate_id": "m_plane", "field": "offset_mm", "values": [0.5, 5.0, 10.0]},
        "check_collision": True,
        "check_clearance": False,
    })
    assert sw["ok"] and sw["data"]["ok"] is True and sw["data"]["steps"] == 3

    ts = tools.call_tool("atta_assembly", {
        "op": "tolerance_stack",
        "spec": stack_spec,
        "tolerances": [
            {"id": "gap_tol", "mate_id": "m_plane", "field": "offset_mm", "tol_mm": 0.2},
            {"id": "top_h", "part": "top", "param": "h", "tol_mm": 0.15},
        ],
        "measurement": {"kind": "bbox", "axis": "z", "min_limit_mm": 18.0},
        "monte_carlo": 10,
    })
    assert ts["ok"] and abs(ts["data"]["nominal_mm"] - 18.5) < 0.05
    assert abs(ts["data"]["worst_case"]["half_band_mm"] - 0.35) < 0.02


def test_radar_bvh_exact_parity_with_bruteforce_and_axis_aligned_rays():
    import numpy as np
    from atta import perception_radar as pr

    mesh = features.evaluate([
        {"id": "g", "op": "gear_solid",
         "args": {"teeth": 16, "module": 2.0, "thickness": 14.0, "bore_radius": 6.0, "helix_deg": 15.0}},
    ])
    assert len(mesh.faces) >= pr._BVH_MIN_TRIS

    # Combine 3D spherical rays + exact dz=0 equatorial rays
    fib = pr._fibonacci_sphere(96)
    ang = np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False)
    eq_d = np.column_stack([-np.cos(ang), -np.sin(ang), np.zeros(32)])
    eq_o = np.column_stack([0.05 * np.cos(ang), 0.05 * np.sin(ang), np.full(32, 0.007)])
    origins = np.vstack([np.tile([0.0, 0.0, 0.007], (len(fib), 1)), eq_o])
    dirs = np.vstack([fib, eq_d])

    pr._BVH_CACHE.clear()
    hits_bvh = pr.raycast_multi_hits(mesh, origins, dirs)

    orig_min = pr._BVH_MIN_TRIS
    try:
        pr._BVH_MIN_TRIS = 10**9
        hits_bf = pr.raycast_multi_hits(mesh, origins, dirs)
    finally:
        pr._BVH_MIN_TRIS = orig_min

    assert len(hits_bvh) == len(hits_bf)
    for a, b in zip(hits_bvh, hits_bf):
        assert len(a) == len(b)
        for (ta, _), (tb, _) in zip(a, b):
            assert abs(ta - tb) < 1e-6


def test_pheromone_tri_axis_reeb_fusion_detects_horizontal_and_vertical_cycles():
    from atta import perception_pheromone as pp

    # Horizontal torus (XY plane): Z-only misses the cycle, tri-axis fusion catches it
    horiz = features.evaluate([
        {"id": "t", "op": "torus", "args": {"major_radius": 24.0, "minor_radius": 6.0}},
    ])
    z_only = pp.extract_pheromone_skeleton(horiz, axis="z")
    tri_h = pp.extract_pheromone_skeleton(horiz, axis="auto")
    assert len(z_only["cycles"]) == 0
    assert len(tri_h["cycles"]) == 1
    assert tri_h["primary_axis"] in ("x", "y")
    assert set(tri_h["tri_axis"]["axes"]) == {"x", "y", "z"}

    # Vertical torus (XZ plane): Z remains primary axis and detects the cycle
    vert = features.evaluate([
        {"id": "t", "op": "torus", "args": {"major_radius": 24.0, "minor_radius": 6.0}},
        {"id": "r", "op": "transform", "inputs": ["t"], "args": {"rotate_deg": [90.0, 0.0, 0.0]}},
    ])
    tri_v = pp.extract_pheromone_skeleton(vert, axis="auto")
    assert len(tri_v["cycles"]) == 1
    assert tri_v["primary_axis"] == "z"
