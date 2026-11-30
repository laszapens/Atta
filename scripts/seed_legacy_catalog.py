# -*- coding: utf-8 -*-
"""Compress all 46 legacy Atta v1.2.3beta built-in recipes + 4 reusable macros
+ 2 closed-loop SE(3) assemblies into verified ATTA-SEED v1 seeds stored in
the workspace seed hub.

Every single seed is pure declarative JSON (zero executable Python) and MUST
pass the unified 4-stage ``seed_gate`` (security, OAT parameter sensitivity,
nominal + extremes + 6-case LHS watertight/topology fuzzing, and objective
4-channel phenotype passport computation).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import atta  # noqa: E402
from atta import seed_hub, seeds  # noqa: E402
from atta.version import SCHEMA_SPEC  # noqa: E402


def _p(default, lo=None, hi=None, *, ptype=None, unit="mm", choices=None, doc=""):
    if ptype is None:
        if choices is not None:
            ptype = "enum"
        elif isinstance(default, bool):
            ptype = "bool"
        elif isinstance(default, int):
            ptype = "int"
        else:
            ptype = "float"
    out = {"type": ptype, "default": default}
    if lo is not None:
        out["min"] = lo
    if hi is not None:
        out["max"] = hi
    if choices is not None:
        out["choices"] = list(choices)
    if unit and ptype in ("float", "int"):
        out["unit"] = unit
    if doc:
        out["doc"] = doc
    return out


def _g(features, *, vars=None, macros=None, output=None):
    m = {"kind": "graph", "units": "mm", "features": features}
    if vars:
        m["vars"] = vars
    if macros:
        m["macros"] = macros
    if output:
        m["output"] = output
    return {"schema": SCHEMA_SPEC, "model": m}


def _entry(
    name,
    source,
    params,
    *,
    kind="part",
    domain="general",
    process="fdm_print",
    tags=(),
    summary="",
    constraints=(),
    presets=None,
    genus_rules=None,
    thin_feature=False,
):
    return {
        "name": name,
        "kind": kind,
        "source": source,
        "params": params,
        "domain": domain,
        "process": process,
        "tags": list(tags),
        "summary": summary,
        "constraints": list(constraints),
        "presets": dict(presets or {}),
        "genus_rules": list(genus_rules or []),
        "thin_feature": thin_feature,
    }


def build_catalog_entries() -> list[dict]:
    entries: list[dict] = []

    # ====================================================================== #
    # BATCH A — Products, Basic Parts, Primitives & Surfaces (13 recipes)
    # ====================================================================== #

    # 1. product.mug
    entries.append(_entry(
        "product.mug",
        _g([
            {"id": "body", "op": "revolve", "args": {
                "segments": 40,
                "profile_rz": {"$expr": (
                    "[[0, 0], [outer_r, 0], [outer_r, height], "
                    "[outer_r - wall, height], [outer_r - wall, base_t], [0, base_t]]"
                )},
            }},
            {"id": "handle", "op": "sweep", "args": {
                "section_xy": {"$expr": "circle(handle_r, 16)"},
                "path": {"$expr": (
                    "bezier(["
                    "[outer_r - wall*0.6, 0, height*0.76], "
                    "[outer_r + handle_reach, 0, height*0.80], "
                    "[outer_r + handle_reach, 0, height*0.22], "
                    "[outer_r - wall*0.6, 0, height*0.26]"
                    "], 20)"
                )},
                "closed": False,
            }},
            {"id": "out", "op": "union", "inputs": ["body", "handle"]},
        ]),
        {
            "outer_r": _p(42.0, 30.0, 58.0, doc="Cup outer radius"),
            "height": _p(95.0, 65.0, 130.0, doc="Cup height"),
            "wall": _p(4.0, 2.5, 7.0, doc="Wall thickness"),
            "base_t": _p(6.0, 3.5, 12.0, doc="Bottom thickness"),
            "handle_reach": _p(32.0, 20.0, 48.0, doc="Handle radial reach"),
            "handle_r": _p(6.0, 4.0, 9.0, doc="Handle cross-section radius"),
        },
        domain="consumer", process="injection",
        tags=["mug", "cup", "drinkware", "handle", "vessel", "马克杯", "水杯"],
        summary="Parametric ceramic mug with hollow revolved body and swept D-handle",
        constraints=["wall < outer_r * 0.3", "base_t < height * 0.25", "handle_r * 2.5 < height * 0.45"],
        presets={"espresso": {"outer_r": 32.0, "height": 68.0, "handle_reach": 22.0}},
    ))

    # 2. product.bowl
    entries.append(_entry(
        "product.bowl",
        _g([
            {"id": "shell_body", "op": "revolve", "args": {
                "segments": 48,
                "profile_rz": {"$expr": (
                    "[[0, 0]] + "
                    "[[base_r + (rim_r - base_r)*(t**0.65), height*t] for t in linspace(0, 1, 10)] + "
                    "[[max(2.0, base_r + (rim_r - base_r)*(t**0.65) - wall), base_t + (height - base_t)*t] "
                    "for t in linspace(1, 0, 10)] + [[0, base_t]]"
                )},
            }},
            {"id": "out", "op": "lobes", "inputs": ["shell_body"], "args": {
                "count": {"$param": "flutes"},
                "amplitude": {"$param": "flute_amp"},
                "twist_deg": {"$param": "twist_deg"},
            }},
        ]),
        {
            "rim_r": _p(75.0, 45.0, 120.0, doc="Top rim radius"),
            "base_r": _p(36.0, 20.0, 65.0, doc="Foot base radius"),
            "height": _p(58.0, 32.0, 95.0, doc="Bowl height"),
            "wall": _p(4.5, 2.5, 8.0, doc="Wall thickness"),
            "base_t": _p(6.0, 3.5, 11.0, doc="Floor thickness"),
            "flutes": _p(12, 4, 24, unit="count", doc="Radial lobe flutes"),
            "flute_amp": _p(0.04, 0.01, 0.08, unit="ratio", doc="Lobe modulation amplitude"),
            "twist_deg": _p(18.0, -45.0, 45.0, unit="deg", doc="Helical twist angle"),
        },
        domain="consumer", process="fdm_print",
        tags=["bowl", "vessel", "fluted", "tableware", "碗", "器皿"],
        summary="Fluted thin-walled parametric bowl with curved profile and radial lobes",
        constraints=["base_r < rim_r * 0.85", "wall < base_r * 0.35", "base_t < height * 0.35"],
    ))

    # 3. product.vase
    entries.append(_entry(
        "product.vase",
        _g([
            {"id": "raw", "op": "revolve", "args": {
                "segments": 48,
                "profile_rz": {"$expr": (
                    "[[0, 0]] + "
                    "[[base_r + (belly_r - base_r)*sin(pi*t)**1.2 + (neck_r - base_r)*(t**2.2), height*t] "
                    "for t in linspace(0, 1, 14)] + "
                    "[[max(3.0, base_r + (belly_r - base_r)*sin(pi*t)**1.2 + (neck_r - base_r)*(t**2.2) - wall), "
                    "base_t + (height - base_t)*t] for t in linspace(1, 0, 14)] + [[0, base_t]]"
                )},
            }},
            {"id": "out", "op": "lobes", "inputs": ["raw"], "args": {
                "count": {"$param": "lobes_n"},
                "amplitude": {"$param": "lobe_amp"},
                "twist_deg": {"$param": "twist_deg"},
            }},
        ]),
        {
            "height": _p(160.0, 90.0, 240.0),
            "base_r": _p(32.0, 20.0, 50.0),
            "belly_r": _p(52.0, 32.0, 78.0),
            "neck_r": _p(26.0, 16.0, 44.0),
            "wall": _p(4.0, 2.5, 7.0),
            "base_t": _p(6.0, 4.0, 12.0),
            "lobes_n": _p(10, 4, 20, unit="count"),
            "lobe_amp": _p(0.05, 0.01, 0.09, unit="ratio"),
            "twist_deg": _p(60.0, -120.0, 120.0, unit="deg"),
        },
        domain="consumer", process="fdm_print",
        tags=["vase", "twisted", "fluted", "decor", "vessel", "花瓶", "扭转"],
        summary="Twisted fluted vase with parametric belly, neck constriction, and hollow interior",
        constraints=["wall < neck_r * 0.4", "wall < base_r * 0.4", "belly_r >= base_r", "base_t < height * 0.2"],
    ))

    # 4. product.bottle
    entries.append(_entry(
        "product.bottle",
        _g([
            {"id": "outer", "op": "loft", "args": {
                "closed_ring": True, "caps": True,
                "rings": {"$expr": (
                    "[[[body_r*cos(t), body_r*sin(t), 0] for t in linspace(0, tau*(1-1/28), 28)],"
                    "[[body_r*cos(t), body_r*sin(t), shoulder_z] for t in linspace(0, tau*(1-1/28), 28)],"
                    "[[neck_r*cos(t), neck_r*sin(t), neck_z] for t in linspace(0, tau*(1-1/28), 28)],"
                    "[[neck_r*cos(t), neck_r*sin(t), height] for t in linspace(0, tau*(1-1/28), 28)]]"
                )},
            }},
            {"id": "inner", "op": "loft", "args": {
                "closed_ring": True, "caps": True,
                "rings": {"$expr": (
                    "[[[(body_r-wall)*cos(t), (body_r-wall)*sin(t), wall] for t in linspace(0, tau*(1-1/28), 28)],"
                    "[[(body_r-wall)*cos(t), (body_r-wall)*sin(t), shoulder_z] for t in linspace(0, tau*(1-1/28), 28)],"
                    "[[(neck_r-wall)*cos(t), (neck_r-wall)*sin(t), neck_z] for t in linspace(0, tau*(1-1/28), 28)],"
                    "[[(neck_r-wall)*cos(t), (neck_r-wall)*sin(t), height + 2.0] for t in linspace(0, tau*(1-1/28), 28)]]"
                )},
            }},
            {"id": "out", "op": "difference", "inputs": ["outer", "inner"]},
        ], vars={
            "shoulder_z": "height * shoulder_frac",
            "neck_z": "height * min(0.92, shoulder_frac + 0.16)",
        }),
        {
            "body_r": _p(36.0, 22.0, 56.0),
            "neck_r": _p(16.0, 10.0, 26.0),
            "height": _p(170.0, 100.0, 240.0),
            "shoulder_frac": _p(0.64, 0.45, 0.72, unit="ratio"),
            "wall": _p(3.5, 2.0, 6.0),
        },
        domain="consumer", process="injection",
        tags=["bottle", "container", "vessel", "loft", "瓶子", "容器"],
        summary="Lofted hollow bottle with cylindrical body, tapered shoulder, and open neck",
        constraints=["neck_r < body_r * 0.8", "wall < neck_r * 0.45"],
    ))

    # 5. product.screw_cap
    entries.append(_entry(
        "product.screw_cap",
        _g([
            {"id": "outer", "op": "cylinder", "args": {
                "radius": {"$param": "outer_r"}, "height": {"$param": "height"}, "segments": 48,
            }},
            {"id": "knurled", "op": "lobes", "inputs": ["outer"], "args": {
                "count": {"$param": "ribs"},
                "amplitude": {"$param": "grip_amp"},
                "twist_deg": 0.0,
            }},
            {"id": "cavity", "op": "cylinder", "args": {
                "radius": {"$expr": "outer_r - wall"},
                "height": {"$expr": "height - top_t + 2.0"},
                "center": [0, 0, -2.0],
                "segments": 36,
            }},
            {"id": "shell_cap", "op": "difference", "inputs": ["knurled", "cavity"]},
            {"id": "thread", "op": "helix", "args": {
                "major_radius": {"$expr": "outer_r - wall"},
                "pitch": {"$param": "pitch"},
                "turns": {"$expr": "max(1.0, (height - top_t - 3.0) / pitch)"},
                "section_radius": {"$param": "thread_r"},
                "center": [0, 0, 2.0],
                "segments_per_turn": 24,
                "section_segments": 8,
            }},
            {"id": "out", "op": "union", "inputs": ["shell_cap", "thread"]},
        ]),
        {
            "outer_r": _p(22.0, 14.0, 40.0),
            "height": _p(18.0, 12.0, 32.0),
            "wall": _p(3.0, 2.0, 5.5),
            "top_t": _p(3.0, 2.0, 5.5),
            "ribs": _p(24, 12, 36, unit="count"),
            "grip_amp": _p(0.03, 0.01, 0.06, unit="ratio"),
            "pitch": _p(3.2, 2.0, 5.0),
            "thread_r": _p(0.9, 0.5, 1.5),
        },
        domain="consumer", process="fdm_print",
        tags=["cap", "screw_cap", "bottle_cap", "thread", "knurl", "瓶盖", "螺纹"],
        summary="Ribbed screw bottle cap with external grip flutes and internal helical thread",
        constraints=["wall < outer_r * 0.35", "top_t < height * 0.4", "pitch < height - top_t - 2.0", "thread_r < pitch * 0.42"],
    ))

    # 6. part.bracket
    entries.append(_entry(
        "part.bracket",
        _g([
            {"id": "plate", "op": "rounded_box", "args": {
                "size": [{"$param": "length"}, {"$param": "width"}, {"$param": "thickness"}],
                "radius": {"$param": "corner_r"},
                "center": [0, 0, {"$expr": "thickness / 2"}],
            }},
            {"id": "h1", "op": "hole", "inputs": ["plate"], "args": {
                "radius": {"$param": "hole_r"},
                "center": [{"$expr": "-hole_span / 2"}, 0, 0],
                "through": True,
            }},
            {"id": "out", "op": "hole", "inputs": ["h1"], "args": {
                "radius": {"$param": "hole_r"},
                "center": [{"$expr": "hole_span / 2"}, 0, 0],
                "through": True,
            }},
        ]),
        {
            "length": _p(80.0, 40.0, 160.0),
            "width": _p(32.0, 16.0, 70.0),
            "thickness": _p(6.0, 2.5, 16.0),
            "corner_r": _p(5.0, 1.5, 14.0),
            "hole_r": _p(4.0, 1.5, 10.0),
            "hole_span": _p(56.0, 22.0, 130.0),
        },
        domain="bracket", process="cnc_3axis",
        tags=["bracket", "mounting", "plate", "holes", "支架", "安装板"],
        summary="Rounded flat mounting bracket with two symmetric through-holes (genus=2)",
        constraints=[
            "corner_r < width * 0.45",
            "hole_r * 2.5 < width",
            "hole_span + hole_r * 3.0 < length",
            "hole_span > hole_r * 3.0",
        ],
    ))

    # 7. part.enclosure
    entries.append(_entry(
        "part.enclosure",
        _g([
            {"id": "outer", "op": "rounded_box", "args": {
                "size": [{"$param": "length"}, {"$param": "width"}, {"$param": "height"}],
                "radius": {"$param": "corner_r"},
                "center": [0, 0, {"$expr": "height / 2"}],
            }},
            {"id": "cavity", "op": "rounded_box", "args": {
                "size": [{"$expr": "length - 2*wall"}, {"$expr": "width - 2*wall"}, {"$expr": "height - wall + 2.0"}],
                "radius": {"$expr": "max(1.0, corner_r - wall*0.6)"},
                "center": [0, 0, {"$expr": "wall + (height - wall + 2.0)/2"}],
            }},
            {"id": "shell_box", "op": "difference", "inputs": ["outer", "cavity"]},
            {"id": "out", "op": "slot_cut", "inputs": ["shell_box"], "args": {
                "length": {"$param": "notch_w"},
                "width": {"$expr": "wall * 2.6"},
                "depth": {"$param": "notch_h"},
                "center": [0, {"$expr": "-width / 2"}, {"$expr": "height - notch_h / 2 + 0.5"}],
                "axis": "z",
            }},
        ]),
        {
            "length": _p(100.0, 50.0, 180.0),
            "width": _p(70.0, 40.0, 130.0),
            "height": _p(36.0, 18.0, 80.0),
            "wall": _p(3.5, 2.0, 7.0),
            "corner_r": _p(6.0, 2.0, 14.0),
            "notch_w": _p(18.0, 8.0, 40.0),
            "notch_h": _p(10.0, 4.0, 22.0),
        },
        domain="enclosure", process="fdm_print",
        tags=["enclosure", "housing", "box", "electronics", "case", "外壳", "电子壳体"],
        summary="Open-top rounded electronics enclosure with hollow cavity and front cable notch",
        constraints=[
            "wall < width * 0.2",
            "wall < height * 0.25",
            "corner_r < width * 0.35",
            "notch_w < length - 2*corner_r - 6",
            "notch_h < height - wall - 4",
        ],
    ))

    # 8. primitive.chamfer_box
    entries.append(_entry(
        "primitive.chamfer_box",
        _g([
            {"id": "out", "op": "rounded_box", "args": {
                "size": [{"$param": "length"}, {"$param": "width"}, {"$param": "height"}],
                "radius": {"$param": "edge_r"},
                "center": [0, 0, {"$expr": "height / 2"}],
                "segments": {"$param": "segments"},
            }},
        ]),
        {
            "length": _p(50.0, 15.0, 150.0),
            "width": _p(40.0, 15.0, 120.0),
            "height": _p(30.0, 10.0, 100.0),
            "edge_r": _p(4.0, 1.0, 12.0),
            "segments": _p(2, 1, 8, unit="count", doc="1=45deg chamfer, >1=rounded fillet"),
        },
        domain="general", process="any",
        tags=["primitive", "box", "chamfer", "rounded_box", "倒角方块", "基元"],
        summary="Parametric chamfered/filleted box primitive (segments=1 chamfer, higher=fillet)",
        constraints=["edge_r < min(length, width, height) * 0.38"],
    ))

    # 9. primitive.rounded_cylinder
    entries.append(_entry(
        "primitive.rounded_cylinder",
        _g([
            {"id": "out", "op": "revolve", "args": {
                "segments": 40,
                "profile_rz": {"$expr": (
                    "[[0, 0], [radius - bevel, 0]] + "
                    "[[radius - bevel + bevel*cos(a), bevel - bevel*sin(a)] for a in linspace(pi/2, 0, 6)] + "
                    "[[radius - bevel + bevel*cos(a), height - bevel + bevel*sin(a)] for a in linspace(0, pi/2, 6)] + "
                    "[[0, height]]"
                )},
            }},
        ]),
        {
            "radius": _p(25.0, 8.0, 80.0),
            "height": _p(50.0, 12.0, 160.0),
            "bevel": _p(4.0, 1.0, 12.0),
        },
        domain="general", process="any",
        tags=["primitive", "cylinder", "fillet", "rounded", "圆角圆柱", "基元"],
        summary="Watertight cylinder with smooth rounded top and bottom end fillets",
        constraints=["bevel < radius * 0.45", "bevel < height * 0.4"],
    ))

    # 10. primitive.tube
    entries.append(_entry(
        "primitive.tube",
        _g([
            {"id": "out", "op": "revolve", "args": {
                "segments": 44,
                "profile_rz": {"$expr": (
                    "[[inner_r + bevel, 0], [outer_r - bevel, 0], "
                    "[outer_r, bevel], [outer_r, height - bevel], "
                    "[outer_r - bevel, height], [inner_r + bevel, height], "
                    "[inner_r, height - bevel], [inner_r, bevel], [inner_r + bevel, 0]]"
                )},
            }},
        ]),
        {
            "outer_r": _p(26.0, 12.0, 80.0),
            "inner_r": _p(18.0, 5.0, 65.0),
            "height": _p(70.0, 15.0, 200.0),
            "bevel": _p(1.5, 0.4, 5.0),
        },
        domain="fluid", process="cnc_3axis",
        tags=["primitive", "tube", "pipe", "sleeve", "hollow", "空心管", "套筒"],
        summary="Chamfered hollow cylindrical tube/bushing with through bore (genus=1)",
        constraints=["inner_r < outer_r - 2.5", "bevel < (outer_r - inner_r) * 0.38", "bevel < height * 0.25"],
    ))

    # 11. primitive.wedge
    entries.append(_entry(
        "primitive.wedge",
        _g([
            {"id": "raw", "op": "extrude", "args": {
                "loop_xy": {"$expr": "[[0, 0], [length, 0], [length, back_h], [0, front_h]]"},
                "height": {"$param": "width"},
            }},
            {"id": "out", "op": "transform", "inputs": ["raw"], "args": {
                "rotate_deg": [90, 0, 0],
                "translate": [{"$expr": "-length / 2"}, {"$expr": "width / 2"}, 0],
            }},
        ]),
        {
            "length": _p(60.0, 15.0, 180.0),
            "width": _p(40.0, 10.0, 140.0),
            "front_h": _p(6.0, 2.0, 40.0),
            "back_h": _p(32.0, 10.0, 90.0),
        },
        domain="general", process="any",
        tags=["primitive", "wedge", "ramp", "slope", "楔块", "斜坡"],
        summary="Parametric sloped ramp/wedge block with controllable front and rear heights",
        constraints=["front_h < back_h - 1.0"],
    ))

    # 12. surface.panel
    entries.append(_entry(
        "surface.panel",
        _g([
            {"id": "patch", "op": "coons", "args": {
                "u_samples": 16, "v_samples": 16,
                "edges": {"$expr": (
                    "["
                    "[[x, -width/2, bow_x*sin(pi*(x+length/2)/length)] for x in linspace(-length/2, length/2, 16)],"
                    "[[length/2, y, bow_y*sin(pi*(y+width/2)/width)] for y in linspace(-width/2, width/2, 16)],"
                    "[[x, width/2, bow_x*sin(pi*(x+length/2)/length)] for x in linspace(-length/2, length/2, 16)],"
                    "[[-length/2, y, bow_y*sin(pi*(y+width/2)/width)] for y in linspace(-width/2, width/2, 16)]"
                    "]"
                )},
            }},
            {"id": "out", "op": "thicken", "inputs": ["patch"], "args": {"thickness": {"$param": "thickness"}}},
        ]),
        {
            "length": _p(120.0, 50.0, 220.0),
            "width": _p(80.0, 40.0, 160.0),
            "bow_x": _p(12.0, 2.0, 30.0),
            "bow_y": _p(6.0, 1.0, 22.0),
            "thickness": _p(4.0, 2.0, 10.0),
        },
        domain="surface", process="cnc_3axis",
        tags=["surface", "coons", "panel", "curved_shell", "曲面面板", "薄壳"],
        summary="Doubly-curved Coons surface panel thickened into a closed shell",
    ))

    # 13. surface.dome
    entries.append(_entry(
        "surface.dome",
        _g([
            {"id": "net", "op": "gordon", "args": {
                "u_samples": 16, "v_samples": 16,
                "u_curves": {"$expr": (
                    "[[[x, y, rise*(1 - (x/half_x)**2)*(1 - (y/half_y)**2)] "
                    "for x in linspace(-half_x, half_x, 12)] "
                    "for y in [-half_y, 0.0, half_y]]"
                )},
                "v_curves": {"$expr": (
                    "[[[x, y, rise*(1 - (x/half_x)**2)*(1 - (y/half_y)**2)] "
                    "for y in linspace(-half_y, half_y, 12)] "
                    "for x in [-half_x, 0.0, half_x]]"
                )},
            }},
            {"id": "out", "op": "thicken", "inputs": ["net"], "args": {"thickness": {"$param": "thickness"}}},
        ], vars={"half_x": "span_x / 2", "half_y": "span_y / 2"}),
        {
            "span_x": _p(110.0, 50.0, 200.0),
            "span_y": _p(90.0, 50.0, 180.0),
            "rise": _p(28.0, 8.0, 60.0),
            "thickness": _p(4.0, 2.0, 10.0),
        },
        domain="surface", process="fdm_print",
        tags=["surface", "gordon", "dome", "canopy", "shell", "穹顶曲面"],
        summary="Gordon curve-network dome shell thickened into a watertight roof canopy",
    ))

    # ====================================================================== #
    # BATCH B — Gears, Flanges, Assemblies, Tolerance Gauges & Ducts (13 recipes)
    # ====================================================================== #

    # 14. mechanism.gear
    entries.append(_entry(
        "mechanism.gear",
        _g([
            {"id": "body", "op": "gear_solid", "args": {
                "teeth": {"$param": "teeth"},
                "module": {"$param": "module"},
                "thickness": {"$param": "face_w"},
                "bore_radius": {"$param": "bore_r"},
            }},
            {"id": "hub", "op": "cylinder", "args": {
                "radius": {"$expr": "bore_r + hub_wall"},
                "height": {"$expr": "face_w + hub_ext"},
                "segments": 32,
            }},
            {"id": "joined", "op": "union", "inputs": ["body", "hub"]},
            {"id": "out", "op": "hole", "inputs": ["joined"], "args": {
                "radius": {"$param": "bore_r"}, "center": [0, 0, 0], "through": True,
            }},
        ]),
        {
            "teeth": _p(20, 10, 42, unit="count"),
            "module": _p(2.5, 1.5, 5.0),
            "face_w": _p(10.0, 4.0, 24.0),
            "bore_r": _p(6.0, 2.5, 14.0),
            "hub_wall": _p(5.0, 2.5, 10.0),
            "hub_ext": _p(6.0, 2.0, 14.0),
        },
        domain="transmission", process="fdm_print",
        tags=["gear", "spur_gear", "hub", "mechanism", "transmission", "直齿齿轮", "传动"],
        summary="Spur gear with raised hub boss and central bore",
        constraints=["bore_r + hub_wall < teeth * module * 0.42"],
    ))

    # 15. mechanical.gear.involute
    entries.append(_entry(
        "mechanical.gear.involute",
        _g([
            {"id": "gear", "op": "gear_solid", "args": {
                "teeth": {"$param": "teeth"},
                "module": {"$param": "module"},
                "thickness": {"$param": "face_w"},
                "helix_deg": {"$param": "helix_deg"},
                "bore_radius": {"$param": "bore_r"},
            }},
            {"id": "keyway", "op": "box", "args": {
                "size": [{"$param": "key_w"}, {"$expr": "bore_r * 0.7"}, {"$expr": "face_w + 4.0"}],
                "center": [0, {"$expr": "bore_r + key_d - bore_r * 0.35"}, {"$expr": "face_w / 2"}],
            }},
            {"id": "out", "op": "difference", "inputs": ["gear", "keyway"]},
        ]),
        {
            "teeth": _p(24, 12, 48, unit="count"),
            "module": _p(2.0, 1.5, 4.5),
            "face_w": _p(12.0, 5.0, 28.0),
            "helix_deg": _p(0.0, -20.0, 20.0, unit="deg"),
            "bore_r": _p(6.0, 3.0, 14.0),
            "key_w": _p(4.0, 2.0, 8.0),
            "key_d": _p(2.0, 1.0, 4.0),
        },
        domain="transmission", process="cnc_3axis",
        tags=["gear", "involute", "iso53", "keyway", "helical", "渐开线齿轮", "键槽"],
        summary="ISO 53 involute spur/helical gear with bore and rectangular shaft keyway",
        constraints=["bore_r + key_d + 2.5 < teeth * module * 0.43", "key_w < bore_r * 1.3"],
    ))

    # 16. mechanical.flange
    entries.append(_entry(
        "mechanical.flange",
        _g([
            {"id": "body", "op": "revolve", "args": {
                "segments": 48,
                "profile_rz": {"$expr": (
                    "[[bore_r, 0], [flange_r, 0], [flange_r, flange_t], "
                    "[neck_r, flange_t], [neck_r, flange_t + neck_h], "
                    "[bore_r, flange_t + neck_h], [bore_r, 0]]"
                )},
            }},
            {"id": "bolts", "op": "cylinder", "args": {
                "radius": {"$param": "bolt_r"},
                "height": {"$expr": "flange_t + 6.0"},
                "center": [
                    {"$expr": "pcd_r * cos(rad(ang))"},
                    {"$expr": "pcd_r * sin(rad(ang))"},
                    -3.0,
                ],
                "segments": 20,
            }, "repeat": {"var": "ang", "count": {"$param": "n_bolts"}, "start": 0, "step": {"$expr": "360.0 / n_bolts"}, "combine": "union"}},
            {"id": "out", "op": "difference", "inputs": ["body", "bolts"]},
        ]),
        {
            "flange_r": _p(50.0, 30.0, 90.0),
            "flange_t": _p(10.0, 5.0, 20.0),
            "neck_r": _p(24.0, 14.0, 45.0),
            "neck_h": _p(16.0, 6.0, 36.0),
            "bore_r": _p(15.0, 6.0, 32.0),
            "pcd_r": _p(38.0, 22.0, 74.0),
            "bolt_r": _p(3.5, 2.0, 7.0),
            "n_bolts": _p(6, 3, 12, unit="count"),
        },
        domain="bracket", process="cnc_3axis",
        tags=["flange", "pipe_flange", "bolt_circle", "mechanical", "法兰", "螺栓孔"],
        summary="Necked pipe flange with polar bolt-circle mounting holes",
        constraints=[
            "bore_r < neck_r - 3.0",
            "neck_r + bolt_r + 2.5 < pcd_r",
            "pcd_r + bolt_r + 2.5 < flange_r",
            "2 * pi * pcd_r / n_bolts > bolt_r * 3.0",
        ],
    ))

    # 17. assembly.bolt_nut
    entries.append(_entry(
        "assembly.bolt_nut",
        _g([
            {"id": "head", "op": "extrude", "args": {
                "loop_xy": {"$expr": "regpoly(head_r, 6)"},
                "height": {"$param": "head_h"},
            }},
            {"id": "shank", "op": "cylinder", "args": {
                "radius": {"$param": "shaft_r"},
                "height": {"$param": "shaft_len"},
                "center": [0, 0, {"$expr": "head_h - 0.5"}],
                "segments": 28,
            }},
            {"id": "thread", "op": "helix", "args": {
                "major_radius": {"$param": "shaft_r"},
                "pitch": {"$param": "pitch"},
                "turns": {"$expr": "max(2.0, (shaft_len - 4.0) / pitch)"},
                "section_radius": {"$expr": "pitch * 0.28"},
                "center": [0, 0, {"$expr": "head_h + 2.0"}],
                "segments_per_turn": 20, "section_segments": 6,
            }},
            {"id": "bolt", "op": "union", "inputs": ["head", "shank", "thread"]},
            {"id": "nut_raw", "op": "extrude", "args": {
                "loop_xy": {"$expr": "regpoly(head_r, 6, 0, nut_x, 0)"},
                "height": {"$param": "nut_h"},
            }},
            {"id": "nut", "op": "hole", "inputs": ["nut_raw"], "args": {
                "radius": {"$expr": "shaft_r + pitch*0.32 + clearance"},
                "center": [{"$expr": "nut_x"}, 0, 0],
                "through": True,
            }},
            {"id": "sprue", "op": "box", "args": {
                "size": [{"$expr": "nut_x"}, 3.0, 2.5],
                "center": [{"$expr": "nut_x / 2"}, 0, 1.25],
            }},
            {"id": "out", "op": "union", "inputs": ["bolt", "nut", "sprue"]},
        ], vars={"nut_x": "head_r * 2.4 + 6.0"}),
        {
            "shaft_r": _p(6.0, 4.0, 12.0),
            "shaft_len": _p(28.0, 16.0, 55.0),
            "head_r": _p(11.0, 7.5, 22.0),
            "head_h": _p(7.0, 4.0, 14.0),
            "nut_h": _p(8.0, 4.5, 16.0),
            "pitch": _p(2.5, 1.8, 4.0),
            "clearance": _p(0.35, 0.15, 0.8),
        },
        domain="fastener", process="fdm_print",
        tags=["bolt", "nut", "hex", "fastener", "thread", "螺栓", "螺母", "紧固件"],
        summary="Hex-head threaded bolt and mating hex nut linked on a breakaway print sprue",
        constraints=["head_r > shaft_r + 2.8", "pitch < shaft_len * 0.25"],
    ))

    # 18. assembly.hinge_pin
    entries.append(_entry(
        "assembly.hinge_pin",
        _g([
            {"id": "leaf_l", "op": "rounded_box", "args": {
                "size": [{"$param": "leaf_w"}, {"$param": "length"}, {"$param": "leaf_t"}],
                "radius": 2.0,
                "center": [{"$expr": "-leaf_w/2 - knuckle_r*0.5"}, 0, {"$expr": "leaf_t/2"}],
            }},
            {"id": "leaf_r", "op": "rounded_box", "args": {
                "size": [{"$param": "leaf_w"}, {"$param": "length"}, {"$param": "leaf_t"}],
                "radius": 2.0,
                "center": [{"$expr": "leaf_w/2 + knuckle_r*0.5"}, 0, {"$expr": "leaf_t/2"}],
            }},
            {"id": "barrel", "op": "cylinder", "args": {
                "radius": {"$param": "knuckle_r"},
                "height": {"$param": "length"},
                "axis": "y",
                "center": [0, {"$expr": "-length/2"}, {"$expr": "knuckle_r"}],
                "segments": 24,
            }},
            {"id": "joined", "op": "union", "inputs": ["leaf_l", "leaf_r", "barrel"]},
            {"id": "bored", "op": "hole", "inputs": ["joined"], "args": {
                "radius": {"$expr": "pin_r + clearance"},
                "axis": "y",
                "center": [0, 0, {"$expr": "knuckle_r"}],
                "through": True,
            }},
            {"id": "holes_l", "op": "cylinder", "args": {
                "radius": {"$param": "mount_r"},
                "height": {"$expr": "leaf_t + 6.0"},
                "center": [{"$expr": "-leaf_w*0.55 - knuckle_r*0.5"}, {"$expr": "yoff"}, -3.0],
                "segments": 16,
            }, "repeat": {"var": "yoff", "values": {"$expr": "[-length*0.28, length*0.28]"}, "combine": "union"}},
            {"id": "holes_r", "op": "cylinder", "args": {
                "radius": {"$param": "mount_r"},
                "height": {"$expr": "leaf_t + 6.0"},
                "center": [{"$expr": "leaf_w*0.55 + knuckle_r*0.5"}, {"$expr": "yoff"}, -3.0],
                "segments": 16,
            }, "repeat": {"var": "yoff", "values": {"$expr": "[-length*0.28, length*0.28]"}, "combine": "union"}},
            {"id": "leaves", "op": "difference", "inputs": ["bored", "holes_l", "holes_r"]},
            {"id": "pin", "op": "cylinder", "args": {
                "radius": {"$param": "pin_r"},
                "height": {"$expr": "length + 4.0"},
                "axis": "y",
                "center": [0, {"$expr": "-(length + 4.0)/2"}, {"$expr": "knuckle_r"}],
                "segments": 20,
            }},
            {"id": "cap", "op": "cylinder", "args": {
                "radius": {"$expr": "knuckle_r * 0.95"},
                "height": 3.0,
                "axis": "y",
                "center": [0, {"$expr": "-length/2 - 5.0"}, {"$expr": "knuckle_r"}],
                "segments": 20,
            }},
            {"id": "out", "op": "union", "inputs": ["leaves", "pin", "cap"]},
        ]),
        {
            "length": _p(56.0, 32.0, 100.0),
            "leaf_w": _p(22.0, 14.0, 40.0),
            "leaf_t": _p(4.0, 2.5, 7.0),
            "knuckle_r": _p(6.5, 4.5, 11.0),
            "pin_r": _p(3.0, 1.8, 5.5),
            "clearance": _p(0.4, 0.2, 0.8),
            "mount_r": _p(2.6, 1.5, 5.0),
        },
        domain="bracket", process="fdm_print",
        tags=["hinge", "pin", "knuckle", "door", "assembly", "合页", "铰链"],
        summary="Two-leaf butt hinge with mounting holes, bored knuckle barrel, and stepped pin",
        constraints=["pin_r + clearance + 1.8 < knuckle_r", "mount_r * 3.0 < leaf_w", "mount_r * 4.5 < length"],
    ))

    # 19. assembly.dovetail_joint
    entries.append(_entry(
        "assembly.dovetail_joint",
        _g([
            {"id": "socket_blk", "op": "box", "args": {
                "size": [{"$param": "width"}, {"$param": "length"}, {"$param": "height"}],
                "center": [0, 0, {"$expr": "height / 2"}],
            }},
            {"id": "slot_cut", "op": "extrude", "args": {
                "loop_xy": {"$expr": (
                    "[[-neck_w/2 - clearance, height - dt_h], "
                    "[neck_w/2 + clearance, height - dt_h], "
                    "[tail_w/2 + clearance, height + 1.0], "
                    "[-tail_w/2 - clearance, height + 1.0]]"
                )},
                "height": {"$expr": "length + 4.0"},
            }},
            {"id": "slot_rot", "op": "transform", "inputs": ["slot_cut"], "args": {
                "rotate_deg": [90, 0, 0],
                "translate": [0, {"$expr": "length/2 + 2.0"}, 0],
            }},
            {"id": "female", "op": "difference", "inputs": ["socket_blk", "slot_rot"]},
            {"id": "male_base", "op": "box", "args": {
                "size": [{"$param": "width"}, {"$param": "length"}, {"$expr": "height - dt_h"}],
                "center": [{"$expr": "width + 8.0"}, 0, {"$expr": "(height - dt_h)/2"}],
            }},
            {"id": "male_tenon", "op": "extrude", "args": {
                "loop_xy": {"$expr": (
                    "[[-neck_w/2, height - dt_h - 0.5], "
                    "[neck_w/2, height - dt_h - 0.5], "
                    "[tail_w/2, height], "
                    "[-tail_w/2, height]]"
                )},
                "height": {"$param": "length"},
            }},
            {"id": "male_tenon_t", "op": "transform", "inputs": ["male_tenon"], "args": {
                "rotate_deg": [90, 0, 0],
                "translate": [{"$expr": "width + 8.0"}, {"$expr": "length/2"}, 0],
            }},
            {"id": "bridge", "op": "box", "args": {
                "size": [10.0, 4.0, 2.5],
                "center": [{"$expr": "width/2 + 4.0"}, 0, 1.25],
            }},
            {"id": "out", "op": "union", "inputs": ["female", "male_base", "male_tenon_t", "bridge"]},
        ], vars={"tail_w": "neck_w + 2 * dt_h * tan(rad(angle_deg))"}),
        {
            "width": _p(36.0, 22.0, 70.0),
            "length": _p(40.0, 20.0, 90.0),
            "height": _p(16.0, 10.0, 32.0),
            "dt_h": _p(7.0, 4.0, 14.0),
            "neck_w": _p(10.0, 5.0, 24.0),
            "angle_deg": _p(18.0, 8.0, 32.0, unit="deg"),
            "clearance": _p(0.3, 0.1, 0.8),
        },
        domain="bracket", process="fdm_print",
        tags=["dovetail", "joint", "slide", "rail", "woodworking", "燕尾槽", "榫卯"],
        summary="Sliding dovetail male/female mating pair with parameterized angle and fit clearance",
        constraints=["dt_h < height * 0.65", "neck_w + 2*dt_h*tan(rad(angle_deg)) + 2*clearance < width - 5.0"],
    ))

    # 20. assembly.clevis_pin
    entries.append(_entry(
        "assembly.clevis_pin",
        _g([
            {"id": "base", "op": "rounded_box", "args": {
                "size": [{"$param": "width"}, {"$param": "base_len"}, {"$param": "height"}],
                "radius": 2.5,
                "center": [0, {"$expr": "-base_len/2"}, {"$expr": "height/2"}],
            }},
            {"id": "ear_l", "op": "rounded_box", "args": {
                "size": [{"$param": "ear_t"}, {"$param": "ear_len"}, {"$param": "height"}],
                "radius": 2.0,
                "center": [{"$expr": "-(slot_w/2 + ear_t/2)"}, {"$expr": "ear_len/2 - 1.0"}, {"$expr": "height/2"}],
            }},
            {"id": "ear_r", "op": "rounded_box", "args": {
                "size": [{"$param": "ear_t"}, {"$param": "ear_len"}, {"$param": "height"}],
                "radius": 2.0,
                "center": [{"$expr": "slot_w/2 + ear_t/2"}, {"$expr": "ear_len/2 - 1.0"}, {"$expr": "height/2"}],
            }},
            {"id": "u_yoke", "op": "union", "inputs": ["base", "ear_l", "ear_r"]},
            {"id": "yoke_bored", "op": "hole", "inputs": ["u_yoke"], "args": {
                "radius": {"$expr": "pin_r + clearance"},
                "axis": "x",
                "center": [0, {"$expr": "ear_len * 0.55"}, {"$expr": "height / 2"}],
                "through": True,
            }},
            {"id": "pin", "op": "cylinder", "args": {
                "radius": {"$param": "pin_r"},
                "height": {"$expr": "width + 6.0"},
                "axis": "x",
                "center": [{"$expr": "-(width + 6.0)/2"}, {"$expr": "ear_len * 0.55"}, {"$expr": "height / 2"}],
                "segments": 24,
            }},
            {"id": "pin_head", "op": "cylinder", "args": {
                "radius": {"$expr": "pin_r * 1.6"},
                "height": 3.5,
                "axis": "x",
                "center": [{"$expr": "-(width + 6.0)/2 - 3.0"}, {"$expr": "ear_len * 0.55"}, {"$expr": "height / 2"}],
                "segments": 24,
            }},
            {"id": "out", "op": "union", "inputs": ["yoke_bored", "pin", "pin_head"]},
        ], vars={"width": "slot_w + 2 * ear_t"}),
        {
            "slot_w": _p(14.0, 8.0, 30.0),
            "ear_t": _p(6.0, 3.5, 12.0),
            "ear_len": _p(26.0, 16.0, 48.0),
            "base_len": _p(18.0, 10.0, 36.0),
            "height": _p(22.0, 14.0, 40.0),
            "pin_r": _p(4.0, 2.0, 8.0),
            "clearance": _p(0.35, 0.15, 0.8),
        },
        domain="robotics", process="cnc_3axis",
        tags=["clevis", "yoke", "pin", "linkage", "joint", "叉耳", "销轴"],
        summary="U-shaped clevis yoke with cross-drilled ears and headed clevis pin",
        constraints=["pin_r + clearance + 2.5 < height / 2", "pin_r + clearance + 2.5 < ear_len * 0.45"],
    ))

    # 21. tolerance.clearance_ladder
    entries.append(_entry(
        "tolerance.clearance_ladder",
        _g([
            {"id": "bar", "op": "rounded_box", "args": {
                "size": [{"$expr": "n_steps * pitch + 10.0"}, {"$param": "width"}, {"$param": "height"}],
                "radius": 2.0,
                "center": [0, 0, {"$expr": "height / 2"}],
            }},
            {"id": "holes", "op": "cylinder", "args": {
                "radius": {"$expr": "pin_r + min_gap + i * step_gap"},
                "height": {"$expr": "height + 6.0"},
                "center": [{"$expr": "-(n_steps - 1)*pitch/2 + i*pitch"}, 0, -3.0],
                "segments": 24,
            }, "repeat": {"var": "i", "count": {"$param": "n_steps"}, "combine": "union"}},
            {"id": "out", "op": "difference", "inputs": ["bar", "holes"]},
        ]),
        {
            "n_steps": _p(5, 3, 8, unit="count"),
            "pin_r": _p(4.0, 2.0, 8.0),
            "min_gap": _p(0.15, 0.05, 0.4),
            "step_gap": _p(0.1, 0.05, 0.25),
            "pitch": _p(16.0, 10.0, 26.0),
            "width": _p(20.0, 12.0, 36.0),
            "height": _p(8.0, 4.0, 16.0),
        },
        domain="general", process="fdm_print",
        tags=["tolerance", "clearance", "calibration", "gauge", "ladder", "公差", "间隙量规"],
        summary="3D-print clearance ladder gauge with progressively stepped bore diameters",
        constraints=["(pin_r + min_gap + (n_steps - 1)*step_gap)*2.0 + 3.0 < min(pitch, width)"],
    ))

    # 22. tolerance.fit_pair_gauge
    entries.append(_entry(
        "tolerance.fit_pair_gauge",
        _g([
            {"id": "block", "op": "rounded_box", "args": {
                "size": [{"$param": "block_w"}, {"$param": "block_w"}, {"$param": "height"}],
                "radius": 2.5,
                "center": [0, 0, {"$expr": "height / 2"}],
            }},
            {"id": "ring", "op": "hole", "inputs": ["block"], "args": {
                "radius": {"$expr": "nom_r + clearance"}, "center": [0, 0, 0], "through": True,
            }},
            {"id": "plug", "op": "cylinder", "args": {
                "radius": {"$param": "nom_r"},
                "height": {"$expr": "height + 6.0"},
                "center": [{"$expr": "block_w * 0.8 + nom_r + 4.0"}, 0, 0],
                "segments": 32,
            }},
            {"id": "bridge", "op": "box", "args": {
                "size": [{"$expr": "block_w * 0.6 + 6.0"}, 3.0, 2.0],
                "center": [{"$expr": "block_w * 0.55 + 2.0"}, 0, 1.0],
            }},
            {"id": "out", "op": "union", "inputs": ["ring", "plug", "bridge"]},
        ]),
        {
            "nom_r": _p(8.0, 4.0, 16.0),
            "clearance": _p(0.25, 0.05, 0.8),
            "block_w": _p(28.0, 16.0, 52.0),
            "height": _p(10.0, 5.0, 22.0),
        },
        domain="general", process="fdm_print",
        tags=["tolerance", "iso286", "fit", "gauge", "shaft", "bore", "孔轴配合", "量规"],
        summary="ISO 286-style paired bore block and cylindrical shaft plug fit gauge",
        constraints=["(nom_r + clearance) * 2.0 + 4.0 < block_w"],
    ))

    # 23. tolerance.snap_fit
    entries.append(_entry(
        "tolerance.snap_fit",
        _g([
            {"id": "base", "op": "box", "args": {
                "size": [{"$param": "base_l"}, {"$param": "width"}, {"$param": "base_t"}],
                "center": [0, 0, {"$expr": "base_t / 2"}],
            }},
            {"id": "beam", "op": "box", "args": {
                "size": [{"$param": "beam_t"}, {"$param": "width"}, {"$param": "beam_h"}],
                "center": [{"$expr": "-base_l/2 + beam_t/2 + 2.0"}, 0, {"$expr": "base_t + beam_h/2 - 0.5"}],
            }},
            {"id": "hook", "op": "extrude", "args": {
                "loop_xy": {"$expr": (
                    "[[0, 0], [undercut, 0], [0, undercut * 1.6]]"
                )},
                "height": {"$param": "width"},
            }},
            {"id": "hook_t", "op": "transform", "inputs": ["hook"], "args": {
                "rotate_deg": [90, 0, 0],
                "translate": [{"$expr": "-base_l/2 + beam_t + 1.8"}, {"$expr": "width/2"}, {"$expr": "base_t + beam_h - undercut*1.6 - 0.5"}],
            }},
            {"id": "post", "op": "box", "args": {
                "size": [{"$param": "post_t"}, {"$param": "width"}, {"$expr": "beam_h * 0.85"}],
                "center": [{"$expr": "base_l/2 - post_t/2 - 2.0"}, 0, {"$expr": "base_t + beam_h*0.425 - 0.5"}],
            }},
            {"id": "out", "op": "union", "inputs": ["base", "beam", "hook_t", "post"]},
        ]),
        {
            "base_l": _p(36.0, 22.0, 64.0),
            "width": _p(10.0, 5.0, 24.0),
            "base_t": _p(4.0, 2.5, 8.0),
            "beam_h": _p(20.0, 12.0, 36.0),
            "beam_t": _p(2.6, 1.4, 5.0),
            "undercut": _p(2.2, 1.0, 4.5),
            "post_t": _p(4.0, 2.5, 8.0),
        },
        domain="fastener", process="fdm_print",
        tags=["snap_fit", "cantilever", "clip", "tolerance", "卡扣", "悬臂扣"],
        summary="Cantilever snap-fit beam with tapered undercut barb and reference latch post",
        constraints=["beam_t + undercut + post_t + 6.0 < base_l", "undercut * 2.0 < beam_h"],
    ))

    # 24. tolerance.hinge_gauge
    entries.append(_entry(
        "tolerance.hinge_gauge",
        _g([
            {"id": "frame", "op": "rounded_box", "args": {
                "size": [{"$expr": "n_cells * pitch + 8.0"}, {"$param": "depth"}, {"$param": "height"}],
                "radius": 2.0,
                "center": [0, 0, {"$expr": "height / 2"}],
            }},
            {"id": "bores", "op": "cylinder", "args": {
                "radius": {"$expr": "pin_r + min_gap + i * step_gap"},
                "height": {"$expr": "depth + 4.0"},
                "axis": "y",
                "center": [{"$expr": "-(n_cells - 1)*pitch/2 + i*pitch"}, {"$expr": "-depth/2 - 2.0"}, {"$expr": "height/2"}],
                "segments": 24,
            }, "repeat": {"var": "i", "count": {"$param": "n_cells"}, "combine": "union"}},
            {"id": "hollow", "op": "difference", "inputs": ["frame", "bores"]},
            {"id": "pins", "op": "cylinder", "args": {
                "radius": {"$param": "pin_r"},
                "height": {"$expr": "depth + 4.0"},
                "axis": "y",
                "center": [{"$expr": "-(n_cells - 1)*pitch/2 + i*pitch"}, {"$expr": "-depth/2 - 2.0"}, {"$expr": "height/2"}],
                "segments": 20,
            }, "repeat": {"var": "i", "count": {"$param": "n_cells"}, "combine": "union"}},
            {"id": "spine", "op": "box", "args": {
                "size": [{"$expr": "(n_cells - 1)*pitch + pin_r*2"}, 3.0, {"$expr": "pin_r * 1.4"}],
                "center": [0, {"$expr": "-depth/2 - 2.0"}, {"$expr": "height/2"}],
            }},
            {"id": "out", "op": "union", "inputs": ["hollow", "pins", "spine"]},
        ]),
        {
            "n_cells": _p(4, 2, 6, unit="count"),
            "pin_r": _p(3.0, 1.8, 5.0),
            "min_gap": _p(0.25, 0.1, 0.5),
            "step_gap": _p(0.1, 0.05, 0.25),
            "pitch": _p(14.0, 10.0, 22.0),
            "depth": _p(14.0, 8.0, 24.0),
            "height": _p(12.0, 8.0, 22.0),
        },
        domain="general", process="fdm_print",
        tags=["tolerance", "hinge", "print_in_place", "clearance", "gauge", "一体打印合页", "间隙测试"],
        summary="Print-in-place radial hinge clearance gauge with stepped coaxial pin cells",
        constraints=["(pin_r + min_gap + (n_cells - 1)*step_gap)*2.0 + 3.0 < min(pitch, height)"],
    ))

    # 25. surface.coons_duct
    entries.append(_entry(
        "surface.coons_duct",
        _g([
            {"id": "outer", "op": "loft", "args": {
                "closed_ring": True, "caps": True,
                "rings": {"$expr": (
                    "[[[lerp(max(-hx, min(hx, hx*1.414*cos(a))), round_r*cos(t*0+a), t), "
                    "lerp(max(-hy, min(hy, hy*1.414*sin(a))), round_r*sin(t*0+a), t), "
                    "t*height] for a in linspace(0, tau*(1-1/32), 32)] "
                    "for t in linspace(0, 1, 8)]"
                )},
            }},
            {"id": "inner", "op": "loft", "args": {
                "closed_ring": True, "caps": True,
                "rings": {"$expr": (
                    "[[[lerp(max(-(hx-wall), min(hx-wall, (hx-wall)*1.414*cos(a))), (round_r-wall)*cos(a), t), "
                    "lerp(max(-(hy-wall), min(hy-wall, (hy-wall)*1.414*sin(a))), (round_r-wall)*sin(a), t), "
                    "-1.0 + t*(height + 2.0)] for a in linspace(0, tau*(1-1/32), 32)] "
                    "for t in linspace(0, 1, 8)]"
                )},
            }},
            {"id": "out", "op": "difference", "inputs": ["outer", "inner"]},
        ], vars={"hx": "rect_w / 2", "hy": "rect_d / 2"}),
        {
            "rect_w": _p(60.0, 30.0, 120.0),
            "rect_d": _p(48.0, 26.0, 100.0),
            "round_r": _p(22.0, 12.0, 50.0),
            "height": _p(75.0, 35.0, 150.0),
            "wall": _p(3.0, 1.8, 6.0),
        },
        domain="fluid", process="fdm_print",
        tags=["duct", "transition", "square_to_round", "hvac", "loft", "方转圆风管", "过渡管"],
        summary="Hollow square-to-round transition airflow duct with through passage (genus=1)",
        constraints=["wall < min(rect_w, rect_d) * 0.2", "wall < round_r * 0.35"],
    ))

    # 26. surface.fillet_network
    entries.append(_entry(
        "surface.fillet_network",
        _g([
            {"id": "arm_x", "op": "rounded_box", "args": {
                "size": [{"$param": "span_x"}, {"$param": "arm_w"}, {"$param": "height"}],
                "radius": {"$param": "fillet_r"},
                "center": [0, 0, {"$expr": "height / 2"}],
            }},
            {"id": "arm_y", "op": "rounded_box", "args": {
                "size": [{"$param": "arm_w"}, {"$param": "span_y"}, {"$param": "height"}],
                "radius": {"$param": "fillet_r"},
                "center": [0, 0, {"$expr": "height / 2"}],
            }},
            {"id": "hub", "op": "cylinder", "args": {
                "radius": {"$expr": "arm_w * 0.72 + fillet_r * 0.5"},
                "height": {"$param": "height"},
                "segments": 32,
            }},
            {"id": "out", "op": "union", "inputs": ["arm_x", "arm_y", "hub"]},
        ]),
        {
            "span_x": _p(80.0, 40.0, 150.0),
            "span_y": _p(68.0, 40.0, 140.0),
            "arm_w": _p(20.0, 12.0, 36.0),
            "height": _p(16.0, 8.0, 34.0),
            "fillet_r": _p(3.5, 1.5, 7.0),
        },
        domain="surface", process="cnc_3axis",
        tags=["fillet", "junction", "cross", "blend", "surface", "圆角过渡", "十字节点"],
        summary="Crossed-arm junction block with filleted arms and blended central hub",
        constraints=["fillet_r < min(arm_w, height) * 0.4", "arm_w < min(span_x, span_y) * 0.6"],
    ))

    # ====================================================================== #
    # BATCH C — Architecture, Lattices & Patterns (12 recipes)
    # ====================================================================== #

    # 27. architecture.tower.growth
    entries.append(_entry(
        "architecture.tower.growth",
        _g([
            {"id": "tiers", "op": "rounded_box", "args": {
                "size": [
                    {"$expr": "base_w * (taper ** i)"},
                    {"$expr": "base_w * (taper ** i)"},
                    {"$expr": "tier_h + 0.5"},
                ],
                "radius": {"$expr": "max(1.5, base_w * (taper ** i) * 0.12)"},
                "center": [0, 0, {"$expr": "i * tier_h + tier_h / 2"}],
            }, "repeat": {"var": "i", "count": {"$param": "n_tiers"}, "combine": "union"}},
            {"id": "out", "op": "twist", "inputs": ["tiers"], "args": {
                "angle_deg": {"$param": "twist_deg"},
                "axis": "z",
            }},
        ]),
        {
            "base_w": _p(50.0, 26.0, 90.0),
            "tier_h": _p(16.0, 8.0, 28.0),
            "n_tiers": _p(6, 3, 10, unit="count"),
            "taper": _p(0.88, 0.78, 0.96, unit="ratio"),
            "twist_deg": _p(35.0, -90.0, 90.0, unit="deg"),
        },
        domain="architecture", process="fdm_print",
        tags=["tower", "architecture", "skyscraper", "stepped", "twist", "生长塔", "建筑"],
        summary="Parametric stepped setback architectural tower with helical twist",
    ))

    # 28. architecture.arch_vault
    entries.append(_entry(
        "architecture.arch_vault",
        _g([
            {"id": "blk", "op": "box", "args": {
                "size": [{"$expr": "arch_r*2 + pier_w*2"}, {"$param": "depth"}, {"$expr": "spring_h + arch_r + crown_t"}],
                "center": [0, 0, {"$expr": "(spring_h + arch_r + crown_t)/2"}],
            }},
            {"id": "rect_void", "op": "box", "args": {
                "size": [{"$expr": "arch_r * 2"}, {"$expr": "depth + 4.0"}, {"$expr": "spring_h + 1.0"}],
                "center": [0, 0, {"$expr": "(spring_h - 1.0)/2"}],
            }},
            {"id": "arch_void", "op": "cylinder", "args": {
                "radius": {"$param": "arch_r"},
                "height": {"$expr": "depth + 4.0"},
                "axis": "y",
                "center": [0, {"$expr": "-depth/2 - 2.0"}, {"$param": "spring_h"}],
                "segments": 32,
            }},
            {"id": "out", "op": "difference", "inputs": ["blk", "rect_void", "arch_void"]},
        ]),
        {
            "arch_r": _p(22.0, 12.0, 48.0),
            "spring_h": _p(26.0, 12.0, 60.0),
            "pier_w": _p(12.0, 6.0, 26.0),
            "crown_t": _p(10.0, 5.0, 24.0),
            "depth": _p(36.0, 16.0, 90.0),
        },
        domain="architecture", process="fdm_print",
        tags=["arch", "vault", "masonry", "tunnel", "architecture", "拱券", "筒拱"],
        summary="Semicircular masonry barrel-vault arch with twin piers and crown spandrel",
    ))

    # 29. architecture.stair
    entries.append(_entry(
        "architecture.stair",
        _g([
            {"id": "core", "op": "cylinder", "args": {
                "radius": {"$param": "core_r"},
                "height": {"$expr": "n_steps * rise + tread_t"},
                "segments": 28,
            }},
            {"id": "steps", "op": "extrude", "args": {
                "loop_xy": {"$expr": (
                    "[[0, 0]] + "
                    "[[outer_r * cos(rad(i * step_deg + a)), outer_r * sin(rad(i * step_deg + a))] "
                    "for a in linspace(0, step_deg * 1.08, 6)]"
                )},
                "height": {"$param": "tread_t"},
            }, "repeat": {"var": "i", "count": {"$param": "n_steps"}, "combine": "concat"}},
            {"id": "steps_z", "op": "box", "args": {
                "size": [1, 1, 1],
            }, "when": False},
            {"id": "treads", "op": "transform", "inputs": ["core"], "when": False},
            {"id": "spiral_treads", "op": "extrude", "args": {
                "loop_xy": {"$expr": (
                    "[[core_r*0.5*cos(rad(i*step_deg)), core_r*0.5*sin(rad(i*step_deg))]] + "
                    "[[outer_r*cos(rad(i*step_deg + a)), outer_r*sin(rad(i*step_deg + a))] "
                    "for a in linspace(0, step_deg*1.05, 5)]"
                )},
                "height": {"$expr": "i * rise + tread_t"},
            }, "repeat": {"var": "i", "count": 1, "combine": "union"}, "when": False},
        ], output="core"),
        {},
    ))
    # Replace stair cleanly with a proper macro inside repeat so each step shifts in Z!
    entries.pop()
    entries.append(_entry(
        "architecture.stair",
        _g([
            {"id": "core", "op": "cylinder", "args": {
                "radius": {"$param": "core_r"},
                "height": {"$expr": "n_steps * rise + tread_t"},
                "segments": 28,
            }},
            {"id": "treads", "op": "macro", "args": {
                "name": "one_tread",
                "params": {
                    "ang": {"$expr": "i * step_deg"},
                    "z0": {"$expr": "i * rise"},
                    "r_out": {"$param": "outer_r"},
                    "r_in": {"$expr": "core_r * 0.6"},
                    "da": {"$expr": "step_deg * 1.12"},
                    "th": {"$param": "tread_t"},
                },
            }, "repeat": {"var": "i", "count": {"$param": "n_steps"}, "combine": "union"}},
            {"id": "out", "op": "union", "inputs": ["core", "treads"]},
        ], macros={
            "one_tread": {
                "params": {"ang": 0, "z0": 0, "r_out": 40, "r_in": 6, "da": 25, "th": 4},
                "features": [
                    {"id": "t", "op": "extrude", "args": {
                        "loop_xy": {"$expr": (
                            "[[r_in*cos(rad(ang)), r_in*sin(rad(ang))]] + "
                            "[[r_out*cos(rad(ang + a)), r_out*sin(rad(ang + a))] for a in linspace(0, da, 6)] + "
                            "[[r_in*cos(rad(ang + da)), r_in*sin(rad(ang + da))]]"
                        )},
                        "height": {"$param": "th"},
                    }},
                    {"id": "m", "op": "transform", "inputs": ["t"], "args": {"translate": [0, 0, {"$param": "z0"}]}},
                ],
            }
        }),
        {
            "core_r": _p(10.0, 5.0, 20.0),
            "outer_r": _p(42.0, 24.0, 80.0),
            "n_steps": _p(12, 6, 20, unit="count"),
            "rise": _p(7.0, 4.0, 14.0),
            "tread_t": _p(3.5, 2.0, 7.0),
            "step_deg": _p(26.0, 15.0, 38.0, unit="deg"),
        },
        domain="architecture", process="fdm_print",
        tags=["stair", "spiral_stair", "cantilever", "architecture", "螺旋楼梯", "楼梯"],
        summary="Cantilevered spiral staircase with central column and fan-shaped treads",
        constraints=["core_r < outer_r * 0.45", "tread_t <= rise * 0.9"],
    ))

    # 30. architecture.dome_oculus
    entries.append(_entry(
        "architecture.dome_oculus",
        _g([
            {"id": "out", "op": "revolve", "args": {
                "segments": 48,
                "profile_rz": {"$expr": (
                    "[[outer_r - wall, 0], [outer_r, 0], [outer_r, drum_h]] + "
                    "[[outer_r*cos(a), drum_h + outer_r*sin(a)] for a in linspace(0, acos(oculus_r/outer_r), 12)] + "
                    "[[(outer_r - wall)*cos(a), drum_h + (outer_r - wall)*sin(a)] "
                    "for a in linspace(acos(oculus_r/outer_r), 0, 12)] + "
                    "[[outer_r - wall, drum_h], [outer_r - wall, 0]]"
                )},
            }},
        ]),
        {
            "outer_r": _p(48.0, 26.0, 90.0),
            "drum_h": _p(24.0, 10.0, 60.0),
            "wall": _p(5.0, 2.5, 10.0),
            "oculus_r": _p(12.0, 5.0, 26.0),
        },
        domain="architecture", process="fdm_print",
        tags=["dome", "oculus", "pantheon", "rotunda", "architecture", "穹顶", "天窗"],
        summary="Pantheon-inspired drum rotunda and hemispherical dome with open oculus (genus=1)",
        constraints=["wall < outer_r * 0.25", "oculus_r < (outer_r - wall) * 0.65"],
    ))

    # 31. architecture.fluted_column
    entries.append(_entry(
        "architecture.fluted_column",
        _g([
            {"id": "plinth", "op": "rounded_box", "args": {
                "size": [{"$expr": "shaft_r * 2.6"}, {"$expr": "shaft_r * 2.6"}, {"$param": "base_h"}],
                "radius": 2.0,
                "center": [0, 0, {"$expr": "base_h / 2"}],
            }},
            {"id": "shaft_raw", "op": "cone", "args": {
                "r_bottom": {"$param": "shaft_r"},
                "r_top": {"$expr": "shaft_r * entasis"},
                "height": {"$expr": "shaft_h + 1.0"},
                "center": [0, 0, {"$expr": "base_h - 0.5"}],
                "segments": 48,
            }},
            {"id": "shaft", "op": "lobes", "inputs": ["shaft_raw"], "args": {
                "count": {"$param": "flutes"},
                "amplitude": {"$param": "flute_amp"},
                "twist_deg": 0.0,
            }},
            {"id": "capital", "op": "rounded_box", "args": {
                "size": [{"$expr": "shaft_r * 2.5"}, {"$expr": "shaft_r * 2.5"}, {"$param": "cap_h"}],
                "radius": 2.0,
                "center": [0, 0, {"$expr": "base_h + shaft_h + cap_h / 2"}],
            }},
            {"id": "out", "op": "union", "inputs": ["plinth", "shaft", "capital"]},
        ]),
        {
            "shaft_r": _p(18.0, 10.0, 36.0),
            "shaft_h": _p(110.0, 50.0, 200.0),
            "base_h": _p(12.0, 6.0, 24.0),
            "cap_h": _p(10.0, 5.0, 22.0),
            "entasis": _p(0.88, 0.78, 0.98, unit="ratio"),
            "flutes": _p(16, 8, 24, unit="count"),
            "flute_amp": _p(0.05, 0.02, 0.09, unit="ratio"),
        },
        domain="architecture", process="fdm_print",
        tags=["column", "fluted", "classical", "pillar", "architecture", "古典柱", "凹槽柱"],
        summary="Classical fluted architectural column with plinth base, tapered shaft, and abacus capital",
    ))

    # 32. lattice.gyroid_slab
    entries.append(_entry(
        "lattice.gyroid_slab",
        _g([
            {"id": "out", "op": "gyroid", "args": {
                "size": [{"$param": "size_x"}, {"$param": "size_y"}, {"$param": "size_z"}],
                "cell_size": {"$param": "cell_size"},
                "thickness": {"$param": "thickness"},
                "resolution": 10,
            }},
        ]),
        {
            "size_x": _p(32.0, 22.0, 40.0),
            "size_y": _p(32.0, 22.0, 40.0),
            "size_z": _p(22.0, 16.0, 32.0),
            "cell_size": _p(18.0, 14.0, 24.0),
            "thickness": _p(3.2, 2.6, 4.4),
        },
        domain="lattice", process="fdm_print",
        tags=["lattice", "gyroid", "tpms", "infill", "metamaterial", "陀螺晶格", "多孔"],
        summary="Triply-periodic Gyroid minimal surface lattice slab with metric wall thickness",
        constraints=["thickness < cell_size * 0.28", "thickness > cell_size * 0.14", "cell_size <= min(size_x, size_y, size_z)"],
    ))

    # 33. lattice.strut_cell (true watertight BCC strut lattice unit cell block)
    entries.append(_entry(
        "lattice.strut_cell",
        _g([
            {"id": "bars_z", "op": "cylinder", "args": {
                "radius": {"$param": "strut_r"},
                "height": {"$param": "cell"},
                "center": [
                    {"$expr": "((k % 2) - 0.5) * cell"},
                    {"$expr": "((k // 2) - 0.5) * cell"},
                    0,
                ],
                "segments": 12,
            }, "repeat": {"var": "k", "count": 4, "combine": "union"}},
            {"id": "bars_x", "op": "cylinder", "args": {
                "radius": {"$param": "strut_r"},
                "height": {"$param": "cell"},
                "axis": "x",
                "center": [
                    {"$expr": "-cell / 2"},
                    {"$expr": "((k % 2) - 0.5) * cell"},
                    {"$expr": "(k // 2) * cell"},
                ],
                "segments": 12,
            }, "repeat": {"var": "k", "count": 4, "combine": "union"}},
            {"id": "bars_y", "op": "cylinder", "args": {
                "radius": {"$param": "strut_r"},
                "height": {"$param": "cell"},
                "axis": "y",
                "center": [
                    {"$expr": "((k % 2) - 0.5) * cell"},
                    {"$expr": "-cell / 2"},
                    {"$expr": "(k // 2) * cell"},
                ],
                "segments": 12,
            }, "repeat": {"var": "k", "count": 4, "combine": "union"}},
            {"id": "diags", "op": "sweep", "args": {
                "section_xy": {"$expr": "circle(strut_r * 0.9, 10)"},
                "path": {"$expr": (
                    "[[((k % 2) - 0.5)*cell, ((k // 2) - 0.5)*cell, 0], "
                    "[0, 0, cell/2], "
                    "[((1 - (k % 2)) - 0.5)*cell, ((1 - (k // 2)) - 0.5)*cell, cell]]"
                )},
                "closed": False,
            }, "repeat": {"var": "k", "count": 4, "combine": "union"}},
            {"id": "hub", "op": "sphere", "args": {
                "radius": {"$expr": "strut_r * node_scale"},
                "center": [0, 0, {"$expr": "cell / 2"}],
                "segments": 14, "rings": 8,
            }},
            {"id": "corners", "op": "sphere", "args": {
                "radius": {"$expr": "strut_r * node_scale"},
                "center": [
                    {"$expr": "((k % 2) - 0.5) * cell"},
                    {"$expr": "(((k // 2) % 2) - 0.5) * cell"},
                    {"$expr": "(k // 4) * cell"},
                ],
                "segments": 10, "rings": 6,
            }, "repeat": {"var": "k", "count": 8, "combine": "union"}},
            {"id": "unit", "op": "union", "inputs": ["bars_z", "bars_x", "bars_y", "diags", "hub", "corners"]},
            {"id": "out", "op": "pattern_linear", "inputs": ["unit"], "args": {
                "count": {"$param": "nx"},
                "spacing": {"$param": "cell"},
                "axis": "x",
            }},
        ]),
        {
            "cell": _p(22.0, 14.0, 36.0),
            "strut_r": _p(2.2, 1.4, 3.6),
            "node_scale": _p(1.35, 1.05, 1.7, unit="ratio"),
            "nx": _p(2, 1, 3, unit="count"),
        },
        domain="lattice", process="sla",
        tags=["lattice", "strut", "bcc", "truss", "metamaterial", "桁架晶格", "点阵胞元"],
        summary="Watertight BCC+cubic strut lattice cell block with spherical junction nodes",
        constraints=["strut_r * node_scale * 2.5 < cell"],
    ))

    # 34. lattice.tpms_block
    entries.append(_entry(
        "lattice.tpms_block",
        _g([
            {"id": "out", "op": "sdf", "args": {
                "size": [{"$param": "size_x"}, {"$param": "size_y"}, {"$param": "size_z"}],
                "field": {"$param": "field"},
                "period": {"$param": "period"},
                "thickness": {"$param": "thickness"},
                "resolution": 10,
            }},
        ]),
        {
            "size_x": _p(32.0, 22.0, 38.0),
            "size_y": _p(32.0, 22.0, 38.0),
            "size_z": _p(22.0, 16.0, 30.0),
            "field": _p("schwarz_p", choices=["schwarz_p", "diamond", "gyroid"]),
            "period": _p(18.0, 14.0, 24.0),
            "thickness": _p(3.2, 2.6, 4.4),
        },
        domain="lattice", process="sla",
        tags=["lattice", "tpms", "schwarz_p", "diamond", "gyroid", "隐式曲面", "晶格块"],
        summary="Selectable TPMS minimal-surface block (Schwarz P, Diamond, or Gyroid)",
        constraints=["thickness < period * 0.28", "thickness > period * 0.14", "period <= min(size_x, size_y, size_z)"],
    ))

    # 35. lattice.graded_gyroid
    entries.append(_entry(
        "lattice.graded_gyroid",
        _g([
            {"id": "bot", "op": "gyroid", "args": {
                "size": [{"$param": "span"}, {"$param": "span"}, {"$expr": "height * 0.56"}],
                "cell_size": {"$param": "cell_size"},
                "thickness": {"$param": "thick_bot"},
                "resolution": 10,
            }},
            {"id": "top_raw", "op": "gyroid", "args": {
                "size": [{"$param": "span"}, {"$param": "span"}, {"$expr": "height * 0.56"}],
                "cell_size": {"$param": "cell_size"},
                "thickness": {"$param": "thick_top"},
                "resolution": 10,
            }},
            {"id": "top", "op": "transform", "inputs": ["top_raw"], "args": {
                "translate": [0, 0, {"$expr": "height * 0.44"}],
            }},
            {"id": "out", "op": "union", "inputs": ["bot", "top"]},
        ]),
        {
            "span": _p(30.0, 22.0, 38.0),
            "height": _p(30.0, 24.0, 38.0),
            "cell_size": _p(18.0, 14.0, 22.0),
            "thick_bot": _p(3.8, 3.0, 4.4),
            "thick_top": _p(2.8, 2.4, 3.4),
        },
        domain="lattice", process="sla",
        tags=["lattice", "graded", "gyroid", "fgm", "tpms", "功能梯度晶格"],
        summary="Axially functionally-graded Gyroid lattice with denser base and lighter top",
        constraints=["thick_bot < cell_size * 0.28", "thick_top < cell_size * 0.28", "thick_top < thick_bot", "cell_size <= min(span, height)"],
    ))

    # 36. pattern.honeycomb_panel
    entries.append(_entry(
        "pattern.honeycomb_panel",
        _g([
            {"id": "plate", "op": "rounded_box", "args": {
                "size": [{"$param": "length"}, {"$param": "width"}, {"$param": "thickness"}],
                "radius": 3.0,
                "center": [0, 0, {"$expr": "thickness / 2"}],
            }},
            {"id": "cells", "op": "extrude", "args": {
                "loop_xy": {"$expr": (
                    "regpoly(cell_r, 6, 30, "
                    "(-(nx-1)*dx/2 + (k % nx)*dx + ((k // nx) % 2)*(dx/2)), "
                    "(-(ny-1)*dy/2 + (k // nx)*dy))"
                )},
                "height": {"$expr": "thickness + 4.0"},
            }, "repeat": {"var": "k", "count": {"$expr": "nx * ny"}, "combine": "union"}},
            {"id": "cells_t", "op": "transform", "inputs": ["cells"], "args": {"translate": [0, 0, -2.0]}},
            {"id": "out", "op": "difference", "inputs": ["plate", "cells_t"]},
        ], vars={
            "dx": "cell_r * 1.73205 + web",
            "dy": "(cell_r * 1.73205 + web) * 0.866025",
        }),
        {
            "length": _p(100.0, 60.0, 160.0),
            "width": _p(70.0, 45.0, 120.0),
            "thickness": _p(5.0, 2.5, 12.0),
            "cell_r": _p(6.0, 3.5, 10.0),
            "web": _p(2.5, 1.5, 5.0),
            "nx": _p(5, 3, 7, unit="count"),
            "ny": _p(4, 2, 6, unit="count"),
        },
        domain="bracket", process="cnc_3axis",
        tags=["honeycomb", "hex", "perforated", "lightweight", "panel", "蜂窝板", "轻量化"],
        summary="Lightweight rectangular panel perforated with a staggered hexagonal honeycomb array",
        constraints=[
            "nx * (cell_r * 1.732 + web) + cell_r * 2.0 < length",
            "ny * (cell_r * 1.5 + web) + cell_r * 2.0 < width",
        ],
    ))

    # 37. pattern.knurl
    entries.append(_entry(
        "pattern.knurl",
        _g([
            {"id": "core", "op": "cylinder", "args": {
                "radius": {"$param": "radius"}, "height": {"$param": "height"}, "segments": 48,
            }},
            {"id": "cw", "op": "lobes", "inputs": ["core"], "args": {
                "count": {"$param": "teeth"},
                "amplitude": {"$param": "depth_ratio"},
                "twist_deg": {"$param": "twist_deg"},
            }},
            {"id": "ccw", "op": "lobes", "inputs": ["core"], "args": {
                "count": {"$param": "teeth"},
                "amplitude": {"$param": "depth_ratio"},
                "twist_deg": {"$expr": "-twist_deg"},
            }},
            {"id": "out", "op": "intersection", "inputs": ["cw", "ccw"]},
        ]),
        {
            "radius": _p(16.0, 8.0, 36.0),
            "height": _p(36.0, 14.0, 90.0),
            "teeth": _p(24, 12, 36, unit="count"),
            "depth_ratio": _p(0.04, 0.015, 0.08, unit="ratio"),
            "twist_deg": _p(45.0, 15.0, 90.0, unit="deg"),
        },
        domain="consumer", process="fdm_print",
        tags=["knurl", "diamond_knurl", "grip", "knob", "handle", "滚花", "握柄"],
        summary="DIN 82 diamond-knurled cylindrical grip/knob formed by intersecting helical lobes",
    ))

    # 38. pattern.louvre_panel
    entries.append(_entry(
        "pattern.louvre_panel",
        _g([
            {"id": "outer", "op": "box", "args": {
                "size": [{"$param": "width"}, {"$param": "height"}, {"$param": "depth"}],
                "center": [0, 0, {"$expr": "depth / 2"}],
            }},
            {"id": "opening", "op": "box", "args": {
                "size": [{"$expr": "width - 2*frame"}, {"$expr": "height - 2*frame"}, {"$expr": "depth + 4.0"}],
                "center": [0, 0, {"$expr": "depth / 2"}],
            }},
            {"id": "border", "op": "difference", "inputs": ["outer", "opening"]},
            {"id": "slats", "op": "macro", "args": {
                "name": "slat",
                "params": {
                    "w": {"$expr": "width - 2*frame + 2.0"},
                    "t": {"$param": "slat_t"},
                    "d": {"$expr": "depth * 0.85"},
                    "ang": {"$param": "angle_deg"},
                    "cy": {"$expr": "-(height/2 - frame - pitch/2) + i * pitch"},
                    "cz": {"$expr": "depth / 2"},
                },
            }, "repeat": {"var": "i", "count": {"$param": "n_slats"}, "combine": "union"}},
            {"id": "out", "op": "union", "inputs": ["border", "slats"]},
        ], vars={"pitch": "(height - 2*frame) / n_slats"}, macros={
            "slat": {
                "params": {"w": 60, "t": 2.5, "d": 10, "ang": 35, "cy": 0, "cz": 6},
                "features": [
                    {"id": "b", "op": "box", "args": {"size": [{"$param": "w"}, {"$param": "t"}, {"$param": "d"}]}},
                    {"id": "r", "op": "transform", "inputs": ["b"], "args": {
                        "rotate_deg": [{"$param": "ang"}, 0, 0],
                        "translate": [0, {"$param": "cy"}, {"$param": "cz"}],
                    }},
                ],
            }
        }),
        {
            "width": _p(90.0, 48.0, 160.0),
            "height": _p(70.0, 40.0, 140.0),
            "depth": _p(12.0, 8.0, 24.0),
            "frame": _p(6.0, 3.5, 12.0),
            "n_slats": _p(6, 3, 12, unit="count"),
            "slat_t": _p(2.2, 1.4, 4.0),
            "angle_deg": _p(35.0, 15.0, 55.0, unit="deg"),
        },
        domain="enclosure", process="fdm_print",
        tags=["louvre", "vent", "grille", "airflow", "panel", "百叶窗", "通风栅"],
        summary="Ventilation louvre grille panel with outer frame and angled horizontal slats",
        constraints=["frame * 3.0 < min(width, height)", "slat_t * 1.5 < (height - 2*frame) / n_slats"],
    ))

    # ====================================================================== #
    # BATCH D — Organic & Text Plates (8 recipes)
    # ====================================================================== #

    # 39. organic.tree
    entries.append(_entry(
        "organic.tree",
        _g([
            {"id": "canopy", "op": "branch_tree", "args": {
                "trunk": [0, 0, {"$param": "trunk_h"}],
                "dendrites": {"$param": "branches"},
                "depth": {"$param": "depth"},
                "split": 2,
                "taper": {"$param": "taper"},
                "spread": {"$param": "spread"},
                "length": {"$param": "branch_len"},
                "length_decay": 0.74,
                "radius_floor": 1.0,
                "seed": {"$param": "seed"},
                "segments": 8,
            }},
            {"id": "stem", "op": "cone", "args": {
                "r_bottom": {"$param": "trunk_r"},
                "r_top": {"$expr": "trunk_r * 0.65"},
                "height": {"$expr": "trunk_h + 2.0"},
                "segments": 16,
            }},
            {"id": "out", "op": "union", "inputs": ["stem", "canopy"]},
        ]),
        {
            "trunk_h": _p(28.0, 14.0, 55.0),
            "trunk_r": _p(5.5, 3.0, 10.0),
            "branches": _p(4, 3, 6, unit="count"),
            "depth": _p(3, 2, 4, unit="count"),
            "branch_len": _p(20.0, 12.0, 34.0),
            "taper": _p(0.75, 0.62, 0.86, unit="ratio"),
            "spread": _p(0.55, 0.35, 0.85, unit="ratio"),
            "seed": _p(7, 1, 50, unit="count"),
        },
        domain="organic", process="sla",
        tags=["tree", "organic", "fractal", "branch", "nature", "分形树", "有机生长"],
        summary="Fractal branching tree following da Vinci taper rule with tapered trunk",
    ))

    # 40. organic.phyllotaxis
    entries.append(_entry(
        "organic.phyllotaxis",
        _g([
            {"id": "disc", "op": "revolve", "args": {
                "segments": 40,
                "profile_rz": {"$expr": (
                    "[[0, 0], [outer_r, 0], [outer_r, base_t]] + "
                    "[[outer_r*(1 - t), base_t + dome_h*sin(pi*t/2)] for t in linspace(0, 1, 8)]"
                )},
            }},
            {"id": "florets", "op": "sphere", "args": {
                "radius": {"$expr": "bead_r * (0.65 + 0.35 * sqrt((i + 1) / n_beads))"},
                "center": [
                    {"$expr": "(outer_r * 0.86 * sqrt((i + 0.5) / n_beads)) * cos(rad(i * 137.508))"},
                    {"$expr": "(outer_r * 0.86 * sqrt((i + 0.5) / n_beads)) * sin(rad(i * 137.508))"},
                    {"$expr": "base_t + dome_h * sin(pi * (1 - 0.86 * sqrt((i + 0.5) / n_beads)) / 2)"},
                ],
                "segments": 10, "rings": 6,
            }, "repeat": {"var": "i", "count": {"$param": "n_beads"}, "combine": "union"}},
            {"id": "out", "op": "union", "inputs": ["disc", "florets"]},
        ]),
        {
            "outer_r": _p(36.0, 22.0, 65.0),
            "base_t": _p(4.0, 2.5, 8.0),
            "dome_h": _p(10.0, 4.0, 24.0),
            "n_beads": _p(36, 18, 64, unit="count"),
            "bead_r": _p(3.2, 1.8, 5.5),
        },
        domain="organic", process="fdm_print",
        tags=["phyllotaxis", "golden_angle", "fibonacci", "sunflower", "organic", "叶序", "黄金角"],
        summary="Vogel golden-angle (137.508 deg) phyllotaxis dome with spiral-packed florets",
        constraints=["bead_r < outer_r * 0.2"],
    ))

    # 41. organic.coral
    entries.append(_entry(
        "organic.coral",
        _g([
            {"id": "rock", "op": "cylinder", "args": {
                "radius": {"$param": "base_r"}, "height": {"$param": "base_h"}, "segments": 24,
            }},
            {"id": "arbor", "op": "branch_tree", "args": {
                "trunk": [0, 0, {"$expr": "base_h * 0.7"}],
                "dendrites": {"$param": "stems"},
                "depth": {"$param": "depth"},
                "split": 2,
                "taper": 0.82,
                "spread": {"$param": "spread"},
                "length": {"$param": "seg_len"},
                "length_decay": 0.78,
                "radius_floor": 1.2,
                "jitter": 0.42,
                "seed": {"$param": "seed"},
                "segments": 8,
            }},
            {"id": "out", "op": "union", "inputs": ["rock", "arbor"]},
        ]),
        {
            "base_r": _p(16.0, 10.0, 30.0),
            "base_h": _p(8.0, 4.0, 16.0),
            "stems": _p(5, 3, 7, unit="count"),
            "depth": _p(3, 2, 4, unit="count"),
            "seg_len": _p(16.0, 10.0, 28.0),
            "spread": _p(0.72, 0.45, 0.98, unit="ratio"),
            "seed": _p(19, 1, 50, unit="count"),
        },
        domain="organic", process="sla",
        tags=["coral", "staghorn", "organic", "reef", "branching", "鹿角珊瑚", "有机"],
        summary="Staghorn coral colony branching from a basal holdfast disc",
    ))

    # 42. organic.seashell
    entries.append(_entry(
        "organic.seashell",
        _g([
            {"id": "coil", "op": "sweep", "args": {
                "section_xy": {"$expr": "circle(tube_r, 16)"},
                "path": {"$expr": (
                    "[[(r0 * exp(growth * th)) * cos(th), "
                    "(r0 * exp(growth * th)) * sin(th), "
                    "spire * th] for th in linspace(0, turns * tau, 44)]"
                )},
                "scale_end": {"$param": "taper_end"},
                "closed": False,
            }},
            {"id": "core", "op": "cone", "args": {
                "r_bottom": {"$expr": "r0 * 1.1"},
                "r_top": {"$expr": "r0 * 0.5"},
                "height": {"$expr": "spire * turns * tau"},
                "segments": 16,
            }},
            {"id": "out", "op": "union", "inputs": ["coil", "core"]},
        ]),
        {
            "r0": _p(6.0, 4.0, 10.0),
            "tube_r": _p(3.2, 2.0, 5.0),
            "growth": _p(0.14, 0.08, 0.22, unit="ratio"),
            "turns": _p(1.8, 1.2, 2.5, unit="turns"),
            "spire": _p(3.6, 2.4, 5.5),
            "taper_end": _p(2.2, 1.3, 3.2, unit="ratio"),
        },
        domain="organic", process="sla",
        tags=["seashell", "nautilus", "spiral", "logarithmic", "organic", "海螺", "对数螺线"],
        summary="Logarithmic-spiral seashell swept with expanding conical spire around a columella core",
        constraints=["tube_r < r0 * 0.7"],
    ))

    # 43. text.engraved_plate
    entries.append(_entry(
        "text.engraved_plate",
        _g([
            {"id": "plate", "op": "rounded_box", "args": {
                "size": [{"$param": "length"}, {"$param": "width"}, {"$param": "thickness"}],
                "radius": {"$param": "corner_r"},
                "center": [0, 0, {"$expr": "thickness / 2"}],
            }},
            {"id": "glyphs", "op": "text_engrave", "args": {
                "text": "ATTA",
                "height": {"$param": "cap_h"},
                "depth": {"$param": "depth"},
                "stroke_width": {"$param": "stroke_w"},
                "mode": {"$param": "mode"},
                "align": "center",
            }},
            {"id": "glyphs_top", "op": "transform", "inputs": ["glyphs"], "args": {
                "translate": [0, 0, {"$param": "thickness"}],
            }},
            {"id": "engraved", "op": "difference", "inputs": ["plate", "glyphs_top"],
             "when": {"$expr": "mode == 'engrave'"}},
            {"id": "embossed", "op": "union", "inputs": ["plate", "glyphs_top"],
             "when": {"$expr": "mode == 'emboss'"}},
            {"id": "out", "op": "union", "inputs": ["engraved", "embossed"]},
        ]),
        {
            "length": _p(110.0, 70.0, 180.0),
            "width": _p(44.0, 28.0, 80.0),
            "thickness": _p(6.0, 3.5, 12.0),
            "corner_r": _p(5.0, 2.0, 12.0),
            "cap_h": _p(16.0, 10.0, 26.0),
            "stroke_w": _p(2.0, 1.2, 3.8),
            "depth": _p(1.4, 0.6, 2.6),
            "mode": _p("engrave", choices=["engrave", "emboss"]),
        },
        domain="consumer", process="cnc_3axis",
        tags=["text", "engrave", "emboss", "nameplate", "plaque", "铭牌", "雕刻字牌"],
        summary="Rounded nameplate supporting selectable engraved or embossed single-stroke text",
        constraints=["depth < thickness * 0.5", "cap_h < width - 10.0", "cap_h * 3.4 < length", "corner_r < width * 0.4"],
    ))

    # 44. text.braille_plate
    entries.append(_entry(
        "text.braille_plate",
        _g([
            {"id": "plate", "op": "rounded_box", "args": {
                "size": [{"$param": "length"}, {"$param": "width"}, {"$param": "thickness"}],
                "radius": 3.0,
                "center": [0, 0, {"$expr": "thickness / 2"}],
            }},
            {"id": "dots", "op": "sphere", "args": {
                "radius": {"$param": "dot_r"},
                "center": [
                    {"$expr": "-(n_cells - 1)*cell_pitch/2 + (k // 4)*cell_pitch + ((k % 4) % 2)*dot_pitch - dot_pitch/2"},
                    {"$expr": "((k % 4) // 2)*dot_pitch - dot_pitch/2"},
                    {"$expr": "thickness - dot_r * 0.2"},
                ],
                "segments": 10, "rings": 6,
            }, "repeat": {"var": "k", "count": {"$expr": "n_cells * 4"}, "combine": "union"}},
            {"id": "out", "op": "union", "inputs": ["plate", "dots"]},
        ]),
        {
            "length": _p(72.0, 48.0, 130.0),
            "width": _p(26.0, 18.0, 50.0),
            "thickness": _p(4.0, 2.5, 8.0),
            "n_cells": _p(5, 3, 8, unit="count"),
            "cell_pitch": _p(9.0, 6.5, 14.0),
            "dot_pitch": _p(2.6, 2.0, 3.6),
            "dot_r": _p(0.95, 0.65, 1.4),
        },
        domain="consumer", process="fdm_print",
        tags=["braille", "tactile", "ada", "sign", "accessibility", "盲文标牌", "触觉"],
        summary="ADA-inspired tactile Braille sign plate with domed braille dot cells",
        constraints=["n_cells * cell_pitch + 10.0 < length", "dot_pitch + dot_r*2 < cell_pitch - 1.0", "dot_pitch + dot_r*4 < width - 4.0"],
    ))

    # 45. text.stencil_sign
    entries.append(_entry(
        "text.stencil_sign",
        _g([
            {"id": "frame", "op": "rounded_box", "args": {
                "size": [{"$param": "length"}, {"$param": "width"}, {"$param": "thickness"}],
                "radius": 4.0,
                "center": [0, 0, {"$expr": "thickness / 2"}],
            }},
            {"id": "cut_text", "op": "text_engrave", "args": {
                "text": "ATTA",
                "height": {"$param": "cap_h"},
                "depth": {"$expr": "thickness + 4.0"},
                "stroke_width": {"$param": "stroke_w"},
                "mode": "engrave",
                "align": "center",
            }},
            {"id": "cut_t", "op": "transform", "inputs": ["cut_text"], "args": {
                "translate": [0, 0, {"$expr": "thickness + 2.0"}],
            }},
            {"id": "cut_plate", "op": "difference", "inputs": ["frame", "cut_t"]},
            {"id": "bridge", "op": "box", "args": {
                "size": [{"$expr": "length - 6.0"}, {"$param": "bridge_w"}, {"$param": "thickness"}],
                "center": [0, {"$expr": "-cap_h * 0.2"}, {"$expr": "thickness / 2"}],
            }},
            {"id": "out", "op": "union", "inputs": ["cut_plate", "bridge"]},
        ]),
        {
            "length": _p(115.0, 85.0, 175.0),
            "width": _p(44.0, 32.0, 75.0),
            "thickness": _p(3.5, 2.0, 8.0),
            "cap_h": _p(18.0, 14.0, 26.0),
            "stroke_w": _p(2.4, 1.8, 3.4),
            "bridge_w": _p(2.2, 1.5, 3.2),
        },
        domain="consumer", process="cnc_3axis",
        tags=["stencil", "sign", "cutout", "text", "template", "镂空字牌", "模板"],
        summary="Bridge-retained through-cut stencil sign plate preventing disconnected glyph islands",
        constraints=["cap_h < width - 10.0", "cap_h * 3.5 < length", "bridge_w < cap_h * 0.22"],
        genus_rules=[{"when": "True", "genus": None}],
    ))

    # 46. text.keychain_tag
    entries.append(_entry(
        "text.keychain_tag",
        _g([
            {"id": "body", "op": "rounded_box", "args": {
                "size": [{"$param": "length"}, {"$param": "width"}, {"$param": "thickness"}],
                "radius": {"$expr": "width * 0.42"},
                "center": [0, 0, {"$expr": "thickness / 2"}],
            }},
            {"id": "rim_inner", "op": "rounded_box", "args": {
                "size": [{"$expr": "length - rim_w*2"}, {"$expr": "width - rim_w*2"}, {"$expr": "rim_h + 1.0"}],
                "radius": {"$expr": "max(1.5, width*0.42 - rim_w)"},
                "center": [0, 0, {"$expr": "thickness - rim_h + (rim_h + 1.0)/2"}],
            }},
            {"id": "recessed", "op": "difference", "inputs": ["body", "rim_inner"]},
            {"id": "text_obj", "op": "text_emboss", "args": {
                "text": "ATTA",
                "height": {"$param": "cap_h"},
                "depth": {"$expr": "rim_h + 0.4"},
                "stroke_width": 1.6,
                "align": "center",
            }},
            {"id": "text_t", "op": "transform", "inputs": ["text_obj"], "args": {
                "translate": [{"$expr": "ring_r * 0.9"}, 0, {"$expr": "thickness - rim_h - 0.2"}],
            }},
            {"id": "tagged", "op": "union", "inputs": ["recessed", "text_t"]},
            {"id": "out", "op": "hole", "inputs": ["tagged"], "args": {
                "radius": {"$param": "ring_r"},
                "center": [{"$expr": "-length/2 + rim_w + ring_r + 2.0"}, 0, 0],
                "through": True,
            }},
        ]),
        {
            "length": _p(72.0, 52.0, 110.0),
            "width": _p(26.0, 18.0, 42.0),
            "thickness": _p(4.5, 3.0, 8.0),
            "rim_w": _p(2.5, 1.5, 4.5),
            "rim_h": _p(1.2, 0.6, 2.2),
            "ring_r": _p(3.2, 2.0, 5.5),
            "cap_h": _p(9.0, 6.0, 14.0),
        },
        domain="consumer", process="fdm_print",
        tags=["keychain", "tag", "fob", "text", "emboss", "钥匙扣", "挂牌"],
        summary="Keychain name tag with raised perimeter rim, embossed text, and split-ring bore",
        constraints=[
            "rim_h < thickness * 0.45",
            "ring_r * 2.5 + rim_w * 2 < width",
            "cap_h < width - rim_w * 2 - 4.0",
            "cap_h * 3.5 + ring_r * 3.0 < length",
        ],
    ))

    # ====================================================================== #
    # FIRST-CLASS MACRO GENES (4 reusable local feature seeds: 2 x arity0, 2 x arity1)
    # ====================================================================== #

    # M1. macro.mounting_boss (arity=0)
    entries.append(_entry(
        "macro.mounting_boss",
        {
            "arity": 0,
            "features": [
                {"id": "b", "op": "boss", "args": {
                    "radius": {"$param": "outer_r"},
                    "height": {"$param": "height"},
                    "hole_radius": {"$param": "hole_r"},
                    "gussets": {"$param": "gussets"},
                    "gusset_length": {"$param": "gusset_l"},
                    "gusset_thickness": {"$param": "gusset_t"},
                }},
            ],
        },
        {
            "outer_r": _p(6.5, 4.0, 14.0),
            "height": _p(16.0, 6.0, 40.0),
            "hole_r": _p(2.5, 1.2, 6.0),
            "gussets": _p(3, 2, 6, unit="count"),
            "gusset_l": _p(5.0, 2.5, 12.0),
            "gusset_t": _p(2.0, 1.2, 4.0),
        },
        kind="macro", domain="enclosure", process="injection",
        tags=["macro", "boss", "standoff", "gusset", "pcb", "螺柱", "加强筋"],
        summary="Reusable 0-input PCB mounting boss standoff with radial reinforcing gussets",
        constraints=["hole_r < outer_r * 0.65", "gusset_t < outer_r * 0.7"],
    ))

    # M2. macro.heatsink_fins (arity=0)
    entries.append(_entry(
        "macro.heatsink_fins",
        {
            "arity": 0,
            "features": [
                {"id": "base", "op": "box", "args": {
                    "size": [{"$param": "length"}, {"$param": "width"}, {"$param": "base_t"}],
                    "center": [0, 0, {"$expr": "base_t / 2"}],
                }},
                {"id": "fins", "op": "box", "args": {
                    "size": [{"$param": "length"}, {"$param": "fin_t"}, {"$expr": "fin_h + 0.5"}],
                    "center": [
                        0,
                        {"$expr": "-(width - fin_t)/2 + i * (width - fin_t) / max(1, n_fins - 1)"},
                        {"$expr": "base_t + fin_h / 2 - 0.25"},
                    ],
                }, "repeat": {"var": "i", "count": {"$param": "n_fins"}, "combine": "union"}},
                {"id": "out", "op": "union", "inputs": ["base", "fins"]},
            ],
        },
        {
            "length": _p(60.0, 24.0, 140.0),
            "width": _p(42.0, 20.0, 100.0),
            "base_t": _p(3.5, 2.0, 8.0),
            "fin_h": _p(14.0, 5.0, 32.0),
            "fin_t": _p(2.0, 1.2, 4.0),
            "n_fins": _p(6, 3, 12, unit="count"),
        },
        kind="macro", domain="enclosure", process="cnc_3axis",
        tags=["macro", "heatsink", "fins", "cooling", "thermal", "散热鳍片", "散热器"],
        summary="Reusable 0-input heatsink fin array module ready to union onto enclosures",
        constraints=["n_fins * fin_t * 1.4 < width"],
    ))

    # M3. macro.bolt_hole_ring (arity=1, modifies $input)
    entries.append(_entry(
        "macro.bolt_hole_ring",
        {
            "arity": 1,
            "harness": {"size": [80.0, 80.0, 12.0]},
            "features": [
                {"id": "cutters", "op": "cylinder", "args": {
                    "radius": {"$param": "hole_r"},
                    "height": {"$param": "depth"},
                    "center": [
                        {"$expr": "pcd_r * cos(rad(ang))"},
                        {"$expr": "pcd_r * sin(rad(ang))"},
                        {"$expr": "-depth / 2 + z_mid"},
                    ],
                    "segments": 20,
                }, "repeat": {"var": "ang", "count": {"$param": "count"}, "start": 0, "step": {"$expr": "360.0 / count"}, "combine": "union"}},
                {"id": "out", "op": "difference", "inputs": ["$input", "cutters"]},
            ],
        },
        {
            "pcd_r": _p(26.0, 14.0, 32.0),
            "hole_r": _p(3.0, 1.5, 5.5),
            "count": _p(6, 3, 10, unit="count"),
            "depth": _p(30.0, 16.0, 60.0),
            "z_mid": _p(6.0, 0.0, 12.0),
        },
        kind="macro", domain="bracket", process="cnc_3axis",
        tags=["macro", "bolt_circle", "holes", "pattern", "modifier", "螺栓孔阵", "修饰宏"],
        summary="Reusable 1-input ($input) modifier macro cutting a polar ring of through-holes",
        constraints=["2 * pi * pcd_r / count > hole_r * 3.0"],
    ))

    # M4. macro.cable_slot_cut (arity=1, modifies $input)
    entries.append(_entry(
        "macro.cable_slot_cut",
        {
            "arity": 1,
            "harness": {"size": [70.0, 50.0, 16.0]},
            "features": [
                {"id": "out", "op": "slot_cut", "inputs": ["$input"], "args": {
                    "length": {"$param": "slot_l"},
                    "width": {"$param": "slot_w"},
                    "depth": 200.0,
                    "center": [{"$param": "cx"}, {"$param": "cy"}, 0.0],
                    "angle_deg": {"$param": "angle_deg"},
                }},
            ],
        },
        {
            "slot_l": _p(22.0, 10.0, 32.0),
            "slot_w": _p(7.0, 3.5, 12.0),
            "cx": _p(0.0, -8.0, 8.0),
            "cy": _p(0.0, -6.0, 6.0),
            "angle_deg": _p(0.0, -35.0, 35.0, unit="deg"),
        },
        kind="macro", domain="enclosure", process="cnc_3axis",
        tags=["macro", "slot", "cable", "cutout", "modifier", "线缆槽", "开槽宏"],
        summary="Reusable 1-input ($input) modifier macro cutting a through stadium cable/vent slot",
        constraints=["slot_w < slot_l * 0.8"],
    ))

    # ====================================================================== #
    # FIRST-CLASS SE(3) ASSEMBLY SEEDS (2 real mated assemblies)
    # ====================================================================== #

    # A1. asm.flange_bolt_pair (real cylindrical + plane mated 3-part assembly)
    entries.append(_entry(
        "asm.flange_bolt_pair",
        {
            "schema": SCHEMA_SPEC,
            "model": {
                "kind": "assembly",
                "units": "mm",
                "parts": [
                    {
                        "id": "base_flange",
                        "fixed": True,
                        "material": "steel",
                        "graph": {
                            "features": [
                                {"id": "disc", "op": "cylinder", "args": {
                                    "radius": {"$param": "outer_r"}, "height": {"$param": "flange_t"}, "segments": 36,
                                }},
                                {"id": "out", "op": "hole", "inputs": ["disc"], "args": {
                                    "radius": {"$param": "bore_r"}, "center": [0, 0, 0], "through": True,
                                }},
                            ],
                        },
                    },
                    {
                        "id": "gasket",
                        "material": "copper",
                        "graph": {
                            "features": [
                                {"id": "disc", "op": "cylinder", "args": {
                                    "radius": {"$expr": "outer_r * 0.92"}, "height": {"$param": "gasket_t"}, "segments": 36,
                                }},
                                {"id": "out", "op": "hole", "inputs": ["disc"], "args": {
                                    "radius": {"$param": "bore_r"}, "center": [0, 0, 0], "through": True,
                                }},
                            ],
                        },
                    },
                    {
                        "id": "top_flange",
                        "material": "steel",
                        "graph": {
                            "features": [
                                {"id": "disc", "op": "cylinder", "args": {
                                    "radius": {"$param": "outer_r"}, "height": {"$param": "flange_t"}, "segments": 36,
                                }},
                                {"id": "out", "op": "hole", "inputs": ["disc"], "args": {
                                    "radius": {"$param": "bore_r"}, "center": [0, 0, 0], "through": True,
                                }},
                            ],
                        },
                    },
                ],
                "mates": [
                    {"id": "m1", "type": "cylindrical", "a": "base_flange", "port_a": "axis_z", "b": "gasket", "port_b": "axis_z"},
                    {"id": "m2", "type": "plane", "a": "base_flange", "port_a": "face_z+", "b": "gasket", "port_b": "face_z-", "align": "antiparallel", "offset_mm": 0.2},
                    {"id": "m3", "type": "cylindrical", "a": "gasket", "port_a": "axis_z", "b": "top_flange", "port_b": "axis_z"},
                    {"id": "m4", "type": "plane", "a": "gasket", "port_a": "face_z+", "b": "top_flange", "port_b": "face_z-", "align": "antiparallel", "offset_mm": 0.2},
                ],
            },
        },
        {
            "outer_r": _p(42.0, 26.0, 75.0),
            "bore_r": _p(16.0, 8.0, 32.0),
            "flange_t": _p(9.0, 5.0, 18.0),
            "gasket_t": _p(3.0, 1.5, 6.0),
        },
        kind="assembly", domain="fluid", process="cnc_3axis",
        tags=["assembly", "flange", "gasket", "se3", "coaxial", "法兰装配", "密封垫片"],
        summary="3-part SE(3)-mated twin-flange and gasket stack with zero interference",
        constraints=["bore_r < outer_r * 0.62"],
    ))

    # A2. asm.shaft_collar_assembly (base flange + coaxial sleeve + retaining collar)
    entries.append(_entry(
        "asm.shaft_collar_assembly",
        {
            "schema": SCHEMA_SPEC,
            "model": {
                "kind": "assembly",
                "units": "mm",
                "parts": [
                    {
                        "id": "base_plate",
                        "fixed": True,
                        "material": "steel",
                        "graph": {
                            "features": [
                                {"id": "p", "op": "rounded_box", "args": {
                                    "size": [{"$param": "base_w"}, {"$param": "base_w"}, {"$param": "base_t"}],
                                    "radius": 4.0,
                                    "center": [0, 0, {"$expr": "base_t / 2"}],
                                }},
                            ],
                        },
                    },
                    {
                        "id": "bushing",
                        "material": "brass",
                        "graph": {
                            "features": [
                                {"id": "o", "op": "cylinder", "args": {
                                    "radius": {"$expr": "bore_r + wall_t"},
                                    "height": {"$param": "bushing_h"},
                                    "segments": 32,
                                }},
                                {"id": "out", "op": "hole", "inputs": ["o"], "args": {
                                    "radius": {"$param": "bore_r"},
                                    "center": [0, 0, 0], "through": True,
                                }},
                            ],
                        },
                    },
                    {
                        "id": "collar",
                        "material": "aluminum",
                        "graph": {
                            "features": [
                                {"id": "o", "op": "cylinder", "args": {
                                    "radius": {"$expr": "bore_r + wall_t * 1.4"},
                                    "height": {"$param": "collar_h"},
                                    "segments": 32,
                                }},
                                {"id": "out", "op": "hole", "inputs": ["o"], "args": {
                                    "radius": {"$param": "bore_r"},
                                    "center": [0, 0, 0], "through": True,
                                }},
                            ],
                        },
                    },
                ],
                "mates": [
                    {"id": "m_b1", "type": "cylindrical", "a": "base_plate", "port_a": "axis_z", "b": "bushing", "port_b": "axis_z"},
                    {"id": "m_b2", "type": "plane", "a": "base_plate", "port_a": "face_z+", "b": "bushing", "port_b": "face_z-", "align": "antiparallel", "offset_mm": 0.2},
                    {"id": "m_c1", "type": "cylindrical", "a": "bushing", "port_a": "axis_z", "b": "collar", "port_b": "axis_z"},
                    {"id": "m_c2", "type": "plane", "a": "bushing", "port_a": "face_z+", "b": "collar", "port_b": "face_z-", "align": "antiparallel", "offset_mm": 0.2},
                ],
            },
        },
        {
            "base_w": _p(56.0, 36.0, 90.0),
            "base_t": _p(8.0, 5.0, 16.0),
            "bore_r": _p(8.0, 4.0, 14.0),
            "bushing_h": _p(16.0, 8.0, 28.0),
            "collar_h": _p(10.0, 6.0, 18.0),
            "wall_t": _p(5.0, 3.0, 9.0),
        },
        kind="assembly", domain="transmission", process="cnc_3axis",
        tags=["assembly", "bearing", "bushing", "collar", "coaxial", "轴承座装配", "轴套"],
        summary="3-part SE(3)-mated bearing base plate, brass bushing, and retaining collar stack",
        constraints=["(bore_r + wall_t * 1.4) * 2.1 < base_w"],
    ))

    return entries


def main() -> int:
    t0 = time.perf_counter()
    hub_path = seed_hub.seed_home()
    entries = build_catalog_entries()
    print(f"Target workspace seed hub: {hub_path}")
    print(f"Distilling & gating {len(entries)} seeds (46 legacy + 4 macros + 2 assemblies)...")

    passed_list = []
    failed_list = []
    for idx, e in enumerate(entries, 1):
        res = seed_hub.distill_and_store(
            e["source"],
            name=e["name"],
            kind=e["kind"],
            params=e["params"],
            summary=e["summary"],
            domain=e["domain"],
            process=e["process"],
            tags=e["tags"],
            constraints=e["constraints"],
            presets=e["presets"],
            genus_rules=e["genus_rules"],
            thin_feature=e["thin_feature"],
            root=hub_path,
            check_sensitivity=True,
            n_lhs=6,
        )
        if res["passed"]:
            passed_list.append(res)
            uri_len = len(res["seed_uri"])
            mode = "inline" if "~" in res["seed_uri"] else "ref"
            print(
                f"[{idx:2d}/{len(entries)}] PASS {e['name']:28s} "
                f"({e['kind']:8s}) {res['codon']:38s} "
                f"hash={res['hash']} uri={uri_len:4d}ch ({mode}) [{res['ms']}ms]"
            )
        else:
            failed_list.append((e["name"], res["errors"]))
            print(f"[{idx:2d}/{len(entries)}] FAIL {e['name']:28s}: {json.dumps(res['errors'], ensure_ascii=False)}")

    elapsed = round(time.perf_counter() - t0, 2)
    print(f"\nSUMMARY: {len(passed_list)}/{len(entries)} passed, {len(failed_list)} failed in {elapsed}s")
    print("Hub stats:", json.dumps(seed_hub.stats(root=hub_path), ensure_ascii=False))
    return 0 if not failed_list else 1


if __name__ == "__main__":
    raise SystemExit(main())
