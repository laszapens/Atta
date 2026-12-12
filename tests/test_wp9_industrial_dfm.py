# -*- coding: utf-8 -*-
"""Geometric regression tests for WP9 industrial DFM and weak sections."""

import json
import math
import subprocess
import sys

import numpy as np
import pytest

from atta import boolean, design, mesh as M, primitives as P


WP9_RULES = ("printability", "moldability", "machinability", "structural")


def _overhanging_arm():
    foot = P.box([0.01, 0.02, 0.06], align="min")
    arm = P.box([0.09, 0.02, 0.01], center=[0, 0, 0.05], align="min")
    return boolean.union(foot, arm)


def _slot():
    # C-shaped section extruded along Y. The upper and lower lips face each other.
    stock = P.box([0.04, 0.02, 0.04])
    cutter = P.box([0.036, 0.03, 0.02], center=[0.01, 0, 0])
    return boolean.difference(stock, cutter)


def _top_pocket():
    # 20 mm square, 22 mm deep blind pocket in a 40 mm cube.
    return boolean.difference(P.box([0.04] * 3),
                              P.box([0.02, 0.02, 0.03], center=[0, 0, 0.013]))


def test_print_on_bed_and_plate_tolerance():
    block = P.box([0.04, 0.03, 0.02], align="min")
    result = design.printability(block)
    value = result["value"]
    assert result["ok"] is True
    assert value["min_wall_mm"] is None
    assert value["limits"] == {"min_wall_mm": 0.8, "max_overhang_deg": 45.0}
    assert value["build_plate_area_mm2"] == pytest.approx(1200)
    assert value["overhang_area_mm2"] == value["overhang_fraction"] == 0.0
    assert value["unsupported_islands"] == value["max_overhang_angle_deg"] == 0

    block.verts[0, 2] += 2e-6  # Below the diagonal-scaled plate tolerance.
    assert design.printability(block)["value"]["overhang_fraction"] == 0.0
    # A cap center has a level one-ring but sits on an upward-facing plateau.
    assert design.printability(P.cylinder(0.01, 0.02))["value"]["unsupported_islands"] == 0


def test_print_overhanging_arm_and_angle_from_negative_z():
    result = design.printability(_overhanging_arm())
    value = result["value"]
    assert result["ok"] is False and "island" in result["advice"].lower()
    assert value["unsupported_islands"] == 1
    assert value["overhang_fraction"] > 0.1
    assert value["overhang_area_mm2"] == pytest.approx(80 * 20)
    assert value["build_plate_area_mm2"] == pytest.approx(10 * 20)
    tilted = P.box([0.02] * 3).transform(rotate_deg=(0, 30, 0))
    assert design.printability(tilted)["value"]["max_overhang_angle_deg"] == pytest.approx(30)
    assert design.printability(tilted, max_overhang_deg=20)["value"]["overhang_fraction"] == 0


def test_overhang_and_wall_limits_independently_fail_without_islands():
    plate = P.box([0.05, 0.05, 0.002]).transform(rotate_deg=(0, 30, 0))
    result = design.printability(plate)
    assert result["value"]["unsupported_islands"] == 0
    assert result["value"]["overhang_fraction"] > 0.25
    assert result["ok"] is False and "overhang" in result["advice"].lower()
    pocket = _top_pocket()
    assert design.printability(pocket)["ok"] is True
    thick = design.printability(pocket, min_wall_mm=12.0)
    assert thick["ok"] is False and thick["value"]["min_wall_mm"] < 12.0


def test_print_counts_point_and_flat_minima_but_ignores_tiny_slivers():
    assembly = M.concat([
        P.box([0.02] * 3),
        P.cone(0, 0.01, 0.02, center=(0, 0, 0.05)),
        P.box([0.02] * 3, center=(0.04, 0, 0.05)),
        P.box([1e-6] * 3, center=(0.08, 0, 0.05)),
    ])
    assert design.printability(assembly)["value"]["unsupported_islands"] == 2


@pytest.mark.parametrize("part", [P.cone(0.02, 0.01, 0.04), P.cone(0.01, 0.02, 0.04),
                                  P.sphere(0.025)])
def test_convex_drafted_parts_release_without_self_hits(part):
    result = design.moldability(part)
    assert result["ok"] is True
    assert result["value"]["undercut_area_fraction"] == 0.0
    assert result["value"]["undercut_faces"] == 0


def test_vertical_draft_is_independent_of_occlusion():
    cylinder = P.cylinder(0.01, 0.02)
    result = design.moldability(cylinder)
    assert result["ok"] is False
    assert result["value"]["vertical_area_fraction"] > 0.05
    assert result["value"]["undercut_area_fraction"] == 0.0
    assert "draft" in result["advice"].lower()
    assert design.moldability(cylinder, min_draft_deg=0)["ok"] is True


def test_both_slot_lips_block_the_pull_and_lateral_pull_clears():
    part = _slot()
    result = design.moldability(part)
    assert result["ok"] is False and "undercut" in result["advice"].lower()
    # Two 28 x 20 mm faces out of 6400 square mm of total surface.
    assert result["value"]["undercut_area_fraction"] == pytest.approx(0.175)
    assert result["value"]["undercut_faces"] == 4
    no_draft = design.moldability(part, min_draft_deg=0)
    assert no_draft["value"]["vertical_area_fraction"] == 0.0
    assert no_draft["ok"] is False
    lateral = design.moldability(part, pull_axis=(0, 5, 0))["value"]
    assert lateral["pull_axis"] == [0.0, 1.0, 0.0]
    assert lateral["undercut_area_fraction"] == lateral["undercut_faces"] == 0


def test_oblique_pull_preserves_slot_visibility():
    part = _slot().transform(rotate_deg=(0, 37, 0))
    angle = math.radians(37)
    result = design.moldability(part, pull_axis=(math.sin(angle), 0, math.cos(angle)))
    assert result["value"]["undercut_area_fraction"] == pytest.approx(0.175)
    assert result["value"]["undercut_faces"] == 4


def test_small_occluded_feature_keeps_a_nonzero_area_fraction():
    plate = P.box([0.1, 0.1, 0.01])
    ledge = P.box([0.0002, 0.0002, 0.001], center=(0.02, 0.02, 0.01))
    part = M.concat([plate, ledge])
    expected = 0.2**2 / (part.area() * 1e6)
    assert design.printability(part)["value"]["overhang_fraction"] == pytest.approx(expected)
    assert design.moldability(part)["value"]["undercut_area_fraction"] == pytest.approx(expected)
    assert design.machinability(part)["value"]["inaccessible_area_fraction"] == pytest.approx(expected)


@pytest.mark.parametrize("axis", [(0, 0, 0), (0, np.nan, 0), (0, 0, np.inf), (1, 0)])
def test_invalid_pull_axis(axis):
    with pytest.raises(ValueError, match="pull_axis"):
        design.moldability(P.box([0.02] * 3), pull_axis=axis)


def test_box_has_only_convex_sharp_edges_and_visible_sides():
    part = P.box([0.02] * 3)
    result = design.machinability(part)
    value = result["value"]
    assert result["ok"] is True and value["axes_mode"] == "3axis"
    assert value["concave_sharp_edges"] == value["sharp_edges"] == 0
    assert value["concave_sharp_fraction"] == value["sharp_edge_fraction"] == 0.0
    assert value["convex_sharp_edges"] == 12
    assert value["total_edges"] == 18  # Includes six coplanar triangulation diagonals.
    assert value["inaccessible_area_fraction"] == 0.0
    with pytest.raises(ValueError, match="axes_mode"):
        design.machinability(part, axes_mode="unknown")


def test_access_alone_can_fail_an_overhanging_arm():
    part = _overhanging_arm()
    top = design.machinability(part)
    assert top["value"]["concave_sharp_fraction"] < 0.15
    assert top["ok"] is False and top["value"]["inaccessible_area_fraction"] > 0.02
    indexed = design.machinability(part, axes_mode="6axis")
    assert indexed["value"]["inaccessible_area_fraction"] == 0.0
    assert indexed["ok"] is True


def test_open_top_pocket_exposes_walls_and_internal_corners():
    value = design.machinability(_top_pocket(), tool_radius_mm=1.5)["value"]
    assert value["tool_radius_mm"] == 1.5
    assert value["concave_sharp_edges"] == value["sharp_edges"] == 8
    assert value["sharp_edge_fraction"] == round(8 / value["total_edges"], 4)
    assert value["inaccessible_area_fraction"] == 0.0


@pytest.mark.parametrize("mode", ["3+2", "6axis"])
def test_horizontal_blind_pocket_roof_blocks_top_access(mode):
    part = _top_pocket().transform(rotate_deg=(0, 90, 0))
    top = design.machinability(part)
    indexed = design.machinability(part, axes_mode=mode)["value"]
    # All five pocket surfaces are hidden from +Z, including the vertical walls.
    total_area = 6 * 40**2 + 4 * 22 * 20
    hidden = top["value"]["inaccessible_area_fraction"]
    assert top["ok"] is False
    assert hidden == round((4 * 22 * 20 + 20**2) / total_area, 4)
    assert indexed["axes_mode"] == mode
    assert indexed["inaccessible_area_fraction"] < hidden


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_uniform_beam_section_integrals_and_slenderness(axis):
    beam = P.box(np.roll([0.06, 0.024, 0.02], axis), center=[1.0, 1.0, 1.0])
    result = design.structural(beam)
    value = result["value"]
    assert result["ok"] is True
    assert value["dominant_axis"] == "xyz"[axis]
    assert value["min_area_mm2"] == pytest.approx(24 * 20)
    assert value["area_bottleneck_ratio"] == pytest.approx(1.0)
    assert value["min_inertia_mm4"] == pytest.approx(24 * 20**3 / 12)
    assert value["inertia_bottleneck_ratio"] == pytest.approx(1.0)
    assert value["slenderness_ratio"] == pytest.approx(60 * math.sqrt(12) / 20)
    assert value["concave_stress_riser_edges"] == 0
    assert result["detail"]["valid_slices"] == 24
    section = result["detail"]["weakest_section"]
    assert section["centroid_uv_mm"] == pytest.approx([1000, 1000])
    assert section["J_mm4"] == pytest.approx((24 * 20**3 + 20 * 24**3) / 12)


def test_principal_inertia_survives_rotation_and_large_world_offset():
    beam = P.box([0.06, 0.024, 0.02]).transform(rotate_deg=(33, 0, 0), translate=(1e5,) * 3)
    value = design.structural(beam)["value"]
    assert value["min_area_mm2"] == pytest.approx(480)
    assert value["min_inertia_mm4"] == pytest.approx(16000)


def test_single_center_cut_preserves_thin_section_inertia():
    # Direct subtraction of the two principal-moment terms loses this inertia.
    strip = P.box([0.05, 0.02, 2e-10])
    result = design.structural(strip, slices=1)
    assert result["value"]["weakest_section_pos_mm"] == 0.0
    expected = 20 * (2e-7)**3 / 12
    assert result["value"]["min_inertia_mm4"] == pytest.approx(expected, rel=1e-6, abs=0)


def test_holes_subtract_and_disconnected_contours_add():
    outer = P.box([0.06, 0.03, 0.02])
    inner = P.box([0.056, 0.01, 0.008])
    hollow = M.concat([outer, M.Mesh(inner.verts, inner.faces[:, ::-1])])
    value = design.structural(hollow)["value"]
    assert value["median_area_mm2"] == pytest.approx(30 * 20 - 10 * 8)
    assert value["median_inertia_mm4"] == pytest.approx((30 * 20**3 - 10 * 8**3) / 12)
    pair = M.concat([P.box([0.06, 0.01, 0.02], center=(0, y, 0)) for y in (-0.015, 0.015)])
    value = design.structural(pair)["value"]
    assert value["min_area_mm2"] == pytest.approx(400)
    assert value["min_inertia_mm4"] == pytest.approx(2 * 10 * 20**3 / 12)


def test_off_center_notch_localizes_bottleneck_even_with_relaxed_slenderness():
    bar = P.box([0.1, 0.032, 0.032], center=[0.05, 0, 0])
    notch = P.box([0.016, 0.042, 0.035], center=[0.062, 0, 0.0075])
    part = boolean.difference(bar, notch)
    result = design.structural(part, slenderness_limit=100)
    value = result["value"]
    assert result["ok"] is False
    assert value["area_bottleneck_ratio"] == pytest.approx(6 / 32)
    assert value["inertia_bottleneck_ratio"] == pytest.approx((6 / 32)**3)
    assert value["weakest_section_pos_mm"] == pytest.approx(62, abs=4)
    assert value["concave_stress_riser_edges"] == 2
    assert "%.3f mm" % value["weakest_section_pos_mm"] in result["advice"]


def test_slender_pin_fails_with_constant_area():
    pin = P.cylinder(0.003, 0.09)
    result = design.structural(pin)
    assert result["ok"] is False and "slenderness" in result["advice"].lower()
    assert result["value"]["slenderness_ratio"] > 15
    assert result["value"]["area_bottleneck_ratio"] == pytest.approx(1)
    assert design.structural(pin, slenderness_limit=65)["ok"] is True
    with pytest.raises(ValueError, match="slices"):
        design.structural(pin, slices=0)


def test_empty_collapsed_and_open_sections_are_safe():
    empty = M.Mesh(np.empty((0, 3)), np.empty((0, 3), dtype=int))
    collapsed = M.Mesh([[0, 0, 0], [0.01, 0, 0], [0.02, 0, 0]], [[0, 1, 2]])
    for part in (empty, collapsed):
        report = design.design_report(part, rules=WP9_RULES)
        assert report["summary"]["not_applicable"] == 4
        json.dumps(report, allow_nan=False)
    box = P.box([0.06, 0.024, 0.02])
    for part in (M.Mesh(box.verts, box.faces[2:]), M.Mesh(box.verts, box.faces[:2])):
        report = design.design_report(part, rules=WP9_RULES)
        assert report["checks"][-1]["ok"] is None
        json.dumps(report, allow_nan=False)


def test_complete_report_and_rule_selection():
    part = P.box([0.06, 0.024, 0.02])
    full = design.design_report(part)
    assert full["schema"] == full["method"] == "atta.design/v1"
    assert full["exact"] is False and full["units"] == "mm"
    assert tuple(c["id"] for c in full["checks"]) == design.RULE_NAMES
    assert len(design.RULE_NAMES) == 10 and "structural" in design.__all__
    assert sum(full["summary"][k] for k in ("passed", "failed", "not_applicable")) == 10
    json.dumps(full, allow_nan=False)
    only = design.design_report(part, rules=["structural"], slenderness_limit=10)
    assert len(only["checks"]) == 1 and only["summary"]["failed_ids"] == ["structural"]


def test_design_module_forwards_rule_options(monkeypatch):
    from atta.core.registry import MODULES
    from atta.modules import design as module

    props = MODULES["design"].tool_schema["inputSchema"]["properties"]
    assert props["slenderness_limit"]["default"] == 15.0
    assert props["axes_mode"]["default"] == "3axis"
    assert props["pull_axis"]["default"] == [0.0, 0.0, 1.0]
    part = _slot()
    monkeypatch.setattr(module, "load_model", lambda mid: ({"model_id": mid}, part, {}))
    report = module.dispatch("audit", {"model_id": "slot", "slenderness_limit": 1,
                                      "rules": "moldability,machinability,structural",
                                      "pull_axis": [0, 1, 0], "axes_mode": "3+2"})
    mold, machine, structure = report["checks"]
    assert mold["value"]["undercut_faces"] == 0
    assert machine["value"]["axes_mode"] == "3+2"
    assert structure["detail"]["slenderness_limit"] == 1 and structure["ok"] is False


def test_wp9_imports_are_lazy_and_rules_need_no_scipy():
    subprocess.run([sys.executable, "-c", """
import sys
import atta.modules.design
assert 'atta.design' not in sys.modules
from atta import design, primitives
assert not {'atta.bvh', 'atta.metrology', 'atta.probe', 'scipy'}.intersection(sys.modules)
part = primitives.box([.04, .02, .02])
design.design_report(part, rules=['printability', 'moldability', 'machinability', 'structural'])
assert 'atta.bvh' in sys.modules and 'scipy' not in sys.modules
"""], check=True)
