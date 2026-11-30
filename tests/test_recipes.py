# -*- coding: utf-8 -*-
"""Recipe registry tests: blank-slate invariant + external plugin registration contract."""

from __future__ import annotations

import pytest

from atta import features
from atta.errors import AttaError
from atta.mesh import topology, volume
from atta.recipes import (
    ParamSpec,
    Recipe,
    Resolved,
    all_recipes,
    get,
    register,
    unregister,
)


def _sample_recipe(rid: str = "ext.test_block") -> Recipe:
    def _build(vals: dict, quality: str):
        w = vals["width"] * 1000.0
        d = vals["depth"] * 1000.0
        h = vals["height"] * 1000.0
        r = vals["hole_r"] * 1000.0
        feats = [{"id": "blk", "op": "box", "args": {"size": [w, d, h]}}]
        if vals["with_hole"]:
            feats.append({"id": "h", "op": "cylinder",
                          "args": {"radius": r, "height": h + 4.0}})
            feats.append({"id": "out", "op": "difference", "inputs": ["blk", "h"]})
        mesh = features.evaluate(feats)
        return mesh, {"material": "steel", "quality": quality}

    return Recipe(
        id=rid,
        name="Test Block",
        description="Ephemeral test recipe for external registry contract.",
        material="steel",
        expected_genus=1,
        params={
            "width": ParamSpec("float", 40.0, min=15.0, max=120.0, unit="mm"),
            "depth": ParamSpec("float", 40.0, min=15.0, max=120.0, unit="mm"),
            "height": ParamSpec("float", 20.0, min=5.0, max=80.0, unit="mm"),
            "hole_r": ParamSpec("float", 6.0, min=2.0, max=30.0, unit="mm"),
            "steps": ParamSpec("int", 16, min=6, max=64),
            "twist_deg": ParamSpec("float", 30.0, min=0.0, max=180.0, unit="deg"),
            "with_hole": ParamSpec("bool", True),
        },
        presets={
            "safe": {"width": 50.0, "hole_r": 5.0},
            "nominal": {},
            "hero": {"width": 45.0, "height": 25.0},
        },
        constraints=[{
            "id": "hole_fits",
            "expr": "(not with_hole) or (hole_r * 2 < min(width, depth) * 0.8)",
            "severity": "error",
            "message": "hole diameter exceeds 80% of block footprint",
            "fix": "reduce hole_r or increase width/depth",
        }],
        build=_build,
    )


@pytest.fixture()
def temp_recipe():
    rec = _sample_recipe()
    register(rec)
    try:
        yield rec
    finally:
        unregister(rec.id)


def test_blank_slate_registry_has_zero_builtin_recipes():
    assert all_recipes() == []
    with pytest.raises(AttaError) as ei:
        get("product.mug")
    assert ei.value.code == "unknown_recipe" and ei.value.fix


def test_external_register_unregister_and_duplicate_rejection(temp_recipe):
    assert [r.id for r in all_recipes()] == [temp_recipe.id]
    assert get(temp_recipe.id) is temp_recipe
    with pytest.raises(AttaError) as ei:
        register(temp_recipe)
    assert ei.value.code == "duplicate_recipe"


def test_resolve_units_presets_clamping_and_validation(temp_recipe):
    for preset in ("safe", "nominal", "hero"):
        res = temp_recipe.resolve(preset=preset)
        assert not res.blocked, (preset, res.issues)

    res = temp_recipe.resolve()
    assert isinstance(res, Resolved)
    assert res.display["height"] == pytest.approx(20.0)
    assert res.values["height"] == pytest.approx(0.020)
    assert res.display["twist_deg"] == pytest.approx(30.0)
    assert res.values["twist_deg"] == pytest.approx(30.0)

    unk = temp_recipe.resolve({"not_a_param": 3})
    assert any(i["code"] == "unknown_param" for i in unk.issues)
    assert not unk.blocked

    clamped = temp_recipe.resolve({"height": 9999.0})
    assert clamped.display["height"] == pytest.approx(80.0)
    assert any(i["code"] == "param_out_of_range" for i in clamped.issues)
    assert not clamped.blocked

    bad_type = temp_recipe.resolve({"steps": 12.5})
    assert bad_type.blocked
    assert any(i["code"] == "bad_param" for i in bad_type.issues)

    with pytest.raises(AttaError) as ei:
        temp_recipe.resolve(preset="giant")
    assert ei.value.code == "unknown_preset"

    blocked = temp_recipe.resolve({"width": 20.0, "hole_r": 12.0})
    assert blocked.blocked
    assert any(i["code"] == "hole_fits" for i in blocked.issues)


def test_external_recipe_builds_closed_and_toggles_genus(temp_recipe):
    res = temp_recipe.resolve()
    mesh, finish = temp_recipe.build_shape(res.values, "draft")
    facts = topology(mesh)
    assert facts["closed"]
    assert facts["genus"] == 1
    assert volume(mesh) > 0.0
    assert finish["material"] == "steel"

    solid = temp_recipe.resolve({"with_hole": False})
    mesh0, _ = temp_recipe.build_shape(solid.values, "draft")
    assert topology(mesh0)["closed"]
    assert topology(mesh0)["genus"] == 0
