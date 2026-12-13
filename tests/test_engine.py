# -*- coding: utf-8 -*-
"""Engine facade integration with the blank-slate gauss-core kernel."""

from __future__ import annotations

import json

import pytest

from atta import engine, features, recipes, state


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("ATTA_HOME", str(tmp_path))
    return tmp_path


def _plate_spec(height: float = 20.0) -> dict:
    return {
        "schema": "atta.spec/v3",
        "name": "plate-with-hole",
        "model": {
            "kind": "graph",
            "params": {"width": 80.0, "depth": 50.0, "height": float(height), "hole_r": 5.0},
            "output": "cut",
            "features": [
                {"id": "plate", "op": "box",
                 "args": {"size": [{"$param": "width"}, {"$param": "depth"}, {"$param": "height"}],
                          "center": [40, 25, {"$expr": "height / 2"}]}},
                {"id": "hole", "op": "cylinder",
                 "args": {"radius": {"$param": "hole_r"},
                          "height": {"$expr": "height + 10"},
                          "center": [40, 25, {"$expr": "height / 2"}]}},
                {"id": "cut", "op": "difference", "inputs": ["plate", "hole"]},
            ],
        },
        "constraints": {"bbox": {"x": [75, 85]}},
    }


@pytest.fixture()
def temp_recipe():
    rec = recipes.Recipe(
        id="ext.engine_demo",
        name="Engine Demo Block",
        description="Temporary external recipe for engine integration tests.",
        material="steel",
        expected_genus=0,
        params={
            "height": recipes.ParamSpec("float", 95.0, min=40.0, max=160.0, unit="mm"),
            "width": recipes.ParamSpec("float", 50.0, min=20.0, max=100.0, unit="mm"),
        },
        presets={"safe": {}, "nominal": {}, "hero": {}},
        constraints=[],
        build=lambda v, q: (
            features.evaluate([{"id": "b", "op": "box",
                                "args": {"size": [v["width"] * 1000.0, v["width"] * 1000.0, v["height"] * 1000.0]}}]),
            {"material": "steel"},
        ),
    )
    recipes.register(rec)
    try:
        yield rec
    finally:
        recipes.unregister(rec.id)


def test_doctor_deep_reports_ready(home):
    out = engine.doctor(deep=True)
    assert out["ok"] is True
    assert out["smoke"]["closed"] is True
    assert out["recipes"] == []
    assert out["features"] >= 70


def test_catalog_lists_blank_slate_and_features(home):
    out = engine.catalog(verbose=True)
    assert out["kernel_mode"] == "blank_slate"
    assert out["recipes"] == []
    assert "box" in out["features"]
    assert "difference" in out["features"]
    assert "shell" in out["features"]
    assert out["materials"]
    assert "profile" in out["modules"]
    assert set(out["native_formats"]) == {"glb", "3mf", "obj", "stl"}
    schema = engine.spec(op="schema")
    assert schema["schema"] == "atta.spec/v3"
    assert {"graph", "assembly"} <= set(schema["model_kinds"])
    assert "not_on_face" in schema["graph_model"]["features"]


def test_model_external_recipe_is_closed_and_persisted(home, temp_recipe):
    out = engine.model(temp_recipe.id, quality="draft")
    assert out["status"] == "ok"
    assert out["facts"]["closed"] is True
    assert out["facts"]["genus"] == 0
    mid = out["model_id"]
    rec = state.get(mid)
    assert rec and rec["spec"]["model"]["id"] == temp_recipe.id
    assert (home / "_atta" / "models.json").is_file()


def test_model_graph_builds_and_measures(home):
    out = engine.model(spec=_plate_spec(height=6.0))
    assert out["status"] == "ok"
    assert out["facts"]["closed"] is True
    assert out["facts"]["genus"] == 1
    assert 18000 < out["facts"]["volume_mm3"] < 26000


def test_spec_propose_records_assumptions(home, temp_recipe):
    spec = {
        "schema": "atta.spec/v3",
        "name": "demo-min",
        "model": {"kind": "recipe", "id": temp_recipe.id, "params": {"height": 110}},
    }
    out = engine.spec(spec, op="propose")
    assert out["ok"] is True
    assert out["assumption_ledger"]
    assert all(row["status"] == "assumed" for row in out["assumption_ledger"])
    built = engine.model(spec=spec)
    assert built["status"] == "ok"
    assert built["facts"]["bbox_mm"]["size"][2] == pytest.approx(110.0, abs=0.01)


def test_describe_returns_probes(home):
    mid = engine.model(spec=_plate_spec())["model_id"]
    out = engine.describe(mid, probe=["bbox", "topology", "silhouette"], wall=True)
    assert out["facts"]["closed"] is True
    assert "bbox" in out["probes"]
    assert "topology" in out["probes"]
    assert "silhouette" in out["probes"]
    assert out["facts"]["wall"]["min_mm"] is not None


def test_verify_pass_and_fail(home):
    mid = engine.model(spec=_plate_spec())["model_id"]
    ok = engine.verify(mid, level="standard")
    assert ok["verdict"] == "pass"
    assert ok["score"] == 1.0
    assert ok["mesh_hash"]

    bad = engine.verify(mid, level="standard",
                        constraints={"bbox": {"z": [500, 600]}})
    assert bad["verdict"] == "fail"
    assert bad["issues"]
    assert any(i.get("fix") for i in bad["issues"])


def test_variant_returns_ranked_candidates(home):
    out = engine.variant(
        spec=_plate_spec(), count=4, ranges={"height": [15, 45]},
        targets={"bbox_z": [25.0, 35.0]}, objective={"volume_mm3": "min"},
    )
    assert out["status"] == "ok"
    assert out["feasible"] is True
    assert out["best"] and out["best"].get("verdict") in ("pass", "degraded")
    assert out["candidates"]


def test_run_pipeline_threads_model_id(home):
    out = engine.run([
        {"tool": "atta_model", "args": {"spec": _plate_spec(), "quality": "draft"}},
        {"tool": "atta_inspect", "args": {"model_id": "$prev", "level": "basic"}},
        {"tool": "atta_inspect", "args": {"model_id": "$prev", "verify": False,
                                           "probe": "bbox"}},
    ])
    assert out["ok"], out
    results = [row["result"] for row in out["steps"]]
    assert [row["ok"] for row in results] == [True, True, True]
    assert [row["data"]["model_id"] for row in results] == [out["last_model_id"]] * 3
    assert results[1]["data"]["verify"]["verdict"] == "pass"
    assert "bbox" in results[2]["data"]["probes"]


def test_rebuild_from_spec_after_process_state_loss(home):
    mid = engine.model(spec=_plate_spec(height=100.0))["model_id"]
    path = home / "_atta" / "models.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert mid in raw["models"]
    out = engine.describe(mid, probe="bbox")
    assert out["model_id"] == mid
    assert out["facts"]["bbox_mm"]["size"][2] == pytest.approx(100.0, abs=0.01)
