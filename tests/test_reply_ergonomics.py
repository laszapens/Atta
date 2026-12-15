# -*- coding: utf-8 -*-
"""Progressive discovery, compact replies, attachments and errors for gauss-core."""

from __future__ import annotations

import json

import pytest

from atta.agent import tools
from atta.core.registry import MODULES, REGISTRY


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    """Every test starts with a blank workspace and four advertised tools."""
    monkeypatch.setenv("ATTA_HOME", str(tmp_path))
    REGISTRY.reset()
    try:
        yield tmp_path
    finally:
        REGISTRY.reset()


def _size(value) -> int:
    return len(json.dumps(value, ensure_ascii=False).encode("utf-8"))


def _call(tool, **args):
    result = tools.call_tool(tool, args)
    assert result["ok"] and result["error"] is None, result
    return result["data"]


def _seeds(op, **args):
    return _call("atta_module", action="call", module="seeds", op=op, args=args)


def _ring_spec(segments: int = 120) -> dict:
    """A feature graph whose spec embeds a long point list."""
    return {
        "schema": "atta.spec/v3",
        "name": "ring",
        "model": {
            "kind": "graph",
            "output": "out",
            "features": [{
                "id": "out",
                "op": "revolve",
                "args": {
                    "profile_rz": [[i * 0.5, (i % 7) * 3.0] for i in range(segments)],
                    "segments": 64,
                },
            }],
        },
    }


def test_default_discovery_is_compact_and_complete():
    schemas = tools.tool_schemas()
    assert [tool["name"] for tool in schemas] == [
        "atta_model", "atta_inspect", "atta_deliver", "atta_module"]
    assert len(json.dumps(schemas, ensure_ascii=False)) < 4200
    listing = _call("atta_module", action="list")
    assert _size(listing) < 4200
    assert listing["profile"] == "core" and listing["enabled_modules"] == []
    assert {entry["name"] for entry in listing["modules"]} == set(MODULES)
    assert all(entry["ops"] and not entry["enabled"] and "skill" not in entry
               for entry in listing["modules"])


def test_module_schema_and_skill_arrive_on_demand():
    before = tools.tool_schemas()
    enabled = _call("atta_module", action="enable", module="seeds")
    assert enabled["tools_added"] == ["atta_seed"]
    assert "sprout" in enabled["skill"] and "search" in enabled["skill"]
    assert enabled["how_to_call"]["direct_tool"] == "atta_seed"
    assert _call("atta_module", action="enable", module="seeds")["tools_added"] == []
    active = tools.tool_schemas()
    assert active[:-1] == before and active[-1]["name"] == "atta_seed"
    assert {"op", "query", "seed"} <= active[-1]["inputSchema"]["properties"].keys()
    assert _call("atta_module", action="disable", module="seeds")["tools_removed"] == ["atta_seed"]
    assert tools.tool_schemas() == before


def test_seed_cards_report_omissions_and_limit():
    data = _seeds("search", limit=3)
    assert data["matched"] == data["total_indexed"] == 52
    assert data["shown"] == len(data["cards"]) == 3
    assert "3 shown" in data["one_line"] and _size(data) < 4000
    for card in data["cards"]:
        assert card["hash"] and card["summary"] and isinstance(card["params"], list)
        assert "spec" not in card


def test_seed_facets_reach_every_bundled_object_once():
    stats = _seeds("stats")
    assert stats["by_kind"] == {"part": 46, "macro": 4, "assembly": 2}
    seen = []
    for kind, count in stats["by_kind"].items():
        page = _call("atta_seed", op="search", kind=kind, limit=50)
        assert page["shown"] == page["matched"] == count
        assert all(card["kind"] == kind for card in page["cards"])
        seen.extend(card["hash"] for card in page["cards"])
    assert len(set(seen)) == len(seen) == stats["total"] == 52


def test_seed_lookup_returns_full_parameter_schema():
    cards = _seeds("search", query="mug", kind="part", limit=1)["cards"]
    assert len(cards) == 1 and cards[0]["name"] == "product.mug"
    item = _call("atta_seed", op="inspect", seed=cards[0]["hash"])
    assert item["name"] == cards[0]["name"]
    height = item["params"]["height"]
    assert height["unit"] == "mm" and height["min"] < height["default"] < height["max"]
    assert set(item["params"]) == set(cards[0]["params"])


def test_unknown_seed_and_module_are_structured_errors():
    missing = tools.call_tool("atta_seed", {"op": "inspect", "seed": "no.such.seed"})
    assert not missing["ok"] and missing["error"]["code"] == "seed_not_found"
    assert missing["error"]["path"] == "seed" and "no.such.seed" in missing["error"]["message"]
    unknown = tools.call_tool("atta_module", {"action": "enable", "module": "not_a_module"})
    assert not unknown["ok"] and unknown["error"]["code"] == "unknown_module"
    assert "seeds" in unknown["error"]["fix"]


def test_feature_schema_is_available_in_verbose_compatibility_catalog():
    data = _call("atta_catalog", verbose=True)
    assert data["kernel_mode"] == "blank_slate" and data["recipes"] == []
    revolve = data["features"]["revolve"]
    assert _size(revolve) < 2000
    assert "profile_rz" in set(revolve["required"]) | set(revolve["optional"])
    assert "segments" in revolve["optional"]


def test_unknown_feature_validation_is_actionable():
    spec = {"model": {"kind": "graph", "features": [{"id": "bad", "op": "not_an_op"}]}}
    data = _call("atta_model", op="validate", spec=spec)
    assert not data["ok"]
    error = data["errors"][0]
    assert error["code"] == "unknown_feature" and error["path"] == "$.model.features[0].op"
    assert "revolve" in error["fix"]


def test_seed_lookups_do_not_register_recipes_or_disturb_features():
    first = _call("atta_catalog")
    assert first["recipes"] == [] and len(first["features"]) >= 77
    cards = _seeds("search", limit=2)["cards"]
    assert len(cards) == 2
    for card in cards:
        assert _call("atta_seed", op="inspect", seed=card["hash"])["name"] == card["name"]
    again = tools.call_tool("atta_catalog", {"recipe": "product.mug", "offset": 10})
    assert again["ok"] and again["data"]["recipes"] == []
    assert again["data"]["features"] == first["features"]
    assert {w["argument"] for w in again["warnings"] if w["code"] == "ignored_argument"} == {
        "recipe", "offset"}


def test_ergonomic_pass_keeps_images_a_list():
    """``_compact`` must not turn ``images`` into a truncation dict.

    The DSH plugin's ``collectImages`` and the MCP image content blocks both
    iterate this list; a dict in its place is a silent attachment failure.
    """
    payload = {
        "model_id": "mdl_test",
        "images": [{"view": "iso", "path": "a.png"}],
    }
    out = tools._ergonomic(payload)
    assert isinstance(out["images"], list)
    assert out["images"][0]["path"] == "a.png"


def test_ergonomic_pass_keeps_a_long_images_list_intact():
    """Even past the truncation threshold, ``images`` stays a plain list."""
    payload = {"images": [{"path": "p%d.png" % i} for i in range(tools.MAX_ARRAY + 10)]}
    out = tools._ergonomic(payload)
    assert isinstance(out["images"], list)
    assert len(out["images"]) == tools.MAX_ARRAY + 10


def test_ergonomic_pass_keeps_files_a_list():
    payload = {"files": [{"path": "m.glb"}, {"path": "m.obj"}]}
    out = tools._ergonomic(payload)
    assert isinstance(out["files"], list)
    assert len(out["files"]) == 2


# --------------------------------------------------------------------------- #
# 3. oversized nested arrays get an explicit marker
# --------------------------------------------------------------------------- #


def test_compact_truncates_a_long_array_with_a_marker():
    payload = {"profile": [[i, i * 2.0] for i in range(tools.MAX_ARRAY + 56)]}
    out = tools._compact(payload)
    marker = out["profile"]
    assert isinstance(marker, dict), "a long array must become a marker, not a list"
    assert marker["truncated"] is True
    assert marker["n_total"] == tools.MAX_ARRAY + 56
    assert marker["n_shown"] == tools.MAX_ARRAY
    assert marker["head"] == payload["profile"][:len(marker["head"])]
    assert marker["tail"] == payload["profile"][-len(marker["tail"]):]
    assert len(marker["head"]) + len(marker["tail"]) == tools.MAX_ARRAY


def test_compact_leaves_a_small_array_alone():
    payload = {"profile": [[0, 0], [1, 2]]}
    out = tools._compact(payload)
    assert out["profile"] == [[0, 0], [1, 2]]


def test_compact_truncates_a_huge_string():
    payload = {"text": "x" * (tools.MAX_STRING + 500)}
    out = tools._compact(payload)
    assert "truncated" in out["text"]
    assert len(out["text"]) < tools.MAX_STRING + 200


def test_atta_run_step_contents_are_truncated(home):
    """A model spec embedded in a run step must not bypass compression.

    ``steps``/``checks``/``issues`` are exempt from *being* truncated (they are
    small record tables the model reads directly), but their contents are still
    walked — a feature graph can carry thousands of profile points.
    """
    out = tools.call_tool("atta_run", {"steps": [
        {"tool": "atta_model", "args": {"spec": _ring_spec(120)}},
        {"tool": "atta_module",
         "args": {"action": "call", "module": "perception", "op": "trace",
                  "args": {"model_id": {"$prev": "model_id"}}}},
    ]})
    assert out["ok"] is True, out
    data = out["data"]
    assert isinstance(data["steps"], list)
    assert data["status"] == "ok"

    # The perception module returns the construction trace.
    trace_step = data["steps"][1]
    assert trace_step["ok"] is True, trace_step
    trace = trace_step["data"]["trace"]
    profile = trace["steps"][0]["args"]["profile_rz"]
    assert isinstance(profile, dict), (
        "a 120-point profile inside atta_run was not compressed"
    )
    assert profile["truncated"] is True
    assert profile["n_total"] == 120


@pytest.mark.parametrize("name,args", [
    ("atta_model", {}),
    ("atta_inspect", {"model_id": "missing"}),
    ("atta_deliver", {"model_id": "missing"}),
    ("atta_module", {"action": "unknown"}),
    ("atta_nope", {}),
])
def test_every_core_failure_carries_an_actionable_fix(name, args):
    out = tools.call_tool(name, args)
    assert out["ok"] is False, out
    error = out["error"]
    assert error["code"] and error["message"]
    assert isinstance(error.get("fix"), str) and error["fix"].strip()


def test_internal_error_gets_a_fallback(monkeypatch):
    from atta.core import kernel

    def boom(**kwargs):
        raise RuntimeError("unexpected backend failure")

    monkeypatch.setattr(kernel, "doctor", boom)
    out = tools.call_tool("atta_module", {"action": "doctor"})
    assert out["ok"] is False and out["error"]["code"] == "internal_error"
    assert "unexpected backend failure" in out["error"]["message"]
    assert "doctor" in out["error"]["fix"]


@pytest.fixture
def inspected():
    graph = {"kind": "graph", "features": [
        {"id": "body", "op": "box", "args": {"size": [12, 8, 5]}}]}
    model_id = _call("atta_model", spec={"model": graph})["model_id"]
    return _call("atta_inspect", model_id=model_id, level="basic")


def test_inspect_exposes_one_line_ahead_of_the_blobs(inspected):
    assert inspected["one_line"] == inspected["facts"]["one_line"]
    assert inspected["one_line"].strip()
    assert list(inspected).index("one_line") <= 3


def test_verify_verdict_leads_the_payload(inspected):
    assert list(inspected).index("verdict") <= 2
    assert inspected["verdict"] == inspected["verify"]["verdict"] == "pass"
    assert list(inspected["verify"])[0] == "verdict"
