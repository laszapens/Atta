# -*- coding: utf-8 -*-
"""Comprehensive verification suite for ATTA-SEED v1 (protocol, gate, hub, macro hook, MCP)."""

from __future__ import annotations

import base64
import json
import zlib

import pytest

from atta import engine, features, recipes, seed_hub, seeds
from atta.agent import tools
from atta.errors import AttaError
from atta.version import SCHEMA_SPEC


def _box_spec():
    return {
        "schema": SCHEMA_SPEC,
        "model": {
            "kind": "graph",
            "units": "mm",
            "params": {"lx": 40.0, "ly": 30.0, "lz": 20.0},
            "features": [
                {"id": "b", "op": "rounded_box", "args": {
                    "size": [{"$param": "lx"}, {"$param": "ly"}, {"$param": "lz"}],
                    "radius": 3.0,
                    "center": [0, 0, {"$expr": "lz / 2"}],
                }},
            ],
        },
    }


def _box_params():
    return {
        "lx": {"type": "float", "default": 40.0, "min": 20.0, "max": 80.0, "unit": "mm"},
        "ly": {"type": "float", "default": 30.0, "min": 16.0, "max": 60.0, "unit": "mm"},
        "lz": {"type": "float", "default": 20.0, "min": 10.0, "max": 50.0, "unit": "mm"},
    }


# ------------------------------------------------------------------ 1. Canonicalization & DNA codec

def test_canonical_json_deterministic_and_utf16_order():
    a = {"b": -0.0, "a": 10.0000000001, "z": [1, 2.5]}
    b = {"z": [1, 2.5], "a": 10, "b": 0}
    assert seeds.canonical_json(a) == seeds.canonical_json(b)
    with pytest.raises(AttaError) as exc:
        seeds.canonical_json({"x": float("nan")})
    assert exc.value.code == "bad_seed"


def test_dna_encode_decode_inline_ref_query_and_tamper_detection(tmp_path):
    tpl = seeds.distill(
        _box_spec(),
        name="demo.box",
        params=_box_params(),
        domain="enclosure",
        tags=["box", "方块"],
        summary="Simple rounded box",
    )
    h = seeds.template_hash(tpl)
    assert len(h) == 16

    # Inline URI with instance query overrides
    uri = seeds.encode_seed(tpl, "G0.C2.K0.L1.S40x30x20.W20.T1.5.P3", overrides={"lx": 55.5})
    assert uri.startswith("AS1:")
    assert "~" in uri and "?lx=55.5" in uri

    dec = seeds.decode_seed(uri)
    assert dec["hash"] == h
    assert dec["inline"] is True
    assert dec["overrides"] == {"lx": 55.5}
    assert dec["template"]["name"] == "demo.box"

    # Tampered hash must be rejected
    bad_uri = uri.replace(h, "0" * 16 if h != "0" * 16 else "f" * 16)
    with pytest.raises(AttaError) as exc:
        seeds.decode_seed(bad_uri)
    assert exc.value.code == "seed_hash_mismatch"

    # Oversized zip-bomb payload must be rejected
    bomb = zlib.compress(b"A" * (seeds.MAX_DECOMPRESSED_BYTES + 1024), level=9)
    bomb_b64 = base64.urlsafe_b64encode(bomb).decode("ascii").rstrip("=")
    with pytest.raises(AttaError) as exc:
        seeds.decode_seed(f"AS1:G0@{h}~{bomb_b64}")
    assert exc.value.code == "seed_zip_bomb"

    # Ref-only URI resolves from hub CAS
    gate = seeds.seed_gate(tpl, n_lhs=3)
    assert gate["passed"] is True
    seed_hub.put_seed(gate, root=tmp_path)
    ref_uri = seeds.encode_seed(tpl, gate["phenotype"]["codon"], force_ref=True)
    assert "~" not in ref_uri

    class _H:
        @staticmethod
        def get_object(key):
            return seed_hub.get_object(key, root=tmp_path)

    dec_ref = seeds.decode_seed(ref_uri, hub=_H)
    assert dec_ref["inline"] is False
    assert dec_ref["hash"] == h


# ------------------------------------------------------------------ 2. Ironclad 4-stage seed_gate rejection tests

def test_gate_rejects_malicious_ast_and_unknown_ops():
    bad_spec = _box_spec()
    bad_spec["model"]["vars"] = {"evil": "__import__('os').system('echo hi')"}
    tpl = seeds.distill(bad_spec, name="bad.rce", params=_box_params())
    res = seeds.seed_gate(tpl, n_lhs=2)
    assert res["passed"] is False
    assert any(e["gate"] == "security" for e in res["errors"])

    bad_op = _box_spec()
    bad_op["model"]["features"][0]["op"] = "exec_python_backdoor"
    tpl2 = seeds.distill(bad_op, name="bad.op", params=_box_params())
    res2 = seeds.seed_gate(tpl2, n_lhs=2)
    assert res2["passed"] is False
    assert any(e["code"] == "unknown_op" for e in res2["errors"])


def test_gate_rejects_zombie_dead_parameters():
    params = _box_params()
    params["zombie_param"] = {"type": "float", "default": 10.0, "min": 5.0, "max": 25.0}
    tpl = seeds.distill(_box_spec(), name="bad.zombie", params=params)
    res = seeds.seed_gate(tpl, check_sensitivity=True, n_lhs=2)
    assert res["passed"] is False
    assert any(e["code"] == "dead_parameters" and "zombie_param" in e.get("params", []) for e in res["errors"])


def test_gate_rejects_open_non_watertight_and_paper_thin():
    # Open Coons patch without thicken -> non-watertight
    open_spec = {
        "schema": SCHEMA_SPEC,
        "model": {
            "kind": "graph", "units": "mm",
            "features": [
                {"id": "p", "op": "coons", "args": {
                    "u_samples": 6, "v_samples": 6,
                    "edges": {"$expr": (
                        "[[[x, 0, 0] for x in linspace(0, s, 6)],"
                        "[[s, y, 0] for y in linspace(0, s, 6)],"
                        "[[x, s, 0] for x in linspace(0, s, 6)],"
                        "[[0, y, 0] for y in linspace(0, s, 6)]]"
                    )},
                }},
            ],
        },
    }
    tpl_open = seeds.distill(open_spec, name="bad.open", params={"s": {"type": "float", "default": 30.0, "min": 20.0, "max": 50.0}})
    res_open = seeds.seed_gate(tpl_open, n_lhs=2)
    assert res_open["passed"] is False
    assert any(e["gate"] == "fuzz" for e in res_open["errors"])

    # Paper-thin sheet (< 0.35 mm) rejected unless thin_feature=True
    thin_spec = {
        "schema": SCHEMA_SPEC,
        "model": {
            "kind": "graph", "units": "mm",
            "features": [{"id": "b", "op": "box", "args": {"size": [{"$param": "w"}, 30.0, 0.12]}}],
        },
    }
    tpl_thin = seeds.distill(thin_spec, name="bad.thin", params={"w": {"type": "float", "default": 40.0, "min": 20.0, "max": 60.0}})
    res_thin = seeds.seed_gate(tpl_thin, n_lhs=2)
    assert res_thin["passed"] is False
    assert any(e["code"] == "paper_thin_wall" for e in res_thin["errors"])


def test_gate_rejects_floating_assembly_and_noop_modifier_macro():
    # Assembly with an unmated floating second part
    bad_asm = {
        "schema": SCHEMA_SPEC,
        "model": {
            "kind": "assembly", "units": "mm",
            "parts": [
                {"id": "a", "fixed": True,
                 "graph": {"features": [{"id": "b", "op": "box", "args": {"size": [{"$param": "s"}, 20, 10]}}]}},
                {"id": "b", "transform": {"translate_mm": [100, 0, 0]},
                 "graph": {"features": [{"id": "b", "op": "box", "args": {"size": [15, 15, 10]}}]}},
            ],
            "mates": [],
        },
    }
    tpl_asm = seeds.distill(bad_asm, name="bad.float_asm", kind="assembly",
                            params={"s": {"type": "float", "default": 30.0, "min": 20.0, "max": 50.0}})
    res_asm = seeds.seed_gate(tpl_asm, n_lhs=2)
    assert res_asm["passed"] is False
    assert any("floating" in e["message"] for e in res_asm["errors"])

    # 1-input modifier macro that returns $input unchanged
    noop_macro = {
        "arity": 1,
        "features": [{"id": "pass", "op": "transform", "inputs": ["$input"], "args": {"translate": [0, 0, 0]}}],
    }
    tpl_m = seeds.distill(noop_macro, name="bad.noop_macro", kind="macro", params={})
    res_m = seeds.seed_gate(tpl_m, check_sensitivity=False, n_lhs=0)
    assert res_m["passed"] is False
    assert any("no geometric change" in e["message"] for e in res_m["errors"])


# ------------------------------------------------------------------ 3. Three first-class kinds + $seed macro hook + Hub search

def test_part_macro_assembly_lifecycle_and_dollar_seed_macro(tmp_path, monkeypatch):
    monkeypatch.setenv("ATTA_SEED_HOME", str(tmp_path))

    # 1) Distill & store a part seed
    part_res = seed_hub.distill_and_store(
        _box_spec(),
        name="demo.enclosure_box",
        params=_box_params(),
        domain="enclosure",
        process="fdm_print",
        tags=["enclosure", "box", "外壳"],
        summary="Rounded solid enclosure blank",
        root=tmp_path,
        n_lhs=3,
    )
    assert part_res["passed"] is True, part_res
    assert part_res["status"] == "stored"
    assert part_res["codon"].startswith("G0.")

    # Exact duplicate returns duplicate_exact idempotently
    dup_res = seed_hub.distill_and_store(
        _box_spec(),
        name="demo.enclosure_box",
        params=_box_params(),
        domain="enclosure",
        process="fdm_print",
        tags=["enclosure", "box", "外壳"],
        summary="Rounded solid enclosure blank",
        root=tmp_path,
        n_lhs=3,
    )
    assert dup_res["status"] == "duplicate_exact"

    # 2) Distill & store a 0-input generator macro and a 1-input modifier macro
    boss_macro = {
        "arity": 0,
        "features": [
            {"id": "b", "op": "boss", "args": {
                "radius": {"$param": "r"}, "height": {"$param": "h"}, "hole_radius": {"$param": "hr"},
            }},
        ],
    }
    m0 = seed_hub.distill_and_store(
        boss_macro,
        name="demo.boss_gene",
        kind="macro",
        params={
            "r": {"type": "float", "default": 6.0, "min": 4.0, "max": 10.0},
            "h": {"type": "float", "default": 14.0, "min": 6.0, "max": 25.0},
            "hr": {"type": "float", "default": 2.2, "min": 1.2, "max": 4.0},
        },
        constraints=["hr < r * 0.65"],
        domain="enclosure",
        tags=["boss", "standoff", "螺柱"],
        summary="Reusable mounting boss macro",
        root=tmp_path,
        n_lhs=3,
    )
    assert m0["passed"] is True, m0
    assert m0["codon"].startswith("MAC0.")

    hole_macro = {
        "arity": 1,
        "harness": {"size": [60.0, 60.0, 12.0]},
        "features": [
            {"id": "h", "op": "hole", "inputs": ["$input"], "args": {
                "radius": {"$param": "r"}, "center": [0, 0, 0], "through": True,
            }},
        ],
    }
    m1 = seed_hub.distill_and_store(
        hole_macro,
        name="demo.center_bore",
        kind="macro",
        params={"r": {"type": "float", "default": 6.0, "min": 2.0, "max": 14.0}},
        domain="bracket",
        tags=["hole", "bore", "通孔"],
        summary="1-input modifier macro drilling central bore",
        root=tmp_path,
        n_lhs=3,
    )
    assert m1["passed"] is True, m1
    assert m1["codon"].startswith("MAC1.")

    # 3) Compose BOTH macro seeds directly in a blank-slate graph via $seed & args.seed!
    composed_mesh = features.evaluate(
        [
            {"id": "plate", "op": "box", "args": {"size": [50, 50, 8], "center": [0, 0, 4]}},
            {"id": "bored", "op": "macro", "inputs": ["plate"], "args": {"seed": "demo.center_bore", "params": {"r": 8.0}}},
            {"id": "stud", "op": "macro", "args": {"name": "boss_from_seed", "params": {"r": 7.0, "h": 16.0, "hr": 2.5}}},
            {"id": "stud_moved", "op": "transform", "inputs": ["stud"], "args": {"translate": [16, 0, 7.5]}},
            {"id": "out", "op": "union", "inputs": ["bored", "stud_moved"]},
        ],
        macros={"boss_from_seed": {"$seed": m0["seed_uri"]}},
    )
    topo = composed_mesh.topology()
    assert topo["closed"] is True
    assert topo["genus"] == 1  # center bore + blind hole in boss

    # 4) Bilingual BM25 + Phenotype filter + Shape-by-shape similarity search
    s_zh = seed_hub.search("外壳", root=tmp_path)
    assert s_zh["shown"] == 1 and s_zh["cards"][0]["name"] == "demo.enclosure_box"

    s_sim = seed_hub.search(similar_to=composed_mesh, root=tmp_path)
    assert s_sim["shown"] == 3
    assert "shape_distance" in s_sim["cards"][0]

    # 5) Eject & dynamic recipe registration + cleanup (preserves blank-slate invariant)
    ej = seeds.eject("demo.enclosure_box", params={"lx": 60.0})
    assert ej["parent"] == part_res["hash"]
    assert ej["spec"]["model"]["params"]["lx"] == 60.0

    try:
        rec = seeds.register_as_recipe("demo.enclosure_box")
        assert recipes.get(rec.id) is rec
    finally:
        recipes.clear()
    assert len(recipes.all_recipes()) == 0

    # 6) Index disaster recovery rebuild
    (tmp_path / "index.tsv").unlink()
    rebuilt = seed_hub.build_index(root=tmp_path)
    assert rebuilt["indexed"] == 3 and not rebuilt["skipped"]


# ------------------------------------------------------------------ 4. MCP tool atta_seed & atta_run pipeline

def test_atta_seed_mcp_tool_and_run_pipeline(tmp_path, monkeypatch):
    monkeypatch.setenv("ATTA_HOME", str(tmp_path / "ws"))
    monkeypatch.setenv("ATTA_SEED_HOME", str(tmp_path / "seeds"))

    # Distill via MCP tool
    d = tools.call_tool("atta_seed", {
        "op": "distill",
        "name": "mcp.test_block",
        "spec": _box_spec(),
        "params_schema": _box_params(),
        "domain": "bracket",
        "tags": ["block", "test", "方块"],
        "summary": "MCP round-trip test block",
        "n_lhs": 2,
    })
    assert d["ok"] is True, d
    assert d["data"]["passed"] is True
    h = d["data"]["hash"]

    # Pipeline: search -> sprout(build=True) -> describe
    pipe = tools.call_tool("atta_run", {
        "steps": [
            {"tool": "atta_seed", "args": {"op": "search", "query": "方块"}},
            {"tool": "atta_seed", "args": {"op": "sprout", "seed": h, "params": {"lx": 50.0}, "build": True}},
            {"tool": "atta_describe", "args": {"model_id": {"$prev": "model_id"}}},
        ],
    })
    assert pipe["ok"] is True, pipe
    assert pipe["data"]["status"] == "ok"
    sprouted = pipe["data"]["results"][1]
    assert sprouted["model_id"].startswith("mdl_")

    # Inspect + stats + delete
    ins = tools.call_tool("atta_seed", {"op": "inspect", "seed": h})
    assert ins["ok"] is True and ins["data"]["name"] == "mcp.test_block"
    st = tools.call_tool("atta_seed", {"op": "stats"})
    assert st["ok"] is True and st["data"]["total"] == 1
    dl = tools.call_tool("atta_seed", {"op": "delete", "seed": h})
    assert dl["ok"] is True and dl["data"]["deleted"] is True


def test_bundled_repo_seeds_auto_mounted_in_fresh_workspace(tmp_path, monkeypatch):
    """A fresh workspace with only ATTA_HOME set sees all 52 repo-bundled seeds out of the box."""
    monkeypatch.setenv("ATTA_HOME", str(tmp_path / "fresh_ws"))
    monkeypatch.delenv("ATTA_SEED_HOME", raising=False)

    bdir = seed_hub.bundled_seed_home()
    assert bdir is not None and bdir.is_dir()

    st = seed_hub.stats()
    assert st["total"] == 52
    assert st["by_kind"]["part"] == 46
    assert st["by_kind"]["macro"] == 4
    assert st["by_kind"]["assembly"] == 2
    assert any(s["name"] == "bundled" and s["writable"] is False for s in st["sources"])

    # Out-of-the-box search + sprout of a legacy recipe seed
    hit = seed_hub.search("product.mug", limit=3)
    assert hit["cards"] and hit["cards"][0]["name"] == "product.mug"
    sp = seeds.sprout("product.mug", params={"height": 100.0})
    assert sp["kind"] == "part" and sp["params"]["height"] == 100.0
