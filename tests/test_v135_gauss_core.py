# -*- coding: utf-8 -*-
"""End-to-end verification suite for Atta v1.3.5 ("gauss-core").

Covers:
1. Cold-start import speed, zero leaked heavy modules, and 4-tool MCP schema token budget.
2. Hard-surface industrial B-Rep fillet -> verify -> 4-view/zebra/curvature native preview ->
   zero-Blender export (.glb, .3mf, .stl, .obj, .step, .dxf, .svg_drawing).
3. Organic SDF smooth transition -> verify -> native preview -> zero-Blender export.
4. No-generic-mesh-bevel policy guard.
5. Progressive module enable, Profile switching, lazy skill loading, MCP stdio list_changed.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_cold_start_and_token_budget():
    script = r"""
import json, sys, time
t0 = time.perf_counter()
import atta
t1 = time.perf_counter()
from atta.agent import tools, mcp
t2 = time.perf_counter()
loaded_atta = sorted(k for k in sys.modules if k == "atta" or k.startswith("atta."))
forbidden = [
    "atta.assembly", "atta.assembly_advanced", "atta.solve", "atta.sculpt",
    "atta.seeds", "atta.seed_hub", "atta.perception_micro", "atta.perception_xray",
    "atta.perception_radar", "atta.perception_pheromone", "atta.blender",
    "atta.brep", "atta.drawing", "atta.engine", "atta.ops_engineering",
    "atta.families.bio", "atta.families.grammar_ops", "atta.families.surface_sculpt_ops",
    "build123d", "ezdxf", "bpy",
]
leaked = [m for m in forbidden if m in sys.modules]
schemas = tools.tool_schemas()
schema_str = json.dumps(schemas, ensure_ascii=False)
print(json.dumps({
    "version": atta.VERSION,
    "codename": atta.CODENAME,
    "import_atta_ms": round((t1 - t0) * 1000.0, 2),
    "import_mcp_ms": round((t2 - t0) * 1000.0, 2),
    "loaded_atta_count": len(loaded_atta),
    "loaded_atta": loaded_atta,
    "leaked": leaked,
    "tool_names": [t["name"] for t in schemas],
    "schema_chars": len(schema_str),
}))
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO)
    env["ATTA_BLENDER"] = str(REPO / "__nonexistent_blender__")
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True, text=True, env=env, check=True,
    )
    info = json.loads(proc.stdout.strip())
    assert info["version"] == "1.3.5alpha0"
    assert info["codename"] == "gauss-core"
    assert info["leaked"] == [], f"Leaked heavy modules: {info['leaked']}"
    assert info["tool_names"] == ["atta_model", "atta_inspect", "atta_deliver", "atta_module"]
    assert info["schema_chars"] < 4200, f"Schema too large: {info['schema_chars']} chars"
    return info


def test_blender_free_hard_surface_and_organic_workflows(out_dir: Path | None = None):
    os.environ["ATTA_BLENDER"] = str(REPO / "__nonexistent_blender__")
    work = out_dir or Path(tempfile.mkdtemp(prefix="atta_v135_e2e_"))
    os.environ["ATTA_HOME"] = str(work / ".atta")

    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from atta.agent import tools
    from atta.core.registry import REGISTRY
    import trimesh

    REGISTRY.reset()
    results = {}

    # 1. Hard-surface industrial B-Rep fillet (zero generic mesh bevel!)
    bracket_spec = {
        "schema": "atta.spec/v3",
        "name": "flanged-bracket",
        "model": {
            "kind": "graph",
            "output": "filleted",
            "features": [
                {"id": "plate", "op": "box", "args": {"size": [80, 50, 10], "center": [0, 0, 5]}},
                {"id": "boss", "op": "cylinder", "args": {"radius": 14, "height": 22, "center": [0, 0, 11]}},
                {"id": "body", "op": "union", "inputs": ["plate", "boss"]},
                {"id": "bore", "op": "cylinder", "args": {"radius": 7, "height": 30, "center": [0, 0, 11]}},
                {"id": "drilled", "op": "difference", "inputs": ["body", "bore"]},
                {"id": "filleted", "op": "fillet", "inputs": ["drilled"], "args": {"radius": 1.6, "edges": "all"}},
            ],
        },
        "material": "aluminum",
    }
    r_mod = tools.call_tool("atta_model", {"spec": bracket_spec})
    assert r_mod["ok"], r_mod
    mid1 = r_mod["data"]["model_id"]
    assert r_mod["data"]["facts"]["closed"] is True

    r_insp = tools.call_tool("atta_inspect", {
        "model_id": mid1, "verify": True, "level": "standard", "wall": True,
        "preview": True, "preview_modes": ["quad", "zebra", "curvature"], "res": 512,
        "outdir": str(work / "bracket_preview"),
    })
    assert r_insp["ok"], r_insp
    assert r_insp["data"]["verify"]["verdict"] == "pass", r_insp["data"]["verify"]
    prev_imgs = r_insp["data"]["preview"]["images"]
    assert len(prev_imgs) == 3
    for im in prev_imgs:
        assert Path(im["path"]).exists() and Path(im["path"]).stat().st_size > 1000

    r_del = tools.call_tool("atta_deliver", {
        "model_id": mid1,
        "formats": ["glb", "3mf", "stl", "obj", "step", "dxf", "svg_drawing"],
        "outdir": str(work / "bracket_deliver"),
    })
    assert r_del["ok"], r_del
    assert r_del["data"]["status"] == "ok", r_del["data"]
    assert "atta.blender" not in sys.modules
    files_by_fmt = {row["format"]: row for row in r_del["data"]["files"]}
    for fmt in ("glb", "3mf", "stl", "obj", "step", "dxf", "svg_drawing"):
        fmeta = files_by_fmt[fmt]
        assert Path(fmeta["path"]).exists() and fmeta["bytes"] > 100
    for fmt in ("glb", "3mf", "stl", "obj"):
        reloaded = trimesh.load(files_by_fmt[fmt]["path"])
        assert reloaded is not None
    results["hard_surface"] = {
        "model_id": mid1,
        "volume_mm3": r_mod["data"]["facts"]["volume_mm3"],
        "verdict": r_insp["data"]["verify"]["verdict"],
        "preview_ms": r_insp["data"]["preview"]["ms"],
        "preview_paths": {im["mode"]: im["path"] for im in prev_imgs},
        "deliver_files": {k: v["bytes"] for k, v in files_by_fmt.items()},
    }

    # 2. Organic SDF smooth transition (no mesh bevel needed!)
    organic_spec = {
        "schema": "atta.spec/v3",
        "name": "organic-pod",
        "model": {
            "kind": "graph",
            "output": "pod",
            "features": [
                {
                    "id": "pod",
                    "op": "sdf_blend",
                    "args": {
                        "size": [64, 46, 46],
                        "resolution": 36,
                        "blend_mm": 7.0,
                        "primitives": [
                            {"kind": "sphere", "radius_mm": 16, "center_mm": [-12, 0, 0]},
                            {"kind": "sphere", "radius_mm": 13, "center_mm": [13, 0, 4]},
                            {"kind": "capsule", "a_mm": [-12, 0, 0], "b_mm": [13, 0, 4], "radius_mm": 8.5},
                        ],
                    },
                }
            ],
        },
        "material": "ceramic",
    }
    r_org = tools.call_tool("atta_model", {"spec": organic_spec})
    assert r_org["ok"], r_org
    mid2 = r_org["data"]["model_id"]
    assert r_org["data"]["facts"]["closed"] is True

    r_org_insp = tools.call_tool("atta_inspect", {
        "model_id": mid2, "verify": True, "level": "basic",
        "preview": True, "preview_modes": ["quad", "zebra", "curvature"], "res": 512,
        "outdir": str(work / "organic_preview"),
    })
    assert r_org_insp["ok"], r_org_insp
    assert r_org_insp["data"]["verify"]["verdict"] in ("pass", "degraded")

    r_org_del = tools.call_tool("atta_deliver", {
        "model_id": mid2, "formats": ["glb", "3mf", "stl"],
        "allow_degraded": True,
        "outdir": str(work / "organic_deliver"),
    })
    assert r_org_del["ok"], r_org_del
    assert r_org_del["data"]["status"] == "ok", r_org_del["data"]
    org_files = {row["format"]: row for row in r_org_del["data"]["files"]}
    results["organic_sdf"] = {
        "model_id": mid2,
        "volume_mm3": r_org["data"]["facts"]["volume_mm3"],
        "verdict": r_org_insp["data"]["verify"]["verdict"],
        "preview_ms": r_org_insp["data"]["preview"]["ms"],
        "preview_paths": {im["mode"]: im["path"] for im in r_org_insp["data"]["preview"]["images"]},
        "deliver_files": {k: v["bytes"] for k, v in org_files.items()},
    }

    # 3. Bevel policy check (rejects generic triangle-mesh bevel)
    r_bev = tools.call_tool("atta_model", {
        "spec": {
            "schema": "atta.spec/v3", "name": "mesh-bevel-guard",
            "model": {"kind": "graph", "features": [{"id": "b", "op": "box", "args": {"size": [20, 20, 10]}}]},
            "finish": {"bevel_mm": 0.8},
        }
    })
    assert r_bev["ok"]
    bp = r_bev["data"]["bevel_policy"]
    assert bp["has_mesh_bevel"] is True and bp["action"] == "skipped_in_core"
    results["bevel_policy"] = bp

    # 4. Progressive module enable, profiles & doctor without Blender
    r_doc = tools.call_tool("atta_module", {"action": "doctor"})
    assert r_doc["ok"] and r_doc["data"]["ok"] is True
    r_en = tools.call_tool("atta_module", {"action": "enable", "module": "sculpt"})
    assert r_en["ok"] and len(r_en["data"]["skill"]) > 500
    assert len(tools.tool_schemas()) == 5
    r_seed = tools.call_tool("atta_module", {"action": "call", "module": "seeds", "op": "stats"})
    assert r_seed["ok"] and r_seed["data"]["total"] == 52
    r_prof = tools.call_tool("atta_module", {"action": "profile", "profile": "mechanical"})
    assert r_prof["ok"] and set(r_prof["data"]["enabled_modules"]) >= {"assembly", "solver", "design"}
    results["doctor_without_blender"] = r_doc["data"]["ok"]
    results["seeds_total"] = r_seed["data"]["total"]

    # 5. Live MCP stdio tools/list_changed test
    mcp_reqs = "\n".join([
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}}),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
        json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "atta_module", "arguments": {"action": "enable", "module": "assembly"}}}),
        json.dumps({"jsonrpc": "2.0", "id": 4, "method": "tools/list"}),
    ]) + "\n"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO)
    proc = subprocess.run(
        [sys.executable, "-m", "atta.agent.mcp", "--profile", "core"],
        input=mcp_reqs, capture_output=True, text=True, env=env, check=True, timeout=30,
    )
    msgs = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    by_id = {m.get("id"): m for m in msgs if "id" in m}
    notifs = [m for m in msgs if "id" not in m]
    assert by_id[1]["result"]["capabilities"]["tools"]["listChanged"] is True
    assert len(by_id[2]["result"]["tools"]) == 4
    assert any(n.get("method") == "notifications/tools/list_changed" for n in notifs)
    assert len(by_id[4]["result"]["tools"]) == 5
    results["mcp_stdio"] = {
        "initial_tools": len(by_id[2]["result"]["tools"]),
        "list_changed_emitted": True,
        "after_enable_tools": len(by_id[4]["result"]["tools"]),
    }

    # 6. Docs & llms.txt presence
    for rel in ("llms.txt", "SKILL.md", "plugin/skills/atta/SKILL.md", "docs/V1.3.5_ARCHITECTURE.md"):
        assert (REPO / rel).exists() and (REPO / rel).stat().st_size > 500
    for mod in ("core", "assembly", "solver", "sculpt", "perception", "seeds", "design", "blender_studio"):
        assert (REPO / "atta" / "skills" / f"{mod}.md").exists()

    return results


if __name__ == "__main__":
    cold = test_cold_start_and_token_budget()
    out_dir = REPO / "_e2e_verify"
    out_dir.mkdir(parents=True, exist_ok=True)
    e2e = test_blender_free_hard_surface_and_organic_workflows(out_dir=out_dir)
    print(json.dumps({"cold_start": cold, "e2e": e2e}, indent=2, ensure_ascii=False))
