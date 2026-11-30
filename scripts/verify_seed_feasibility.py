# -*- coding: utf-8 -*-
"""Feasibility & end-to-end showcase against the workspace ATTA-SEED v1 hub."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import atta  # noqa: E402
from atta import assembly, features, perception, seed_hub, seeds  # noqa: E402


def main() -> int:
    hub_dir = seed_hub.seed_home()
    st = seed_hub.stats(root=hub_dir)
    print(f"=== 1. Workspace Seed Hub Overview ({hub_dir}) ===")
    print(json.dumps(st, ensure_ascii=False, indent=2))

    # Measure compression statistics across all stored CAS objects
    objs = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted((hub_dir / "objects").rglob("*.json"))
    ]
    raw_lens = [len(seeds.canonical_json(o["template"]).encode("utf-8")) for o in objs]
    uri_lens = [len(o["seed_uri"]) for o in objs]
    inline_cnt = sum(1 for o in objs if "~" in o["seed_uri"])
    idx_bytes = (hub_dir / "index.tsv").stat().st_size
    print(
        f"Objects: {len(objs)} (inline={inline_cnt}, ref={len(objs)-inline_cnt}) | "
        f"Avg raw JSON={sum(raw_lens)/len(raw_lens):.0f}B -> Avg AS1 URI={sum(uri_lens)/len(uri_lens):.0f} chars "
        f"(min={min(uri_lens)}, max={max(uri_lens)}) | index.tsv={idx_bytes/1024:.1f} KB"
    )

    print("\n=== 2. Bilingual Hybrid Search (Stage-1 Compact Cards) ===")
    for q in ("外壳", "渐开线齿轮", "法兰", "盲文", "honeycomb", "散热"):
        res = seed_hub.search(q, limit=3, root=hub_dir)
        hits = [(c["name"], c["kind"], c["codon"], c["score"]) for c in res["cards"]]
        print(f"  query={q!r:12s} ({res['ms']}ms) -> {hits}")

    print("\n=== 3. Objective Phenotype Codon Filtering ===")
    cinf = seed_hub.search(symmetry="Cinf", limit=10, root=hub_dir)
    print(f"  symmetry=Cinf ({cinf['matched']} matched): {[c['name'] for c in cinf['cards']]}")
    open_cav = seed_hub.search(cavity="open_cavity", limit=10, root=hub_dir)
    print(f"  cavity=open_cavity ({open_cav['matched']} matched): {[c['name'] for c in open_cav['cards']]}")
    macros = seed_hub.search(kind="macro", limit=10, root=hub_dir)
    print(f"  kind=macro ({macros['matched']} matched): {[c['name'] for c in macros['cards']]}")
    asms = seed_hub.search(kind="assembly", limit=10, root=hub_dir)
    print(f"  kind=assembly ({asms['matched']} matched): {[c['name'] for c in asms['cards']]}")

    print("\n=== 4. Shape-by-Shape Search (Zero Text, Pure 12-D Phenotype Vector) ===")
    probe_tube = features.evaluate([
        {"id": "c", "op": "cylinder", "args": {"radius": 24, "height": 65, "segments": 36}},
        {"id": "h", "op": "hole", "inputs": ["c"], "args": {"radius": 16, "center": [0, 0, 0], "through": True}},
    ])
    sim = seed_hub.search(similar_to=probe_tube, kind="part", limit=5, root=hub_dir)
    print("  Query shape: hollow cylinder R24/r16 H65 -> Top-5 nearest species:")
    for c in sim["cards"]:
        print(f"    dist={c['shape_distance']:.4f}  {c['name']:26s}  {c['codon']}")

    print("\n=== 5. Offline Self-Contained DNA Sprout (Zero Hub Access) ===")
    mug_obj = seed_hub.get_object("product.mug", root=hub_dir)
    # Paste pure AS1 URI with custom query overrides (?outer_r=48&height=110) — no hub needed!
    instance_uri = mug_obj["seed_uri"] + "?outer_r=48&height=110"
    sp_mug = seeds.sprout(instance_uri)
    mug_mesh = features.evaluate(
        sp_mug["spec"]["model"]["features"],
        params=sp_mug["spec"]["model"]["params"],
    )
    mug_topo = mug_mesh.topology()
    mug_bb = [round(x * 1000.0, 1) for x in mug_mesh.bbox()["size"]]
    print(f"  Offline sprout {instance_uri[:58]}... -> closed={mug_topo['closed']}, genus={mug_topo['genus']}, bbox={mug_bb}mm")
    assert mug_topo["closed"] and abs(mug_bb[2] - 110.0) < 0.2

    print("\n=== 6. Eject + Compose Macro Genes ($seed) -> Evolved Enclosure ===")
    ej = seeds.eject("part.enclosure", params={"length": 110.0, "width": 76.0, "height": 34.0})
    evolved_spec = ej["spec"]
    evolved_spec["model"]["macros"] = {
        "m_boss": {"$seed": "macro.mounting_boss"},
        "m_fins": {"$seed": "macro.heatsink_fins"},
        "m_slot": {"$seed": "macro.cable_slot_cut"},
    }
    evolved_spec["model"]["features"].extend([
        {"id": "bosses", "op": "macro", "args": {
            "name": "m_boss", "params": {"outer_r": 5.5, "height": 22.0, "hole_r": 2.2, "gussets": 3, "gusset_l": 4.0, "gusset_t": 1.8},
        }},
        {"id": "b1", "op": "transform", "inputs": ["bosses"], "args": {"translate": [-38, -24, 3.0]}},
        {"id": "b2", "op": "transform", "inputs": ["bosses"], "args": {"translate": [38, -24, 3.0]}},
        {"id": "b3", "op": "transform", "inputs": ["bosses"], "args": {"translate": [-38, 24, 3.0]}},
        {"id": "b4", "op": "transform", "inputs": ["bosses"], "args": {"translate": [38, 24, 3.0]}},
        {"id": "fins_raw", "op": "macro", "args": {
            "name": "m_fins", "params": {"length": 84.0, "width": 54.0, "base_t": 3.0, "fin_h": 10.0, "fin_t": 2.0, "n_fins": 6},
        }},
        {"id": "fins_bot", "op": "transform", "inputs": ["fins_raw"], "args": {"rotate_deg": [180, 0, 0], "translate": [0, 0, 2.5]}},
        {"id": "with_mods", "op": "union", "inputs": ["out", "b1", "b2", "b3", "b4", "fins_bot"]},
        {"id": "evolved_out", "op": "macro", "inputs": ["with_mods"], "args": {
            "name": "m_slot", "params": {"slot_l": 20.0, "slot_w": 6.0, "cx": 0.0, "cy": 0.0, "angle_deg": 0.0},
        }},
    ])
    evolved_spec["model"]["output"] = "evolved_out"
    t0 = time.perf_counter()
    ev_mesh = features.evaluate(
        evolved_spec["model"]["features"],
        params=evolved_spec["model"]["params"],
        macros=evolved_spec["model"]["macros"],
        output="evolved_out",
    )
    ev_topo = ev_mesh.topology()
    ev_phen = seeds.extract_phenotype(ev_mesh, n_params=len(evolved_spec["model"]["params"]))
    print(
        f"  Evolved from parent={ej['parent']} + 3 $seed macros in {(time.perf_counter()-t0)*1000:.1f}ms -> "
        f"closed={ev_topo['closed']}, tris={ev_topo['n_tris']}, codon={ev_phen['codon']}"
    )
    assert ev_topo["closed"]

    print("\n=== 7. Sprout SE(3) Assembly Seed & Verify Residual / Mass ===")
    asm_sp = seeds.sprout("asm.flange_bolt_pair", params={"outer_r": 50.0, "bore_r": 20.0})
    built_asm = assembly.build(asm_sp["spec"])
    print(
        f"  asm.flange_bolt_pair -> status={built_asm['status']}, "
        f"residual={built_asm['assembly']['worst_residual_mm']:.4f}mm, "
        f"collision={built_asm['assembly']['collision']['has_collision']}, "
        f"mass={built_asm['mass_properties']['total_mass_g']:.1f}g"
    )
    assert built_asm["assembly"]["worst_residual_mm"] < 0.01
    assert built_asm["assembly"]["collision"]["has_collision"] is False

    print("\nALL FEASIBILITY CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
