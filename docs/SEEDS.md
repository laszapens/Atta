# ATTA-SEED v1 — Local Parametric Seed Hub

`ATTA-SEED v1` stores reusable parametric CAD designs as **pure declarative JSON programs** (zero executable Python, zero RCE risk), paired with objective **4-channel non-visual phenotype passports**.

> **v1.3.x Scope (current: `v1.3.2beta`)**: Runs 100% locally and offline. This repository ships with **52 verified seeds** in [`seeds/`](../seeds/) — including all **46 legacy v1.2.3beta recipes**, **4 reusable `macro` feature genes**, and **2 SE(3)-mated `assembly` seeds**. Cloud/remote seed federation is intentionally deferred for future releases.

---

## Dual-Segment DNA Format

```text
Inline (<= 2048 chars, fully self-contained offline):
  AS1:<phenotype_codon>@<16-hex-blake2s>~<zlib+base64url>[?param=val]

Reference (> 2048 chars, lazy-loaded from local CAS objects/):
  AS1:<phenotype_codon>@<16-hex-blake2s>[?param=val]
```

- **Phenotype Codon (auto-measured, never hand-forged)**:
  - `part`: `G{genus}.C{sym}.K{cavity}.L{max_layers}.S{x}x{y}x{z}.W{wall_mm}.T{tortuosity}.P{n_params}`
  - `assembly`: `A{n_parts}M{n_mates}.C{sym}.S{x}x{y}x{z}.P{n_params}`
  - `macro`: `MAC{0|1}.G{genus}.C{sym}.S{x}x{y}x{z}.P{n_params}`
- **Three First-Class Kinds**:
  - `part` — Spec v3 `kind="graph"` single parametric part
  - `assembly` — Spec v3 `kind="assembly"` SE(3)-constrained multi-part assembly
  - `macro` — Reusable local feature gene (`arity=0` generator or `arity=1` `$input` modifier)

---

## Storage Layout

```text
seeds/
├── manifest.json            # protocol version, count, index sha256
├── sources.json             # local source registry
├── index.tsv                # lightweight metadata + 12-D phenotype index (~200 B/row)
└── objects/
    └── <h[:2]>/<hash>.json  # immutable content-addressed seed object + quality_receipt
```

By default, Atta automatically mounts the repository's read-only `seeds/` hub alongside your writable workspace hub (`<ATTA_HOME>/seeds`), so you can search and sprout all 52 bundled seeds immediately while keeping your newly distilled local seeds isolated in your workspace.

---

## Quick Usage (MCP Tool `atta_seed` & Python)

### 1. Search (Bilingual BM25 + Phenotype Filter + Shape-by-Shape)
```python
from atta import engine

# Keyword search (returns compact Stage-1 cards to save LLM context)
engine.seed(op="search", query="gear", limit=5)

# Objective phenotype codon filtering
engine.seed(op="search", symmetry="Cinf", cavity="through_passage")

# Zero-text shape-by-shape nearest-neighbor search from an existing model_id
engine.seed(op="search", similar_to="mdl_abc1234567", kind="part", limit=5)
```

### 2. Sprout & Eject
```python
# Sprout directly into a built workspace model_id
engine.seed(op="sprout", seed="mechanical.flange", params={"n_bolts": 8}, build=True)

# Break open into editable Spec v3 JSON with `parent` lineage pointer
ejected = engine.seed(op="eject", seed="part.enclosure", params={"length": 120})
```

### 3. Compose Reusable `macro` Seeds Directly in Any Blank-Slate Graph
```json
{
  "schema": "atta.spec/v3",
  "model": {
    "kind": "graph",
    "macros": {
      "pcb_boss": {"$seed": "macro.mounting_boss"},
      "vent_slot": {"$seed": "macro.cable_slot_cut"}
    },
    "features": [
      {"id": "plate", "op": "rounded_box", "args": {"size": [80, 60, 12], "radius": 4, "center": [0, 0, 6]}},
      {"id": "slotted", "op": "macro", "inputs": ["plate"], "args": {"name": "vent_slot", "params": {"slot_l": 24, "slot_w": 7}}},
      {"id": "stud", "op": "macro", "args": {"name": "pcb_boss", "params": {"outer_r": 6, "height": 18, "hole_r": 2.4}}},
      {"id": "stud_pos", "op": "transform", "inputs": ["stud"], "args": {"translate": [25, 18, 11.5]}},
      {"id": "out", "op": "union", "inputs": ["slotted", "stud_pos"]}
    ]
  }
}
```

### 4. Distill & Gate Your Own Local Seeds
Every candidate seed must pass the unified 4-stage **`seed_gate`** before storage:
1. **Security & Declarative Purity**: Pure JSON schema, AST expression whitelist, known ops only, node/repeat/triangle limits.
2. **Parameter Reality (OAT Sensitivity)**: Every declared parameter has valid bounds and measurably changes geometry (rejects hardcoded zombie parameters).
3. **Robustness Fuzzing**: `nominal` + extreme bounds + 6 deterministic constrained Latin Hypercube (LHS) samples — all must build cleanly, remain watertight (`closed == True`), positive volume, topology-stable; assemblies must have zero floating parts and zero unexpected interference; 1-input macros are tested against a standard harness block.
4. **Objective Phenotype Re-computation**: 4-channel perception computes the real codon and 12-D shape vector and enforces minimum wall sanity (`>= 0.35 mm` unless `thin_feature=True`).

```python
engine.seed(
    op="distill",
    name="custom.motor_mount",
    spec=my_graph_spec,
    params_schema={...},
    domain="robotics",
    tags=["motor", "mount", "nema17"],
    summary="Parametric NEMA17 stepper motor mount",
)
```
