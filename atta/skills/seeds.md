# Module `seeds` -> `atta_seed`

Local decentralized `ATTA-SEED v1` parametric seed hub with **52 bundled local seeds** (46 part seeds, 4 reusable `macro` feature genes, 2 SE(3) `assembly` seeds). Pure declarative JSON (`AS1:<codon>@<hash>`), zero executable Python. Included in profile: `full` (or lazy-loaded via `atta_module`).

## Operations (`op`)
- `search`: Bilingual BM25 + phenotype filter + shape-by-shape search. Params: `query`, `kind` (`"part"|"assembly"|"macro"`), `domain`, `process`, `tags`, `genus`, `symmetry` (`"Cinf"`, etc.), `cavity`, `wall_min_mm`, `wall_max_mm`, `similar_to` (`model_id`), `limit`.
- `inspect`: Read seed DNA, `params_schema`, presets, and phenotype codon without building. Params: `seed`.
- `sprout`: Instantiate seed with `params` / `preset` directly into a built `model_id` (`build=true`, `quality="draft"|"standard"`).
- `eject`: Break seed open into editable Spec v3 JSON with `parent` lineage pointer (`seed`, `params`).
- `distill`: Package a `model_id` or `spec` / `macro` into your writable workspace seed hub (`<ATTA_HOME>/seeds`), enforcing the 4-stage `seed_gate`.
- `gate`: Dry-run 4-stage verification (declarative purity, OAT parameter sensitivity, LHS robustness fuzzing, phenotype wall sanity `>= 0.35 mm` unless `thin_feature=true`).
- `stats`: Return hub counts, index integrity, and source registry (`hub_root`).

## Macro Composition in Spec v3
Declare `"macros": {"boss": {"$seed": "macro.mounting_boss"}}` and invoke `{"op": "macro", "args": {"name": "boss", "params": {...}}}` inside any `kind: "graph"`.

## Call Examples
Direct tool:
```json
{"tool": "atta_seed", "args": {"op": "sprout", "seed": "mechanical.flange", "params": {"n_bolts": 8}, "build": true}}
```
Via `atta_module`:
```json
{"tool": "atta_module", "args": {"action": "call", "module": "seeds", "op": "search", "args": {"query": "bracket", "kind": "part", "limit": 5}}}
```
