# Module `design` -> `atta_design`

Design-for-Manufacturing (DFM) audit rules, form-readability critique, and proportion conjuring. `verify` proves a solid is geometrically valid; `design` proves it can be manufactured and reads well. Included in profiles: `mechanical`, `full`.

## Operations (`op`)
- `audit` (default): Run all or selected DFM + aesthetic rules on `model_id`.
  - **DFM Rules** (`rules`):
    - `printability`: Overhangs (`max_overhang_deg`, default `45.0`), thin walls (`min_wall_mm`, default `0.8`), bed contact.
    - `moldability`: Draft angles (`min_draft_deg`, default `1.0`), undercuts along pull axis.
    - `machinability`: Internal corner tool clearance (`tool_radius_mm`, default `3.0`), deep pocket aspect ratio.
    - `stability`: Center-of-mass projection over support polygon (`target_size_mm`).
  - **Form Critique**: `silhouette_readability` (`readability_threshold`, default `0.90`), `negative_space`, `form_hierarchy`, `proportion`, `symmetry_report`.
- `conjure`: Invent a coherent archetype-grounded Spec v3 parameter plan from a natural-language `label` (every dimension tagged `measured` / `archetype` / `invented`). Params: `label`, `seed`, `style`, `size_mm`, `scale`, `constraints`, `build` (`bool`), `quality`.

## Call Examples
Direct tool:
```json
{"tool": "atta_design", "args": {"op": "audit", "model_id": "mdl_part1", "rules": ["printability", "machinability"], "min_wall_mm": 1.2, "tool_radius_mm": 2.0}}
```
Via `atta_module`:
```json
{"tool": "atta_module", "args": {"action": "call", "module": "design", "op": "conjure", "args": {"label": "ergonomic_handle", "size_mm": [120, 35, 30], "build": true}}}
```
