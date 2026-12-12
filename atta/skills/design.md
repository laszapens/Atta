# Module `design` -> `atta_design`

The `mechanical` and `full` profiles include `atta_design`. Use `verify` for geometric validity and `design` to screen a mesh for manufacturing and form issues.

## Operations (`op`)

`audit` runs all ten rules on `model_id` by default. Pass a list of rule IDs in `rules` to select a subset. Results are advisory. A null `ok` means the rule does not apply or has insufficient geometry.

- `printability` checks sampled walls (`min_wall_mm` defaults to `0.8`), overhangs above the bed (`max_overhang_deg` defaults to `45`) and unsupported islands.
- `moldability` checks draft (`min_draft_deg` defaults to `1`) and casts rays from face centers toward each half of the mold. Set `pull_axis` to a nonzero vector, default `[0, 0, 1]`.
- `machinability` counts sharp internal edges and checks spindle visibility. `axes_mode` defaults to `3axis` for top-down access. `3+2` and `6axis` test the six principal directions. `tool_radius_mm` defaults to `3` for fillet advice. The rays do not model cutter volume.
- `stability` compares the projected center of mass with the bottom support polygon.
- `structural` samples 24 sections along the longest bounding-box axis. Review the weakest position, area and inertia ratios, sharp internal edges and slenderness. `slenderness_limit` defaults to `15`. This check does not simulate loads or material strength.

Form rules include `readability` (`readability_threshold` defaults to `0.90`), `negative_space`, `form_hierarchy`, `proportion` and `symmetry`.

`conjure` plans an archetype from a natural-language `label` and records the source of each dimension. Options include `seed`, `style`, `size_mm`, `scale`, `constraints`, `build` and `quality`.

## Call Examples
Audit a part with the design tool.
```json
{"tool": "atta_design", "args": {"op": "audit", "model_id": "mdl_part1", "rules": ["printability", "machinability", "structural"], "min_wall_mm": 1.2, "axes_mode": "3+2", "slenderness_limit": 12}}
```
Plan an archetype through `atta_module`.
```json
{"tool": "atta_module", "args": {"action": "call", "module": "design", "op": "conjure", "args": {"label": "ergonomic_handle", "size_mm": [120, 35, 30], "build": true}}}
```
