# Core Skill (`core` profile — 4 Tools)

Zero-Blender universal 3D modeling hands & parametric CAD/SDF core (`1.4.0beta`, `forma-hands`). Public units: **mm + deg**, `+Z` up, base `z=0`. Blank-slate kernel (`recipes == []`).

## 1. `atta_model` — Build, Patch, Validate, Sketch
- `op`: `"build"` (default) | `"validate"` | `"preflight"` | `"sketch"`
- Params: `spec` (Spec v3 JSON; supports optional `intent`: `"manufacture"|"asset"|"scene"|"concept"`, `material_map`, `bake_ao`), `model_id` (for patching), `patches` (`params`/`features`/`constraints` patch dict), `name`, `material`, `finish` (`finish.bevel_mm` ignored on meshes; use B-Rep `fillet`/`chamfer`, Quad/SubD `quad_bevel`/`crease_edges`, or SDF `smooth_union`/`sdf_blend`/`sculpt_field`).
- Returns `model_id`, `bbox_mm`, `volume_mm3`, `topology` (`closed`, `genus`, `n_tris`).

## 2. `atta_inspect` — Measure, Verify, Diff, Preview
- Params: `model_id`, `verify` (`bool`), `level` (`"basic"|"standard"|"strict"`), `constraints`, `compare_to` (`model_id`), `wall` (`bool`), `curvature` (`bool`), `probe` (points/rays), `preview` (`bool`), `preview_modes` (`["quad","lit","zebra","curvature","normal","depth","matcap"]`), `views`, `res`.
- `verify` returns 3-state verdict (`"pass"|"degraded"|"fail"` + `receipt` with `intent` + actionable `issues`).
- `preview=true` runs `native_numpy` (zero Blender, zero GPU) in tens of ms (`lit` renders multi-material/vertex-color PBR shading).

## 3. `atta_deliver` — Gated Native Export
- Enforces `verify` gate (`fail` blocked; `degraded` requires `allow_degraded=true`).
- Params: `model_id`, `formats` (native: `"glb"`, `"3mf"`, `"stl"`, `"obj"`, `"dxf"`, `"svg_drawing"`, `"viewer_html"`, `"bundle"`; B-Rep: `"step"`; optional Blender: `"blend"`), `outdir`, `name`, `allow_degraded`, `studio_render` (`bool`).

## 4. `atta_module` — Progressive Loader
- `action`: `"list"|"profile"|"enable"|"disable"|"skill"|"call"|"doctor"`
- Params: `module`, `profile` (`"core"|"mechanical"|"sculpt"|"studio"|"full"`), `op`, `args`.

## Minimal Call Examples
```json
{"tool": "atta_model", "args": {"op": "build", "name": "block", "spec": {
  "schema": "atta.spec/v3",
  "model": {"kind": "graph", "units": "mm", "output": "b",
    "features": [{"id": "b", "op": "box", "args": {"size": [40, 30, 10]}}]}}}}
```
```json
{"tool": "atta_inspect", "args": {"model_id": "mdl_xxx", "verify": true, "preview": true, "preview_modes": ["quad", "zebra"]}}
```
```json
{"tool": "atta_deliver", "args": {"model_id": "mdl_xxx", "formats": ["glb", "3mf", "step"]}}
```
