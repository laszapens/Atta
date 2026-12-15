---
name: atta
description: Atta 1.4.0beta (forma-hands) zero-Blender LLM 3D modeling hands & CAD/SDF kernel. Build Spec v3 with intent (manufacture|asset|scene|concept), Quad/SubD, Form-to-SDF, spatial layout, inspect with native_numpy PNGs (incl. lit), deliver .glb/.3mf/.stl/.obj/.step/.dxf/.svg_drawing/viewer_html/bundle, and lazy-load 7 modules via atta_module.
---

# Atta 1.4.0beta (`forma-hands`)

Units: **mm + deg**, `+Z` up, `z=0` base. Blank-slate (`recipes == []`): write `kind: "graph"` or `"assembly"` Spec v3 with `intent: "manufacture" | "asset" | "scene" | "concept"`. Zero Blender needed for modeling, `native_numpy` previews, or `.glb`/`.3mf`/`.stl`/`.obj`/`.dxf`/`.svg_drawing`/`.step`/`viewer_html`/`bundle` export.

## 4 Core Tools (`core` profile)
1. **`atta_model`**: `op="build"|"validate"|"preflight"|"sketch"`, `spec` (supports `intent`, `material_map`, `bake_ao`), `model_id`, `patches`, `name`, `material`, `finish` -> `model_id` + measured facts.
2. **`atta_inspect`**: `model_id`, `verify=true` (`pass`/`degraded`/`fail`), `compare_to`, `preview=true`, `preview_modes=["quad","lit","zebra","curvature","normal","depth","matcap"]` (`native_numpy` PNGs).
3. **`atta_deliver`**: Enforces `verify`; native `formats=["glb","3mf","stl","obj","step","dxf","svg_drawing","viewer_html","bundle"]` (`.blend`/`studio_render=true` -> `blender_studio`).
4. **`atta_module`**: `action="list"|"profile"|"enable"|"disable"|"skill"|"call"|"doctor"`, `module`, `profile`, `op`, `args`.

## Bevel / Edge Finishing Rule (No Generic Triangle-Mesh Bevel)
- **Never** use generic triangle-mesh beveling (`finish.bevel_mm` ignored on meshes).
- **Hard-surface CAD**: B-Rep `op: "fillet"` / `"chamfer"` (`tags`/`common_edge_of`/`on_face`).
- **Quad/SubD Authoring**: `quad_box`/`quad_cylinder`/`quad_grid` + `quad_edit` (`quad_bevel`, `crease_edges`, `extrude_face`, `inset_face`, `loop_cut`, `bridge_loops`, `mirror_weld`).
- **Organic**: `skeleton`/`silhouette` (`backend="sparse_dc"`) + SDF blends (`sdf_blend`, `smooth_union`, `sculpt_field` with `reuse_sdf`/`mirror_x`/`paint_tag`).

## Minimal Spec v3 Example
```json
{
  "schema": "atta.spec/v3", "name": "bracket", "material": "aluminum",
  "model": {
    "kind": "graph", "units": "mm", "output": "out", "params": {"r": 2.0},
    "features": [
      {"id": "base", "op": "box", "args": {"size": [60, 40, 10], "center": [0, 0, 5]}},
      {"id": "boss", "op": "cylinder", "args": {"radius": 10, "height": 18, "center": [0, 0, 9]}},
      {"id": "u", "op": "union", "inputs": ["base", "boss"]},
      {"id": "out", "op": "fillet", "inputs": ["u"], "args": {"radius": {"$param": "r"}, "edges": {"common_edge_of": ["base", "boss"]}}}
    ]
  }
}
```

## Profiles & Lazy Modules
`--profile` / `ATTA_PROFILE` / `atta_module(action="profile")`:
`core` (4 tools) | `mechanical` (`assembly`, `solver`, `design`) | `sculpt` (`sculpt`, `perception`) | `studio` (`blender_studio`) | `full` (all 7 incl. `seeds`).
Read before use: `atta_module(action="skill", module="<name>")` -> `atta/skills/<name>.md`.
