---
name: atta
description: Atta 1.3.5alpha0 (gauss-core) zero-Blender CAD & SDF sculpting kernel. Build Spec v3, inspect/verify with native_numpy PNGs, deliver .glb/.3mf/.stl/.obj/.step/.dxf/.svg_drawing, and lazy-load 7 modules via atta_module.
---

# Atta 1.3.5alpha0 (`gauss-core`)

Units: **mm + deg**, `+Z` up, `z=0` base. Blank-slate (`recipes == []`): write `kind: "graph"` or `"assembly"` Spec v3. Zero Blender needed for modeling, `native_numpy` previews, or `.glb`/`.3mf`/`.stl`/`.obj`/`.dxf`/`.svg_drawing`/`.step` export.

## 4 Core Tools (`core` profile)
1. **`atta_model`**: `op="build"|"validate"|"preflight"|"sketch"`, `spec`, `model_id`, `patches`, `name`, `material`, `finish` -> `model_id` + measured facts.
2. **`atta_inspect`**: `model_id`, `verify=true` (`pass`/`degraded`/`fail`), `compare_to`, `preview=true`, `preview_modes=["quad","zebra","curvature","normal","depth","matcap"]` (`native_numpy` PNGs).
3. **`atta_deliver`**: Enforces `verify`; native `formats=["glb","3mf","stl","obj","step","dxf","svg_drawing"]` (`.blend`/`studio_render=true` -> `blender_studio`).
4. **`atta_module`**: `action="list"|"profile"|"enable"|"disable"|"skill"|"call"|"doctor"`, `module`, `profile`, `op`, `args`.

## Bevel / Fillet Rule (No Mesh Bevel)
- **Never** use triangle-mesh beveling (`finish.bevel_mm` ignored on meshes).
- **Hard-surface**: B-Rep `op: "fillet"` / `"chamfer"` (`tags`/`common_edge_of`/`on_face`).
- **Organic**: SDF blends (`sdf_blend`, `smooth_union`, `sculpt_field`).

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
