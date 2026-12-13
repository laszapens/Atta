---
name: atta
description: Atta 1.4.0beta (forma-hands) for universal 3D modeling (intent-graded Quad/SubD, Form-to-SDF, spatial layout, multi-material) and Spec v3 CAD/assemblies. Use four core tools to build, inspect, export and discover optional modules without starting Blender.
---

# Atta 1.4.0beta (`forma-hands`)

Use millimetres and degrees by default, with +Z up. The blank-slate kernel has no built-in recipes. Start from a `graph` or `assembly`, or inspect a local seed. Use the model ID from the latest accepted revision.

## Build and check a part

1. `atta_model` takes a Spec v3 object in `spec`. Use `op="validate"` or `"preflight"` to review errors before the default `"build"`. Pass `model_id` and `patches` to rebuild an existing design. `op="patch"` returns the edited spec.
2. `atta_inspect` measures geometry. Check `facts.bbox_mm.size`, `closed`, `n_components`, `genus` and `verify.verdict`. Request `wall=true` and `level="strict"` for wall constraints. `preview=true` and `preview_modes=["quad","zebra"]` return native PNGs for visual review.
3. `atta_deliver` repeats standard verification. A failure blocks delivery. Explicit `allow_degraded=true` permits a degraded result only when the user accepts the warning. Report `model_id`, verdict, dimensions, `status`, `files` and `manifest_path`. Keep strict receipts separately.
4. `atta_module` lists capabilities, loads skills, calls modules and runs diagnostics. Start with `action="doctor"` for environment issues.

Pass this Spec v3 object as `atta_model.spec` to make a plate with a through hole. Expect one closed component of genus 1.

```json
{
  "schema": "atta.spec/v3",
  "name": "mount_plate",
  "model": {
    "kind": "graph",
    "params": {"r": 4},
    "features": [
      {"id":"plate","op":"box","args":{"size":[60,40,8],"center":[0,0,4]}},
      {"id":"hole","op":"cylinder","args":{"radius":{"$param":"r"},"height":12,"center":[0,0,4]}},
      {"id":"part","op":"difference","inputs":["plate","hole"]}
    ],
    "output": "part"
  }
}
```

Never bevel a triangle mesh. Use B-Rep `fillet` or `chamfer` with an edge selector on supported CAD graphs. Use SDF `sdf_blend` or `smooth_union` inside `sculpt_field` for organic surfaces. Native `glb`, `3mf`, `stl` and `obj` need no Blender. Check dependencies for `step`, `dxf` and `svg_drawing`. Only request `blend` or `studio_render` with Blender available.

## Optional modules

DSH registers four tools. Each invocation starts a fresh CLI process. Use `atta_module(action="list")`, then `action="skill"` with a module name. Pass module-specific parameters inside `args` for `action="call"`. For example, send the following to `atta_module`.

```json
{"action":"call","module":"seeds","op":"search","args":{"kind":"part","limit":3}}
```

Use a returned hash as `args.seed` with `op="inspect"`, then `"sprout"`. The enabled MCP alias is `atta_seed`. The other modules are `assembly`, `solver`, `sculpt`, `perception`, `design` and `blender_studio`. Persistent MCP sessions can enable direct tools or switch profiles. In DSH, keep using `atta_module`.
