# Geometry and basid in Atta v1.4.0beta (`forma-hands`)

Atta builds geometry, checks dimensions and exports files. **basid** is a separate
package and MCP server for texture sets, planned cameras, measured framing,
rendering and textured GLB delivery. Atta can complete its core workflow
without basid or Blender.

## File handoff

1. Build a Spec v3 graph or assembly with `atta_model`. Inspect its `model_id`
   with `atta_inspect(verify=true)` and keep the geometry receipt. Use
   `preview=true` for optional native diagnostic PNGs.
2. Run `atta_deliver(model_id=..., formats=["glb"])`. Check `status`, then use
   the GLB path from `files[]`. Keep the source manifest with the original GLB.
3. Plan cameras, shoot and texture the exported file with basid. Save its output
   separately. Framing and texture receipts cover visual quality. The geometry
   verdict remains in `atta_inspect`.
4. For Atta's optional Blender renderer, use
   `atta_module(action="call", module="blender_studio", op="render", args=...)`.
   This module is independent of the basid bridge.

## Optional Python bridge

Install basid in the interpreter used for look development, for example with
`python -m pip install -e /path/to/basid`. Substitute an exported file and a
texture identifier from the basid library.

```python
from atta import look

if look.available():
    look.doctor()
    look.plan(mesh="model.glb", kit="product_hero")
    look.shoot("model.glb", texture="tex_ab12cd34", kit="product_hero")
    look.deliver("model.glb", "tex_ab12cd34", out="out/textured.glb")
```

`atta.look` imports basid on demand. A missing installation raises
`AttaError` with code `look_unavailable` on calls that require it. An
incompatible API reports `look_incompatible`. Follow the returned `fix`
and keep the geometry receipt with the source revision.
