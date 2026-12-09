# Module `blender_studio` -> `atta_studio`

Optional external Blender studio plugin (`bpy` / headless Blender). **Never required** for core CAD, mesh export (`.glb`, `.3mf`, `.stl`, `.obj`), `.step`, or `native_numpy` previews. Included in profiles: `studio`, `full`.

## Operations (`op`)
- `render`: Cinema-grade headless EEVEE or Cycles multi-view PNG renders with PBR materials, studio lighting, and turntable support. Params: `model_id`, `engine` (`"EEVEE"|"CYCLES"`), `views`, `res`, `samples`, `material`, `outdir`.
- `export_blend`: Export scene/model to native `.blend` with materials, collections, and preserved semantic Vertex Groups (`atta_freeze_ports`, material tags). Params: `model_id`, `outdir`, `name`.
- `refine_quad`: Headless Blender retopology & quad-asset finishing: OpenVDB Voxel Remesh (`voxel_size_mm`), Corrective Smooth (`smooth_iters`), OpenSubdiv Subsurf (`subsurf_levels`), sharp-preserving QuadriFlow Remesh (`quadriflow`, `target_faces`, `preserve_sharp`), UV unwrap (`uv_mode="smart"|"angle"|"box"`), `freeze_ports` BVH snap, and barycentric semantic Vertex Group transfer.
- `status`: Probe installed Blender executable/version and worker health (`doctor`).

## Call Examples
Direct tool (when `blender_studio` enabled):
```json
{"tool": "atta_studio", "args": {"op": "render", "model_id": "mdl_part1", "engine": "CYCLES", "views": ["iso", "front"], "res": 1024, "samples": 64}}
```
Via `atta_module` (lazy call from `core`):
```json
{"tool": "atta_module", "args": {"action": "call", "module": "blender_studio", "op": "refine_quad", "args": {"model_id": "mdl_org1", "voxel_size_mm": 0.3, "quadriflow": true, "target_faces": 3000, "preserve_sharp": true}}}
```
