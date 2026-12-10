# Module `sculpt` -> `atta_sculpt`

QuadMesh / DeRose semi-sharp SubD, spline/NURBS freeform surfaces, Scheme 4 sparse narrow-band SDF sculpting with Hermite QEF Dual Contouring, 2.5D surface canvas, micro-scan instruments, and `QuadAsset` pipeline. Included in profiles: `sculpt`, `full`.

## Organic Fillet / Blend Rule
Use SDF smooth transitions (`smooth_union`, `sdf_blend`, `sculpt_field`) — **never** triangle-mesh beveling.

## Operations (`op`)
- `sculpt`: Scheme 4 local ROI sparse SDF sculpting. Params: `model_id`, `ops` (list of brushes), `voxel_size_mm`, `roi_bbox_mm`, `freeze_ports` (`[{id, origin, axis, radius, height, falloff}]`), `freeze_boxes`, `base_tag`, `post_smooth_iters` (`2`), `qef_lambda` (`0.05`), `sharp_angle_deg` (`35.0`), `commit` (`bool`), `optical` (`bool`).
  - Brushes: `smooth_union` / `smooth_subtract` / `smooth_intersect` (`target` primitive or `mesh_ref`, `blend`, `tag`), `curve_carve` / `curve_ridge` (`points`, `width`, `depth`, `profile`), `clay_blob` / `inflate` / `dent` (`center`, `radius`|`radii`, `strength`), `pinch_crease`, `local_smooth`, `procedural_micro` (`"fbm"|"ridged"|"worley"`), `relief_2d`.
- `canvas_export`: Flatten curved ROI into calibrated 2D mm guide PNG (`center_mm`, `radius_mm`, `freeze_ports`).
- `canvas_apply`: Project 2D `strokes` / `heightmap` / `vdm` back to 3D (`canvas_spec`, `depth_mm`, `canvas_mode="mesh"|"sdf"`).
- `micro_scan`: Scientific inspection (`channels`: `"stm"` contact DEM microscope, `"laser"` 3D curvature comb + G1/G2 `fairness_score`, `"optical"` 50ms MatCap/Zebra/curvature, or `"all"`).
- `quad_asset`: Build unified `QuadAsset` (`backend="auto"|"native"|"blender"`, `refine`, `freeze_ports`) with BVH semantic `weights` transfer and roundtrip Hausdorff/Chamfer/IoU + port-drift verify.

## Call Examples
Direct tool:
```json
{"tool": "atta_sculpt", "args": {"op": "sculpt", "model_id": "mdl_org1", "voxel_size_mm": 0.5, "base_tag": "body", "commit": true, "ops": [{"op": "smooth_union", "blend": 2.5, "tag": "horn", "target": {"primitive": "cone", "center": [0, 0, 22], "r_bottom": 4, "r_top": 0.8, "height": 12}}]}}
```
Via `atta_module`:
```json
{"tool": "atta_module", "args": {"action": "call", "module": "sculpt", "op": "micro_scan", "args": {"model_id": "mdl_org1", "channels": "all"}}}
```
