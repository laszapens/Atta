# Module `sculpt` -> `atta_sculpt`

QuadMesh / DeRose semi-sharp SubD, spline/NURBS freeform surfaces, Scheme 4 sparse narrow-band SDF sculpting with Hermite QEF Dual Contouring, 2.5D surface canvas, micro-scan instruments, and `QuadAsset` pipeline. Included in profiles: `sculpt`, `full`.

Use SDF blends for organic transitions. Never bevel a triangle mesh.

## Operations (`op`)
- `sculpt`: Scheme 4 local ROI sparse SDF sculpting. Params: `model_id`, `ops` (list of brushes), `voxel_size_mm`, `roi_bbox_mm`, `freeze_ports` (`[{id, origin, axis, radius, height, falloff}]`), `freeze_boxes`, `base_tag`, `post_smooth_iters` (`2`), `qef_lambda` (`0.05`), `sharp_angle_deg` (`35.0`), `commit` (`bool`), `optical` (`bool`).
  - Brushes: `smooth_union` / `smooth_subtract` / `smooth_intersect` (`target` primitive or `mesh_ref`, `blend`, `tag`), `curve_carve` / `curve_ridge` (`points`, `width`, `depth`, `profile`), `clay_blob` / `inflate` / `dent` (`center`, `radius`|`radii`, `strength`), `pinch_crease`, `local_smooth`, `procedural_micro` (`"fbm"|"ridged"|"worley"`), `relief_2d`.
- `canvas_export`: Flatten curved ROI into calibrated 2D mm guide PNG (`center_mm`, `radius_mm`, `freeze_ports`).
- `canvas_apply`: Project 2D `strokes` / `heightmap` / `vdm` back to 3D (`canvas_spec`, `depth_mm`, `canvas_mode="mesh"|"sdf"`).
- `micro_scan`: Scientific inspection (`channels`: `"stm"` contact DEM microscope, `"laser"` 3D curvature comb + G1/G2 `fairness_score`, `"optical"` 50ms MatCap/Zebra/curvature, or `"all"`).
- `quad_asset`: Build unified `QuadAsset` (`backend="auto"|"native"|"blender"`, `refine`, `freeze_ports`) with BVH semantic `weights` transfer and roundtrip Hausdorff/Chamfer/IoU + port-drift verify.

## WP8 OpenVDB-style SDF operations

Add these to `ops` inside `op="sculpt"` or a `sculpt_field` graph. They run on the native sparse grid, respect freeze masks and need no Blender.

- `reinitialize` restores signed distances near the interface (`iterations=6`, `cfl=0.45`, capped at 0.5).
- `morph_offset` expands (+) or erodes (−). **`distance` passes through in metres** even in the mm adapter. For +0.5 mm use `{"op":"morph_offset","distance":0.0005}`. Reinitializes by default.
- `morph_open` erodes then dilates to remove thin projections. `morph_close` dilates then erodes to fill gaps. Both take a nonnegative `radius` in model units (mm by default).
- `curvature_smooth` applies mean curvature flow (`iterations=4`, `dt=0.12`, capped at 0.2). Recheck wall thickness and genus.

## Call Examples
Use `atta_sculpt` directly when enabled, or call through the core.
```json
{"tool": "atta_module", "args": {"action": "call", "module": "sculpt", "op": "micro_scan", "args": {"model_id": "mdl_org1", "channels": "all"}}}
```
