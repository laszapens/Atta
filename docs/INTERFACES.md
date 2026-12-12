# Internal interfaces

This file is the contract between parallel workstreams. Do not change a
signature without updating this file and every caller.

## Mesh & QuadMesh (Ruler / Authoring Separation)

`atta.mesh.Mesh(verts: (n,3) float64 metres, faces: (m,3) int64, meta: dict)`

Helpers: `bbox`, `volume`, `area`, `centroid`, `topology`, `is_watertight`, `canonical_hash`,
`weld`, `concat`, `transform`, `oriented`.

Topology keys: `n_vertices, n_tris, n_edges, boundary_edges,
non_manifold_edges, inconsistent_winding_edges, euler, n_components, genus,
closed, degenerate_faces, empty`.

`atta.quadmesh.QuadMesh(verts, faces, creases={}, vertex_creases={}, weights={}, uvs=None, uv_faces=None, face_tags=None, meta={})`

Carries true quads/n-gons, DeRose-Kass-Truong (1998) semi-sharp edge/vertex creases, named vertex weight maps (`atta_freeze_ports`, semantic tags), corner UVs, and `face_tags`. `subdiv.catmull_clark_quad(qmesh, levels=2, *, crease_angle_deg=None, crease_weight=10.0) -> QuadMesh`.

## Geometry (metres in, metres out)

`primitives.py`

```python
box(size, center=(0,0,0), align="center") -> Mesh
cylinder(radius, height, center=(0,0,0), axis="z", segments=64, caps=True) -> Mesh
sphere(radius, center=(0,0,0), segments=64, rings=32) -> Mesh
cone(r_bottom, r_top, height, center=(0,0,0), axis="z", segments=64) -> Mesh
torus(major_radius, minor_radius, center=(0,0,0), axis="z",
      seg_major=96, seg_minor=32) -> Mesh
```

`curves.py`

```python
polyline(points, closed=False) -> np.ndarray
catmull_rom(points, samples_per_seg=16, closed=False) -> np.ndarray
resample_arclength(points, n, closed=False) -> np.ndarray
parallel_frames(path, up=(0,0,1)) -> (tangents, normals, binormals)
```

`surfaces.py`

```python
revolve(profile_rz, segments=96, axis="z", caps=True) -> Mesh
loft(rings, closed_ring=True, caps=True) -> Mesh
loft_spline(rings, *, samples_per_seg=4, closed_ring=True, caps=True,
            guide_rails=None, tension=0.0, return_quad=False) -> Mesh | QuadMesh
sweep(section_xy, path, closed=False, twist_deg=0.0, scale_end=1.0) -> Mesh
coons(edges, u_samples=32, v_samples=32, flip=False, *, tangents=None,
      return_quad=False) -> Mesh | QuadMesh     # edges=(bottom,right,top,left)
gordon(u_curves, v_curves, u_samples=32, v_samples=32, flip=False, *,
       interpolation="cubic", return_quad=False) -> Mesh | QuadMesh
curve_network_surface(views=None, u_curves=None, v_curves=None, *,
                      u_samples=32, v_samples=32, thickness=0.0,
                      return_quad=False) -> Mesh | QuadMesh
thicken(surface, thickness, offset=0.0) -> Mesh
lobes(mesh, count=12, amplitude=0.03, phase_deg=0.0, twist_deg=0.0) -> Mesh
extrude(loop_xy, height, direction=(0,0,1), caps=True, holes_xy=None) -> Mesh
```

Hermite `coons` estimates missing corner twists from the boundary curves
with [Adini's method](https://etheses.bham.ac.uk/id/eprint/6502/1/Lockyer2007PhD.pdf#page=62).
For `gordon`, provide two ordered families of sampled 3D curves with a single
intersection per pair. Each curve uses normalized sample indices as its native
parameters. Monotone cubic maps place the intersections at the averaged nodes
in `meta["gordon_nodes"]`. The sampled axes in `meta["quad_grid"]` include those
nodes when the grid has enough rows and columns.

`nurbs.py`

```python
surface = NURBSSurface(control_points, weights=None, degree_u=None, degree_v=None,
                       knots_u=None, knots_v=None)
surface.evaluate(u, v)
surface.derivatives(u, v) -> (Su, Sv)
surface.second_derivatives(u, v) -> (Suu, Suv, Svv)
surface.normal(u, v)
surface.insert_knot_u(u, times=1) -> NURBSSurface
surface.insert_knot_v(v, times=1) -> NURBSSurface
surface.closest_param(point, initial=None, tol=1e-12, max_iter=40) -> (u, v)
tessellate(surface, *, tolerance=5e-5, u_samples=3, v_samples=3,
           max_vertices=100000, max_faces=200000, max_evaluations=1000000,
           max_refinements=8, fail_on_tolerance=True, flip=False,
           adaptive=False) -> Mesh
stitch_nurbs_patches(patches, *, tol=1e-5, close_tolerance=None,
                     g1_angle_tol_deg=5.0) -> (Mesh, dict)
```

`sketch2d.py`

```python
solve_sketch(sketch, *, tol_mm=0.001, max_nfev=400, samples_per_arc=16,
             include_ascii=False) -> dict
```

`sculpt.py`, `canvas2d.py` & `quad_pipeline.py` (`v1.3.2beta`)

```python
sculpt.mesh_to_sparse_sdf(mesh, voxel_size, *, roi_bbox=None, band_voxels=3,
                          max_bricks=16000, base_tag="base") -> SparseBrickSDF
sculpt.dual_contour_extract(grid, *, qef_lambda=0.05, svd_tol_ratio=0.1,
                            sharp_angle_deg=35.0, clamp_margin=0.0,
                            post_smooth_iters=2, reproject_sdf=False,
                            freeze_mask=None, make_watertight=True,
                            extract_quads=True) -> dict
sculpt.sculpt_mesh_roi(base_mesh, ops, *, voxel_size=None, roi_bbox=None,
                       freeze_ports=None, freeze_boxes=None,
                       freeze_spheres=None, ...) -> dict
sculpt.port_drift_check(base_mesh, sculpted_mesh, freeze_ports, *,
                        tol_m=0.0005) -> dict

canvas2d.export_stm_canvas(mesh, *, center=None, radius=0.02, res=256,
                           out_png=None, freeze_ports=None, up_hint=None) -> dict
canvas2d.rasterize_2d_strokes(strokes, *, res=256, radius_mm=20.0,
                              clamp=True) -> np.ndarray
canvas2d.apply_canvas_to_mesh(mesh, canvas_spec, source, *, depth_mm=2.0,
                              mode="mesh", vdm=False, max_edge_mm=None,
                              freeze_ports=None, edge_falloff=0.15) -> (Mesh, dict)

quad_pipeline.build_quad_asset(mesh, *, backend="auto", refine=None,
                               freeze_ports=None, exports=None, outdir=None,
                               name="asset", crease_angle_deg=35.0,
                               uv_mode="smart", tile_m=0.1, port_tol_m=0.0005,
                               max_hausdorff_m=None, base_mesh=None) -> dict
quad_pipeline.roundtrip_verify(base_mesh, refined_mesh, *, freeze_ports=None,
                               port_tol_m=0.0005, max_hausdorff_m=None) -> dict
```

`boolean.py`

```python
boolean(a, b, op="union") -> Mesh
union(a, b) -> Mesh
difference(a, b) -> Mesh
intersection(a, b) -> Mesh
mirror(mesh, plane="x") -> Mesh
pattern_linear(mesh, count, spacing, axis="x") -> Mesh
pattern_polar(mesh, count, axis="z", angle_deg=360.0, center=(0,0,0)) -> Mesh
```

`features.py`

```python
FEATURE_OPS: dict[str, dict]   # op -> {required, optional, doc}
evaluate(features, params=None, units="mm", output=None) -> Mesh
```

Feature row: `{"id": str, "op": str, "args": {...}, "inputs": [str, ...]}`.
`args` may contain `{"$param": "name"}` or `{"$expr": "w/2 + 4"}`.
Errors: `unknown_feature`, `duplicate_id`, `unknown_input`, `cycle`,
`bad_arg`, each with `path` and `fix`.

## Analysis

```python
metrology.measure(mesh, *, wall=False, dihedral=True, curvature=False,
                  density_kg_m3=None) -> dict
metrology.wall_thickness(mesh, max_samples=600, seed=0) -> dict
metrology.dihedral(mesh, thresholds=(30.0, 60.0)) -> dict
metrology.curvature(mesh) -> dict

probe.raycast_grid(mesh, axis="z", res=(32,32), bounds=None,
                   direction=1) -> dict
probe.silhouette(mesh, views=("front","top","left","iso"), res=32) -> dict
probe.section(mesh, plane="z", offset_mm=0.0, res=64) -> dict
probe.clearance(a, b, max_samples=2000) -> dict
probe.interference(a, b) -> dict
probe.nearest(mesh, point_mm) -> dict
probe.inside(mesh, point_mm) -> bool

facts.facts(mesh, record=None, *, wall=False, curvature=False) -> dict

verify.verify(mesh, *, constraints=None, expected_genus=None,
              level="standard", render_receipt=None, parts=None,
              assumptions=None) -> dict
```

`verify` returns:

```python
{
  "verdict": "pass" | "degraded" | "fail",
  "score": 0.0..1.0,
  "level": "basic" | "standard" | "strict",
  "checks": [{"id","ok","severity","value","expected","message","fix"}],
  "issues": [...],                  # only failed checks
  "metrics": {...},                 # mm units
  "facts": {...},
  "assumptions": [...],
  "exact": False,
  "method": "atta.verify/v3",
  "next": [...]
}
```

Constraint keys accepted: `bbox`, `volume_mm3`, `min_wall_mm`, `genus`,
`closed`, `n_components`, `dihedral_max_deg`, `curvature_p95_deg`,
`clearance`, `interference`, `interfaces`, `envelope`, `holes`, `render`.

## Perception & Micro-Perception (pure numpy/scipy, no Blender)

```python
perception.perceive(mesh, record=None, *, views=("front","top","right"),
                    res=24, sections=(0.5,), wall=False,
                    curvature=False) -> dict
perception.diff(before, after, *, views=("front","top","right"),
                res=24) -> dict
perception.trace(record, mesh=None) -> dict

# Micro-perception (atta/perception_micro.py, v1.3.2beta)
perception_micro.stm_scan(mesh, *, center=None, radius=0.02, up_hint=None,
                          grid_res=48, reference_mesh=None, out_png=None) -> dict
perception_micro.laser_profile(mesh, *, origin=None, normal=(0.0,1.0,0.0),
                               roi_center=None, roi_radius=None,
                               g1_angle_deg=15.0, out_png=None) -> dict
perception_micro.optical_scan(mesh, *, views=("iso","front"),
                              modes=("matcap","zebra"), res=384, outdir=None,
                              roi_center=None, roi_radius=None,
                              reference_mesh=None, zebra_freq=10.0,
                              crease_angle_deg=45.0) -> dict
```

Four-channel perception modules (`perception_xray.py`, `perception_radar.py`,
`perception_pheromone.py`, `assembly_perception.py`) are wired through
`engine.describe(..., perceive=True, channels=..., braille=...)`.
`perceive` returns `text`, `traits`, `views` (ASCII + bitmap + coverage),
`sections` (ASCII + loop areas), `signature`. `diff` returns per-view IoU,
ASCII `+/-/#` rows, and 3D `chamfer_mm` / `hausdorff_p95_mm` / `volumetric_iou`.
`trace` returns graph/assembly steps with per-step bbox/volume. All lengths in
mm; all results `exact: false`.

## Blender

```python
find_blender() -> str | None

class BlenderRuntime:
    available() -> bool
    start()
    close()
    ping() -> dict
    request(req: dict, timeout: float | None = None) -> dict
    render(mesh, finish, views=("iso",), res=512, samples=8,
           workdir=None, *, dedupe=True, timeout=None) -> dict
    render_parts(parts, *, settings=None, views=("iso",), res=512,
                 samples=8, workdir=None, dedupe=True, timeout=None,
                 reference=None) -> dict
    evaluate(mesh, finish) -> (Mesh, dict)
    export(mesh, finish, formats=("glb","obj"), stem="model",
           workdir=None) -> dict
    refine_quad(mesh, *, refine=None, exports=None, freeze_ports=None,
                quad_faces=None, vertex_weights=None, finish=None,
                workdir=None, timeout=180.0) -> dict

runtime(root=None) -> BlenderRuntime
```

`finish` is a dict:

```python
{
  "smooth": True,
  "smooth_angle_deg": 35.0,
  "bevel": {"width": 0.0008, "segments": 2, "angle_deg": 40.0},  # metres
  "material": "ceramic"
}
```

## Spec

```python
schema() -> dict
validate_spec(spec) -> {"ok": bool, "spec": dict, "errors": [...]}
propose_spec(spec) -> {"ok": bool, "spec": dict, "assumption_ledger": [...],
                       "assumption_summary": {...}, "unresolved": [...],
                       "errors": [...]}
compile_spec(spec) -> {"ok": bool, "compiled": dict, "errors": [...]}
spec_hash(spec) -> str
```

Recipe registry API (owned by `recipes.py`):

```python
get(recipe_id) -> Recipe
all_recipes() -> list[Recipe]

Recipe:
  id, name, description, params: dict[str, ParamSpec], presets,
  constraints, expected_genus, material, tags
  resolve(patch=None, preset="nominal") -> Resolved
  build_shape(values, quality="draft") -> (Mesh, finish_dict)

ParamSpec:
  type ("float"|"int"|"bool"|"enum"|"str"), default, min, max, unit,
  description, group, advanced, enum
```

## Engine (agent surface calls only this — 15 tools)

```python
doctor(deep=False) -> dict
catalog(verbose=False) -> dict
spec(spec=None, op="validate", assume=False, patches=None) -> dict
model(recipe=None, spec=None, params=None, patches=None, preset="nominal",
      quality="draft", name=None, material=None, finish=None) -> dict
variant(recipe=None, base=None, count=6, ranges=None, strategy="lhs",
        seed=42, objective=None, constraints=None, quality="draft",
        targets=None, max_evaluations=None, tolerance=1e-6, initial=None,
        pareto=False, free=None, fixed=None, solve=False, spec=None,
        algebraic_constraints=None) -> dict
describe(model_id=None, probe=None, wall=False, curvature=False,
         perceive=False, views=None, res=24, sections=None,
         compare_to=None, trace=False, channels=None, braille=False) -> dict
verify(model_id=None, level="standard", constraints=None,
       reference=None) -> dict
preview(model_id=None, views=None, res=None, samples=None, quality=None,
        mode="beauty", outdir=None, *, lighting=None, background=None,
        ground=None, lens_mm=None, exposure=None, look=None, materials=None,
        passes=None, ortho=None, distance_factor=None, reference=None,
        deviation_range_mm=None, focus=None, aspect=None,
        focus_padding=None) -> dict
deliver(model_id=None, formats=None, outdir=None, allow_degraded=False,
        name=None, materials=None) -> dict
run(steps, stop_on_error=True) -> dict
conjure(label, *, seed=0, style="neutral", size_mm=None, scale=1.0,
        constraints=None, build=False, quality="draft", name=None) -> dict
design(model_id=None, *, rules=None, target_size_mm=None, min_wall_mm=0.8,
       max_overhang_deg=45.0, min_draft_deg=1.0, tool_radius_mm=3.0,
       readability_threshold=0.9) -> dict
assembly(op="mass_properties", model_id=None, spec=None, *, densities=None,
         gravity_axis=None, support_band_mm=1.0, driver=None,
         check_collision=True, check_clearance=True,
         clearance_threshold_mm=5.0, max_nfev=200, tol_mm=0.02,
         tolerances=None, measurement=None, monte_carlo=0, seed=42,
         fixed_part=None, moving_part=None, axis=None, target_gap_mm=0.0,
         max_travel_mm=200.0, target_clearance_mm=0.2, max_iters=8,
         commit=False, quality=None) -> dict
seed(op="search", *, query=None, seed=None, kind=None, domain=None,
     process=None, tags=None, genus=None, genus_min=None, genus_max=None,
     symmetry=None, cavity=None, wall_min_mm=None, wall_max_mm=None,
     similar_to=None, limit=8, params=None, preset=None, build=True,
     register=False, quality="draft", name=None, spec=None, macro=None,
     model_id=None, params_schema=None, summary="", constraints=None,
     presets=None, parent=None, genus_rules=None, thin_feature=False,
     dry_run=False, check_sensitivity=True, n_lhs=6, hub_root=None) -> dict
sculpt(*, op="micro_scan", model_id=None, spec=None, reference_model_id=None,
       ops=None, voxel_size_mm=None, roi_bbox_mm=None, freeze_ports=None,
       freeze_boxes=None, qef_lambda=0.05, sharp_angle_deg=35.0,
       clamp_margin=0.0, post_smooth_iters=2, reproject_sdf=False,
       base_tag="base", band_voxels=3, max_bricks=16000, center_mm=None,
       radius_mm=None, up_hint=None, canvas_spec=None, strokes=None,
       heightmap=None, depth_mm=2.0, canvas_mode="mesh", vdm=False,
       max_edge_mm=None, edge_falloff=0.15, channels=None, grid_res=48,
       plane_origin_mm=None, plane_normal=None, roi_center_mm=None,
       roi_radius_mm=None, views=None, modes=None, res=384, zebra_freq=10.0,
       backend="auto", refine=None, exports=None, crease_angle_deg=35.0,
       uv_mode="smart", port_tol_mm=0.5, max_hausdorff_mm=None,
       optical=False, commit=False, name=None, outdir=None) -> dict
```

`assembly_advanced.py` backs `engine.assembly`:

```python
mass_properties(built, *, densities=None, gravity_axis=(0,0,-1), support_band_mm=1.0) -> dict
sweep_motion(spec, driver, *, quality="draft", check_collision=True,
             check_clearance=True, clearance_threshold_mm=5.0,
             max_nfev=200, tol_mm=0.02, root=None) -> dict
tolerance_stack(spec, tolerances, measurement, *, monte_carlo=0, seed=42,
                quality="draft", root=None) -> dict
seat_contact(mesh_fixed, mesh_moving, axis=(0,0,-1), *, target_gap_mm=0.0,
             max_travel_mm=200.0, tol_mm=0.02) -> dict
resolve_collisions(built, *, target_clearance_mm=0.2, max_iters=8) -> dict
```

Engine results are plain dicts. Failures raise `atta.errors.AttaError` with a
`fix`; the agent layer converts them to `{ok:false, error:{...}}`.

### Parameter solving (`variant` with `targets`)

```python
variant(recipe="product.mug", ranges={"height": [60, 140]},
        targets={"bbox_z": 100, "min_wall_mm": {"min": 2.5}},
        constraints={"volume_mm3": {"max": 250000}},
        max_evaluations=120, tolerance=1e-6)
```

- `targets` map measured metrics to `value | [min,max] | {target,tol} |
  {min,max}`. Names are the flattened facts: `bbox_x/y/z`, `volume_mm3`,
  `min_wall_mm`, `genus`, `closed`, `n_components`, `area_mm2`,
  `dihedral_max_deg`, `curvature_p95_deg`.
- `constraints` accepts the same verify constraint keys and keeps verify
  semantics (`min_wall_mm` = lower bound, `dihedral_max_deg` = upper bound).
- The result always carries `status`, `feasible`, `solution`, `best`,
  `closest`, `pareto`, `diagnostics`, `sensitivity`, `recommendations`
  (including `side_effects`), `iterations`. When feasible it also commits the
  best candidate and returns `model_id`; an infeasible solve never fakes one.
- Assembly-level solving uses `variant(base=<assembly model_id>,
  targets={...})`; variables are `part.param`, and metrics include `dof`,
  `collisions`, `interference_mm3`, `min_clearance_mm`, `mate_conflicts`.

### Assembly models

`spec.model.kind = "assembly"` (or `model(recipe=<assembly recipe>)`) returns a
model with `kind: "assembly"`. `describe` adds `part_count`, `dof`,
`fully_constrained`, `collisions`; `verify` returns an assembly receipt with
per-part, per-mate, DOF, collision, clearance and envelope checks; `deliver`
writes a named-part GLB plus per-part OBJ/STL and a manifest. A single-mesh
verify/deliver receipt is never substituted for an assembly receipt.

`deliver(formats=[..., "step"])` also writes an analytic STEP for graphs using
box/cylinder/sphere/cone/torus/revolve/extrude/boolean/transform/mirror/pattern.
Unsupported ops fail with `brep_unsupported` and a `fix`; they never fall back
to a tessellated `.step`. The manifest carries `backend` (`mesh` or
`brep+mesh`), `brep.volume_mm3` and `brep.ops`.

Graph features may use the `sdf` op for implicit fields
(`gyroid`/`schwarz_p`/`neovius`/`mandelbulb`/`sphere`/`box`/`torus`) with
`size`, `period`, `thickness`, `offset`, `clip` and `resolution` in mm.

`preview(mode=...)` supports `beauty`, `studio`, `catalog`, `dark`, `clay` and
`diagnostic`. Studio modes render the named-part scene with each part's own
material, a lighting preset, optional ground, lens/exposure/look and `focus`
(a part id) for macro framing and `aspect="auto"` for projected-bbox framing.
Diagnostic passes are `normal`, `depth`, `id`,
`curvature` and `deviation` (with `reference` and `deviation_range_mm`). Beauty
images carry an `analysis` block (Zone System, CIELAB/OKLab, clipping, contrast,
entropy, colourfulness, edge density, key/fill). Analysis flags quality; it is
not a verify verdict.

## State

`state.py` owns `_atta/models.json` and `_atta/out/`. Records store how to
rebuild, never a large mesh. Content-addressed mesh cache is optional.
