# Architecture

> Zero-Blender modular core (`v1.3.6beta` `gauss-core`). LLM-native. Blank-slate geometry kernel + hard receipts. See [V1.3.5_ARCHITECTURE.md](V1.3.5_ARCHITECTURE.md) for the v1.3.5+ module & MCP breakdown.

## 1. The product decision

Atta is the agent-facing parametric CAD & sculpting kernel of this repository. The design keeps
the ideas that survived contact with real work:

* a minimal progressive MCP surface (**4 core tools** `atta_model`, `atta_inspect`, `atta_deliver`, `atta_module` ~1,000 schema tokens + **7 on-demand lazy Lego modules** via `atta_module`);
* a **zero-Blender core (`atta/core/`)**: modeling, metrology, 3-state verification, `native_numpy` PNG previews (`quad`, `zebra`, `curvature`, `normal`, `depth`, `matcap`), and `.glb`/`.3mf`/`.stl`/`.obj`/`.step`/`.dxf`/`.svg_drawing` export run 100% in Python without Blender;
* the **No-Mesh-Bevel Iron Law** (`atta/core/bevel_policy.py`): generic `finish.bevel_mm` mesh beveling is skipped in core; hard-surface parts use B-Rep `fillet`/`chamfer`, organic parts use SDF transitions;
* a **blank-slate kernel** (`0` hard-coded built-in recipes) paired with **52 verified local `ATTA-SEED v1` seeds** (`seeds/`);
* a declarative Spec v3 (`graph` / `assembly` / runtime `recipe`) that deterministically rebuilds the model;
* **Ruler / Authoring separation**: pure `(M, 3)` triangle `Mesh` for exact metrology, `manifold3d` booleans, and `canonical_hash`, paired with true `QuadMesh` / DeRose semi-sharp SubD / `QuadAsset` for authoring and round-trip verified export;
* facts measured from geometry and non-visual/micro-perception, never inferred from renders;
* a three-state verification gate with a receipt (`pass` / `degraded` / `fail`);
* assumptions recorded separately from measurements;
* an optional lazy Blender module (`atta/modules/blender_studio.py`) strictly isolated for `.blend`, cinema EEVEE/Cycles studio renders, and OpenVDB/QuadriFlow `refine_quad`.

It deliberately drops:

* an ungrouped flat op surface as the agent interface (**77** graph ops sit behind **4 core tools + 7 lazy modules**);
* generic triangle-mesh beveling (`finish.bevel_mm`);
* GUI-mimicking click/selection scripts;
* global `params.json` shared across projects;
* model state that cannot be rebuilt from a spec;
* verify paths that can be bypassed by delivery;
* arbitrary executable Python inside reusable seeds (`ATTA-SEED v1` is pure declarative JSON + AST-whitelisted expressions).

## 2. Layers

```
┌───────────────────────────────────────────────────────────────────────────┐
│ agent hosts: Antigravity · ZCode MCP · DSH plugin · Claude · Cursor · HTTP│
├───────────────────────────────────────────────────────────────────────────┤
│ agent/tools.py & agent/mcp.py — 4 core MCP tools + dynamic list_changed   │
├───────────────────────────────────────────────────────────────────────────┤
│ core/ (`atta-core`, zero Blender):                                        │
│   kernel · export (GLB/3MF/STL/OBJ/STEP/DXF/SVG) · preview (native_numpy) │
│   bevel_policy · registry (5 profiles, 7 lazy modules, atta/skills/)      │
├───────────────────────────────────────────────────────────────────────────┤
│ modules/ (7 on-demand lazy Lego modules, zero eager imports):             │
│   assembly · solver · sculpt · perception · seeds · design · blender_studio│
│ engine.py — thin (<300-line) backwards-compatibility facade               │
├───────────────────────────────────────────────────────────────────────────┤
│ spec.py — validate / preflight / propose / compile / patch / sketch / hash│
│ seeds.py · seed_hub.py — ATTA-SEED v1 local CAS hub (52 bundled seeds)    │
│ recipes.py — blank-slate dynamic runtime extension slot (0 built-ins)     │
│ features.py · ops_engineering.py · sketch2d.py · families/ — 77 DAG ops   │
├───────────────────────────────────────────────────────────────────────────┤
│ Ruler kernel (pure numpy; metres; no bpy):                                │
│   mesh.py · primitives · curves · surfaces · nurbs · boolean · fieldtree  │
│ Authoring & Sculpting kernel (pure numpy/scipy; metres; no bpy):          │
│   quadmesh.py · subdiv.py · sculpt.py · canvas2d.py · quad_pipeline.py    │
├───────────────────────────────────────────────────────────────────────────┤
│ Analysis & Perception:                                                    │
│   metrology · probe · facts · verify · design · solve · drawing · brep    │
│   perception · perception_xray · perception_radar · perception_pheromone  │
│   perception_micro (STM / laser comb / 50ms MatCap & Zebra optical scan)  │
├───────────────────────────────────────────────────────────────────────────┤
│ Assembly: assembly.py · assembly_advanced.py · assembly_perception.py     │
│   (20 industrial mates, sparse Lie SE(3) solver, sweep/tolerance/contact) │
├───────────────────────────────────────────────────────────────────────────┤
│ blender: runtime · worker · finish · textures · materials                 │
│   (bpy only here; optional studio plugin via modules/blender_studio.py)   │
├───────────────────────────────────────────────────────────────────────────┤
│ state.py — models.json, content-addressed artifacts                       │
└───────────────────────────────────────────────────────────────────────────┘
```

Rule: **bpy never leaks upward**. Geometry, sculpting, measurement, perception,
`native_numpy` previews, `.glb`/`.3mf`/`.stl`/`.obj`/`.step`/`.dxf`/`.svg_drawing`
export, and verdicts are 100% computable without Blender. Blender is strictly isolated
inside optional `blender_studio`.

## 3. Core 4 Tools + 7 Lazy Module Tools

| tool | role | question it answers |
|---|---|---|
| `atta_model` | core | build, patch, validate, preflight, propose, compile, or solve a 2D sketch from Spec v3 |
| `atta_inspect` | core | measure facts, run 3-state `verify`, run probes/3D diff, and render zero-Blender `native_numpy` PNGs |
| `atta_deliver` | core | verify-gated native export (`.glb`/`.3mf`/`.stl`/`.obj`/`.step`/`.dxf`/`.svg_drawing`) or `.blend`/`studio_render` |
| `atta_module` | core | list/switch profiles (`core`/`mechanical`/`sculpt`/`studio`/`full`), read `atta/skills/<m>.md`, call/enable modules, `doctor` |
| `atta_assembly` | lazy (`assembly`) | 20 mates, SE(3) solve, `mass_properties`, `sweep_motion`, `tolerance_stack`, `seat_contact`, `resolve_collisions` |
| `atta_solve` | lazy (`solver`) | sample & solve targets/constraints (RBF/SLSQP/COBYLA/NSGA-II Pareto) |
| `atta_sculpt` | lazy (`sculpt`) | Scheme 4 sparse SDF sculpting, STM/laser/50ms optical `micro_scan`, 2.5D canvas, `QuadAsset` |
| `atta_perceive` | lazy (`perception`) | 4-channel non-visual perception (`sem_xray`, BVH `radar`, pheromone Reeb skeleton), `trace`, `compare` |
| `atta_seed` | lazy (`seeds`) | local `ATTA-SEED v1` seed hub (`search`, `inspect`, `sprout`, `eject`, `distill`, `gate`, `stats`); 52 bundled seeds |
| `atta_design` | lazy (`design`) | design/DFM rules (`stability`, `printability`, `moldability`, `machinability`) & `conjure` |
| `atta_studio` | lazy (`blender_studio`) | optional Blender EEVEE/Cycles renders, `.blend` export, and OpenVDB/QuadriFlow `refine_quad` |

## 4. Spec v3

Primary blank-slate modeling uses `kind: "graph"` (and `kind: "assembly"` for multi-part systems).
`kind: "recipe"` remains supported as a dynamic runtime extension slot; all 46 legacy v1.2.3beta recipes
are preserved as pure declarative seeds in `seeds/` and can be sprouted or ejected via `atta_seed`.

```json
{
  "schema": "atta.spec/v3",
  "name": "bracket",
  "model": {
    "kind": "graph",
    "output": "cut",
    "features": [
      {"id": "plate", "op": "box", "args": {"size": [80, 50, 6]}},
      {"id": "holes", "op": "cylinder",
       "args": {"radius": 4, "height": 20, "center": [15, 25, 3]}},
      {"id": "cut", "op": "difference", "inputs": ["plate", "holes"]}
    ]
  },
  "constraints": {
    "bbox": {"x": [75, 85]},
    "min_wall_mm": 2.5
  }
}
```

Feature arguments are in **mm**; the evaluator converts to metres. Graph specs also support:
* `{"$param": "name"}` and safe AST-whitelisted `{"$expr": "w/2 + 4"}` expressions;
* topological `vars`, conditional `when`, declarative `repeat` loops, reusable `macros` (including `{"$seed": "..."}` local seed imports), and safe bounded curve expressions;
* native **2D constraint sketches** (`atta/sketch2d.py`: `point`/`line`/`circle`/`arc`, construction geometry, **21** constraint types, sparse TRF multi-start solve, SVD DOF & conflict attribution) wired into `extrude`/`revolve`/`sweep` and `atta_spec(op="sketch")`.

Graph ops total **77**:
* core primitives (`box`, `cylinder`, `sphere`, `cone`, `torus`, `polyhedron`, `heightmap`);
* engineering ops (`rounded_box`, `slot`, `slot_cut`, `hole`, `rib`, `boss`, `shell`, `helix`, `gear_solid`, `twist`, `taper`, `bend`, `split_plane`);
* curves, freeform surfaces & sculpting (`revolve`, `loft`, `loft2`, `loft_spline`, `sweep`, `sweep2`, `pipe`, `coons`, `gordon`, `curve_network`, `nurbs_surface`, `stitch_patches`, `subd_cage`, `sculpt_field`, `canvas_sculpt`, `surface_displace`, `extrude`, `projection_extrude`, `thicken`, `offset`, `subdivide`, `repair`);
* exact CAD (`fillet`, `chamfer` with KCL-style face `tags` and `common_edge_of` / `on_face` / `from_feature` selectors);
* booleans & hulls (`union`, `weld_union`, `difference`, `intersection`, `hull`, `minkowski`);
* transforms/patterns/deform (`transform`, `mirror`, `pattern_linear`, `pattern_polar`, `deform`, `morph`);
* composition, text & ornament (`macro`, `lobes`, `text_engrave`, `text_emboss`);
* implicit & grammar ops (`gyroid`, `sdf`, `sdf_blend`, `field_tree`, `shape_grammar`, `lsystem`);
* bio morphology (`capsid`, `branch_tree`, `pyramidal_neuron`, `diatom_frustule`, `perforated_valve`, `perforated_cylinder`, `lattice_shell`, `pore_field_shell`, `ring_stack`, `skeleton`, `silhouette`).

`extrude` and `revolve` accept typed 2D `segments` (`line`, `arc`, `tangent_arc`, `circle`) as well as constraint `sketch` specs. `sdf` is sampled on a regular grid and extracted by marching tetrahedra with exact integer-pair edge keys; `sculpt_field` uses Scheme 4 local ROI 8×8×8 sparse narrow-band SDF + Hermite QEF Dual Contouring (see §8a). See §7 for the solver view and §9 for the B-rep backend.

## 5. Verify semantics

```
error-level check fails  -> fail
only warn-level fails    -> degraded
no failed check          -> pass
```

`deliver` is blocked unless `pass`, or `degraded` with an explicit
`allow_degraded=true` and a reason. Assumptions never change the verdict;
they are attached to the receipt as provenance.

A verify receipt contains: `spec_hash`, `mesh_hash`, `level`, `verdict`,
`score`, `checks[]`, `issues[]`, `metrics` (including `self_intersection` /
SIR, `dangling_edge_length_mm` / DangEL, `flux_enclosure_error` / FluxEE),
`facts`, `assumptions`, `exact: false` and `method`. `constraints.mesh_agreement`
evaluates 3D chamfer/Hausdorff/IoU agreement against a reference `target_model_id`.

## 6. Perception layer (no render)

Rendering is the slow loop. Atta ships **four-channel non-visual 3D perception**
(`atta_describe(perceive=true)` / `python3 -m atta perceive`) plus **scientific
micro-perception** (`atta_sculpt(op="micro_scan")`), all in pure NumPy/SciPy
without starting Blender:

```
Channel 1 — SEM & X-Ray CT (atta/perception_xray.py)
  chunked vectorized A-buffer, SEM edge-depth ASCII / 2x4 Unicode Braille,
  Beer-Lambert CT wall thickness & layer maps, multi-part assembly overlap X-Ray
Channel 2 — BVH Radar & Sonar (atta/perception_radar.py)
  wavefront AABB BVH ray tracer, adaptive Z-tomography, 192-ray internal cavity
  sonar (solid_core/open_cavity/sealed_cavity/through_passage), 96-angle FFT
  rotational symmetry spectrum (Cinf, C20, C24, ...)
Channel 3 — Tri-Axis Pheromone Skeleton (atta/perception_pheromone.py)
  A-buffer voxelization, 3D EDT inscribed radius, fused Z/X/Y Reeb skeletons &
  cycles, bottleneck ranking, 2-sweep Dijkstra surface geodesic tortuosity
Channel 4 — Assembly Perception (atta/assembly_perception.py)
  sonar auto-port discovery, mate-interface radial/axial interference sonar,
  floating-part topology graph & directional fix hints
Micro-Perception (atta/perception_micro.py, via atta_sculpt)
  Discrete Exponential Map STM/AFM contact microscope (stm_scan), 3D laser
  profilometer & Menger curvature comb (laser_profile: G1 breaks, G2 spikes,
  fairness_score), and 50ms headless MatCap clay + Class-A Zebra stripe optical
  scanner (optical_scan)
Diff & Trace (atta/perception.py)
  per-step construction trace, silhouette IoU + ASCII +/-/# + 3D chamfer_mm /
  hausdorff_p95_mm / volumetric_iou
```

Cost is typically 0.05–0.3 s and never starts Blender. Perception is a
**viewfinder & diagnostic instrument**, not a verdict: `verify` still decides.
The intended loop is:

```
model(draft) -> describe(perceive=true) -> model(patches) -> sculpt(micro_scan)
             -> verify -> preview -> deliver
```

## 7. Parameter solving

`atta/solve.py` is a constrained optimization engine over **measured** mesh and
perceptual metrics, supporting blank-slate `kind="graph"` specs, `assembly`
models (`part.param`), and runtime recipes via `atta_variant`.

* Variables are normalized to `[0,1]`; integers are rounded.
* Targets: `metric -> value | [min,max] | {target,tol} | {min,max}`.
* Verify constraints are translated with their real semantics:
  `min_wall_mm` is `>=`, `dihedral_max_deg`/`curvature_p95_deg` are `<=`,
  `genus`/`closed`/`n_components` are equality, `volume_mm3`/bbox are windows.
* Strategies: algebraic pre-solver (`algebraic_constraints`), `lhs`, `compass`
  (Hooke-Jeeves-style pattern search), `nelder-mead`, `differential-evolution`,
  adaptive thin-plate spline RBF surrogate, constrained `slsqp`/`cobyla`,
  `local` (Levenberg-Marquardt), and true NSGA-II `pareto` with knee-point
  extraction.
* Screening & diagnostics: variable sensitivity screening, per-target normalized
  violation, active constraints, closest achievable point, finite-difference
  sensitivity, recommendations with side effects, and a Pareto front for
  multi-objective runs.
* `degraded`/`fail` are never faked: infeasible problems return
  `status="infeasible"` and do not commit a model.

Assembly parameters use the same engine through
`atta_variant(base=<assembly model_id>)`; variables are addressed as
`part.param`, and the metric set includes `dof`, `collisions`,
`interference_mm3`, `min_clearance_mm`, `mate_conflicts` and `worst_residual_mm`.

## 8. Assembly layer

`atta/assembly.py` + `atta/assembly_advanced.py` are mesh-native SE(3)
solvers. A part is any graph, subassembly, runtime recipe, or `model_id`; a
port is a local frame; a mate is a residual equation in SE(3).

* Parts: inline graph/subassembly/recipe/spec or `model_id` reference; initial
  `transform` (`translate_mm`, `rotate_deg`, or a 4×4 mm matrix) or
  deterministic port `attach`, `fixed`, material, declared ports, and nested
  `subassembly` port promotion.
* Ports: declared oriented frames (`{origin_mm, axis, x_axis/tangent, normal, radius_mm}`)
  or auto-derived bbox/sonar frames (`center`, `axis_x/y/z`, `face_x±/y±/z±`).
* **20 industrial mates**: `coincident`, `concentric`, `axis`, `plane`,
  `distance`, `angle`, `tangent`, `gear`, `insert`, `parallel`, `perpendicular`,
  `lock`, `point_on_plane`, plus `hinge`, `slider`, `ball_joint`, `cylindrical`,
  `slot`, `screw`, `rack_pinion`.
* Solve: sparse Lie-algebra SE(3) closed-loop solver (`scipy.optimize.least_squares`,
  TRF, soft-L1, weak prior; scales cleanly beyond 10 free parts and closed-loop
  linkages). Free parts have 6 pose variables; fixed parts are excluded.
* DOF & collision: finite-difference Jacobian SVD rank (`dof = 6*n_free - rank`),
  redundant/conflicting mates, AABB sweep-and-prune broadphase, exact manifold
  boolean intersection, and sampled clearance.
* Advanced analysis (`atta_assembly`): `mass_properties` (CoM, inertia tensor,
  tipping stability), `sweep_motion` (360° kinematic collision/clearance sweep),
  `tolerance_stack` (worst-case + RSS + Monte Carlo), `seat_contact`, and
  `resolve_collisions`.
* Delivery: named-part GLB scene + per-part OBJ/STL + optional mixed exact STEP
  compound + manifest with placements, mates, DOF, collisions, and verify receipt.

## 8a. QuadMesh, SubD, Scheme 4 Sparse SDF Sculpting & QuadAsset (`v1.3.2beta`)

To support organic/Class-A sculpting without corrupting exact CAD metrology,
Atta separates the **triangle ruler** (`atta.mesh.Mesh`) from **quad authoring**
(`atta.quadmesh.QuadMesh`):

* **True Quad SubD & Spline Surfaces**: `atta/quadmesh.py` carries quads/n-gons,
  DeRose-Kass-Truong (1998) semi-sharp creases, vertex weight maps
  (`atta_freeze_ports`, semantic tags), corner UVs, and `face_tags`.
  `atta/subdiv.py` (`catmull_clark_quad`) produces 100% pure quads with crease
  decay `max(0, w-1)`. `atta/surfaces.py` and `atta/nurbs.py` add Bicubic
  Hermite `coons`, cubic `gordon`, guide-rail `loft_spline`, 2D-blueprint
  `curve_network_surface`, curvature-adaptive NURBS tessellation, and
  `stitch_nurbs_patches`.
* **Scheme 4 Local ROI Sparse SDF Sculpting (`atta/sculpt.py`)**: 8×8×8
  `SparseBrickSDF` narrow-band hash grid, `FreezeMask` (Wendland $C^2$ keepout
  for `freeze_ports`/`freeze_boxes`/`freeze_spheres`), 12 declarative brush ops
  with sparse semantic `tag` weight diffusion, batched 3×3 SVD Hermite QEF Dual
  Contouring with feature-preserving pure tangential fairing, local ROI
  watertight stitching, and `port_drift_check`.
* **2.5D Surface Sculpting Canvas (`atta/canvas2d.py`)**: calibrated mm STM
  guide PNG (`export_stm_canvas`), vector stroke rasterizer
  (`rasterize_2d_strokes`), and crack-free 1-2-3 Red-Green ROI local
  subdivision + heightmap/RGB VDM projection (`apply_canvas_to_mesh`).
* **Unified `QuadAsset` Pipeline (`atta/quad_pipeline.py`)**: `build_quad_asset`
  (`backend="auto"|"native"|"blender"`) optionally drives headless Blender
  `refine_quad` (OpenVDB Voxel Remesh, Corrective Smooth, OpenSubdiv,
  QuadriFlow, UV unwrap, `atta_freeze_ports` BVH snap, barycentric semantic
  Vertex Group transfer) and enforces mandatory `roundtrip_verify` (3D
  Hausdorff/Chamfer/IoU + Port Drift Guard + watertight topology). Exposed
  through **`atta_sculpt`**.

## 8b. Local `ATTA-SEED v1` Seed Hub (`atta/seeds.py`, `atta/seed_hub.py`)

Reusable parametric designs live outside the blank-slate core as zero-RCE
declarative JSON programs paired with objective 4-channel phenotype passports
(`AS1:<codon>@<16-hex-blake2s>[~<payload>][?k=v]`):

* Three kinds: `part` (`kind="graph"`), `assembly` (`kind="assembly"`), and
  `macro` (reusable feature gene imported inline via `{"$seed": "..."}`).
* Unified 4-stage `seed_gate` enforces declarative security, OAT parameter
  sensitivity, constrained LHS robustness fuzzing, and 4-channel phenotype
  re-computation before admission.
* Read-only repository hub (`seeds/`, **52** verified seeds) auto-mounts
  alongside the writable workspace hub (`<ATTA_HOME>/seeds`) with bilingual
  BM25, phenotype codon, and 12-D shape-similarity search via **`atta_seed`**.

## 9. B-rep / STEP backend

`atta/brep.py` is an optional second backend for the graph subset that maps
cleanly onto OpenCASCADE via `build123d`. It exists because a mesh is not a
B-rep: a STEP file full of triangles preserves the extension but loses the
analytic cylinder, the axis, the radius, and the ability to fillet or tolerance
the part downstream.

* Supported ops: `box`, `cylinder`, `sphere`, `cone`, `torus`, `revolve`,
  `extrude` (including typed `segments` with circular arcs), `union`,
  `difference`, `intersection`, `transform`, `mirror`, `pattern_linear`,
  `pattern_polar`, and `fillet`/`chamfer` (including topological edge
  selectors `common_edge_of`, `on_face`, `from_feature`).
* Unsupported ops raise `brep_unsupported` with a `fix`; there is no silent
  tessellated fallback.
* `deliver(formats=["glb","obj","step","dxf","svg_drawing"])` writes the mesh
  exports through Blender, STEP through build123d, and 2D multi-view
  drawings through `atta.drawing` (OCCT `HLRBRep_Algo` when B-rep applies,
  mesh HLR fallback otherwise). The manifest records `backend`
  (`mesh` or `brep+mesh`), the B-rep volume and the ops used.
* The verdict is still the mesh `verify` receipt. STEP is a delivery format, not
  a second acceptance path; a future B-rep-native verify can be added behind the
  same spec without changing the tools.

## 10. Visual pipeline

`preview` has two rendering paths and one analysis layer:

* **Beauty / studio** — EEVEE with per-part materials, a named-part scene, an
  area-light preset (`studio3`, `studio`, `catalog`, `dark`, `clay`), optional
  ground and contact shadow, 50–85 mm lens, orthographic option, exposure and
  AgX look. `focus=<part_id>` frames one part for a macro/detail view.
* **Diagnostic** — Workbench with vertex colours, flat light, transparent
  background: `normal` (RGB = n·0.5+0.5), `depth` (near white, far black),
  `id` (one colour per part), `curvature` (log mean-curvature magnitude), and
  `deviation` (nearest reference-surface distance, blue=0 → red=range).
  Deviation uses a numpy voxel hash, not scipy/rtree, because Blender's Python
  does not ship scipy.
* **Analysis** — `atta/vision.py` linearizes sRGB, converts to CIELAB and
  OKLab, and reports luminance percentiles, Adams zones 0–X, clipping, RMS and
  Michelson contrast, Shannon entropy, Hasler–Süsstrunk colourfulness, chroma
  and hue, a gray-world illuminant estimate, Sobel edge density and a
  key-to-fill ratio in stops. It returns warnings, never `pass`/`fail`.

The lineage is explicit: Adams' Zone System for exposure placement, CIE 1931 /
CIELAB for colour, Weber–Fechner and Stevens for ratio perception, Land–McCann
Retinex and Buchsbaum gray-world for illuminant normalization, Hasler–Süsstrunk
for colourfulness, Gershun's light field and Ramamoorthi–Hanrahan spherical
harmonics for irradiance thinking, Cook–Torrance/Schlick for PBR material
readability, Koenderink–van Doorn shape index/curvedness for surface shape,
Marr's primal sketch and Canny/Sobel for edges, and ISO 14253-1/JCGM 106 for
the rule that a near-limit measurement is indeterminate rather than a verdict.
A rendered image is not traceable metrology; the analysis flags, ranks and
localizes.

## 11. Units and coordinate conventions

* Public spec/params: **mm**, **degrees**.
* Geometry kernel: **metres**, **degrees at the boundary**.
* Blender scene: metres.
* Feature graph args: mm.
* `+Z` is up unless a recipe says otherwise. `+X` is right, `+Y` is back.

## 12. Loop design

Fast loop (agent, sub-second):

```
catalog -> spec(propose) -> model(draft) -> describe -> refine
variant(targets) -> feasible? -> model_id : closest + side_effects
```

Slow loop (proof):

```
verify -> preview -> deliver
```

Assembly loop:

```
spec(kind=assembly) -> model -> describe(dof) -> verify(mates/collisions) -> deliver
```

Draft geometry, metrology, `native_numpy` previews, and `.glb`/`.3mf`/`.stl`/`.obj`/`.step`/`.dxf`/`.svg_drawing`
deliverables are 100% pure Python/NumPy (`atta/core/`). Optional Blender finishing/studio
rendering runs only when `blender_studio` is explicitly invoked.

## 13. Non-goals

* B-rep/NURBS as the primary kernel (STEP exists only as a delivery subset).
* Photoreal output as an acceptance goal (studio previews are judgement, not metrology).
* GUI/click simulation.

