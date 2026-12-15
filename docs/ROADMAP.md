# Roadmap — from foundation to `forma-hands` (`v1.4.0beta`)

Atta evolved from the v1.2 public foundation and v1.3 `gauss-core` into zero-Blender,
universal LLM 3D modeling hands (`forma-hands`) supporting `intent`-graded verification,
declarative Quad/SubD authoring, expressive Form-to-SDF sculpting, spatial layout,
multi-material appearance, SE(3) assembly, and local seed reuse.
The phases below record what is done and what is explicitly next, so a reader can
tell shipped capability from aspiration.

## Current baseline (`v1.4.0beta` — `forma-hands`)

| Dimension | State | Evidence |
|---|---|---|
| Zero-Blender Core & Export | strong | `atta/core/` (`kernel`, `export`, `preview`, `bevel_policy`, `registry`); native `.glb`/`.3mf`/`.stl`/`.obj`/`.dxf`/`.svg_drawing` + optional OCCT `.step` without Blender; `native_numpy` PNG previews (`quad`, Class-A `zebra`, `curvature`, `normal`, `depth`, `matcap`) in tens of ms |
| Geometry & Surface/Sculpt | strong | blank-slate kernel (`0` built-in core recipes) + **52** bundled `ATTA-SEED v1` local seeds; **77** pure geometry ops; No-Mesh-Bevel Iron Law (`fillet`/`chamfer` B-Rep vs SDF blends); DeRose semi-sharp SubD, Coons/Gordon/loft_spline/curve_network, adaptive NURBS, Scheme 4 sparse SDF `sculpt_field`, 2.5D `canvas_sculpt`; boolean via `manifold3d` |
| Verification | strong | three-state receipt; topology, SIR/DangEL/FluxEE, wall, dihedral, curvature, constraints + `mesh_agreement`; `roundtrip_verify` (3D Hausdorff/Chamfer/IoU + `port_drift_check`) for QuadAsset; 4-stage `seed_gate` for seeds |
| Engineering | strong | bbox/volume/wall/clearance/interference, 3D Chamfer/Hausdorff/IoU diff, 2D DXF/SVG drawings, `stability`/`printability`/`moldability`/`machinability` design rules, `mass_properties`, `sweep_motion`, `tolerance_stack` (WC/RSS/Monte Carlo), `seat_contact`, `resolve_collisions` |
| Interoperability | strong (subset) | analytic STEP via `build123d`/OCCT (exact graph subset + solved assembly STEP compounds), native `.glb`/`.3mf`/`.stl`/`.obj`, 2D DXF/SVG drawings, real Quad `.obj`/`.glb` + optional Blender `blender_studio` OpenVDB/QuadriFlow `refine_quad`; mesh-only ops fail STEP with a `fix`, never a fake STEP |
| Agent UX & Progressive MCP | strong | **4 core tools** (`atta_model`, `atta_inspect`, `atta_deliver`, `atta_module`, ~1k tokens) + **7 lazy Lego modules** (`assembly`, `solver`, `sculpt`, `perception`, `seeds`, `design`, `blender_studio`) with `notifications/tools/list_changed`, `llms.txt`, and `atta/skills/<m>.md`; MCP / Antigravity / ZCode / DSH / HTTP |
| Spatial & Micro Perception | strong | 4-channel non-visual perception (`perception`) + scientific micro-perception (`sculpt` `micro_scan`: STM contact microscope, 3D laser curvature comb, 50ms headless MatCap & Zebra optical scanner) |
| Parameter Solving | strong | algebraic pre-solver, adaptive RBF surrogate, LHS, compass, Nelder-Mead, differential evolution, constrained SLSQP/COBYLA, LM, true NSGA-II Pareto + knee (`solver` module) |
| Assembly | strong | parts, oriented ports, deterministic `attach`, nested `subassembly`, **20** industrial mate types, sparse Lie-algebra SE(3) closed-loop solver, Jacobian-rank DOF, AABB broadphase, boolean interference (`assembly` module) |
| Local Seed Hub | strong (local) | `ATTA-SEED v1` content-addressed CAS store, dual-segment `AS1:...` DNA codec, bilingual BM25/codon/12-D shape similarity search, `$seed` macro composition, 52 bundled verified seeds (`seeds` module) |
| Visual | strong | `native_numpy` zero-Blender diagnostics + per-part PBR materials (53) + optional `blender_studio` EEVEE/Cycles studio/catalog/dark/clay presets and Zone/CIELAB image analysis |

The [kernel workflow](../.github/workflows/kernel.yml) discovers all of `tests/` on Ubuntu with Python 3.10, 3.12 and 3.13, and on Windows with 3.12. The 3.10 job omits optional CAD dependencies. Blender integration tests run when the executable is available. The DSH bridge uses the same four core names and dispatches optional operations through `atta_module(action="call")`.

## Phase 1 — historical foundation (`v1.2.x`)

Shipped the core spec-driven NumPy kernel, three-state verification gate,
46 curated parametric recipes across 11/12 categories, 56+ feature ops, ASCII
perception, and resident Blender preview/delivery.

### Historical shape coverage baseline (v1.2.3 → migrated to `seeds/` in v1.3.1beta)

Twelve categories from [`coverage_matrix.json`](coverage_matrix.json). "corpus" is
**substantive** records — accepted (`A`/`B` licences) *and* carrying real parameters,
which is the implementation-grade bar used by the corpus reports;
reference-only accepted records are not counted toward a target. The family
column counts shipped recipes; the full
acceptance evidence (verify verdict + genus + param/constraint counts + before/after
bench tables) is in [`SHAPE_COVERAGE.md`](SHAPE_COVERAGE.md).

<!-- SHAPE-COVERAGE-TABLE:START -->

benches (generic Spec v3 feature graph — shipped recipes never called; op coverage 100.0 % across all three):
- `generalization_v1` (n=100): **faithful 100.0%**, verify 100.0%, build 100.0% (v1.2 was 80.0% / 94.0% / 100.0%)
- `generalization_v2` (n=160, frozen `432086f` pre-template): **faithful 98.1%**, verify 98.1%, build 100.0% (baseline was 83.8% / 74.4% / 96.2%)
- `generalization_v2_fresh` (n=116, frozen `8c6f906`, blind single-shot): **faithful 90.5%**, verify 89.7%, build 100.0%

| category | recipes shipped | corpus (substantive / target) | bench verify pass (v1 / v2 / v2_fresh) |
|---|---|---|---|
| primitive | 4 — `chamfer_box`, `rounded_cylinder`, `tube`, `wedge` | 70 / 30 | 8/8 · 13/13 · — |
| mechanical | 4 — `flange`, `gear.involute`, `gear`, `bracket` | 92 / 60 | 16/16 · 47/47 · — |
| product | 6 — `enclosure`, `bottle`, `bowl`, `mug`, `screw_cap`, `vase` | 41 / 40 | 11/11 · 17/17 · — |
| architecture | 5 — `arch_vault`, `dome_oculus`, `fluted_column`, `stair`, `tower.growth` | 50 / 40 | 11/11 · 7/7 · 29/29 |
| organic | 4 — `coral`, `phyllotaxis`, `seashell`, `tree` | 37 / 30 | 8/8 · 3/3 · 23/24 |
| pattern | 3 — `honeycomb_panel`, `knurl`, `louvre_panel` | 56 / 40 | 11/11 · 4/4 · 6/10 |
| assembly | 4 — `bolt_nut`, `clevis_pin`, `dovetail_joint`, `hinge_pin` | 85 / 30 | 8/8 · 9/9 · — |
| text | 4 — `braille_plate`, `engraved_plate`, `keychain_tag`, `stencil_sign` | 27 / 20 | 3/3 · 2/2 · 16/16 |
| lattice | 4 — `graded_gyroid`, `gyroid_slab`, `strut_cell`, `tpms_block` | 29 / 20 | 5/5 · 5/6 · 16/16 |
| surface | 4 — `coons_duct`, `dome`, `fillet_network`, `panel` | 105 / 30 | 10/10 · 42/44 · 9/10 |
| tolerance | 4 — `clearance_ladder`, `fit_pair_gauge`, `hinge_gauge`, `snap_fit` | 28 / 20 | 6/6 · 4/4 · 5/11 |
| material_finish | 0 (matrix: target_families 0) | 19 / 10 | 3/3 · 4/4 · — |

<!-- SHAPE-COVERAGE-TABLE:END -->

At that release **12/12** corpus categories cleared their substantive targets (`639`
substantive / `680` accepted / `692` total records across `304` families), and
all **11/11** targeted recipe categories shipped at least 3 recipes passing
`safe`/`nominal`/`hero` in the historical preset matrix. `material_finish`
deliberately has no family (`target_families: 0`). The remaining misses on the
held-out benches (`3/160` on `v2`, `12/116` on blind `v2_fresh`) are documented
in [`SHAPE_COVERAGE.md`](SHAPE_COVERAGE.md) — chiefly exact through-hole counts,
multi-component tolerance gauges, and open-vs-closed sweep loops that cannot be
inferred from an op list alone.

### Perception layer (done)

Use `atta_module(action="call", module="perception", op="perceive", args=...)`
or the enabled `atta_perceive` tool for ASCII silhouettes, sections and shape
traits. `trace` and `compare` explain construction and differences. `atta_inspect`
provides the geometry verdict.

## Phase 2 — assembly + solver (`v1.2.x` → `v1.3.1beta`, done)

1. **Assembly layer (done; expanded in `v1.3.1beta`).**
   `parts[]` with transforms or deterministic `attach`, declared/auto/sonar
   ports, nested `subassembly`, **20** industrial mate types, sparse Lie-algebra
   SE(3) closed-loop solver, Jacobian-rank DOF, AABB sweep-and-prune, exact
   boolean interference, sampled clearance, and **`atta_assembly`**
   (`mass_properties`, `sweep_motion`, `tolerance_stack`, `seat_contact`,
   `resolve_collisions`).

2. **Parameter solving (done; expanded in `v1.3.1beta`).**
   The `solver` module (`atta_solve`) supports blank-slate `kind="graph"`, assemblies (`part.param`),
   and perceptual metrics using algebraic pre-solving, adaptive RBF surrogates,
   LHS, compass, Nelder-Mead, differential evolution, constrained SLSQP/COBYLA,
   LM, and true NSGA-II Pareto + knee extraction.

3. **Feature depth & 2D sketches (done in `v1.3.1beta`).**
   Declarative graph control flow (`vars`, `when`, `repeat`, `macros` with
   `$seed`), native 21-constraint 2D sketch solver (`atta/sketch2d.py`), and 13
   engineering ops (`rounded_box`, `slot`, `slot_cut`, `hole`, `rib`, `boss`,
   `shell`, `helix`, `gear_solid`, `twist`, `taper`, `bend`, `split_plane`) —
   resolving the earlier missing `rib`/`boss`/`shell` items.

## Phase 3 — precision, blank-slate kernel & local seed hub (`v1.2.3beta` → `v1.3.1beta`, done)

4. **Diagnostic preview & B-rep/drawing subset (done).**
   Normal/depth/id/curvature/deviation passes, per-part materials, visual
   analysis (`atta/vision.py`), analytic STEP via `build123d`/OCCT, and OCCT
   HLR / `mesh_hlr` 2D DXF & SVG engineering drawings.

5. **Text-to-CAD verification & editing (done in `v1.2.3beta`).**
   3D metrology (SIR, DangEL, FluxEE), `probe.compare_meshes_3d`,
   `constraints.mesh_agreement`, `patch_spec` / `preflight_spec`, and
   `design.stability`.

6. **Blank-slate kernel, 4-channel perception & `ATTA-SEED v1` (done in `v1.3.1beta`).**
   Removed hard-coded recipe bias from core (`0` built-in recipes), migrated all
   46 legacy recipes + 4 `macro` genes + 2 SE(3) `assembly` seeds into the
   bundled local CAS hub (`seeds/`, 52 seeds) behind **`atta_seed`**, and
   shipped pure-NumPy 4-channel non-visual perception (SEM/X-Ray CT, BVH
   radar/cavity sonar/FFT symmetry, tri-axis pheromone Reeb skeleton, assembly
   perception). See [RELEASE-1.3.1beta.md](RELEASE-1.3.1beta.md).

## Phase 4 — `sculpt-prism`: true Quad SubD, sparse SDF sculpting & micro-perception (`v1.3.2beta`, done)

7. **QuadMesh, DeRose Semi-Sharp SubD & Spline Surfaces (done).**
   `QuadMesh` + DeRose-Kass-Truong (1998) `catmull_clark_quad` (`subd_cage`),
   Bicubic Hermite `coons`, cubic `gordon`, guide-rail `loft_spline`,
   2D-blueprint `curve_network`, curvature-adaptive NURBS, and `stitch_patches`
   (**77** total pure geometry ops).

8. **Scheme 4 Local ROI Sparse SDF Sculpting, Micro-Perception & QuadAsset (done).**
   8×8×8 `SparseBrickSDF` narrow-band sculpting with `freeze_ports` Wendland
   keepout, semantic `tag` smooth weight diffusion, batched SVD Hermite QEF Dual
   Contouring, STM contact microscope, 3D laser curvature comb, 50ms headless
   MatCap/Zebra optical scanner, 2.5D surface sculpting canvas, and unified
   `QuadAsset` + Blender OpenVDB/QuadriFlow `refine_quad` with mandatory
   `roundtrip_verify` behind **`atta_sculpt`**. See
   [RELEASE-1.3.2beta.md](RELEASE-1.3.2beta.md).

## Phase 5 — `gauss-core`: zero-Blender modular core & 4-tool progressive MCP (`v1.3.5beta`, done)

9. **Zero-Blender Native Core (`atta/core/`).**
   Replaced the ~3,900-line `engine.py` monolith with modular `atta/core/`
   (`kernel.py`, `export.py`, `preview.py`, `bevel_policy.py`, `registry.py`) and
   a <300-line thin compatibility facade in `engine.py`. Native `.glb`/`.3mf`/`.stl`/`.obj`
   export + `native_numpy` PNG previews (`quad`, `zebra`, `curvature`, `normal`,
   `depth`, `matcap`) run with zero Blender; `blender_studio` is strictly lazy and optional.
10. **4-Tool Progressive MCP & 7 Decoupled Lego Modules (`atta/modules/`).**
    Compressed default `--profile core` to 4 tools (`atta_model`, `atta_inspect`,
    `atta_deliver`, `atta_module`, <4,200 schema chars, zero leaked heavy imports),
    added `capabilities.tools.listChanged = True` + live `notifications/tools/list_changed`,
    enforced the No-Mesh-Bevel Iron Law, and shipped `llms.txt`, `SKILL.md`, and 8
    on-demand module skills (`atta/skills/`). See [RELEASE-1.3.5beta.md](RELEASE-1.3.5beta.md).

## Phase 6 — `v1.3.6beta` deep kernel algorithmic overhaul (`gauss-core`, done)

11. **Exact BVH, Lie Kinematics, Dual Contouring, Interval/OpenVDB SDF & Merkle DAG (`WP1–WP10`).**
    Replaced nested loops and finite-difference bottlenecks across 8 new internal kernel modules (`bvh`, `_mate_math`, `_constraint_graph`, `_polygons`, `_intrinsic`, `_raster`, `_remesh`, `_interval`) with exact pure-NumPy SAH BVH + Barill winding, analytical sparse CSR SE(3) & 2D sketch solvers, Schaefer–Ju–Warren Manifold Dual Contouring + Schur-KKT TPMS + HalfspaceIntersection, conservative interval-arithmetic octree pruning + Russo–Smereka Eikonal & morphological SDF ops, Vector Heat DEM + lock-free `uint64` z-buffer, Garland–Heckbert QEM/Liepa repair, BVH industrial DFM + `structural` section audit, bounded Merkle DAG cache, and $O(F)$ B-Rep history/selectors. See [RELEASE-1.3.6beta.md](RELEASE-1.3.6beta.md).

## Next steps

1. **Performance and caching.** Measure reuse of the Merkle DAG cache across processes and evaluate warm workers for repeated solves.
2. **Materials and finish receipts.** Compare draft and final appearance with material thumbnails and finish differences.
3. **Project workspaces and export bundles.** Package the spec, receipt and manifest from the existing per-project `ATTA_HOME` together.
4. **Host compatibility.** Exercise the same four-tool build, inspection and delivery sequence in live MCP, DSH and HTTP hosts. Compare lazy module calls with direct tools where profiles support them.
5. **Seed sharing.** Explore optional signed sharing once the local `ATTA-SEED v1` protocol settles. Preserve declarative validation and the seed gate.

## Non-goals

* Photoreal portfolio rendering.
* GUI/click automation.
* A separate "creative/aggressive" mode that fabricates measurements.
* Exposing every low-level op as a tool.
* Arbitrary executable Python inside shared seeds.
