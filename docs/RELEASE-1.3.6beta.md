# Atta 1.3.6beta Release Notes (`gauss-core`)

**Version**: `1.3.6beta` (Python PEP 440 `1.3.6b0`, Plugin packages `1.3.6-beta.0`, codename `gauss-core`)  
**Default MCP Surface**: 4 Core Tools (`atta_model`, `atta_inspect`, `atta_deliver`, `atta_module`, ~1,000 tokens) + **7 On-Demand Lazy Lego Modules** (`assembly`, `solver`, `sculpt`, `perception`, `seeds`, `design`, `blender_studio`) · **Design Rules**: 10 (incl. `structural`) · **Modular Kernel Helpers**: 8 (`bvh`, `_mate_math`, `_constraint_graph`, `_polygons`, `_intrinsic`, `_raster`, `_remesh`, `_interval`) · **CI Kernel Regression Suite**: 1,101+ tests passing (`ATTA_FAMILIES_STRICT=1`)

---

## Highlights (WP1–WP10 Deep Kernel Overhaul)

Atta `v1.3.6beta` builds directly on the zero-Blender `gauss-core` architecture of `v1.3.5beta`, replacing brute-force loops, finite-difference bottlenecks, and proxy checks across the entire geometry, CAD, SDF, solver, DFM, and perception stack with exact, vectorized, closed-form algorithms while preserving 100% Spec v3, 4-tool MCP, and cold-start guarantees.

### 1. Spatial Acceleration & Winding (`atta/bvh.py`, `atta/metrology.py`, `atta/perception_micro.py`, `atta/perception_radar.py`, `atta/probe.py`)
- **Pure-NumPy 8-Bin SAH `MeshBVH`**: Flat binned-SAH triangle BVH supporting exact closest-point projection, packet raycasting (`raycast_first`, `raycast_all`, `raycast_count`), `max_dist` sphere pruning, and 8×8×8 brick-box culling.
- **Exact Signed Distance & Fast Winding**: 2nd-order Barill Fast Winding Number + Bærentzen–Aanæs angle-weighted pseudonormal exact sign determination (`0 ms` sign resolution on closed manifolds; closest-point accuracy improved from `7.852e-04 m` to `2.711e-20 m`).
- **World-Scale Self-Intersection Fix & Sweep-Line Tomography**: Fixed `[1e6, 1e6, 1e6]` world-coordinate triangle self-intersection precision bug (`0` -> `10/10` pairs detected) and replaced quadratic ray slices with sweep-line tomography (`34.74 ms -> 7.97 ms`, **4.36×**) + edge-ID topological loop chaining.

### 2. SE(3) Assembly Kinematics & 2D Constraint Sketching (`atta/_mate_math.py`, `atta/_constraint_graph.py`, `atta/assembly*.py`, `atta/sketch2d.py`)
- **Analytical Sparse CSR SE(3) Jacobians & Closed-Form Tree FK**: Replaced finite-difference kinematics with exact Lie-algebra Jacobians and closed-form kinematic-tree evaluation (`30,956.28 ms -> 83.27 ms` on `assembly_chain_12`, **371.76×** speedup with 0 nonlinear solver evals on tree chains).
- **IFT Tolerance Analysis & Nullspace Collision Resolution**: Implicit Function Theorem `tolerance_stack` (`3,656.67 ms -> 21.56 ms`, **169.60×**), cached-Manifold `sweep_motion`/`seat_contact`, and nullspace-preserving `resolve_collisions` (`8.50 mm -> 0.00 mm` residual).
- **21-Constraint Analytical 2D Sketch Solver**: Sparse CSR Jacobian + damped Gauss-Newton fast-path in `sketch2d.py` (`77.20 ms -> 2.63 ms` on 16-gon, **29.35×**), fixing 4 loop-extraction and arc-winding bugs.

### 3. SDF Sculpting, Manifold Dual Contouring, Interval Pruning & OpenVDB Level-Set Ops (`atta/_interval.py`, `atta/fieldtree.py`, `atta/sculpt.py`, `atta/sdfkit.py`, `atta/families/offset_ops.py`)
- **Schaefer–Ju–Warren 256-Case Manifold Dual Contouring**: Fixed 4th-order Tikhonov QEF collapse + exact active-set box-constrained QP vertex placement (`838.83 ms -> 163.06 ms`, **5.14×**; `non_manifold_edges` reduced from `63 -> 0` on benchmark, closed watertight extraction).
- **Convex Offset & Schur-KKT TPMS**: Exact `scipy.spatial.HalfspaceIntersection` (`529.49 ms -> 1.32 ms`, **401.13×**) and active-mask closed-form Schur-KKT closest-point TPMS (`113.23 ms -> 6.61 ms`, **17.13×**; `1.370e-15 m` accuracy).
- **Conservative Interval Arithmetic Octree Pruning (`atta/_interval.py`, `atta/fieldtree.py`)**: `libfive`/`Fidget`-inspired vectorized interval evaluator across all 14+ implicit ops + 2-level coarse-to-fine block culling (`384.64 ms -> 44.91 ms`, **8.57×** speedup; `93.99%–99.24%` samples pruned) preserving **byte-identical** vertices, faces, and hashes vs dense sampling.
- **OpenVDB-Inspired Narrow-Band Eikonal & Morphological Ops (`atta/sculpt.py`)**: Vectorized sparse-brick halo Russo–Smereka (2000) subcell-fix Godunov Eikonal `reinitialize_sdf` (gradient error `8.9824 -> 0.0291` in 6 iterations, `< 0.04` voxel drift), multi-step `morph_offset`, `morph_open`, `morph_close`, and `mean_curvature_smooth`, all respecting `FreezeMask`.

### 4. Surfaces, Subdivision, NURBS & Curves (`atta/_polygons.py`, `atta/subdiv.py`, `atta/nurbs.py`, `atta/surfaces.py`, `atta/curves.py`, `atta/sweepkit.py`)
- **Sparse-Matrix Subdivision & Unified Ear Clipper**: CSR sparse-matrix Catmull-Clark/Loop subdivision (`73.39 ms -> 19.62 ms`, **3.74×**) with fractional semi-sharp creases, plus unified $O(n\cdot r)$ ear-clipper (`_polygons.py`).
- **Separable Homogeneous NURBS & Gordon/Coons/RMF**: Analytic 2nd derivatives, Boehm knot insertion, Newton point inversion, conformal T-junction/periodic seam stitching (`52.81 ms -> 13.37 ms`, **3.95×**), Piegl–Tiller compatible `surfaces.gordon` (error `0.4874 m -> 9.019e-16 m`), Adini Coons twists, miter-compensated `thicken` (90° corner ratio `0.4472 -> 1.0000`), and Wang (2008) double-reflection RMF curves & sweeps.

### 5. Non-Visual Perception, Native Rasterizer & Mesh Repair (`atta/_intrinsic.py`, `atta/_raster.py`, `atta/_remesh.py`, `atta/perception*.py`, `atta/core/preview.py`, `atta/repair.py`, `atta/canvas2d.py`)
- **Vector Heat Method & Geodesic Fix**: Geodesic logarithmic DEM via Vector Heat Method (`549.03 ms -> 198.40 ms`, **2.77×**) and fixed 2× interior edge-weight doubling in `perception_pheromone.py` (`219.27 mm -> 109.64 mm`, `tortuosity 2.754 -> 1.377`).
- **Lock-Free Zero-SciPy Native Preview**: `uint64` bit-packed atomic z-buffer in `_raster.py` + reduced allocations (`137.84 ms -> 54.79 ms`, **2.52×**) producing byte-identical diagnostic PNGs with zero SciPy imports.
- **Industrial Mesh Repair (`_remesh.py`, `repair.py`)**: Garland–Heckbert QEM decimation (`method="qem"`), Liepa dynamic-programming minimal-area hole filling, and Botsch–Kobbelt isotropic remeshing.

### 6. Inverse Solver & Multi-Objective Pareto (`atta/solve.py`)
- Fixed 5 critical bugs in `solve.py` (including `_pareto_front` anti-Pareto sign inversion, `_residual_vector` zero gradient outside unit box, `_cobyla_polish` falsy `0.0` & equality handling, `_slsqp_polish` L1 penalty, and `solve_expressions` AST/integer rounding).
- Added standardized analytical-gradient TPS/RBF + L-BFGS-B CEI and vectorized NSGA-II (`97.75 ms -> 9.19 ms`, **10.64×**).

### 7. BVH Industrial DFM & Structural Weak-Section Audit (`atta/design.py`, `atta/modules/design.py`)
- **`printability`**: Excludes build-plate contact faces from overhang area and detects 1-ring local-minimum **unsupported floating islands**.
- **`moldability`**: Bidirectional `MeshBVH` pull-axis (`pull_axis`) raycast undercut detection alongside exact draft-angle histograms.
- **`machinability`**: Signed concave vs convex dihedral classification (no longer misclassifies convex outer box corners) + `3axis` / `3+2` / `6axis` `MeshBVH` spindle accessibility raycasting.
- **`structural` (New 10th Rule)**: Vectorized cross-sectional slicing along dominant axis computing exact area $A(s)$, centroid, second moments $I_{uu}, I_{vv}, J$, area/inertia bottleneck ratios, Euler slenderness $L/r_g$, and concave stress risers. Zero SciPy required across all 4 rules.

### 8. Incremental Merkle DAG Cache & B-Rep TNP Selectors (`atta/features.py`, `atta/brep.py`)
- **Merkle Feature-DAG Cache**: Thread-safe bounded 256-entry / 128 MiB LRU cache in `atta/features.py` (`clear_dag_cache()`, `dag_cache_stats()`, `use_cache=True`) achieving **5.85×–6.10×** speedup on parametric sweeps with defensive-copy isolation and bit-for-bit identical `Mesh.hash()`.
- **$O(F)$ Indexed B-Rep History & Analytic Selectors (`atta/brep.py`)**: Indexed face tracking + spatially bucketed geometric fallback (16-hole patterned B-Rep build in `0.056 s`), generated fillet/chamfer face tracking, and industrial selectors `concave`, `convex`, `not_on_face`, `length_min`, `length_max`, and `exclude` (with recursive model-unit scaling).

---

## Verified Benchmark Summary (`v1.3.5beta` `17cbfb4` vs `v1.3.6beta` `3ca4d68`)

| Metric / Probe | `v1.3.5beta` Baseline | `v1.3.6beta` Optimized | Delta / Speedup |
|---|---:|---:|---:|
| **8-Dimension Mean Score** | `35.83 / 100` | **`87.08 / 100`** | **`+51.25 pts`** |
| **10 Mathematical Audit Probes** | `1 / 10 PASS` | **`10 / 10 PASS`** | **All 10 pass** |
| **Cold-Start `import atta`** | `23.64 ms` | **`17.98 ms`** | **1.31×** |
| `halfspace_hull_60` | `529.49 ms` | **`1.32 ms`** | **401.13×** |
| `assembly_chain_12` | `30,956.28 ms` | **`83.27 ms`** | **371.76×** |
| `tolerance_stack_mc20` | `3,656.67 ms` | **`21.56 ms`** | **169.60×** |
| `sketch2d_16gon` | `77.20 ms` | **`2.63 ms`** | **29.35×** |
| `tpms_sheet_64` | `113.23 ms` | **`6.61 ms`** | **17.13×** |
| `solve_pareto` | `97.75 ms` | **`9.19 ms`** | **10.64×** |
| `fieldtree_interval_pruning` | `384.64 ms` | **`44.91 ms`** | **8.57×** (`93.99%` pruned) |
| `sculpt_mesh_to_sdf` | `1,604.90 ms` | **`206.86 ms`** | **7.76×** |
| `features_dag_5x_sweep` | `262.30 ms` | **`44.83 ms`** | **5.85×** |
| `sculpt_dual_contour` | `838.83 ms` | **`163.06 ms`** | **5.14×** |

- **CI + Regression Verification**: **1,101 passed, 2 skipped (Blender-optional), 0 failed** across 51 Python test suites (`ATTA_FAMILIES_STRICT=1`), plus full Node DSH plugin smoke suite & `npm pack` check.

---

## Upgrade & Compatibility Notes
- **100% Spec v3 & MCP Compatible**: Existing `atta.spec/v3` JSON graphs, 4-tool core MCP (`atta_model`, `atta_inspect`, `atta_deliver`, `atta_module`), `atta.engine` facade callers, and DSH/Antigravity/ZCode plugins work identically without breaking changes.
- See [`RELEASE-1.3.5beta.md`](RELEASE-1.3.5beta.md) and [`HANDOFF_ATTA_1.3.5BETA.md`](../HANDOFF_ATTA_1.3.5BETA.md) for the `gauss-core` modular architecture introduced in v1.3.5beta.
