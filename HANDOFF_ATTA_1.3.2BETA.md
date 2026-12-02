# Atta `1.3.2beta` (`sculpt-prism`) Architecture & Developer Handoff

> Technical handoff summarizing the `1.3.2beta` (`sculpt-prism`) architecture upgrading Atta with **true Quad SubD + semi-sharp creases**, **smooth spline & 2D-blueprint freeform surfaces**, **Scheme 4 local ROI sparse narrow-band SDF sculpting + Hermite QEF Dual Contouring**, **scientific micro-perception (STM microscope, laser curvature comb, 50ms headless MatCap/Zebra optical scanner)**, **2.5D surface sculpting canvas**, and **unified QuadAsset production with Blender 5.2.3 OpenVDB/QuadriFlow round-trip ruler verification**.

---

## 1. Environment & Core Design Invariants

- **Version**: `1.3.2beta` (`codename: "sculpt-prism"`, [atta/version.py](atta/version.py); [pyproject.toml](pyproject.toml) PEP 440 `1.3.2b0`; plugins `1.3.2-beta.0`)
- **Minimal Core Dependencies (Python >= 3.10)**: `numpy`, `scipy`, `trimesh`, `manifold3d`, `pillow` (`pytest` for tests). Zero heavy hard dependencies (`bpy`, `openvdb`, `open3d`, `torch`, `build123d` remain optional or isolated inside `atta/blender/`).
- **Ruler / Authoring Separation**:
  - `atta.mesh.Mesh` remains strictly pure `(M, 3)` triangles for exact, unambiguous metrology, `manifold3d` booleans, 4-channel perception, SE(3) assembly, and `canonical_hash`.
  - `atta.quadmesh.QuadMesh` carries true quads/n-gons, DeRose-Kass-Truong (1998) semi-sharp creases, vertex weight maps (`atta_freeze_ports`), corner UVs, and semantic `face_tags`.
- **Blank-Slate Kernel Invariant**: `len(recipes.all_recipes()) == 0`; **77 pure geometry ops**, **20 assembly mates** (`atta_assembly`), **15 MCP geometry tools** (including `atta_assembly`, `atta_seed`, and `atta_sculpt`), **52 bundled local ATTA-SEED v1 seeds**.

---

## 2. Major Upgrades (vs `1.3.1beta`)

### A. True QuadMesh, DeRose Semi-Sharp SubD & Spline Freeform Surfaces
| File | Capabilities |
| :--- | :--- |
| [atta/quadmesh.py](atta/quadmesh.py) | `QuadMesh` dataclass (`verts`, quad/n-gon `faces`, semi-sharp `creases`, `vertex_creases`, named `weights`, corner `uvs`/`uv_faces`, `face_tags`), greedy coplanar/convex tri-to-quad pairing (`from_tri_mesh`), box UV generation, real Quad `.obj` export, `cKDTree` IDW weight transfer. |
| [atta/subdiv.py](atta/subdiv.py) | Exact **DeRose-Kass-Truong (1998)** semi-sharp Catmull-Clark (`catmull_clark_quad`): 100% pure quads across all levels (no intermediate triangulation ripples), smooth/dart/crease/corner vertex stencils, `max(0, w-1)` crease decay, UV & weight interpolation. |
| [atta/surfaces.py](atta/surfaces.py) | Bicubic Hermite `coons` (G1 cross-boundary tangent control), cubic `CubicSpline` transfinite `gordon`, longitudinal Catmull-Rom/Cardinal `loft_spline` with 3D `guide_rails`, and `curve_network_surface` (2D multi-view blueprint curves -> 3D spline surface/shell). |
| [atta/nurbs.py](atta/nurbs.py) | Curvature-adaptive span refinement (`tessellate(..., adaptive=True)`) + `stitch_nurbs_patches()` multi-patch seam stitching & G1 angle telemetry. |

### B. Scheme 4: Local ROI Sparse Narrow-Band SDF Sculpting Kernel
| File | Capabilities |
| :--- | :--- |
| [atta/sculpt.py](atta/sculpt.py) | 8x8x8 `SparseBrickSDF` narrow-band hash grid (high effective resolution with sparse RAM), exact `mesh_to_sparse_sdf` (Ericson distance + grouped +Z ray parity), `FreezeMask` (Wendland $C^2$ keepout protection for `freeze_ports`/`freeze_boxes`/`freeze_spheres`), 12 declarative brush ops (`smooth_union/subtract/intersect`, `curve_carve/ridge`, `clay_blob/inflate/dent`, `pinch_crease`, `local_smooth`, `procedural_micro` FBM/Ridged/Worley, `relief_2d`) with **sparse semantic `tag` smooth weight diffusion** across `smooth_union` fillets and brush masks, **crossing-normalized batched 3x3 SVD Hermite QEF Dual Contouring** (`dual_contour_extract`, safe inner cell clamp, anti-fold quad triangulation, feature-preserving pure tangential fairing erasing voxel staircasing with zero shrinkage, emitting 100% quads + sharp creases + `weights` + `face_tags` + watertight manifold `Mesh`), local ROI watertight stitching (`sculpt_mesh_roi`), and exact `port_drift_check`. |

### C. Scientific Micro-Perception & 2.5D Surface Sculpting Canvas
| File | Capabilities |
| :--- | :--- |
| [atta/perception_micro.py](atta/perception_micro.py) | **STM/AFM Contact Microscope** (`stm_scan` via Schmidt et al. SIGGRAPH 2006 Discrete Exponential Maps + parallel transport + zero-shrinkage Taubin/biharmonic baseline), **3D Laser Line Profilometer & Curvature Comb** (`laser_profile`: Menger curvature `kappa(s)`, `dk/ds`, G1 breaks, G2 spikes, `fairness_score` + comb PNG), and **50ms Headless Optical Scanner** (`optical_scan`: pure-NumPy vectorized z-buffer MatCap clay, Class-A Zebra reflection stripes, curvature & deviation PNGs auto-streamed to MCP). |
| [atta/canvas2d.py](atta/canvas2d.py) | `export_stm_canvas` (calibrated 2D mm guide PNG with red-hatched `freeze_ports`), `rasterize_2d_strokes` (vector `line`/`polyline`/`arc`/`circle`/`rect`/`polygon`/`noise`), and `apply_canvas_to_mesh` (crack-free 1-2-3 Red-Green ROI local subdivision + heightmap/RGB VDM projection with zero port drift, supporting `mode="mesh"` and `mode="sdf"`). |

### D. Unified QuadAsset Pipeline, Blender 5.2.3 Round-Trip & 15th MCP Tool `atta_sculpt`
| File | Capabilities |
| :--- | :--- |
| [atta/quad_pipeline.py](atta/quad_pipeline.py) | `build_quad_asset` (`backend="auto"|"native"|"blender"`) + mandatory `roundtrip_verify` (3D Hausdorff/Chamfer/IoU + Port Drift Guard + watertight topology check). |
| [atta/blender/worker.py](atta/blender/worker.py) & [atta/blender/runtime.py](atta/blender/runtime.py) | Headless `refine_quad` op: OpenVDB Voxel Remesh, Corrective Smooth, OpenSubdiv Subsurf, sharp-preserving QuadriFlow Remesh (with honest fallback), Smart/Angle UV unwrap, `atta_freeze_ports` Vertex Group BVH surface snap, **barycentric BVH semantic Vertex Group transfer** across retopology, and real Quad `.obj`/`.glb`/`.blend` export. |
| [atta/families/surface_sculpt_ops.py](atta/families/surface_sculpt_ops.py) | 7 new blank-slate Spec v3 graph ops (`subd_cage`, `loft_spline`, `curve_network`, `stitch_patches`, `sculpt_field`, `canvas_sculpt`, `surface_displace`) -> **77 total pure geometry ops**. |
| [atta/engine.py](atta/engine.py) & [atta/agent/tools.py](atta/agent/tools.py) | 15th MCP tool **`atta_sculpt`** (`sculpt` / `canvas_export` / `canvas_apply` / `micro_scan` / `quad_asset`) + `_jsonable` private-key filtering + cached sculpted asset workspace persistence. |
| [docs/PYTHON_SDK.md](docs/PYTHON_SDK.md) & [atta/mesh.py](atta/mesh.py) | Direct Python SDK cheat sheet for multi-part script workflows (metre/mm boundaries, all `sculpt` brush schemas, semantic `tag` diffusion, `refine_quad`) + `Mesh.is_watertight` convenience property. |

---

## 3. Verification Commands

```bash
# Python full suite (all 1.3.1beta + 1.3.2beta suites)
ATTA_FAMILIES_STRICT=1 pytest tests -q --tb=short

# Node DSH plugin smoke suite
node plugin/test/smoke.mjs
```
