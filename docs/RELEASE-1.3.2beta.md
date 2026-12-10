# Atta 1.3.2beta Release Notes (`sculpt-prism`)

**Version**: `1.3.2beta` (Python `1.3.2b0`, Plugin packages `1.3.2-beta.0`)  
**Tools**: 15 (`atta_doctor` .. `atta_assembly`, `atta_seed`, `atta_sculpt`) · **Geometry Ops**: 77 · **Assembly Mates**: 20 · **2D Sketch Constraints**: 21 · **Materials**: 53 · **Built-in Recipes**: 0 (blank-slate kernel) · **Bundled Local Seeds**: 52 (`seeds/`)

---

## Highlights

### 1. True `QuadMesh`, DeRose Semi-Sharp SubD & Spline Freeform Surfaces
- **Ruler / Authoring Separation (`atta/quadmesh.py`)**: Keeps `atta.mesh.Mesh` strictly pure `(M, 3)` triangles for unambiguous metrology, `manifold3d` booleans, and `canonical_hash`, while adding `QuadMesh` carrying true quads/n-gons, DeRose-Kass-Truong (1998) semi-sharp creases, vertex weight maps (`atta_freeze_ports`, semantic tags), corner UVs, `face_tags`, greedy coplanar/convex tri-to-quad pairing, box UV generation, real Quad `.obj` export, and `cKDTree` IDW weight transfer.
- **Exact Semi-Sharp Catmull-Clark SubD (`atta/subdiv.py`)**: `catmull_clark_quad` outputs 100% pure quads across all subdivision levels with smooth/dart/crease/corner stencils, `max(0, w - 1)` crease decay, and UV/weight interpolation — exposed as graph op `subd_cage`.
- **Smooth Spline & Multi-View Surfaces (`atta/surfaces.py`, `atta/nurbs.py`)**: Bicubic Hermite `coons` with G1 cross-boundary tangents, cubic spline transfinite `gordon`, longitudinal Catmull-Rom/Cardinal `loft_spline` with 3D `guide_rails`, 2D-blueprint `curve_network_surface` (`curve_network`), curvature-adaptive NURBS tessellation (`tessellate(..., adaptive=True)`), and multi-patch seam stitching with G1 angle telemetry (`stitch_nurbs_patches` / `stitch_patches`).
- **7 New Pure Geometry Ops (`atta/families/surface_sculpt_ops.py`)**: `subd_cage`, `loft_spline`, `curve_network`, `stitch_patches`, `sculpt_field`, `canvas_sculpt`, `surface_displace` (**77** total pure geometry ops).

### 2. Scheme 4: Local ROI 8×8×8 Sparse Narrow-Band SDF Sculpting (`atta/sculpt.py`)
- **`SparseBrickSDF` & `FreezeMask`**: High effective resolution in sparse RAM (`8×8×8` narrow-band bricks), exact Ericson + grouped `+Z` ray-parity `mesh_to_sparse_sdf`, and Wendland $C^2$ keepout protection for `freeze_ports` / `freeze_boxes` / `freeze_spheres`.
- **12 Declarative Sculpting Brushes + Semantic Tag Weight Diffusion**: `smooth_union` / `smooth_subtract` / `smooth_intersect`, `curve_carve` / `curve_ridge`, `clay_blob` / `inflate` / `dent`, `pinch_crease`, `local_smooth`, `procedural_micro` (FBM / Ridged / Worley), and `relief_2d`, with sparse semantic `tag` smooth weight diffusion across fillets and brush masks.
- **Hermite QEF Dual Contouring & Local ROI Stitching**: Crossing-normalized batched 3×3 SVD QEF extraction (`dual_contour_extract`) with safe inner-cell clamp, anti-fold quad triangulation, feature-preserving pure tangential fairing (erasing voxel staircasing without shrinkage), watertight ROI stitching (`sculpt_mesh_roi`), and exact `port_drift_check`.

### 3. Scientific Micro-Perception & 2.5D Surface Sculpting Canvas
- **Micro-Perception (`atta/perception_micro.py`)**:
  - **STM/AFM Contact Microscope (`stm_scan`)**: Schmidt et al. (SIGGRAPH 2006) Discrete Exponential Maps + parallel transport + zero-shrinkage Taubin/biharmonic baseline.
  - **3D Laser Profilometer & Curvature Comb (`laser_profile`)**: Menger curvature $\kappa(s)$, $d\kappa/ds$, G1 break and G2 spike detection, `fairness_score`, and curvature-comb PNG.
  - **50ms Headless Optical Scanner (`optical_scan`)**: Pure-NumPy vectorized z-buffer MatCap clay, Class-A Zebra reflection stripes, curvature, and deviation PNGs without starting Blender.
- **2.5D Surface Sculpting Canvas (`atta/canvas2d.py`)**: Calibrated 2D mm guide PNG with red-hatched `freeze_ports` (`export_stm_canvas`), vector stroke rasterization (`rasterize_2d_strokes`), and crack-free 1-2-3 Red-Green ROI local subdivision + heightmap/RGB VDM projection (`apply_canvas_to_mesh`) supporting `mode="mesh"` and `mode="sdf"`.

### 4. Unified `QuadAsset` Pipeline, Blender `refine_quad` & 15th MCP Tool `atta_sculpt`
- **`atta/quad_pipeline.py` & `atta/blender/worker.py`**: `build_quad_asset` (`backend="auto"|"native"|"blender"`) drives headless Blender `refine_quad` (OpenVDB Voxel Remesh, Corrective Smooth, OpenSubdiv Subsurf, QuadriFlow Remesh with honest fallback, Smart/Angle UV unwrap, `atta_freeze_ports` BVH snap, barycentric semantic Vertex Group transfer, real Quad `.obj`/`.glb`/`.blend` export) and enforces mandatory `roundtrip_verify` (3D Hausdorff/Chamfer/IoU + Port Drift Guard + watertight topology).
- **15th MCP Tool `atta_sculpt`**: Exposes `sculpt`, `canvas_export`, `canvas_apply`, `micro_scan`, and `quad_asset` through MCP, HTTP, Antigravity, ZCode, and DSH.
- **Direct Python SDK Reference**: Added [docs/PYTHON_SDK.md](PYTHON_SDK.md) and `Mesh.is_watertight`.

---

## Dependency & Portability Notes
- Core dependencies remain minimal (**Python ≥ 3.10**: `numpy`, `scipy`, `trimesh`, `manifold3d`, `pillow`).
- No heavy hard dependencies (`bpy`, `openvdb`, `open3d`, `torch`, `build123d`, `ezdxf` remain optional or strictly isolated inside `atta/blender/`).
- See [HANDOFF_ATTA_1.3.2BETA.md](../HANDOFF_ATTA_1.3.2BETA.md) for the full developer handoff and verification commands.
