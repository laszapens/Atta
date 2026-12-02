# Atta 1.3.2beta (`sculpt-prism`) Python SDK Quick Reference

> Designed for agent scripts and Python pipelines importing `atta` directly (e.g. complex multi-part assemblies, procedural sculpting, custom Blender/Cycles pipelines).

## 0. Critical Conventions & Gotchas (Read First!)

| Topic | Rule / Exact Name | Common Pitfall |
|---|---|---|
| **Units (Low-level Python API)** | **`metres` + `degrees`**, `+Z` up | `atta.primitives`, `atta.sculpt`, `atta.surfaces`, `atta.quadmesh`, `atta.quad_pipeline`, `atta.blender.runtime` ALL take **metres**. |
| **Units (Engine / Spec v3 / MCP)** | **`mm` + `degrees`**, `+Z` up | `atta.engine.*`, `atta.features.evaluate(..., units="mm")`, and `atta_sculpt` MCP convert `mm -> m` at the boundary. |
| **Watertight check** | `mesh.is_watertight` or `mesh.topology()["closed"]` | `topology()` returns key **`"closed"`**, NOT `"watertight"`. |
| **Self-intersection check** | `metrology.measure(mesh, self_intersect=True)` | Keyword is **`self_intersect`** (returns `res["self_intersection"]["self_intersection_ratio"]`). |
| **Blender runtime import** | `import importlib; rt = importlib.import_module("atta.blender.runtime")` or `from atta.blender import available, refine_quad` | `from atta.blender import runtime` imports the **function** `runtime()`, not the submodule! |
| **QuadMesh sidecar** | `qm = mesh.meta.get("_quadmesh")` | `subd_cage`, `loft_spline(..., return_quad=True)`, and `sculpt_mesh_roi` attach a `QuadMesh` under private key `"_quadmesh"`. |

---

## 1. Core Geometry, Booleans & Metrology (Metres + Degrees)

```python
from atta import mesh as M, primitives as P, boolean as B, metrology, features

# Primitives (metres)
box = P.box((0.04, 0.03, 0.02), center=(0, 0, 0.01), align="center")
cyl = P.cylinder(radius=0.01, height=0.03, center=(0, 0, 0.015), axis="z", segments=64, caps=True)
con = P.cone(r_bottom=0.01, r_top=0.002, height=0.02, center=(0, 0, 0.01), axis="z", segments=64)
sph = P.sphere(radius=0.015, center=(0, 0, 0), segments=64, rings=32)
tor = P.torus(major_radius=0.02, minor_radius=0.004, center=(0, 0, 0), axis="z", seg_major=96, seg_minor=32)

# Exact manifold3d CSG booleans
solid = B.union(box, cyl)
cut   = B.difference(solid, sph)
inter = B.intersection(box, sph)

# Mesh transforms & helpers
m2 = solid.transform(translate=(0.01, 0, 0), rotate_deg=(0, 0, 45), scale=(1.2, 1.0, 0.8), pivot=(0, 0, 0))
m_all = M.concat([box, cyl])
m_ok  = M.oriented(M.weld(m_all, tol=1e-9))

# Topology & Metrology
topo = solid.topology()
# Exact keys: n_vertices, n_tris, n_edges, boundary_edges, non_manifold_edges,
#             inconsistent_winding_edges, euler, n_components, genus, closed, degenerate_faces, empty
assert solid.is_watertight and topo["closed"] and topo["non_manifold_edges"] == 0
met = metrology.measure(solid, wall=False, dihedral=True, curvature=False, self_intersect=True)
assert met["self_intersection"]["self_intersection_ratio"] == 0.0

# Evaluate a Spec v3 feature graph directly in mm
mesh_from_graph = features.evaluate(graph_list, params={}, units="mm")
```

---

## 2. True QuadMesh, Semi-Sharp SubD & Spline Surfaces (`metres`)

```python
from atta.quadmesh import QuadMesh
from atta import subdiv, surfaces, nurbs

# 1) Semi-sharp Catmull-Clark SubD (DeRose-Kass-Truong 1998 — zero triangulation between levels)
cage = QuadMesh.box_cage((0.06, 0.04, 0.03), center=(0, 0, 0.015), creases={(4, 5): 3.0, (5, 6): 3.0})
qm = subdiv.catmull_clark_quad(cage, levels=3)   # preserves quads, creases, UVs, weights, face_tags
qm = qm.compute_box_uv(tile_m=0.05)
tri_mesh = qm.to_tri_mesh(keep_quad_meta=True)
qm.export_obj("out/subd_quad.obj")               # real 4-vert f lines + vt + g <face_tag>

# 2) Smooth Spline Loft with optional 3D guide rails (ideal for limbs, antennae, mandibles, shells)
qm_loft = surfaces.loft_spline(
    rings,                     # list of (K, 3) rings in metres
    samples_per_seg=4,
    closed_ring=True,
    caps=True,
    guide_rails=None,          # optional list of 3D rail polylines
    tension=0.0,               # 0.0 = Catmull-Rom, >0 = tighter cardinal spline
    return_quad=True,          # True -> QuadMesh, False -> Mesh
)

# 3) Bicubic Hermite Coons, Cubic Gordon & 2D Multi-View Curve Network
qm_coons = surfaces.coons([c_u0, c_u1, c_v0, c_v1], u_samples=32, v_samples=32, return_quad=True)
qm_gord  = surfaces.gordon(u_curves, v_curves, u_samples=32, v_samples=32, interpolation="cubic", return_quad=True)
shell    = surfaces.curve_network_surface(views={"front": {...}, "top": {...}}, u_samples=32, v_samples=32, thickness=0.002)

# 4) Curvature-adaptive NURBS tessellation + multi-patch G1 stitching
patch_mesh = nurbs.tessellate(nurbs_surf, tolerance=5e-5, adaptive=True)
stitched, stitch_report = nurbs.stitch_nurbs_patches([patch_a, patch_b], tol=1e-5, g1_angle_tol_deg=5.0)
```

---

## 3. Scheme 4 Sparse Narrow-Band SDF Sculpting (`atta.sculpt`, `metres`)

### High-Level Pipeline
```python
from atta import sculpt as S

res = S.sculpt_mesh_roi(
    base_mesh,
    ops,                             # list of brush dicts (metres), see table below
    voxel_size=0.0005,               # e.g. 0.5 mm voxels (metres)
    roi_bbox=None,                   # optional [[xmin,ymin,zmin],[xmax,ymax,zmax]] for local stitch
    freeze_ports=[{                  # optional Wendland C2 port protection keepouts
        "id": "neck_joint",
        "origin": [0.0, 0.0, 0.0],
        "axis": [0.0, 0.0, 1.0],
        "radius": 0.004,
        "height": 0.004,
        "falloff": 0.002,
    }],
    freeze_boxes=None,               # [{"min":[...], "max":[...], "falloff": ...}]
    freeze_spheres=None,             # [{"center":[...], "radius": ..., "falloff": ...}]
    qef_lambda=0.05,                 # crossing-normalized QEF Tikhonov damping
    sharp_angle_deg=35.0,            # dihedral crease threshold (deg)
    clamp_margin=0.0,                # 0.0 = safe 1% inner cell clamp (prevents narrow-groove self-intersections)
    post_smooth_iters=2,             # feature-preserving pure tangential fairing (0 disables; erases voxel staircasing)
    reproject_sdf=False,             # True only if explicit trilinear SDF Newton snap is desired
    base_tag="mesosoma_body",        # base semantic tag for weight diffusion & OBJ face groups
    band_voxels=3,                   # narrow-band half-width in voxels (2..12)
    max_bricks=16000,                # 8x8x8 sparse brick cap (up to 65536)
    input_meshes={"spine_mesh": sp}, # optional dict for target={"mesh_ref": "spine_mesh"}
    port_tol_m=5e-4,
)
tri_mesh  = res["mesh"]              # watertight closed Mesh
quad_mesh = res["quad_mesh"]         # all-quad QuadMesh with creases, weights & face_tags
drift     = res["port_drift"]        # {"passed": bool, "max_drift_mm": float, "ports": [...]}
```

### Exact Sculpt Brush Parameter Reference (all lengths in **metres** in Python API; **mm** in Spec v3 / MCP)

Every op also accepts optional **`"tag"`** (alias `"label"` / `"weight_name"`):
- For **`smooth_union` / `union`**: computes the exact $C^1$ smooth-min blend weight $w \in [0, 1]$ across the fillet transition, attenuates existing tags by $(1 - w)$, and writes smooth vertex weights into `quad_mesh.weights[tag]` + `quad_mesh.weights[base_tag]` + dominant `quad_mesh.face_tags` (and `g <tag>` groups in `.obj`!).
- For **brushes (`curve_carve`, `clay_blob`, `pinch_crease`, `procedural_micro`, `relief_2d`, `smooth_subtract`)**: paints normalized brush influence weight in `[0, 1]` into `quad_mesh.weights[tag]`.

| `op` | Required Keys | Optional Keys & Defaults |
|---|---|---|
| `smooth_union` / `smooth_subtract` / `smooth_intersect` / `union` / `subtract` / `intersect` | `target` (or flat primitive keys) | `blend` (alias `k`, `smooth_radius`, default `max(3*h, 0.002)` for `smooth_*`), `tag` |
| **`target` primitive shapes** | `primitive` (or `shape`/`kind`) or `mesh_ref` | `"sphere"` (`center`, `radius`); `"box"` (`center`, `size`, `round`); `"cylinder"` (`center`, `radius`, `height`, `axis`); `"capsule"` (`a`, `b`, `radius`); `"torus"` (`center`, `major_radius`, `minor_radius`, `axis`); `"cone"` (`center`, `r_bottom`, `r_top`, `height`); `{"mesh_ref": "<key_in_input_meshes>"}` |
| `curve_carve` / `curve_ridge` | `points` (`K>=2` 3D polyline; Catmull-Rom resampled if `K>=3`) | `width` (`0.004`), `depth` (`0.002`), `profile` (`"v_groove"` \| `"u_groove"` \| `"bevel"` \| `"smooth"`), `taper_start` (`0.1`), `taper_end` (`0.1`), `samples_per_seg` (`10`), `tag` |
| `clay_blob` / `inflate` / `dent` | `center` | `radius` (`0.01`) or `radii` (`[rx, ry, rz]`), `strength` (alias `depth`), `sign` (`+1` add / `-1` dent), `tag` |
| `pinch_crease` | `points` (`K>=2` 3D polyline) | `width` (`0.008`), `strength` (`0.002`), `tag` |
| `local_smooth` | *(none — whole band if unmasked)* | `iterations` (`3`), `strength` (`0.35`, in `0.01..0.5`), `mask` (or inline `center`+`radius`+`falloff` / `bbox` / `normal_dir`+`normal_min_dot`) |
| `procedural_micro` | *(none)* | `pattern` (`"fbm"` \| `"ridged"` \| `"worley"`), `amplitude` (`0.0015`), `wavelength` (`0.008`), `octaves` (`3`), `seed` (`0`), `mask`, `tag` |
| `relief_2d` | `heightmap` (`(H,W)` or `(H,W,3)` VDM array) | `depth` (`0.002`), `mapping` (`"tangent_frame"` \| `"triplanar"`), `origin`, `u_axis`, `v_axis`, `normal`, `size_u` (`0.04`), `size_v`, `normal_depth`, `edge_falloff` (`0.15`), `tile_size` (`0.05`), `tag` |

---

## 4. Scientific Micro-Perception & 2.5D Sculpting Canvas

```python
from atta import perception_micro as PM, canvas2d as C2D

# 1) STM contact microscope (Discrete Exponential Map tangent heightmap, metres in -> mm metrics out)
stm = PM.stm_scan(mesh, center=[0, 0, 0.02], radius=0.015, grid_res=48, reference_mesh=base_mesh, out_png="out/stm.png")

# 2) 3D Laser profile curvature comb + G1/G2 continuity detection
laser = PM.laser_profile(mesh, origin=[0, 0, 0.01], normal=(0, 1, 0), g1_angle_deg=15.0, out_png="out/laser.png")
# Key metrics: laser["fairness_score"], laser["g1_breaks"], laser["g2_spikes"], laser["kappa_max_inv_m"]

# 3) 50 ms pure-NumPy headless optical scanner (MatCap clay + Class-A Zebra + Curvature + Deviation PNGs)
opt = PM.optical_scan(mesh, views=("iso", "front", "top"), modes=("matcap", "zebra", "curvature"), res=512, outdir="out/opt")

# 4) 2.5D STM Surface Canvas (draw 2D strokes/heightmap/VDM -> project back to 3D with port freeze)
exp = C2D.export_stm_canvas(mesh, center=[0, 0, 0.02], radius=0.015, res=256, out_png="out/guide.png", freeze_ports=ports)
strokes = [
    {"op": "polyline", "points": [[-8, 0], [0, 3], [8, 0]], "width_mm": 1.2, "depth": -1.0, "profile": "v"},
    {"op": "noise", "kind": "worley", "scale_mm": 3.0, "depth": 0.4, "seed": 42},
]
sculpted, rep = C2D.apply_canvas_to_mesh(mesh, exp["canvas_spec"], strokes, depth_mm=1.5, mode="mesh", max_edge_mm=0.6, freeze_ports=ports)
```

---

## 5. Unified Quad Asset Pipeline & Blender Semantic Weight Transfer

```python
from atta import quad_pipeline as QP

# Seamless multi-material organic workflow:
# sculpt_field(smooth_union with tag="spines") -> Blender OpenVDB + QuadriFlow -> Vertex Groups in .blend!
qa = QP.build_quad_asset(
    res["mesh"],               # carries _quadmesh with smooth weights {"mesosoma_body": ..., "spines": ...}
    backend="auto",            # "native" (pure headless) | "blender" (OpenVDB + QuadriFlow) | "auto"
    refine={
        "voxel_size_m": 0.00025,   # optional OpenVDB voxel remesh (metres)
        "smooth_iters": 2,         # Corrective Smooth iterations
        "subsurf_levels": 0,
        "quadriflow": True,        # sharp-preserving quad retopology
        "target_faces": 2500,
        "preserve_sharp": True,
        "uv_mode": "smart",        # "smart" | "angle" | "box" | "none"
    },
    freeze_ports=freeze_ports,
    exports={"obj": "out/thorax.obj", "glb": "out/thorax.glb", "blend": "out/thorax.blend"},
    name="thorax",
)
# Semantic weights ("spines", "mesosoma_body", ...) are barycentrically transferred via BVHTree across
# OpenVDB + QuadriFlow into real Blender Vertex Groups inside thorax.blend AND into qa["quad_mesh"].weights!
assert qa["roundtrip"]["verdict"] == "pass"
qm_final = qa["quad_mesh"]
qm_final.export_obj("out/thorax_grouped.obj")  # emits real `g mesosoma_body` and `g spines` groups
```

---

## 6. Direct Engine Calls (MM + Degrees, Same Contract as MCP)

If you prefer Spec v3 / `mm` coordinates without manually scaling `1e-3`, call `atta.engine` directly:

```python
from atta import engine

doc = engine.model(spec=my_spec_v3_dict, quality="standard")
mid = doc["model_id"]
scan = engine.sculpt(op="micro_scan", model_id=mid, channels="all", outdir="out/scan")
sc   = engine.sculpt(op="sculpt", model_id=mid, ops=ops_in_mm, voxel_size_mm=0.5, base_tag="body", commit=True, optical=True)
qa   = engine.sculpt(op="quad_asset", model_id=sc["model_id"], backend="blender", refine={"voxel_size_mm": 0.3, "target_faces": 2000})
```
