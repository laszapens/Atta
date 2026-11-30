# Atta 1.3.1beta Release Notes (`blank-slate-monster`)

**Version**: `1.3.1beta` (Python `1.3.1b0`, Plugin packages `1.3.1-beta.0`)  
**Tools**: 14 (`atta_doctor` .. `atta_assembly`, `atta_seed`) · **Geometry Ops**: 70 · **Assembly Mates**: 20 · **2D Sketch Constraints**: 21 · **Materials**: 53 · **Built-in Recipes**: 0 (blank-slate kernel) · **Bundled Local Seeds**: 52 (`seeds/`)

---

## Highlights

### 1. Blank-Slate Kernel + Bundled `ATTA-SEED v1` Local Seed Hub
- **Zero built-in recipes in core (`len(recipes.all_recipes()) == 0`)**: Removes rigid template bias from the modeling kernel while preserving dynamic runtime slots (`recipes.register/unregister/clear`).
- **All 46 legacy v1.2.3beta recipes preserved as pure declarative seeds**: Every single legacy recipe (`product.mug`, `mechanical.gear.involute`, `mechanical.flange`, `lattice.gyroid_slab`, `text.engraved_plate`, etc.) has been converted into zero-RCE declarative JSON templates, gated by the unified 4-stage `seed_gate`, and bundled in [`seeds/`](../seeds/) alongside **4 reusable `macro` feature genes** and **2 SE(3)-mated `assembly` seeds** (52 verified local seeds total, average ~1,005 ASCII chars per self-contained `AS1:...` DNA string).
- **Out-of-the-box offline retrieval**: New tool **`atta_seed`** (`search` / `inspect` / `sprout` / `eject` / `distill` / `gate` / `delete` / `stats` / `rebuild_index`) auto-mounts the bundled read-only `seeds/` hub alongside the user's writable local workspace seed hub. Cloud/remote seed federation is intentionally deferred for further research; v1.3.1beta ships 100% local & offline.
- **Direct `$seed` macro composition**: Any blank-slate feature graph can compose local macro seeds inline via `macros: {"my_boss": {"$seed": "macro.mounting_boss"}}` or `op: "macro", args: {"seed": "..."}`.

### 2. Four-Channel Non-Visual 3D Perception (Pure NumPy/SciPy)
- **SEM & X-Ray CT (`atta/perception_xray.py`)**: Chunked vectorized orthographic A-buffer (~10× faster), SEM edge-depth ASCII + optional `2×4` Unicode Braille edges, Beer-Lambert CT wall thickness and layer count maps, plus multi-part assembly overlap X-Ray.
- **BVH-Accelerated Radar & Sonar (`atta/perception_radar.py`)**: Pure-NumPy wavefront AABB BVH ray tracer (~15× faster on 24k+ tri meshes), event-triggered Z-tomography, 192-ray internal cavity sonar (`solid_core`/`open_cavity`/`sealed_cavity`/`through_passage`), and 96-angle FFT rotational symmetry spectrum (`Cinf`, `C20`, `C24`, ...).
- **Tri-Axis Pheromone Skeleton (`atta/perception_pheromone.py`)**: Fast A-buffer voxelization + 3D EDT inscribed radius + fused Z/X/Y Reeb topology skeletons, bottleneck ranking, and 2-sweep Dijkstra surface geodesic tortuosity.
- **Assembly Perception (`atta/assembly_perception.py`)**: Sonar auto-port discovery (`cavity_center`, `bore_*`), mate-interface radial/axial interference sonar, and floating-part graph diagnostics.

### 3. Declarative Graph Language + 70 Pure Geometry Ops + Native 2D Sketch Solver
- **Control flow in Spec v3**: Topological `vars`, conditional `when` (lossless unary passthrough), declarative `repeat` loops (`union`/`concat`/`difference`, indexed `id[k]`), reusable `macros`, and safe bounded list-comprehension curves (`circle`/`rect`/`regpoly`/`gear2d`/`catmull`/`bezier`/`linspace`).
- **13 new engineering ops (`atta/ops_engineering.py`, 70 total)**: `rounded_box`, `slot`, `slot_cut`, `hole`, `rib`, `boss`, `shell`, `helix`, `gear_solid`, `twist`, `taper`, `bend`, `split_plane`.
- **Native 2D Constraint Sketch Solver (`atta/sketch2d.py`)**: Zero extra dependencies (`point/line/circle/arc`, construction geometry, 21 constraint types, sparse TRF multi-start solve, SVD DOF & leave-one-out conflict attribution, automatic outer/hole loop extraction), wired directly into `extrude`/`revolve`/`sweep` (`args.sketch`) and `atta_spec(op="sketch")`.

### 4. Monster Optimization Solver & 20-Mate Sparse Lie SE(3) Assembly (`atta_assembly`)
- **Solver (`atta/solve.py`)**: Fast algebraic pre-solver, adaptive thin-plate spline RBF surrogate, constrained `slsqp`/`cobyla`, true NSGA-II multi-objective Pareto + knee point extraction, and native closed-loop optimization over blank-slate `kind="graph"` specs including 4-channel perceptual metrics.
- **Assembly (`atta/assembly.py`, `atta/assembly_advanced.py`)**: 20 industrial mates (adding `hinge`, `slider`, `ball_joint`, `cylindrical`, `slot`, `screw`, `rack_pinion`), sparse Lie-algebra SE(3) closed-loop solver (scales beyond 10 free parts; 360° 4-bar linkage residual < 0.01 mm), nested `subassembly` port promotion, and MCP tool **`atta_assembly`** exposing `mass_properties`, `sweep_motion`, `tolerance_stack`, `seat_contact`, and `resolve_collisions`.

---

## Dependency & Portability Notes
- Core geometry, perception, 2D sketch, solving, assembly, and `ATTA-SEED v1` rely strictly on **NumPy + SciPy + Trimesh + Manifold3D + Pillow** (no `bpy` outside `atta/blender/`, no `rtree`/`skimage`/`networkx` hard deps).
- Blender, `build123d` (exact STEP), and `ezdxf` (DXF drawing) remain optional.
