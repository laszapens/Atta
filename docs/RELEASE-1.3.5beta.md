# Atta 1.3.5beta Release Notes (`gauss-core`)

**Version**: `1.3.5beta` (Python PEP 440 `1.3.5b0`, Plugin packages `1.3.5-beta.0`, codename `gauss-core`)  
**Default MCP Surface**: 4 Core Tools (`atta_model`, `atta_inspect`, `atta_deliver`, `atta_module`, ~1,000 tokens) + **7 On-Demand Lazy Lego Modules** (`assembly`, `solver`, `sculpt`, `perception`, `seeds`, `design`, `blender_studio`) · **Geometry Ops**: 77 · **Assembly Mates**: 20 · **2D Sketch Constraints**: 21 · **Materials**: 53 · **Built-in Recipes**: 0 (blank-slate kernel) · **Bundled Local Seeds**: 52 (`seeds/`)

---

## Highlights

### 1. Zero-Blender Core (`atta-core`)
- **Native Zero-Blender Delivery (`atta/core/export.py`)**: Export `.glb` (with PBR material colors), pure-Python `.3mf` (OPC XML + mm metadata), `.stl`, and `.obj` natively via `trimesh` without installing or launching Blender. Analytic B-Rep `.step` (optional `build123d`/OCCT) and 2D `.dxf` / `.svg_drawing` remain Blender-free as well.
- **Zero-Blender Native Previews (`atta/core/preview.py`)**: Fast pure-NumPy + Pillow software rasterizer generating `quad` (4-view technical sheet), Class-A `zebra` reflection stripes, `curvature` heatmaps, `normal`, `depth`, and `matcap` clay PNGs in tens of milliseconds — streamed directly to MCP image blocks.
- **Blender Strictly Isolated**: Cinema EEVEE/Cycles renders, `.blend` export, and Blender OpenVDB/QuadriFlow `refine_quad` are now cleanly isolated inside the optional lazy module `atta.modules.blender_studio` (`atta_studio`).

### 2. Progressive 4-Tool MCP Surface & 7 Decoupled Lazy Lego Modules
- **Ultra-Compact Context Footprint (`atta/agent/tools.py`, `atta/agent/mcp.py`)**: The default `core` profile exposes exactly 4 tools (`atta_model`, `atta_inspect`, `atta_deliver`, `atta_module`, < 4,200 JSON chars) with zero eager imports of heavy subsystems.
- **Dynamic Disclosure (`notifications/tools/list_changed`)**: Advertises `capabilities.tools.listChanged = True` and dynamically appends/removes module tool schemas when switching profiles (`core`, `mechanical`, `sculpt`, `studio`, `full`) or enabling individual modules via `atta_module(action="enable"|"profile"|"skill"|"call")`.
- **7 Decoupled Lego Modules (`atta/modules/`)**:
  1. `assembly` (`atta_assembly`): 20 industrial mates, sparse Lie SE(3) solver, `mass_properties`, `sweep_motion`, `tolerance_stack`, `seat_contact`, `resolve_collisions`.
  2. `solver` (`atta_solve`): Inverse parameter solver (`lhs`, `rbf`, `slsqp`, `cobyla`, NSGA-II `pareto`).
  3. `sculpt` (`atta_sculpt`): `QuadMesh`/DeRose SubD, spline/NURBS surfaces, Scheme 4 sparse SDF + `freeze_ports`, 2.5D canvas, STM/laser/optical `micro_scan`, `QuadAsset`.
  4. `perception` (`atta_perceive`): 4-channel non-visual perception (`sem_xray`, BVH `radar`/sonar, tri-axis Reeb `pheromone` skeleton).
  5. `seeds` (`atta_seed`): 52 bundled read-only `ATTA-SEED v1` local seeds (`search`, `inspect`, `sprout`, `eject`, `distill`, `gate`, `stats`).
  6. `design` (`atta_design`): DFM rules (`printability`, `moldability`, `machinability`, `stability`) + `conjure`.
  7. `blender_studio` (`atta_studio`): Optional Blender EEVEE/Cycles studio renders, `.blend` export, and QuadriFlow `refine_quad`.
- **Decoupled Kernel & Thin Facade**: Replaced the ~3,900-line legacy `atta/engine.py` monolith with modular `atta/core/` (`kernel.py`, `export.py`, `preview.py`, `registry.py`, `bevel_policy.py`) and a <300-line thin compatibility facade in `atta/engine.py`, with zero internal modules importing `atta.engine`.

### 3. The No-Mesh-Bevel Iron Law (`atta/core/bevel_policy.py`)
- Generic triangle-mesh beveling (`finish.bevel_mm`) is explicitly skipped in core with structured policy diagnostics (`action: "skipped_in_core"`), eliminating non-manifold edge drift.
- **Hard-Surface Industrial Parts**: Use exact B-Rep `op: "fillet"` / `"chamfer"` with deterministic selectors (`tags`, `common_edge_of`, `on_face`, `parallel`, `kind`, `expect_count`).
- **Organic / Sculpted Parts**: Use continuous SDF transitions (`sdf_blend`, `smooth_union`, `sculpt_field`).

### 4. Agent-First Discoverability (`llms.txt` & Modular Skills)
- Added root [`llms.txt`](../llms.txt), compact [`SKILL.md`](../SKILL.md), and 8 lazy-loaded per-module skills under [`atta/skills/`](../atta/skills/) (`core`, `assembly`, `solver`, `sculpt`, `perception`, `seeds`, `design`, `blender_studio`).

---

## Dependency & Compatibility Notes
- Core dependencies remain minimal (**Python ≥ 3.10**: `numpy`, `scipy`, `trimesh`, `manifold3d`, `pillow`).
- Optional extras: `pip install -e ".[brep]"` (`build123d`/OCCT for analytic STEP), `pip install -e ".[drawing]"` (`ezdxf` for DXF), `pip install -e ".[dev]"` (`pytest`, `jsonschema`).
- Backward-compatible thin facade (`atta.engine`) and legacy `call_tool` dispatch aliases remain intact for existing scripts and DSH plugins.
- See [HANDOFF_ATTA_1.3.5BETA.md](../HANDOFF_ATTA_1.3.5BETA.md) and [V1.3.5_ARCHITECTURE.md](V1.3.5_ARCHITECTURE.md) for full details.
