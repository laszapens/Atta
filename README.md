# Atta

<img src="docs/assets/mark.svg" width="88" align="right" alt="Atta mark">

**English | [中文](README.zh-CN.md)**

Atta is a zero-Blender, LLM-native 3D modeling & CAD kernel — built as general-purpose **3D modeling hands for LLMs** across props, characters, stylized assets, spatial scenes, SDF sculpting, and precision manufacturing CAD. You write a model as a declarative JSON Spec v3, Atta builds the geometry in plain Python (`numpy` / `scipy` / `manifold3d` / `trimesh`), measures and verifies it under your chosen `intent` (`manufacture` | `asset` | `scene` | `concept`), renders colored/diagnostic PNGs natively, and exports `.glb` / `.3mf` / `.stl` / `.obj` / `.step` / `.dxf` / `.svg_drawing` / offline `viewer_html` / `.atta-bundle.zip` — all **without Blender**.

**Current release: atta-1.4.0beta (`forma-hands`)** (`1.4.0b0` on the Python side,
`1.4.0-beta.0` for the plugin packages). **4 core MCP tools** (`atta_model`, `atta_inspect`, `atta_deliver`, `atta_module`, ~1,000 schema tokens) + **7 on-demand lazy Lego modules** (`assembly`, `solver`, `sculpt`, `perception`, `seeds`, `design`, `blender_studio`), 0 built-in core recipes (blank-slate kernel), **52 bundled local `ATTA-SEED v1` seeds**, 84 pure geometry ops (incl. declarative Quad/SubD editing & spatial layout), 20 assembly mates, 21 2D sketch constraints, 53 materials, 10 DFM/design rules. **Blender is strictly optional** (isolated in the lazy `blender_studio` module).

New in **1.4.0beta (`forma-hands`)**:
- **Universal 3D Modeling Hands (`intent`, Quad/SubD, Form-to-SDF, Layout & Multi-Material)**: `intent` verification grading (`manufacture` | `asset` | `scene` | `concept`), declarative all-quad `quad_box`/`quad_cylinder`/`quad_grid`/`quad_edit` (9 topological ops + DeRose SubD), expressive posed `skeleton`/`silhouette` -> lossless `reuse_sdf` + `mirror_x`/`paint_tag` sculpting, BVH `place_on`/`scatter_on`/`distribute_along_curve`, and `material_map`/`bake_ao` multi-material `.glb` + `lit` colored previews + colored offline `viewer_html`.
- **Deep Kernel & Protocol Upgrades (`v1.3.6beta`–`v1.3.7beta` foundation)**: Pure-NumPy SAH `MeshBVH` + Barill winding, analytical sparse CSR Lie SE(3) & 2D sketch solvers, Schaefer–Ju–Warren Manifold DC + `libfive` interval octree + OpenVDB Eikonal/morphological SDF ops, persistent L2 disk Merkle DAG cache (`_dag_cache.py`), deterministic multi-process `solver`/`tolerance_stack`, MCP `notifications/progress` + `resources` + `prompts`, HTTP DNS-rebinding/CORS/Bearer security, and workspace `gc`/bundles.

See [RELEASE-1.4.0beta.md](docs/RELEASE-1.4.0beta.md), [RELEASE-1.3.6beta.md](docs/RELEASE-1.3.6beta.md), [RELEASE-1.3.5beta.md](docs/RELEASE-1.3.5beta.md), [HANDOFF_ATTA_1.3.5BETA.md](HANDOFF_ATTA_1.3.5BETA.md), and [V1.3.5_ARCHITECTURE.md](docs/V1.3.5_ARCHITECTURE.md).

## How it works

- **Measure first, render later.** `atta_inspect` returns bbox, volume, topology,
  wall thickness, spatial probes, 3D diffs, and optional `native_numpy` diagnostic PNGs in milliseconds.
- **The spec is the model.** A `model_id` stores how to rebuild the part, not a
  mesh blob. Rebuilding the same Spec v3 gives the same canonical geometry hash.
- **Three verdicts.** `verify` returns `pass`, `degraded` or `fail`, plus a
  receipt. `atta_deliver` only exports `pass` (or `degraded` if you explicitly set `allow_degraded=true`).
- **Errors say how to fix them.** Each error has a `code`, a `path` into the
  spec, and an actionable `fix` hint.
- **Zero-Blender core.** Modeling, metrology, verification, `native_numpy` previews,
  and `.glb`/`.3mf`/`.stl`/`.obj`/`.step`/`.dxf`/`.svg_drawing` export require **no Blender**.
  Only `.blend`, cinema EEVEE/Cycles studio renders, and Blender OpenVDB/QuadriFlow `refine_quad` use the optional lazy `blender_studio` module.
- **No generic mesh bevel.** Hard-surface edges use exact B-Rep `op: "fillet"` / `"chamfer"` (`tags`, `common_edge_of`, `on_face`); organic transitions use SDF blends (`sdf_blend`, `smooth_union`, `sculpt_field`).

## Install

```bash
git clone https://github.com/laszapens/Atta.git atta && cd atta
python3 -m venv .venv && . .venv/bin/activate
pip install -e .
```

Optional extras:

```bash
pip install -e ".[brep]"     # analytic STEP export (build123d / OpenCASCADE)
pip install -e ".[drawing]"  # DXF engineering drawing export (ezdxf)
pip install -e ".[dev]"      # pytest + jsonschema, for running the test suite
pip install -e ".[all]"      # everything above
```

Needs **Python ≥ 3.10**. The core dependencies (`numpy`, `scipy`, `trimesh`,
`manifold3d`, `pillow`) are pulled in by `pip install -e .`.

## Quickstart

```bash
python3 -m atta doctor --deep                                     # 1. check environment (zero Blender needed)
python3 -m atta model --spec-file examples/bracket/spec.json      # 2. build Spec v3 graph (sub-second)
python3 -m atta inspect --wall --preview --preview-modes quad,zebra,curvature  # 3. measure + verify + native PNGs
python3 -m atta deliver --formats glb,3mf,stl,obj,step,dxf,svg_drawing         # 4. verify-gated native export
```

`model` prints a `model_id`, and later commands default to the most recent
model, so you don't need to pass it around. Add `--json` to any command to get
the raw `{ok, data, error}` envelope instead of the human-readable output.

Want to reuse any of the 52 bundled `ATTA-SEED v1` local seeds (including all 46 legacy recipes)?

```bash
python3 -m atta module call seeds --op sprout --args '{"seed":"product.mug","build":true}'
```

## Progressive 4-Tool MCP Surface & 7 Lazy Lego Modules

Instead of flooding agent context with 15+ flat tool schemas, the default `core` profile exposes **4 tools (~1,000 tokens total)**:

| Core Tool | What it does |
|---|---|
| `atta_model` | Build, patch, validate, preflight, propose, compile, or solve a 2D sketch from Spec v3 (`mm`/`deg`, `+Z` up). |
| `atta_inspect` | Measure geometry facts (incl. SIR/DangEL/FluxEE), run 3-state `verify` receipt, probe/3D diff (`compare_to`), and render zero-Blender `native_numpy` PNGs (`quad`/`zebra`/`curvature`/`normal`/`depth`/`matcap`). |
| `atta_deliver` | Enforces `verify` gate and exports native `.glb`, `.3mf`, `.stl`, `.obj`, `.dxf`, `.svg_drawing`, analytic `.step`, plus manifest (`.blend`/`studio_render=true` delegates to optional `blender_studio`). |
| `atta_module` | Progressive module & profile manager: `action="list"\|"profile"\|"enable"\|"disable"\|"skill"\|"call"\|"doctor"`. |

### 7 On-Demand Lazy Lego Modules (`atta/modules/`)

Call `atta_module(action="skill", module="<name>")` to read its compact skill (`atta/skills/<name>.md`), invoke one-off via `atta_module(action="call", module="<name>", op=..., args=...)`, or promote directly onto the MCP tool list via `atta_module(action="enable", module="<name>")` (emits `notifications/tools/list_changed`):

| Lazy Module | Direct Tool | What it unlocks |
|---|---|---|
| `assembly` | `atta_assembly` | 20 industrial mates, sparse Lie SE(3) solver, `mass_properties`, `sweep_motion`, `tolerance_stack`, `seat_contact`, `resolve_collisions`. |
| `solver` | `atta_solve` | Inverse parameter solver (`lhs`, adaptive `rbf`, constrained `slsqp`/`cobyla`, NSGA-II `pareto` + knee). |
| `sculpt` | `atta_sculpt` | True `QuadMesh` + DeRose semi-sharp SubD, spline/NURBS surfaces, Scheme 4 sparse SDF + `freeze_ports`, 2.5D canvas, STM/laser/optical `micro_scan`, `QuadAsset`. |
| `perception` | `atta_perceive` | 4-channel non-visual perception (`sem_xray` CT, BVH `radar`/cavity sonar/FFT symmetry, tri-axis Reeb `pheromone` skeleton), `trace`, `compare`. |
| `seeds` | `atta_seed` | Local `ATTA-SEED v1` CAS hub (`search`, `inspect`, `sprout`, `eject`, `distill`, `gate`, `stats`); auto-mounts 52 bundled verified seeds. |
| `design` | `atta_design` | DFM design-rule checks (`printability`, `moldability`, `machinability`, `stability`) + `conjure` archetype planner. |
| `blender_studio` | `atta_studio` | Optional Blender EEVEE/Cycles studio renders, `.blend` export, and OpenVDB/QuadriFlow `refine_quad`. |

### Runtime Profiles (`--profile` / `ATTA_PROFILE`)

| Profile | Core Tools (4) | Pre-enabled Lazy Modules | Total MCP Tools |
|---|---|---|---|
| `core` *(default)* | `atta_model`, `atta_inspect`, `atta_deliver`, `atta_module` | *(none — zero heavy RAM)* | 4 |
| `mechanical` | Core 4 | `assembly`, `solver`, `design` | 7 |
| `sculpt` | Core 4 | `sculpt`, `perception` | 6 |
| `studio` | Core 4 | `blender_studio` | 5 |
| `full` | Core 4 | All 7 modules | 11 |

## Beyond primitives

- **Python SDK Quick Reference**: Scripting complex multi-part assemblies or custom sculpt/Blender pipelines directly against `atta`? See [PYTHON_SDK.md](docs/PYTHON_SDK.md) for exact metre/mm conventions, `mesh.is_watertight`, all `sculpt` brush schemas, semantic `tag` weight diffusion, and `refine_quad`.
- **Exact CAD & 2D sketches**: typed 2D `segments` (`line`/`arc`/`tangent_arc`/`circle`),
  KCL-style face `tags` + `common_edge_of` / `on_face` / `from_feature` edge
  selection, shared OCCT tessellation, and STEP built from the same
  `fillet`/`chamfer` construction. See [CAD_FEATURES.md](docs/CAD_FEATURES.md).
- **2D engineering drawings**: `atta_deliver(formats=["dxf","svg_drawing"])` exports
  layered DXF (`VISIBLE`/`HIDDEN`/`CENTER`/`ANNOTATION`) and 3-view + iso SVG
  sheets using OCCT HLR when B-rep applies or pure-numpy mesh HLR fallback.
- **NURBS, SubD, Sculpting, Fields & Grammars**: DeRose semi-sharp Catmull-Clark `subd_cage`, spline `coons`/`gordon`/`loft_spline`/`curve_network`, adaptive NURBS + `stitch_patches`, Scheme 4 local ROI sparse SDF `sculpt_field`, 2.5D `canvas_sculpt`, bounded composable `field_tree`, and procedural `shape_grammar`/`lsystem` ops. See [NURBS.md](docs/NURBS.md), [FIELD_TREE.md](docs/FIELD_TREE.md), and [GRAMMAR.md](docs/GRAMMAR.md).
- **Modules and assemblies**: oriented ports, deterministic attach, 20 mates / Jacobian DOF, collision checks, and mixed exact/mesh STEP. See [MODULE_ASSEMBLY.md](docs/MODULE_ASSEMBLY.md).
- **Bio morphology**: capsid, diatom, neuron, valve, lattice-shell and ring-stack graph ops. These are shapes only, there's no biological simulation.
- **Appearance**: textures, cameras and textured export live in the separate `basid` package, connected through the optional [atta.look](docs/BASID.md) bridge. Atta itself only does geometry.

## Spec v3

Specs are JSON. There are three model kinds: `graph` (the primary blank-slate
representation), `assembly` (multi-part SE(3) assemblies), and `recipe` (kept as
a dynamic runtime extension slot; all 46 legacy recipes now ship as declarative
`ATTA-SEED v1` seeds in `seeds/`).

A `graph` spec is a DAG of feature ops. All arguments are in **mm**:

```json
{
  "schema": "atta.spec/v3",
  "name": "bracket-01",
  "material": "aluminum",
  "model": {
    "kind": "graph",
    "output": "out",
    "features": [
      {"id": "plate", "op": "box", "args": {"size": [80, 50, 10], "center": [0, 0, 5]}},
      {"id": "boss",  "op": "cylinder", "args": {"radius": 14, "height": 22, "center": [0, 0, 11]}},
      {"id": "u",     "op": "union", "inputs": ["plate", "boss"]},
      {"id": "out",   "op": "fillet", "inputs": ["u"], "args": {"radius": 1.6, "edges": {"common_edge_of": ["plate", "boss"]}}}
    ]
  },
  "constraints": {"bbox": {"x": [75, 85], "y": [45, 55]}}
}
```

The **77 pure geometry ops** cover primitives (`box`, `cylinder`, `sphere`, `cone`,
`torus`, `polyhedron`, `heightmap`), engineering ops (`rounded_box`, `slot`,
`slot_cut`, `hole`, `rib`, `boss`, `shell`, `helix`, `gear_solid`, `twist`,
`taper`, `bend`, `split_plane`), curves/surfaces & sculpting (`revolve`, `loft`,
`loft2`, `loft_spline`, `sweep`, `sweep2`, `pipe`, `coons`, `gordon`,
`curve_network`, `nurbs_surface`, `stitch_patches`, `subd_cage`, `sculpt_field`,
`canvas_sculpt`, `surface_displace`, `extrude`, `projection_extrude`, `thicken`),
booleans + `hull`/`minkowski`, patterns, `transform`/`mirror`/`deform`/`morph`,
`fillet`/`chamfer`, `offset`/`repair`/`subdivide`, implicit `gyroid`/`sdf`/
`sdf_blend`/`field_tree`, `shape_grammar`/`lsystem`, `macro` (including
`{"$seed": "..."}` local seed imports), text, and the bio morphology set.
Graph specs also support topological `vars`, conditional `when`, declarative
`repeat` loops, native 2D constraint sketches (21 constraint types), and
`{"$param": "w"}` / `{"$expr": "w/2 + 4"}`.

`kind: "assembly"` adds `parts[]`, oriented `ports`, nested `subassembly`
support, and **20 industrial mate types** solved via sparse Lie-algebra SE(3)
least-squares with Jacobian-rank DOF and advanced kinematic/tolerance analysis
through `atta_assembly`; see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Connecting an agent

### MCP (any host)

The server speaks stdio JSON-RPC 2.0 with dynamic `notifications/tools/list_changed`:

```bash
python3 -m atta.agent.install claude     # Claude Desktop JSON
python3 -m atta.agent.install cursor     # Cursor JSON
python3 -m atta.agent.install zcode      # merges into ~/.zcode/cli/config.json
python3 -m atta.agent.mcp --profile core # or run the server directly (core|mechanical|sculpt|studio|full)
```

The generated entries use absolute paths: `python -m atta.agent.mcp`, with `cwd`,
`ATTA_ROOT` and `PYTHONPATH` pointing at this checkout. Restart the host
afterwards so it picks up the `atta_*` tools.

### Antigravity

```bash
python3 -m atta.agent.install antigravity --print    # preview plugin.json + mcp_config.json
python3 -m atta.agent.install antigravity --create   # install/sync ~/.gemini/config/plugins/atta
```

See [INSTALL_ANTIGRAVITY.md](INSTALL_ANTIGRAVITY.md) for per-workspace `.agents/plugins/atta/` mounting with `--profile core`.

### DSH

```bash
python3 -m atta.agent.install dsh            # dry run: shows which profiles would change
python3 -m atta.agent.install dsh --create   # writes dependency + bundle + symlink
```

To install from Git, use the **repository root** URL:

```bash
dsh plugin --profile web add https://github.com/laszapens/Atta.git
# Web UI: Plugins -> Add plugin -> Git repository, same URL
```

The root [`package.json`](package.json) is a small shim that points DSH at the
real package in [`plugin/`](plugin/package.json).

### ZCode

```bash
python3 -m atta.agent.install zcode-plugin
# writes plugins/atta/.mcp.json (per-machine, git-ignored) from .mcp.json.example
```

Then in ZCode: **Plugin Marketplace → Add → Add Plugin Marketplace**, paste this
repo's `plugins/` directory, then **Personal → dev-atta-local → Atta 1.4.0beta → Install**.

### HTTP bridge

```bash
python3 -m atta.agent.http --port 8765

curl -s localhost:8765/health
curl -s localhost:8765/tools
curl -s "localhost:8765/manifest?format=openai"
curl -s -X POST localhost:8765/call -H 'content-type: application/json' \
     -d '{"tool":"atta_module","args":{"action":"call","module":"seeds","op":"sprout","args":{"seed":"product.mug","build":true}}}'
```

It listens on loopback only and has no authentication. Do not expose the port.

## What works without Blender

| Capability | Without Blender | With Blender (`blender_studio`) |
|---|---|---|
| `atta_model`, `atta_inspect` (`verify`, `wall`, `probe`, `compare_to`) | **yes** | yes |
| `atta_inspect(preview=true)` (`quad`, `zebra`, `curvature`, `normal`, `depth`, `matcap` PNGs) | **yes** (`native_numpy`, tens of ms) | yes |
| `atta_deliver` (`.glb`, `.3mf`, `.stl`, `.obj`) | **yes** (native `trimesh` + pure-Python 3MF) | yes |
| `atta_deliver` (`.step`, `.dxf`, `.svg_drawing`) | **yes** (analytic OCCT / `mesh_hlr`) | yes |
| Lazy modules: `assembly`, `solver`, `sculpt` (native), `perception`, `seeds`, `design` | **yes** | yes |
| `atta_deliver(formats=["blend"])` or `studio_render=true` | requires `blender_studio` | yes |
| `sculpt` `quad_asset` with `backend="blender"` (OpenVDB/QuadriFlow) | falls back to native (`backend="auto"`) | yes |

Atta looks for Blender on `PATH` (or `ATTA_BLENDER=/path/to/blender`) **only** when `blender_studio` is invoked. `atta_module(action="doctor")` reports zero-Blender core health and optional Blender availability.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `blender_unavailable` / `blender_studio_unavailable` | Only raised when explicitly requesting `.blend`, `studio_render=true`, or `backend="blender"` QuadriFlow. All modeling, `native_numpy` previews, and `.glb`/`.3mf`/`.stl`/`.obj`/`.step`/`.dxf`/`.svg_drawing` exports work without Blender. |
| `bevel_policy.action == "skipped_in_core"` | Generic `finish.bevel_mm` mesh beveling is disabled in v1.3.5beta+. Use B-Rep `op: "fillet"`/`"chamfer"` for hard-surface parts or `sdf_blend`/`sculpt_field` for organic parts. |
| `no_models` | No model in the workspace yet, or `ATTA_HOME` points elsewhere. Run `atta_model` first, or pass a `model_id`. |
| `unknown_recipe` | Expected in Atta 1.3.x's blank-slate kernel (`0` built-in recipes). Build directly with `kind: "graph"`/`"assembly"`, or sprout any of the 52 bundled seeds via `atta_module(action="call", module="seeds", op="sprout", args={"seed":"product.mug"})`. |
| `deliver` returns `status: "blocked"` | `verify` didn't pass. Fix the first item in `verify.issues` (it has a `fix`) and rebuild. `degraded` needs `allow_degraded=true`. |
| Host plugin can't `import atta` | Point `ATTA_PYTHON` at the venv's python, or run `pip install -e .` with the host's interpreter. |
| DSH: `declares no dsh.bundle` | Update to a commit containing the root `package.json`, or install `...Atta.git#path:/plugin`. |

## Documentation & Release History

- **Agent entrypoints**: [`llms.txt`](llms.txt) · [`SKILL.md`](SKILL.md) · [`atta/skills/`](atta/skills/)
- **Current release (`v1.4.0beta`)**: [`RELEASE-1.4.0beta.md`](docs/RELEASE-1.4.0beta.md) · [`RELEASE-1.3.6beta.md`](docs/RELEASE-1.3.6beta.md) · [`INSTALL_ANTIGRAVITY.md`](INSTALL_ANTIGRAVITY.md) · [`V1.3.5_ARCHITECTURE.md`](docs/V1.3.5_ARCHITECTURE.md)
- **Architecture & specs**: [`ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`LLM_NATIVE.md`](docs/LLM_NATIVE.md) · [`INTERFACES.md`](docs/INTERFACES.md) · [`PYTHON_SDK.md`](docs/PYTHON_SDK.md) · [`SEEDS.md`](docs/SEEDS.md) · [`QUALITY.md`](docs/QUALITY.md) · [`ROADMAP.md`](docs/ROADMAP.md) · [`SHAPE_COVERAGE.md`](docs/SHAPE_COVERAGE.md)
- **Historical releases**: [`RELEASE-1.3.5beta.md`](docs/RELEASE-1.3.5beta.md) ([Handoff](HANDOFF_ATTA_1.3.5BETA.md)) · [`RELEASE-1.3.2beta.md`](docs/RELEASE-1.3.2beta.md) ([Handoff](HANDOFF_ATTA_1.3.2BETA.md)) · [`RELEASE-1.3.1beta.md`](docs/RELEASE-1.3.1beta.md) ([Handoff](HANDOFF_ATTA_1.3.1BETA.md)) · [`RELEASE-1.2.3beta.md`](docs/RELEASE-1.2.3beta.md) · [`RELEASE-1.2.2beta.md`](docs/RELEASE-1.2.2beta.md)

## Repository layout

```
atta/            the Python package (modular zero-Blender kernel + lazy Lego modules)
  core/          atta-core: kernel, native export, native_numpy preview, bevel_policy, registry
  modules/       7 on-demand lazy Lego modules (assembly, solver, sculpt, perception, seeds, design, blender_studio)
  skills/        8 compact progressive skill docs loaded via atta_module(action="skill")
  families/      auto-discovered pure geometry op modules (blank-slate: 0 built-in recipes)
  agent/         4-tool progressive MCP, HTTP bridge, manifests, host installers
  blender/       isolated optional bpy backend (loaded only by blender_studio)
  engine.py      thin (<300-line) backwards-compatibility facade
seeds/           52 bundled read-only ATTA-SEED v1 local seeds (part, macro, assembly)
tests/           unit, contract, sculpt, seed, gauss-core, and end-to-end tests
examples/        graph, kernel showcase, and batch pipeline specs
docs/            architecture, interfaces, SDK, seeds, LLM design notes, roadmap, releases
  assets/        logo
plugin/          DSH plugin (the package: lib, skills, bundle patch)
plugins/         ZCode & Antigravity plugin definitions + local marketplace
llms.txt         agent-readable quick index
SKILL.md         compact root skill entrypoint
package.json     root install shim for the DSH plugin
corpus/bench/    held-out generalization cases
scripts/         maintainer tools (benchmark runner, seed verification, corpus validator)
```

## Contributing

The most useful thing you can send is a bug report with a spec that reproduces
it. [CONTRIBUTING.md](CONTRIBUTING.md) covers adding seeds and feature ops,
running the tests, and code style.

MIT licensed, see [LICENSE](LICENSE).
