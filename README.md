# Atta

<img src="docs/assets/mark.svg" width="88" align="right" alt="Atta mark">

**English | [中文](README.zh-CN.md)**

Atta is a parametric CAD kernel meant to be driven by an LLM agent. You write a
part as a JSON spec, Atta builds the geometry in plain Python (numpy), measures
it, and checks it before you render or export anything. The agent gets real
numbers back (bounding box, volume, wall thickness, topology) instead of having
to judge a screenshot, and it can confirm the part is a closed solid before it
says it's done.

**Current release: atta-1.3.2beta (`sculpt-prism`)** (`1.3.2b0` on the Python side,
`1.3.2-beta.0` for the plugin packages). 15 tools, 0 built-in core recipes (blank-slate kernel),
**52 bundled local `ATTA-SEED v1` seeds** (preserving all 46 legacy recipes + 4 reusable `macro` genes + 2 SE(3) `assembly` seeds),
77 pure geometry ops, 20 assembly mates, 21 2D sketch constraints, 53 materials. Blender is optional.

New in 1.3.2beta: true `QuadMesh` + DeRose-Kass-Truong (1998) semi-sharp Catmull-Clark SubD (`subd_cage`), Bicubic Hermite Coons / cubic spline Gordon / guide-rail `loft_spline` / 2D-blueprint `curve_network`, curvature-adaptive NURBS + `stitch_patches`, **Scheme 4 local ROI 8×8×8 sparse narrow-band SDF sculpting + batched SVD Hermite QEF Dual Contouring + assembly `freeze_ports`** (`sculpt_field`), **scientific micro-perception** (Discrete Exponential Map STM contact microscope, 3D laser line curvature comb, 50ms headless MatCap clay & Class-A Zebra stripe optical scanner), **2.5D surface sculpting canvas** (`canvas_sculpt`), and unified `QuadAsset` production with Blender 5.2.3 OpenVDB/QuadriFlow round-trip ruler verification — all exposed through the 15th MCP tool **`atta_sculpt`**. See [HANDOFF_ATTA_1.3.2BETA.md](HANDOFF_ATTA_1.3.2BETA.md).

## How it works

- **Measure first, render later.** `describe` returns bbox, volume, topology,
  wall thickness, ray probes and ASCII sections in about 0.3 s. Renders are
  useful for eyeballing, but they don't count as a check.
- **The spec is the model.** A `model_id` stores how to rebuild the part, not a
  mesh. Rebuilding the same spec gives the same geometry hash.
- **Three verdicts.** `verify` returns `pass`, `degraded` or `fail`, plus a
  receipt. `deliver` only exports `pass` (or `degraded` if you explicitly allow it).
- **Errors say how to fix them.** Each error has a `code`, a `path` into the
  spec, and a `fix` hint.
- **Blender is just a backend.** Geometry, measurement, verification and ASCII
  perception are all numpy. You only need Blender for renders and GLB/BLEND export.

## Install

```bash
git clone https://github.com/laszapens/Atta.git atta && cd atta
python3 -m venv .venv && . .venv/bin/activate
pip install -e .
```

Optional extras:

```bash
pip install -e ".[brep]"   # analytic STEP export (build123d / OpenCASCADE)
pip install -e ".[dev]"    # pytest + jsonschema, for running the test suite
```

Needs **Python ≥ 3.10**. The core dependencies (`numpy`, `scipy`, `trimesh`,
`manifold3d`, `pillow`) are pulled in by `pip install -e .`.

## Quickstart

```bash
python3 -m atta doctor --deep                                # 1. check the environment
python3 -m atta catalog --verbose                            # 2. list ops (77), materials (53), views & formats
python3 -m atta model --spec-file examples/bracket/spec.json # 3. build a blank-slate graph draft (<1s)
python3 -m atta describe --wall                              # 4. read the measurements
python3 -m atta perceive --res 24                            # 5. look at it as ASCII, no render
python3 -m atta verify --level standard                      # 6. pass / degraded / fail
```

> Looking for legacy parametric designs such as `product.mug`? Atta 1.3.x ships a
> blank-slate kernel (`0` built-in recipes) paired with **52 verified local
> `ATTA-SEED v1` seeds** in `seeds/`. Sprout any of them via
> `atta_seed(op="sprout", seed="product.mug", build=True)` (or
> `python3 -m atta tool atta_seed --args '{"op":"sprout","seed":"product.mug"}'`).

`model` prints a `model_id`, and later commands default to the most recent
model, so you don't need to pass it around. Add `--json` to any command to get
the raw `{ok, data, error}` envelope instead of the human-readable output.

Once it passes, export files:

```bash
python3 -m atta preview --mode studio --views hero --res 1200   # needs Blender
python3 -m atta deliver --formats glb,obj,stl                   # needs Blender
```

This is what `perceive` prints. It's fast enough to iterate on without waiting
for a render:

```
product.mug: 116.7x83.1x95.0 mm; aspect 1.00:0.71:0.81; V=93.69 ml;
closed=yes; genus=1; comps=1; convex=0.19; sym=y; holes~1; dih95=3.7

[front] coverage=0.481  # solid, . empty
....##########..........
....###########.........
...############.........
...###################..
..####################..
..#################.##..
..###############..###..
..###############..###..
```

## Tools

Each CLI verb is also exposed as an agent tool with an `atta_` prefix.

| Tool | What it does |
|---|---|
| `atta_doctor` | Environment and capability check. Run this first. |
| `atta_catalog` | Lists recipes, feature ops, materials, views and formats, with parameter schemas. |
| `atta_spec` | `validate` / `preflight` / `propose` / `compile` / `patch` / `schema` for Spec v3 documents. Doesn't build geometry. |
| `atta_model` | Builds from a recipe, a spec or a feature graph. `patches=` edits recipe params or graph/assembly nodes. |
| `atta_variant` | Samples the parameter space, or solves for target values of measured metrics. |
| `atta_describe` | Measurements (incl. SIR/DangEL/FluxEE), spatial probes, ASCII perception, trace, 2D+3D diff (`chamfer_mm`, `volumetric_iou`). |
| `atta_verify` | Returns the verdict and a receipt you can keep. |
| `atta_preview` | Studio and diagnostic renders plus image stats. Needs Blender. |
| `atta_deliver` | Verifies, then exports GLB/OBJ/STL/BLEND, 2D `dxf`/`svg_drawing`, and analytic STEP for the supported graph subset. |
| `atta_run` | Runs a multi-step pipeline in one call, passing `model_id` between steps. |
| `atta_conjure` | Generates a parametric build from an archetype, and records where each value came from. |
| `atta_design` | Design-rule checks (`stability`, `printability`, `moldability`, `machinability`, etc.), separate from geometric validity. |
| `atta_assembly` | Advanced SE(3) assembly analysis & repair (`mass_properties`, `sweep_motion`, `tolerance_stack`, `seat_contact`, `resolve_collisions`). |
| `atta_seed` | Local `ATTA-SEED v1` seed hub (`search`, `inspect`, `sprout`, `eject`, `distill`, `gate`, `stats`, `delete`, `rebuild_index`); auto-mounts 52 bundled local seeds. |
| `atta_sculpt` | Scheme 4 local ROI sparse SDF sculpting (with tangential fairing & semantic `tag` weight diffusion), STM/laser/50ms optical micro-perception, 2.5D canvas sculpting, and QuadAsset + Blender OpenVDB/QuadriFlow round-trip verification. |

## Beyond primitives

- **Python SDK Quick Reference**: Scripting complex multi-part assemblies or custom sculpt/Blender pipelines directly against `atta`? See [PYTHON_SDK.md](docs/PYTHON_SDK.md) for exact metre/mm conventions, `mesh.is_watertight`, all `sculpt` brush schemas, semantic `tag` weight diffusion, and `refine_quad`.

- **Exact CAD & 2D sketches**: typed 2D `segments` (`line`/`arc`/`tangent_arc`/`circle`),
  KCL-style face `tags` + `common_edge_of` / `on_face` / `from_feature` edge
  selection, shared OCCT tessellation, and STEP built from the same
  `fillet`/`chamfer` construction. See [CAD_FEATURES.md](docs/CAD_FEATURES.md).
- **2D engineering drawings**: `deliver(formats=["dxf","svg_drawing"])` exports
  layered DXF (`VISIBLE`/`HIDDEN`/`CENTER`/`ANNOTATION`) and 3-view + iso SVG
  sheets using OCCT HLR when B-rep applies or pure-numpy mesh HLR fallback.
- **NURBS, fields & grammars**: sampled rational patches, bounded composable
  fields (`field_tree`), and procedural `shape_grammar`/`lsystem` ops with error
  and budget reported. See [NURBS.md](docs/NURBS.md),
  [FIELD_TREE.md](docs/FIELD_TREE.md), and [GRAMMAR.md](docs/GRAMMAR.md).
- **Modules and assemblies**: oriented ports, deterministic attach, mates/DOF,
  collision checks, and mixed exact/mesh STEP. See [MODULE_ASSEMBLY.md](docs/MODULE_ASSEMBLY.md).
- **Bio morphology**: capsid, diatom, neuron, valve, lattice-shell and ring-stack
  graph ops. These are shapes only, there's no biological simulation.
- **Appearance**: textures, cameras and textured export live in the separate
  `basid` package, connected through the optional [atta.look](docs/BASID.md)
  bridge. Atta itself only does geometry.

The CLI also has two commands that aren't tools: `perceive` (short for
`describe --perceive`) and `tool <name> --args-file`, which the host plugins call.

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
  "model": {
    "kind": "graph",
    "output": "cut",
    "features": [
      {"id": "plate",  "op": "box", "args": {"size": [80, 50, 6]}},
      {"id": "hole",   "op": "cylinder", "args": {"radius": 4, "height": 20, "center": [14, 25, 3]}},
      {"id": "cut",    "op": "difference", "inputs": ["plate", "hole"]}
    ]
  },
  "constraints": {"bbox": {"x": [75, 85], "y": [45, 55]}, "volume_mm3": [15000, 26000]}
}
```

```bash
python3 -m atta model --spec-file examples/bracket/spec.json
python3 -m atta deliver --formats step          # analytic B-rep, no Blender needed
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
`{"$seed": "..."}` local seed imports), text, and the bio morphology set
(`capsid`, `branch_tree`, `pyramidal_neuron`, `diatom_frustule`,
`perforated_valve`, `perforated_cylinder`, `lattice_shell`, `pore_field_shell`,
`ring_stack`, `skeleton`, `silhouette`). Graph specs also support topological
`vars`, conditional `when`, declarative `repeat` loops, native 2D constraint
sketches (21 constraint types), and `{"$param": "w"}` / `{"$expr": "w/2 + 4"}`.
`atta_catalog --verbose` lists the required and optional keys for every op.

`kind: "assembly"` adds `parts[]`, oriented `ports`, nested `subassembly`
support, and **20 industrial mate types** solved via sparse Lie-algebra SE(3)
least-squares with Jacobian-rank DOF and advanced kinematic/tolerance analysis
through `atta_assembly`; see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

Runtime recipe plugins can still use `kind: "recipe"`, or sprout any of the 52
bundled seeds directly via `atta_seed(op="sprout", seed="product.mug")` (or
`eject` to an editable `graph` spec).

## Connecting an agent

### MCP (any host)

The server speaks stdio JSON-RPC. Print the config for your host and paste it in:

```bash
python3 -m atta.agent.install claude     # Claude Desktop JSON
python3 -m atta.agent.install cursor     # Cursor JSON
python3 -m atta.agent.install zcode      # merges into ~/.zcode/cli/config.json
python3 -m atta.agent.mcp                # or run the server directly
```

The generated entries use absolute paths: `python -m atta.agent.mcp`, with `cwd`,
`ATTA_ROOT` and `PYTHONPATH` pointing at this checkout. Restart the host
afterwards so it picks up the `atta_*` tools.

### DSH

```bash
python3 -m atta.agent.install dsh            # dry run: shows which profiles would change
python3 -m atta.agent.install dsh --create   # writes dependency + bundle + symlink
```

The plugin is in [`plugin/`](plugin) and its skill is
[`plugin/skills/atta/SKILL.md`](plugin/skills/atta/SKILL.md). It just calls
`python3 -m atta` and doesn't reimplement any geometry. If the host's default
interpreter can't `import atta`, set `ATTA_PYTHON`; if you move the checkout,
set `ATTA_ROOT`.

To install from Git, use the **repository root** URL:

```bash
dsh plugin --profile web add https://github.com/laszapens/Atta.git
# Web UI: Plugins -> Add plugin -> Git repository, same URL
```

The root [`package.json`](package.json) is a small shim that points DSH at the
real package in [`plugin/`](plugin/package.json). DSH needs the installed package
to declare `dsh.bundle`; without the shim the repo installs as an empty
placeholder and DSH rejects it with `declares no dsh.bundle`. Installing the
subdirectory directly also works on pnpm 9+, but you shouldn't need it:

```bash
dsh plugin --profile web add 'https://github.com/laszapens/Atta.git#path:/plugin'
```

### Antigravity

```bash
python3 -m atta.agent.install antigravity --print    # preview plugin.json + mcp_config.json
python3 -m atta.agent.install antigravity --create   # install/sync ~/.gemini/config/plugins/atta
```

This writes `plugin.json` (from [`plugins/antigravity/plugin.json`](plugins/antigravity/plugin.json)),
`mcp_config.json` (with absolute Python, `ATTA_ROOT`, and `PYTHONPATH`),
`assets/logo.svg`, and syncs `skills/atta/` cleanly without touching `_atta/`.

### ZCode

You can either use the standalone MCP entry above (enough to get the tools), or
install the native plugin, which also adds a routing skill and a local marketplace.

```bash
python3 -m atta.agent.install zcode-plugin
# writes plugins/atta/.mcp.json (per-machine, git-ignored) from .mcp.json.example
```

Then in ZCode: **Plugin Marketplace → Add → Add Plugin Marketplace**, paste this
repo's `plugins/` directory, then **Personal → dev-atta-local → Atta → Install**.
Plugin files: [`plugins/atta/`](plugins/atta) and [`plugins/marketplace.json`](plugins/marketplace.json).
Use either the standalone `mcp.servers.atta` entry or the plugin, not both,
otherwise every tool shows up twice.

### HTTP bridge

```bash
python3 -m atta.agent.http --port 8765

curl -s localhost:8765/health
curl -s localhost:8765/tools
curl -s "localhost:8765/manifest?format=openai"
curl -s -X POST localhost:8765/call -H 'content-type: application/json' \
     -d '{"tool":"atta_seed","args":{"op":"sprout","seed":"product.mug","build":true}}'
```

It listens on loopback only and has no authentication. It's meant for local
agents, so don't expose the port.

## What works without Blender

| Capability | Without Blender | With Blender |
|---|---|---|
| `doctor`, `catalog`, `spec`, `seed`, `assembly` | yes | yes |
| `model`, `variant`, `describe`, `perceive`, `verify`, `design`, `run` | yes | yes |
| `sculpt` (`sculpt`, `canvas_*`, `micro_scan`, `quad_asset` native) | yes | yes |
| `sculpt` (`quad_asset` with `backend="blender"` OpenVDB/QuadriFlow) | falls back to native (`backend="auto"`) or errors | yes |
| `deliver --formats step` (graph specs + `build123d`) | yes | yes |
| `deliver --formats dxf,svg_drawing` | yes (OCCT HLR or `mesh_hlr`) | yes |
| `deliver --formats glb,obj,stl,blend` | no (each file reports `blender_unavailable`, `status: "partial"`) | yes |
| `preview` (any mode) | no (`blender_unavailable`; use `describe --perceive` or `atta_sculpt(op="micro_scan")`) | yes |

Without Blender, `deliver` still verifies and writes the manifest; formats it
couldn't export are marked `blender_unavailable` with a `fix`. `preview` has no
Blender-free studio fallback and returns the error, so use `describe --perceive`
or `atta_sculpt(op="micro_scan")` (50ms headless MatCap/Zebra PNGs) instead.

Atta looks for Blender on `PATH`. Set `ATTA_BLENDER=/path/to/blender` to pin a
specific build. If that path doesn't resolve, Atta reports Blender as missing
rather than falling back to another one. `doctor` shows what it found.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `blender_unavailable` | Blender isn't installed or isn't on `PATH`. Geometry, measurements, verify, `perceive`, and `micro_scan` still work. You only need Blender (or `ATTA_BLENDER`) for studio renders, mesh export, and Blender-side QuadriFlow refinement; `deliver --formats step` doesn't need it. |
| `no_models` | No model in the workspace yet, or `ATTA_HOME` points somewhere else. Run `model` first, or pass a `model_id` from an earlier result. |
| `unknown_recipe` | Expected in Atta 1.3.x's blank-slate kernel (`0` built-in recipes). Build directly with `kind: "graph"` / `kind: "assembly"`, or sprout any of the 52 bundled seeds via `atta_seed(op="sprout", seed="product.mug")` (use `atta_seed(op="search")` to browse). |
| Build returns `status: "repaired"` | A parameter was out of range and got clamped. Check `applied_patches` / `issues`: the model you got isn't exactly what you asked for. |
| `deliver` returns `status: "blocked"` | `verify` didn't pass. Fix the first item in `verify.issues` (it has a `fix`) and rebuild. `degraded` needs `allow_degraded=true`. |
| Host plugin can't `import atta` | The host uses a different Python than your venv. Point `ATTA_PYTHON` at the venv's python, or run `pip install -e .` with the host's interpreter. |
| DSH: `插件安装失败 / 这个包没有声明组合包` (`declares no dsh.bundle`) | The Git URL resolved to a commit without the root `package.json`, so DSH installed an empty placeholder. Update to a newer commit, or install `...Atta.git#path:/plugin`. |

More docs: [`ARCHITECTURE.md`](docs/ARCHITECTURE.md) (how the layers fit together),
[`LLM_NATIVE.md`](docs/LLM_NATIVE.md) (design rules for the agent-facing side),
[`INTERFACES.md`](docs/INTERFACES.md) (internal API contract),
[`PYTHON_SDK.md`](docs/PYTHON_SDK.md) (direct Python scripting cheat sheet),
[`SEEDS.md`](docs/SEEDS.md) (local `ATTA-SEED v1` seed hub),
[`QUALITY.md`](docs/QUALITY.md) (what the quality checks look at),
[`ROADMAP.md`](docs/ROADMAP.md) (milestones and next steps),
[`RELEASE-1.3.2beta.md`](docs/RELEASE-1.3.2beta.md),
[`INSTALL_ANTIGRAVITY.md`](INSTALL_ANTIGRAVITY.md), and
[`SHAPE_COVERAGE.md`](docs/SHAPE_COVERAGE.md) (legacy recipe coverage archive & generalization benches).

## Repository layout

```
atta/            the Python package (numpy kernel + Blender backend + agent layer)
  families/      auto-discovered pure geometry op modules (blank-slate: 0 built-in recipes)
  agent/         15 tool contracts, MCP, HTTP, manifests, host installers
  blender/       the only place that imports bpy
seeds/           52 bundled read-only ATTA-SEED v1 local seeds (part, macro, assembly)
tests/           unit, contract, sculpt, seed, and end-to-end tests
examples/        graph, kernel showcase, and batch pipeline specs
docs/            architecture, interfaces, SDK, seeds, LLM design notes, roadmap, releases
  assets/        logo
plugin/          DSH plugin (the package: lib, skills, bundle patch)
plugins/         ZCode & Antigravity plugin definitions + local marketplace
package.json     root install shim for the DSH plugin (see DSH above)
corpus/bench/    held-out generalization cases
scripts/         maintainer tools (benchmark runner, seed verification, corpus validator)
```

## Contributing

The most useful thing you can send is a bug report with a spec that reproduces
it. [CONTRIBUTING.md](CONTRIBUTING.md) covers adding recipes and feature ops,
running the tests, and code style.

MIT licensed, see [LICENSE](LICENSE).
