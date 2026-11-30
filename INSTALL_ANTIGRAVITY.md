# Atta 1.3.1beta — Antigravity Workspace Installation Guide (Agent-Readable)

> This guide enables an LLM agent in **Google Antigravity** to mount **Atta 1.3.1beta** (`blank-slate-monster`) into any workspace in under 1 minute while keeping modeling artifacts isolated per workspace.

---

## 0. Highlights

- **Version**: `1.3.1beta` (`codename: "blank-slate-monster"`)
- **Blank-Slate Kernel + Bundled Local Seeds**: `recipes.all_recipes() == []` in core; **52 verified `ATTA-SEED v1` seeds** (all 46 legacy v1.2.3beta recipes + 4 reusable `macro` genes + 2 SE(3) `assembly` seeds) ship in `<ATTA_ROOT>/seeds/` and are auto-mounted read-only out of the box via `atta_seed`.
- **70 Pure Python Geometry Ops**: Including `rounded_box`, `shell`, `rib`, `boss`, `hole`, `slot`/`slot_cut`, `helix`, `gear_solid`, `twist`, `taper`, `bend`, `split_plane`, `offset`, `gyroid`, `sdf`, `text_engrave`, etc.
- **Spec v3 Graph Language + Native 2D Constraint Sketch**: `params`, `vars`, `when`, `repeat`, `macros` (with `{"$seed": "..."}` local macro imports), bounded list-comprehension curves, and pure NumPy/SciPy `sketch_2d` (21 constraints + SVD DOF/conflict attribution + auto outer/hole loop extraction, native in `extrude`/`revolve`/`sweep` and `atta_spec(op="sketch")`).
- **4-Channel Non-Visual Perception**: `atta_describe(..., perceive=True, channels="all", braille=True)` (SEM edge-depth + X-Ray CT thickness/layers + BVH radar tomography/sonar/FFT symmetry + tri-axis Reeb pheromone skeleton + assembly sonar).
- **Monster Solver & 20-Mate SE(3) Assembly (`atta_assembly`)**: Algebraic pre-solver + RBF surrogate + SLSQP/COBYLA + NSGA-II Pareto + 20 industrial mates + sparse Lie SE(3) closed-loop solver + 360° `sweep_motion` + WC/RSS/MC `tolerance_stack` + `mass_properties` + `seat_contact` + `resolve_collisions`.
- **14 MCP Geometry Tools**: `atta_doctor`, `atta_catalog`, `atta_spec`, `atta_model`, `atta_variant`, `atta_describe`, `atta_verify`, `atta_preview`, `atta_deliver`, `atta_run`, `atta_conjure`, `atta_design`, `atta_assembly`, `atta_seed`.

---

## 1. Setup Atta Source & Python Environment (`<ATTA_ROOT>`)

Clone Atta and create a lightweight virtual environment (pure Python, zero Blender hard dependency):

```bash
git clone https://github.com/laszapens/Atta.git <ATTA_ROOT>
cd <ATTA_ROOT>
python -m venv .venv
# Windows: .venv\Scripts\pip install -e .
# Linux/macOS: .venv/bin/pip install -e .
```

> Optional extras: `pip install -e ".[brep]"` (analytic STEP via `build123d`), `pip install -e ".[drawing]"` (DXF via `ezdxf`), or set `ATTA_BLENDER` for studio rendering and GLB/BLEND export.

---

## 2. Mount Into Any Antigravity Workspace (`<NEW_WS>`)

### Step 1 — Create plugin directories
```text
<NEW_WS>/.agents/plugins/atta/
<NEW_WS>/.agents/plugins/atta/skills/atta/
```

### Step 2 — Write `<NEW_WS>/.agents/plugins/atta/plugin.json`
```json
{
  "name": "atta",
  "displayName": "Atta 1.3.1beta",
  "version": "1.3.1-beta.0",
  "description": "Atta 1.3.1beta blank-slate parametric CAD kernel: 70 pure geometry ops, declarative vars/when/repeat/macros, 4-channel non-visual perception, RBF/SLSQP/NSGA-II solver, 20-mate sparse Lie SE(3) assembly, ATTA-SEED v1 local seed hub, and 14 geometry tools.",
  "author": { "name": "Atta" },
  "suggestedPrompts": [
    "Run atta_doctor to confirm Atta 1.3.1beta is ready",
    "Search local seeds with atta_seed(op='search', query='enclosure') and compose a heatsink housing using $seed macros",
    "Build a closed-loop 4-bar linkage assembly and run 360-deg sweep_motion and tolerance_stack via atta_assembly"
  ]
}
```

### Step 3 — Write `<NEW_WS>/.agents/plugins/atta/mcp_config.json`
Replace `<ATTA_ROOT>` and `<NEW_WS>` with absolute paths (escape backslashes `\\` on Windows):

```json
{
  "mcpServers": {
    "atta": {
      "command": "<ATTA_ROOT>/.venv/Scripts/python.exe",
      "args": ["-m", "atta.agent.mcp"],
      "env": {
        "ATTA_ROOT": "<ATTA_ROOT>",
        "PYTHONPATH": "<ATTA_ROOT>",
        "ATTA_HOME": "<NEW_WS>/.atta",
        "ATTA_FAMILIES_STRICT": "1",
        "PYTHONUNBUFFERED": "1"
      }
    }
  }
}
```
*(On Linux/macOS, point `command` to `<ATTA_ROOT>/.venv/bin/python`.)*

### Step 4 — Copy `<ATTA_ROOT>/plugin/skills/atta/SKILL.md` into `<NEW_WS>/.agents/plugins/atta/skills/atta/SKILL.md`

---

## 3. Post-Install Verification Checklist

1. **CLI Kernel Check**:
   ```bash
   PYTHONPATH=<ATTA_ROOT> ATTA_FAMILIES_STRICT=1 <PYTHON> -c "import atta; from atta import engine, recipes, features, assembly, seed_hub; d=engine.doctor(deep=True); print(atta.__version__, 'ok:', d['ok'], 'recipes:', len(recipes.all_recipes()), 'ops:', len(features.FEATURE_OPS), 'mates:', len(assembly.MATE_TYPES), 'seeds:', seed_hub.stats()['total'])"
   ```
   Expected: `1.3.1beta ok: True recipes: 0 ops: 70 mates: 20 seeds: 52`.

2. **MCP End-to-End Check**:
   - Call `atta_doctor(deep=true)` → `version == "1.3.1beta"`, `ok == true`.
   - Call `atta_catalog` → `kernel_mode == "blank_slate"`, `recipes == []`.
   - Call `atta_seed(op="stats")` → confirms 52 bundled local seeds are ready.

---

## 4. Troubleshooting

- **`atta_*` tools missing**: Check paths in `.agents/plugins/atta/plugin.json` and `mcp_config.json`, enable `atta` in the Plugins panel, and reload the session.
- **`unknown_recipe` error**: Expected in 1.3.1beta's blank-slate kernel. Use `kind: "graph"` / `kind: "assembly"`, or sprout any legacy recipe from the bundled local seed hub via `atta_seed(op="sprout", seed="product.mug")`.
