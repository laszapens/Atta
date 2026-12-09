# Atta 1.3.2beta — Antigravity Workspace Installation Guide (Agent-Readable)

> This guide enables an LLM agent in **Google Antigravity** to mount **Atta 1.3.2beta** (`sculpt-prism`) into any workspace in under 1 minute while keeping modeling artifacts isolated per workspace.

---

## 0. Highlights

- **Version**: `1.3.2beta` (`codename: "sculpt-prism"`)
- **Blank-Slate Kernel + Bundled Local Seeds**: `recipes.all_recipes() == []` in core; **52 verified `ATTA-SEED v1` seeds** (all 46 legacy v1.2.3beta recipes + 4 reusable `macro` genes + 2 SE(3) `assembly` seeds) ship in `<ATTA_ROOT>/seeds/` and are auto-mounted read-only out of the box via `atta_seed`.
- **77 Pure Python Geometry Ops**: All 70 v1.3.1beta ops plus 7 new surface/sculpt ops (`subd_cage`, `loft_spline`, `curve_network`, `stitch_patches`, `sculpt_field`, `canvas_sculpt`, `surface_displace`).
- **True QuadMesh + DeRose Semi-Sharp SubD + Spline Surfaces**: True quad subdivision without diagonal ripples, Bicubic Hermite Coons, cubic Gordon, guide-rail spline loft, 2D-blueprint curve networks, curvature-adaptive NURBS, and G1 patch stitching.
- **Scheme 4 Sparse SDF Sculpting + Scientific Micro-Perception (`atta_sculpt`)**: Local ROI 8x8x8 narrow-band sparse SDF with `freeze_ports` Wendland protection & Hermite QEF Dual Contouring, STM contact microscope, 3D laser curvature comb, 50ms headless MatCap/Zebra PNG optical scanner, 2.5D surface canvas, and unified `QuadAsset` export + Blender OpenVDB/QuadriFlow round-trip verification.
- **4-Channel Non-Visual Perception & 20-Mate SE(3) Assembly (`atta_assembly`)**: Full SEM/X-Ray/BVH radar/Reeb perception + 360° `sweep_motion`, `tolerance_stack`, `mass_properties`, `seat_contact`, `resolve_collisions`.
- **15 MCP Geometry Tools**: `atta_doctor`, `atta_catalog`, `atta_spec`, `atta_model`, `atta_variant`, `atta_describe`, `atta_verify`, `atta_preview`, `atta_deliver`, `atta_run`, `atta_conjure`, `atta_design`, `atta_assembly`, `atta_seed`, `atta_sculpt`.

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
  "displayName": "Atta 1.3.2beta",
  "version": "1.3.2-beta.0",
  "description": "Atta 1.3.2beta (sculpt-prism) blank-slate parametric CAD & sculpting kernel: 77 pure geometry ops, true Quad SubD + semi-sharp creases, Scheme 4 sparse SDF sculpting, STM/laser/zebra micro-perception, 2.5D surface canvas, 20-mate SE(3) assembly, ATTA-SEED v1 local seed hub, and 15 geometry tools.",
  "author": { "name": "Atta" },
  "suggestedPrompts": [
    "Run atta_doctor to confirm Atta 1.3.2beta is ready",
    "Build a subd_cage shell, sculpt grooves with freeze_ports via atta_sculpt(op='sculpt'), and inspect with micro_scan",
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
   Expected: `1.3.2beta ok: True recipes: 0 ops: 77 mates: 20 seeds: 52`.

2. **MCP End-to-End Check**:
   - Call `atta_doctor(deep=true)` → `version == "1.3.2beta"`, `ok == true`.
   - Call `atta_catalog` → `kernel_mode == "blank_slate"`, `recipes == []`.
   - Call `atta_seed(op="stats")` → confirms 52 bundled local seeds are ready.
   - Call `atta_sculpt(op="micro_scan", channels="all")` → confirms STM microscope, laser curvature comb, and 50ms headless MatCap/Zebra optical scanner are ready.

---

## 4. Troubleshooting

- **`atta_*` tools missing**: Check paths in `.agents/plugins/atta/plugin.json` and `mcp_config.json`, enable `atta` in the Plugins panel, and reload the session.
- **`unknown_recipe` error**: Expected in 1.3.2beta's blank-slate kernel (`0` built-in recipes). Use `kind: "graph"` / `kind: "assembly"`, or sprout any legacy recipe from the bundled local seed hub via `atta_seed(op="sprout", seed="product.mug")`.
