# Atta 1.4.0beta — Antigravity Workspace Installation Guide (Agent-Readable)

> This guide enables an LLM agent in **Google Antigravity** to mount **Atta 1.4.0beta** (`forma-hands`) into any workspace in under 1 minute while keeping modeling artifacts isolated per workspace. Zero Blender is required for modeling, native previews, or `.glb`/`.3mf`/`.stl`/`.obj`/`.step`/`.dxf`/`.svg_drawing`/`viewer_html`/`bundle` export.

---

## 0. Highlights

- **Version**: `1.4.0beta` (`codename: "forma-hands"`, PEP 440 `1.4.0b0`, plugins `1.4.0-beta.0`)
- **Zero-Blender Core (`atta-core`)**: 100% Python + NumPy/SciPy + `manifold3d` + `trimesh` + `pillow`. Native `.glb`/`.3mf`/`.stl`/`.obj`/`viewer_html`/`bundle` export and `native_numpy` PNG previews (`quad`, `lit`, Class-A `zebra`, `curvature`, `normal`, `depth`, `matcap`) work out of the box without Blender.
- **4-Tool Progressive MCP (`--profile core`, ~1,000 tokens)**: `atta_model`, `atta_inspect`, `atta_deliver`, `atta_module` with `capabilities.tools.listChanged = True`, `notifications/progress`, `resources`, and `prompts`.
- **7 On-Demand Lazy Lego Modules (`atta_module`)**: `assembly` (`atta_assembly`, 20 mates), `solver` (`atta_solve`), `sculpt` (`atta_sculpt`), `perception` (`atta_perceive`), `seeds` (`atta_seed`, 52 bundled `ATTA-SEED v1` seeds), `design` (`atta_design`), and optional `blender_studio` (`atta_studio`).
- **Edge Finishing Discipline**: Never use generic triangle-mesh beveling (`finish.bevel_mm`). Use exact B-Rep `fillet`/`chamfer` for hard-surface CAD, `quad_bevel`/`crease_edges` for Quad/SubD authoring, and SDF blends (`sdf_blend`, `smooth_union`, `sculpt_field`) for organic parts.
- **Blank-Slate Kernel**: `recipes.all_recipes() == []` in core; **84 pure geometry ops**, **20 assembly mates**, **53 materials**, **52 bundled local seeds**.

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

> Optional extras: `pip install -e ".[brep]"` (analytic STEP via `build123d`), `pip install -e ".[drawing]"` (DXF via `ezdxf`), or set `ATTA_BLENDER` only if you want optional `blender_studio` `.blend`/EEVEE/Cycles renders or QuadriFlow refinement.

---

## 2. Mount Into Any Antigravity Workspace (`<NEW_WS>`)

You can run the built-in installer:

```bash
python -m atta.agent.install antigravity --target <NEW_WS>/.agents/plugins/atta --create
```

Or mount manually:

### Step 1 — Create plugin directories
```text
<NEW_WS>/.agents/plugins/atta/
<NEW_WS>/.agents/plugins/atta/skills/atta/
```

### Step 2 — Write `<NEW_WS>/.agents/plugins/atta/plugin.json`
```json
{
  "name": "atta",
  "displayName": "Atta 1.4.0beta (forma-hands)",
  "version": "1.4.0-beta.0",
  "description": "Atta 1.4.0beta (forma-hands) — Universal LLM-native 3D modeling hands & zero-Blender CAD/SDF kernel.",
  "author": { "name": "Atta" },
  "suggestedPrompts": [
    "Run atta_module(action='doctor') to verify Atta 1.4.0beta forma-hands is active",
    "Build a multi-material 3D character or prop using quad_box + quad_edit or skeleton(sparse_dc) + sculpt_field with intent='asset' and lit preview",
    "Enable the assembly module via atta_module(action='enable', module='assembly') to inspect its skill and run an SE(3) assembly check"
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
      "args": ["-m", "atta.agent.mcp", "--profile", "core"],
      "env": {
        "ATTA_ROOT": "<ATTA_ROOT>",
        "PYTHONPATH": "<ATTA_ROOT>",
        "ATTA_HOME": "<NEW_WS>/.atta",
        "ATTA_PROFILE": "core",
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
   PYTHONPATH=<ATTA_ROOT> ATTA_FAMILIES_STRICT=1 <PYTHON> -c "import atta; from atta.core import kernel; from atta import recipes, features, assembly, seed_hub; d=kernel.doctor(deep=True); print(atta.__version__, atta.CODENAME, 'ok:', d['ok'], 'recipes:', len(recipes.all_recipes()), 'ops:', len(features.FEATURE_OPS), 'mates:', len(assembly.MATE_TYPES), 'seeds:', seed_hub.stats()['total'])"
   ```
   Expected: `1.4.0beta forma-hands ok: True recipes: 0 ops: 84 mates: 20 seeds: 52`.

2. **MCP End-to-End Check**:
   - Confirm initial MCP tool list has 4 tools: `atta_model`, `atta_inspect`, `atta_deliver`, `atta_module`.
   - Call `atta_module(action="doctor")` → `version == "1.4.0beta"`, `codename == "forma-hands"`, `ok == true`.
   - Call `atta_module(action="call", module="seeds", op="stats")` → confirms 52 bundled local seeds are ready.
   - Call `atta_module(action="enable", module="sculpt")` → returns `atta/skills/sculpt.md` and appends `atta_sculpt` via `tools/list_changed`.

---

## 4. Troubleshooting

- **Old `1.3.2beta` 15-tool list still appears**: Disable any global/legacy `atta` MCP entry in the Plugins Manager, keep only this workspace's `Atta 1.4.0beta (forma-hands)` plugin enabled, and start a fresh conversation.
- **`unknown_recipe` error**: Expected in Atta 1.3.x's blank-slate kernel. Use `kind: "graph"` / `kind: "assembly"`, or sprout any legacy recipe from the bundled local seed hub via `atta_module(action="call", module="seeds", op="sprout", args={"seed": "product.mug"})`.
