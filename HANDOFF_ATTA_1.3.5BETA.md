# Atta `1.3.5beta` (`gauss-core`) Architecture & Developer Handoff

> Technical handoff summarizing the `1.3.5beta` (`gauss-core`) architecture that decouples Atta's deterministic CAD & SDF kernel from Blender, replaces the legacy `engine.py` monolith with modular `atta/core/` + 7 lazy Lego modules under `atta/modules/`, enforces the No-Mesh-Bevel Iron Law, and compresses the default MCP surface to 4 progressive tools (~1,000 schema tokens) with `notifications/tools/list_changed`.

---

## 1. Environment & Core Design Invariants

- **Version**: `1.3.5beta` (`codename: "gauss-core"`, [atta/version.py](atta/version.py); [pyproject.toml](pyproject.toml) PEP 440 `1.3.5b0`; plugins `1.3.5-beta.0`)
- **Zero-Blender Core Dependencies (Python >= 3.10)**: `numpy`, `scipy`, `trimesh`, `manifold3d`, `pillow`. Modeling, metrology, 3-state verification, `native_numpy` previews (`quad`, `zebra`, `curvature`, `normal`, `depth`, `matcap`), and `.glb` / `.3mf` / `.stl` / `.obj` / `.svg_drawing` export require **zero Blender**. Optional extras: `build123d` (analytic `.step`), `ezdxf` (`.dxf`), and optional `blender_studio` module (`.blend` / EEVEE / Cycles / QuadriFlow).
- **Zero Eager Heavy Imports**: Importing `atta`, `atta.agent.tools`, or `atta.agent.mcp` must not import `atta.assembly`, `atta.solve`, `atta.sculpt`, `atta.seeds`, `atta.perception_micro`, `atta.blender`, `atta.brep`, `atta.drawing`, `atta.engine`, `build123d`, `ezdxf`, or `bpy`.
- **Zero Internal `engine.py` Coupling**: No module under `atta/` (other than `atta/engine.py` itself) may import `atta.engine`. `atta/engine.py` stays a thin backwards-compatibility facade (<300 lines).
- **Blank-Slate Kernel Invariant**: `len(recipes.all_recipes()) == 0`; **77 pure geometry ops**, **20 assembly mates**, **53 materials**, **52 bundled local ATTA-SEED v1 seeds**, **4 core MCP tools** (`atta_model`, `atta_inspect`, `atta_deliver`, `atta_module`) + **7 lazy Lego modules**.

---

## 2. Major Architectural Upgrades (vs `1.3.2beta`)

### A. Modular Core Package (`atta/core/`)
| File | Responsibilities |
| :--- | :--- |
| [atta/core/kernel.py](atta/core/kernel.py) | Core `model`, `inspect`, `deliver`, `module`, `doctor`, `catalog`, `load_model`, `load_model_with_parts`, 3-state `verify` gate, and 3D diff. |
| [atta/core/export.py](atta/core/export.py) | 100% Blender-free native export engine: `trimesh` `.glb`/`.stl`/`.obj`, pure-Python OPC `.3mf`, optional OCCT analytic `.step` (graph & assembly), `.dxf`/`.svg_drawing`, and lazy `.blend` delegation to `blender_studio`. |
| [atta/core/preview.py](atta/core/preview.py) | Pure-NumPy + Pillow software rasterizer (`quad` 4-view sheet, Class-A `zebra`, `curvature`, `normal`, `depth`, `matcap` PNGs in tens of ms). |
| [atta/core/bevel_policy.py](atta/core/bevel_policy.py) | Enforces the **No-Mesh-Bevel Iron Law**: skips generic `finish.bevel_mm` on triangle meshes and guides agents to B-Rep `fillet`/`chamfer` (hard-surface) or SDF blends (organic). |
| [atta/core/registry.py](atta/core/registry.py) | Lazy Lego module registry, 5 runtime profiles (`core`, `mechanical`, `sculpt`, `studio`, `full`), `atta/skills/<module>.md` loader, and `tools/list_changed` listener hook. |
| [atta/engine.py](atta/engine.py) | Thin (<300-line) backwards-compatibility facade delegating to `atta.core.kernel` and `atta.modules.*`. |

### B. 7 Decoupled Lazy Lego Modules (`atta/modules/`)
| Module | Tool Name | Capabilities |
| :--- | :--- | :--- |
| `assembly` | `atta_assembly` | 20 industrial mates, sparse Lie SE(3) solver, `mass_properties`, `sweep_motion`, `tolerance_stack`, `seat_contact`, `resolve_collisions`. |
| `solver` | `atta_solve` | Inverse parameter solver (`lhs`, `rbf`, `slsqp`, `cobyla`, NSGA-II `pareto`). |
| `sculpt` | `atta_sculpt` | `QuadMesh`/DeRose SubD, spline/NURBS, Scheme 4 sparse SDF + `freeze_ports`, 2.5D canvas, STM/laser/optical `micro_scan`, `QuadAsset`. |
| `perception` | `atta_perceive` | 4-channel non-visual perception (`sem_xray`, BVH `radar`/sonar, tri-axis Reeb `pheromone` skeleton), `trace`, `compare`. |
| `seeds` | `atta_seed` | 52 bundled `ATTA-SEED v1` local parametric seeds (`search`, `inspect`, `sprout`, `eject`, `distill`, `gate`, `stats`). |
| `design` | `atta_design` | DFM audit rules (`printability`, `moldability`, `machinability`, `stability`) + `conjure`. |
| `blender_studio` | `atta_studio` | Optional Blender EEVEE/Cycles renders, `.blend` export, OpenVDB/QuadriFlow `refine_quad`. |

### C. Progressive 4-Tool MCP Surface & Agent Discoverability
| File | Capabilities |
| :--- | :--- |
| [atta/agent/tools.py](atta/agent/tools.py) | 4 ultra-compact core tool schemas (<4,200 JSON chars), dynamic module tool appending, structured error envelopes, and backward-compatible dispatch aliases for legacy scripts/DSH. |
| [atta/agent/mcp.py](atta/agent/mcp.py) | JSON-RPC 2.0 stdio server with `--profile core\|mechanical\|sculpt\|studio\|full`, `capabilities.tools.listChanged = True`, and live `notifications/tools/list_changed` emission. |
| [llms.txt](llms.txt), [SKILL.md](SKILL.md), [atta/skills/](atta/skills/) | Machine-readable quick index and 8 modular on-demand skill docs loaded via `atta_module(action="skill", module=...)`. |

---

## 3. Verification Commands

```bash
# Core v1.3.5beta gauss-core verification (cold-start, decoupling, zero-Blender E2E, MCP list_changed)
ATTA_FAMILIES_STRICT=1 pytest tests/test_v135_gauss_core.py tests/test_docs_sync.py tests/test_agent_tools.py tests/test_agent_mcp.py tests/test_install.py -q

# Full CI kernel suite
ATTA_FAMILIES_STRICT=1 pytest tests -q --tb=short

# Node DSH plugin smoke suite
node plugin/test/smoke.mjs
```
