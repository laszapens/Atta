# Atta `1.3.1beta` Architecture & Developer Handoff

> Technical handoff summarizing the `1.3.1beta` (`blank-slate-monster`) architecture, verification boundaries, and bundled local `ATTA-SEED v1` seed hub.

---

## 1. Environment & Core Design Invariants

- **Version**: `1.3.1beta` (`codename: "blank-slate-monster"`, [atta/version.py](atta/version.py); [pyproject.toml](pyproject.toml) PEP 440 `1.3.1b0`)
- **Minimal Core Dependencies (Python ≥ 3.10)**: `numpy`, `scipy`, `trimesh`, `manifold3d`, `pillow` (`pytest` for tests).
  - **No heavy hard deps**: Core geometry, perception, 2D sketch, solver, assembly, and seed modules must stay strictly **NumPy + SciPy + Manifold3D** (no `rtree`, `skimage`, `networkx`, `build123d`, or `ezdxf` required at import time; no `bpy` outside `atta/blender/`).
- **Design Iron Laws**:
  1. Never fabricate measurements; facts come from geometry and four-channel perception.
  2. Maintain the blank-slate kernel invariant (`len(recipes.all_recipes()) == 0`).
  3. Zero remote/arbitrary Python execution in seeds: `ATTA-SEED v1` accepts only declarative JSON + AST-whitelisted expressions.

---

## 2. Major Upgrades (vs `1.2.3beta`)

### A. Four-Channel Non-Visual 3D Perception
| File | Capabilities |
| :--- | :--- |
| [atta/perception_xray.py](atta/perception_xray.py) | Chunked vectorized orthographic A-buffer; SEM edge-depth ASCII + optional `2×4` Unicode Braille edges; Beer-Lambert CT wall thickness & layer maps; `scan_assembly_xray()` multi-part overlap hotspots (`!`) and gap telemetry. |
| [atta/perception_radar.py](atta/perception_radar.py) | Pure-NumPy wavefront AABB BVH (`_MeshBVH` + LRU cache, ~15× speedup); adaptive Z-tomography; 192-ray internal cavity sonar (`solid_core`/`open_cavity`/`sealed_cavity`/`through_passage`); 96-angle FFT rotational symmetry spectrum (`Cinf`, `C20`, `C24`, ...). |
| [atta/perception_pheromone.py](atta/perception_pheromone.py) | Fast A-buffer voxelization + 3D EDT inscribed radius + fused Z/X/Y tri-axis Reeb skeletons & cycle extraction + bottleneck ranking + 2-sweep Dijkstra surface geodesic tortuosity. |
| [atta/assembly_perception.py](atta/assembly_perception.py) | `discover_perceptual_ports()` sonar auto-ports; mate-interface radial/axial interference sonar; assembly pheromone topology graph (`floating_parts`, ghost mates, directional `fix`). |

### B. Blank-Slate Kernel, 70 Ops, Native 2D Sketch, Monster Solver & 20-Mate SE(3) Assembly
| Subsystem | Summary |
| :--- | :--- |
| **Blank-Slate Refactor** | Removed 14 built-in recipe modules under `atta/families/`; stripped `@recipe` from `lattice.py`, `offset_ops.py`, `text.py`; kept pure runtime extension hooks (`register/unregister/clear`) in [atta/recipes.py](atta/recipes.py) and [atta/conjure.py](atta/conjure.py). |
| **Declarative Graph + 70 Ops** | [atta/features.py](atta/features.py) + [atta/ops_engineering.py](atta/ops_engineering.py): topological `vars`, conditional `when`, `repeat` loops, reusable `macros` (with `{"$seed": "..."}` local seed imports), safe list-comprehension curves, and 13 engineering ops (`rounded_box`, `slot`, `slot_cut`, `hole`, `rib`, `boss`, `shell`, `helix`, `gear_solid`, `twist`, `taper`, `bend`, `split_plane`). |
| **Native 2D Sketch Solver** | [atta/sketch2d.py](atta/sketch2d.py): pure NumPy/SciPy 2D constraint solver (`point/line/circle/arc`, construction lines, 21 constraint keys, sparse TRF multi-start, SVD DOF & leave-one-out conflict attribution, outer/hole loop extraction), wired into `extrude`/`revolve`/`sweep` and `atta_spec(op="sketch")`. |
| **Monster Solver** | [atta/solve.py](atta/solve.py) + [atta/engine.py](atta/engine.py): algebraic pre-solver, adaptive RBF surrogate, constrained `slsqp`/`cobyla`, true NSGA-II Pareto + knee point, and first-class blank-slate `kind="graph"` solving with perceptual metrics. |
| **20-Mate SE(3) Assembly** | [atta/assembly.py](atta/assembly.py) + [atta/assembly_advanced.py](atta/assembly_advanced.py): 20 industrial mates, sparse Lie SE(3) closed-loop solver, nested `subassembly` port promotion, and MCP tool **`atta_assembly`** (`mass_properties`, `sweep_motion`, `tolerance_stack`, `seat_contact`, `resolve_collisions`). |

### C. Local `ATTA-SEED v1` Seed Hub (14th MCP Tool `atta_seed`)
- [atta/seeds.py](atta/seeds.py): RFC 8785-style canonical JSON + 16-hex BLAKE2s content addressing, dual-segment `AS1:<codon>@<hash>[~<payload>][?k=v]` codec, unified 4-stage `seed_gate` (security, OAT sensitivity, constrained LHS fuzzing, 4-channel objective phenotype passport), supporting `part`, `assembly`, and `macro` seeds.
- [atta/seed_hub.py](atta/seed_hub.py): Zero-server CAS object store + atomic `index.tsv` + bilingual BM25/codon/12-D shape-similarity RRF search; auto-mounts the repository's read-only [`seeds/`](seeds/) hub (52 verified seeds: all 46 legacy v1.2.3beta recipes + 4 `macro` genes + 2 SE(3) `assembly` seeds) alongside the user's writable workspace hub.
- Scripts & Tests: [scripts/seed_legacy_catalog.py](scripts/seed_legacy_catalog.py), [scripts/verify_seed_feasibility.py](scripts/verify_seed_feasibility.py), [tests/test_seeds.py](tests/test_seeds.py).
- **Note**: Cloud/remote seed federation and community upload pipelines remain intentionally deferred for closed-door iteration before a future release.

---

## 3. Verification Commands

```bash
# Python full suite
ATTA_FAMILIES_STRICT=1 pytest tests -q --tb=short

# Node DSH plugin smoke suite
node plugin/test/smoke.mjs

# Local bundled seed hub feasibility showcase
ATTA_FAMILIES_STRICT=1 python scripts/verify_seed_feasibility.py
```
