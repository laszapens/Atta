# Module `perception` -> `atta_perceive`

4-channel non-visual geometric perception (pure NumPy/SciPy, zero Blender, zero GPU). Designed as an objective LLM viewfinder before or alongside `native_numpy` PNG renders. Included in profiles: `sculpt`, `full`.

## 4 Non-Visual Channels (`channels`)
1. **`sem`** / **`xray`** (`sem_xray`): Orthogonal SEM silhouette bitmaps (`front`, `top`, `right`, optional `braille=true`) + X-Ray A-buffer CT thickness/internal-cavity cross-sections (`sections`).
2. **`radar`**: BVH surface radar, cavity sonar, internal void/pocket detection, and FFT rotational/bilateral symmetry analysis.
3. **`skeleton`** / **`pheromone`** (`reeb`): Tri-axis volumetric Reeb topological skeleton (critical split/merge nodes, branch arc lengths, inscribed radii `r_mm`, cycles/handles, bottleneck necks) + surface geodesic tortuosity & thin-wall hotspots.
4. **ASCII/Traits Pack** (`perceive=true`): Compact 1-line summary (`text`), `traits` (`size_mm`, `aspect`, `volume_mm3`, `closed`, `genus`, `convexity`, `symmetry`, `holes_est`), and `wall`/`curvature` stats.

## Key Parameters (`op`: `"perceive"` | `"compare"` | `"trace"`)
- `model_id`, `channels` (`"all"` | `["sem","xray","radar","skeleton"]`), `views`, `res` (`8..64`), `sections` (Z fractions), `braille` (`bool`), `wall` (`bool`), `curvature` (`bool`), `probe` (points/rays), `compare_to` (`model_id`), `trace` (`bool`).

## Call Examples
Direct tool:
```json
{"tool": "atta_perceive", "args": {"op": "perceive", "model_id": "mdl_part1", "channels": "all", "braille": true, "wall": true}}
```
Via `atta_module`:
```json
{"tool": "atta_module", "args": {"action": "call", "module": "perception", "op": "perceive", "args": {"model_id": "mdl_part1", "channels": ["xray", "radar", "skeleton"], "sections": [0.25, 0.5, 0.75]}}}
```
