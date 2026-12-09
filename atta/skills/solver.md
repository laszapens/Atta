# Module `solver` -> `atta_solve`

Inverse parameter solver & design-space explorer against measured 3D facts (not hand-tuned guesses). Included in profiles: `mechanical`, `full`.

## Strategies & Modes (`op` / `strategy`)
- **Sampling (`strategy="lhs"`, default)**: Latin Hypercube sampling across parameter `ranges` (`{"param": [min, max]}`), returning feasible candidates + metrics.
- **Surrogate (`strategy="rbf"`)**: Radial Basis Function surrogate search for expensive graphs/assemblies.
- **Gradient / Derivative-Free (`strategy="slsqp"` | `"cobyla"`, or `solve=true`)**: Inverse solve hitting exact `targets` (`bbox_x`, `bbox_y`, `bbox_z`, `volume_mm3`, `min_wall_mm`, `genus`, `closed`, `n_components`, `dihedral_max_deg`, `curvature_p95_deg`) within `tolerance` and `max_evaluations`.
- **Multi-Objective (`pareto=true`, NSGA-II)**: Computes non-dominated Pareto front across conflicting `objective` / `targets` + `constraints`.

## Key Parameters
- `base` (`model_id`) or `spec` (Spec v3 JSON)
- `ranges`: `{param_name: [lo, hi]}`
- `targets`: `{metric_name: target_val}` (or `{"min": ..., "max": ...}`)
- `objective`: metric name or `{metric: "min"|"max"}`
- `constraints`: verify-style bounds (`{"min_wall_mm": 1.2, "closed": true}`)
- `algebraic_constraints`: explicit expression strings (`["w >= 2 * t"]`)
- `free` / `fixed`, `initial`, `count`, `seed`, `quality` (`"draft"|"standard"`).
- Infeasible solves never fabricate a `model_id`; they return closest candidate, `violation`, and `recommendations.side_effects`.

## Call Examples
Direct tool (when `solver` enabled):
```json
{"tool": "atta_solve", "args": {"base": "mdl_part1", "solve": true, "strategy": "slsqp", "ranges": {"wall_mm": [1.0, 6.0], "height_mm": [20.0, 80.0]}, "targets": {"volume_mm3": 15000.0}, "constraints": {"min_wall_mm": 1.5}}}
```
Via `atta_module` (lazy call from `core`):
```json
{"tool": "atta_module", "args": {"action": "call", "module": "solver", "op": "solve", "args": {"base": "mdl_part1", "pareto": true, "count": 24, "ranges": {"t": [1.0, 5.0]}, "objective": {"volume_mm3": "min", "min_wall_mm": "max"}}}}
```
