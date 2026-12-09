# Module `assembly` -> `atta_assembly`

SE(3) multi-part mate solver, kinematics, tolerance stack-up, and collision repair. Included in profiles: `mechanical`, `full`.

## Spec v3 `kind: "assembly"` Contract
- `parts`: `[{"id": "base", "fixed": true, "graph": {...}, "ports": [{"name": "out", "origin_mm": [0,0,10], "axis": [0,0,1], "x_axis": [1,0,0]}], "attach": {"target": "...", "target_port": "...", "source_port": "...", "gap_mm": 0, "roll_deg": 0, "facing": "opposite"|"same"}}]`
- **20 Mate Types** (`mates`): `coincident`, `concentric`, `axis`, `plane`, `distance`, `angle`, `tangent`, `gear`, `insert`, `parallel`, `perpendicular`, `lock`, `point_on_plane`, `hinge`, `slider`, `ball_joint`, `cylindrical`, `slot`, `screw`, `rack_pinion`.

## Direct Tool `atta_assembly` Operations (`op`)
- `mass_properties`: `model_id` / `spec`, `densities` (`{part_id: g_cm3}`), `gravity_axis`, `support_band_mm` -> mass, CoM, 3x3 inertia, tip-over stability.
- `sweep_motion`: `driver` (`{mate_id, range_deg|range_mm, steps}`), `check_collision`, `check_clearance`, `clearance_threshold_mm`, `max_nfev`, `tol_mm` -> warm-started closed-loop SE(3) sweep + dynamic clash.
- `tolerance_stack`: `tolerances`, `measurement`, `monte_carlo` (`int`), `seed` -> Jacobian Worst-Case + 3-sigma RSS + Monte-Carlo stack-up.
- `seat_contact`: `fixed_part`, `moving_part`, `axis`, `target_gap_mm`, `max_travel_mm`, `commit` (`bool`) -> slide flush along `axis`.
- `resolve_collisions`: `target_clearance_mm`, `max_iters`, `commit` (`bool`) -> minimal-displacement clash repair.

## Call Examples
Direct tool (when `assembly` enabled):
```json
{"tool": "atta_assembly", "args": {"op": "sweep_motion", "model_id": "mdl_asm1", "driver": {"mate_id": "j1", "range_deg": [0, 90], "steps": 10}, "check_collision": true}}
```
Via `atta_module` (lazy call from `core`):
```json
{"tool": "atta_module", "args": {"action": "call", "module": "assembly", "op": "resolve_collisions", "args": {"model_id": "mdl_asm1", "target_clearance_mm": 0.2, "commit": true}}}
```
