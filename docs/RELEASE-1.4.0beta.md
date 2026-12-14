# Atta 1.4.0beta Release Notes (`forma-hands`)

**Version**: `1.4.0beta` (Python PEP 440 `1.4.0b0`, Plugin packages `1.4.0-beta.0`, codename `forma-hands`)  
**Default MCP Surface**: 4 Core Tools (`atta_model`, `atta_inspect`, `atta_deliver`, `atta_module`, ~1,000 tokens) + **7 On-Demand Lazy Lego Modules** · **Geometry Ops**: **84** (77 + 4 Quad/SubD + 3 Spatial Layout) · **Intents**: `manufacture` | `asset` | `scene` | `concept`

---

## Highlights — Universal LLM 3D Modeling Hands (`forma-hands`)

Atta `v1.4.0beta` broadens Atta from an industrial-first CAD kernel into **general-purpose 3D modeling hands for LLMs** while preserving 100% of the `gauss-core` CAD, SE(3) assembly, DFM, and zero-Blender infrastructure (`intent="manufacture"` default):

1. **First-Class `intent` Verification Grading (`atta/spec.py`, `atta/verify.py`)**:
   - Spec v3 and `verify()` now accept `intent`: `"manufacture"` (default strict watertight single-manifold CAD gate), `"asset"` (props/characters/game assets with multi-component & thin-shell support + `max_tris` budget), `"scene"` (multi-object grounding & composition), and `"concept"` (rapid creative blockouts).
2. **Declarative Quad/SubD Modeling Hands (`atta/quad_ops.py`, `atta/families/quad_modeling_ops.py`)**:
   - New `quad_box`, `quad_cylinder`, `quad_grid`, and 9-op `quad_edit` (`extrude_face`, `inset_face`, `quad_bevel`, `loop_cut`, `bridge_loops`, `crease_edges`, `transform_faces`, `mirror_weld`, `tag_faces`) with DeRose semi-sharp Catmull-Clark subdivision and full per-triangle `face_tags` / `uvs` propagation.
   - `bevel_policy.py` recognizes all 3 clean edge strategies: B-Rep (`fillet`/`chamfer`), Quad/SubD (`quad_bevel`/`crease_edges`), and SDF (`smooth_union`/`sdf_blend`/`sculpt_field`).
3. **Expressive Form-First → Sparse SDF Sculpt Pipeline (`atta/form.py`, `atta/sculpt.py`)**:
   - `skeleton` adds anisotropic `profile_scale`, `roll_deg`, `radius_mid_mm`/`bulge`, forward-kinematics `pose`, semantic `tag` propagation, and `backend="sparse_dc"` outputting live `_sparse_sdf`.
   - `silhouette` adds smooth `smooth_mm` visual-hull rounding and `backend="sparse_dc"`.
   - `sculpt_field` gains lossless `reuse_sdf`, bilateral symmetry (`mirror_x`, `mirror_y`), non-deforming `paint_tag` region tagging, and automatic `face_tags` extraction.
4. **Semantic Spatial Layout & Surface Scattering (`atta/layout.py`, `atta/families/layout_ops.py`)**:
   - BVH-grounded `ground`, `place_on`, `next_to`, `facing`, Poisson-disk `scatter_on_surface`, Wang-RMF `distribute_along_curve`, and `resolve_layout`, exposed as graph ops `place_on`, `scatter_on`, `distribute_along_curve`.
5. **Multi-Material Appearance, AO Baking & Colored Previews (`atta/appearance.py`, `atta/core/export.py`, `atta/core/preview.py`, `atta/core/viewer.py`)**:
   - Spec v3 `material_map` & `bake_ao`: BVH hemisphere vertex AO baking, multi-material PBR primitive splitting + `COLOR_0` + `TEXCOORD_0` in native `.glb`, zero-Blender `lit` (alias `albedo`) colored preview mode, and colored shading in offline `viewer.html`.
6. **Engineering & Infrastructure Hardening (from `v1.3.7beta` baseline)**:
   - Includes persistent L2 disk Merkle DAG cache (`_dag_cache.py`), deterministic multi-process `solver` / `tolerance_stack`, `_accel.py` + optional `native/atta_accel/` Rust scaffold, MCP `notifications/progress` + `resources` + `prompts`, HTTP bridge security hardening, workspace `gc`, `.atta-bundle.zip`, and full 70-file multi-OS CI matrix (`ruff` + Linux Python 3.10/3.12/3.13 + Windows Python 3.12).
