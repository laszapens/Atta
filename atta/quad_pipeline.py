# -*- coding: utf-8 -*-
"""Unified Quad Asset Pipeline & Round-Trip Ruler Verification (Atta 1.3.2beta).

Bridges Atta's pure-triangle metrology layer (``atta.mesh.Mesh``) with
production-ready quadrilateral assets (``atta.quadmesh.QuadMesh``) carrying:

* True quad/n-gon topology (either preserved directly from ``subd_cage``,
  ``loft_spline``, ``nurbs_surface``, or ``dual_contour_extract``, recovered
  headlessly via dihedral quad pairing, or remeshed via Blender 5.2.3 LTS
  C++ OpenVDB + QuadriFlow);
* Semi-sharp crease edges (``creases``);
* Named vertex weight maps (including ``atta_freeze_ports`` assembly interface
  protection weights);
* Corner UV coordinates (native box UV or Blender Smart/Angle UV);
* Mandatory **Round-Trip Ruler Verification** back in Atta: 3D Hausdorff /
  Chamfer / Volumetric IoU + exact ``port_drift_check`` + watertight topology!

Units: internal Python API uses **metres** and **degrees**; returned telemetry
reports ``*_mm`` in millimetres for LLM clarity.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import probe as _probe
from . import sculpt as _sculpt
from .errors import AttaError
from .mesh import Mesh, topology
from .quadmesh import QuadMesh

__all__ = [
    "roundtrip_verify",
    "build_quad_asset",
]


def _port_drift(base, refined, ports, tolerance):
    """Measure missing material and protrusions, including new remesh vertices."""
    drift = _sculpt.port_drift_check(base, refined, ports, tol_m=tolerance)
    if not drift["ports"]:
        return drift
    reverse = _sculpt.port_drift_check(refined, base, ports, tol_m=tolerance)
    drift["passed"] &= reverse["passed"]
    drift["max_drift_mm"] = max(drift["max_drift_mm"], reverse["max_drift_mm"])
    for row, back in zip(drift["ports"], reverse["ports"], strict=True):
        n, m = row["n_samples"], back["n_samples"]
        row.update(n_base_samples=n, n_refined_samples=m, n_samples=n + m)
        row["max_drift_mm"] = max(row["max_drift_mm"], back["max_drift_mm"])
        row["ok"] &= back["ok"]
        if n + m:
            row.pop("note", None)
            row["mean_drift_mm"] = round(
                (n * row["mean_drift_mm"] + m * back["mean_drift_mm"]) / (n + m), 4)
    return drift


def roundtrip_verify(
    base_mesh: Mesh,
    refined_mesh: Mesh,
    *,
    freeze_ports: Sequence[dict[str, Any]] | None = None,
    port_tol_m: float = 5e-4,
    max_hausdorff_m: float | None = None,
) -> dict[str, Any]:
    """Verify a refined/sculpted/quad-remeshed result back against Atta's ruler.

    Checks:
      1. Watertight closed 2-manifold topology
      2. 3D geometric deviation (Chamfer, Hausdorff p95/max, Volumetric IoU)
      3. Bidirectional surface drift samples inside every frozen port
    """
    topo = topology(refined_mesh)
    comp = _probe.compare_meshes_3d(refined_mesh, base_mesh)
    drift = _port_drift(base_mesh, refined_mesh, freeze_ports, port_tol_m)

    watertight_ok = bool(topo["closed"] and topo["non_manifold_edges"] == 0)
    port_ok = bool(drift["passed"])
    hausdorff_ok = True
    if max_hausdorff_m is not None:
        h_max_mm = comp.get("hausdorff_max_mm")
        if h_max_mm is not None and float(h_max_mm) > float(max_hausdorff_m) * 1000.0:
            hausdorff_ok = False

    issues = []
    if not watertight_ok:
        issues.append({
            "code": "roundtrip_not_watertight",
            "severity": "error",
            "message": (
                f"refined mesh is not a closed manifold "
                f"(boundary={topo['boundary_edges']}, non_manifold={topo['non_manifold_edges']})"
            ),
            "fix": "reduce voxel_size, enable make_watertight, or repair before export",
        })
    if not port_ok:
        issues.append({
            "code": "port_drift_exceeded",
            "severity": "error",
            "message": (
                f"frozen port drifted by {drift['max_drift_mm']} mm "
                f"(tolerance {drift['tol_mm']} mm)"
            ),
            "fix": "increase freeze_ports falloff, tighten voxel_size, or reduce nearby sculpt depth",
        })
    if not hausdorff_ok:
        issues.append({
            "code": "envelope_drift_exceeded",
            "severity": "warn",
            "message": (
                f"hausdorff_max_mm={comp.get('hausdorff_max_mm')} exceeded "
                f"budget {round(float(max_hausdorff_m) * 1000.0, 3)} mm"
            ),
            "fix": "tighten voxel_size or increase target_faces",
        })

    verdict = "pass" if (watertight_ok and port_ok and hausdorff_ok) else (
        "fail" if (not watertight_ok or not port_ok) else "degraded"
    )
    return {
        "verdict": verdict,
        "watertight": watertight_ok,
        "topology": {
            "closed": bool(topo["closed"]),
            "genus": topo.get("genus"),
            "n_tris": int(topo["n_tris"]),
            "non_manifold_edges": int(topo["non_manifold_edges"]),
            "boundary_edges": int(topo["boundary_edges"]),
        },
        "deviation": {
            "chamfer_mm": comp.get("chamfer_mm"),
            "hausdorff_p95_mm": comp.get("hausdorff_p95_mm"),
            "hausdorff_max_mm": comp.get("hausdorff_max_mm"),
            "volumetric_iou": comp.get("volumetric_iou"),
            "volume_delta_pct": round(
                100.0 * (refined_mesh.volume() - base_mesh.volume())
                / max(base_mesh.volume(), 1e-18), 3
            ),
        },
        "port_drift": drift,
        "issues": issues,
    }


def build_quad_asset(
    mesh: Mesh,
    *,
    backend: str = "auto",
    refine: dict[str, Any] | None = None,
    freeze_ports: Sequence[dict[str, Any]] | None = None,
    exports: dict[str, str] | None = None,
    outdir: str | Path | None = None,
    name: str = "asset",
    crease_angle_deg: float = 35.0,
    uv_mode: str = "smart",
    tile_m: float = 0.1,
    port_tol_m: float = 5e-4,
    max_hausdorff_m: float | None = None,
    base_mesh: Mesh | None = None,
) -> dict[str, Any]:
    """Convert or refine ``mesh`` into a production ``QuadMesh`` asset + Round-Trip Verify.

    ``backend``:
      * ``"native"``: 100% headless pure NumPy/SciPy (preserves upstream
        ``_quadmesh`` from ``subd_cage`` / ``loft_spline`` / ``dual_contour_extract``
        or recovers quads via dihedral pairing + box UV + port freeze weights + real Quad OBJ).
      * ``"blender"``: uses resident Blender 5.2.3 LTS C++ OpenVDB Voxel Remesh +
        QuadriFlow + Smart/Angle UV + Vertex Group port-freeze snap.
      * ``"auto"``: selects ``"blender"`` when Blender-specific remeshing
        (``voxel_size_m``, ``quadriflow=True``, ``subsurf_levels > 0``, or
        ``glb``/``blend`` export) is requested and Blender is available;
        otherwise runs ``"native"`` headlessly.
    """
    if not isinstance(mesh, Mesh) or len(mesh.faces) == 0:
        raise AttaError("bad_arg", "build_quad_asset requires a non-empty Mesh",
                        path="mesh", fix="build geometry first")

    mode = str(backend or "auto").strip().lower()
    if mode not in ("auto", "native", "blender"):
        raise AttaError("bad_arg", f"unknown quad_asset backend {mode!r}",
                        path="backend", fix="use 'auto', 'native', or 'blender'")

    ref_cfg = dict(refine or {})
    nested_ports = ref_cfg.pop("freeze_ports", None)
    if freeze_ports is None:
        freeze_ports = nested_ports
    exp_cfg = dict(exports or {})
    if outdir is not None and "obj" not in exp_cfg:
        out_p = Path(outdir)
        out_p.mkdir(parents=True, exist_ok=True)
        exp_cfg["obj"] = str(out_p / f"{name}_quad.obj")

    want_blender = bool(
        ref_cfg.get("voxel_size_m")
        or ref_cfg.get("quadriflow")
        or int(ref_cfg.get("subsurf_levels") or 0) > 0
        or int(ref_cfg.get("smooth_iters") or 0) > 0
        or "glb" in exp_cfg
        or "blend" in exp_cfg
    )

    blender_ok = False
    if mode == "blender" or (mode == "auto" and want_blender):
        import importlib
        _bl_rt = importlib.import_module("atta.blender.runtime")
        blender_ok = _bl_rt.available()

    if mode == "blender":
        if not blender_ok:
            raise AttaError(
                "blender_unavailable",
                "backend='blender' requested but Blender is not available",
                path="backend",
                fix="install Blender, set ATTA_BLENDER, or use backend='native'",
            )
        chosen = "blender"
    elif mode == "auto" and want_blender and blender_ok:
        chosen = "blender"
    else:
        chosen = "native"

    reference_for_ruler = base_mesh if base_mesh is not None else mesh
    upstream_qm = mesh.meta.get("_quadmesh") if isinstance(mesh.meta, dict) else None
    if not isinstance(upstream_qm, QuadMesh):
        upstream_qm = None

    export_receipts: dict[str, Any] = {}
    blender_meta: dict[str, Any] | None = None

    if chosen == "blender":
        bl_refine = dict(ref_cfg)
        bl_refine.setdefault("crease_angle_deg", float(crease_angle_deg))
        bl_refine.setdefault("uv_mode", str(uv_mode or "smart"))
        if "quadriflow" not in bl_refine:
            bl_refine["quadriflow"] = True

        # Align upstream semantic vertex weights (e.g. smooth_union tags) onto mesh.verts
        upstream_weights: dict[str, np.ndarray] = {}
        same_vert_layout = False
        if upstream_qm is not None:
            same_vert_layout = (
                len(upstream_qm.verts) == len(mesh.verts)
                and np.allclose(upstream_qm.verts, mesh.verts, atol=1e-9)
            )
            sem_src = {
                k: v for k, v in upstream_qm.weights.items()
                if k != "atta_freeze_ports"
            }
            if sem_src:
                if same_vert_layout:
                    upstream_weights = {k: v.copy() for k, v in sem_src.items()}
                else:
                    tmp = QuadMesh(verts=mesh.verts.copy(), faces=[]).transfer_weights_from(
                        upstream_qm.verts, sem_src, k=4
                    )
                    upstream_weights = tmp.weights

        res = _bl_rt.refine_quad(
            mesh,
            refine=bl_refine,
            exports=exp_cfg if exp_cfg else None,
            freeze_ports=list(freeze_ports) if freeze_ports is not None else None,
            quad_faces=([list(f) for f in upstream_qm.faces]
                        if (upstream_qm is not None and same_vert_layout) else None),
            vertex_weights=(upstream_weights if upstream_weights else None),
        )
        refined_tri = res["mesh"]
        creases_dict = {}
        for row in (res.get("creases") or []):
            if len(row) >= 3:
                u, v_, w = int(row[0]), int(row[1]), float(row[2])
                creases_dict[(min(u, v_), max(u, v_))] = w
        weights_map: dict[str, np.ndarray] = {}
        fw = res.get("freeze_weights")
        if fw is not None and len(fw) == len(res["verts"]):
            weights_map["atta_freeze_ports"] = np.asarray(fw, dtype=np.float64)
        sem_out_names: list[str] = []
        for wname, warr in (res.get("vertex_weights") or {}).items():
            if str(wname) != "atta_freeze_ports" and len(warr) == len(res["verts"]):
                weights_map[str(wname)] = np.asarray(warr, dtype=np.float64)
                sem_out_names.append(str(wname))

        qfaces = [tuple(int(i) for i in f) for f in (res.get("quad_faces") or [])]
        final_faces = qfaces if qfaces else [tuple(int(i) for i in f) for f in refined_tri.faces]

        # Reconstruct dominant per-face semantic face_tags after Blender retopology
        out_face_tags: list[str] | None = None
        if sem_out_names and final_faces:
            # Prefer upstream base_tag first for deterministic tie-breaking
            base_t = None
            if upstream_qm is not None and isinstance(upstream_qm.meta.get("semantic_tags"), dict):
                base_t = upstream_qm.meta["semantic_tags"].get("base_tag")
            ordered_sem = sorted(sem_out_names)
            if base_t and base_t in ordered_sem:
                ordered_sem = [base_t] + [t for t in ordered_sem if t != base_t]
            w_arrays = [weights_map[t] for t in ordered_sem]
            out_face_tags = []
            for f in final_faces:
                idx = list(f)
                best_t = ordered_sem[0]
                best_val = -1.0
                for tname, warr in zip(ordered_sem, w_arrays):
                    mv = float(np.mean(warr[idx]))
                    if mv > best_val:
                        best_val = mv
                        best_t = tname
                out_face_tags.append(best_t)

        uvs = res.get("uvs")
        uv_faces = None
        if uvs is not None and res.get("uv_loops"):
            # Map per-loop UVs cleanly if lengths match
            uv_loops = res["uv_loops"]
            if len(uv_loops) == len(qfaces):
                uv_faces = [tuple(int(i) for i in f) for f in uv_loops]
        qmesh = QuadMesh(
            verts=np.asarray(res["verts"], dtype=np.float64),
            faces=final_faces,
            creases=creases_dict,
            weights=weights_map,
            uvs=(np.asarray(uvs, dtype=np.float64) if (uvs is not None and uv_faces is not None) else None),
            uv_faces=uv_faces,
            face_tags=out_face_tags,
            meta={"backend": "blender", "blender_stats": res.get("stats")},
        )
        if qmesh.uvs is None and str(uv_mode).lower() != "none":
            qmesh = qmesh.compute_box_uv(tile_m=tile_m)
        refined_tri.meta["_quadmesh"] = qmesh
        refined_tri.meta["quad_topology"] = qmesh.stats()
        if sem_out_names:
            refined_tri.meta["semantic_tags"] = {
                "tags": sorted(sem_out_names),
                "transferred_via": "blender_bvh_barycentric",
            }
        export_receipts = dict(res.get("exports") or {})
        blender_meta = res.get("stats")
    else:
        # Pure headless native QuadAsset pipeline (zero Blender required!)
        if upstream_qm is not None:
            qmesh = QuadMesh(
                verts=upstream_qm.verts.copy(),
                faces=list(upstream_qm.faces),
                creases=dict(upstream_qm.creases),
                vertex_creases=dict(upstream_qm.vertex_creases),
                weights={k: v.copy() for k, v in upstream_qm.weights.items()},
                uvs=(upstream_qm.uvs.copy() if upstream_qm.uvs is not None else None),
                uv_faces=(list(upstream_qm.uv_faces) if upstream_qm.uv_faces is not None else None),
                face_tags=(list(upstream_qm.face_tags) if upstream_qm.face_tags is not None else None),
                meta=dict(upstream_qm.meta),
            )
        else:
            qmesh = QuadMesh.from_tri_mesh(
                mesh,
                crease_angle_deg=float(crease_angle_deg),
                pair_quads=True,
                max_quad_angle_deg=float(ref_cfg.get("max_quad_angle_deg", 25.0)),
            )

        if qmesh.uvs is None and str(uv_mode).lower() != "none":
            qmesh = qmesh.compute_box_uv(tile_m=tile_m)

        # Compute port-freeze vertex weight group directly on the QuadMesh
        if freeze_ports:
            fm = _sculpt.FreezeMask.from_specs(freeze_ports=freeze_ports)
            qmesh.weights["atta_freeze_ports"] = fm.evaluate(qmesh.verts)

        refined_tri = qmesh.to_tri_mesh(keep_quad_meta=True)
        if "obj" in exp_cfg:
            obj_rep = qmesh.export_obj(exp_cfg["obj"])
            export_receipts["obj"] = obj_rep

    # A coarse voxel grid must not silently loosen an interface tolerance.
    rt_verify = roundtrip_verify(
        reference_for_ruler,
        refined_tri,
        freeze_ports=freeze_ports,
        port_tol_m=port_tol_m,
        max_hausdorff_m=max_hausdorff_m,
    )

    return {
        "backend": chosen,
        "quad_stats": qmesh.stats(),
        "blender_stats": blender_meta,
        "exports": export_receipts,
        "roundtrip": rt_verify,
        "mesh": refined_tri,
        "quad_mesh": qmesh,
    }
