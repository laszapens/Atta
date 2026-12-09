# -*- coding: utf-8 -*-
"""Lazy Lego module: ``sculpt`` (Scheme 4 sparse SDF, 2.5D canvas, micro_scan, QuadAsset).

Zero eager heavy imports; all geometry, metrology, perception, and kernel
helpers load strictly on demand inside function bodies.
"""

from __future__ import annotations

import importlib
from pathlib import Path
import time
from typing import Any

from atta.errors import AttaError

__all__ = ["sculpt", "dispatch"]

_VALID_OPS = ("sculpt", "canvas_export", "canvas_apply", "micro_scan", "quad_asset")


def _str_list(raw: Any, default: tuple[str, ...]) -> tuple[str, ...]:
    if raw is None:
        return default
    if isinstance(raw, str):
        items = [x.strip() for x in raw.split(",") if x.strip()]
        return tuple(items) if items else default
    items = [str(x).strip() for x in raw if str(x).strip()]
    return tuple(items) if items else default


def _summary(rec: dict[str, Any]) -> dict[str, Any]:
    return {
        "model_id": rec.get("model_id"),
        "name": rec.get("name"),
        "kind": rec.get("kind"),
        "recipe": rec.get("recipe"),
        "quality": rec.get("quality"),
        "material": rec.get("material"),
        "spec_hash": rec.get("spec_hash"),
        "mesh_hash": rec.get("mesh_hash"),
        "expected_genus": rec.get("expected_genus"),
        "created": rec.get("created"),
    }


def _scale_ports_mm(raw_ports: Any) -> list[dict[str, Any]]:
    if not raw_ports:
        return []
    from atta.families.surface_sculpt_ops import _scale_ports

    return _scale_ports(raw_ports, 1e-3, "freeze_ports")


def _scale_boxes_mm(raw_boxes: Any) -> list[dict[str, Any]]:
    if not raw_boxes:
        return []
    from atta.families.surface_sculpt_ops import _scale_boxes

    return _scale_boxes(raw_boxes, 1e-3, "freeze_boxes")


def _resolve_sculpt_target(
    model_id: str | None,
    spec: dict[str, Any] | None,
) -> tuple[dict[str, Any], Any, dict[str, Any]]:
    from atta.core.kernel import load_model, normalize_finish

    if spec is None:
        return load_model(model_id)

    from atta import features, spec as specmod

    comp = specmod.compile_spec(spec)
    if not comp.get("ok"):
        raise AttaError(
            "bad_spec",
            "spec failed compilation",
            path="spec",
            fix="fix spec validation errors first",
            details=comp.get("errors"),
        )
    c = comp["compiled"]
    base_finish: dict[str, Any] = {}
    if c["kind"] == "assembly":
        asm_mod = importlib.import_module("atta.modules.assembly")
        mesh = asm_mod.rebuild_assembly(spec, quality=c["quality"])["mesh"]
    elif c["kind"] == "recipe":
        recipes = importlib.import_module("atta.recipes")
        mesh, base_finish = recipes.get(c["recipe"]).build_shape(c["params_m"], c["quality"])
    else:
        mesh = features.evaluate(
            c["features"],
            params=c.get("params_m") or {},
            units=c.get("units", "mm"),
            output=c.get("output"),
            vars=c.get("vars"),
            macros=c.get("macros"),
        )
    finish = normalize_finish(
        {**(base_finish or {}), **(spec.get("finish") or {})},
        material=spec.get("material"),
    )
    rec = {
        "model_id": None,
        "name": spec.get("name") or "sculpt_spec",
        "spec": spec,
        "quality": c["quality"],
        "finish": finish,
    }
    return rec, mesh, finish


def _commit_sculpt_asset(
    mesh: Any,
    parent_rec: dict[str, Any] | None,
    finish: dict[str, Any],
    *,
    name: str,
    op_label: str,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist a sculpted / canvas-displaced / quad-refined mesh in workspace state."""
    from atta import facts as factsmod, metrology, spec as specmod, state
    from atta.core.kernel import _now, jsonable

    mesh_hash = mesh.hash()
    cache_k = state.cache_key("sculpt_asset", op_label, mesh_hash)
    state.save_mesh(cache_k, mesh)
    metrics = metrology.measure(mesh, wall=False, dihedral=True, curvature=False)
    geom_meta = jsonable(dict(mesh.meta or {}))
    if extra_meta:
        geom_meta.update(jsonable(extra_meta))

    parent_spec = (parent_rec.get("spec") if isinstance(parent_rec, dict) else None) or {
        "schema": specmod.SCHEMA,
        "name": str(name),
        "model": {"kind": "graph", "units": "mm", "features": []},
        "quality": "draft",
        "material": finish.get("material") or "clay",
    }
    record: dict[str, Any] = {
        "schema": state.SCHEMA,
        "model_id": state.new_id(mesh_hash),
        "name": str(name),
        "kind": "sculpt_asset",
        "recipe": None,
        "parent_model_id": parent_rec.get("model_id") if isinstance(parent_rec, dict) else None,
        "cached_mesh_key": cache_k,
        "spec": jsonable(parent_spec),
        "spec_hash": specmod.spec_hash(parent_spec),
        "mesh_hash": mesh_hash,
        "params": {},
        "geometry": geom_meta,
        "preset": None,
        "quality": (parent_rec.get("quality") if isinstance(parent_rec, dict) else "draft") or "draft",
        "material": finish.get("material"),
        "finish": jsonable(finish),
        "expected_genus": None,
        "constraints": jsonable(parent_spec.get("constraints") or {}),
        "assumptions": [],
        "metrics": jsonable(metrics),
        "objects": [str(name)],
        "created": _now(),
        "units": "mm",
        "exact": False,
        "artifacts": {},
    }
    rec_with_m = dict(record)
    rec_with_m["_metrics"] = metrics
    record["facts"] = jsonable(factsmod.facts(mesh, rec_with_m, wall=False, curvature=False))
    record = jsonable(record)
    state.put(record)
    return {
        "model_id": record["model_id"],
        "model": _summary(record),
        "metrics": jsonable(metrics),
        "facts": record["facts"],
    }


def _run_optical(
    mesh: Any,
    reference_mesh: Any,
    *,
    views: Any,
    modes: Any,
    res: int,
    work_out: Path,
    zebra_freq: float,
) -> dict[str, Any]:
    from atta import perception_micro as pmicro

    return pmicro.optical_scan(
        mesh,
        views=_str_list(views, ("iso", "front")),
        modes=_str_list(modes, ("matcap", "zebra")),
        res=int(res),
        outdir=str(work_out),
        reference_mesh=reference_mesh,
        zebra_freq=float(zebra_freq),
    )


def sculpt(
    *,
    op: str = "micro_scan",
    model_id: str | None = None,
    spec: dict[str, Any] | None = None,
    reference_model_id: str | None = None,
    # Scheme 4 sparse SDF sculpt args (mm)
    ops: list[dict[str, Any]] | None = None,
    voxel_size_mm: float | None = None,
    roi_bbox_mm: list | None = None,
    freeze_ports: list[dict[str, Any]] | None = None,
    freeze_boxes: list[dict[str, Any]] | None = None,
    qef_lambda: float = 0.05,
    sharp_angle_deg: float = 35.0,
    clamp_margin: float = 0.0,
    post_smooth_iters: int = 2,
    reproject_sdf: bool = False,
    base_tag: str = "base",
    band_voxels: int = 3,
    max_bricks: int = 16000,
    # STM / 2.5D canvas args (mm)
    center_mm: list[float] | None = None,
    radius_mm: float | None = None,
    up_hint: list[float] | None = None,
    canvas_spec: dict[str, Any] | None = None,
    strokes: list[dict[str, Any]] | None = None,
    heightmap: Any = None,
    depth_mm: float = 2.0,
    canvas_mode: str = "mesh",
    vdm: bool = False,
    max_edge_mm: float | None = None,
    edge_falloff: float = 0.15,
    # Micro-scan args
    channels: Any = None,
    grid_res: int = 48,
    plane_origin_mm: list[float] | None = None,
    plane_normal: list[float] | None = None,
    roi_center_mm: list[float] | None = None,
    roi_radius_mm: float | None = None,
    views: Any = None,
    modes: Any = None,
    res: int = 384,
    zebra_freq: float = 10.0,
    # Quad asset args
    backend: str = "auto",
    refine: dict[str, Any] | None = None,
    exports: dict[str, str] | None = None,
    crease_angle_deg: float = 35.0,
    uv_mode: str = "smart",
    port_tol_mm: float = 0.5,
    max_hausdorff_mm: float | None = None,
    # Common flags
    optical: bool = False,
    commit: bool = False,
    name: str | None = None,
    outdir: str | None = None,
) -> dict[str, Any]:
    """Sculpt, Scientific Micro-Perception, 2.5D Canvas & Quad Asset orchestration."""
    from atta import state
    from atta.core.kernel import _ms, jsonable, load_model

    t0 = time.perf_counter()
    action = str(op or "micro_scan").strip().lower()
    if action not in _VALID_OPS:
        raise AttaError(
            "bad_arguments",
            f"unknown sculpt op {action!r}",
            path="op",
            fix="use one of: " + ", ".join(_VALID_OPS),
        )

    rec, mesh, finish = _resolve_sculpt_target(model_id, spec)
    ref_mesh = None
    if reference_model_id:
        _, ref_mesh, _ = load_model(reference_model_id)

    mid_tag = rec.get("model_id") or "inline"
    work_out = (
        Path(outdir).expanduser().resolve()
        if outdir
        else state.out_dir(mid_tag, sub="sculpt")
    )
    work_out.mkdir(parents=True, exist_ok=True)
    fports_m = _scale_ports_mm(freeze_ports)
    fboxes_m = _scale_boxes_mm(freeze_boxes)

    # 1. Scheme 4 Sparse Narrow-Band SDF Sculpting
    if action == "sculpt":
        if not ops or not isinstance(ops, list):
            raise AttaError(
                "bad_arg",
                "op='sculpt' requires a non-empty ops list",
                path="ops",
                fix='pass ops=[{"op":"curve_carve",...}]',
            )
        from atta import sculpt as sc_mod
        from atta.families.surface_sculpt_ops import _scale_sculpt_op

        scaled_ops = [_scale_sculpt_op(o, 1e-3, f"ops[{i}]") for i, o in enumerate(ops)]
        vs_m = float(voxel_size_mm) * 1e-3 if voxel_size_mm is not None else None
        roi_m = (
            [[float(v) * 1e-3 for v in c] for c in roi_bbox_mm]
            if roi_bbox_mm is not None
            else None
        )
        res_sc = sc_mod.sculpt_mesh_roi(
            mesh,
            scaled_ops,
            voxel_size=vs_m,
            roi_bbox=roi_m,
            freeze_ports=fports_m,
            freeze_boxes=fboxes_m,
            qef_lambda=float(qef_lambda),
            sharp_angle_deg=float(sharp_angle_deg),
            clamp_margin=float(clamp_margin),
            post_smooth_iters=int(post_smooth_iters),
            reproject_sdf=bool(reproject_sdf),
            base_tag=str(base_tag or "base"),
            band_voxels=int(band_voxels),
            max_bricks=int(max_bricks),
            port_tol_m=float(port_tol_mm) * 1e-3,
        )
        out_mesh = res_sc["mesh"]
        payload: dict[str, Any] = {
            "op": "sculpt",
            "status": "ok" if res_sc["port_drift"]["passed"] else "degraded",
            "source_model_id": rec.get("model_id"),
            "sculpt": res_sc["info"],
            "port_drift": res_sc["port_drift"],
            "quad_stats": res_sc["quads"]["stats"],
            "ms": _ms(t0),
        }
        if commit:
            payload.update(
                _commit_sculpt_asset(
                    out_mesh,
                    rec,
                    finish,
                    name=name or f"{rec.get('name', 'part')}_sculpt",
                    op_label="sculpt",
                    extra_meta={"sculpt": res_sc["info"]},
                )
            )
        if optical:
            opt = _run_optical(
                out_mesh, mesh, views=views, modes=modes, res=res,
                work_out=work_out, zebra_freq=zebra_freq,
            )
            payload["optical"] = opt
            payload["images"] = opt.get("images", [])
        return jsonable(payload)

    # 2. STM 2.5D Surface Canvas Export
    if action == "canvas_export":
        from atta import canvas2d as c2d

        c_m = [float(v) * 1e-3 for v in center_mm] if center_mm is not None else None
        r_m = (
            float(radius_mm) * 1e-3
            if radius_mm is not None
            else max(float(mesh.bbox()["diag"]) * 0.2, 0.005)
        )
        guide_png = work_out / "stm_canvas_guide.png"
        exp = c2d.export_stm_canvas(
            mesh,
            center=c_m,
            radius=r_m,
            res=max(64, min(512, int(res if res <= 512 else 256))),
            out_png=str(guide_png),
            freeze_ports=fports_m,
            up_hint=up_hint,
        )
        exp["op"] = "canvas_export"
        exp["source_model_id"] = rec.get("model_id")
        exp["ms"] = _ms(t0)
        return jsonable(exp)

    # 3. 2.5D Surface Canvas Apply (heightmap / strokes / VDM -> 3D)
    if action == "canvas_apply":
        from atta import canvas2d as c2d, sculpt as sc_mod

        cspec = canvas_spec
        if cspec is None:
            c_m = [float(v) * 1e-3 for v in center_mm] if center_mm is not None else None
            r_m = (
                float(radius_mm) * 1e-3
                if radius_mm is not None
                else max(float(mesh.bbox()["diag"]) * 0.2, 0.005)
            )
            cspec = c2d.export_stm_canvas(
                mesh, center=c_m, radius=r_m, res=256,
                freeze_ports=fports_m, up_hint=up_hint,
            )["canvas_spec"]
        source = strokes if strokes is not None else heightmap
        if source is None:
            raise AttaError(
                "bad_arg",
                "canvas_apply requires 'strokes' or 'heightmap'",
                path="strokes",
                fix='pass strokes=[{"op":"line",...}] or heightmap=<png_path>',
            )
        out_mesh, rep = c2d.apply_canvas_to_mesh(
            mesh,
            cspec,
            source,
            depth_mm=float(depth_mm),
            mode=str(canvas_mode or "mesh"),
            vdm=bool(vdm),
            max_edge_mm=max_edge_mm,
            freeze_ports=fports_m,
            edge_falloff=float(edge_falloff),
        )
        drift = sc_mod.port_drift_check(mesh, out_mesh, fports_m, tol_m=float(port_tol_mm) * 1e-3)
        payload = {
            "op": "canvas_apply",
            "status": "ok" if drift["passed"] else "degraded",
            "source_model_id": rec.get("model_id"),
            "canvas_report": rep,
            "port_drift": drift,
            "ms": _ms(t0),
        }
        if commit:
            payload.update(
                _commit_sculpt_asset(
                    out_mesh,
                    rec,
                    finish,
                    name=name or f"{rec.get('name', 'part')}_canvas",
                    op_label="canvas_apply",
                    extra_meta={"canvas_sculpt": rep},
                )
            )
        if optical:
            opt = _run_optical(
                out_mesh, mesh, views=views, modes=modes, res=res,
                work_out=work_out, zebra_freq=zebra_freq,
            )
            payload["optical"] = opt
            payload["images"] = opt.get("images", [])
        return jsonable(payload)

    # 4. Scientific Micro-Perception (STM + Laser Curvature Comb + 50ms Optical)
    if action == "micro_scan":
        from atta import perception_micro as pmicro

        if channels is None:
            ch_list = ["stm", "laser", "optical"]
        elif isinstance(channels, str):
            ch_list = (
                ["stm", "laser", "optical"]
                if channels.strip().lower() == "all"
                else [c.strip().lower() for c in channels.split(",") if c.strip()]
            )
        else:
            ch_list = [str(c).strip().lower() for c in channels]

        images: list[dict[str, Any]] = []
        result: dict[str, Any] = {
            "op": "micro_scan",
            "status": "ok",
            "model_id": rec.get("model_id"),
            "channels": ch_list,
        }
        diag = float(mesh.bbox()["diag"])

        if "stm" in ch_list:
            c_m = [float(v) * 1e-3 for v in center_mm] if center_mm is not None else None
            r_m = float(radius_mm) * 1e-3 if radius_mm is not None else max(diag * 0.2, 0.005)
            stm_res = pmicro.stm_scan(
                mesh,
                center=c_m,
                radius=r_m,
                up_hint=up_hint,
                grid_res=int(grid_res),
                reference_mesh=ref_mesh,
                out_png=str(work_out / "stm_height.png"),
            )
            result["stm"] = stm_res
            if isinstance(stm_res.get("image"), dict):
                images.append(stm_res["image"])

        if "laser" in ch_list:
            p_org = [float(v) * 1e-3 for v in plane_origin_mm] if plane_origin_mm is not None else None
            p_nrm = tuple(float(v) for v in plane_normal) if plane_normal is not None else (0.0, 1.0, 0.0)
            rc_m = [float(v) * 1e-3 for v in roi_center_mm] if roi_center_mm is not None else None
            rr_m = float(roi_radius_mm) * 1e-3 if roi_radius_mm is not None else None
            laser_res = pmicro.laser_profile(
                mesh,
                origin=p_org,
                normal=p_nrm,
                roi_center=rc_m,
                roi_radius=rr_m,
                out_png=str(work_out / "laser_comb.png"),
            )
            result["laser"] = laser_res
            if isinstance(laser_res.get("image"), dict):
                images.append(laser_res["image"])

        if "optical" in ch_list:
            rc_m = [float(v) * 1e-3 for v in roi_center_mm] if roi_center_mm is not None else None
            rr_m = float(roi_radius_mm) * 1e-3 if roi_radius_mm is not None else None
            opt_res = pmicro.optical_scan(
                mesh,
                views=_str_list(views, ("iso", "front")),
                modes=_str_list(modes, ("matcap", "zebra")),
                res=int(res),
                outdir=str(work_out),
                roi_center=rc_m,
                roi_radius=rr_m,
                reference_mesh=ref_mesh,
                zebra_freq=float(zebra_freq),
            )
            result["optical"] = opt_res
            images.extend(opt_res.get("images") or [])

        result["images"] = images
        result["ms"] = _ms(t0)
        return jsonable(result)

    # 5. Unified Quad Asset Production & Round-Trip Ruler Verification
    from atta import quad_pipeline as qpipe

    ref_cfg = dict(refine or {})
    if "voxel_size_mm" in ref_cfg and "voxel_size_m" not in ref_cfg:
        ref_cfg["voxel_size_m"] = float(ref_cfg.pop("voxel_size_mm")) * 1e-3
    qa = qpipe.build_quad_asset(
        mesh,
        backend=str(backend or "auto"),
        refine=ref_cfg,
        freeze_ports=fports_m,
        exports=exports,
        outdir=work_out,
        name=name or str(rec.get("name") or mid_tag),
        crease_angle_deg=float(crease_angle_deg),
        uv_mode=str(uv_mode or "smart"),
        port_tol_m=float(port_tol_mm) * 1e-3,
        max_hausdorff_m=(float(max_hausdorff_mm) * 1e-3 if max_hausdorff_mm is not None else None),
        base_mesh=ref_mesh,
    )
    payload = {
        "op": "quad_asset",
        "status": qa["roundtrip"]["verdict"],
        "verdict": qa["roundtrip"]["verdict"],
        "source_model_id": rec.get("model_id"),
        "backend": qa["backend"],
        "quad_stats": qa["quad_stats"],
        "blender_stats": qa["blender_stats"],
        "exports": qa["exports"],
        "roundtrip": qa["roundtrip"],
        "ms": _ms(t0),
    }
    if commit:
        payload.update(
            _commit_sculpt_asset(
                qa["mesh"],
                rec,
                finish,
                name=name or f"{rec.get('name', 'part')}_quad",
                op_label="quad_asset",
                extra_meta={"quad_topology": qa["quad_stats"], "roundtrip": qa["roundtrip"]},
            )
        )
    if optical:
        opt = _run_optical(
            qa["mesh"], ref_mesh or mesh, views=views, modes=modes, res=res,
            work_out=work_out, zebra_freq=zebra_freq,
        )
        payload["optical"] = opt
        payload["images"] = opt.get("images", [])
    return jsonable(payload)


def dispatch(op: str | None, args: dict[str, Any]) -> dict[str, Any]:
    action = str(op or args.get("op") or "micro_scan").strip().lower()
    if action not in _VALID_OPS:
        raise AttaError(
            "bad_arguments",
            f"unknown sculpt op {action!r}",
            path="op",
            fix="use one of: " + ", ".join(_VALID_OPS),
        )

    kwargs: dict[str, Any] = {"op": action}
    for key in (
        "model_id", "spec", "reference_model_id", "ops", "roi_bbox_mm",
        "freeze_ports", "freeze_boxes", "base_tag", "center_mm", "up_hint",
        "canvas_spec", "strokes", "heightmap", "canvas_mode", "channels",
        "plane_origin_mm", "plane_normal", "roi_center_mm", "views", "modes",
        "backend", "refine", "exports", "uv_mode", "name", "outdir",
    ):
        if key in args and args[key] is not None:
            kwargs[key] = args[key]
    for key in (
        "voxel_size_mm", "qef_lambda", "sharp_angle_deg", "clamp_margin",
        "radius_mm", "depth_mm", "max_edge_mm", "edge_falloff",
        "roi_radius_mm", "zebra_freq", "crease_angle_deg", "port_tol_mm",
        "max_hausdorff_mm",
    ):
        if key in args and args[key] is not None:
            kwargs[key] = float(args[key])
    for key in ("post_smooth_iters", "band_voxels", "max_bricks", "grid_res", "res"):
        if key in args and args[key] is not None:
            kwargs[key] = int(args[key])
    for key in ("reproject_sdf", "vdm", "optical", "commit"):
        if key in args and args[key] is not None:
            kwargs[key] = bool(args[key])
    return sculpt(**kwargs)
