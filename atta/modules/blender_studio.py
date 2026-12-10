# -*- coding: utf-8 -*-
"""Lazy Lego module: ``blender_studio`` (optional external Blender studio plugin).

Never required for core CAD, native mesh/STEP/DXF export, or ``native_numpy``
previews.  All Blender, quad-pipeline, assembly, and vision imports live
strictly inside function bodies.
"""

from __future__ import annotations

from collections.abc import Mapping
import importlib
import json
from pathlib import Path
import time
from typing import Any

from atta.errors import AttaError

__all__ = ["status", "export_blend", "refine_quad", "render", "dispatch"]

_VALID_OPS = ("render", "export_blend", "refine_quad", "status")
_RENDER_MODES = ("beauty", "studio", "catalog", "dark", "clay", "diagnostic")

_OPTIONAL_NOTE = (
    "Blender is optional; core modeling, native preview, and "
    "glb/3mf/stl/obj/step export work without it."
)

_QUALITY_PROFILES: dict[str, dict[str, Any]] = {
    "draft": {"res": 512, "samples": 8, "views": ["iso"]},
    "review": {"res": 768, "samples": 24, "views": ["iso", "front", "top"]},
    "deliver": {"res": 1200, "samples": 64, "views": ["iso", "front", "top"]},
}
_QUALITY_ALIASES: dict[str, str] = {
    "draft": "draft", "preview": "draft", "low": "draft", "safe": "draft",
    "review": "review", "standard": "review", "med": "review", "medium": "review",
    "deliver": "deliver", "hero": "deliver", "high": "deliver", "final": "deliver",
}
_MODE_DEFAULTS: dict[str, dict[str, Any]] = {
    "beauty": {"lighting": "studio3", "background": "transparent", "ground": False, "lens_mm": 50.0, "look": "None", "exposure": 2.0},
    "studio": {"lighting": "studio", "background": "gradient", "ground": True, "lens_mm": 85.0, "look": "AgX - Medium High Contrast", "exposure": 1.5, "aspect": "auto"},
    "catalog": {"lighting": "catalog", "background": "gray", "ground": True, "lens_mm": 85.0, "look": "AgX - Medium High Contrast", "exposure": 1.0, "aspect": "auto"},
    "dark": {"lighting": "dark", "background": "dark", "ground": False, "lens_mm": 85.0, "look": "AgX - Punchy", "exposure": 0.0, "aspect": "auto"},
    "clay": {"lighting": "clay", "background": "gray", "ground": True, "lens_mm": 85.0, "look": "AgX - Medium High Contrast", "exposure": 1.0, "aspect": "auto"},
    "diagnostic": {"lighting": "none", "background": "dark", "ground": False, "lens_mm": 50.0, "look": "None", "exposure": 0.0, "passes": ["normal", "depth", "id", "curvature"]},
}
_MODE_VIEWS = {"studio": ["hero"], "catalog": ["iso", "front"], "dark": ["hero"], "clay": ["iso"], "diagnostic": ["iso"]}
_MODE_RES = {"studio": 1200, "catalog": 1400, "dark": 1400, "clay": 1024, "diagnostic": 900}
_MODE_SAMPLES = {"studio": 48, "catalog": 64, "dark": 64, "clay": 32, "diagnostic": 8}


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000.0, 2)


def _norm_quality(value: Any) -> str:
    return _QUALITY_ALIASES.get(str(value or "draft").strip().lower(), "draft")


def _bl_rt():
    return importlib.import_module("atta.blender.runtime")


def _unavailable(
    op: str,
    *,
    fix: str,
    t0: float,
    model_id: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from atta.core.kernel import jsonable

    out: dict[str, Any] = {
        "op": op,
        "ok": False,
        "status": "blender_studio_unavailable",
        "code": "blender_studio_unavailable",
        "available": False,
        "required": False,
        "optional_plugin": True,
        "message": "Optional Blender studio plugin is not installed or ATTA_BLENDER is invalid",
        "fix": fix,
        "note": _OPTIONAL_NOTE,
        "ms": _ms(t0),
    }
    if model_id is not None:
        out["model_id"] = model_id
    if extra:
        out.update(extra)
    return jsonable(out)


def _preset_name(material: Any) -> str:
    if isinstance(material, str):
        return material or "ceramic"
    if isinstance(material, Mapping) and isinstance(material.get("name"), str) and material["name"]:
        return material["name"]
    return "ceramic"


def _resolve_part_material(pid: str, base: Any, override: Any) -> Any:
    if isinstance(override, str) and override:
        return override
    if isinstance(override, Mapping):
        if pid in override:
            return override[pid]
        if "*" in override:
            return override["*"]
    return base or "ceramic"


def _build_render_parts(
    rec: dict[str, Any],
    mesh: Any,
    finish: dict[str, Any] | None,
    quality: str,
    materials_override: Any,
) -> list[dict[str, Any]]:
    if rec.get("kind") == "assembly":
        from atta.modules.assembly import rebuild_assembly

        built = rebuild_assembly(rec.get("spec") or {}, quality=quality)
        part_objs = built.get("parts") or {}
        parts: list[dict[str, Any]] = []
        for pid, wm in (built.get("part_meshes") or {}).items():
            base_mat = getattr(part_objs.get(pid), "material", None) or rec.get("material") or "ceramic"
            mat = _resolve_part_material(pid, base_mat, materials_override)
            f = {**dict(finish or {}), "material": _preset_name(mat)}
            parts.append({"id": pid, "mesh": wm, "finish": f, "material": mat})
        if parts:
            return parts

    pid = str(rec.get("name") or "model")
    base_mat = (finish or {}).get("material") or rec.get("material") or "ceramic"
    mat = _resolve_part_material(pid, base_mat, materials_override)
    f = {**dict(finish or {}), "material": _preset_name(mat)}
    return [{"id": pid, "mesh": mesh, "finish": f, "material": mat}]


def _summarize_analysis(images: list[dict[str, Any]], *, top_n: int = 3) -> dict[str, Any]:
    warnings: list[str] = []
    rows: list[dict[str, Any]] = []
    for im in images:
        analysis = im.get("analysis") or {}
        rows.append({
            "view": im.get("view"),
            "pass": im.get("pass"),
            "warnings": analysis.get("warnings") or [],
            "mean_zone": (analysis.get("zone_system") or {}).get("mean_zone"),
            "colorfulness": (analysis.get("color") or {}).get("colorfulness"),
        })
        for warning in analysis.get("warnings") or []:
            warnings.append(f"{im.get('view')}/{im.get('pass')}: {warning}")
    return {
        "method": "atta.vision/v1",
        "images": rows,
        "warnings": warnings[: top_n * 4],
        "note": (
            "visual flags only; verify is the geometry gate. Lighting, "
            "material and tone mapping are not traceable measurements."
        ),
    }


def status() -> dict[str, Any]:
    """Probe external Blender installation without failing if absent."""
    from atta.core.kernel import jsonable

    t0 = time.perf_counter()
    info: dict[str, Any] = {
        "op": "status",
        "available": False,
        "required": False,
        "optional_plugin": True,
        "path": None,
        "version": None,
        "supported": None,
        "error": None,
        "note": _OPTIONAL_NOTE,
    }
    try:
        bl_rt = _bl_rt()
        path = bl_rt.find_blender()
        info["path"] = path
        info["available"] = bool(path is not None)
        if info["available"]:
            ver = bl_rt.blender_version(path) or {}
            info["version"] = ver.get("version")
            info["version_tuple"] = ver.get("version_tuple")
            info["supported"] = bool(tuple(ver.get("version_tuple") or (0,)) >= (3, 6))
    except Exception as exc:  # noqa: BLE001
        info["error"] = f"{type(exc).__name__}: {exc}"
    info["ms"] = _ms(t0)
    return jsonable(info)


def export_blend(
    model_id_or_mesh: Any = None,
    *,
    model_id: str | None = None,
    outdir: str | None = None,
    out_path: str | None = None,
    name: str | None = None,
    finish: Mapping[str, Any] | None = None,
    material: Any = None,
    parts: Any = None,
) -> dict[str, Any]:
    """Export a model or Mesh to native ``.blend`` via optional Blender runtime."""
    t0 = time.perf_counter()
    is_mesh = (
        model_id_or_mesh is not None
        and hasattr(model_id_or_mesh, "verts")
        and hasattr(model_id_or_mesh, "faces")
    )
    resolved_mid = (
        model_id
        if model_id is not None
        else (None if is_mesh else (str(model_id_or_mesh) if model_id_or_mesh is not None else None))
    )

    bl_rt = _bl_rt()
    if not bl_rt.find_blender():
        fix = (
            "Install Blender >= 3.6 or set ATTA_BLENDER to its executable; "
            "zero-Blender formats (glb, 3mf, stl, obj, step, dxf, svg_drawing) "
            "are always available via atta_deliver."
        )
        return _unavailable(
            "export_blend",
            fix=fix,
            t0=t0,
            model_id=resolved_mid,
            extra={
                "files": [{
                    "format": "blend",
                    "ok": False,
                    "code": "blender_studio_unavailable",
                    "error": "Blender executable is not installed or ATTA_BLENDER is invalid",
                    "fix": fix,
                }],
            },
        )

    from atta import state
    from atta.core.kernel import jsonable, load_model, normalize_finish

    target_file = Path(out_path).expanduser().resolve() if out_path else None
    if is_mesh:
        mesh = model_id_or_mesh
        rec_id = resolved_mid
        eff_finish = normalize_finish(finish, material=material if isinstance(material, str) else None)
        work_dir = target_file.parent if target_file else (Path(outdir).expanduser().resolve() if outdir else state.workspace())
        stem = str(name or (target_file.stem if target_file else "model")).replace("/", "_")
    else:
        rec, mesh, base_finish = load_model(resolved_mid)
        rec_id = rec["model_id"]
        merged = {**dict(base_finish or {}), **(dict(finish) if isinstance(finish, Mapping) else {})}
        eff_mat = material if isinstance(material, str) else merged.get("material") or rec.get("material")
        eff_finish = normalize_finish(merged, material=eff_mat)
        work_dir = target_file.parent if target_file else (Path(outdir).expanduser().resolve() if outdir else state.out_dir(rec_id, sub="deliver"))
        stem = str(name or (target_file.stem if target_file else (rec.get("name") or rec_id))).replace("/", "_")

    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        ex = bl_rt.runtime(root=str(state.workspace())).export(
            mesh,
            eff_finish,
            formats=("blend",),
            stem=stem,
            workdir=work_dir,
            material=material if isinstance(material, Mapping) else None,
        )
    except AttaError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise AttaError(
            "blend_export_failed",
            f"Blender .blend export failed: {exc}",
            path="export_blend",
            fix="check _atta/blender/blender.log, or export zero-Blender formats via atta_deliver",
        ) from exc

    files = list(ex.get("files") or [])
    primary_path = files[0].get("path") if files and isinstance(files[0], Mapping) else None
    return jsonable({
        "op": "export_blend",
        "status": "ok",
        "model_id": rec_id,
        "path": primary_path,
        "files": files,
        "degraded": ex.get("degraded") or [],
        "ms": _ms(t0),
    })


def refine_quad(
    model_id: str | None = None,
    *,
    spec: dict[str, Any] | None = None,
    reference_model_id: str | None = None,
    refine: dict[str, Any] | None = None,
    voxel_size_mm: float | None = None,
    smooth_iters: int | None = None,
    subsurf_levels: int | None = None,
    quadriflow: bool | None = None,
    target_faces: int | None = None,
    preserve_sharp: bool | None = None,
    freeze_ports: list[dict[str, Any]] | None = None,
    exports: dict[str, str] | None = None,
    uv_mode: str = "smart",
    crease_angle_deg: float = 35.0,
    port_tol_mm: float = 0.5,
    max_hausdorff_mm: float | None = None,
    commit: bool = False,
    name: str | None = None,
    outdir: str | None = None,
) -> dict[str, Any]:
    """Headless Blender OpenVDB + QuadriFlow quad refinement + roundtrip verify."""
    t0 = time.perf_counter()
    if not _bl_rt().find_blender():
        return _unavailable(
            "refine_quad",
            fix=(
                "Install Blender >= 3.6 or set ATTA_BLENDER; for zero-Blender "
                "quad assets use atta_sculpt(op='quad_asset', backend='native')."
            ),
            t0=t0,
            model_id=model_id,
        )

    from atta import quad_pipeline as qpipe, state
    from atta.core.kernel import jsonable, load_model
    from atta.modules.sculpt import _commit_sculpt_asset, _resolve_sculpt_target, _scale_ports_mm

    rec, mesh, finish = _resolve_sculpt_target(None, spec) if spec is not None else load_model(model_id)
    ref_mesh = load_model(reference_model_id)[1] if reference_model_id else None

    ref_cfg = dict(refine or {})
    for key, val in (
        ("voxel_size_mm", voxel_size_mm),
        ("smooth_iters", smooth_iters),
        ("subsurf_levels", subsurf_levels),
        ("quadriflow", quadriflow),
        ("target_faces", target_faces),
        ("preserve_sharp", preserve_sharp),
    ):
        if val is not None:
            ref_cfg[key] = val
    if "voxel_size_mm" in ref_cfg and "voxel_size_m" not in ref_cfg:
        ref_cfg["voxel_size_m"] = float(ref_cfg.pop("voxel_size_mm")) * 1e-3

    mid_tag = rec.get("model_id") or "inline"
    work_out = Path(outdir).expanduser().resolve() if outdir else state.out_dir(mid_tag, sub="quad")
    work_out.mkdir(parents=True, exist_ok=True)

    qa = qpipe.build_quad_asset(
        mesh,
        backend="blender",
        refine=ref_cfg or None,
        freeze_ports=_scale_ports_mm(freeze_ports),
        exports=exports,
        outdir=work_out,
        name=name or str(rec.get("name") or mid_tag),
        crease_angle_deg=float(crease_angle_deg),
        uv_mode=str(uv_mode or "smart"),
        port_tol_m=float(port_tol_mm) * 1e-3,
        max_hausdorff_m=(float(max_hausdorff_mm) * 1e-3 if max_hausdorff_mm is not None else None),
        base_mesh=ref_mesh,
    )
    payload: dict[str, Any] = {
        "op": "refine_quad",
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
                qa["mesh"], rec, finish,
                name=name or f"{rec.get('name', 'part')}_quad",
                op_label="refine_quad",
                extra_meta={"quad_topology": qa["quad_stats"], "roundtrip": qa["roundtrip"]},
            )
        )
    return jsonable(payload)


def render(
    model_id: str | None = None,
    *,
    views: Any = None,
    res: int | None = None,
    samples: int | None = None,
    quality: str | None = None,
    mode: str = "studio",
    outdir: str | None = None,
    engine: str | None = None,
    device: str | None = None,
    denoise: bool | None = None,
    lighting: str | None = None,
    background: str | None = None,
    ground: bool | None = None,
    lens_mm: float | None = None,
    exposure: float | None = None,
    look: str | None = None,
    view_transform: str | None = None,
    world_strength: float | None = None,
    materials: Any = None,
    passes: Any = None,
    ortho: bool | None = None,
    distance_factor: float | None = None,
    reference: str | None = None,
    deviation_range_mm: float | None = None,
    focus: str | None = None,
    aspect: Any = None,
    focus_padding: float | None = None,
) -> dict[str, Any]:
    """Cinema-grade headless Blender EEVEE/CYCLES studio render + vision analysis."""
    t0 = time.perf_counter()
    mode_norm = str(mode or "studio").strip().lower()
    if mode_norm not in _RENDER_MODES:
        raise AttaError(
            "unsupported_mode",
            f"render mode {mode_norm!r} is not implemented",
            path="mode",
            fix="use beauty | studio | catalog | dark | clay | diagnostic",
        )

    bl_rt = _bl_rt()
    if not bl_rt.find_blender():
        return _unavailable(
            "render",
            fix=(
                "Install Blender >= 3.6 or set ATTA_BLENDER; for zero-Blender "
                "visual inspection use atta_inspect(preview=True, "
                "preview_modes=['quad', 'zebra', 'curvature'])."
            ),
            t0=t0,
            model_id=model_id,
        )

    from atta import facts as factsmod, state, vision as visionmod
    from atta.core.kernel import _now, jsonable, load_model

    rec, mesh, finish = load_model(model_id)
    q = _norm_quality(quality or rec.get("quality") or "draft")
    profile = _QUALITY_PROFILES[q]

    settings = {**_MODE_DEFAULTS[mode_norm], "passes": list(_MODE_DEFAULTS[mode_norm].get("passes") or ["beauty"])}
    if isinstance(views, str):
        view_list = [v.strip() for v in views.split(",") if v.strip()]
    elif views:
        view_list = [str(v).strip() for v in views if str(v).strip()]
    else:
        view_list = list(profile["views"] if mode_norm == "beauty" else _MODE_VIEWS[mode_norm])

    eff_res = int(res or (profile["res"] if mode_norm == "beauty" else _MODE_RES[mode_norm]))
    eff_samples = int(samples or (profile["samples"] if mode_norm == "beauty" else _MODE_SAMPLES[mode_norm]))

    if engine is not None:
        settings["engine"] = str(engine).strip().lower()
    for key, val in (
        ("device", device), ("denoise", denoise), ("lighting", lighting),
        ("background", background), ("ground", ground),
        ("lens_mm", float(lens_mm) if lens_mm is not None else None),
        ("exposure", float(exposure) if exposure is not None else None),
        ("look", look), ("view_transform", view_transform),
        ("world_strength", float(world_strength) if world_strength is not None else None),
        ("ortho", ortho),
        ("distance_factor", float(distance_factor) if distance_factor is not None else None),
        ("deviation_range_mm", float(deviation_range_mm) if deviation_range_mm is not None else None),
        ("focus", str(focus) if focus else None), ("aspect", aspect),
        ("focus_padding", float(focus_padding) if focus_padding is not None else None),
    ):
        if val is not None:
            settings[key] = val
    if passes is not None:
        settings["passes"] = [p.strip() for p in passes.split(",") if p.strip()] if isinstance(passes, str) else [str(p) for p in passes]
    if mode_norm == "diagnostic":
        settings.update({"lighting": "none", "background": "dark", "look": "None"})

    parts = _build_render_parts(rec, mesh, finish, q, materials)
    if mode_norm == "clay":
        for part in parts:
            part["material"] = "clay"
            part["finish"]["material"] = "clay"

    reference_mesh = load_model(reference)[1] if reference else None
    work = Path(outdir).expanduser().resolve() if outdir else state.out_dir(rec["model_id"], sub="preview")
    work.mkdir(parents=True, exist_ok=True)

    try:
        rendered = bl_rt.runtime(root=str(state.workspace())).render_parts(
            parts, settings=settings, views=view_list, res=eff_res,
            samples=eff_samples, workdir=work, reference=reference_mesh,
        )
    except AttaError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise AttaError(
            "preview_failed",
            f"Blender render failed: {exc}",
            path="render",
            fix="check _atta/blender/blender.log, retry at lower res, or use atta_inspect(preview=True)",
        ) from exc

    images: list[dict[str, Any]] = []
    img_keys = (
        "view", "pass", "path", "abs_path", "width", "height", "coverage",
        "content_bbox_px", "worst_ndc", "empty_frame", "render_ms", "bytes",
        "sha256", "res", "resolution", "aspect", "samples", "engine", "exact",
        "cached", "range_m", "range_mm", "note", "skipped",
    )
    for im in rendered.get("images") or []:
        row = jsonable({k: im.get(k) for k in img_keys})
        if row.get("pass") == "beauty":
            try:
                row["analysis"] = visionmod.analyze_image(row.get("abs_path"))
            except Exception as exc:  # noqa: BLE001
                row["analysis"] = {"ok": False, "code": "analysis_failed", "error": f"{type(exc).__name__}: {exc}"}
        else:
            row["analysis"] = {"ok": False, "code": "diagnostic_pass", "note": "colour/light analysis is for beauty renders"}
        images.append(row)

    beauty = [i for i in images if i.get("pass") == "beauty"]
    subject = [float((i.get("analysis") or {}).get("subject_fraction") or 0.0) for i in beauty if (i.get("analysis") or {}).get("ok")]
    gate = {
        "pass": bool(images) and all(not i.get("empty_frame") for i in images) and (not subject or min(subject) > 0.005),
        "empty_frames": [f"{i.get('view')}/{i.get('pass')}" for i in images if i.get("empty_frame")],
        "min_coverage": min([float(i.get("coverage") or 0.0) for i in images], default=0.0),
        "min_subject_fraction": min(subject) if subject else None,
    }
    analysis = _summarize_analysis(images)
    facts_card = factsmod.facts(mesh, rec)
    if rendered.get("texture_parts") or (rendered.get("finish_applied") or []):
        uv_info = ((rendered.get("finish_applied") or [{}])[0] or {}).get("uv") or {}
        density = (uv_info.get("texel") or {}).get("texel_density_px_mm") or {}
        tex_part = (rendered.get("texture_parts") or [{}])[0] or {}
        facts_card["texture"] = {
            "set_id": tex_part.get("id"), "maps": tex_part.get("maps") or [],
            "uv_mode": uv_info.get("mode"), "auto_chosen": uv_info.get("auto_chosen"),
            "uv_islands": (uv_info.get("islands") or {}).get("count"),
            "px_per_mm": density, "texel_density_px_mm": density.get("median"),
            "tile_mm": uv_info.get("tile_mm_intended"),
            "scale_mm_effective": uv_info.get("scale_mm_effective"),
            "density_error": uv_info.get("density_error"),
            "overlap_fraction": (uv_info.get("overlap") or {}).get("overlap_fraction"),
            "mirrored": uv_info.get("mirrored"),
            "world_space_assumption": uv_info.get("world_space_assumption"),
        }

    receipt = {
        "schema": "atta.preview/v3", "created_at": _now(),
        "model_id": rec["model_id"], "spec_hash": rec.get("spec_hash"), "mesh_hash": rec.get("mesh_hash"),
        "quality": q, "mode": mode_norm, "settings": settings,
        "res": eff_res, "samples": eff_samples, "views": view_list,
        "parts": [{"id": p["id"], "material": p.get("material")} for p in parts],
        "images": images, "analysis": analysis, "degraded": rendered.get("degraded") or [],
        "facts": facts_card, "gate": gate, "judgment": True,
        "note": "preview is a judgement image, not acceptance; the analysis flags lighting/colour, it does not verify geometry",
        "exact": False, "method": "atta.blender_studio/v1", "ms": _ms(t0),
    }
    receipt_path = work / "preview.json"
    receipt_path.write_text(json.dumps(jsonable(receipt), ensure_ascii=False, indent=2), encoding="utf-8")
    artifacts = {**dict(rec.get("artifacts") or {}), "preview": str(receipt_path)}
    state.touch(rec, artifacts=artifacts)

    return jsonable({
        "op": "render", "status": "ok", "model_id": rec["model_id"],
        "quality": q, "mode": mode_norm, "settings": settings, "images": images,
        "outdir": str(work), "receipt_path": str(receipt_path), "facts": facts_card,
        "analysis": analysis, "degraded": rendered.get("degraded") or [],
        "gate": gate, "metrics": rec.get("metrics"), "ms": _ms(t0),
    })


def dispatch(op: str | None, args: dict[str, Any]) -> dict[str, Any]:
    action = str(op or args.get("op") or "render").strip().lower()
    if action not in _VALID_OPS:
        raise AttaError(
            "bad_arguments",
            f"unknown blender_studio op {action!r}",
            path="op",
            fix="use one of: " + ", ".join(_VALID_OPS),
        )
    if action == "status":
        return status()
    if action == "export_blend":
        return export_blend(
            model_id=args.get("model_id"), outdir=args.get("outdir"),
            out_path=args.get("out_path"), name=args.get("name"),
            finish=args.get("finish"), material=args.get("material"),
        )
    if action == "refine_quad":
        return refine_quad(
            model_id=args.get("model_id"), spec=args.get("spec"),
            reference_model_id=args.get("reference_model_id"), refine=args.get("refine"),
            voxel_size_mm=float(args["voxel_size_mm"]) if args.get("voxel_size_mm") is not None else None,
            smooth_iters=int(args["smooth_iters"]) if args.get("smooth_iters") is not None else None,
            subsurf_levels=int(args["subsurf_levels"]) if args.get("subsurf_levels") is not None else None,
            quadriflow=bool(args["quadriflow"]) if args.get("quadriflow") is not None else None,
            target_faces=int(args["target_faces"]) if args.get("target_faces") is not None else None,
            preserve_sharp=bool(args["preserve_sharp"]) if args.get("preserve_sharp") is not None else None,
            freeze_ports=args.get("freeze_ports"), exports=args.get("exports"),
            uv_mode=str(args.get("uv_mode") or "smart"),
            crease_angle_deg=float(args.get("crease_angle_deg", 35.0)),
            port_tol_mm=float(args.get("port_tol_mm", 0.5)),
            max_hausdorff_mm=float(args["max_hausdorff_mm"]) if args.get("max_hausdorff_mm") is not None else None,
            commit=bool(args.get("commit", False)), name=args.get("name"), outdir=args.get("outdir"),
        )
    return render(
        model_id=args.get("model_id"), views=args.get("views"),
        res=int(args["res"]) if args.get("res") is not None else None,
        samples=int(args["samples"]) if args.get("samples") is not None else None,
        quality=args.get("quality"), mode=str(args.get("mode") or "studio"),
        outdir=args.get("outdir"), engine=args.get("engine"), device=args.get("device"),
        denoise=bool(args["denoise"]) if args.get("denoise") is not None else None,
        lighting=args.get("lighting"), background=args.get("background"),
        ground=bool(args["ground"]) if args.get("ground") is not None else None,
        lens_mm=float(args["lens_mm"]) if args.get("lens_mm") is not None else None,
        exposure=float(args["exposure"]) if args.get("exposure") is not None else None,
        look=args.get("look"), view_transform=args.get("view_transform"),
        world_strength=float(args["world_strength"]) if args.get("world_strength") is not None else None,
        materials=args.get("materials") or args.get("material"),
        passes=args.get("passes"),
        ortho=bool(args["ortho"]) if args.get("ortho") is not None else None,
        distance_factor=float(args["distance_factor"]) if args.get("distance_factor") is not None else None,
        reference=args.get("reference"),
        deviation_range_mm=float(args["deviation_range_mm"]) if args.get("deviation_range_mm") is not None else None,
        focus=args.get("focus"), aspect=args.get("aspect"),
        focus_padding=float(args["focus_padding"]) if args.get("focus_padding") is not None else None,
    )
