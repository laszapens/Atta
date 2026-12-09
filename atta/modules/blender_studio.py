# -*- coding: utf-8 -*-
"""Lazy Lego module: ``blender_studio`` (optional external Blender studio plugin).

Never required for core CAD, native mesh/STEP/DXF export, or ``native_numpy``
previews.  ``atta.blender`` is imported strictly inside function bodies when
this module is explicitly called.
"""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

from atta.core.kernel import jsonable, load_model
from atta.errors import AttaError

__all__ = ["dispatch", "status"]

_VALID_OPS = ("render", "export_blend", "refine_quad", "status")


def status() -> dict[str, Any]:
    """Probe external Blender installation without failing if absent."""
    t0 = time.perf_counter()
    info: dict[str, Any] = {
        "op": "status",
        "available": False,
        "required": False,
        "path": None,
        "version": None,
        "supported": None,
        "error": None,
    }
    try:
        from atta.blender import available, blender_version, find_blender

        info["path"] = find_blender()
        info["available"] = bool(available())
        if info["available"]:
            ver = blender_version() or {}
            info["version"] = ver.get("version")
            info["version_tuple"] = ver.get("version_tuple")
            info["supported"] = bool(tuple(ver.get("version_tuple") or (0,)) >= (3, 6))
    except Exception as exc:  # noqa: BLE001
        info["error"] = f"{type(exc).__name__}: {exc}"
    info["ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return jsonable(info)


def _require_blender() -> None:
    from atta.blender import available

    if not available():
        raise AttaError(
            "blender_unavailable",
            "Optional Blender studio plugin is not installed or not on PATH",
            path="blender_studio",
            fix=(
                "Install Blender >= 3.6 or set ATTA_BLENDER; for zero-Blender workflows "
                "use atta_inspect(preview=true) and atta_deliver(formats=['glb','3mf','stl','obj','step'])"
            ),
        )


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

    _require_blender()
    t0 = time.perf_counter()

    if action == "export_blend":
        from atta import state
        from atta.blender import runtime as get_runtime

        rec, mesh, finish = load_model(args.get("model_id"))
        out_path = (
            Path(args["outdir"]).expanduser().resolve()
            if args.get("outdir")
            else state.out_dir(rec["model_id"], sub="deliver")
        )
        out_path.mkdir(parents=True, exist_ok=True)
        stem = str(args.get("name") or rec.get("name") or rec["model_id"]).replace("/", "_")
        ex = get_runtime(root=str(state.workspace())).export(
            mesh, finish, formats=["blend"], stem=stem, workdir=out_path,
        )
        return jsonable({
            "op": "export_blend",
            "model_id": rec["model_id"],
            "files": ex.get("files") or [],
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        })

    if action == "refine_quad":
        from atta import engine

        refine = dict(args.get("refine") or {})
        for key in ("voxel_size_mm", "smooth_iters", "subsurf_levels", "quadriflow", "target_faces", "preserve_sharp"):
            if key in args and args[key] is not None:
                refine[key] = args[key]
        return jsonable(
            engine.sculpt(
                op="quad_asset",
                model_id=args.get("model_id"),
                spec=args.get("spec"),
                backend="blender",
                refine=refine or None,
                freeze_ports=args.get("freeze_ports"),
                exports=args.get("exports"),
                uv_mode=str(args.get("uv_mode") or "smart"),
                crease_angle_deg=float(args.get("crease_angle_deg", 35.0)),
                commit=bool(args.get("commit", False)),
                name=args.get("name"),
                outdir=args.get("outdir"),
            )
        )

    # action == "render"
    from atta import engine

    views = args.get("views")
    if isinstance(views, str):
        views = [v.strip() for v in views.split(",") if v.strip()]
    mode = str(args.get("mode") or "studio")
    return jsonable(
        engine.preview(
            model_id=args.get("model_id"),
            views=views,
            res=int(args["res"]) if args.get("res") is not None else None,
            samples=int(args["samples"]) if args.get("samples") is not None else None,
            quality=args.get("quality"),
            mode=mode,
            outdir=args.get("outdir"),
            lighting=args.get("lighting"),
            background=args.get("background"),
            ground=args.get("ground"),
            lens_mm=float(args["lens_mm"]) if args.get("lens_mm") is not None else None,
            exposure=float(args["exposure"]) if args.get("exposure") is not None else None,
            look=args.get("look"),
            materials=args.get("materials") or args.get("material"),
            passes=args.get("passes"),
            ortho=args.get("ortho"),
        )
    )
