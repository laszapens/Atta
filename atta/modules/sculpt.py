# -*- coding: utf-8 -*-
"""Lazy Lego module: ``sculpt`` (SubD/NURBS, Scheme 4 sparse SDF, 2.5D canvas, micro_scan, QuadAsset)."""

from __future__ import annotations

from typing import Any

from atta.core.kernel import jsonable
from atta.errors import AttaError

__all__ = ["dispatch"]

_VALID_OPS = ("sculpt", "canvas_export", "canvas_apply", "micro_scan", "quad_asset")


def dispatch(op: str | None, args: dict[str, Any]) -> dict[str, Any]:
    from atta import engine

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
    return jsonable(engine.sculpt(**kwargs))
