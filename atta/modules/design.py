# -*- coding: utf-8 -*-
"""Lazy Lego module: ``design`` (DFM audit rules + conjure archetype planner)."""

from __future__ import annotations

import time
from typing import Any

from atta.core.kernel import jsonable, load_model
from atta.errors import AttaError

__all__ = ["dispatch"]


def dispatch(op: str | None, args: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    action = str(op or args.get("op") or ("conjure" if args.get("label") and not args.get("model_id") else "audit")).strip().lower()
    if action not in ("audit", "conjure", "check"):
        raise AttaError(
            "bad_arguments",
            f"unknown design op {action!r}",
            path="op",
            fix="use audit | conjure",
        )

    if action == "conjure":
        from atta import conjure as conjuremod, engine

        label = args.get("label")
        if not isinstance(label, str) or not label.strip():
            raise AttaError("bad_arguments", "conjure requires label", path="label")
        style = str(args.get("style") or "neutral").strip().lower()
        if style not in conjuremod.STYLES:
            raise AttaError(
                "bad_arguments",
                f"unknown style {style!r}",
                path="style",
                fix="use one of: " + ", ".join(sorted(conjuremod.STYLES)),
            )
        return jsonable(
            engine.conjure(
                label,
                seed=int(args.get("seed", 0) or 0),
                style=style,
                size_mm=args.get("size_mm"),
                scale=float(args.get("scale", 1.0) or 1.0),
                constraints=args.get("constraints"),
                build=bool(args.get("build", False)),
                quality=str(args.get("quality") or "draft"),
                name=args.get("name"),
            )
        )

    from atta import design as designmod

    rules = args.get("rules")
    if isinstance(rules, str):
        rules = [r.strip() for r in rules.split(",") if r.strip()]
    rec, mesh, _finish = load_model(args.get("model_id"))
    report = designmod.design_report(
        mesh,
        target_size_mm=args.get("target_size_mm"),
        rules=rules,
        min_wall_mm=float(args.get("min_wall_mm", 0.8)),
        max_overhang_deg=float(args.get("max_overhang_deg", 45.0)),
        min_draft_deg=float(args.get("min_draft_deg", 1.0)),
        tool_radius_mm=float(args.get("tool_radius_mm", 3.0)),
        readability_threshold=float(args.get("readability_threshold", 0.90)),
    )
    report["op"] = "audit"
    report["model_id"] = rec.get("model_id")
    report["name"] = rec.get("name")
    report["ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return jsonable(report)
