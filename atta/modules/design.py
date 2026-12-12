# -*- coding: utf-8 -*-
"""Lazy Lego module: ``design`` (DFM audit rules + conjure archetype planner).

Zero heavy top-level imports; ``atta.design`` and ``atta.conjure`` load only
when invoked.
"""

from __future__ import annotations

import copy
import importlib
import time
from collections.abc import Mapping
from typing import Any

from atta.core.kernel import jsonable, load_model
from atta.errors import AttaError

__all__ = ["design", "conjure", "archetypes", "dispatch"]


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000.0, 2)


def archetypes() -> dict[str, Any]:
    """Return the conjure archetype table, styles, and human-scale anchors."""
    from atta import conjure as conjuremod

    return jsonable({
        "archetypes": conjuremod.archetypes(),
        "styles": dict(conjuremod.STYLES),
        "human_scale_mm": dict(conjuremod.HUMAN_SCALE_MM),
        "method": conjuremod.METHOD,
    })


def design(
    model_id: str | None = None,
    *,
    rules: Any = None,
    target_size_mm: Any = None,
    min_wall_mm: float = 0.8,
    max_overhang_deg: float = 45.0,
    min_draft_deg: float = 1.0,
    tool_radius_mm: float = 3.0,
    readability_threshold: float = 0.90,
    slenderness_limit: float = 15.0,
    pull_axis=(0.0, 0.0, 1.0),
    axes_mode: str = "3axis",
) -> dict[str, Any]:
    """Run DFM and form-readability rules on a built workspace model."""
    from atta import design as designmod

    t0 = time.perf_counter()
    if isinstance(rules, str):
        rules = [r.strip() for r in rules.split(",") if r.strip()]
    rec, mesh, _finish = load_model(model_id)
    report = designmod.design_report(
        mesh,
        target_size_mm=target_size_mm,
        rules=rules,
        min_wall_mm=float(min_wall_mm),
        max_overhang_deg=float(max_overhang_deg),
        min_draft_deg=float(min_draft_deg),
        tool_radius_mm=float(tool_radius_mm),
        readability_threshold=float(readability_threshold),
        slenderness_limit=float(slenderness_limit),
        pull_axis=pull_axis,
        axes_mode=axes_mode,
    )
    report["op"] = "audit"
    report["model_id"] = rec.get("model_id")
    report["name"] = rec.get("name")
    report["ms"] = _ms(t0)
    return jsonable(report)


def conjure(
    label: str,
    *,
    seed: int = 0,
    style: str = "neutral",
    size_mm: Any = None,
    scale: float = 1.0,
    constraints: dict[str, Any] | None = None,
    build: bool = False,
    quality: str = "draft",
    name: str | None = None,
) -> dict[str, Any]:
    """Plan dimensions for ``label`` with explicit provenance, optionally building it."""
    from atta import conjure as conjuremod

    t0 = time.perf_counter()
    if not isinstance(label, str) or not label.strip():
        raise AttaError("bad_arguments", "conjure requires label", path="label")

    eff_style = str(style or "neutral").strip().lower()
    if eff_style != "neutral" and conjuremod.STYLES and eff_style not in conjuremod.STYLES:
        raise AttaError(
            "bad_arguments",
            f"unknown style {eff_style!r}",
            path="style",
            fix="use neutral or one of: " + ", ".join(sorted(conjuremod.STYLES)),
        )

    plan = conjuremod.conjure(
        label,
        seed=int(seed),
        style=eff_style,
        size_mm=size_mm,
        scale=float(scale),
        constraints=constraints,
    )
    arch_raw = plan.get("archetype")
    arch_key = (
        str(arch_raw.get("key") or "blank_slate")
        if isinstance(arch_raw, Mapping)
        else str(arch_raw or "blank_slate")
    )
    raw_hint = (
        plan.get("build")
        if isinstance(plan.get("build"), Mapping)
        else plan.get("build_hint")
    )
    notes = plan.get("notes")
    if notes is None and plan.get("note") is not None:
        notes = [str(plan["note"])]

    out: dict[str, Any] = {
        "op": "conjure",
        "conjure": plan,
        "provenance": plan.get("provenance"),
        "notes": notes or [],
        "ms": None,
    }
    if not build:
        hint_op = (
            raw_hint.get("op", raw_hint.get("kind", "graph"))
            if isinstance(raw_hint, Mapping)
            else "graph"
        )
        out["next"] = [
            f"atta_design op='conjure' label={label!r} build=true",
            f"atta_model spec={{schema, model:{{kind:'graph', features:[{hint_op}]}}}}",
        ]
        out["ms"] = _ms(t0)
        return jsonable(out)

    from atta import metrology, spec as specmod
    from atta.core import kernel

    if isinstance(raw_hint, Mapping):
        hint = copy.deepcopy(dict(raw_hint))
        kind = hint.get("kind")
        if kind == "graph":
            model_plan: dict[str, Any] = {
                "kind": "graph",
                "features": hint["features"],
                "output": hint.get("output"),
            }
        elif kind == "recipe":
            recipes = importlib.import_module("atta.recipes")
            rid = hint["recipe"]
            resolved = recipes.get(rid).resolve(
                hint.get("params", {}),
                preset=hint.get("preset", "nominal"),
            )
            if resolved.blocked or resolved.applied_patches:
                raise AttaError(
                    "conjure_recipe_bounds",
                    "recipe would alter the conjured parameters",
                    path="build.params",
                    details=jsonable(resolved.issues),
                    fix="use dimensions within recipe bounds or an explicit feature graph",
                )
            model_plan = {
                "kind": "recipe",
                "id": rid,
                "params": hint.get("params", {}),
                "preset": hint.get("preset", "nominal"),
            }
        elif kind is None:
            op_name = str(hint.pop("op", "sdf_blend"))
            box = hint.pop("size_mm", None)
            if op_name == "sdf_blend" and "size" not in hint and box is not None:
                hint["size"] = box
            model_plan = {
                "kind": "graph",
                "output": "body",
                "features": [{"id": "body", "op": op_name, "args": hint}],
            }
        else:
            raise AttaError(
                "bad_arg",
                "unknown conjure build kind",
                path="build.kind",
                fix="use graph, recipe, or a legacy single op",
            )
    else:
        # Blank-slate v2 conjure plan: build exact bounding envelope matching size_mm.
        model_plan = {
            "kind": "graph",
            "output": "body",
            "features": [
                {"id": "body", "op": "box", "args": {"size": list(plan["size_mm"])}}
            ],
        }

    spec_obj: dict[str, Any] = {
        "schema": specmod.SCHEMA,
        "name": str(name or arch_key),
        "model": model_plan,
        "quality": str(quality or "draft"),
        "material": "ceramic",
        "finish": {},
        "constraints": copy.deepcopy(plan.get("constraints") or {}),
        "assumptions": list(plan.get("assumptions") or []),
    }
    built = kernel.model(spec=spec_obj, quality=quality, name=name)
    mid = built.get("model_id")
    out["model_id"] = mid
    out["facts"] = built.get("facts")
    actual = (built.get("facts") or {}).get("bbox_mm", {}).get("size")
    if actual is None:
        actual = (built.get("bbox_mm") or {}).get("size")
    if actual is None and mid:
        _, actual_mesh, _ = load_model(mid)
        actual = metrology.bbox_mm(actual_mesh)["size"]
    if actual is not None:
        plan["build_result"] = {
            "size_mm": actual,
            "delta_mm": [
                round(float(a) - float(b), 4)
                for a, b in zip(actual, plan["size_mm"])
            ],
            "source": "mesh measurement",
            "exact": False,
        }
    out["next"] = [f"atta_inspect model_id={mid}"]
    out["ms"] = _ms(t0)
    return jsonable(out)


def dispatch(op: str | None, args: dict[str, Any]) -> dict[str, Any]:
    action = str(
        op
        or args.get("op")
        or ("conjure" if args.get("label") and not args.get("model_id") else "audit")
    ).strip().lower()
    if action not in ("audit", "conjure", "check", "archetypes"):
        raise AttaError(
            "bad_arguments",
            f"unknown design op {action!r}",
            path="op",
            fix="use audit | conjure",
        )

    if action == "archetypes":
        return archetypes()

    if action == "conjure":
        return conjure(
            args.get("label", ""),
            seed=int(args.get("seed", 0) or 0),
            style=str(args.get("style") or "neutral"),
            size_mm=args.get("size_mm"),
            scale=float(args.get("scale", 1.0) or 1.0),
            constraints=args.get("constraints"),
            build=bool(args.get("build", False)),
            quality=str(args.get("quality") or "draft"),
            name=args.get("name"),
        )

    return design(
        args.get("model_id"),
        rules=args.get("rules"),
        target_size_mm=args.get("target_size_mm"),
        min_wall_mm=float(args.get("min_wall_mm", 0.8)),
        max_overhang_deg=float(args.get("max_overhang_deg", 45.0)),
        min_draft_deg=float(args.get("min_draft_deg", 1.0)),
        tool_radius_mm=float(args.get("tool_radius_mm", 3.0)),
        readability_threshold=float(args.get("readability_threshold", 0.90)),
        slenderness_limit=float(args.get("slenderness_limit", 15.0)),
        pull_axis=args.get("pull_axis", (0.0, 0.0, 1.0)),
        axes_mode=args.get("axes_mode", "3axis"),
    )
