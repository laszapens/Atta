# -*- coding: utf-8 -*-
"""Lazy Lego module: ``perception`` (4-channel non-visual SEM/X-Ray, radar, Reeb skeleton)."""

from __future__ import annotations

import time
from typing import Any

from atta.core.kernel import jsonable, load_model
from atta.errors import AttaError

__all__ = ["dispatch"]

_CHANNEL_ALIASES = {
    "sem": "sem_xray",
    "xray": "sem_xray",
    "sem_xray": "sem_xray",
    "radar": "radar",
    "skeleton": "pheromone",
    "reeb": "pheromone",
    "pheromone": "pheromone",
    "all": "all",
}


def _normalize_channels(raw: Any):
    if raw is None:
        return "all"
    if isinstance(raw, str):
        parts = [p.strip().lower() for p in raw.split(",") if p.strip()]
        if not parts:
            return "all"
        mapped = [_CHANNEL_ALIASES.get(p, p) for p in parts]
        if "all" in mapped:
            return "all"
        return mapped[0] if len(mapped) == 1 else list(dict.fromkeys(mapped))
    if isinstance(raw, (list, tuple)):
        mapped = [_CHANNEL_ALIASES.get(str(p).strip().lower(), str(p).strip().lower()) for p in raw]
        if "all" in mapped:
            return "all"
        return list(dict.fromkeys(mapped))
    return raw


def dispatch(op: str | None, args: dict[str, Any]) -> dict[str, Any]:
    from atta import facts as factsmod, perception as pmod

    t0 = time.perf_counter()
    action = str(op or args.get("op") or "perceive").strip().lower()
    if action not in ("perceive", "compare", "trace"):
        raise AttaError(
            "bad_arguments",
            f"unknown perception op {action!r}",
            path="op",
            fix="use perceive | compare | trace",
        )

    rec, mesh, _finish = load_model(args.get("model_id"))
    views_raw = args.get("views")
    if isinstance(views_raw, str):
        view_list = [v.strip() for v in views_raw.split(",") if v.strip()]
    elif isinstance(views_raw, (list, tuple)):
        view_list = [str(v).strip() for v in views_raw if str(v).strip()]
    else:
        view_list = list(pmod.DEFAULT_VIEWS)

    res = int(args.get("res", 24))
    sections_raw = args.get("sections")
    if isinstance(sections_raw, (int, float)):
        sec_list = [float(sections_raw)]
    elif isinstance(sections_raw, str):
        sec_list = [float(s) for s in sections_raw.split(",") if s.strip()]
    elif isinstance(sections_raw, (list, tuple)):
        sec_list = [float(s) for s in sections_raw]
    else:
        sec_list = list(pmod.DEFAULT_SECTIONS)

    wall = bool(args.get("wall", False))
    curvature = bool(args.get("curvature", False))
    facts_card = factsmod.facts(mesh, rec, wall=wall, curvature=curvature)

    if action == "trace":
        return jsonable({
            "op": "trace",
            "model_id": rec["model_id"],
            "facts": facts_card,
            "trace": pmod.trace(rec, mesh),
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        })

    if action == "compare":
        other_id = args.get("compare_to") or args.get("reference")
        if not other_id:
            raise AttaError("bad_arguments", "compare requires compare_to model_id", path="compare_to")
        _, other_mesh, _ = load_model(str(other_id))
        return jsonable({
            "op": "compare",
            "model_id": rec["model_id"],
            "compare_to": str(other_id),
            "facts": facts_card,
            "diff": pmod.diff(other_mesh, mesh, views=view_list, res=res),
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        })

    channels = _normalize_channels(args.get("channels"))
    braille = bool(args.get("braille", False))
    pack = pmod.perceive(
        mesh,
        rec,
        views=view_list,
        res=res,
        sections=sec_list,
        wall=wall,
        curvature=curvature,
        channels=channels,
        braille=braille,
    )

    asm_pack = None
    if rec.get("kind") == "assembly":
        from atta import assembly as assemblymod

        built_asm = assemblymod.build(rec.get("spec") or {}, quality=rec.get("quality") or "draft")
        asm_pack = assemblymod.perceive(
            built_asm,
            views=view_list or ["front", "top", "iso"],
            width=max(32, min(64, res * 2)),
            include_part_pheromone=(channels == "all"),
        )

    out: dict[str, Any] = {
        "op": "perceive",
        "model_id": rec["model_id"],
        "facts": facts_card,
        "perception": pack,
        "ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    if asm_pack is not None:
        out["assembly_perception"] = asm_pack
    if args.get("compare_to"):
        _, other_mesh, _ = load_model(str(args["compare_to"]))
        out["diff"] = pmod.diff(other_mesh, mesh, views=view_list, res=res)
    if args.get("trace"):
        out["trace"] = pmod.trace(rec, mesh)
    return jsonable(out)
