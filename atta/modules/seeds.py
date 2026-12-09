# -*- coding: utf-8 -*-
"""Lazy Lego module: ``seeds`` (local ATTA-SEED v1 hub, 52 bundled verified seeds).

Calls ``atta.seed_hub``, ``atta.seeds``, and ``atta.core.kernel.model`` directly
without importing ``atta.engine``, ``atta.assembly``, ``atta.solve``, or ``atta.blender``.
"""

from __future__ import annotations

import time
from typing import Any

from atta.core.kernel import jsonable
from atta.errors import AttaError

__all__ = ["dispatch"]

_VALID_OPS = (
    "search",
    "inspect",
    "sprout",
    "eject",
    "distill",
    "gate",
    "delete",
    "stats",
    "rebuild_index",
)


def dispatch(op: str | None, args: dict[str, Any]) -> dict[str, Any]:
    from atta import seed_hub as hub, seeds as seedsmod, state

    t0 = time.perf_counter()
    action = str(op or args.get("op") or "search").strip().lower()
    if action not in _VALID_OPS:
        raise AttaError(
            "bad_arguments",
            f"unknown seed op {action!r}",
            path="op",
            fix="use one of: " + ", ".join(_VALID_OPS),
        )

    hub_root = args.get("hub_root")
    seed_ref = args.get("seed")

    if action == "stats":
        out = hub.stats(root=hub_root)
        out["op"] = action
        out["ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return jsonable(out)

    if action == "rebuild_index":
        out = hub.build_index(root=hub_root)
        out["op"] = action
        out["ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return jsonable(out)

    if action == "search":
        res = hub.search(
            query=args.get("query"),
            kind=args.get("kind"),
            domain=args.get("domain"),
            process=args.get("process"),
            tags=args.get("tags"),
            genus=int(args["genus"]) if args.get("genus") is not None else None,
            genus_min=int(args["genus_min"]) if args.get("genus_min") is not None else None,
            genus_max=int(args["genus_max"]) if args.get("genus_max") is not None else None,
            symmetry=args.get("symmetry"),
            cavity=args.get("cavity"),
            wall_min_mm=float(args["wall_min_mm"]) if args.get("wall_min_mm") is not None else None,
            wall_max_mm=float(args["wall_max_mm"]) if args.get("wall_max_mm") is not None else None,
            similar_to=args.get("similar_to"),
            limit=int(args.get("limit", 8)),
            root=hub_root,
        )
        res["op"] = action
        res["one_line"] = (
            f"seed search: {res['matched']}/{res['total_indexed']} matched ({res['shown']} shown)"
        )
        res["ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return jsonable(res)

    if action == "inspect":
        if not seed_ref:
            raise AttaError("bad_arguments", "inspect requires 'seed'", path="seed")
        obj = hub.get_object(str(seed_ref), root=hub_root)
        if obj is None:
            if str(seed_ref).strip().startswith(seedsmod.SEED_PREFIX):
                dec = seedsmod.decode_seed(str(seed_ref))
                tpl = dec["template"]
                return jsonable({
                    "op": action,
                    "hash": dec["hash"],
                    "codon": dec["codon"],
                    "inline": dec["inline"],
                    "name": tpl["name"],
                    "kind": tpl["kind"],
                    "domain": tpl["domain"],
                    "process": tpl["process"],
                    "tags": tpl["tags"],
                    "summary": tpl["summary"],
                    "params": tpl["params"],
                    "constraints": tpl["constraints"],
                    "presets": tpl["presets"],
                    "ms": round((time.perf_counter() - t0) * 1000.0, 2),
                })
            raise AttaError("seed_not_found", f"seed {seed_ref!r} not found", path="seed")
        tpl = obj["template"]
        return jsonable({
            "op": action,
            "hash": obj["hash"],
            "seed_uri": obj.get("seed_uri"),
            "name": tpl["name"],
            "kind": tpl["kind"],
            "domain": tpl["domain"],
            "process": tpl["process"],
            "tags": tpl["tags"],
            "summary": tpl["summary"],
            "parent": tpl.get("parent"),
            "params": tpl["params"],
            "constraints": tpl["constraints"],
            "presets": tpl["presets"],
            "phenotype": obj.get("phenotype"),
            "quality_receipt": obj.get("quality_receipt"),
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        })

    if action == "delete":
        if not seed_ref:
            raise AttaError("bad_arguments", "delete requires 'seed'", path="seed")
        out = hub.delete_seed(str(seed_ref), root=hub_root)
        out["op"] = action
        out["ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return jsonable(out)

    class _BoundHub:
        @staticmethod
        def get_object(key):
            return hub.get_object(key, root=hub_root)

    if action == "eject":
        if not seed_ref:
            raise AttaError("bad_arguments", "eject requires 'seed'", path="seed")
        out = seedsmod.eject(
            str(seed_ref),
            params=args.get("params"),
            preset=args.get("preset"),
            hub=_BoundHub,
        )
        out["op"] = action
        out["ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return jsonable(out)

    if action == "sprout":
        if not seed_ref:
            raise AttaError("bad_arguments", "sprout requires 'seed'", path="seed")
        sp_out = seedsmod.sprout(
            str(seed_ref),
            params=args.get("params"),
            preset=args.get("preset"),
            hub=_BoundHub,
        )
        if bool(args.get("register", False)) and sp_out["kind"] == "part":
            rec = seedsmod.register_as_recipe(str(seed_ref), hub=_BoundHub)
            sp_out["registered_recipe_id"] = rec.id
        if bool(args.get("build", True)) and sp_out["kind"] in ("part", "assembly"):
            from atta.core import kernel

            built = kernel.model(
                spec=sp_out["spec"],
                quality=str(args.get("quality") or "draft"),
                name=args.get("name") or sp_out["name"],
            )
            sp_out["model_id"] = built["model_id"]
            sp_out["facts"] = built.get("facts")
            if sp_out["kind"] == "assembly" and "assembly" in built:
                sp_out["assembly"] = built["assembly"]
        sp_out["op"] = action
        sp_out["ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return jsonable(sp_out)

    # distill / gate
    source_obj = args.get("macro") if args.get("macro") is not None else args.get("spec")
    src_name = args.get("name")
    if source_obj is None and args.get("model_id"):
        rec = state.get(str(args["model_id"]))
        if not rec:
            raise AttaError("no_models", f"model {args['model_id']!r} not found", path="model_id")
        source_obj = rec.get("spec")
        src_name = src_name or rec.get("name") or rec.get("model_id")
    if source_obj is None:
        raise AttaError("bad_arguments", f"{action} requires spec, macro, or model_id", path="spec")
    if not src_name:
        raise AttaError("bad_arguments", f"{action} requires name", path="name")

    res = hub.distill_and_store(
        source_obj,
        name=str(src_name),
        kind=args.get("kind"),
        params=args.get("params_schema") or args.get("params"),
        summary=str(args.get("summary") or ""),
        domain=str(args.get("domain") or "general"),
        process=str(args.get("process") or "any"),
        tags=args.get("tags"),
        constraints=args.get("constraints"),
        presets=args.get("presets"),
        parent=args.get("parent"),
        genus_rules=args.get("genus_rules"),
        thin_feature=bool(args.get("thin_feature", False)),
        root=hub_root,
        dry_run=(action == "gate" or bool(args.get("dry_run", False))),
        check_sensitivity=bool(args.get("check_sensitivity", True)),
        n_lhs=int(args.get("n_lhs", 6)),
    )
    res["op"] = action
    res["ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return jsonable(res)
