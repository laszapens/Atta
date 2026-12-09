# -*- coding: utf-8 -*-
"""Lazy Lego module: ``assembly`` (SE(3) multi-part solver, 20 mates, kinematics, tolerance stack).

Zero heavy top-level imports; ``atta.assembly`` and ``atta.engine`` load only
when an assembly spec or advanced assembly op is invoked.
"""

from __future__ import annotations

import json
import time
from typing import Any

from atta.core.kernel import jsonable, normalize_finish
from atta.errors import AttaError

__all__ = [
    "dispatch",
    "rebuild_assembly",
    "build_and_commit",
    "verify_assembly",
]

_VALID_OPS = (
    "mass_properties",
    "sweep_motion",
    "tolerance_stack",
    "seat_contact",
    "resolve_collisions",
    "build",
)


def rebuild_assembly(spec_obj: dict[str, Any], *, quality: str = "draft") -> dict[str, Any]:
    from atta import assembly as assemblymod

    return assemblymod.build(spec_obj, quality=quality)


def build_and_commit(
    spec_obj: dict[str, Any],
    *,
    quality: str = "draft",
    name: str | None = None,
    applied_patches: list[Any] | None = None,
    patch_delta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from atta import assembly as assemblymod, facts as factsmod, metrology, spec as specmod, state

    t0 = time.perf_counter()
    built = assemblymod.build(spec_obj, quality=quality)
    mesh = built["mesh"]
    metrics = built.get("metrics") or metrology.measure(mesh, wall=False, dihedral=True, curvature=False)
    asm = built.get("assembly") or {}
    mesh_hash = mesh.hash()
    finish = normalize_finish(spec_obj.get("finish"), material=spec_obj.get("material"))
    record: dict[str, Any] = {
        "schema": state.SCHEMA,
        "model_id": state.new_id(mesh_hash),
        "name": str(name or spec_obj.get("name") or "assembly"),
        "kind": "assembly",
        "recipe": None,
        "spec": jsonable(spec_obj),
        "spec_hash": specmod.spec_hash(spec_obj),
        "mesh_hash": mesh_hash,
        "params": {},
        "preset": None,
        "quality": quality,
        "material": finish.get("material") or spec_obj.get("material"),
        "finish": jsonable(finish),
        "expected_genus": None,
        "constraints": jsonable(spec_obj.get("constraints") or {}),
        "assumptions": jsonable(spec_obj.get("assumptions") or []),
        "metrics": jsonable(metrics),
        "objects": [str(p.get("id")) for p in asm.get("parts") or []],
        "parts": jsonable(asm.get("parts") or []),
        "placements": jsonable(built.get("placements") or {}),
        "assembly": jsonable({k: v for k, v in asm.items() if k != "part_meshes"}),
        "mass_properties": jsonable(built.get("mass_properties")),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "units": "mm",
        "exact": False,
        "artifacts": {},
    }
    rec_m = dict(record)
    rec_m["_metrics"] = metrics
    facts = factsmod.facts(mesh, rec_m, wall=False, curvature=False)
    facts.update({
        "assembly": {
            "part_count": asm.get("part_count"),
            "mates": len(asm.get("mates") or []),
            "conflicts": len(asm.get("conflicts") or []),
            "dof": (asm.get("dof") or {}).get("dof"),
            "collisions": len((asm.get("collision") or {}).get("collisions") or []),
            "min_clearance_mm": (asm.get("clearance") or {}).get("min_mm"),
        },
        "one_line": (
            "%d-part assembly, dof=%s, %d collision(s), %d mate(s)"
            % (
                int(asm.get("part_count") or 0),
                (asm.get("dof") or {}).get("dof"),
                len((asm.get("collision") or {}).get("collisions") or []),
                len(asm.get("mates") or []),
            )
        ),
    })
    record["facts"] = jsonable(facts)
    record = jsonable(record)
    state.put(record)

    out: dict[str, Any] = {
        "status": "ok",
        "model_id": record["model_id"],
        "name": record["name"],
        "kind": "assembly",
        "facts": record["facts"],
        "assembly": record["assembly"],
        "placements": record["placements"],
        "mass_properties": record["mass_properties"],
        "applied_patches": jsonable(applied_patches or []),
        "ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    if patch_delta is not None:
        out["patch_delta"] = jsonable(patch_delta)
    return out


def verify_assembly(
    rec: dict[str, Any],
    *,
    level: str = "standard",
    constraints: dict[str, Any] | None = None,
    reference: str | None = None,
) -> dict[str, Any]:
    from atta import assembly as assemblymod, facts as factsmod, state

    t0 = time.perf_counter()
    built = assemblymod.build(rec.get("spec") or {}, quality=rec.get("quality") or "draft")
    cons = dict(rec.get("constraints") or {})
    if constraints:
        cons.update(constraints)
    receipt = assemblymod.verify(built, constraints=cons, level=level)
    rec_m = dict(rec)
    if built.get("metrics") is not None:
        rec_m["_metrics"] = built["metrics"]
    card = factsmod.facts(built["mesh"], rec_m, wall=False, curvature=False)
    asm = built.get("assembly") or {}
    card.update({
        "model_id": rec.get("model_id"),
        "name": rec.get("name"),
        "quality": rec.get("quality"),
        "material": rec.get("material"),
        "assembly": {
            "part_count": asm.get("part_count"),
            "mates": len(asm.get("mates") or []),
            "conflicts": len(asm.get("conflicts") or []),
            "dof": (asm.get("dof") or {}).get("dof"),
            "collisions": len((asm.get("collision") or {}).get("collisions") or []),
            "min_clearance_mm": (asm.get("clearance") or {}).get("min_mm"),
        },
    })
    receipt["facts"] = jsonable(card)
    receipt.update({
        "model_id": rec["model_id"],
        "spec_hash": rec.get("spec_hash"),
        "mesh_hash": built["mesh"].hash(),
        "mesh_source": {"evaluated": False, "assembly": True},
        "evaluated": False,
        "reference": reference,
        "ms": round((time.perf_counter() - t0) * 1000.0, 2),
    })
    vpath = state.out_dir(rec["model_id"]) / "verify.json"
    vpath.write_text(json.dumps(jsonable(receipt), ensure_ascii=False, indent=2), encoding="utf-8")
    artifacts = dict(rec.get("artifacts") or {})
    artifacts["verify"] = str(vpath)
    state.touch(rec, artifacts=artifacts, last_verify=receipt.get("verdict"))
    receipt["receipt_path"] = str(vpath)
    return jsonable(receipt)


def dispatch(op: str | None, args: dict[str, Any]) -> dict[str, Any]:
    action = str(op or args.get("op") or "mass_properties").strip().lower()
    if action not in _VALID_OPS:
        raise AttaError(
            "bad_arguments",
            f"unknown assembly op {action!r}",
            path="op",
            fix="use one of: " + ", ".join(_VALID_OPS),
        )
    if action == "build":
        from atta.core import kernel

        spec_obj = args.get("spec")
        if not isinstance(spec_obj, dict):
            raise AttaError("bad_arguments", "assembly build requires spec", path="spec")
        return kernel.model(
            spec=spec_obj,
            patches=args.get("patches"),
            name=args.get("name"),
            material=args.get("material"),
            quality=args.get("quality"),
        )

    from atta import engine

    kwargs: dict[str, Any] = {
        "op": action,
        "model_id": args.get("model_id"),
        "spec": args.get("spec"),
        "quality": args.get("quality"),
    }
    for key in (
        "densities", "gravity_axis", "driver", "tolerances",
        "measurement", "fixed_part", "moving_part", "axis",
    ):
        if key in args and args[key] is not None:
            kwargs[key] = args[key]
    for key in (
        "support_band_mm", "clearance_threshold_mm", "tol_mm",
        "target_gap_mm", "max_travel_mm", "target_clearance_mm",
    ):
        if key in args and args[key] is not None:
            kwargs[key] = float(args[key])
    for key in ("max_nfev", "monte_carlo", "seed", "max_iters"):
        if key in args and args[key] is not None:
            kwargs[key] = int(args[key])
    for key in ("check_collision", "check_clearance", "commit"):
        if key in args and args[key] is not None:
            kwargs[key] = bool(args[key])
    return jsonable(engine.assembly(**kwargs))
