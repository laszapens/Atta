# -*- coding: utf-8 -*-
"""Lazy Lego module: ``assembly`` (SE(3) multi-part solver, 20 mates, kinematics, tolerance stack).

Zero heavy top-level imports; ``atta.assembly`` and ``atta.assembly_advanced``
load only when an assembly spec or advanced assembly operation is invoked.
"""

from __future__ import annotations

import copy
import json
import time
from collections.abc import Mapping
from typing import Any

from atta.core.kernel import jsonable, normalize_finish
from atta.errors import AttaError

__all__ = [
    "assembly",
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

_QUALITY_ALIASES = {
    "draft": "draft",
    "preview": "draft",
    "low": "draft",
    "safe": "draft",
    "review": "review",
    "standard": "review",
    "med": "review",
    "medium": "review",
    "deliver": "deliver",
    "hero": "deliver",
    "high": "deliver",
    "final": "deliver",
}


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000.0, 2)


def _norm_quality(value: Any) -> str:
    return _QUALITY_ALIASES.get(str(value or "draft").strip().lower(), "draft")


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
    built: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from atta import assembly as assemblymod, facts as factsmod, metrology, spec as specmod, state

    t0 = time.perf_counter()
    built_res = built if built is not None else assemblymod.build(spec_obj, quality=quality)
    mesh = built_res["mesh"]
    metrics = built_res.get("metrics") or metrology.measure(
        mesh, wall=False, dihedral=True, curvature=False
    )
    asm = built_res.get("assembly") or {}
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
        "placements": jsonable(built_res.get("placements") or {}),
        "assembly": jsonable({k: v for k, v in asm.items() if k != "part_meshes"}),
        "mass_properties": jsonable(built_res.get("mass_properties")),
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
        "ms": _ms(t0),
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
        "ms": _ms(t0),
    })
    vpath = state.out_dir(rec["model_id"]) / "verify.json"
    vpath.write_text(json.dumps(jsonable(receipt), ensure_ascii=False, indent=2), encoding="utf-8")
    artifacts = dict(rec.get("artifacts") or {})
    artifacts["verify"] = str(vpath)
    state.touch(rec, artifacts=artifacts, last_verify=receipt.get("verdict"))
    receipt["receipt_path"] = str(vpath)
    return jsonable(receipt)


def _resolve_assembly_input(
    model_id: str | None,
    spec: dict[str, Any] | None,
    quality: str | None,
) -> tuple[dict[str, Any], str, str | None, str]:
    """Return ``(spec_obj, quality, source_model_id, name)`` for assembly ops."""
    from atta import spec as specmod, state

    if spec is not None:
        if not isinstance(spec, Mapping):
            raise AttaError(
                "bad_arguments",
                "spec must be a JSON object",
                path="spec",
                fix='pass {"schema":"atta.spec/v3","model":{"kind":"assembly",...}}',
            )
        val = specmod.validate_spec(dict(spec))
        if not val.get("ok"):
            errs = val.get("errors") or []
            msg = "; ".join(str(e.get("message") or e) for e in errs[:3]) or "invalid assembly spec"
            raise AttaError(
                "bad_spec",
                msg,
                path="spec",
                fix="fix validation errors using atta_model(op='validate', spec=...)",
            )
        norm = val["spec"]
        if (norm.get("model") or {}).get("kind") != "assembly":
            raise AttaError(
                "not_an_assembly",
                "spec.model.kind must be 'assembly'",
                path="spec.model.kind",
                fix="pass an assembly spec or an assembly model_id",
            )
        q = _norm_quality(quality or norm.get("quality") or "draft")
        return norm, q, None, str(norm.get("name") or "assembly")

    rec = state.get(model_id) if model_id else state.last()
    if not rec:
        raise AttaError(
            "no_models",
            "no model found in workspace" if not model_id else f"model {model_id!r} not found",
            path="model_id",
            fix="build an assembly with atta_model first, or pass an inline assembly spec",
        )
    if rec.get("kind") != "assembly":
        raise AttaError(
            "not_an_assembly",
            f"model {rec.get('model_id')!r} is kind={rec.get('kind')!r}, not an assembly",
            path="model_id",
            fix="pass an assembly model_id or provide an inline assembly spec",
        )
    q = _norm_quality(quality or rec.get("quality") or "draft")
    return (
        dict(rec.get("spec") or {}),
        q,
        str(rec.get("model_id")),
        str(rec.get("name") or "assembly"),
    )


def _apply_part_translation_mm(
    spec_obj: Mapping[str, Any],
    part_id: str,
    delta_mm: Any,
    *,
    placements: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a copy of ``spec_obj`` with ``part_id`` translated by ``delta_mm``."""
    doc = copy.deepcopy(dict(spec_obj))
    model_doc = doc.setdefault("model", {})
    dx, dy, dz = (float(delta_mm[0]), float(delta_mm[1]), float(delta_mm[2]))
    for part in model_doc.get("parts") or []:
        if isinstance(part, dict) and str(part.get("id")) == str(part_id):
            if "attach" in part and "transform" not in part and placements and part_id in placements:
                pl = placements[part_id]
                part.pop("attach", None)
                tf: dict[str, Any] = {
                    "translate_mm": list(pl.get("translate_mm") or [0.0, 0.0, 0.0]),
                }
                if pl.get("rotate_deg") is not None:
                    tf["rotate_deg"] = list(pl["rotate_deg"])
            else:
                tf = dict(part.get("transform") or {})
            base_t = list(tf.get("translate_mm") or [0.0, 0.0, 0.0])
            tf["translate_mm"] = [
                round(float(base_t[0]) + dx, 4),
                round(float(base_t[1]) + dy, 4),
                round(float(base_t[2]) + dz, 4),
            ]
            part["transform"] = tf
            break
    return doc


def _shift_placement(placements: Mapping[str, Any] | None, part_id: str, delta_mm: Any) -> dict[str, Any]:
    out = copy.deepcopy(dict(placements or {}))
    row = out.get(part_id)
    if isinstance(row, dict):
        dx, dy, dz = (float(delta_mm[0]), float(delta_mm[1]), float(delta_mm[2]))
        t = list(row.get("translate_mm") or [0.0, 0.0, 0.0])
        row["translate_mm"] = [
            round(float(t[0]) + dx, 4),
            round(float(t[1]) + dy, 4),
            round(float(t[2]) + dz, 4),
        ]
        mat = row.get("matrix")
        if isinstance(mat, list) and len(mat) == 4 and all(isinstance(r, list) and len(r) == 4 for r in mat):
            mat[0][3] = round(float(mat[0][3]) + dx, 6)
            mat[1][3] = round(float(mat[1][3]) + dy, 6)
            mat[2][3] = round(float(mat[2][3]) + dz, 6)
    return out


def assembly(
    op: str = "mass_properties",
    model_id: str | None = None,
    spec: dict[str, Any] | None = None,
    *,
    patches: dict[str, Any] | None = None,
    name: str | None = None,
    material: str | None = None,
    finish: dict[str, Any] | None = None,
    densities: dict[str, float] | None = None,
    gravity_axis: Any = None,
    support_band_mm: float = 1.0,
    driver: dict[str, Any] | None = None,
    check_collision: bool = True,
    check_clearance: bool = True,
    clearance_threshold_mm: float = 5.0,
    max_nfev: int = 200,
    tol_mm: float = 0.02,
    tolerances: list[dict[str, Any]] | None = None,
    measurement: dict[str, Any] | None = None,
    monte_carlo: int = 0,
    seed: int = 42,
    fixed_part: str | None = None,
    moving_part: str | None = None,
    axis: Any = None,
    target_gap_mm: float = 0.0,
    max_travel_mm: float = 200.0,
    target_clearance_mm: float = 0.2,
    max_iters: int = 8,
    commit: bool = False,
    quality: str | None = None,
) -> dict[str, Any]:
    """Multi-part assembly build, analysis, and pose repair operations.

    Supported ``op`` values:
    * ``build`` — validate, solve SE(3) mates, and commit an assembly model.
    * ``mass_properties`` — exact tetrahedral mass, CoM, 3x3 inertia & tip-over stability.
    * ``sweep_motion`` — warm-started closed-loop SE(3) kinematic motion sweep + dynamic clash.
    * ``tolerance_stack`` — Jacobian Worst-Case + RSS (3-sigma) + optional Monte-Carlo stack-up.
    * ``seat_contact`` — slide ``moving_part`` along ``axis`` to exact flush contact with ``fixed_part``.
    * ``resolve_collisions`` — minimal-displacement collision repair for free parts.
    """
    t0 = time.perf_counter()
    action = str(op or "mass_properties").strip().lower()
    if action not in _VALID_OPS:
        raise AttaError(
            "bad_arguments",
            f"unknown assembly op: {action!r}",
            path="op",
            fix="use one of: " + ", ".join(_VALID_OPS),
        )

    if action == "build":
        from atta.core import kernel

        if not isinstance(spec, Mapping):
            raise AttaError(
                "bad_arguments",
                "assembly build requires spec",
                path="spec",
                fix='pass spec={"schema":"atta.spec/v3","model":{"kind":"assembly",...}}',
            )
        return kernel.model(
            spec=dict(spec),
            patches=patches,
            name=name,
            material=material,
            finish=finish,
            quality=quality,
        )

    from atta import assembly as assemblymod, assembly_advanced as adv, metrology

    spec_obj, q, src_id, asm_name = _resolve_assembly_input(model_id, spec, quality)

    if action == "mass_properties":
        built = assemblymod.build(spec_obj, quality=q)
        g_ax = tuple(float(x) for x in gravity_axis) if gravity_axis is not None else (0.0, 0.0, -1.0)
        if len(g_ax) != 3:
            raise AttaError(
                "bad_arguments",
                "gravity_axis must have 3 numbers",
                path="gravity_axis",
                fix="pass [0, 0, -1]",
            )
        res = adv.mass_properties(
            built,
            densities=densities,
            gravity_axis=g_ax,
            support_band_mm=float(support_band_mm),
        )
        return jsonable({
            "status": "ok",
            "op": action,
            "model_id": src_id,
            **res,
            "ms": _ms(t0),
        })

    if action == "sweep_motion":
        if not isinstance(driver, Mapping) or not driver:
            raise AttaError(
                "bad_arguments",
                "sweep_motion requires a driver object",
                path="driver",
                fix='pass {"mate_id":"j1","field":"angle_deg","values":[0,60,120,180,240,300]}',
            )
        res = adv.sweep_motion(
            spec_obj,
            driver,
            quality=q,
            check_collision=bool(check_collision),
            check_clearance=bool(check_clearance),
            clearance_threshold_mm=float(clearance_threshold_mm),
            max_nfev=int(max_nfev),
            tol_mm=float(tol_mm),
        )
        return jsonable({
            "status": "ok" if res.get("ok") else "failed",
            "op": action,
            "model_id": src_id,
            **res,
        })

    if action == "tolerance_stack":
        if not isinstance(tolerances, list) or not tolerances:
            raise AttaError(
                "bad_arguments",
                "tolerance_stack requires a non-empty tolerances list",
                path="tolerances",
                fix='pass [{"id":"t1","mate_id":"m1","field":"offset_mm","tol_mm":0.2}]',
            )
        if not isinstance(measurement, Mapping) or not measurement:
            raise AttaError(
                "bad_arguments",
                "tolerance_stack requires a measurement object",
                path="measurement",
                fix='pass {"kind":"bbox","axis":"z","min_limit_mm":30.0}',
            )
        res = adv.tolerance_stack(
            spec_obj,
            tolerances,
            measurement,
            monte_carlo=max(0, int(monte_carlo)),
            seed=int(seed),
            quality=q,
        )
        return jsonable({
            "status": "ok",
            "op": action,
            "model_id": src_id,
            **res,
        })

    if action == "seat_contact":
        if not fixed_part or not moving_part:
            raise AttaError(
                "bad_arguments",
                "seat_contact requires fixed_part and moving_part",
                path="fixed_part",
                fix='pass fixed_part="<id>", moving_part="<id>"',
            )
        built = assemblymod.build(spec_obj, quality=q)
        pmeshes = built.get("part_meshes") or {}
        for pname, pkey in ((fixed_part, "fixed_part"), (moving_part, "moving_part")):
            if str(pname) not in pmeshes:
                raise AttaError(
                    "unknown_part",
                    f"part {pname!r} not in assembly",
                    path=pkey,
                    fix="use one of: " + ", ".join(sorted(pmeshes)),
                )
        ax = tuple(float(x) for x in axis) if axis is not None else (0.0, 0.0, -1.0)
        if len(ax) != 3:
            raise AttaError(
                "bad_arguments",
                "axis must have 3 numbers",
                path="axis",
                fix="pass [0, 0, -1]",
            )
        res = adv.seat_contact(
            pmeshes[str(fixed_part)],
            pmeshes[str(moving_part)],
            axis=ax,
            target_gap_mm=float(target_gap_mm),
            max_travel_mm=float(max_travel_mm),
            tol_mm=float(tol_mm),
        )
        payload = {k: v for k, v in res.items() if k != "mesh"}
        committed_id = None
        if commit and res.get("ok") and res.get("translate_mm") is not None:
            patched_spec = _apply_part_translation_mm(
                spec_obj,
                str(moving_part),
                res["translate_mm"],
                placements=built.get("placements"),
            )
            rebuilt = dict(built)
            new_pmeshes = dict(pmeshes)
            new_pmeshes[str(moving_part)] = res["mesh"]
            rebuilt["part_meshes"] = new_pmeshes
            rebuilt["placements"] = _shift_placement(
                built.get("placements"), str(moving_part), res["translate_mm"]
            )
            rebuilt["mesh"] = assemblymod.concat(new_pmeshes.values())
            rebuilt["metrics"] = metrology.measure(
                rebuilt["mesh"], wall=False, dihedral=True, curvature=False
            )
            rebuilt["mass_properties"] = adv.mass_properties(rebuilt)
            asm_info = dict(built.get("assembly") or {})
            asm_info["collision"] = assemblymod.collision_report(new_pmeshes)
            asm_info["clearance"] = assemblymod.clearance_report(new_pmeshes)
            rebuilt["assembly"] = asm_info
            committed = build_and_commit(
                patched_spec,
                quality=q,
                name=f"{asm_name}_seated",
                built=rebuilt,
            )
            committed_id = committed["model_id"]
        out: dict[str, Any] = {
            "status": "ok" if res.get("ok") else "failed",
            "op": action,
            "model_id": src_id,
            "fixed_part": str(fixed_part),
            "moving_part": str(moving_part),
            **payload,
            "ms": _ms(t0),
        }
        if committed_id is not None:
            out["committed_model_id"] = committed_id
        return jsonable(out)

    # action == "resolve_collisions"
    built = assemblymod.build(spec_obj, quality=q)
    res = adv.resolve_collisions(
        built,
        target_clearance_mm=float(target_clearance_mm),
        max_iters=int(max_iters),
    )
    payload = {k: v for k, v in res.items() if k not in ("parts", "part_meshes")}
    committed_id = None
    if commit and res.get("ok") and res.get("adjustments_mm"):
        patched_spec = copy.deepcopy(dict(spec_obj))
        new_placements = copy.deepcopy(dict(built.get("placements") or {}))
        for pid, delta_mm in (res.get("adjustments_mm") or {}).items():
            patched_spec = _apply_part_translation_mm(
                patched_spec, pid, delta_mm, placements=built.get("placements")
            )
            new_placements = _shift_placement(new_placements, pid, delta_mm)
        new_pmeshes = res["part_meshes"]
        rebuilt = dict(built)
        rebuilt["parts"] = res["parts"]
        rebuilt["part_meshes"] = new_pmeshes
        rebuilt["placements"] = new_placements
        rebuilt["mesh"] = assemblymod.concat(new_pmeshes.values())
        rebuilt["metrics"] = metrology.measure(
            rebuilt["mesh"], wall=False, dihedral=True, curvature=False
        )
        rebuilt["mass_properties"] = adv.mass_properties(rebuilt)
        asm_info = dict(built.get("assembly") or {})
        asm_info["collision"] = assemblymod.collision_report(new_pmeshes)
        asm_info["clearance"] = assemblymod.clearance_report(new_pmeshes)
        rebuilt["assembly"] = asm_info
        committed = build_and_commit(
            patched_spec,
            quality=q,
            name=f"{asm_name}_repaired",
            built=rebuilt,
        )
        committed_id = committed["model_id"]
    out = {
        "status": "ok" if res.get("ok") else "failed",
        "op": action,
        "model_id": src_id,
        **payload,
    }
    if committed_id is not None:
        out["committed_model_id"] = committed_id
    return jsonable(out)


def dispatch(op: str | None, args: dict[str, Any]) -> dict[str, Any]:
    action = str(op or args.get("op") or "mass_properties").strip().lower()
    if action not in _VALID_OPS:
        raise AttaError(
            "bad_arguments",
            f"unknown assembly op {action!r}",
            path="op",
            fix="use one of: " + ", ".join(_VALID_OPS),
        )

    kwargs: dict[str, Any] = {
        "op": action,
        "model_id": args.get("model_id"),
        "spec": args.get("spec"),
        "quality": args.get("quality"),
    }
    for key in (
        "patches", "name", "material", "finish",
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
    return assembly(**kwargs)
