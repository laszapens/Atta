# -*- coding: utf-8 -*-
"""Lazy Lego module: ``solver`` (LHS, RBF surrogate, SLSQP/COBYLA, NSGA-II Pareto).

Zero heavy top-level imports; ``atta.solve``, ``atta.features``,
``atta.metrology``, ``atta.modules.assembly``, and ``atta.modules.perception``
load strictly on demand.
"""

from __future__ import annotations

import copy
import importlib
import math
import time
from collections.abc import Mapping
from functools import partial
from typing import Any

from atta.core.kernel import jsonable
from atta.errors import AttaError

__all__ = ["solve", "variant", "dispatch"]

_PERCEPTUAL_METRIC_PREFIXES = (
    "xray_",
    "radar_",
    "sonar_",
    "skeleton_",
    "bottleneck_",
    "geodesic_",
    "thin_wall_",
)


class _NullParam:
    min = None
    max = None


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000.0, 2)


def _mentions(value: Any, key: str) -> bool:
    """True when a nested target/constraint document names ``key``."""
    if isinstance(value, Mapping):
        return any(str(k) == key or _mentions(v, key) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return any(_mentions(v, key) for v in value)
    return False


def _range_of(rng: Any, base: float, ps: Any) -> tuple[float, float]:
    if isinstance(rng, Mapping) and ("min" in rng or "max" in rng):
        lo = float(rng.get("min", base))
        hi = float(rng.get("max", base))
    elif isinstance(rng, (list, tuple)) and len(rng) >= 2:
        lo, hi = float(rng[0]), float(rng[1])
    else:
        lo = float(ps.min) if ps.min is not None else base * 0.5
        hi = float(ps.max) if ps.max is not None else base * 1.5
    if ps.min is not None:
        lo = max(lo, float(ps.min))
    if ps.max is not None:
        hi = min(hi, float(ps.max))
    if hi < lo:
        lo, hi = hi, lo
    return lo, hi


def _solve_strategy(strategy: Any) -> str:
    """In solve mode ``lhs`` maps to ``auto`` (LHS + surrogate/compass + polish)."""
    mode = str(strategy or "lhs").strip().lower()
    return "auto" if mode in {"", "none", "lhs", "sample", "random"} else mode


def _effective_strategy(
    strategy: Any,
    *,
    pareto: bool,
    solve_flag: bool,
    targets: Any,
) -> str:
    if pareto:
        mode = str(strategy or "pareto").strip().lower()
        return mode if mode in {"pareto", "nsga", "nsga2"} else "pareto"
    mode = str(strategy or "lhs").strip().lower()
    if not solve_flag and not targets and mode in {"lhs", "sample", "random"}:
        return "lhs"
    return _solve_strategy(strategy)


def _objective(objective: Any) -> tuple[str, str]:
    if isinstance(objective, str):
        return objective, "min"
    if isinstance(objective, Mapping) and objective:
        key, value = next(iter(objective.items()))
        if isinstance(value, str):
            return str(key), value
        if isinstance(value, (int, float)):
            return str(key), "max" if float(value) > 0 else "min"
    raise AttaError(
        "bad_arguments",
        "objective must be a metric name or {metric: min|max}",
        path="objective",
        fix='use {"volume_mm3": "min"} or "volume_mm3"',
    )


def _require_record(model_id: str | None) -> dict[str, Any]:
    from atta import state

    rec = state.get(model_id) if model_id else state.last()
    if not rec:
        raise AttaError(
            "no_models",
            "no model found in workspace" if not model_id else f"model {model_id!r} not found",
            path="base",
            fix="build a model with atta_model first, or pass a valid base model_id",
        )
    return rec


def _model_summary(model_id: str) -> dict[str, Any]:
    from atta import state

    rec = state.get(model_id) or {}
    return {
        "model_id": rec.get("model_id") or model_id,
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


def _verify_basic(
    model_id: str,
    *,
    constraints: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run basic verification on a committed model via the core kernel."""
    from atta import verify as verifymod
    from atta.core import kernel

    rec, mesh, _finish = kernel.load_model(model_id)
    if rec.get("kind") == "assembly":
        asm_mod = importlib.import_module("atta.modules.assembly")
        return asm_mod.verify_assembly(rec, level="basic", constraints=constraints)

    cons = dict(rec.get("constraints") or {})
    if constraints:
        cons.update(constraints)
    receipt = verifymod.verify(
        mesh,
        constraints=cons,
        expected_genus=rec.get("expected_genus"),
        level="basic",
        assumptions=rec.get("assumptions") or [],
    )
    return jsonable(receipt)


def _build_recipe_via_kernel(
    recipe_id: str,
    params: dict[str, Any],
    preset: str,
    quality: str,
) -> dict[str, Any]:
    from atta import spec as specmod
    from atta.core import kernel

    recipe_spec = {
        "schema": specmod.SCHEMA,
        "name": str(recipe_id),
        "model": {
            "kind": "recipe",
            "id": str(recipe_id),
            "preset": str(preset or "nominal"),
            "params": jsonable(params),
        },
        "quality": quality,
    }
    return kernel.model(spec=recipe_spec, quality=quality)


def _lhs(n: int, d: int, seed: int):
    import numpy as np

    rng = np.random.default_rng(int(seed))
    count = max(1, int(n))
    dims = max(1, int(d))
    out = np.empty((count, dims), dtype=np.float64)
    for j in range(dims):
        cuts = (np.arange(count) + rng.random(count)) / count
        out[:, j] = cuts[rng.permutation(count)]
    return out


def _sample_lhs_candidates(
    evaluate,
    variables: list[dict[str, Any]],
    count: int,
    seed: int,
    workers: int | None = None,
) -> list[dict[str, Any]]:
    """Pure exploratory Latin-Hypercube sampling when no targets/objective are set."""
    from atta.solve import _ProcessBatches

    samples = _lhs(int(count), len(variables), int(seed))
    points = []
    for row in samples:
        params: dict[str, Any] = {}
        for var, t in zip(variables, row):
            lo, hi = float(var["min"]), float(var["max"])
            val = lo + (hi - lo) * float(t)
            params[var["name"]] = int(round(val)) if var.get("type") == "int" else float(val)
        points.append(params)
    with _ProcessBatches(evaluate, workers) as pool:
        results = pool.map(points)
    candidates: list[dict[str, Any]] = []
    for params, res in zip(points, results):
        entry: dict[str, Any] = {
            "ok": bool(res.get("ok")),
            "params": params,
            "metrics": res.get("metrics") or {},
        }
        if not entry["ok"] and res.get("error") is not None:
            entry["error"] = res["error"]
        candidates.append(entry)
    return candidates


# --------------------------------------------------------------------------- #
# Recipe variables, metrics & solving
# --------------------------------------------------------------------------- #


def _solve_variables(
    r: Any,
    base_display: dict[str, Any],
    ranges: dict[str, Any] | None,
    free: Any = None,
    fixed: Any = None,
) -> list[dict[str, Any]]:
    free_set = None
    if free:
        free_set = {str(x) for x in (free.split(",") if isinstance(free, str) else free)}
    fixed_set = {
        str(x) for x in (fixed.split(",") if isinstance(fixed, str) else (fixed or []))
    }
    out: list[dict[str, Any]] = []
    for name, ps in sorted(r.params.items()):
        if ps.type not in ("float", "int"):
            continue
        if free_set is not None and name not in free_set:
            continue
        if name in fixed_set:
            continue
        if ps.advanced and not (ranges and name in ranges):
            continue
        base = float(base_display.get(name, ps.default if ps.default is not None else 0.0))
        rng = ranges.get(name) if isinstance(ranges, Mapping) and name in ranges else None
        lo, hi = _range_of(rng, base, ps)
        row: dict[str, Any] = {
            "name": name,
            "min": lo,
            "max": hi,
            "type": ps.type,
            "unit": getattr(ps, "unit", None),
        }
        if rng is None:
            row["min"] = float(ps.min) if ps.min is not None else lo
            row["max"] = float(ps.max) if ps.max is not None else hi
        if row["type"] == "int":
            row["min"], row["max"] = int(round(row["min"])), int(round(row["max"]))
        out.append(row)
    return out


def _sample_space(
    r: Any,
    base_display: dict[str, Any],
    ranges: dict[str, Any] | None,
) -> tuple[list[str], list[float], list[float]]:
    names: list[str] = []
    lows: list[float] = []
    highs: list[float] = []
    for key, ps in sorted(r.params.items()):
        if ps.type not in ("float", "int"):
            continue
        if ps.advanced and not (ranges and key in ranges):
            continue
        base = float(base_display.get(key, ps.default if ps.default is not None else 0.0))
        rng = ranges.get(key) if isinstance(ranges, Mapping) and key in ranges else None
        if isinstance(rng, Mapping) and ("min" in rng or "max" in rng):
            lo = float(rng.get("min", base))
            hi = float(rng.get("max", base))
        elif isinstance(rng, (list, tuple)) and len(rng) >= 2:
            lo, hi = float(rng[0]), float(rng[1])
        else:
            span = abs(base) * 0.2 if base else (ps.max or 1.0) * 0.2
            lo, hi = base - span, base + span
        if ps.min is not None:
            lo = max(lo, float(ps.min))
        if ps.max is not None:
            hi = min(hi, float(ps.max))
        if ps.type == "int":
            lo, hi = math.ceil(lo), math.floor(hi)
        if hi < lo:
            lo, hi = hi, lo
        names.append(key)
        lows.append(lo)
        highs.append(hi)
    return names, lows, highs


def _recipe_metrics(
    recipe: Any,
    params: dict[str, Any],
    preset: str,
    quality: str,
    *,
    wall: bool = False,
    curvature: bool = False,
) -> dict[str, Any]:
    """Build a draft mesh without committing state, then measure it."""
    from atta import metrology

    try:
        resolved = recipe.resolve(patch=dict(params), preset=preset)
        if getattr(resolved, "blocked", False):
            first = (resolved.issues or [{}])[0]
            return {
                "ok": False,
                "metrics": {},
                "params": jsonable(resolved.display),
                "error": {
                    "code": "recipe_blocked",
                    "message": str(first.get("message") or "recipe constraints blocked"),
                    "fix": first.get("fix"),
                    "issues": jsonable(resolved.issues),
                },
            }
        mesh, _ = recipe.build_shape(resolved.values, quality)
        metrics = metrology.measure(mesh, wall=wall, dihedral=True, curvature=curvature)
        metrics["expected_genus"] = recipe.expected_genus
        return {
            "ok": True,
            "metrics": jsonable(metrics),
            "params": jsonable(resolved.display),
            "issues": jsonable(resolved.issues),
        }
    except AttaError as exc:
        return {"ok": False, "metrics": {}, "error": exc.to_dict()}
    except Exception as exc:  # noqa: BLE001 - failed candidate is solver data
        return {
            "ok": False,
            "metrics": {},
            "error": {"code": "build_failed", "message": f"{type(exc).__name__}: {exc}"},
        }


def _variant_solve(
    recipe: str,
    base_rec: dict[str, Any] | None,
    count: int,
    ranges: dict[str, Any] | None,
    strategy: str,
    seed: int,
    objective: Any,
    constraints: dict[str, Any] | None,
    quality: str,
    *,
    targets: dict[str, Any] | None,
    max_evaluations: int | None,
    tolerance: float,
    initial: dict[str, Any] | None,
    pareto: bool,
    free: Any = None,
    fixed: Any = None,
    algebraic_constraints: list[str] | None = None,
    workers: int | None = None,
) -> dict[str, Any]:
    from atta import recipes, solve as solvemod

    t0 = time.perf_counter()
    r = recipes.get(recipe)
    preset = (base_rec or {}).get("preset") or "nominal"
    base_display = dict((base_rec or {}).get("params") or {})
    if not base_display:
        base_display = dict(r.resolve({}, preset).display)

    variables = _solve_variables(r, base_display, ranges, free=free, fixed=fixed)
    if not variables:
        raise AttaError(
            "no_numeric_params",
            f"recipe {recipe} has no solvable numeric parameters",
            path="ranges",
            fix="name float/int parameters in ranges/free, or choose another recipe",
        )

    base_constraints = dict((base_rec or {}).get("constraints") or {})
    cons = dict(base_constraints)
    cons.update(constraints or {})
    need_wall = _mentions(targets, "min_wall_mm") or _mentions(cons, "min_wall_mm")
    need_curv = _mentions(targets, "curvature_p95_deg") or _mentions(cons, "curvature_p95_deg")

    # External recipes can exist solely in the parent's registry. Pass the
    # resolved object so local build functions take the serial fallback.
    evaluate = partial(_recipe_metrics, r, preset=preset, quality=quality,
                       wall=need_wall, curvature=need_curv)

    budget = int(max_evaluations) if max_evaluations else max(48, min(240, 12 * count))
    report = solvemod.solve(
        evaluate,
        workers=workers,
        variables=variables,
        targets=targets,
        constraints=cons or None,
        algebraic_constraints=algebraic_constraints,
        objective=objective,
        strategy=("pareto" if pareto else _solve_strategy(strategy)),
        count=count,
        max_evaluations=budget,
        seed=seed,
        tolerance=tolerance,
        initial=initial,
    )
    report.update({
        "status": report.get("status") or ("ok" if report.get("feasible") else "infeasible"),
        "recipe": recipe,
        "preset": preset,
        "requested_strategy": strategy,
        "variables": variables,
        "count": len(report.get("pareto") or []),
        "ms": _ms(t0),
    })

    solution = report.get("solution")
    candidates: list[dict[str, Any]] = []
    if solution:
        built = _build_recipe_via_kernel(recipe, solution["params"], preset, quality)
        mid = built["model_id"]
        summary = _model_summary(mid)
        solution.update({
            "model_id": mid,
            "model": summary,
            "facts": built.get("facts"),
            "verdict": None,
        })
        try:
            ver = _verify_basic(mid)
            solution["verdict"] = ver.get("verdict")
            solution["checks"] = ver.get("checks")
            solution["issues"] = ver.get("issues")
        except AttaError as exc:
            solution["verdict"] = "error"
            solution["error"] = exc.to_dict()
        report["solution"] = solution
        report["best"] = solution
        report["model_id"] = mid
        report["model"] = summary
        report["facts"] = built.get("facts")
        candidates.append({
            "ok": True,
            "model_id": mid,
            "params": solution["params"],
            "metrics": solution["metrics"],
            "facts": built.get("facts"),
            "verdict": solution.get("verdict"),
            "score": solution.get("score"),
        })
    else:
        report["best"] = report.get("closest")
    for row in report.get("pareto") or []:
        row["verdict"] = None
    report["candidates"] = candidates
    report["pareto"] = report.get("pareto") or []
    report["strategy"] = report.get("strategy") or strategy
    report["ms"] = _ms(t0)
    return jsonable(report)


# --------------------------------------------------------------------------- #
# Assembly variables, metrics & solving (lazily loads atta.modules.assembly)
# --------------------------------------------------------------------------- #


def _assembly_variables(
    spec_obj: dict[str, Any],
    ranges: dict[str, Any] | None,
    free: Any = None,
    fixed: Any = None,
) -> list[dict[str, Any]]:
    model_doc = spec_obj.get("model") or {}
    free_set = None
    if free:
        free_set = {str(x) for x in (free.split(",") if isinstance(free, str) else free)}
    fixed_set = {
        str(x) for x in (fixed.split(",") if isinstance(fixed, str) else (fixed or []))
    }
    out: list[dict[str, Any]] = []
    for part in model_doc.get("parts") or []:
        if not isinstance(part, Mapping):
            continue
        pid = str(part.get("id") or "")
        if not pid:
            continue
        if part.get("recipe"):
            try:
                recipes = importlib.import_module("atta.recipes")
                recipe = recipes.get(str(part["recipe"]))
            except Exception:  # noqa: BLE001
                continue
            base = dict(part.get("params") or {})
            for name, ps in sorted(recipe.params.items()):
                if ps.type not in ("float", "int"):
                    continue
                dotted = f"{pid}.{name}"
                if free_set is not None and dotted not in free_set:
                    continue
                if dotted in fixed_set:
                    continue
                rng = ranges.get(dotted) if isinstance(ranges, Mapping) else None
                if ps.advanced and rng is None:
                    continue
                if rng is None and isinstance(ranges, Mapping) and name in ranges:
                    rng = ranges.get(name)
                value = float(base.get(name, ps.default if ps.default is not None else 0.0))
                if rng is not None:
                    lo, hi = _range_of(rng, value, ps)
                else:
                    lo = float(ps.min) if ps.min is not None else value * 0.5
                    hi = float(ps.max) if ps.max is not None else value * 1.5
                row: dict[str, Any] = {
                    "name": dotted,
                    "min": lo,
                    "max": hi,
                    "type": ps.type,
                    "unit": getattr(ps, "unit", None),
                    "part": pid,
                    "param": name,
                    "initial": value,
                }
                if row["type"] == "int":
                    row["min"], row["max"] = int(round(lo)), int(round(hi))
                out.append(row)
        else:
            graph_params = (
                part["graph"].get("params")
                if isinstance(part.get("graph"), Mapping)
                else None
            )
            raw_params = (
                graph_params
                if isinstance(graph_params, Mapping)
                else (part.get("params") if isinstance(part.get("params"), Mapping) else None)
            )
            if raw_params:
                for name, value in sorted(raw_params.items()):
                    if not isinstance(value, (int, float)) or isinstance(value, bool):
                        continue
                    dotted = f"{pid}.{name}"
                    if free_set is not None and dotted not in free_set:
                        continue
                    if dotted in fixed_set:
                        continue
                    rng = (ranges or {}).get(dotted)
                    if rng is None:
                        continue
                    lo, hi = _range_of(rng, float(value), _NullParam())
                    out.append({
                        "name": dotted,
                        "min": lo,
                        "max": hi,
                        "type": "float",
                        "unit": None,
                        "part": pid,
                        "param": name,
                        "initial": float(value),
                    })
    return out


def _patch_assembly(spec_obj: dict[str, Any], params: Mapping[str, Any] | None) -> dict[str, Any]:
    out = copy.deepcopy(spec_obj)
    for dotted, value in (params or {}).items():
        if "." not in str(dotted):
            continue
        pid, name = str(dotted).split(".", 1)
        for part in (out.get("model") or {}).get("parts") or []:
            if str(part.get("id")) != pid:
                continue
            fval = float(value)
            val: int | float = int(round(fval)) if fval.is_integer() else fval
            if isinstance(part.get("graph"), Mapping):
                part["graph"].setdefault("params", {})
                part["graph"]["params"][name] = val
            else:
                part.setdefault("params", {})
                part["params"][name] = val
            break
    return out


def _assembly_metrics(built: dict[str, Any]) -> dict[str, float]:
    from atta import solve as solvemod

    flat = solvemod.flatten_metrics(built.get("metrics") or {})
    asm = built.get("assembly") or {}
    dof = (asm.get("dof") or {}).get("dof")
    flat["dof"] = float(dof) if dof is not None else 999.0
    collisions = (asm.get("collision") or {}).get("collisions") or []
    flat["collisions"] = float(len(collisions))
    flat["interference_mm3"] = float(
        max((float(c.get("volume_mm3") or 0.0) for c in collisions), default=0.0)
    )
    cl = (asm.get("clearance") or {}).get("clearances") or []
    threshold = float((asm.get("clearance") or {}).get("threshold_mm") or 5.0)
    flat["min_clearance_mm"] = float(
        min((float(r.get("min_mm") or 0.0) for r in cl), default=max(threshold, 1000.0))
    )
    flat["mate_conflicts"] = float(len(asm.get("conflicts") or []))
    flat["worst_residual_mm"] = float(asm.get("worst_residual_mm") or 0.0)
    flat["part_count"] = float(asm.get("part_count") or 0)
    return flat


def _evaluate_assembly(params, *, spec, quality, cache):
    from atta import assembly

    try:
        patched = _patch_assembly(spec, params)
        built = assembly.build(patched, quality=quality, cache=cache)
        return {"ok": True, "metrics": _assembly_metrics(built)}
    except AttaError as exc:
        return {"ok": False, "metrics": {}, "error": exc.to_dict()}
    except Exception as exc:
        return {"ok": False, "metrics": {}, "error": {
            "code": "assembly_build_failed", "message": f"{type(exc).__name__}: {exc}"}}


def _assembly_variant(
    base_rec: dict[str, Any],
    count: int,
    ranges: dict[str, Any] | None,
    strategy: str,
    seed: int,
    objective: Any,
    constraints: dict[str, Any] | None,
    quality: str,
    *,
    targets: dict[str, Any] | None,
    max_evaluations: int | None,
    tolerance: float,
    initial: dict[str, Any] | None,
    pareto: bool,
    free: Any = None,
    fixed: Any = None,
    solve_flag: bool = True,
    algebraic_constraints: list[str] | None = None,
    workers: int | None = None,
) -> dict[str, Any]:
    from atta import assembly as assemblymod, solve as solvemod
    from atta.locks import project_lock

    asm_mod = importlib.import_module("atta.modules.assembly")
    t0 = time.perf_counter()
    spec_obj = base_rec.get("spec") or {}
    variables = _assembly_variables(spec_obj, ranges, free=free, fixed=fixed)
    if not variables:
        raise AttaError(
            "no_numeric_params",
            "this assembly has no solvable part parameters",
            path="ranges",
            fix=(
                "use a recipe part with float/int params, or give a graph part "
                "a params dict plus a ranges entry for part.param"
            ),
        )

    tgt = dict(targets or {})
    cons = dict(spec_obj.get("constraints") or {})
    cons.update(constraints or {})
    if cons.get("fully_constrained") is True:
        tgt.setdefault("dof", 0)
    clearance_rows = cons.get("clearance") or []
    if isinstance(clearance_rows, Mapping):
        clearance_rows = [clearance_rows]
    needs = [
        float(r.get("min", r.get("min_mm", 0.0)))
        for r in clearance_rows
        if isinstance(r, Mapping)
    ]
    if needs:
        tgt.setdefault("min_clearance_mm", {"min": max(needs)})
    inter_rows = cons.get("interference") or []
    if isinstance(inter_rows, Mapping):
        inter_rows = [inter_rows]
    caps = [
        float(r.get("max", r.get("max_mm3", 1e-6)))
        for r in inter_rows
        if isinstance(r, Mapping)
    ]
    if caps:
        tgt.setdefault("interference_mm3", {"max": min(caps)})
    env = cons.get("envelope")
    if isinstance(env, Mapping):
        mn = list(env.get("min") or [None, None, None])
        mx = list(env.get("max") or [None, None, None])
        for i, axis in enumerate("xyz"):
            if i < len(mn) and mn[i] is not None:
                tgt.setdefault("bbox_min_" + axis, {"min": float(mn[i])})
            if i < len(mx) and mx[i] is not None:
                tgt.setdefault("bbox_max_" + axis, {"max": float(mx[i])})

    cache: dict[Any, Any] = {}
    init: dict[str, Any] = {}
    for var in variables:
        if initial and var["name"] in initial:
            init[var["name"]] = initial[var["name"]]
        elif initial and var["param"] in initial:
            init[var["name"]] = initial[var["param"]]
        else:
            init[var["name"]] = var.get(
                "initial", var["min"] + 0.5 * (var["max"] - var["min"])
            )

    evaluate = partial(_evaluate_assembly, spec=spec_obj, quality=quality, cache=cache)

    budget = int(max_evaluations) if max_evaluations else max(48, min(200, 10 * count))
    eff_strategy = _effective_strategy(
        strategy, pareto=pareto, solve_flag=solve_flag, targets=tgt or None
    )
    if eff_strategy == "lhs" and not tgt and not objective and not cons and not algebraic_constraints:
        candidates = _sample_lhs_candidates(evaluate, variables, count, seed, workers)
        ok_rows = [c for c in candidates if c.get("ok")]
        return jsonable({
            "status": "ok" if ok_rows else "failed",
            "base": base_rec.get("model_id"),
            "kind": "assembly",
            "recipe": None,
            "strategy": "lhs",
            "requested_strategy": strategy,
            "seed": int(seed),
            "count": len(candidates),
            "variables": variables,
            "candidates": candidates,
            "best": ok_rows[0] if ok_rows else None,
            "ms": _ms(t0),
        })
    report = solvemod.solve(
        evaluate,
        workers=workers,
        variables=variables,
        targets=tgt or None,
        constraints=cons,
        algebraic_constraints=algebraic_constraints,
        objective=objective,
        strategy=eff_strategy,
        count=count,
        max_evaluations=budget,
        seed=seed,
        tolerance=tolerance,
        initial=init,
    )
    report.update({
        "base": base_rec.get("model_id"),
        "kind": "assembly",
        "recipe": None,
        "requested_strategy": strategy,
        "variables": variables,
    })

    solution = report.get("solution")
    if solution:
        patched = _patch_assembly(spec_obj, solution["params"])
        built = assemblymod.build(patched, quality=quality, cache=cache)
        with project_lock(exclusive=True):
            out = asm_mod.build_and_commit(
                patched,
                quality=quality,
                name=base_rec.get("name") or "assembly",
                built=built,
            )
        mid = out["model_id"]
        summary = _model_summary(mid)
        solution.update({
            "model_id": mid,
            "model": summary,
            "facts": out.get("facts"),
            "assembly": out.get("assembly"),
            "placements": out.get("placements"),
            "verdict": None,
        })
        try:
            ver = _verify_basic(mid)
            solution["verdict"] = ver.get("verdict")
            solution["issues"] = ver.get("issues")
        except AttaError as exc:
            solution["verdict"] = "error"
            solution["error"] = exc.to_dict()
        report["solution"] = solution
        report["best"] = solution
        report["model_id"] = mid
        report["model"] = summary
        report["facts"] = out.get("facts")
        report["assembly"] = out.get("assembly")
        report["placements"] = out.get("placements")
        report["candidates"] = [solution]
    else:
        report["candidates"] = []
    report["strategy"] = report.get("strategy") or strategy
    report["ms"] = _ms(t0)
    return jsonable(report)


# --------------------------------------------------------------------------- #
# Blank-slate parametric graph solving (lazily loads perception if requested)
# --------------------------------------------------------------------------- #


def _needs_perception_channels(targets: Any, constraints: Any, objective: Any) -> list[str]:
    names: set[str] = set()
    for src in (targets, constraints):
        if isinstance(src, Mapping):
            names.update(str(k) for k in src.keys())
    if isinstance(objective, str):
        names.add(objective)
    elif isinstance(objective, Mapping):
        names.update(str(k) for k in objective.keys())
    elif isinstance(objective, (list, tuple)):
        for item in objective:
            if isinstance(item, str):
                names.add(item)
            elif isinstance(item, Mapping) and item.get("metric"):
                names.add(str(item["metric"]))
    ch: set[str] = set()
    for n in names:
        if n.startswith("xray_"):
            ch.add("sem_xray")
        if n.startswith(("radar_", "sonar_")):
            ch.add("radar")
        if n.startswith(("skeleton_", "bottleneck_", "geodesic_", "thin_wall_")):
            ch.add("pheromone")
    return sorted(ch)


def _graph_variables(
    graph_model: Mapping[str, Any],
    ranges: dict[str, Any] | None,
    *,
    free: Any = None,
    fixed: Any = None,
) -> list[dict[str, Any]]:
    base_params = dict(graph_model.get("params") or {})
    free_set = (
        {str(x) for x in (free.split(",") if isinstance(free, str) else free)}
        if free
        else None
    )
    fixed_set = (
        {str(x) for x in (fixed.split(",") if isinstance(fixed, str) else fixed)}
        if fixed
        else set()
    )
    variables: list[dict[str, Any]] = []
    keys = (
        list(ranges.keys())
        if ranges
        else [
            k
            for k, v in base_params.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        ]
    )
    for k in keys:
        if k in fixed_set or (free_set is not None and k not in free_set):
            continue
        cur = base_params.get(k)
        raw = (ranges or {}).get(k)
        if isinstance(raw, Mapping):
            lo, hi = float(raw.get("min", 0.0)), float(raw.get("max", 1.0))
            typ = str(
                raw.get("type")
                or ("int" if isinstance(cur, int) and not isinstance(cur, bool) else "float")
            )
        elif isinstance(raw, (list, tuple)) and len(raw) >= 2:
            lo, hi = float(raw[0]), float(raw[1])
            typ = (
                str(raw[2])
                if len(raw) >= 3
                else ("int" if isinstance(cur, int) and not isinstance(cur, bool) else "float")
            )
        elif isinstance(cur, (int, float)) and not isinstance(cur, bool):
            val = float(cur)
            span = max(abs(val) * 0.4, 1.0)
            lo, hi = val - span, val + span
            typ = "int" if isinstance(cur, int) else "float"
        else:
            continue
        init_v = (
            float(cur)
            if isinstance(cur, (int, float)) and not isinstance(cur, bool)
            else 0.5 * (lo + hi)
        )
        variables.append({
            "name": str(k),
            "min": lo,
            "max": hi,
            "type": typ,
            "initial": max(lo, min(hi, init_v)),
        })
    return variables


def _evaluate_graph(params, *, graph, wall, curvature, channels):
    from atta import features, metrology

    merged = dict(graph.get("params") or {})
    merged.update(params)
    try:
        mesh = features.evaluate(
            graph.get("features") or [], params=merged, units=graph.get("units") or "mm",
            output=graph.get("output"), vars=graph.get("vars"), macros=graph.get("macros"),
        )
        metrics = metrology.measure(mesh, wall=wall, dihedral=True, curvature=curvature)
        metrics["bbox_mm"] = metrology.bbox_mm(mesh)
        if channels:
            importlib.import_module("atta.modules.perception")
            perc = importlib.import_module("atta.perception")
            metrics["perception"] = perc.perceive(
                mesh, views=("front",), res=40, channels=channels
            )
        return {"ok": True, "metrics": metrics}
    except AttaError as exc:
        return {"ok": False, "metrics": {}, "error": exc.to_dict()}
    except Exception as exc:
        return {"ok": False, "metrics": {}, "error": {
            "code": "graph_build_failed", "message": f"{type(exc).__name__}: {exc}"}}


def _graph_variant(
    base_rec: dict[str, Any] | None,
    spec_obj: dict[str, Any],
    count: int,
    ranges: dict[str, Any] | None,
    strategy: str,
    seed: int,
    objective: Any,
    constraints: dict[str, Any] | None,
    quality: str,
    *,
    targets: dict[str, Any] | None,
    max_evaluations: int | None,
    tolerance: float,
    initial: dict[str, Any] | None,
    pareto: bool,
    free: Any = None,
    fixed: Any = None,
    solve_flag: bool = True,
    algebraic_constraints: list[str] | None = None,
    workers: int | None = None,
) -> dict[str, Any]:
    """First-class blank-slate parametric graph solver."""
    from atta import solve as solvemod, spec as specmod
    from atta.core import kernel

    t0 = time.perf_counter()
    graph_model = dict(spec_obj.get("model") or {})
    variables = _graph_variables(graph_model, ranges, free=free, fixed=fixed)
    if not variables:
        raise AttaError(
            "no_numeric_params",
            "graph spec has no solvable numeric parameters",
            path="ranges",
            fix="add numeric keys to model.params and pass ranges={'param': [lo, hi]}",
        )
    base_params = dict(graph_model.get("params") or {})
    cons = dict(spec_obj.get("constraints") or {})
    cons.update(constraints or {})
    need_wall = _mentions(targets, "min_wall_mm") or _mentions(cons, "min_wall_mm")
    need_curv = _mentions(targets, "curvature_p95_deg") or _mentions(cons, "curvature_p95_deg")
    perc_channels = _needs_perception_channels(targets, cons, objective)

    init = dict(initial or {})
    for v in variables:
        init.setdefault(v["name"], v["initial"])

    evaluate = partial(_evaluate_graph, graph=graph_model, wall=need_wall,
                       curvature=need_curv, channels=perc_channels)

    budget = int(max_evaluations) if max_evaluations else max(48, min(240, 12 * count))
    eff_strategy = _effective_strategy(
        strategy, pareto=pareto, solve_flag=solve_flag, targets=targets
    )
    if (
        eff_strategy == "lhs"
        and not targets
        and not objective
        and not cons
        and not algebraic_constraints
    ):
        candidates = _sample_lhs_candidates(evaluate, variables, count, seed, workers)
        ok_rows = [c for c in candidates if c.get("ok")]
        return jsonable({
            "status": "ok" if ok_rows else "failed",
            "base": (base_rec or {}).get("model_id"),
            "kind": "graph",
            "recipe": None,
            "strategy": "lhs",
            "requested_strategy": strategy,
            "seed": int(seed),
            "count": len(candidates),
            "variables": variables,
            "perception_channels": perc_channels,
            "candidates": candidates,
            "best": ok_rows[0] if ok_rows else None,
            "ms": _ms(t0),
        })
    report = solvemod.solve(
        evaluate,
        workers=workers,
        variables=variables,
        targets=targets,
        constraints=cons or None,
        algebraic_constraints=algebraic_constraints,
        objective=objective,
        strategy=eff_strategy,
        count=count,
        max_evaluations=budget,
        seed=seed,
        tolerance=tolerance,
        initial=init,
    )
    report.update({
        "base": (base_rec or {}).get("model_id"),
        "kind": "graph",
        "recipe": None,
        "requested_strategy": strategy,
        "variables": variables,
        "perception_channels": perc_channels,
        "ms": _ms(t0),
    })

    solution = report.get("solution")
    if solution:
        patched_spec = copy.deepcopy(spec_obj)
        patched_spec.setdefault("schema", specmod.SCHEMA)
        patched_params = dict(base_params)
        patched_params.update(solution["params"])
        patched_spec.setdefault("model", {})["params"] = patched_params
        built = kernel.model(spec=patched_spec, quality=quality)
        mid = built["model_id"]
        summary = _model_summary(mid)
        solution.update({
            "model_id": mid,
            "model": summary,
            "facts": built.get("facts"),
            "verdict": None,
        })
        try:
            ver = _verify_basic(mid)
            solution["verdict"] = ver.get("verdict")
            solution["checks"] = ver.get("checks")
            solution["issues"] = ver.get("issues")
        except AttaError as exc:
            solution["verdict"] = "error"
            solution["error"] = exc.to_dict()
        report["solution"] = solution
        report["best"] = solution
        report["model_id"] = mid
        report["model"] = summary
        report["facts"] = built.get("facts")
        report["candidates"] = [solution]
    else:
        report["candidates"] = []
    report["ms"] = _ms(t0)
    return jsonable(report)


# --------------------------------------------------------------------------- #
# Public API: variant, solve, dispatch
# --------------------------------------------------------------------------- #


def variant(
    recipe: str | None = None,
    base: str | None = None,
    count: int = 6,
    ranges: dict[str, Any] | None = None,
    strategy: str = "lhs",
    seed: int = 42,
    objective: dict[str, Any] | str | None = None,
    constraints: dict[str, Any] | None = None,
    quality: str = "draft",
    targets: dict[str, Any] | None = None,
    max_evaluations: int | None = None,
    tolerance: float = 1e-6,
    initial: dict[str, Any] | None = None,
    pareto: bool = False,
    free: Any = None,
    fixed: Any = None,
    solve: bool = False,
    spec: dict[str, Any] | None = None,
    algebraic_constraints: list[str] | None = None,
    workers: int | None = None,
) -> dict[str, Any]:
    """Explore or inversely solve parametric graphs, assemblies, or recipes."""
    t0 = time.perf_counter()
    base_rec: dict[str, Any] | None = None

    if spec is not None:
        spec_kind = str((spec.get("model") or {}).get("kind") or "")
        if spec_kind == "graph":
            return _graph_variant(
                None,
                spec,
                count,
                ranges,
                strategy,
                seed,
                objective,
                constraints,
                quality,
                targets=targets,
                max_evaluations=max_evaluations,
                tolerance=tolerance,
                initial=initial,
                pareto=pareto,
                free=free,
                fixed=fixed,
                solve_flag=solve,
                algebraic_constraints=algebraic_constraints,
                workers=workers,
            )
        if spec_kind == "assembly":
            return _assembly_variant(
                {"spec": spec, "model_id": None, "name": spec.get("name") or "assembly"},
                count,
                ranges,
                strategy,
                seed,
                objective,
                constraints,
                quality,
                targets=targets,
                max_evaluations=max_evaluations,
                tolerance=tolerance,
                initial=initial,
                pareto=pareto,
                free=free,
                fixed=fixed,
                solve_flag=solve,
                algebraic_constraints=algebraic_constraints,
                workers=workers,
            )
        if spec_kind == "recipe":
            m_doc = spec.get("model") or {}
            recipe = recipe or m_doc.get("id")
            base_rec = {
                "preset": m_doc.get("preset") or "nominal",
                "params": dict(m_doc.get("params") or {}),
                "constraints": dict(spec.get("constraints") or {}),
            }

    if base:
        base_rec = _require_record(base)
        if base_rec.get("kind") == "assembly":
            return _assembly_variant(
                base_rec,
                count,
                ranges,
                strategy,
                seed,
                objective,
                constraints,
                quality,
                targets=targets,
                max_evaluations=max_evaluations,
                tolerance=tolerance,
                initial=initial,
                pareto=pareto,
                free=free,
                fixed=fixed,
                solve_flag=solve,
                algebraic_constraints=algebraic_constraints,
                workers=workers,
            )
        if base_rec.get("kind") == "graph":
            return _graph_variant(
                base_rec,
                base_rec.get("spec") or {},
                count,
                ranges,
                strategy,
                seed,
                objective,
                constraints,
                quality,
                targets=targets,
                max_evaluations=max_evaluations,
                tolerance=tolerance,
                initial=initial,
                pareto=pareto,
                free=free,
                fixed=fixed,
                solve_flag=solve,
                algebraic_constraints=algebraic_constraints,
                workers=workers,
            )
        recipe = recipe or base_rec.get("recipe")

    if not recipe:
        raise AttaError(
            "bad_arguments",
            "solver needs a spec, base model_id, or external recipe",
            path="spec",
            fix="pass spec={...} or base=<model_id>",
        )

    mode = str(strategy or "lhs").strip().lower()
    if bool(solve or targets or pareto or mode not in {"lhs", "sample", "random"}):
        return _variant_solve(
            recipe,
            base_rec,
            count,
            ranges,
            strategy,
            seed,
            objective,
            constraints,
            quality,
            targets=targets,
            max_evaluations=max_evaluations,
            tolerance=tolerance,
            initial=initial,
            pareto=pareto,
            free=free,
            fixed=fixed,
            algebraic_constraints=algebraic_constraints,
            workers=workers,
        )

    from atta import recipes, state

    r = recipes.get(recipe)
    preset = (base_rec or {}).get("preset") or "nominal"
    base_display = dict((base_rec or {}).get("params") or {})
    if not base_display:
        base_display = dict(r.resolve({}, preset).display)

    names, lows, highs = _sample_space(r, base_display, ranges)
    if not names:
        raise AttaError(
            "no_numeric_params",
            f"recipe {recipe} has no numeric parameters",
            path="ranges",
            fix="choose a recipe with float/int params",
        )
    samples = _lhs(int(count), len(names), int(seed))
    candidates: list[dict[str, Any]] = []
    for row in samples:
        patch: dict[str, Any] = {}
        for name, lo, hi, t in zip(names, lows, highs, row):
            value = lo + (hi - lo) * float(t)
            patch[name] = int(round(value)) if r.params[name].type == "int" else float(value)
        try:
            built = _build_recipe_via_kernel(recipe, patch, preset, quality)
        except AttaError as exc:
            candidates.append({"ok": False, "params": patch, "error": exc.to_dict()})
            continue
        mid = built["model_id"]
        rec_after = state.get(mid) or {}
        try:
            ver = _verify_basic(mid, constraints=constraints)
            verdict = ver.get("verdict")
            metrics = ver.get("metrics") or rec_after.get("metrics") or {}
        except AttaError as exc:
            verdict = "error"
            metrics = rec_after.get("metrics") or {}
            ver = {"verdict": verdict, "error": exc.to_dict()}
        candidates.append({
            "ok": True,
            "model_id": mid,
            "params": rec_after.get("params") or patch,
            "metrics": metrics,
            "facts": built.get("facts"),
            "verdict": verdict,
            "checks": ver.get("checks") if isinstance(ver, dict) else None,
            "issues": ver.get("issues") if isinstance(ver, dict) else None,
            "score": 1.0 if verdict == "pass" else 0.5 if verdict == "degraded" else 0.0,
        })

    ok_rows = [c for c in candidates if c.get("ok")]
    if objective and ok_rows:
        metric, direction = _objective(objective)
        vals = [float((c.get("metrics") or {}).get(metric) or 0.0) for c in ok_rows]
        lo_v, hi_v = min(vals), max(vals)
        for c, v in zip(ok_rows, vals):
            norm = 1.0 if hi_v <= lo_v else (v - lo_v) / (hi_v - lo_v)
            if str(direction).lower() in ("min", "minimize", "small"):
                norm = 1.0 - norm
            c["score"] = round(0.7 * norm + 0.3 * c.get("score", 0.0), 4)
            c["objective"] = {metric: v, "direction": direction}
    ok_rows.sort(key=lambda c: c.get("score", 0.0), reverse=True)
    return jsonable({
        "status": "ok",
        "recipe": recipe,
        "strategy": strategy,
        "seed": int(seed),
        "count": len(candidates),
        "candidates": candidates,
        "best": ok_rows[0] if ok_rows else None,
        "ms": _ms(t0),
    })


def solve(
    recipe: str | None = None,
    base: str | None = None,
    count: int = 6,
    ranges: dict[str, Any] | None = None,
    strategy: str = "auto",
    seed: int = 42,
    objective: dict[str, Any] | str | None = None,
    constraints: dict[str, Any] | None = None,
    quality: str = "draft",
    targets: dict[str, Any] | None = None,
    max_evaluations: int | None = None,
    tolerance: float = 1e-6,
    initial: dict[str, Any] | None = None,
    pareto: bool = False,
    free: Any = None,
    fixed: Any = None,
    spec: dict[str, Any] | None = None,
    algebraic_constraints: list[str] | None = None,
    workers: int | None = None,
) -> dict[str, Any]:
    """Inverse-solve parameters to satisfy metric targets and constraints."""
    return variant(
        recipe=recipe,
        base=base,
        count=count,
        ranges=ranges,
        strategy=strategy,
        seed=seed,
        objective=objective,
        constraints=constraints,
        quality=quality,
        targets=targets,
        max_evaluations=max_evaluations,
        tolerance=tolerance,
        initial=initial,
        pareto=pareto,
        free=free,
        fixed=fixed,
        solve=True,
        spec=spec,
        algebraic_constraints=algebraic_constraints,
        workers=workers,
    )


def dispatch(op: str | None, args: dict[str, Any], *, workers: int | None = None) -> dict[str, Any]:
    action = str(op or args.get("op") or "").strip().lower()
    solve_flag = bool(args.get("solve", False))
    pareto_flag = bool(args.get("pareto", False))
    strategy = str(args.get("strategy") or "lhs")

    if action == "solve":
        solve_flag = True
        if "strategy" not in args:
            strategy = "auto"
    elif action == "pareto":
        pareto_flag = True
        solve_flag = True
        if "strategy" not in args:
            strategy = "nsga2"
    elif action == "sample":
        solve_flag = False
        if "strategy" not in args:
            strategy = "lhs"
    elif action and action not in ("variant", ""):
        raise AttaError(
            "bad_arguments",
            f"unknown solver op {action!r}",
            path="op",
            fix="use solve | sample | pareto",
        )

    count = int(args.get("count", 6))
    if count < 1:
        raise AttaError("bad_arguments", "count must be >= 1", path="count")

    return variant(
        recipe=args.get("recipe"),
        base=args.get("base") or args.get("model_id"),
        count=count,
        ranges=args.get("ranges"),
        strategy=strategy,
        seed=int(args.get("seed", 42)),
        objective=(
            args.get("objective")
            if args.get("objective") is not None
            else args.get("objectives")
        ),
        constraints=args.get("constraints"),
        quality=str(args.get("quality") or "draft"),
        targets=args.get("targets"),
        max_evaluations=(
            int(args["max_evaluations"]) if args.get("max_evaluations") is not None else None
        ),
        tolerance=float(args["tolerance"]) if args.get("tolerance") is not None else 1e-6,
        initial=args.get("initial"),
        pareto=pareto_flag,
        free=args.get("free"),
        fixed=args.get("fixed"),
        solve=solve_flag,
        spec=args.get("spec"),
        algebraic_constraints=args.get("algebraic_constraints"),
        workers=args.get("workers") if workers is None else workers,
    )
