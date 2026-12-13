# -*- coding: utf-8 -*-
"""Constrained parameter solving over black-box mesh metrics.

The solver is deliberately independent of the geometry kernel: it takes any
``evaluate(params) -> {ok, metrics, error}`` callable.  The engine supplies one
that builds a draft mesh and measures it.  This keeps the numerical machinery
testable with synthetic functions and lets assembly use the same code for
clearance/envelope targets.

Design choices
--------------
* Variables live in a normalized unit box ``u in [0, 1]``; this makes step
  sizes, tolerances and sensitivity comparable across mm, degrees and counts.
* Constraints are *normalized violations*, so a 1 mm miss and a 1 deg miss are
  both "relative to their own scale".  Feasibility always outranks an
  objective: we never trade a failed constraint for a prettier score.
* Four strategies are provided, all derivative-free at the outer level:
  Latin hypercube (sample), compass/pattern search (robust, handles discrete
  steps), Nelder-Mead (local simplex), differential evolution (global), plus a
  Levenberg-Marquardt / SLSQP polish when the metrics are smooth enough.
* Every result carries a diagnosis: which constraints are active, the
  closest achievable point, a finite-difference sensitivity ranking, and a
  concrete "move this variable this way" recommendation.  A solver that only
  says "infeasible" is not useful to an LLM.

No fabricated measurements: this module only consumes values returned by the
caller's evaluator.  It never invents a metric.
"""

from __future__ import annotations

import math
import os
import time
from functools import partial
from typing import Any, Callable, Iterable, Mapping

import numpy as np

__all__ = [
    "flatten_metrics",
    "constraints_to_targets",
    "normalize_targets",
    "metric_value",
    "violation",
    "solve_expressions",
    "solve",
]

_EPS = 1e-12
_METRIC_ALIASES = {
    "volume": "volume_mm3", "area": "area_mm2", "wall": "min_wall_mm",
    "components": "n_components", "triangles": "n_tris",
    "size_x": "bbox_x", "size_y": "bbox_y", "size_z": "bbox_z",
    "height": "bbox_z", "width": "bbox_x", "depth": "bbox_y",
}
_NESTED_METRICS = frozenset({
    "bbox_mm", "bbox", "topology", "wall", "dihedral", "curvature",
    "perception", "sem_xray", "radar", "pheromone", "assembly_perception",
    "mass_properties",
})


# --------------------------------------------------------------------- metrics

def _num(value, default=None):
    if isinstance(value, (bool, np.bool_)):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float, np.integer, np.floating)):
        v = float(value)
        if math.isfinite(v):
            return v
    return default


def flatten_metrics(metrics: Mapping[str, Any] | None) -> dict:
    """Flatten the engine's metric document into scalar names.

    Accepted inputs are the output of ``metrology.measure`` (nested) or a
    pre-flattened dict.  Unknown keys are copied when their value is numeric.
    """
    src = dict(metrics or {})
    out: dict[str, float] = {}

    bbox = src.get("bbox_mm") or src.get("bbox") or {}
    size = bbox.get("size") if isinstance(bbox, Mapping) else None
    if isinstance(size, (list, tuple)) and len(size) >= 3:
        for axis, value in zip("xyz", size):
            v = _num(value)
            if v is not None:
                out["bbox_" + axis] = v
        out["bbox_diag"] = math.sqrt(sum(float(size[i]) ** 2 for i in range(3)))
    mn = bbox.get("min") if isinstance(bbox, Mapping) else None
    mx = bbox.get("max") if isinstance(bbox, Mapping) else None
    if isinstance(mn, (list, tuple)) and len(mn) >= 3:
        for axis, value in zip("xyz", mn):
            v = _num(value)
            if v is not None:
                out["bbox_min_" + axis] = v
    if isinstance(mx, (list, tuple)) and len(mx) >= 3:
        for axis, value in zip("xyz", mx):
            v = _num(value)
            if v is not None:
                out["bbox_max_" + axis] = v

    topo = src.get("topology") if isinstance(src.get("topology"), Mapping) else {}
    aliases = {
        "volume_mm3": ("volume_mm3", "volume"),
        "area_mm2": ("area_mm2", "area"),
        "min_wall_mm": ("min_wall_mm",),
        "genus": ("genus",),
        "n_components": ("n_components", "components"),
        "n_tris": ("n_tris", "triangles"),
        "closed": ("closed",),
        "dihedral_max_deg": ("dihedral_max_deg",),
        "curvature_p95_deg": ("curvature_p95_deg",),
    }
    for target, keys in aliases.items():
        found = None
        for key in keys:
            if key in src and _num(src[key]) is not None:
                found = _num(src[key])
                break
            if key in topo and _num(topo[key]) is not None:
                found = _num(topo[key])
                break
        if found is not None:
            out[target] = found

    # A derived metric is recorded only when it could actually be measured.
    # ``wall_thickness`` reports ``min_mm: None`` for a solid part (there is no
    # opposing surface, so there is no thickness), and writing that None via
    # ``setdefault`` would both admit a non-measurement as a metric and block a
    # later real value from overwriting it.
    wall = src.get("wall")
    if isinstance(wall, Mapping) and "min_mm" in wall:
        _min_mm = _num(wall["min_mm"])
        if _min_mm is not None:
            out.setdefault("min_wall_mm", _min_mm)
    dih = src.get("dihedral")
    if isinstance(dih, Mapping) and "max_deg" in dih:
        _max_deg = _num(dih["max_deg"])
        if _max_deg is not None:
            out.setdefault("dihedral_max_deg", _max_deg)
    curv = src.get("curvature")
    if isinstance(curv, Mapping) and "p95_deg" in curv:
        _p95 = _num(curv["p95_deg"])
        if _p95 is not None:
            out.setdefault("curvature_p95_deg", _p95)

    # 4-channel non-visual perception & assembly perception metrics (Atta 1.3.1beta)
    perc = src.get("perception") if isinstance(src.get("perception"), Mapping) else src
    if isinstance(perc, Mapping):
        sx = perc.get("sem_xray")
        if isinstance(sx, Mapping):
            views = sx.get("views") or {}
            first_v = next(iter(views.values()), {}) if isinstance(views, Mapping) else {}
            tel = first_v.get("telemetry") if isinstance(first_v, Mapping) else {}
            if isinstance(tel, Mapping):
                for sk, dk in (
                    ("max_layers", "xray_max_layers"),
                    ("hollow_ratio", "xray_hollow_ratio"),
                    ("coverage", "xray_coverage"),
                    ("edge_salience", "xray_edge_salience"),
                ):
                    v = _num(tel.get(sk))
                    if v is not None:
                        out.setdefault(dk, v)
                t_mm = tel.get("thickness_mm")
                if isinstance(t_mm, Mapping):
                    for sk, dk in (("min", "xray_min_thickness_mm"),
                                   ("median", "xray_p50_thickness_mm"),
                                   ("max", "xray_max_thickness_mm")):
                        v = _num(t_mm.get(sk))
                        if v is not None:
                            out.setdefault(dk, v)
        rad = perc.get("radar")
        if isinstance(rad, Mapping):
            ang = rad.get("angular_spectrum") or {}
            if isinstance(ang, Mapping):
                for sk, dk in (("dominant_order", "radar_symmetry_order"),
                               ("dominant_energy_ratio", "radar_symmetry_score"),
                               ("high_freq_roughness", "radar_roughness"),
                               ("mean_outer_radius_mm", "radar_outer_radius_mm")):
                    v = _num(ang.get(sk))
                    if v is not None:
                        out.setdefault(dk, v)
            son = rad.get("internal_sonar") or {}
            if isinstance(son, Mapping):
                v = _num(son.get("escape_ratio"))
                if v is not None:
                    out.setdefault("sonar_escape_ratio", v)
                e1 = son.get("echo1_inner_mm")
                if isinstance(e1, Mapping):
                    v = _num(e1.get("median"))
                    if v is not None:
                        out.setdefault("sonar_inner_r_mm", v)
                e2 = son.get("echo2_wall_mm")
                if isinstance(e2, Mapping):
                    v = _num(e2.get("median"))
                    if v is not None:
                        out.setdefault("sonar_wall_mm", v)
        ph = perc.get("pheromone")
        if isinstance(ph, Mapping):
            sk = ph.get("skeleton") or {}
            if isinstance(sk, Mapping):
                if isinstance(sk.get("cycles"), list):
                    out.setdefault("skeleton_loops", float(len(sk["cycles"])))
                if isinstance(sk.get("nodes"), list):
                    out.setdefault("skeleton_nodes", float(len(sk["nodes"])))
                bn = sk.get("bottlenecks") or []
                if isinstance(bn, list) and bn and isinstance(bn[0], Mapping):
                    br = _num(bn[0].get("min_r_mm", bn[0].get("r_mm")))
                    if br is not None:
                        out.setdefault("bottleneck_radius_mm", br)
            geo = ph.get("geodesic") or {}
            if isinstance(geo, Mapping):
                for sk, dk in (("tortuosity", "geodesic_tortuosity"),
                               ("geodesic_diameter_mm", "geodesic_diameter_mm")):
                    v = _num(geo.get(sk))
                    if v is not None:
                        out.setdefault(dk, v)
                tf = geo.get("thin_fold_hotspots")
                if isinstance(tf, list) and tf and isinstance(tf[0], Mapping):
                    v = _num(tf[0].get("fold_ratio"))
                    if v is not None:
                        out.setdefault("thin_wall_fold_ratio", v)

    asm_p = src.get("assembly_perception")
    if isinstance(asm_p, Mapping):
        pg = asm_p.get("pheromone_graph") or {}
        if isinstance(pg, Mapping):
            fp = pg.get("floating_parts")
            if isinstance(fp, list):
                out.setdefault("floating_parts_count", float(len(fp)))
        ms = asm_p.get("mate_sonar") or []
        if isinstance(ms, list) and ms:
            r_ints = [_num(m.get("radial_interference_max_mm")) for m in ms if isinstance(m, Mapping)]
            r_ints = [x for x in r_ints if x is not None]
            if r_ints:
                out.setdefault("radial_interference_max_mm", float(max(r_ints)))
            r_gaps = [_num(m.get("radial_gap_mm")) for m in ms if isinstance(m, Mapping)]
            r_gaps = [x for x in r_gaps if x is not None]
            if r_gaps:
                out.setdefault("radial_gap_mm", float(min(r_gaps)))

    mass_info = src.get("mass_properties")
    if isinstance(mass_info, Mapping):
        v = _num(mass_info.get("total_mass_g"))
        if v is not None:
            out.setdefault("mass_g", v)
        com = mass_info.get("com_mm")
        if isinstance(com, (list, tuple)) and len(com) >= 3:
            for ax, val in zip("xyz", com):
                nv = _num(val)
                if nv is not None:
                    out.setdefault("com_" + ax, nv)
        stab = mass_info.get("stability")
        if isinstance(stab, Mapping):
            sm = _num(stab.get("margin_mm"))
            if sm is not None:
                out.setdefault("stability_margin_mm", sm)

    for key, value in src.items():
        if key in out or key in _NESTED_METRICS:
            continue
        v = _num(value)
        if v is not None:
            out[str(key)] = v
    return out


def metric_value(metrics: Mapping[str, Any], name: str, default=None):
    """Look up a metric by flat name, with a few friendly aliases."""
    key = str(name)
    if not metrics:
        return default
    # Solver rows already contain finite scalars. Even a missing objective
    # should not cause another traversal of a flat metric document.
    value = _num(metrics.get(key))
    if value is not None:
        return value
    alt = _METRIC_ALIASES.get(key, key)
    if alt != key:
        value = _num(metrics.get(alt))
        if value is not None:
            return value
    if not _NESTED_METRICS.isdisjoint(metrics):
        return flatten_metrics(metrics).get(alt, default)
    # A raw scalar document may use the short form of a topology metric.
    for short in ("volume", "area", "components", "triangles"):
        if key == _METRIC_ALIASES[short]:
            return _num(metrics.get(short), default)
    return default


# --------------------------------------------------------------------- targets

def _window_from(raw) -> dict:
    if isinstance(raw, Mapping):
        lo, hi = raw.get("min"), raw.get("max")
        spec = {"lo": None if lo is None else float(lo),
                "hi": None if hi is None else float(hi)}
        if "tol" in raw:
            spec["tol"] = float(raw["tol"])
        return spec
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        return {"lo": float(raw[0]), "hi": float(raw[1])}
    raise ValueError("expected [min, max] or {min, max}, got %r" % (raw,))


def _target_from(raw) -> dict:
    if isinstance(raw, bool):
        return {"kind": "eq", "target": 1.0 if raw else 0.0, "tol": 1e-6}
    if isinstance(raw, (int, float, np.integer, np.floating)):
        return {"kind": "eq", "target": float(raw), "tol": None}
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        return {"kind": "window", **_window_from(raw)}
    if isinstance(raw, Mapping):
        if "target" in raw or "eq" in raw or "value" in raw:
            value = raw.get("target", raw.get("eq", raw.get("value")))
            return {"kind": "eq", "target": float(value),
                    "tol": raw.get("tol")}
        if "min" in raw or "max" in raw:
            return {"kind": "window", **_window_from(raw)}
    raise ValueError("bad target %r" % (raw,))


def normalize_targets(targets: Mapping[str, Any] | None) -> list[dict]:
    """Turn ``{metric: window|value|{target,tol}}`` into normalized rows."""
    rows: list[dict] = []
    for name, raw in dict(targets or {}).items():
        spec = _target_from(raw)
        spec["metric"] = str(name)
        spec["label"] = str(name)
        rows.append(spec)
    return rows


def constraints_to_targets(constraints: Mapping[str, Any] | None) -> tuple[dict, list[str]]:
    """Map verify-style constraints onto metric targets.

    Pair constraints (clearance/interference) and render contracts cannot be
    expressed as scalar recipe metrics; they are returned in ``ignored`` so the
    caller can report them instead of silently dropping them.
    """
    out: dict[str, Any] = {}
    ignored: list[str] = []
    for key, value in dict(constraints or {}).items():
        if key == "bbox":
            if isinstance(value, Mapping) and ("min" in value or "max" in value):
                mn = list(value.get("min") or [None, None, None])
                mx = list(value.get("max") or [None, None, None])
                for axis, lo, hi in zip("xyz", mn, mx):
                    out["bbox_" + axis] = {"min": lo, "max": hi}
            elif isinstance(value, Mapping):
                for axis in "xyz":
                    if axis in value and value[axis] is not None:
                        out["bbox_" + axis] = value[axis]
                if isinstance(value.get("size"), (list, tuple)):
                    for axis, v in zip("xyz", value["size"]):
                        out["bbox_" + axis] = v
            else:
                ignored.append(key)
        elif key == "min_wall_mm":
            out[key] = {"min": value} if isinstance(value, (int, float)) else value
        elif key in {"dihedral_max_deg", "curvature_p95_deg"}:
            out[key] = {"max": value} if isinstance(value, (int, float)) else value
        elif key in {"volume_mm3", "area_mm2", "genus", "closed",
                     "n_components"}:
            out[key] = value
        elif key == "envelope":
            ignored.append(key)
        elif key in {"clearance", "interference", "interfaces", "holes",
                     "render", "render_receipt", "name", "material"}:
            ignored.append(key)
        else:
            ignored.append(key)
    return out, ignored


def _scale_for(spec: dict, value: float | None) -> float:
    tol = spec.get("tol")
    if tol is not None and float(tol) > 0:
        return max(float(tol), _EPS)
    if spec["kind"] == "eq":
        target = float(spec["target"])
        return max(abs(target), 1.0)
    lo, hi = spec.get("lo"), spec.get("hi")
    if lo is not None and hi is not None and float(hi) > float(lo):
        return max(float(hi) - float(lo), 1.0)
    if value is not None:
        return max(abs(float(value)), 1.0)
    return 1.0


def violation(metrics: Mapping[str, Any], spec: dict) -> tuple[float, dict]:
    """Normalized constraint violation and a diagnostic row."""
    value = metric_value(metrics, spec["metric"])
    if value is None:
        return 1.0, {"metric": spec["metric"], "kind": spec["kind"],
                     "value": None, "target": spec.get("target"),
                     "window": [spec.get("lo"), spec.get("hi")],
                     "violation": 1.0, "reason": "metric_missing"}
    value = float(value)
    scale = _scale_for(spec, value)
    if spec["kind"] == "eq":
        target = float(spec["target"])
        delta = value - target
        return abs(delta) / scale, {
            "metric": spec["metric"], "kind": "eq", "value": value,
            "target": target, "delta": delta, "scale": scale,
            "violation": abs(delta) / scale,
        }
    lo, hi = spec.get("lo"), spec.get("hi")
    delta = 0.0
    if lo is not None and value < float(lo):
        delta = value - float(lo)
    elif hi is not None and value > float(hi):
        delta = value - float(hi)
    return abs(delta) / scale, {
        "metric": spec["metric"], "kind": "window", "value": value,
        "window": [lo, hi], "delta": delta, "scale": scale,
        "violation": abs(delta) / scale,
    }


def _objective_rows(objective=None) -> list[dict]:
    if objective is None:
        return []
    if isinstance(objective, str):
        return [{"metric": objective, "direction": "min", "weight": 1.0}]
    if isinstance(objective, Mapping):
        rows = []
        for key, value in objective.items():
            if isinstance(value, str):
                direction = "max" if value.lower().startswith("max") else "min"
                rows.append({"metric": str(key), "direction": direction,
                             "weight": 1.0})
            elif isinstance(value, (int, float)):
                rows.append({"metric": str(key),
                             "direction": "max" if float(value) > 0 else "min",
                             "weight": abs(float(value)) or 1.0})
            elif isinstance(value, Mapping):
                direction = str(value.get("direction") or "min").lower()
                direction = "max" if direction.startswith("max") else "min"
                rows.append({"metric": str(key), "direction": direction,
                             "weight": float(value.get("weight", 1.0))})
        return rows
    if isinstance(objective, (list, tuple)):
        rows = []
        for item in objective:
            if isinstance(item, str):
                rows.append({"metric": item, "direction": "min", "weight": 1.0})
            elif isinstance(item, Mapping) and item.get("metric"):
                direction = str(item.get("direction") or "min").lower()
                rows.append({"metric": str(item["metric"]),
                             "direction": "max" if direction.startswith("max")
                             else "min",
                             "weight": float(item.get("weight", 1.0))})
        return rows
    return []


# --------------------------------------------------------------------- engine

def _worker_count(workers):
    """Use the serial path by default, including for invalid environment values."""
    if workers is None:
        workers = os.environ.get("ATTA_WORKERS", 1)
    try:
        limit = os.cpu_count() or 1
        if os.name == "nt":
            limit = min(limit, 61)  # Windows ProcessPoolExecutor handle limit
        return max(1, min(int(workers), limit))
    except (TypeError, ValueError, OverflowError):
        return 1


def _init_worker(function):
    # The pool belongs to one solve. Transfer its (possibly large) graph once
    # per process, keeping geometry caches private to each worker.
    global _worker_function
    _worker_function = function


def _worker_call(item):
    return _worker_function(item)


def _can_spawn(function):
    import __main__
    import multiprocessing as mp
    import pickle

    if mp.current_process().daemon:
        return False
    # A function in an interactive main module can appear picklable locally
    # even though a fresh interpreter cannot import it by name.
    script = getattr(__main__, "__file__", None)
    if script and str(script).startswith("<"):
        return False
    target = function
    while isinstance(target, partial):
        target = target.args[0] if target.func is _try_evaluate else target.func
    if not script and getattr(target, "__module__", None) == "__main__":
        return False
    try:
        pickle.dumps(function)
    except Exception:  # User-defined state serialization can raise arbitrary errors.
        return False
    return True


class _ProcessBatches:
    """Ordered spawn map, opened lazily and shared across NSGA-II generations."""

    def __init__(self, function, workers):
        self.function = function
        self.workers = _worker_count(workers)
        self.pool = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None

    def map(self, items):
        if self.workers > 1 and len(items) > 1:
            import multiprocessing as mp
            import pickle
            from concurrent.futures import ProcessPoolExecutor

            if self.pool is None and not _can_spawn(self.function):
                self.workers = 1
                return map(self.function, items)
            try:
                if self.pool is None:
                    self.pool = ProcessPoolExecutor(
                        max_workers=min(self.workers, len(items)), mp_context=mp.get_context("spawn"),
                        initializer=_init_worker, initargs=(self.function,))
                chunk = max(1, len(items) // (4 * self.workers))
                return list(self.pool.map(_worker_call, items, chunksize=chunk))
            except (pickle.PickleError, TypeError, AttributeError, OSError, RuntimeError):
                # Local callbacks, untransportable results or unavailable process
                # resources. No rows have been scored or charged to the budget yet.
                self.workers = 1
        # Advance local evaluators a row at a time. A custom callback may
        # reuse one mutable result buffer across consecutive evaluations.
        return map(self.function, items)


def _try_evaluate(evaluate, params):
    try:
        return evaluate(dict(params))
    except Exception as exc:  # A failed geometry build is solver data.
        return {"ok": False, "error": {"code": "evaluate_failed",
                                       "message": "%s: %s" % (type(exc).__name__, exc)}}


class _Problem:
    def __init__(self, evaluate: Callable[[dict], dict], variables: list[dict],
                 targets: list[dict], objectives: list[dict], *,
                 max_evaluations: int, seed: int, trace: bool = False, workers: int | None = None):
        self.evaluate = evaluate
        self.workers = _worker_count(workers)
        self.vars = variables
        self.targets = targets
        self.objectives = objectives
        self.max_evaluations = max(0, int(max_evaluations))
        self.seed = int(seed)
        self.trace = bool(trace)
        self.cache: dict[tuple, dict] = {}
        self.rows: list[dict] = []
        self.n_eval = 0
        self.n_cache = 0
        self.n_fail = 0

    # -- variables ---------------------------------------------------------
    def params(self, u: np.ndarray) -> dict:
        out = {}
        for var, t in zip(self.vars, np.asarray(u, dtype=np.float64)):
            lo, hi = float(var["min"]), float(var["max"])
            value = lo + max(0.0, min(1.0, float(t))) * (hi - lo)
            if var.get("type") == "int":
                value = int(round(value))
                value = max(int(round(lo)), min(int(round(hi)), value))
            else:
                value = float(value)
            out[var["name"]] = value
        return out

    def key(self, params: dict) -> tuple:
        out = []
        for var in self.vars:
            value = params.get(var["name"])
            if var.get("type") == "int":
                out.append(int(value))
            else:
                out.append(round(float(value), 9))
        return tuple(out)

    # -- evaluation --------------------------------------------------------
    def batches(self):
        return _ProcessBatches(partial(_try_evaluate, self.evaluate), self.workers)

    def batch(self, points, pool, *, stop_at_budget=False):
        """Submit first occurrences in budget order. Replay all cache accounting,
        scoring and tie breaking in exactly the same order as serial evaluation.
        """
        results = None
        remaining = self.max_evaluations - self.n_eval
        if pool.workers > 1 and remaining > 1 and len(points) > 1:
            pending = {}
            for params in points:
                key = self.key(params)
                if key not in self.cache:
                    pending.setdefault(key, params)
                    if len(pending) == remaining:
                        break
            if len(pending) > 1:
                results = iter(pool.map(list(pending.values())))
        rows = []
        for params in points:
            if stop_at_budget and self.n_eval >= self.max_evaluations:
                break
            rows.append(self.run(params, results=results))
        return rows

    def sample(self, n):
        with self.batches() as pool:
            return self.batch(self.lhs(n), pool)

    def run(self, params: dict, *, results=None) -> dict:
        key = self.key(params)
        if key in self.cache:
            self.n_cache += 1
            row = dict(self.cache[key])
            row["cached"] = True
            return row
        if self.n_eval >= self.max_evaluations:
            return {"ok": False, "params": dict(params), "error": {
                "code": "budget_exhausted", "message": "evaluation budget reached"},
                "violation": 1e12, "feasible": False, "budget": True}
        self.n_eval += 1
        row: dict[str, Any]
        raw = next(results) if results is not None else _try_evaluate(self.evaluate, params)
        if not isinstance(raw, Mapping):
            raw = {"ok": False, "error": {"code": "bad_evaluate_result",
                                          "message": "evaluator returned %r" % (raw,)}}
        ok = bool(raw.get("ok", True))
        if not ok:
            self.n_fail += 1
        metrics = raw.get("metrics") if isinstance(raw.get("metrics"), Mapping) else raw
        flat = flatten_metrics(metrics)
        total = 0.0
        details = []
        for spec in self.targets:
            v, detail = violation(flat, spec)
            total += v * float(spec.get("weight", 1.0))
            details.append(detail)
        feasible = ok and total <= 1e-9
        row = {
            "ok": bool(ok),
            "params": dict(params),
            "metrics": flat,
            "raw_metrics": dict(metrics or {}),
            "verdict": raw.get("verdict"),
            "error": raw.get("error"),
            "violation": round(float(total), 12),
            "violations": details,
            "feasible": feasible,
            "score": self._score(flat, total, ok),
        }
        self.cache[key] = row
        self.rows.append(row)
        return row

    def _score(self, metrics: dict, total: float, ok: bool) -> float:
        # Feasibility dominates; within the feasible set the weighted objective
        # decides.  Infeasible points are ranked by how close they are, so the
        # "closest achievable" report is meaningful.
        if not ok:
            return -1e9 - float(total)
        if not self.objectives:
            return -float(total)
        total_obj = 0.0
        for obj in self.objectives:
            value = metric_value(metrics, obj["metric"])
            if value is None:
                continue
            sign = -1.0 if obj["direction"] == "min" else 1.0
            total_obj += float(obj.get("weight", 1.0)) * sign * float(value)
        return -float(total) * 1e6 + total_obj

    @staticmethod
    def _rank(row: dict) -> tuple:
        return (bool(row.get("feasible")), bool(row.get("ok")),
                -float(row.get("violation", 1e12)), float(row.get("score", -1e18)))

    def best(self) -> dict | None:
        return max(self.rows, key=self._rank, default=None)

    # -- sampling ----------------------------------------------------------
    def lhs(self, n: int) -> list[dict]:
        n = max(1, int(n))
        d = max(1, len(self.vars))
        rng = np.random.default_rng(self.seed)
        u = np.empty((n, d), dtype=np.float64)
        for j in range(d):
            cuts = (np.arange(n) + rng.random(n)) / n
            u[:, j] = cuts[rng.permutation(n)]
        return [self.params(row) for row in u]

    def random(self, n: int) -> list[dict]:
        rng = np.random.default_rng(self.seed + 7919)
        u = rng.random((max(1, int(n)), max(1, len(self.vars))))
        return [self.params(row) for row in u]

    # -- compass / pattern search -----------------------------------------
    def compass(self, start: dict, *, step0: float = 0.25,
                min_step: float = 1e-4, budget: int | None = None) -> dict:
        current = self.run(start)
        limit = self.max_evaluations
        if budget is not None:
            limit = min(limit, self.n_eval + budget)
        u = np.array([self._u(start, var) for var in self.vars], dtype=np.float64)
        step = np.full(len(self.vars), max(1e-6, float(step0)), dtype=np.float64)
        while float(np.max(step)) >= float(min_step):
            if self.n_eval >= limit:
                break
            improved = False
            order = list(range(len(self.vars)))
            # Most sensitive variables first: cheap and helps a lot when the
            # evaluator is near the budget.
            order.sort(key=lambda i: abs(self.vars[i]["max"] - self.vars[i]["min"]),
                       reverse=True)
            for i in order:
                for sign in (1.0, -1.0):
                    if self.n_eval >= limit:
                        return current
                    trial_u = u.copy()
                    trial_u[i] = min(1.0, max(0.0, trial_u[i] + sign * step[i]))
                    if abs(trial_u[i] - u[i]) < 1e-12:
                        continue
                    trial_params = self.params(trial_u)
                    row = self.run(trial_params)
                    if self._better(row, current):
                        u, current = trial_u, row
                        improved = True
                        break
            if improved:
                step = np.minimum(step * 1.15, np.repeat(0.5, len(self.vars)))
            else:
                step *= 0.5
        return current

    def _u(self, params: dict, var: dict) -> float:
        lo, hi = float(var["min"]), float(var["max"])
        if hi <= lo:
            return 0.0
        return max(0.0, min(1.0, (float(params.get(var["name"], lo)) - lo) / (hi - lo)))

    @staticmethod
    def _better(a: dict, b: dict | None) -> bool:
        return b is None or _Problem._rank(a) > _Problem._rank(b)


# --------------------------------------------------------------------- wrappers

def _pack_bounds(variables: list[dict]):
    lo = np.array([float(v["min"]) for v in variables], dtype=np.float64)
    hi = np.array([float(v["max"]) for v in variables], dtype=np.float64)
    hi = np.where(hi < lo, lo, hi)
    return lo, hi


def _nelder_mead(prob: _Problem, start: dict, *, maxiter: int) -> dict:
    from scipy.optimize import minimize
    lo, hi = _pack_bounds(prob.vars)
    x0 = np.array([prob._u(start, v) for v in prob.vars], dtype=np.float64)

    def objective(u):
        params = prob.params(np.clip(u, 0.0, 1.0))
        row = prob.run(params)
        return -float(row.get("score", -1e18))

    res = minimize(objective, x0, method="Nelder-Mead",
                   options={"maxiter": max(10, int(maxiter)),
                            "xatol": 1e-5, "fatol": 1e-7})
    return prob.run(prob.params(np.clip(res.x, 0.0, 1.0)))


def _differential_evolution(prob: _Problem, *, maxiter: int,
                            popsize: int = 8) -> dict:
    from scipy.optimize import differential_evolution
    if not prob.vars:
        return prob.run({})
    bounds = [(0.0, 1.0) for _ in prob.vars]

    def objective(u):
        params = prob.params(np.asarray(u, dtype=np.float64))
        row = prob.run(params)
        return -float(row.get("score", -1e18))

    res = differential_evolution(
        objective, bounds, seed=prob.seed, maxiter=max(1, int(maxiter)),
        popsize=max(2, int(popsize)), tol=1e-6, mutation=(0.4, 1.0),
        recombination=0.8, polish=False, updating="immediate", workers=1,
    )
    return prob.run(prob.params(np.clip(res.x, 0.0, 1.0)))


def _residual_vector(prob: _Problem, u: np.ndarray, baseline: dict | None = None) -> np.ndarray:
    row = prob.run(prob.params(u))
    res = []
    flat = row.get("metrics") or {}
    if baseline is None:
        baseline = prob.rows[0]["metrics"] if prob.rows else {}
    for spec in prob.targets:
        value = metric_value(flat, spec["metric"])
        scale = _scale_for(spec, value)
        if value is None:
            res.append(1.0)
        elif spec["kind"] == "eq":
            res.append((float(value) - float(spec["target"])) / scale)
        else:
            lo, hi = spec.get("lo"), spec.get("hi")
            d = 0.0
            if lo is not None and float(value) < float(lo):
                d = float(value) - float(lo)
            elif hi is not None and float(value) > float(hi):
                d = float(value) - float(hi)
            res.append(d / scale)
    # Squaring a signed residual loses the min/max direction. Use a monotone
    # softplus loss, centered and scaled once at the start of this polish.
    for obj in prob.objectives:
        value = metric_value(flat, obj["metric"])
        if value is None:
            res.append(1.0)
        else:
            ref = metric_value(baseline, obj["metric"], 0.0)
            sign = 1.0 if obj["direction"] == "min" else -1.0
            z = sign * (value - ref) / max(1.0, abs(ref))
            weight = abs(float(obj.get("weight", 1.0)))
            strength = 1e-4 if prob.targets else 1.0
            res.append(strength * math.sqrt(weight * np.logaddexp(0.0, z)))
    if not res:
        res = [0.0]
    return np.asarray(res, dtype=np.float64)


def _coordinate_polish(prob: _Problem, start: dict, *, passes: int = 2) -> dict:
    """Coordinate secant polish.

    Each variable is nudged once per violated target, using a finite-difference
    slope.  It is much cheaper than a full Jacobian when the recipe has ten
    parameters but only two targets, and it handles monotone metrics exactly.
    """
    current = prob.run(start)
    for _ in range(max(1, int(passes))):
        improved = False
        for var in prob.vars:
            if prob.n_eval >= prob.max_evaluations:
                return current
            for spec in prob.targets:
                if prob.n_eval >= prob.max_evaluations:
                    return current
                v, detail = violation(current.get("metrics") or {}, spec)
                if v <= 1e-9:
                    continue
                value = detail.get("value")
                if value is None:
                    continue
                if spec["kind"] == "eq":
                    desired = float(spec["target"])
                else:
                    lo, hi = spec.get("lo"), spec.get("hi")
                    if lo is not None and float(value) < float(lo):
                        desired = float(lo)
                    elif hi is not None and float(value) > float(hi):
                        desired = float(hi)
                    else:
                        continue
                name = var["name"]
                cur = float(current["params"].get(name, var["min"]))
                step = max(1e-3, 0.01 * (float(var["max"]) - float(var["min"])))
                if var.get("type") == "int":
                    step = max(1.0, round(step))
                probe_params = dict(current["params"])
                if cur + step > var["max"]:
                    step = -step
                probe_params[name] = max(var["min"], min(var["max"], cur + step))
                probe_params[name] = (int(round(probe_params[name]))
                                      if var.get("type") == "int"
                                      else float(probe_params[name]))
                step = probe_params[name] - cur
                if not step:
                    continue
                probe_row = prob.run(probe_params)
                probe_value = metric_value(probe_row.get("metrics") or {},
                                           spec["metric"])
                if probe_value is None or abs(float(probe_value) - float(value)) < 1e-12:
                    continue
                slope = (float(probe_value) - float(value)) / step
                if abs(slope) < 1e-12:
                    continue
                delta = (desired - float(value)) / slope
                target_value = cur + delta
                target_value = max(float(var["min"]), min(float(var["max"]),
                                                           target_value))
                if var.get("type") == "int":
                    target_value = int(round(target_value))
                if target_value == cur:
                    continue
                trial = dict(current["params"])
                trial[name] = target_value
                row = prob.run(trial)
                if prob._better(row, current):
                    current = row
                    improved = True
        if not improved:
            break
    return current


def _local_polish(prob: _Problem, start: dict, *, max_nfev: int) -> dict:
    from scipy.optimize import least_squares
    if not prob.vars:
        return prob.run(start)
    u0 = np.array([prob._u(start, v) for v in prob.vars], dtype=np.float64)
    initial = prob.run(prob.params(u0))
    baseline = initial.get("metrics", {})
    first_trial = len(prob.rows)
    diff_step = 2e-3

    def residual(u):
        return _residual_vector(prob, u, baseline)

    def jacobian(u):
        # SciPy's built-in diff_step is relative to u and collapses near zero.
        # Use a fixed unit-box step large enough to resolve mesh noise.
        base = residual(u)
        jac = np.empty((len(base), len(u)))
        for j in range(len(u)):
            probe = u.copy()
            h = diff_step if u[j] + diff_step <= 1.0 else -diff_step
            probe[j] += h
            jac[:, j] = (residual(probe) - base) / h
        return jac

    try:
        # TRF sizes its initial trust region from x0. At the origin the first
        # step would otherwise be smaller than the evaluation cache precision.
        least_squares(
            residual, np.clip(u0, diff_step, 1.0 - diff_step), jac=jacobian,
            bounds=(0.0, 1.0), method="trf", loss="linear",
            xtol=1e-12, ftol=1e-12, gtol=1e-14, max_nfev=max(1, int(max_nfev)),
        )
    except (ValueError, np.linalg.LinAlgError):
        pass
    return max([initial, *prob.rows[first_trial:]], key=prob._rank)


def _objective_matrix(rows: list[dict], objectives: list[dict]) -> np.ndarray:
    """Minimization coordinates shared by the front, knee and NSGA-II."""
    values = np.empty((len(rows), len(objectives)))
    for i, row in enumerate(rows):
        flat = row.get("metrics") or {}
        for j, obj in enumerate(objectives):
            value = metric_value(flat, obj["metric"])
            values[i, j] = (np.inf if value is None else
                            value if obj["direction"] == "min" else -value)
    return values


def _dominance_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise Pareto dominance with O(len(a) * len(b)) working memory."""
    no_worse = np.ones((len(a), len(b)), dtype=bool)
    better = np.zeros_like(no_worse)
    for x, y in zip(a.T, b.T):
        no_worse &= x[:, None] <= y
        better |= x[:, None] < y
    return no_worse & better


def _pareto_front(rows: Iterable[dict], objectives: list[dict]) -> list[dict]:
    pool = [r for r in rows if r.get("ok") and r.get("metrics")]
    pool = [r for r in pool if r.get("feasible")] or pool
    if not pool or not objectives:
        return []
    vectors = _objective_matrix(pool, objectives)
    # The archive can be much larger than a single NSGA-II population.
    seen = set()
    front = []
    for start in range(0, len(pool), 256):
        block = vectors[start:start + 256]
        dominated = _dominance_matrix(vectors, block).any(axis=0)
        for i in np.flatnonzero(~dominated):
            key = tuple(np.round(block[i], 9))
            if key not in seen:
                seen.add(key)
                front.append(pool[start + i])
    return front


def _screen_variables(prob: _Problem, start: dict | None,
                      targets: list[dict]) -> list[dict]:
    """Keep only variables that move a violated target at the start point.

    A ten-parameter recipe often has two parameters that matter for a given
    bbox/volume target.  Screening costs two evaluations per variable and
    removes the rest, which both speeds the search and stops the optimizer from
    wandering into parameter combinations that violate recipe constraints.
    """
    if not targets or len(prob.vars) <= 2:
        return list(prob.vars)
    base_params = start or prob.params(np.array([
        prob._u({v["name"]: v["initial"]}, v) if "initial" in v else 0.5
        for v in prob.vars
    ]))
    base = prob.run(base_params)
    if not base.get("metrics"):
        return list(prob.vars)
    metrics = set(t["metric"] for t in targets)
    keep = []
    for var in prob.vars:
        lo, hi = float(var["min"]), float(var["max"])
        span = hi - lo
        if span <= 0:
            keep.append(var)
            continue
        h = max(1e-3, 0.02 * span)
        if var.get("type") == "int":
            h = max(1.0, round(h))
        moved = False
        for sign in (1.0, -1.0):
            params = dict(base_params)
            value = float(params.get(var["name"], lo)) + sign * h
            value = max(lo, min(hi, value))
            if var.get("type") == "int":
                value = int(round(value))
            params[var["name"]] = value
            row = prob.run(params)
            if not row.get("metrics"):
                continue
            for metric in metrics:
                a = metric_value(base["metrics"], metric)
                b = metric_value(row["metrics"], metric)
                if a is None or b is None:
                    continue
                scale = max(1.0, abs(float(a)))
                if abs(float(b) - float(a)) > 1e-4 * scale:
                    moved = True
                    break
            if moved:
                break
        if moved:
            keep.append(var)
    return keep or list(prob.vars)


def _sensitivity(prob: _Problem, row: dict, *, variables: list[str] | None = None,
                 targets: list[dict] | None = None,
                 objectives: list[dict] | None = None) -> list[dict]:
    """Central-difference sensitivity at the incumbent, in normalized units."""
    if not row or not row.get("metrics") or not prob.vars:
        return []
    names = set(variables or [v["name"] for v in prob.vars])
    metrics = sorted({t["metric"] for t in (targets or [])} |
                     {o["metric"] for o in (objectives or [])})
    if not metrics:
        return []
    out = []
    for var in prob.vars:
        if var["name"] not in names:
            continue
        lo, hi = float(var["min"]), float(var["max"])
        span = hi - lo
        if span <= _EPS:
            continue
        h = max(1e-4, 1e-3 * span)
        plus = dict(row["params"])
        minus = dict(row["params"])
        if var.get("type") == "int":
            h = max(1.0, round(0.02 * span))
            plus[var["name"]] = int(round(plus[var["name"]] + h))
            minus[var["name"]] = int(round(minus[var["name"]] - h))
        else:
            plus[var["name"]] = float(plus[var["name"]] + h)
            minus[var["name"]] = float(minus[var["name"]] - h)
        plus[var["name"]] = min(var["max"], plus[var["name"]])
        minus[var["name"]] = max(var["min"], minus[var["name"]])
        if plus[var["name"]] == minus[var["name"]]:
            continue
        rp = prob.run(plus)
        rm = prob.run(minus)
        # A single remaining evaluation still permits a one-sided slope.
        if rp.get("budget"):
            rp, plus = row, row["params"]
        if rm.get("budget"):
            rm, minus = row, row["params"]
        if plus[var["name"]] == minus[var["name"]]:
            continue
        if not rp.get("metrics") or not rm.get("metrics"):
            continue
        slopes = {}
        for metric in metrics:
            vp = metric_value(rp["metrics"], metric)
            vm = metric_value(rm["metrics"], metric)
            if vp is None or vm is None:
                continue
            slope = (float(vp) - float(vm)) / (float(plus[var["name"]]) -
                                               float(minus[var["name"]]))
            slopes[metric] = slope
        if slopes:
            out.append({
                "variable": var["name"],
                "range": [lo, hi],
                "unit": var.get("unit") or "mm",
                "slopes": {k: round(float(v), 9) for k, v in slopes.items()},
            })
    return out


def _recommendations(prob: _Problem, row: dict, targets: list[dict],
                     sensitivity: list[dict]) -> list[dict]:
    if not row:
        return []
    out = []
    flat = row.get("metrics") or {}
    for spec in targets:
        v, detail = violation(flat, spec)
        if v <= 1e-9:
            continue
        metric = spec["metric"]
        value = detail.get("value")
        ranked = []
        for item in sensitivity:
            slope = item["slopes"].get(metric)
            if slope is None or abs(float(slope)) < 1e-12:
                continue
            ranked.append((abs(float(slope)), item, float(slope)))
        ranked.sort(key=lambda x: x[0], reverse=True)
        moves = []
        for _, item, slope in ranked[:3]:
            if spec["kind"] == "eq":
                delta = float(spec["target"]) - float(value) if value is not None else 0.0
            else:
                lo, hi = spec.get("lo"), spec.get("hi")
                delta = 0.0
                if value is not None and lo is not None and float(value) < float(lo):
                    delta = float(lo) - float(value)
                elif value is not None and hi is not None and float(value) > float(hi):
                    delta = float(hi) - float(value)
            step = delta / slope if abs(slope) > _EPS else 0.0
            direction = "increase" if step > 0 else "decrease" if step < 0 else "hold"
            lo, hi = item["range"]
            step = max(lo - float(row["params"].get(item["variable"], lo)),
                       min(hi - float(row["params"].get(item["variable"], lo)), step))
            side = []
            for other in targets:
                if other["metric"] == metric:
                    continue
                other_slope = item["slopes"].get(other["metric"])
                if other_slope is None or abs(float(other_slope)) < 1e-12:
                    continue
                projected = float(other_slope) * step
                if abs(projected) < 1e-12:
                    continue
                current_other = metric_value(
                    row.get("metrics") or {}, other["metric"])
                o_val, _ = violation(row.get("metrics") or {}, other)
                side.append({
                    "metric": other["metric"],
                    "projected_delta": round(projected, 6),
                    "current": None if current_other is None
                    else round(float(current_other), 6),
                    "already_violated": bool(o_val > 1e-9),
                })
            side.sort(key=lambda s: abs(float(s["projected_delta"])), reverse=True)
            moves.append({
                "variable": item["variable"],
                "direction": direction,
                "move_to": round(float(row["params"].get(item["variable"], 0.0)) + step, 6),
                "delta": round(step, 6),
                "unit": item.get("unit"),
                "slope": round(slope, 9),
                "side_effects": side[:3],
            })
        out.append({
            "metric": metric,
            "value": value,
            "target": spec.get("target"),
            "window": [spec.get("lo"), spec.get("hi")],
            "violation": round(float(v), 9),
            "moves": moves,
        })
    return out


# --------------------------------------------------------------------- public

def _normalize_variables(ranges: Mapping[str, Any] | None,
                         variables: list[dict] | None = None,
                         integer_names: Iterable[str] = ()) -> list[dict]:
    ints = {str(x) for x in (integer_names or ())}
    if variables:
        out = []
        for var in variables:
            row = dict(var)
            row["name"] = str(row["name"])
            row.setdefault("min", 0.0)
            row.setdefault("max", 1.0)
            row.setdefault("type", "int" if row["name"] in ints else "float")
            if row["type"] == "int":
                row["min"] = int(round(float(row["min"])))
                row["max"] = int(round(float(row["max"])))
            else:
                row["min"] = float(row["min"])
                row["max"] = float(row["max"])
            if row["max"] < row["min"]:
                row["min"], row["max"] = row["max"], row["min"]
            out.append(row)
        return out
    out = []
    for name, raw in dict(ranges or {}).items():
        row = {"name": str(name)}
        if isinstance(raw, Mapping):
            lo = raw.get("min", 0.0)
            hi = raw.get("max", 1.0)
            typ = raw.get("type") or ("int" if name in ints else "float")
            if "step" in raw:
                row["step"] = float(raw["step"])
        elif isinstance(raw, (list, tuple)) and len(raw) >= 2:
            lo, hi, typ = raw[0], raw[1], raw[2] if len(raw) > 2 else (
                "int" if name in ints else "float")
        else:
            continue
        row["min"], row["max"] = lo, hi
        row["type"] = str(typ)
        if row["type"] == "int":
            row["min"], row["max"] = int(round(float(lo))), int(round(float(hi)))
        else:
            row["min"], row["max"] = float(lo), float(hi)
        if row["max"] < row["min"]:
            row["min"], row["max"] = row["max"], row["min"]
        out.append(row)
    return out


# ------------------------------------------------------------------ monster solvers (Atta 1.3.1beta)

def solve_expressions(
    constraints: list[str],
    ranges: Mapping[str, Any],
    *,
    objective: str | None = None,
    direction: str = "min",
    initial: Mapping[str, Any] | None = None,
    seed: int = 42,
    n_starts: int = 8,
) -> dict:
    """Solve algebraic constraints in the unit box using the safe feature ASTs.

    SLSQP optimizes a continuous relaxation. Only the rounded, returned
    parameters are eligible for the feasibility and objective comparison.
    """
    from scipy.optimize import minimize
    from .errors import AttaError
    from .features import _compile_expr

    vars_ = _normalize_variables(ranges)
    if not vars_:
        raise ValueError("solve_expressions requires at least one variable")
    names = [v["name"] for v in vars_]
    lo, hi = _pack_bounds(vars_)
    span = hi - lo
    integers = {v["name"] for v in vars_ if v["type"] == "int"}
    continuous = set(names) - integers

    def scope_from_u(u):
        return dict(zip(names, (lo + np.clip(u, 0.0, 1.0) * span).tolist()))

    rng = np.random.default_rng(int(seed))
    starts = []
    if initial:
        x = np.array([initial.get(name, mid) for name, mid in zip(names, (lo + hi) / 2)],
                     dtype=np.float64)
        starts.append(np.clip((x - lo) / np.maximum(span, _EPS), 0.0, 1.0))
    starts.append(np.full(len(names), 0.5))
    starts.extend(rng.random(len(names)) for _ in range(int(n_starts) - len(starts)))

    # The scale must be constant during line searches and differentiation.
    reference = scope_from_u(starts[0])
    parsed = []
    scipy_cons = []
    for raw in constraints or []:
        s = str(raw).strip()
        for op in ("<=", ">=", "==", "<", ">"):
            if op not in s:
                continue
            lhs, rhs = (side.strip() for side in s.split(op, 1))
            refs = set()
            left = _compile_expr(lhs, "expr.lhs", referenced_names=refs)
            right = _compile_expr(rhs, "expr.rhs", referenced_names=refs)
            scale = max(1.0, abs(float(left(reference))), abs(float(right(reference))))
            factor = (-1.0 if op in ("<=", "<") else 1.0) / scale
            # Relative tolerance alone can conceal a half-count rounding
            # error. Only apply the absolute check to integer-dependent rows.
            abs_tol = math.inf
            if refs & integers:
                abs_tol = 1e-6 if refs & continuous else 0.0
            parsed.append((f"{lhs} {op} {rhs}", op, left, right, abs_tol))

            def residual(u, l=left, r=right, f=factor):
                scope = scope_from_u(u)
                return f * (float(l(scope)) - float(r(scope)))

            scipy_cons.append({"type": "eq" if op == "==" else "ineq", "fun": residual})
            break

    obj = _compile_expr(objective, "expr.obj") if objective else None
    sign = 1.0 if str(direction).lower().startswith("min") else -1.0
    obj_scale = max(1.0, abs(float(obj(reference)))) if obj else 1.0

    def candidate(u):
        params = scope_from_u(u)
        for var in vars_:
            name = var["name"]
            value = params[name]
            params[name] = (int(round(value)) if var["type"] == "int" else
                            min(var["max"], max(var["min"], round(value, 9))))
        rows = []
        total = 0.0
        for label, op, left, right, abs_tol in parsed:
            lv, rv = float(left(params)), float(right(params))
            slack = rv - lv if op in ("<=", "<") else lv - rv
            miss = abs(slack) if op == "==" else max(0.0, -slack)
            magnitude = max(1.0, abs(lv), abs(rv))
            viol = miss / magnitude
            total += viol
            ok = viol <= 1e-6 and miss <= max(abs_tol, 16 * math.ulp(magnitude))
            if op in ("<", ">"):
                ok = slack > 0.0
            rows.append({"expr": label, "lhs": lv, "rhs": rv,
                         "slack": round(slack, 9), "violation": round(viol, 9),
                         "ok": ok})
        feasible = total <= 1e-5 and all(row["ok"] for row in rows)
        value = sign * float(obj(params)) if obj else 0.0
        rank = (not feasible, 0.0 if feasible else total, value, total)
        return rank, {"ok": feasible, "feasible": feasible, "violation": round(total, 9),
                      "params": params, "constraints": rows}

    best_key, best = candidate(starts[0])
    bounds = [(0.0, 1.0)] * len(names)
    for i, u0 in enumerate(starts):
        if best["feasible"] and obj is None:
            break

        def objective_fn(u):
            if obj is None:
                return 1e-4 * float(np.sum((u - u0) ** 2))
            return sign * float(obj(scope_from_u(u))) / obj_scale

        try:
            # A feasible integer start may be lost when the relaxed minimizer
            # rounds to the wrong side of an inequality.
            if i:
                key, result = candidate(u0)
                if key < best_key:
                    best_key, best = key, result
            res = minimize(objective_fn, u0, method="SLSQP", bounds=bounds,
                           constraints=scipy_cons, options={"maxiter": 120, "ftol": 1e-10})
            key, result = candidate(res.x)
        except (AttaError, ArithmeticError, ValueError, np.linalg.LinAlgError):
            # A trial or its rounded assignment may leave the expression domain.
            continue
        if key < best_key:
            best_key, best = key, result
    return best


def _polish_constraints(prob: _Problem, *, cobyla: bool) -> list[dict]:
    """Reuse the measured values in each row for both sides of a window."""
    constraints = []
    for index, spec in enumerate(prob.targets):
        eq = spec["kind"] == "eq"
        if not eq and spec.get("lo") is None and spec.get("hi") is None:
            continue

        def constraint(u, i=index, sp=spec):
            row = prob.run(prob.params(u))
            val = row["violations"][i]["value"] if row.get("ok") else None
            if sp["kind"] == "eq":
                if val is None:
                    return -1.0
                delta = val - sp["target"]
                if cobyla:
                    tol = sp.get("tol")
                    return (1e-6 if tol is None else float(tol)) - abs(delta)
                return delta / _scale_for(sp, sp["target"])
            lo, hi = sp.get("lo"), sp.get("hi")
            if val is None:
                return [-1.0, -1.0] if lo is not None and hi is not None else -1.0
            if lo is None:
                return (hi - val) / _scale_for(sp, hi)
            lower = (val - lo) / _scale_for(sp, lo)
            if hi is None:
                return lower
            return [lower, (hi - val) / _scale_for(sp, hi)]

        constraints.append({"type": "eq" if eq and not cobyla else "ineq", "fun": constraint})
    return constraints


def _slsqp_polish(prob: _Problem, start: dict, *, maxiter: int = 40) -> dict:
    """True constrained SQP (SciPy SLSQP) over normalized unit box."""
    from scipy.optimize import minimize

    if not prob.vars:
        return prob.run(start)
    u0 = np.array([prob._u(start, v) for v in prob.vars], dtype=np.float64)
    baseline = prob.run(prob.params(u0)).get("metrics", {})
    # A single constant keeps the objective on the same numerical scale as
    # the constraints without changing relative weights or the Hessian shape.
    scale = max(1.0, sum(abs(float(o.get("weight", 1.0)) *
                             metric_value(baseline, o["metric"], 0.0))
                         for o in prob.objectives))

    def obj_fn(u: np.ndarray) -> float:
        if not prob.objectives:
            return 1e-4 * float(np.sum((u - u0) ** 2))
        row = prob.run(prob.params(u))
        if not row.get("ok"):
            return 1e9
        value = 0.0
        for obj in prob.objectives:
            mv = metric_value(row["metrics"], obj["metric"])
            if mv is None:
                return 1e9
            sign = 1.0 if obj["direction"] == "min" else -1.0
            value += sign * float(obj.get("weight", 1.0)) * mv
        return value / scale

    try:
        res = minimize(
            obj_fn, u0, method="SLSQP", bounds=[(0.0, 1.0)] * len(prob.vars),
            constraints=_polish_constraints(prob, cobyla=False),
            options={"maxiter": max(5, int(maxiter)), "ftol": 1e-8, "eps": 1e-3},
        )
        return prob.run(prob.params(res.x))
    except Exception:  # noqa: BLE001
        return prob.run(start)


def _cobyla_polish(prob: _Problem, start: dict, *, maxiter: int = 60) -> dict:
    """Derivative-free constrained linear-approximation optimization (COBYLA)."""
    from scipy.optimize import minimize

    if not prob.vars:
        return prob.run(start)
    u0 = np.array([prob._u(start, v) for v in prob.vars], dtype=np.float64)

    def obj_fn(u: np.ndarray) -> float:
        row = prob.run(prob.params(u))
        return -float(row.get("score", -1e18))

    try:
        res = minimize(
            obj_fn, u0, method="COBYLA", bounds=[(0.0, 1.0)] * len(prob.vars),
            constraints=_polish_constraints(prob, cobyla=True),
            options={"maxiter": max(10, int(maxiter)), "rhobeg": 0.12, "tol": 1e-5},
        )
        return prob.run(prob.params(res.x))
    except Exception:  # noqa: BLE001
        return prob.run(start)


class _ThinPlateSpline:
    """Multi-output TPS in standard deviations, with an affine polynomial tail."""

    def __init__(self, x: np.ndarray, y: np.ndarray):
        from scipy.spatial import cKDTree
        from scipy.spatial.distance import cdist

        self.x = x
        self.tree = cKDTree(x)
        # Even identical decimal values can have a tiny nonzero computed std.
        constant = np.ptp(y, axis=0) == 0
        self.mean = np.where(constant, y[0], y.mean(axis=0))
        std = y.std(axis=0)
        self.scale = np.where(constant | (std == 0.0), 1.0, std)
        self.z = (y - self.mean) / self.scale

        # Solve once for all outputs. The affine tail imposes P.T @ w = 0.
        n, d = x.shape
        r2 = cdist(x, x, metric="sqeuclidean")
        kernel = 0.5 * r2 * np.log(np.maximum(r2, np.finfo(float).tiny))
        kernel.flat[::n + 1] += 1e-6
        p = np.column_stack((np.ones(n), x))
        system = np.block([[kernel, p], [p.T, np.zeros((d + 1, d + 1))]])
        rhs = np.vstack((self.z, np.zeros((d + 1, y.shape[1]))))
        try:
            coeff = np.linalg.solve(system, rhs)
        except np.linalg.LinAlgError:
            # Fixed or discrete variables can make the affine tail rank deficient.
            coeff = np.linalg.lstsq(system, rhs, rcond=None)[0]
        self.weights, self.offset, self.linear = coeff[:n], coeff[n], coeff[n + 1:]

    def predict(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return standardized predictions and their (metrics, variables) Jacobian."""
        delta = u - self.x
        r2 = np.einsum("ij,ij->i", delta, delta)
        log_r2 = np.log(np.maximum(r2, np.finfo(float).tiny))
        # phi(r) = r² log(r), grad phi = (1 + log(r²)) * delta, zero at a knot.
        value = (0.5 * r2 * log_r2) @ self.weights + self.offset + u @ self.linear
        grad = self.weights.T @ ((1.0 + log_r2)[:, None] * delta) + self.linear.T
        return value, grad


def _surrogate_acquisition(model: _ThinPlateSpline, limits: list[tuple],
                           weights: np.ndarray, incumbent: float | None):
    """Negative log(EI * PoF) and gradient, or just -log(PoF) until feasible.

    The spline has no posterior variance. Use half the distance to the nearest
    observation as a local uncertainty estimate in standardized output units.
    Assume independent errors for the individual target intervals.
    """
    from scipy.special import erfcx, log_ndtr, ndtr

    log_sqrt_2pi = 0.5 * math.log(2.0 * math.pi)

    def cdf_over_pdf(z):
        # Phi(z) / phi(z) without exponentiating a large negative tail.
        return math.sqrt(math.pi / 2) * erfcx(-z / math.sqrt(2))

    def acquisition(u):
        mean, jac = model.predict(u)
        distance, nearest = model.tree.query(u)
        sigma = math.hypot(0.5 * distance, 1e-4)
        grad_sigma = 0.25 * (u - model.x[nearest]) / sigma
        log_gain = 0.0
        grad_mean = np.zeros_like(mean)
        d_sigma = 0.0

        if incumbent is not None:
            improvement = incumbent - float(weights @ mean)
            z = improvement / sigma
            # dEI/dmean = -Phi(z), dEI/dsigma = phi(z).
            if z < 0.0:
                ratio = cdf_over_pdf(z)
                ei_over_pdf = sigma * max(1.0 + z * ratio, np.finfo(float).eps)
                log_gain = math.log(ei_over_pdf) - 0.5 * z * z - log_sqrt_2pi
                grad_mean -= (ratio / ei_over_pdf) * weights
                d_sigma = 1.0 / ei_over_pdf
            else:
                cdf = float(ndtr(z))
                pdf = math.exp(-0.5 * z * z - log_sqrt_2pi)
                ei = improvement * cdf + sigma * pdf
                log_gain = math.log(ei)
                grad_mean -= (cdf / ei) * weights
                d_sigma = pdf / ei

        for j, lo, hi in limits:
            a = (lo - mean[j]) / sigma
            b = (hi - mean[j]) / sigma
            # Subtract CDFs in log space, reflecting right-tail intervals to
            # avoid cancellation. A zero-width target uses the density limit.
            left, right = (-b, -a) if a > 0.0 else (a, b)
            log_left, log_right = float(log_ndtr(left)), float(log_ndtr(right))
            if log_left == log_right:
                log_gain -= 0.5 * a * a + math.log(sigma) + log_sqrt_2pi
                grad_mean[j] += a / sigma
                d_sigma += (a * a - 1.0) / sigma
                continue
            fraction = -math.expm1(log_left - log_right)
            log_gain += log_right + math.log(fraction)
            # Density / interval probability, factoring out Phi(right) to
            # avoid subtracting extremely large logs for impossible targets.
            pa = (math.exp(log_left - log_right) / cdf_over_pdf(left) / fraction
                  if math.isfinite(left) else 0.0)
            pb = (1.0 / cdf_over_pdf(right) if right < 0.0 else
                  math.exp(-0.5 * right * right - log_sqrt_2pi - log_right)) / fraction
            if a > 0.0:
                pa, pb = pb, pa
            grad_mean[j] += (pa - pb) / sigma
            d_sigma += ((a * pa if pa else 0.0) - (b * pb if pb else 0.0)) / sigma

        return -float(log_gain), -(grad_mean @ jac + d_sigma * grad_sigma)

    return acquisition


def _rbf_surrogate_search(prob: _Problem, *, n_rounds: int = 16,
                          n_virtual: int = 12) -> dict | None:
    """Choose one measured design per round by multi-start constrained EI."""
    from scipy.optimize import minimize

    d = len(prob.vars)
    names = sorted({t["metric"] for t in prob.targets + prob.objectives})
    if not d or not names:
        return prob.best()
    rng = np.random.default_rng(prob.seed + 31337)
    index = {name: i for i, name in enumerate(names)}
    bounds = [(0.0, 1.0)] * d
    raw_weights = np.zeros(len(names))
    for obj in prob.objectives:
        sign = 1.0 if obj["direction"] == "min" else -1.0
        raw_weights[index[obj["metric"]]] += sign * float(obj.get("weight", 1.0))

    for _ in range(int(n_rounds)):
        if prob.n_eval >= prob.max_evaluations:
            break
        # Missing or failed measurements never enter the fit or the incumbent.
        rows, values = [], []
        for row in prob.rows:
            if not row.get("ok"):
                continue
            measured = [metric_value(row["metrics"], name) for name in names]
            if None not in measured:
                rows.append(row)
                values.append(measured)
        if len(rows) < max(4, d + 2):
            break
        feasible = np.array([r["feasible"] for r in rows])
        if feasible.any() and not prob.objectives:
            break
        x = np.array([[prob._u(r["params"], v) for v in prob.vars] for r in rows])
        model = _ThinPlateSpline(x, np.asarray(values))

        # Convert physical bounds and the weighted objective to the spline's
        # coordinates. Only the difference from the incumbent enters EI.
        limits = []
        for spec in prob.targets:
            j = index[spec["metric"]]
            if spec["kind"] == "eq":
                target = spec["target"]
                tol = spec.get("tol")
                radius = 1e-6 * _scale_for(spec, target) if tol is None else float(tol)
                lo, hi = target - radius, target + radius
            else:
                lo, hi = spec.get("lo"), spec.get("hi")
            a = -math.inf if lo is None else (lo - model.mean[j]) / model.scale[j]
            b = math.inf if hi is None else (hi - model.mean[j]) / model.scale[j]
            if a > b:
                return prob.best()
            limits.append((j, a, b))
        weights = raw_weights * model.scale
        incumbent = None
        norm = np.linalg.norm(weights)
        if feasible.any() and norm > 0.0:
            weights /= norm
            incumbent = float(np.min(model.z[feasible] @ weights))
        acquisition = _surrogate_acquisition(model, limits, weights, incumbent)

        # Seed bounded gradient searches near good observed points and across
        # the box. Keep starts as fallbacks if a minimum rounds to a cache hit.
        top = sorted(range(len(rows)), key=lambda i: prob._rank(rows[i]), reverse=True)[:2]
        local = np.clip(x[top] + rng.normal(0.0, 0.1, size=(len(top), d)), 0.0, 1.0)
        seeds = np.vstack((local, rng.random((max(2, int(n_virtual)), d))))
        candidates = sorted(seeds, key=lambda u: acquisition(u)[0])
        for u0 in candidates[:4]:
            result = minimize(acquisition, u0, jac=True, method="L-BFGS-B", bounds=bounds,
                              options={"maxiter": 24, "maxls": 15, "ftol": 1e-10})
            if np.isfinite(result.x).all():
                candidates.append(result.x)

        best_params = None
        best_loss = math.inf
        for u in candidates:
            params = prob.params(u)
            if prob.key(params) in prob.cache:
                continue
            # Rank the actual integer-rounded location, not its relaxation.
            point = np.array([prob._u(params, v) for v in prob.vars])
            if model.tree.query(point)[0] < 1e-7:
                continue
            loss, _ = acquisition(point)
            if loss < best_loss:
                best_params, best_loss = params, loss
        if best_params is None:
            break
        prob.run(best_params)
    return prob.best()


def _nsga2_pareto(prob: _Problem, *, pop_size: int = 16, generations: int = 6) -> list[dict]:
    """True NSGA-II evolutionary multi-objective search (fast non-dominated sorting + crowding distance)."""
    with prob.batches() as pool:
        return _evolve_population(prob, pop_size, generations, pool)


def _evolve_population(prob, pop_size, generations, pool):
    d = len(prob.vars)
    if d == 0 or not prob.objectives:
        return []
    rng = np.random.default_rng(prob.seed + 9187)
    pop_n = max(6, min(int(pop_size), max(6, prob.max_evaluations // 3)))
    pop_u = np.array([[prob._u(p, v) for v in prob.vars] for p in prob.lhs(pop_n)], dtype=np.float64)
    pop_rows = prob.batch([prob.params(u) for u in pop_u], pool)

    pop_values = _objective_matrix(pop_rows, prob.objectives)

    def fast_nondominated_sort(rows: list[dict], values: np.ndarray) -> list[list[int]]:
        feasible = np.array([bool(r.get("feasible")) for r in rows])
        violation = np.array([r.get("violation", np.inf) if r.get("ok") else np.inf
                              for r in rows])
        dominates = _dominance_matrix(values, values)
        # Feasible rows dominate all infeasible rows. Among infeasible rows
        # only constraint violation matters, irrespective of objective units.
        dominates &= feasible[:, None] & feasible
        dominates |= feasible[:, None] & ~feasible
        dominates |= (~feasible[:, None] & ~feasible
                      & (violation[:, None] < violation))
        counts = dominates.sum(axis=0)
        fronts = []
        front = np.flatnonzero(counts == 0)
        while front.size:
            fronts.append(front.tolist())
            counts[front] = -1
            counts -= dominates[front].sum(axis=0)
            front = np.flatnonzero(counts == 0)
        return fronts

    def crowding_distance(front: list[int], values: np.ndarray) -> dict[int, float]:
        if len(front) <= 2:
            return dict.fromkeys(front, math.inf)
        dist = np.zeros(len(front))
        for col in values[front].T:
            order = np.argsort(col, kind="stable")
            order = order[np.isfinite(col[order])]
            if len(order) < 2:
                continue
            span = col[order[-1]] - col[order[0]]
            if span <= _EPS:
                continue
            dist[order[[0, -1]]] = np.inf
            dist[order[1:-1]] += (col[order[2:]] - col[order[:-2]]) / span
        return dict(zip(front, dist))

    for _gen in range(max(1, int(generations))):
        if prob.n_eval >= prob.max_evaluations:
            break
        fronts = fast_nondominated_sort(pop_rows, pop_values)
        rank_of = {}
        crowd_of = {}
        for r_idx, fr in enumerate(fronts):
            cd = crowding_distance(fr, pop_values)
            for idx in fr:
                rank_of[idx] = r_idx
                crowd_of[idx] = cd[idx]

        def tournament() -> int:
            i, j = int(rng.integers(0, len(pop_rows))), int(rng.integers(0, len(pop_rows)))
            if rank_of[i] < rank_of[j]:
                return i
            if rank_of[j] < rank_of[i]:
                return j
            return i if crowd_of[i] >= crowd_of[j] else j

        off_u = []
        for _ in range(pop_n):
            p1, p2 = pop_u[tournament()], pop_u[tournament()]
            # SBX-like blend crossover + polynomial mutation
            alpha = rng.uniform(-0.15, 1.15, size=d)
            child = np.clip(alpha * p1 + (1.0 - alpha) * p2, 0.0, 1.0)
            mut_mask = rng.random(d) < max(0.2, 1.0 / d)
            child[mut_mask] = np.clip(child[mut_mask] + rng.normal(0.0, 0.12, size=int(mut_mask.sum())), 0.0, 1.0)
            off_u.append(child)
        off_rows = prob.batch([prob.params(u) for u in off_u], pool, stop_at_budget=True)
        if not off_rows:
            break

        comb_u = np.vstack([pop_u, np.asarray(off_u[:len(off_rows)], dtype=np.float64)])
        comb_rows = pop_rows + off_rows
        comb_values = np.vstack([pop_values, _objective_matrix(off_rows, prob.objectives)])
        comb_fronts = fast_nondominated_sort(comb_rows, comb_values)
        next_indices: list[int] = []
        for fr in comb_fronts:
            if len(next_indices) + len(fr) <= pop_n:
                next_indices.extend(fr)
            else:
                cd = crowding_distance(fr, comb_values)
                rem = pop_n - len(next_indices)
                next_indices.extend(sorted(fr, key=lambda idx: cd[idx], reverse=True)[:rem])
                break
        pop_u = comb_u[next_indices]
        pop_values = comb_values[next_indices]
        pop_rows = [comb_rows[idx] for idx in next_indices]

    return pop_rows


def _pareto_knee(pareto_rows: list[dict], objectives: list[dict]) -> dict | None:
    """Pick the utopia-closest balanced trade-off point on a Pareto front."""
    if not pareto_rows or not objectives:
        return None
    arr = _objective_matrix(pareto_rows, objectives)
    complete = np.isfinite(arr).all(axis=1)
    if not complete.any():
        return None
    pareto_rows = [r for r, ok in zip(pareto_rows, complete) if ok]
    arr = arr[complete]
    lo = arr.min(axis=0)
    hi = arr.max(axis=0)
    span = np.where(hi - lo > 1e-12, hi - lo, 1.0)
    normed = (arr - lo) / span
    dists = np.linalg.norm(normed, axis=1)
    return pareto_rows[int(np.argmin(dists))]


def _jacobian_conditioning(sensitivity: list[dict]) -> dict:
    """Compute Jacobian condition number and effective rank from sensitivity matrix."""
    if not sensitivity:
        return {"condition_number": None, "rank": 0, "shape": [0, 0]}
    metrics = sorted({m for item in sensitivity for m in (item.get("slopes") or {})})
    if not metrics:
        return {"condition_number": None, "rank": 0, "shape": [0, len(sensitivity)]}
    J = np.zeros((len(metrics), len(sensitivity)), dtype=np.float64)
    for j, item in enumerate(sensitivity):
        lo, hi = item.get("range", [0.0, 1.0])
        span = max(float(hi) - float(lo), 1e-12)
        for i, m in enumerate(metrics):
            J[i, j] = float((item.get("slopes") or {}).get(m, 0.0)) * span
    try:
        s = np.linalg.svd(J, compute_uv=False)
        tol = max(1e-12, 1e-7 * float(s[0]) if len(s) else 1e-12)
        rank = int(np.sum(s > tol))
        cond = (float(s[0] / s[rank - 1]) if rank >= 2 and s[rank - 1] > 1e-12
                else (1.0 if rank == 1 else None))
        return {
            "condition_number": round(cond, 3) if cond is not None else None,
            "rank": rank,
            "shape": [int(J.shape[0]), int(J.shape[1])],
            "singular_values": [round(float(v), 6) for v in s[:8]],
        }
    except np.linalg.LinAlgError:
        return {"condition_number": None, "rank": 0, "shape": [int(J.shape[0]), int(J.shape[1])]}


def solve(evaluate: Callable[[dict], dict],
          ranges: Mapping[str, Any] | None = None,
          *,
          variables: list[dict] | None = None,
          integer_names: Iterable[str] = (),
          targets: Mapping[str, Any] | None = None,
          constraints: Mapping[str, Any] | None = None,
          algebraic_constraints: list[str] | None = None,
          objectives=None,
          objective=None,
          strategy: str = "auto",
          count: int = 24,
          max_evaluations: int = 120,
          seed: int = 42,
          tolerance: float = 1e-6,
          initial: Mapping[str, Any] | None = None,
          sensitivity: bool = True,
          trace: bool = False,
          workers: int | None = None) -> dict:
    """Solve for parameters that meet metric targets and objectives.

    ``evaluate(params)`` must return ``{"ok": bool, "metrics": {...}}``.
    ``workers`` defaults to ATTA_WORKERS or one. Independent candidate batches
    can run in spawned processes. Local callbacks and dependent steps run here.

    Strategies (Atta 1.3.1beta monster solver):
    * ``auto`` / ``hybrid``: Algebraic pre-solve + LHS + adaptive RBF surrogate +
      multi-basin compass + coordinate secant + TRF / SLSQP polish.
    * ``surrogate`` / ``rbf``: LHS + adaptive thin-plate-spline RBF surrogate search.
    * ``slsqp``: True constrained Sequential Quadratic Programming.
    * ``cobyla``: Derivative-free constrained linear approximation.
    * ``pareto`` / ``nsga`` / ``nsga2``: True NSGA-II non-dominated sorting + crowding distance.
    * ``lhs``, ``compass``, ``nelder-mead``, ``differential-evolution``, ``local`` / ``lm``.
    """
    t0 = time.perf_counter()
    vars_ = _normalize_variables(ranges, variables, integer_names)
    if not vars_:
        raise ValueError("solve needs at least one variable; pass ranges="
                         "{'height': [80, 120]}")
    c_targets, ignored = constraints_to_targets(constraints)
    merged = dict(c_targets)
    merged.update(dict(targets or {}))
    tgt = normalize_targets(merged)
    objs = _objective_rows(objectives if objectives is not None else objective)
    if not tgt and not objs:
        raise ValueError("solve needs targets or an objective")

    strategy = str(strategy or "auto").strip().lower()
    full_budget = max(0, int(max_evaluations))
    do_polish = strategy not in {"lhs", "sample"}
    diagnostic_budget = min(2 * len(vars_), full_budget // 3) if sensitivity else 0
    search_budget = full_budget - diagnostic_budget
    reserve = max(12, min(48, full_budget // 4)) if do_polish else 0
    prob = _Problem(evaluate, vars_, tgt, objs,
                    max_evaluations=min(search_budget, max(1, search_budget - reserve)),
                    seed=seed, trace=trace, workers=workers)

    # Optional fast algebraic warm-start before touching 3D builds
    alg_warmstart = None
    start = None
    if initial:
        values = {v["name"]: initial.get(v["name"], v.get("initial", v["min"]))
                  for v in vars_}
        start = prob.params(np.array([prob._u(values, v) for v in vars_]))
    if algebraic_constraints:
        try:
            alg_res = solve_expressions(
                list(algebraic_constraints),
                {v["name"]: [v["min"], v["max"], v.get("type", "float")] for v in vars_},
                initial=start, seed=seed,
            )
            alg_warmstart = alg_res
            if alg_res.get("ok") and alg_res.get("params"):
                start = dict(alg_res["params"])
        except Exception:  # noqa: BLE001
            alg_warmstart = {"ok": False}

    screened_out: list[str] = []
    if tgt and not objs and strategy not in {"lhs", "sample", "pareto", "nsga", "nsga2"} and len(vars_) > 2:
        active = _screen_variables(prob, start, tgt)
        if active and len(active) < len(vars_):
            kept = {v["name"] for v in active}
            screened_out = [v["name"] for v in vars_ if v["name"] not in kept]
            prob.vars = active
            vars_ = active
    used = strategy
    candidates: list[dict] = []

    if strategy in {"auto", "hybrid", "lhs", "sample"}:
        n = max(2, int(count))
        candidates = prob.sample(n)
        if start:
            candidates.append(prob.run(start))
        if strategy in {"lhs", "sample"}:
            used = "lhs"
        else:
            # Adaptive RBF surrogate stage when enough samples & remaining budget exist
            rem = prob.max_evaluations - prob.n_eval
            if rem >= 12 and len(vars_) >= 1 and len(prob.rows) >= max(4, len(vars_) + 2):
                n_rbf = min(max(6, rem // 3), 24)
                _rbf_surrogate_search(prob, n_rounds=n_rbf)
                used = "lhs+rbf_surrogate+compass"
            else:
                used = "lhs+compass"
            # Require separation in at least one unit-box coordinate. Split
            # the remaining search budget so the first basin cannot use both.
            basins = []
            ranked = sorted((r for r in prob.rows if r.get("ok")),
                            key=prob._rank, reverse=True)
            for row in ranked:
                p = row["params"]
                if not basins or any(abs(prob._u(p, v) - prob._u(basins[0], v)) >= 0.1
                                     for v in vars_):
                    basins.append(p)
                if len(basins) == 2:
                    break
            for i, p in enumerate(basins):
                remaining = prob.max_evaluations - prob.n_eval
                if remaining <= 0:
                    break
                allocation = max(1, remaining // (len(basins) - i))
                candidates.append(prob.compass(p, budget=allocation))
    elif strategy in {"surrogate", "rbf", "bayesian"}:
        n_init = max(len(vars_) + 3, min(int(count), max(6, prob.max_evaluations // 3)))
        candidates = prob.sample(n_init)
        if start:
            candidates.append(prob.run(start))
        _rbf_surrogate_search(prob, n_rounds=max(6, prob.max_evaluations - prob.n_eval))
        used = "rbf-surrogate"
    elif strategy in {"compass", "pattern", "hooke", "hooke-jeeves"}:
        candidates = prob.sample(max(2, int(count)))
        start_row = prob.best()
        if start_row:
            candidates.append(prob.compass(start_row["params"]))
        used = "compass"
    elif strategy in {"nelder", "nelder-mead", "simplex"}:
        candidates = prob.sample(max(2, min(int(count), 8)))
        start_row = prob.best() or prob.run(prob.params(np.full(len(vars_), 0.5)))
        candidates.append(_nelder_mead(prob, start_row["params"],
                                       maxiter=max(20, prob.max_evaluations // 2)))
        used = "nelder-mead"
    elif strategy in {"de", "differential-evolution", "global"}:
        best = _differential_evolution(prob, maxiter=max(4, int(count)))
        candidates.append(best)
        candidates.append(prob.compass(best["params"])) if prob.n_eval < prob.max_evaluations else None
        used = "differential-evolution"
    elif strategy == "slsqp":
        candidates = prob.sample(max(2, min(int(count), 8)))
        if start:
            candidates.append(prob.run(start))
        start_row = prob.best()
        if start_row:
            candidates.append(_slsqp_polish(prob, start_row["params"], maxiter=max(15, prob.max_evaluations // 2)))
        used = "slsqp"
    elif strategy == "cobyla":
        candidates = prob.sample(max(2, min(int(count), 8)))
        if start:
            candidates.append(prob.run(start))
        start_row = prob.best()
        if start_row:
            candidates.append(_cobyla_polish(prob, start_row["params"], maxiter=max(20, prob.max_evaluations)))
        used = "cobyla"
    elif strategy in {"local", "least-squares", "lm"}:
        candidates = prob.sample(max(2, min(int(count), 8)))
        start_row = prob.best()
        if start_row:
            candidates.append(_local_polish(prob, start_row["params"],
                                             max_nfev=max(20, prob.max_evaluations)))
        used = "least-squares"
    elif strategy in {"pareto", "nsga", "nsga2"}:
        if objs:
            pop_n = max(8, min(int(count), max(8, prob.max_evaluations // 4)))
            gens = max(2, (prob.max_evaluations - pop_n) // max(1, pop_n))
            candidates = _nsga2_pareto(prob, pop_size=pop_n, generations=gens)
            used = "nsga2+pareto"
        else:
            candidates = prob.sample(max(4, int(count)))
            used = "lhs+pareto"
    else:
        raise ValueError("unknown strategy %r; use auto|hybrid|surrogate|lhs|compass|"
                         "nelder-mead|differential-evolution|local|slsqp|cobyla|pareto|nsga2" % strategy)

    # Keep the diagnostic probes inside the caller's evaluation budget.
    prob.max_evaluations = search_budget
    best = prob.best()
    if best is None:
        best = {"ok": False, "params": {}, "metrics": {}, "violation": 1e12,
                "feasible": False, "score": -1e18}
    tol = max(float(tolerance), 1e-9)

    def _ok(row):
        return bool(row.get("ok", True)) and float(
            row.get("violation", 1e12)) <= tol

    feasible = _ok(best)
    if do_polish and (not feasible or prob.objectives) and prob.n_eval < search_budget:
        polished = _coordinate_polish(prob, best["params"], passes=2)
        if prob._better(polished, best):
            best = polished
            feasible = _ok(best)
    if do_polish and prob.objectives and prob.targets and prob.n_eval < search_budget:
        polished = _slsqp_polish(prob, best["params"],
                                 maxiter=max(8, (search_budget - prob.n_eval) // max(2, len(prob.vars) + 1)))
        if prob._better(polished, best):
            best = polished
            feasible = _ok(best)
    if do_polish and (not feasible or prob.objectives) and prob.n_eval < search_budget:
        polished = _local_polish(prob, best["params"],
                                 max_nfev=search_budget - prob.n_eval)
        if prob._better(polished, best):
            best = polished
            feasible = _ok(best)
    if do_polish and not feasible and prob.n_eval < search_budget:
        candidates.append(prob.compass(best["params"], step0=0.02,
                                       min_step=1e-6))
    # A line search can visit the best feasible row before its last iterate.
    best = prob.best() or best
    prob.max_evaluations = full_budget
    if sensitivity:
        sens = _sensitivity(prob, best, targets=tgt, objectives=objs)
        # Probes are measured designs too. A probe can meet the last target.
        best = prob.best() or best
    else:
        sens = []
    feasible = _ok(best)
    if feasible:
        best["feasible"] = True
    recs = _recommendations(prob, best, tgt, sens)
    pareto = _pareto_front(prob.rows, objs) if objs else []
    pareto = sorted(pareto, key=lambda r: (
        -float(r.get("score", -1e18)), float(r.get("violation", 1e12))))[:32]
    knee = _pareto_knee(pareto, objs) if pareto else None
    conditioning = _jacobian_conditioning(sens)

    # Enrich violations with explicit slack & active-constraint detection
    enriched_violations = []
    active_constraints = []
    for v in (best.get("violations") or []):
        row_v = dict(v, ok=float(v.get("violation", 1)) <= tol)
        val = row_v.get("value")
        slack = None
        if val is not None:
            if row_v.get("kind") == "eq" and row_v.get("target") is not None:
                slack = abs(float(val) - float(row_v["target"]))
            elif row_v.get("kind") == "window":
                lo_v, hi_v = (row_v.get("window") or [None, None])[:2]
                slacks = []
                if lo_v is not None:
                    slacks.append(float(val) - float(lo_v))
                if hi_v is not None:
                    slacks.append(float(hi_v) - float(val))
                if slacks:
                    slack = min(slacks)
        row_v["slack"] = round(float(slack), 9) if slack is not None else None
        is_active = slack is not None and abs(float(slack)) <= max(1e-4, tol * 10.0)
        row_v["active"] = bool(is_active)
        if is_active:
            active_constraints.append(row_v["metric"])
        enriched_violations.append(row_v)

    diagnostics = {
        "feasible": feasible,
        "violation": round(float(best.get("violation", 1e12)), 12),
        "targets": tgt,
        "violations": enriched_violations,
        "active_constraints": active_constraints,
        "conditioning": conditioning,
        "algebraic_warmstart": alg_warmstart,
        "ignored_constraints": ignored,
        "objectives": objs,
        "evaluations": prob.n_eval,
        "cache_hits": prob.n_cache,
        "screened_out": screened_out,
        "variables": [v["name"] for v in prob.vars],
        "unique_points": len(prob.rows),
        "failures": prob.n_fail,
        "budget": prob.max_evaluations,
        "budget_exhausted": prob.n_eval >= prob.max_evaluations,
    }
    return {
        "status": "ok" if feasible else "infeasible",
        "strategy": used,
        "feasible": feasible,
        "solution": _public_row(best) if feasible else None,
        "best": _public_row(best),
        "closest": _public_row(best),
        "pareto": [_public_row(r) for r in pareto],
        "pareto_knee": _public_row(knee),
        "diagnostics": diagnostics,
        "sensitivity": sens,
        "recommendations": recs,
        "iterations": len(prob.rows),
        "ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def _public_row(row: dict | None) -> dict | None:
    if row is None:
        return None
    return {
        "params": dict(row.get("params") or {}),
        "metrics": dict(row.get("metrics") or {}),
        "violation": round(float(row.get("violation", 0.0)), 12),
        "feasible": bool(row.get("feasible")),
        "score": round(float(row.get("score", 0.0)), 9),
        "verdict": row.get("verdict"),
        "error": row.get("error"),
        "cached": bool(row.get("cached", False)),
    }
