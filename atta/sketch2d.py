# -*- coding: utf-8 -*-
"""Pure NumPy/SciPy 2D Geometric Constraint Sketch Solver (Atta 1.3.1beta).

Zero external dependencies beyond NumPy and SciPy — inspired by FreeCAD
PlaneGCS (DogLeg / Trust-Region Reflective + SVD DOF/redundancy analysis) and
SolveSpace (sparse Jacobian constraint graph).

Everything in this module operates natively in **millimetres** and **degrees**.

Supported entities
------------------
* ``point``  — ``{id, type:"point", x, y, fixed?:bool}``
* ``line``   — ``{id, type:"line", p1, p2, construction?:bool, tag?:str}``
  (``p1``/``p2`` may be point IDs or inline ``[x, y]`` coordinates)
* ``circle`` — ``{id, type:"circle", center, radius, fixed_radius?:bool, construction?:bool, tag?:str}``
* ``arc``    — ``{id, type:"arc", center, p1, p2, radius?:float, cw?:bool, construction?:bool, tag?:str}``

Supported constraints (including fix)
----------------------------------------------
``fix``, ``coincident``, ``horizontal``, ``vertical``, ``distance``,
``distance_x``, ``distance_y``, ``length``, ``radius``, ``diameter``,
``parallel``, ``perpendicular``, ``angle``, ``equal``, ``concentric``,
``tangent``, ``point_on_line``, ``point_on_circle``, ``midpoint``,
``symmetric``, ``collinear``.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ._constraint_graph import conflict_scores, edge_blocks, minimal_conflict, rank_svd
from .errors import AttaError

SCHEMA = "atta.sketch2d/v1"

ENTITY_TYPES: tuple[str, ...] = ("point", "line", "circle", "arc")

CONSTRAINT_TYPES: tuple[str, ...] = (
    "fix",
    "coincident",
    "horizontal",
    "vertical",
    "distance",
    "distance_x",
    "distance_y",
    "length",
    "radius",
    "diameter",
    "parallel",
    "perpendicular",
    "angle",
    "equal",
    "concentric",
    "tangent",
    "point_on_line",
    "point_on_circle",
    "midpoint",
    "symmetric",
    "collinear",
)

_CONSTRAINT_ALIASES: dict[str, str] = {
    "fixed": "fix",
    "pin": "fix",
    "lock": "fix",
    "dx": "distance_x",
    "dy": "distance_y",
    "horiz": "horizontal",
    "vert": "vertical",
    "perp": "perpendicular",
    "ortho": "perpendicular",
    "dist": "distance",
    "len": "length",
    "rad": "radius",
    "diam": "diameter",
    "dia": "diameter",
    "eq": "equal",
    "conc": "concentric",
    "tan": "tangent",
    "sym": "symmetric",
    "mid": "midpoint",
    "on_line": "point_on_line",
    "on_circle": "point_on_circle",
}


# ------------------------------------------------------------------ internal model

@dataclass
class _VarSlot:
    name: str
    value: float
    fixed: bool = False
    lb: float = -np.inf
    ub: float = np.inf


@dataclass
class _PointRec:
    id: str
    x_var: int
    y_var: int


@dataclass
class _LineRec:
    id: str
    p1: str
    p2: str
    construction: bool = False
    tag: str | None = None


@dataclass
class _CircleRec:
    id: str
    center: str
    r_var: int
    construction: bool = False
    tag: str | None = None


@dataclass
class _ArcRec:
    id: str
    center: str
    p1: str
    p2: str
    r_var: int
    cw: bool = False
    construction: bool = False
    tag: str | None = None


@dataclass
class _Equation:
    op: str
    cols: tuple[int, ...]
    params: tuple[float, ...] = ()


@dataclass
class _ConstraintTerm:
    id: str
    ctype: str
    equations: list[_Equation]
    user_index: int  # -1 for intrinsic arc radius constraints

    @property
    def nrows(self):
        return len(self.equations)


def _xy(point):
    return point.x_var, point.y_var


def _linear(cols, weights, value=0.):
    return _Equation("linear", tuple(cols), (*weights, value))


def _radius_row(a, b, radius):
    return _Equation("length", (*_xy(a), *_xy(b), radius), (-1., 0.))


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _perp(v):
    return np.column_stack((-v[:, 1], v[:, 0]))


def _length(v):
    n = np.sqrt(_dot(v, v) + 1e-24)
    return n, v / n[:, None]


class _SketchEquations:
    """Batch rows by primitive and arity. Scatter local partials into CSR.

    Repeated indices are intentional, e.g. two lines sharing a point.
    Summing their contributions in CSR implements the chain rule.
    """

    def __init__(self, terms, slots, scale):
        self.scale = scale
        self.free = np.array([i for i, v in enumerate(slots) if not v.fixed], dtype=int)
        self.shape = (sum(t.nrows for t in terms), len(slots))
        groups = {}
        indices = []
        for term in terms:
            for eq in term.equations:
                key = (eq.op, len(eq.cols))
                groups.setdefault(key, []).append((len(indices), eq.cols, eq.params))
                indices.append(eq.cols)
        self.indptr = np.cumsum([0] + [len(c) for c in indices])
        self.indices = np.array([i for row in indices for i in row], dtype=int)
        self.groups = []
        for (op, width), entries in groups.items():
            rows, cols, params = zip(*entries)
            rows = np.asarray(rows)
            positions = self.indptr[rows, None] + np.arange(width)
            self.groups.append((op, rows, np.asarray(cols), np.asarray(params), positions))

    def evaluate(self, vals, *, full=False):
        from scipy.sparse import csr_matrix

        residual = np.empty(self.shape[0])
        data = np.empty(len(self.indices))
        for op, rows, cols, p, pos in self.groups:
            v = vals[cols]
            if op == "linear":
                g = p[:, :-1]
                r = _dot(v, g) - p[:, -1]
            elif op == "length":
                n, u = _length(v[:, 2:4] - v[:, :2])
                r = n + _dot(v[:, 4:], p[:, :-1]) - p[:, -1]
                g = np.hstack((-u, u, p[:, :-1]))
            elif op == "equal":
                n1, u1 = _length(v[:, 2:4] - v[:, :2])
                n2, u2 = _length(v[:, 6:8] - v[:, 4:6])
                r = n1 - n2
                g = np.hstack((-u1, u1, u2, -u2))
            elif op == "angle":
                # Period pi for unoriented parallel/perpendicular, 2pi for a dimension.
                d = v[:, 2:4] - v[:, :2]
                a = np.arctan2(d[:, 1], d[:, 0])
                ga = _perp(d) / np.maximum(_dot(d, d), 1e-24)[:, None]
                if v.shape[1] == 8:
                    e = v[:, 6:8] - v[:, 4:6]
                    a = np.arctan2(e[:, 1], e[:, 0]) - a
                    gb = _perp(e) / np.maximum(_dot(e, e), 1e-24)[:, None]
                    g = np.hstack((ga, -ga, -gb, gb))
                else:
                    g = np.hstack((-ga, ga))
                err = a - p[:, 0]
                r = self.scale * (err - p[:, 1] * np.rint(err / p[:, 1]))
                g *= self.scale
            else:
                # Project a linear combination of points onto a unit line or
                # its normal. d(unit(d))/dd = (I - u u.T) / |d|.
                n, u = _length(v[:, 2:4] - v[:, :2])
                w = (v[:, 4:6] * p[:, 0:1] + v[:, 6:8] * p[:, 1:2]
                     + v[:, 8:10] * p[:, 2:3])
                axis = _perp(u) if op == "normal" else u
                r = _dot(w, axis) + _dot(v[:, 10:], p[:, 3:-1]) - p[:, -1]
                dw = -_perp(w) if op == "normal" else w
                gd = (dw - _dot(dw, u)[:, None] * u) / n[:, None]
                g = np.hstack((-gd, gd, axis * p[:, 0:1], axis * p[:, 1:2],
                               axis * p[:, 2:3], p[:, 3:-1]))
            residual[rows] = r
            data[pos] = g
        J = csr_matrix((data, self.indices.copy(), self.indptr.copy()), shape=self.shape)
        J.sum_duplicates()
        J.eliminate_zeros()
        return residual, J if full else J[:, self.free]


def _damped_solve(eq, base, x0, lb, ub, residual, jac, tol, budget):
    """Try a few interior LM steps with the same displacement prior as TRF.

    Return only a converged solution. A bound, a stalled model, or a poorly
    conditioned normal system leaves the original seed intact for TRF.
    """
    if budget < 2 or np.any(x0 <= lb) or np.any(x0 >= ub):
        return None, 0
    dense = len(x0) <= 96 and jac.shape[0] * len(x0) <= 262144
    if dense:
        from scipy.linalg import cho_factor, cho_solve
    else:
        from scipy.sparse.linalg import spsolve

    x = x0
    cost = residual @ residual
    damping = 1e-6
    goal = min(1e-9, tol * 1e-3)
    for step in range(min(12, budget - 1)):
        J = jac.toarray() if dense else jac
        normal = J.T @ J
        rhs = -(J.T @ residual + 1e-12 * (x - x0))
        if not np.isfinite(rhs).all() or not rhs.any():
            return None, step
        # Isotropic damping selects a minimum-norm step in free directions.
        diag = normal.diagonal()
        mu = max(1., float(diag.max())) * damping + 1e-12
        try:
            if dense:
                normal.flat[::len(x) + 1] += mu
                delta = cho_solve(cho_factor(normal, check_finite=False), rhs,
                                  check_finite=False)
            else:
                normal.setdiag(diag + mu)
                delta = spsolve(normal, rhs)
        except np.linalg.LinAlgError:
            return None, step
        trial = x + delta
        if not np.isfinite(trial).all() or np.any(trial <= lb) or np.any(trial >= ub):
            return None, step
        vals = base.copy()
        vals[eq.free] = trial
        r, candidate = eq.evaluate(vals)
        if np.max(np.abs(r)) <= goal:
            return (vals, r), step + 1
        offset = trial - x0
        next_cost = r @ r + 1e-12 * (offset @ offset)
        if next_cost < cost * (1. - 1e-10):
            x, residual, jac, cost = trial, r, candidate, next_cost
            damping = max(1e-12, damping * .1)
        elif next_cost >= cost * (1. + 1e-10) and damping < .01:
            damping *= 10.
        else:
            return None, step + 1
    return None, step + 1


class _SketchSystem:
    """Compiled variable + entity + constraint system ready for sparse solving."""

    def __init__(self, sketch: Mapping[str, Any]):
        self.vars: list[_VarSlot] = []
        self.points: dict[str, _PointRec] = {}
        self.lines: dict[str, _LineRec] = {}
        self.circles: dict[str, _CircleRec] = {}
        self.arcs: dict[str, _ArcRec] = {}
        self.entity_order: list[tuple[str, str]] = []
        self.raw_constraints: list[dict[str, Any]] = []
        self.terms: list[_ConstraintTerm] = []
        self.l_ref: float = 20.0

        self._parse(sketch)

    def _add_var(self, name: str, val: float, *, fixed: bool = False,
                 lb: float = -np.inf, ub: float = np.inf) -> int:
        v = float(val)
        if not math.isfinite(v):
            raise AttaError("bad_sketch", f"non-finite value for {name}: {val!r}",
                            path=f"sketch.{name}", fix="pass finite numeric coordinates in mm")
        idx = len(self.vars)
        self.vars.append(_VarSlot(name=name, value=v, fixed=bool(fixed), lb=lb, ub=ub))
        return idx

    def _ensure_point(self, ref: Any, fallback_id: str, path: str,
                      *, fixed: bool = False) -> str:
        if isinstance(ref, str):
            pid = ref.strip()
            if pid in self.points:
                return pid
            # Support dotted sub-references like "l0.p1", "a0.center", "c0.center"
            resolved = self._resolve_point_id(pid, path)
            return resolved
        if isinstance(ref, (list, tuple, np.ndarray)) and len(ref) == 2:
            pid = fallback_id
            if pid in self.points:
                k = 1
                while f"{fallback_id}_{k}" in self.points:
                    k += 1
                pid = f"{fallback_id}_{k}"
            xv = self._add_var(f"{pid}.x", float(ref[0]), fixed=fixed)
            yv = self._add_var(f"{pid}.y", float(ref[1]), fixed=fixed)
            self.points[pid] = _PointRec(pid, xv, yv)
            return pid
        raise AttaError("bad_sketch", f"invalid point reference {ref!r} at {path}",
                        path=path, fix="pass a point id string or [x, y] coordinates in mm")

    def _resolve_point_id(self, ref: Any, path: str) -> str:
        if isinstance(ref, (list, tuple, np.ndarray)) and len(ref) == 2:
            # Inline fixed reference point in a constraint
            pid = f"_ref_pt_{len(self.points)}"
            xv = self._add_var(f"{pid}.x", float(ref[0]), fixed=True)
            yv = self._add_var(f"{pid}.y", float(ref[1]), fixed=True)
            self.points[pid] = _PointRec(pid, xv, yv)
            return pid
        if not isinstance(ref, str) or not ref.strip():
            raise AttaError("bad_sketch", f"expected point id at {path}",
                            path=path, fix="pass a point id such as 'p0' or 'l0.p1'")
        key = ref.strip()
        if key in self.points:
            return key
        if "." in key:
            eid, sub = key.split(".", 1)
            sub_l = sub.strip().lower()
            if eid in self.lines:
                ln = self.lines[eid]
                if sub_l in ("p1", "start", "a", "0"):
                    return ln.p1
                if sub_l in ("p2", "end", "b", "1"):
                    return ln.p2
            if eid in self.circles:
                if sub_l in ("center", "c", "origin"):
                    return self.circles[eid].center
            if eid in self.arcs:
                ar = self.arcs[eid]
                if sub_l in ("center", "c", "origin"):
                    return ar.center
                if sub_l in ("p1", "start", "a", "0"):
                    return ar.p1
                if sub_l in ("p2", "end", "b", "1"):
                    return ar.p2
        if key in self.circles:
            return self.circles[key].center
        if key in self.arcs:
            return self.arcs[key].center
        raise AttaError("unknown_entity", f"unknown point reference {key!r} at {path}",
                        path=path,
                        fix="use an existing point id or '<line>.p1' / '<circle>.center'")

    def _get_vals_array(self) -> np.ndarray:
        return np.array([v.value for v in self.vars], dtype=np.float64)

    def _pt_xy(self, vals: np.ndarray, pid: str) -> tuple[float, float]:
        pr = self.points[pid]
        return float(vals[pr.x_var]), float(vals[pr.y_var])

    def _parse(self, sketch: Mapping[str, Any]) -> None:
        if not isinstance(sketch, Mapping):
            raise AttaError("bad_sketch", "sketch must be an object with 'entities' and 'constraints'",
                            path="sketch",
                            fix='pass {"entities": [...], "constraints": [...]}')
        raw_entities = sketch.get("entities")
        if not isinstance(raw_entities, (list, tuple)) or not raw_entities:
            raise AttaError("bad_sketch", "sketch.entities must be a non-empty list",
                            path="sketch.entities",
                            fix="add at least one point/line/circle/arc entity")

        # Pass 1: points first so lines/circles/arcs can reference them regardless of order
        non_points: list[tuple[int, Mapping[str, Any]]] = []
        seen_ids: set[str] = set()
        for idx, ent in enumerate(raw_entities):
            if not isinstance(ent, Mapping):
                raise AttaError("bad_sketch", f"entities[{idx}] must be an object",
                                path=f"sketch.entities[{idx}]",
                                fix='use {"id":"p0","type":"point","x":0,"y":0}')
            etype = str(ent.get("type") or ent.get("kind") or "").strip().lower()
            eid = str(ent.get("id") or f"{etype}_{idx}").strip()
            if etype not in ENTITY_TYPES:
                raise AttaError("bad_sketch", f"unknown entity type {etype!r}",
                                path=f"sketch.entities[{idx}].type",
                                fix="use one of: " + ", ".join(ENTITY_TYPES))
            if eid in seen_ids:
                raise AttaError("duplicate_entity", f"duplicate sketch entity id {eid!r}",
                                path=f"sketch.entities[{idx}].id",
                                fix="give each entity a unique id")
            seen_ids.add(eid)
            if etype == "point":
                fixed = bool(ent.get("fixed", False))
                at = ent.get("at") or ent.get("pos") or ent.get("xy")
                if at is not None and isinstance(at, (list, tuple, np.ndarray)) and len(at) == 2:
                    x0, y0 = float(at[0]), float(at[1])
                else:
                    x0 = float(ent.get("x", 0.0))
                    y0 = float(ent.get("y", 0.0))
                xv = self._add_var(f"{eid}.x", x0, fixed=fixed)
                yv = self._add_var(f"{eid}.y", y0, fixed=fixed)
                self.points[eid] = _PointRec(eid, xv, yv)
                self.entity_order.append(("point", eid))
            else:
                non_points.append((idx, ent))

        # Pass 2: lines, circles, arcs
        for idx, ent in non_points:
            etype = str(ent.get("type") or ent.get("kind") or "").strip().lower()
            eid = str(ent.get("id") or f"{etype}_{idx}").strip()
            constr = bool(ent.get("construction", False))
            tag = str(ent["tag"]) if ent.get("tag") is not None else None
            epath = f"sketch.entities[{idx}]"

            if etype == "line":
                p1 = self._ensure_point(ent.get("p1", ent.get("start")), f"{eid}.p1", f"{epath}.p1")
                p2 = self._ensure_point(ent.get("p2", ent.get("end")), f"{eid}.p2", f"{epath}.p2")
                self.lines[eid] = _LineRec(eid, p1, p2, construction=constr, tag=tag)
                self.entity_order.append(("line", eid))
            elif etype == "circle":
                c_id = self._ensure_point(ent.get("center", [0.0, 0.0]), f"{eid}.center", f"{epath}.center")
                r_raw = ent.get("radius", ent.get("r"))
                if r_raw is None:
                    raise AttaError("bad_sketch", f"circle {eid!r} requires 'radius'",
                                    path=f"{epath}.radius", fix="pass positive radius in mm")
                r0 = float(r_raw)
                if not math.isfinite(r0) or r0 <= 0.0:
                    raise AttaError("bad_sketch", f"circle {eid!r} radius must be > 0",
                                    path=f"{epath}.radius", fix="pass positive radius in mm")
                rv = self._add_var(f"{eid}.r", r0, fixed=bool(ent.get("fixed_radius", False)),
                                   lb=1e-4, ub=np.inf)
                self.circles[eid] = _CircleRec(eid, c_id, rv, construction=constr, tag=tag)
                self.entity_order.append(("circle", eid))
            elif etype == "arc":
                c_id = self._ensure_point(ent.get("center"), f"{eid}.center", f"{epath}.center")
                p1 = self._ensure_point(ent.get("p1", ent.get("start")), f"{eid}.p1", f"{epath}.p1")
                p2 = self._ensure_point(ent.get("p2", ent.get("end")), f"{eid}.p2", f"{epath}.p2")
                init_vals = self._get_vals_array()
                cx, cy = self._pt_xy(init_vals, c_id)
                x1, y1 = self._pt_xy(init_vals, p1)
                x2, y2 = self._pt_xy(init_vals, p2)
                r_raw = ent.get("radius", ent.get("r"))
                if r_raw is not None:
                    r0 = float(r_raw)
                else:
                    r1 = math.hypot(x1 - cx, y1 - cy)
                    r2 = math.hypot(x2 - cx, y2 - cy)
                    r0 = max(0.5 * (r1 + r2), 1.0)
                if not math.isfinite(r0) or r0 <= 0.0:
                    raise AttaError("bad_sketch", f"arc {eid!r} radius must be > 0",
                                    path=f"{epath}.radius", fix="pass positive radius in mm")
                rv = self._add_var(f"{eid}.r", r0, fixed=bool(ent.get("fixed_radius", False)),
                                   lb=1e-4, ub=np.inf)
                cw = bool(ent.get("cw", False))
                self.arcs[eid] = _ArcRec(eid, c_id, p1, p2, rv, cw=cw, construction=constr, tag=tag)
                self.entity_order.append(("arc", eid))

        # Characteristic length scale from initial geometry (for angle/unit-normal scaling)
        init_vals = self._get_vals_array()
        if self.points:
            pts_arr = np.array([self._pt_xy(init_vals, pid) for pid in self.points], dtype=np.float64)
            span = float(np.linalg.norm(pts_arr.max(axis=0) - pts_arr.min(axis=0)))
            self.l_ref = max(10.0, span)
        else:
            self.l_ref = 20.0

        # Fixes are substitutions. Keep their rows for the receipt and for
        # conflicting duplicate targets, but never overwrite a previous pin.
        self.pinned = set()
        raw_cons = sketch.get("constraints") or []
        if not isinstance(raw_cons, (list, tuple)):
            raise AttaError("bad_sketch", "sketch.constraints must be a list",
                            path="sketch.constraints", fix="pass a list of constraint dicts")
        for ci, con in enumerate(raw_cons):
            if not isinstance(con, Mapping):
                raise AttaError("bad_sketch", f"constraints[{ci}] must be an object",
                                path=f"sketch.constraints[{ci}]",
                                fix='use {"type":"length","entity":"l0","value":40}')
            self.raw_constraints.append(dict(con))
        for aid, arc in self.arcs.items():
            rows = [_radius_row(self.points[arc.center], self.points[pt], arc.r_var)
                    for pt in (arc.p1, arc.p2)]
            self.terms.append(_ConstraintTerm(f"_arc_radius:{aid}", "_arc_intrinsic", rows, -1))
        user_terms = {}
        # A driving dimension decides which member contains the other
        # when equal initial radii would make internal tangency ambiguous.
        self.radius_targets = {}
        for con in self.raw_constraints:
            raw = str(con.get("type") or con.get("op") or "").strip().lower()
            kind = _CONSTRAINT_ALIASES.get(raw, raw)
            if kind in ("radius", "diameter"):
                target = float(con.get("value", con.get("value_mm")))
                self.radius_targets[con.get("entity", con.get("a"))] = target / (2 if kind == "diameter" else 1)
        for fix_pass in (True, False):
            for ci, con in enumerate(self.raw_constraints):
                raw = str(con.get("type") or con.get("op") or "").strip().lower()
                kind = _CONSTRAINT_ALIASES.get(raw, raw)
                if (kind == "fix") != fix_pass:
                    continue
                cid = str(con.get("id") or f"c{ci}_{kind}")
                rows = self._constraint_rows(con, ci, kind)
                user_terms[ci] = _ConstraintTerm(cid, kind, rows, ci)
        self.terms.extend(user_terms[i] for i in range(len(user_terms)))
        self.equations = _SketchEquations(self.terms, self.vars, self.l_ref)

    def _line_pts(self, lid: str, path: str) -> tuple[_PointRec, _PointRec]:
        if lid not in self.lines:
            raise AttaError("unknown_entity", f"unknown line {lid!r} at {path}",
                            path=path, fix="use one of: " + ", ".join(sorted(self.lines)))
        ln = self.lines[lid]
        return self.points[ln.p1], self.points[ln.p2]

    def _circle_or_arc(self, eid: str, path: str) -> tuple[_PointRec, int, _ArcRec | None]:
        if eid in self.circles:
            c = self.circles[eid]
            return self.points[c.center], c.r_var, None
        if eid in self.arcs:
            a = self.arcs[eid]
            return self.points[a.center], a.r_var, a
        raise AttaError("unknown_entity", f"expected circle or arc id, got {eid!r} at {path}",
                        path=path,
                        fix="use one of: " + ", ".join(sorted(list(self.circles) + list(self.arcs))))

    def _constraint_rows(self, con, ci, kind):
        path = f"sketch.constraints[{ci}]"

        def point(ref):
            return self.points[self._resolve_point_id(ref, path)]

        def line(ref):
            return self._line_pts(str(ref), path)

        def circle(ref):
            return self._circle_or_arc(str(ref), path)

        def delta(a, b):
            return self.vars[b].value - self.vars[a].value

        def project(ab, c, d, e, weights, *, normal=True, target=0., radius=None):
            cols = (*_xy(ab[0]), *_xy(ab[1]), *_xy(c), *_xy(d), *_xy(e))
            return _Equation("normal" if normal else "dot", cols + (() if radius is None else (radius,)),
                             (*weights, target) if radius is None else (*weights, -target, 0.))

        def point_line(pt, ab, target, signed=True, radius=None):
            a, b = ab
            if not signed:
                # Freeze a side, including the deterministic +normal branch
                # when a line passes exactly through the centre.
                cross = (delta(a.x_var, b.x_var) * delta(a.y_var, pt.y_var)
                         - delta(a.y_var, b.y_var) * delta(a.x_var, pt.x_var))
                target = -abs(target) if cross < 0 else abs(target)
            return project(ab, pt, a, a, (1., -1., 0.), target=target, radius=radius)

        def midpoint(pt, a, b):
            return [_linear((i, j, k), (1., -.5, -.5)) for i, j, k in zip(_xy(pt), _xy(a), _xy(b))]

        a = con.get("a", con.get("p1"))
        b = con.get("b", con.get("p2"))
        entity = con.get("entity", con.get("line"))
        value = con.get("value", con.get("value_mm"))
        if kind == "fix":
            ref = con.get("entity", con.get("point", a))
            if isinstance(ref, str) and (ref in self.circles or ref in self.arcs) and (
                    "radius" in con or "r" in con):
                targets = [(circle(ref)[1], float(con.get("radius", con.get("r"))))]
            else:
                xy = _xy(point(ref))
                at = con.get("at", con.get("xy"))
                if at is not None:
                    targets = list(zip(xy, map(float, at), strict=True))
                else:
                    targets = [(v, float(con[axis])) for v, axis in zip(xy, "xy")
                               if con.get(axis) is not None]
                    if not targets:
                        targets = [(v, self.vars[v].value) for v in xy]
            for vi, val in targets:
                slot = self.vars[vi]
                if not math.isfinite(val) or val < slot.lb or val > slot.ub:
                    raise AttaError("bad_constraint", "invalid fix target", path=path,
                                    fix="use finite coordinates and a positive radius")
                if not slot.fixed:
                    self.pinned.add(vi)
                    slot.fixed, slot.value = True, val
            return [_linear((vi,), (1.,), val) for vi, val in targets]

        if kind in ("coincident", "concentric"):
            return [_linear((i, j), (-1., 1.)) for i, j in zip(_xy(point(a)), _xy(point(b)))]
        if kind in ("horizontal", "vertical", "distance_x", "distance_y"):
            pa, pb = line(entity) if isinstance(entity, str) and entity in self.lines else (point(a), point(b))
            k = 1 if kind in ("horizontal", "distance_y") else 0
            i, j = _xy(pa)[k], _xy(pb)[k]
            target = float(value or 0.) if kind.startswith("distance") else 0.
            if not con.get("signed", True):
                target = -abs(target) if delta(i, j) < 0 else abs(target)
            return [_linear((i, j), (-1., 1.), target)]
        if kind in ("length", "distance"):
            if kind == "length":
                pa, pb = line(entity or a)
            else:
                a = con.get("a", con.get("point", a))
                b = con.get("b", con.get("line", b))
                for ref, other in ((b, a), (a, b)):
                    if isinstance(ref, str) and ref in self.lines:
                        return [point_line(point(other), line(ref), float(value), con.get("signed", False))]
                pa, pb = point(a), point(b)
            if float(value) == 0:
                return [_linear((i, j), (-1., 1.)) for i, j in zip(_xy(pa), _xy(pb))]
            return [_Equation("length", (*_xy(pa), *_xy(pb)), (float(value),))]
        if kind in ("radius", "diameter"):
            _, rv, _ = circle(entity or a)
            return [_linear((rv,), (1.,), float(value) * (.5 if kind == "diameter" else 1.))]
        if kind in ("parallel", "perpendicular", "angle", "equal", "collinear"):
            if kind == "equal" and a not in self.lines:
                return [_linear((circle(a)[1], circle(b)[1]), (1., -1.))]
            ab = line(a or entity)
            pts = ab + (() if kind == "angle" and b is None else line(b))
            cols = tuple(i for pt in pts for i in _xy(pt))
            if kind == "collinear":
                return [point_line(pt, ab, 0.) for pt in pts[2:]]
            if kind == "equal":
                return [_Equation("equal", cols)]
            angle = (math.radians(float(con.get("value_deg", value or 0.))) if kind == "angle"
                     else math.pi / 2 if kind == "perpendicular" else 0.)
            return [_Equation("angle", cols, (angle, math.tau if kind == "angle" else math.pi))]
        if kind == "tangent":
            if (a in self.lines) != (b in self.lines):
                lid, cid = (a, b) if a in self.lines else (b, a)
                ab = line(lid)
                pc, rv, arc = circle(cid)
                if arc:
                    for pid in (arc.p1, arc.p2):
                        if pid in (self.lines[lid].p1, self.lines[lid].p2):
                            return [project(ab, self.points[pid], pc, pc, (1., -1., 0.), normal=False)]
                return [point_line(pc, ab, 1., False, rv)]
            ca, ra, _ = circle(a)
            cb, rb, _ = circle(b)
            mode = str(con.get("mode", "auto")).strip().lower()
            r1 = self.radius_targets.get(a, self.vars[ra].value)
            r2 = self.radius_targets.get(b, self.vars[rb].value)
            if mode == "auto":
                dist = math.hypot(delta(ca.x_var, cb.x_var), delta(ca.y_var, cb.y_var))
                mode = "internal" if abs(dist - abs(r1 - r2)) < abs(dist - r1 - r2) else "external"
            weights = (-1., -1.)
            if mode == "internal":
                weights = (-1., 1.) if r1 >= r2 else (1., -1.)
            return [_Equation("length", (*_xy(ca), *_xy(cb), ra, rb), (*weights, 0.))]
        if kind in ("point_on_line", "point_on_circle", "midpoint"):
            pt = point(con.get("point", a))
            if kind == "point_on_circle":
                pc, rv, _ = circle(con.get("circle", entity or b))
                return [_radius_row(pc, pt, rv)]
            ab = line(con.get("line", b))
            return [point_line(pt, ab, 0.)] if kind == "point_on_line" else midpoint(pt, *ab)
        if kind == "symmetric":
            pa, pb = point(a), point(b)
            axis = con.get("axis", con.get("line"))
            if isinstance(axis, str) and axis in self.lines:
                ab = line(axis)
                return [project(ab, pa, pb, ab[0], (.5, .5, -1.)),
                        project(ab, pb, pa, pa, (1., -1., 0.), normal=False)]
            if isinstance(axis, str) and axis.strip().lower() in ("x", "y"):
                k = 1 if axis.strip().lower() == "x" else 0
                return [_linear((_xy(pa)[k], _xy(pb)[k]), (1., 1.)),
                        _linear((_xy(pa)[1-k], _xy(pb)[1-k]), (-1., 1.))]
            return midpoint(point(con.get("center", axis)), pa, pb)
        raise AttaError("bad_constraint", f"unknown sketch constraint type {kind!r}",
                        path=f"{path}.type", fix="use one of: " + ", ".join(CONSTRAINT_TYPES))

    # -------------------------------------------------------------- solver core

    def _free_spec(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int], list[str]]:
        x0, lb, ub, var_indices, names = [], [], [], [], []
        for vi, slot in enumerate(self.vars):
            if not slot.fixed:
                x0.append(slot.value)
                lb.append(slot.lb)
                ub.append(slot.ub)
                var_indices.append(vi)
                names.append(slot.name)
        return (
            np.asarray(x0, dtype=np.float64),
            np.asarray(lb, dtype=np.float64),
            np.asarray(ub, dtype=np.float64),
            var_indices,
            names,
        )

    def _solve_subset(self, active_terms, *, tol_mm=1e-4, max_nfev=400, multistart=True):
        eq = self.equations if active_terms is self.terms else _SketchEquations(
            active_terms, self.vars, self.l_ref)
        base = self._get_vals_array()
        x0, lb, ub, _, _ = self._free_spec()
        best_vals = base
        best_r, jac = eq.evaluate(base)
        best_max = float(np.max(np.abs(best_r), initial=0.))
        if not len(x0) or best_max <= tol_mm * 1e-3:
            return base, best_r, int(bool(len(best_r)))

        fast, extra = _damped_solve(eq, base, x0, lb, ub, best_r, jac, tol_mm, max_nfev)
        if fast is not None:
            return fast[0], fast[1], 1 + extra

        from scipy.optimize import least_squares
        from scipy.sparse import eye, vstack

        prior = 1e-6 * eye(len(x0), format="csr")
        last = None

        def evaluate(x):
            nonlocal last
            if last is None or not np.array_equal(last[0], x):
                vals = base.copy()
                vals[eq.free] = x
                r, J = eq.evaluate(vals)
                matrix = vstack((J, prior), format="csr")
                # SciPy's two-dimensional LSMR trust region requires n >= 2.
                last = (x.copy(), np.r_[r, 1e-6 * (x - x0)],
                        matrix if len(x) > 1 else matrix.toarray())
            return last

        total_nfev = 1 + extra
        rng = np.random.default_rng(13107)
        for trial in range(4 if multistart else 1):
            start = x0 if trial == 0 else x0 + rng.normal(0., max(.25, .03 * self.l_ref), len(x0))
            result = least_squares(lambda x: evaluate(x)[1], np.clip(start, lb, ub),
                                   jac=lambda x: evaluate(x)[2], bounds=(lb, ub), method="trf",
                                   tr_options={"atol": 1e-13, "btol": 1e-13} if len(x0) > 1 else {},
                                   ftol=1e-12, xtol=1e-12, gtol=1e-12,
                                   max_nfev=max_nfev - extra if trial == 0 else max_nfev)
            total_nfev += int(result.nfev)
            current = float(np.max(abs(result.fun[:len(best_r)])))
            if current < best_max:
                best_max = current
                best_vals = base.copy()
                best_vals[eq.free] = result.x
                best_r = result.fun[:len(best_r)]
            if best_max <= tol_mm:
                break
        return best_vals, best_r, total_nfev

    def _svd_diagnostics(self, solved_vals, active_terms):
        eq = self.equations if active_terms is self.terms else _SketchEquations(
            active_terms, self.vars, self.l_ref)
        _, J = eq.evaluate(solved_vals)
        names = [self.vars[i].name for i in eq.free]
        n_free = len(names)
        # Each independent fix removed one unknown and one equation.
        n_eq = J.shape[0] - len(self.pinned)
        rank, _, null, _ = rank_svd(J)
        modes = []
        for k, vec in enumerate(null[:8]):
            order = np.argsort(-np.abs(vec))
            comps = [{"var": names[idx], "weight": round(float(vec[idx]), 3)}
                     for idx in order[:3] if abs(float(vec[idx])) >= 0.08]
            if comps:
                modes.append({"index": k, "components": comps})
        return {"n_free_vars": n_free, "n_equations": n_eq, "rank": rank,
                "dof": n_free - rank, "redundant": n_eq - rank, "modes": modes}

    def _conflicts(self, vals, tol):
        # Restore only user-pinned columns for attribution so a fix can be
        # implicated along with a conflicting dimension. Entity constants stay fixed.
        r, J = self.equations.evaluate(vals, full=True)
        cols = [i for i, v in enumerate(self.vars) if not v.fixed or i in self.pinned]
        _, _, _, left = rank_svd(J[:, cols], left=True)
        ends = np.cumsum([0] + [t.nrows for t in self.terms])
        groups = ((i, ends[i], ends[i+1]) for i, t in enumerate(self.terms) if t.user_index >= 0)
        minimal = minimal_conflict(left, r, groups, tol)
        out = []
        for i, error in conflict_scores(left, r, zip(ends, ends[1:]), tol):
            term = self.terms[i]
            if term.user_index >= 0:
                out.append({"constraint_id": term.id, "type": term.ctype,
                            "residual_without_mm": round(error, 6), "resolves_conflict": error <= tol,
                            "in_minimal_conflict": i in minimal,
                            "method": "linearized_left_nullspace"})
        return sorted(out, key=lambda row: row["residual_without_mm"])


# ------------------------------------------------------------------ loop extraction & ASCII

def _signed_area(poly: np.ndarray) -> float:
    if len(poly) < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _point_in_polygon(pt: tuple[float, float], poly: np.ndarray) -> bool:
    px, py = float(pt[0]), float(pt[1])
    x1 = poly[:, 0]
    y1 = poly[:, 1]
    x2 = np.roll(x1, -1)
    y2 = np.roll(y1, -1)
    cond = (y1 > py) != (y2 > py)
    if not cond.any():
        return False
    denom = np.where(np.abs(y2 - y1) > 1e-15, y2 - y1, 1e-15)
    x_int = (x2 - x1) * (py - y1) / denom + x1
    return bool(np.count_nonzero(cond & (px < x_int)) % 2 == 1)


def _sample_arc_points(
    cx: float, cy: float, r: float,
    x1: float, y1: float, x2: float, y2: float,
    cw: bool, samples: int,
) -> np.ndarray:
    a1 = math.atan2(y1 - cy, x1 - cx)
    a2 = math.atan2(y2 - cy, x2 - cx)
    if cw:
        sweep = -((a1 - a2) % (2.0 * math.pi))
        if abs(sweep) < 1e-9:
            sweep = -2.0 * math.pi
    else:
        sweep = (a2 - a1) % (2.0 * math.pi)
        if sweep < 1e-9:
            sweep = 2.0 * math.pi
    n = max(4, int(round(samples * abs(sweep) / (0.5 * math.pi))))
    n = min(max(n, 4), 128)
    ts = np.linspace(0.0, 1.0, n, endpoint=False)
    angs = a1 + ts * sweep
    return np.column_stack([cx + r * np.cos(angs), cy + r * np.sin(angs)])


def _snap_endpoints(edges, tolerance=1e-3):
    """Cluster by Euclidean proximity in mm, including transitive neighbours."""
    from scipy.spatial import cKDTree

    if not edges:
        return []
    points = np.array([e[key] for e in edges for key in ("p1", "p2")])
    parent = list(range(len(points)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in cKDTree(points).query_pairs(tolerance):
        a, b = root(a), root(b)
        parent[max(a, b)] = min(a, b)
    ids = [root(i) for i in range(len(points))]
    # Use the same coordinates on both incident edges, including segment ends.
    sums = np.zeros_like(points)
    np.add.at(sums, ids, points)
    counts = np.bincount(ids)
    snapped = []
    for i, edge in enumerate(edges):
        a, b = ids[2*i:2*i+2]
        if a == b and edge["kind"] == "line":
            continue
        edge.update(k1=a, k2=b, p1=tuple(sums[a] / counts[a]), p2=tuple(sums[b] / counts[b]))
        snapped.append(edge)
    return snapped


def _face_walks(edges, open_ids):
    """Walk the face on the left of each directed edge in the planar embedding."""
    pairs = [(e["k1"], e["k2"]) for e in edges]
    bridges = {}
    for _, ids in edge_blocks(pairs):
        if len(ids) == 1:
            a, b = pairs[ids[0]]
            if a != b:
                for v in (a, b):
                    bridges.setdefault(v, []).append(ids[0])
                continue
        outgoing = {}
        for i in ids:
            e = edges[i]
            for rev in (False, True):
                src, dst = (e["p2"], e["p1"]) if rev else (e["p1"], e["p2"])
                v = pairs[i][int(rev)]
                if e["kind"] == "arc":
                    sign = -1 if e["cw"] != rev else 1
                    cx, cy = e["center"]
                    dx, dy = sign * (cy - src[1]), sign * (src[0] - cx)
                    curvature = sign / e["radius"]
                else:
                    dx, dy = dst[0] - src[0], dst[1] - src[1]
                    curvature = 0.
                outgoing.setdefault(v, []).append((math.atan2(dy, dx) % math.tau, curvature, i, rev))
        successor = {}
        for fan in outgoing.values():
            fan.sort()
            for j, (_, _, i, rev) in enumerate(fan):
                # Immediate clockwise predecessor of the arriving twin is
                # the smallest turn enclosing a face in CCW order.
                successor[i, not rev] = fan[j - 1][2:]
        while successor:
            start = next(iter(successor))
            chain = []
            edge = start
            while True:
                chain.append(edge)
                edge = successor.pop(edge)
                if edge == start:
                    break
            yield chain

    # Bridges form a forest. Trace it from endpoints without consuming any
    # directed edge of a closed face, even when a bridge joins two cycles.
    visited = set()
    for start, incident in bridges.items():
        if len(incident) != 1:
            continue
        stack = [start]
        while stack:
            v = stack.pop()
            for i in bridges[v]:
                if i not in visited:
                    visited.add(i)
                    open_ids.append(edges[i]["id"])
                    a, b = pairs[i]
                    stack.append(b if a == v else a)


def _reverse_loop(loop):
    # Keep the analytic start point. A bare [::-1] would start partway
    # through the last sampled arc.
    loop["points"] = np.roll(loop["points"][::-1], 1, axis=0)
    loop["entity_ids"].reverse()
    segs = loop["segments"]
    if loop["kind"] == "circle":
        segs[0]["cw"] = True
        return
    segs[1:] = reversed(segs[1:])
    for seg in segs[1:]:
        seg["start"], seg["end"] = seg["end"], seg["start"]
        seg["to"] = seg["end"]
        if seg["op"] == "arc":
            seg["cw"] = not seg["cw"]


def _extract_loops_and_segments(
    sys_obj: _SketchSystem, vals: np.ndarray, *, samples_per_arc: int = 16
) -> dict[str, Any]:
    """Chain non-construction lines/arcs + circles into closed loops & analytic segments."""
    raw_loops: list[dict[str, Any]] = []

    # 1. Standalone non-construction circles
    for cid, cir in sys_obj.circles.items():
        if cir.construction:
            continue
        cx, cy = sys_obj._pt_xy(vals, cir.center)
        r = float(vals[cir.r_var])
        n = max(24, int(samples_per_arc) * 2)
        angs = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
        pts = np.column_stack([cx + r * np.cos(angs), cy + r * np.sin(angs)])
        seg = {"op": "circle", "center": [round(cx, 6), round(cy, 6)], "radius": round(r, 6)}
        if cir.tag:
            seg["tag"] = cir.tag
        raw_loops.append({
            "kind": "circle",
            "entity_ids": [cid],
            "points": pts,
            "segments": [seg],
            "area_mm2": abs(_signed_area(pts)),
        })

    # 2. Build edge list from non-construction lines and arcs
    edges: list[dict[str, Any]] = []
    for lid, ln in sys_obj.lines.items():
        if ln.construction:
            continue
        x1, y1 = sys_obj._pt_xy(vals, ln.p1)
        x2, y2 = sys_obj._pt_xy(vals, ln.p2)
        edges.append({
            "kind": "line", "id": lid,
            "p1": (x1, y1), "p2": (x2, y2), "tag": ln.tag,
        })
    for aid, ar in sys_obj.arcs.items():
        if ar.construction:
            continue
        cx, cy = sys_obj._pt_xy(vals, ar.center)
        x1, y1 = sys_obj._pt_xy(vals, ar.p1)
        x2, y2 = sys_obj._pt_xy(vals, ar.p2)
        r = float(vals[ar.r_var])
        edges.append({
            "kind": "arc", "id": aid,
            "p1": (x1, y1), "p2": (x2, y2), "center": (cx, cy),
            "radius": r, "cw": ar.cw, "tag": ar.tag,
        })

    edges = _snap_endpoints(edges)
    open_edge_ids: list[str] = []
    for chain in _face_walks(edges, open_edge_ids):
        pts_chunks: list[np.ndarray] = []
        segs: list[dict[str, Any]] = []
        first_ed = edges[chain[0][0]]
        first_pt = first_ed["p2"] if chain[0][1] else first_ed["p1"]
        segs.append({"op": "start", "at": [round(first_pt[0], 6), round(first_pt[1], 6)]})
        ent_ids = []

        for ei, rev in chain:
            ed = edges[ei]
            ent_ids.append(ed["id"])
            p_from = ed["p2"] if rev else ed["p1"]
            p_to = ed["p1"] if rev else ed["p2"]
            if ed["kind"] == "line":
                pts_chunks.append(np.array([[p_from[0], p_from[1]]], dtype=np.float64))
                seg = {"op": "line", "to": [round(p_to[0], 6), round(p_to[1], 6)]}
                if ed["tag"]:
                    seg["tag"] = ed["tag"]
                segs.append(seg)
            else:
                cw_eff = (not ed["cw"]) if rev else ed["cw"]
                cx, cy = ed["center"]
                arc_pts = _sample_arc_points(
                    cx, cy, ed["radius"], p_from[0], p_from[1], p_to[0], p_to[1],
                    cw_eff, samples_per_arc,
                )
                arc_pts[0] = p_from
                pts_chunks.append(arc_pts)
                seg = {
                    "op": "arc",
                    "to": [round(p_to[0], 6), round(p_to[1], 6)],
                    "center": [round(cx, 6), round(cy, 6)],
                    "cw": bool(cw_eff),
                }
                if ed["tag"]:
                    seg["tag"] = ed["tag"]
                segs.append(seg)

            seg["start"] = [round(float(x), 6) for x in p_from]
            seg["end"] = seg["to"]

        poly = np.vstack(pts_chunks)
        if len(poly) >= 3:
            area = _signed_area(poly)  # bounded faces only, discard the exterior
            if area > 1e-6:
                raw_loops.append({
                    "kind": "chain",
                    "entity_ids": ent_ids,
                    "points": poly,
                    "segments": segs,
                    "area_mm2": area,
                })

    # Classify outer loops vs inner holes by containment nesting parity
    raw_loops.sort(key=lambda r: r["area_mm2"], reverse=True)
    outer_loops: list[dict[str, Any]] = []
    hole_loops: list[dict[str, Any]] = []

    for i, lp in enumerate(raw_loops):
        pts = lp["points"]
        # A vertex on a shared wall is ambiguous. Probe just inside a CCW
        # face and exclude any larger face that cannot enclose its bounds.
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        dx, dy = pts[1] - pts[0]
        rep_pt = (pts[0] + pts[1]) * .5 + np.array([-dy, dx]) * 1e-8
        depth = sum(1 for other in raw_loops[:i]
                    if np.all(other["points"].min(axis=0) <= lo)
                    and np.all(other["points"].max(axis=0) >= hi)
                    and _point_in_polygon(rep_pt, other["points"]))
        hole = bool(depth % 2)
        if (_signed_area(pts) > 0.) == hole:
            _reverse_loop(lp)
        lp["role"] = "hole" if hole else "outer"
        (hole_loops if hole else outer_loops).append(lp)

    net_area = sum(l["area_mm2"] for l in outer_loops) - sum(l["area_mm2"] for l in hole_loops)
    return {
        "outer_loops": outer_loops,
        "hole_loops": hole_loops,
        "open_entities": open_edge_ids,
        "net_area_mm2": round(max(0.0, net_area), 4),
    }


def _render_sketch_ascii(outer_loops: list[dict], hole_loops: list[dict],
                         width: int = 36, height: int = 18) -> list[str]:
    """Render a compact 2D ASCII preview of solved closed loops."""
    if not outer_loops:
        return []
    all_pts = np.vstack([l["points"] for l in outer_loops])
    lo = all_pts.min(axis=0)
    hi = all_pts.max(axis=0)
    span = np.maximum(hi - lo, 1e-6)
    pad = span * 0.08
    xs = np.linspace(lo[0] - pad[0], hi[0] + pad[0], width)
    ys = np.linspace(hi[1] + pad[1], lo[1] - pad[1], height)

    rows = []
    for y in ys:
        chars = []
        for x in xs:
            inside_outer = any(_point_in_polygon((x, y), l["points"]) for l in outer_loops)
            inside_hole = inside_outer and any(_point_in_polygon((x, y), h["points"]) for h in hole_loops)
            chars.append("o" if inside_hole else ("#" if inside_outer else "."))
        rows.append("".join(chars))
    return rows


# ------------------------------------------------------------------ public API

def solve_sketch(
    sketch: Mapping[str, Any],
    *,
    tol_mm: float = 1e-3,
    max_nfev: int = 400,
    samples_per_arc: int = 16,
    include_ascii: bool = False,
) -> dict[str, Any]:
    """Solve a declarative 2D geometric constraint sketch in pure NumPy/SciPy.

    Returns a complete JSON-able receipt with solved entity coordinates,
    per-constraint residuals, SVD DOF / redundancy / free-mode diagnostics,
    left-nullspace conflict attribution (when conflicting), extracted closed
    outer/hole loops, and analytic ``segments`` ready for ``extrude``/``revolve``.
    """
    t0 = time.perf_counter()
    sys_obj = _SketchSystem(sketch)
    solved_vals, res_vec, nfev = sys_obj._solve_subset(
        sys_obj.terms, tol_mm=tol_mm, max_nfev=max_nfev, multistart=True,
    )

    # Per-constraint residual breakdown
    con_rows = []
    max_res = 0.0
    row = 0
    for term in sys_obj.terms:
        sub = res_vec[row:row + term.nrows]
        row += term.nrows
        r_max = float(np.max(np.abs(sub))) if len(sub) else 0.0
        max_res = max(max_res, r_max)
        if term.user_index >= 0:
            con_rows.append({
                "id": term.id,
                "type": term.ctype,
                "residual_mm": round(r_max, 6),
                "ok": bool(r_max <= tol_mm),
            })

    converged = bool(max_res <= tol_mm)
    dof_info = sys_obj._svd_diagnostics(solved_vals, sys_obj.terms)

    conflict_analysis = [] if converged else sys_obj._conflicts(solved_vals, tol_mm)

    if not converged:
        status = "conflicting"
    elif dof_info["dof"] == 0 and dof_info["redundant"] == 0:
        status = "fully_constrained"
    elif dof_info["dof"] == 0 and dof_info["redundant"] > 0:
        status = "over_constrained_consistent"
    else:
        status = "under_constrained"

    # Extract solved entities in mm
    solved_points = {
        pid: [round(float(solved_vals[pr.x_var]), 6), round(float(solved_vals[pr.y_var]), 6)]
        for pid, pr in sys_obj.points.items()
        if not pid.startswith("_ref_pt_")
    }
    solved_lines = {}
    for lid, ln in sys_obj.lines.items():
        p1 = sys_obj._pt_xy(solved_vals, ln.p1)
        p2 = sys_obj._pt_xy(solved_vals, ln.p2)
        solved_lines[lid] = {
            "p1": [round(p1[0], 6), round(p1[1], 6)],
            "p2": [round(p2[0], 6), round(p2[1], 6)],
            "length_mm": round(math.hypot(p2[0] - p1[0], p2[1] - p1[1]), 6),
            "construction": ln.construction,
        }
    solved_circles = {}
    for cid, cir in sys_obj.circles.items():
        cx, cy = sys_obj._pt_xy(solved_vals, cir.center)
        solved_circles[cid] = {
            "center": [round(cx, 6), round(cy, 6)],
            "radius_mm": round(float(solved_vals[cir.r_var]), 6),
            "construction": cir.construction,
        }
    solved_arcs = {}
    for aid, ar in sys_obj.arcs.items():
        cx, cy = sys_obj._pt_xy(solved_vals, ar.center)
        p1 = sys_obj._pt_xy(solved_vals, ar.p1)
        p2 = sys_obj._pt_xy(solved_vals, ar.p2)
        solved_arcs[aid] = {
            "center": [round(cx, 6), round(cy, 6)],
            "p1": [round(p1[0], 6), round(p1[1], 6)],
            "p2": [round(p2[0], 6), round(p2[1], 6)],
            "radius_mm": round(float(solved_vals[ar.r_var]), 6),
            "cw": ar.cw,
            "construction": ar.construction,
        }

    # Chain closed loops & classify outer vs holes
    extracted = _extract_loops_and_segments(sys_obj, solved_vals, samples_per_arc=samples_per_arc)
    outer_loops = extracted["outer_loops"]
    hole_loops = extracted["hole_loops"]

    bbox_mm = None
    if solved_points:
        arr = np.array(list(solved_points.values()), dtype=np.float64)
        lo, hi = arr.min(axis=0), arr.max(axis=0)
        bbox_mm = {
            "min": [round(float(lo[0]), 4), round(float(lo[1]), 4)],
            "max": [round(float(hi[0]), 4), round(float(hi[1]), 4)],
            "size": [round(float(hi[0] - lo[0]), 4), round(float(hi[1] - lo[1]), 4)],
        }

    out: dict[str, Any] = {
        "schema": SCHEMA,
        "ok": converged,
        "status": status,
        "converged": converged,
        "max_residual_mm": round(max_res, 6),
        "nfev": int(nfev),
        "dof": dof_info,
        "constraints": con_rows,
        "conflict_analysis": conflict_analysis,
        "points": solved_points,
        "lines": solved_lines,
        "circles": solved_circles,
        "arcs": solved_arcs,
        "bbox_mm": bbox_mm,
        "net_area_mm2": extracted["net_area_mm2"],
        "n_outer_loops": len(outer_loops),
        "n_holes": len(hole_loops),
        "open_entities": extracted["open_entities"],
        "outer_loop_xy": (outer_loops[0]["points"].tolist() if outer_loops else None),
        "outer_loops_xy": [l["points"].tolist() for l in outer_loops],
        "holes_xy": [h["points"].tolist() for h in hole_loops],
        "segments": (outer_loops[0]["segments"] if outer_loops else None),
        "outer_segments": [l["segments"] for l in outer_loops],
        "hole_segments": [h["segments"] for h in hole_loops],
        "ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    if include_ascii and outer_loops:
        out["ascii"] = _render_sketch_ascii(outer_loops, hole_loops)
    return out


def eval_sketch_profile(
    sketch: Mapping[str, Any],
    *,
    tol_mm: float = 1e-2,
    samples_per_arc: int = 16,
    allow_under_constrained: bool = True,
    path: str = "sketch",
) -> tuple[np.ndarray, list[np.ndarray], dict[str, Any]]:
    """Solve ``sketch`` and return ``(outer_loop_mm, holes_mm, solved_report)``.

    Raises :class:`AttaError` if constraints conflict or any profile chain remains open.
    """
    report = solve_sketch(sketch, tol_mm=tol_mm, samples_per_arc=samples_per_arc)
    if not report["converged"]:
        bad = [c["id"] for c in report["constraints"] if not c["ok"]][:4]
        culprits = [c["constraint_id"] for c in report["conflict_analysis"] if c.get("resolves_conflict")][:3]
        fix = (
            f"conflicting constraints (try relaxing: {', '.join(culprits)})"
            if culprits else
            f"constraints did not converge (worst: {', '.join(bad)}); check for contradictory dimensions"
        )
        raise AttaError(
            "sketch_conflict",
            f"2D sketch constraints conflicted (max_residual={report['max_residual_mm']} mm)",
            path=path,
            fix=fix,
            details={"conflict_analysis": report["conflict_analysis"],
                     "constraints": report["constraints"]},
        )
    if not allow_under_constrained and report["dof"]["dof"] > 0:
        raise AttaError(
            "sketch_under_constrained",
            f"2D sketch has {report['dof']['dof']} remaining DOF",
            path=path,
            fix="add constraints to lock remaining free degrees of freedom",
            details={"dof": report["dof"]},
        )
    if not report["outer_loops_xy"] or report["open_entities"]:
        raise AttaError(
            "sketch_open",
            "2D sketch contains open geometry or has no closed non-construction loop",
            path=path,
            fix="ensure non-construction lines/arcs form a closed loop (or include a non-construction circle)",
            details={"open_entities": report["open_entities"]},
        )
    outer = np.asarray(report["outer_loops_xy"][0], dtype=np.float64)
    holes = [np.asarray(h, dtype=np.float64) for h in report["holes_xy"]]
    return outer, holes, report


__all__ = [
    "SCHEMA",
    "ENTITY_TYPES",
    "CONSTRAINT_TYPES",
    "solve_sketch",
    "eval_sketch_profile",
]
