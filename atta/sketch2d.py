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

Supported constraints (20 industrial 2D types)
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
    free_idx: int = -1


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
class _ConstraintTerm:
    id: str
    ctype: str
    nrows: int
    touched_vars: tuple[int, ...]
    eval_fn: Any
    user_index: int  # -1 for intrinsic arc radius constraints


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

        # Intrinsic arc endpoint-on-circle constraints: |p1 - c| = r and |p2 - c| = r
        for aid, arc in self.arcs.items():
            pc = self.points[arc.center]
            p1 = self.points[arc.p1]
            p2 = self.points[arc.p2]
            rv = arc.r_var
            t_vars = tuple(sorted({pc.x_var, pc.y_var, p1.x_var, p1.y_var, p2.x_var, p2.y_var, rv}))

            def _arc_res(vals: np.ndarray, pc=pc, p1=p1, p2=p2, rv=rv) -> np.ndarray:
                cx, cy = vals[pc.x_var], vals[pc.y_var]
                r = vals[rv]
                d1 = math.hypot(vals[p1.x_var] - cx, vals[p1.y_var] - cy)
                d2 = math.hypot(vals[p2.x_var] - cx, vals[p2.y_var] - cy)
                return np.array([d1 - r, d2 - r], dtype=np.float64)

            self.terms.append(_ConstraintTerm(
                id=f"_arc_radius:{aid}",
                ctype="_arc_intrinsic",
                nrows=2,
                touched_vars=t_vars,
                eval_fn=_arc_res,
                user_index=-1,
            ))

        # Parse user constraints
        raw_cons = sketch.get("constraints") or []
        if not isinstance(raw_cons, (list, tuple)):
            raise AttaError("bad_sketch", "sketch.constraints must be a list",
                            path="sketch.constraints", fix="pass a list of constraint dicts")

        for ci, con in enumerate(raw_cons):
            if not isinstance(con, Mapping):
                raise AttaError("bad_sketch", f"constraints[{ci}] must be an object",
                                path=f"sketch.constraints[{ci}]",
                                fix='use {"type":"length","entity":"l0","value":40}')
            raw_dict = dict(con)
            self.raw_constraints.append(raw_dict)
            term = self._build_constraint_term(raw_dict, ci, init_vals)
            if term is not None:
                self.terms.append(term)

        # Assign free variable indices
        fidx = 0
        for slot in self.vars:
            if not slot.fixed:
                slot.free_idx = fidx
                fidx += 1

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

    def _build_constraint_term(
        self, con: dict[str, Any], ci: int, init_vals: np.ndarray
    ) -> _ConstraintTerm | None:
        cpath = f"sketch.constraints[{ci}]"
        raw_t = str(con.get("type") or con.get("op") or "").strip().lower()
        ctype = _CONSTRAINT_ALIASES.get(raw_t, raw_t)
        cid = str(con.get("id") or f"c{ci}_{ctype}")
        if ctype not in CONSTRAINT_TYPES:
            raise AttaError("bad_constraint", f"unknown sketch constraint type {raw_t!r}",
                            path=f"{cpath}.type",
                            fix="use one of: " + ", ".join(CONSTRAINT_TYPES))
        L = self.l_ref

        if ctype == "fix":
            target = con.get("entity", con.get("point", con.get("a")))
            if isinstance(target, str) and (target in self.circles or target in self.arcs) and ("radius" in con or "r" in con):
                pc, rv, _ = self._circle_or_arc(target, f"{cpath}.entity")
                r_val = float(con.get("radius", con.get("r")))
                touched = (rv,)
                return _ConstraintTerm(cid, ctype, 1, touched,
                                       lambda vals, rv=rv, r_val=r_val: np.array([vals[rv] - r_val]), ci)
            pid = self._resolve_point_id(target, f"{cpath}.entity")
            pr = self.points[pid]
            has_x = "x" in con and con["x"] is not None
            has_y = "y" in con and con["y"] is not None
            at = con.get("at") or con.get("xy")
            if at is not None and isinstance(at, (list, tuple, np.ndarray)) and len(at) == 2:
                tx, ty = float(at[0]), float(at[1])
                return _ConstraintTerm(
                    cid, ctype, 2, (pr.x_var, pr.y_var),
                    lambda vals, pr=pr, tx=tx, ty=ty: np.array([vals[pr.x_var] - tx, vals[pr.y_var] - ty]), ci,
                )
            if has_x and not has_y:
                tx = float(con["x"])
                return _ConstraintTerm(cid, ctype, 1, (pr.x_var,),
                                       lambda vals, pr=pr, tx=tx: np.array([vals[pr.x_var] - tx]), ci)
            if has_y and not has_x:
                ty = float(con["y"])
                return _ConstraintTerm(cid, ctype, 1, (pr.y_var,),
                                       lambda vals, pr=pr, ty=ty: np.array([vals[pr.y_var] - ty]), ci)
            tx = float(con["x"]) if has_x else float(init_vals[pr.x_var])
            ty = float(con["y"]) if has_y else float(init_vals[pr.y_var])
            return _ConstraintTerm(
                cid, ctype, 2, (pr.x_var, pr.y_var),
                lambda vals, pr=pr, tx=tx, ty=ty: np.array([vals[pr.x_var] - tx, vals[pr.y_var] - ty]), ci,
            )

        if ctype == "coincident":
            pa = self.points[self._resolve_point_id(con.get("a", con.get("p1")), f"{cpath}.a")]
            pb = self.points[self._resolve_point_id(con.get("b", con.get("p2")), f"{cpath}.b")]
            tv = tuple(sorted({pa.x_var, pa.y_var, pb.x_var, pb.y_var}))
            return _ConstraintTerm(
                cid, ctype, 2, tv,
                lambda vals, pa=pa, pb=pb: np.array([vals[pb.x_var] - vals[pa.x_var],
                                                     vals[pb.y_var] - vals[pa.y_var]]), ci,
            )

        if ctype in ("horizontal", "vertical"):
            ent = con.get("entity", con.get("line"))
            if isinstance(ent, str) and ent in self.lines:
                pa, pb = self._line_pts(ent, f"{cpath}.entity")
            else:
                pa = self.points[self._resolve_point_id(con.get("a", con.get("p1")), f"{cpath}.a")]
                pb = self.points[self._resolve_point_id(con.get("b", con.get("p2")), f"{cpath}.b")]
            if ctype == "horizontal":
                tv = tuple(sorted({pa.y_var, pb.y_var}))
                return _ConstraintTerm(cid, ctype, 1, tv,
                                       lambda vals, pa=pa, pb=pb: np.array([vals[pb.y_var] - vals[pa.y_var]]), ci)
            tv = tuple(sorted({pa.x_var, pb.x_var}))
            return _ConstraintTerm(cid, ctype, 1, tv,
                                   lambda vals, pa=pa, pb=pb: np.array([vals[pb.x_var] - vals[pa.x_var]]), ci)

        if ctype in ("distance_x", "distance_y"):
            ent = con.get("entity", con.get("line"))
            if isinstance(ent, str) and ent in self.lines:
                pa, pb = self._line_pts(ent, f"{cpath}.entity")
            else:
                pa = self.points[self._resolve_point_id(con.get("a", con.get("p1")), f"{cpath}.a")]
                pb = self.points[self._resolve_point_id(con.get("b", con.get("p2")), f"{cpath}.b")]
            val = float(con.get("value", con.get("value_mm", 0.0)))
            signed = bool(con.get("signed", True))
            if ctype == "distance_x":
                tv = tuple(sorted({pa.x_var, pb.x_var}))
                if signed:
                    return _ConstraintTerm(cid, ctype, 1, tv,
                                           lambda vals, pa=pa, pb=pb, val=val: np.array([(vals[pb.x_var] - vals[pa.x_var]) - val]), ci)
                return _ConstraintTerm(cid, ctype, 1, tv,
                                       lambda vals, pa=pa, pb=pb, val=val: np.array([abs(vals[pb.x_var] - vals[pa.x_var]) - abs(val)]), ci)
            tv = tuple(sorted({pa.y_var, pb.y_var}))
            if signed:
                return _ConstraintTerm(cid, ctype, 1, tv,
                                       lambda vals, pa=pa, pb=pb, val=val: np.array([(vals[pb.y_var] - vals[pa.y_var]) - val]), ci)
            return _ConstraintTerm(cid, ctype, 1, tv,
                                   lambda vals, pa=pa, pb=pb, val=val: np.array([abs(vals[pb.y_var] - vals[pa.y_var]) - abs(val)]), ci)

        if ctype == "length":
            lid = str(con.get("entity", con.get("line", con.get("a", ""))))
            pa, pb = self._line_pts(lid, f"{cpath}.entity")
            val = float(con.get("value", con.get("value_mm")))
            tv = tuple(sorted({pa.x_var, pa.y_var, pb.x_var, pb.y_var}))
            return _ConstraintTerm(
                cid, ctype, 1, tv,
                lambda vals, pa=pa, pb=pb, val=val: np.array([
                    math.hypot(vals[pb.x_var] - vals[pa.x_var], vals[pb.y_var] - vals[pa.y_var]) - val
                ]), ci,
            )

        if ctype == "distance":
            val = float(con.get("value", con.get("value_mm")))
            a_ref = con.get("a", con.get("point", con.get("p1")))
            b_ref = con.get("b", con.get("line", con.get("p2")))
            # Point-to-line distance if one side is a line
            if isinstance(b_ref, str) and b_ref in self.lines:
                pt = self.points[self._resolve_point_id(a_ref, f"{cpath}.a")]
                la, lb = self._line_pts(b_ref, f"{cpath}.b")
                signed = bool(con.get("signed", False))
                tv = tuple(sorted({pt.x_var, pt.y_var, la.x_var, la.y_var, lb.x_var, lb.y_var}))

                def _pt_line_dist(vals, pt=pt, la=la, lb=lb, val=val, signed=signed):
                    dx = vals[lb.x_var] - vals[la.x_var]
                    dy = vals[lb.y_var] - vals[la.y_var]
                    ln = max(math.hypot(dx, dy), 1e-12)
                    s = ((vals[pt.x_var] - vals[la.x_var]) * (-dy) + (vals[pt.y_var] - vals[la.y_var]) * dx) / ln
                    if signed or abs(val) < 1e-12:
                        return np.array([s - val])
                    return np.array([math.sqrt(s * s + 1e-24) - abs(val)])

                return _ConstraintTerm(cid, ctype, 1, tv, _pt_line_dist, ci)
            if isinstance(a_ref, str) and a_ref in self.lines:
                pt = self.points[self._resolve_point_id(b_ref, f"{cpath}.b")]
                la, lb = self._line_pts(a_ref, f"{cpath}.a")
                signed = bool(con.get("signed", False))
                tv = tuple(sorted({pt.x_var, pt.y_var, la.x_var, la.y_var, lb.x_var, lb.y_var}))

                def _line_pt_dist(vals, pt=pt, la=la, lb=lb, val=val, signed=signed):
                    dx = vals[lb.x_var] - vals[la.x_var]
                    dy = vals[lb.y_var] - vals[la.y_var]
                    ln = max(math.hypot(dx, dy), 1e-12)
                    s = ((vals[pt.x_var] - vals[la.x_var]) * (-dy) + (vals[pt.y_var] - vals[la.y_var]) * dx) / ln
                    if signed or abs(val) < 1e-12:
                        return np.array([s - val])
                    return np.array([math.sqrt(s * s + 1e-24) - abs(val)])

                return _ConstraintTerm(cid, ctype, 1, tv, _line_pt_dist, ci)
            pa = self.points[self._resolve_point_id(a_ref, f"{cpath}.a")]
            pb = self.points[self._resolve_point_id(b_ref, f"{cpath}.b")]
            tv = tuple(sorted({pa.x_var, pa.y_var, pb.x_var, pb.y_var}))
            return _ConstraintTerm(
                cid, ctype, 1, tv,
                lambda vals, pa=pa, pb=pb, val=val: np.array([
                    math.hypot(vals[pb.x_var] - vals[pa.x_var], vals[pb.y_var] - vals[pa.y_var]) - val
                ]), ci,
            )

        if ctype in ("radius", "diameter"):
            eid = str(con.get("entity", con.get("a", "")))
            _, rv, _ = self._circle_or_arc(eid, f"{cpath}.entity")
            val = float(con.get("value", con.get("value_mm")))
            target_r = val * 0.5 if ctype == "diameter" else val
            return _ConstraintTerm(cid, ctype, 1, (rv,),
                                   lambda vals, rv=rv, target_r=target_r: np.array([vals[rv] - target_r]), ci)

        if ctype in ("parallel", "perpendicular"):
            la1, la2 = self._line_pts(str(con.get("a", "")), f"{cpath}.a")
            lb1, lb2 = self._line_pts(str(con.get("b", "")), f"{cpath}.b")
            tv = tuple(sorted({la1.x_var, la1.y_var, la2.x_var, la2.y_var,
                               lb1.x_var, lb1.y_var, lb2.x_var, lb2.y_var}))
            if ctype == "parallel":
                def _par(vals, la1=la1, la2=la2, lb1=lb1, lb2=lb2, L=L):
                    dx1, dy1 = vals[la2.x_var] - vals[la1.x_var], vals[la2.y_var] - vals[la1.y_var]
                    dx2, dy2 = vals[lb2.x_var] - vals[lb1.x_var], vals[lb2.y_var] - vals[lb1.y_var]
                    n1, n2 = max(math.hypot(dx1, dy1), 1e-12), max(math.hypot(dx2, dy2), 1e-12)
                    return np.array([L * (dx1 * dy2 - dy1 * dx2) / (n1 * n2)])
                return _ConstraintTerm(cid, ctype, 1, tv, _par, ci)

            def _perp(vals, la1=la1, la2=la2, lb1=lb1, lb2=lb2, L=L):
                dx1, dy1 = vals[la2.x_var] - vals[la1.x_var], vals[la2.y_var] - vals[la1.y_var]
                dx2, dy2 = vals[lb2.x_var] - vals[lb1.x_var], vals[lb2.y_var] - vals[lb1.y_var]
                n1, n2 = max(math.hypot(dx1, dy1), 1e-12), max(math.hypot(dx2, dy2), 1e-12)
                return np.array([L * (dx1 * dx2 + dy1 * dy2) / (n1 * n2)])
            return _ConstraintTerm(cid, ctype, 1, tv, _perp, ci)

        if ctype == "angle":
            target_rad = math.radians(float(con.get("value_deg", con.get("value", 0.0))))
            a_id = str(con.get("a", con.get("entity", "")))
            la1, la2 = self._line_pts(a_id, f"{cpath}.a")
            b_raw = con.get("b")
            if b_raw is None:
                # Angle of line `a` relative to +X axis
                tv = tuple(sorted({la1.x_var, la1.y_var, la2.x_var, la2.y_var}))
                def _ang1(vals, la1=la1, la2=la2, target_rad=target_rad, L=L):
                    dx = vals[la2.x_var] - vals[la1.x_var]
                    dy = vals[la2.y_var] - vals[la1.y_var]
                    th = math.atan2(dy, dx)
                    err = math.atan2(math.sin(th - target_rad), math.cos(th - target_rad))
                    return np.array([L * err])
                return _ConstraintTerm(cid, ctype, 1, tv, _ang1, ci)
            lb1, lb2 = self._line_pts(str(b_raw), f"{cpath}.b")
            tv = tuple(sorted({la1.x_var, la1.y_var, la2.x_var, la2.y_var,
                               lb1.x_var, lb1.y_var, lb2.x_var, lb2.y_var}))
            def _ang2(vals, la1=la1, la2=la2, lb1=lb1, lb2=lb2, target_rad=target_rad, L=L):
                dx1, dy1 = vals[la2.x_var] - vals[la1.x_var], vals[la2.y_var] - vals[la1.y_var]
                dx2, dy2 = vals[lb2.x_var] - vals[lb1.x_var], vals[lb2.y_var] - vals[lb1.y_var]
                th = math.atan2(dx1 * dy2 - dy1 * dx2, dx1 * dx2 + dy1 * dy2)
                err = math.atan2(math.sin(th - target_rad), math.cos(th - target_rad))
                return np.array([L * err])
            return _ConstraintTerm(cid, ctype, 1, tv, _ang2, ci)

        if ctype == "equal":
            a_id = str(con.get("a", ""))
            b_id = str(con.get("b", ""))
            if a_id in self.lines and b_id in self.lines:
                la1, la2 = self._line_pts(a_id, f"{cpath}.a")
                lb1, lb2 = self._line_pts(b_id, f"{cpath}.b")
                tv = tuple(sorted({la1.x_var, la1.y_var, la2.x_var, la2.y_var,
                                   lb1.x_var, lb1.y_var, lb2.x_var, lb2.y_var}))
                return _ConstraintTerm(
                    cid, ctype, 1, tv,
                    lambda vals, la1=la1, la2=la2, lb1=lb1, lb2=lb2: np.array([
                        math.hypot(vals[la2.x_var] - vals[la1.x_var], vals[la2.y_var] - vals[la1.y_var])
                        - math.hypot(vals[lb2.x_var] - vals[lb1.x_var], vals[lb2.y_var] - vals[lb1.y_var])
                    ]), ci,
                )
            _, rva, _ = self._circle_or_arc(a_id, f"{cpath}.a")
            _, rvb, _ = self._circle_or_arc(b_id, f"{cpath}.b")
            tv = tuple(sorted({rva, rvb}))
            return _ConstraintTerm(cid, ctype, 1, tv,
                                   lambda vals, rva=rva, rvb=rvb: np.array([vals[rva] - vals[rvb]]), ci)

        if ctype == "concentric":
            pa = self.points[self._resolve_point_id(con.get("a"), f"{cpath}.a")]
            pb = self.points[self._resolve_point_id(con.get("b"), f"{cpath}.b")]
            tv = tuple(sorted({pa.x_var, pa.y_var, pb.x_var, pb.y_var}))
            return _ConstraintTerm(
                cid, ctype, 2, tv,
                lambda vals, pa=pa, pb=pb: np.array([vals[pb.x_var] - vals[pa.x_var],
                                                     vals[pb.y_var] - vals[pa.y_var]]), ci,
            )

        if ctype == "tangent":
            a_id = str(con.get("a", ""))
            b_id = str(con.get("b", ""))
            a_is_line = a_id in self.lines
            b_is_line = b_id in self.lines
            if a_is_line ^ b_is_line:
                lid = a_id if a_is_line else b_id
                cid_ent = b_id if a_is_line else a_id
                la1, la2 = self._line_pts(lid, f"{cpath}.a")
                pc, rv, arc_rec = self._circle_or_arc(cid_ent, f"{cpath}.b")
                # Check if line and arc share a common endpoint -> smooth radial-perpendicular tangency
                shared_pt: _PointRec | None = None
                if arc_rec is not None:
                    ln_rec = self.lines[lid]
                    shared_ids = {ln_rec.p1, ln_rec.p2} & {arc_rec.p1, arc_rec.p2}
                    if shared_ids:
                        shared_pt = self.points[next(iter(shared_ids))]
                if shared_pt is not None:
                    tv = tuple(sorted({la1.x_var, la1.y_var, la2.x_var, la2.y_var,
                                       pc.x_var, pc.y_var, shared_pt.x_var, shared_pt.y_var}))
                    def _tan_shared(vals, la1=la1, la2=la2, pc=pc, sp=shared_pt):
                        dx = vals[la2.x_var] - vals[la1.x_var]
                        dy = vals[la2.y_var] - vals[la1.y_var]
                        ln = max(math.hypot(dx, dy), 1e-12)
                        rx = vals[sp.x_var] - vals[pc.x_var]
                        ry = vals[sp.y_var] - vals[pc.y_var]
                        return np.array([(rx * dx + ry * dy) / ln])
                    return _ConstraintTerm(cid, ctype, 1, tv, _tan_shared, ci)

                tv = tuple(sorted({la1.x_var, la1.y_var, la2.x_var, la2.y_var,
                                   pc.x_var, pc.y_var, rv}))
                def _tan_lc(vals, la1=la1, la2=la2, pc=pc, rv=rv):
                    dx = vals[la2.x_var] - vals[la1.x_var]
                    dy = vals[la2.y_var] - vals[la1.y_var]
                    ln = max(math.hypot(dx, dy), 1e-12)
                    s = ((vals[pc.x_var] - vals[la1.x_var]) * (-dy)
                         + (vals[pc.y_var] - vals[la1.y_var]) * dx) / ln
                    return np.array([math.sqrt(s * s + 1e-24) - vals[rv]])
                return _ConstraintTerm(cid, ctype, 1, tv, _tan_lc, ci)

            # Circle/Arc to Circle/Arc tangency
            pca, rva, _ = self._circle_or_arc(a_id, f"{cpath}.a")
            pcb, rvb, _ = self._circle_or_arc(b_id, f"{cpath}.b")
            mode = str(con.get("mode", "auto")).strip().lower()
            if mode == "auto":
                d0 = math.hypot(init_vals[pcb.x_var] - init_vals[pca.x_var],
                                init_vals[pcb.y_var] - init_vals[pca.y_var])
                r10, r20 = float(init_vals[rva]), float(init_vals[rvb])
                mode = "internal" if abs(d0 - abs(r10 - r20)) < abs(d0 - (r10 + r20)) else "external"
            tv = tuple(sorted({pca.x_var, pca.y_var, pcb.x_var, pcb.y_var, rva, rvb}))
            if mode == "internal":
                def _tan_cc_in(vals, pca=pca, pcb=pcb, rva=rva, rvb=rvb):
                    d = math.hypot(vals[pcb.x_var] - vals[pca.x_var], vals[pcb.y_var] - vals[pca.y_var])
                    return np.array([d - abs(vals[rva] - vals[rvb])])
                return _ConstraintTerm(cid, ctype, 1, tv, _tan_cc_in, ci)

            def _tan_cc_ext(vals, pca=pca, pcb=pcb, rva=rva, rvb=rvb):
                d = math.hypot(vals[pcb.x_var] - vals[pca.x_var], vals[pcb.y_var] - vals[pca.y_var])
                return np.array([d - (vals[rva] + vals[rvb])])
            return _ConstraintTerm(cid, ctype, 1, tv, _tan_cc_ext, ci)

        if ctype == "point_on_line":
            pt = self.points[self._resolve_point_id(con.get("point", con.get("a")), f"{cpath}.point")]
            la, lb = self._line_pts(str(con.get("line", con.get("b", ""))), f"{cpath}.line")
            tv = tuple(sorted({pt.x_var, pt.y_var, la.x_var, la.y_var, lb.x_var, lb.y_var}))
            def _pol(vals, pt=pt, la=la, lb=lb):
                dx = vals[lb.x_var] - vals[la.x_var]
                dy = vals[lb.y_var] - vals[la.y_var]
                ln = max(math.hypot(dx, dy), 1e-12)
                return np.array([((vals[pt.x_var] - vals[la.x_var]) * (-dy)
                                  + (vals[pt.y_var] - vals[la.y_var]) * dx) / ln])
            return _ConstraintTerm(cid, ctype, 1, tv, _pol, ci)

        if ctype == "point_on_circle":
            pt = self.points[self._resolve_point_id(con.get("point", con.get("a")), f"{cpath}.point")]
            pc, rv, _ = self._circle_or_arc(str(con.get("circle", con.get("entity", con.get("b", "")))),
                                            f"{cpath}.circle")
            tv = tuple(sorted({pt.x_var, pt.y_var, pc.x_var, pc.y_var, rv}))
            return _ConstraintTerm(
                cid, ctype, 1, tv,
                lambda vals, pt=pt, pc=pc, rv=rv: np.array([
                    math.hypot(vals[pt.x_var] - vals[pc.x_var], vals[pt.y_var] - vals[pc.y_var]) - vals[rv]
                ]), ci,
            )

        if ctype == "midpoint":
            pt = self.points[self._resolve_point_id(con.get("point", con.get("a")), f"{cpath}.point")]
            la, lb = self._line_pts(str(con.get("line", con.get("b", ""))), f"{cpath}.line")
            tv = tuple(sorted({pt.x_var, pt.y_var, la.x_var, la.y_var, lb.x_var, lb.y_var}))
            return _ConstraintTerm(
                cid, ctype, 2, tv,
                lambda vals, pt=pt, la=la, lb=lb: np.array([
                    vals[pt.x_var] - 0.5 * (vals[la.x_var] + vals[lb.x_var]),
                    vals[pt.y_var] - 0.5 * (vals[la.y_var] + vals[lb.y_var]),
                ]), ci,
            )

        if ctype == "symmetric":
            pa = self.points[self._resolve_point_id(con.get("a", con.get("p1")), f"{cpath}.a")]
            pb = self.points[self._resolve_point_id(con.get("b", con.get("p2")), f"{cpath}.b")]
            ax_ref = con.get("axis", con.get("line"))
            if isinstance(ax_ref, str) and ax_ref in self.lines:
                la, lb = self._line_pts(ax_ref, f"{cpath}.axis")
                tv = tuple(sorted({pa.x_var, pa.y_var, pb.x_var, pb.y_var,
                                   la.x_var, la.y_var, lb.x_var, lb.y_var}))
                def _sym_line(vals, pa=pa, pb=pb, la=la, lb=lb):
                    dx = vals[lb.x_var] - vals[la.x_var]
                    dy = vals[lb.y_var] - vals[la.y_var]
                    ln = max(math.hypot(dx, dy), 1e-12)
                    ux, uy = dx / ln, dy / ln
                    mx = 0.5 * (vals[pa.x_var] + vals[pb.x_var])
                    my = 0.5 * (vals[pa.y_var] + vals[pb.y_var])
                    # 1. Midpoint lies on symmetry line; 2. (pb - pa) perpendicular to line
                    r1 = (mx - vals[la.x_var]) * (-uy) + (my - vals[la.y_var]) * ux
                    r2 = (vals[pb.x_var] - vals[pa.x_var]) * ux + (vals[pb.y_var] - vals[pa.y_var]) * uy
                    return np.array([r1, r2])
                return _ConstraintTerm(cid, ctype, 2, tv, _sym_line, ci)
            if isinstance(ax_ref, str) and ax_ref.strip().lower() in ("x", "y"):
                ax_l = ax_ref.strip().lower()
                tv = tuple(sorted({pa.x_var, pa.y_var, pb.x_var, pb.y_var}))
                if ax_l == "y":
                    # Mirror across Y axis (x=0): x1 + x2 = 0, y1 - y2 = 0
                    return _ConstraintTerm(
                        cid, ctype, 2, tv,
                        lambda vals, pa=pa, pb=pb: np.array([vals[pa.x_var] + vals[pb.x_var],
                                                             vals[pb.y_var] - vals[pa.y_var]]), ci,
                    )
                # Mirror across X axis (y=0): y1 + y2 = 0, x1 - x2 = 0
                return _ConstraintTerm(
                    cid, ctype, 2, tv,
                    lambda vals, pa=pa, pb=pb: np.array([vals[pa.y_var] + vals[pb.y_var],
                                                         vals[pb.x_var] - vals[pa.x_var]]), ci,
                )
            ctr = self.points[self._resolve_point_id(con.get("center", ax_ref), f"{cpath}.center")]
            tv = tuple(sorted({pa.x_var, pa.y_var, pb.x_var, pb.y_var, ctr.x_var, ctr.y_var}))
            return _ConstraintTerm(
                cid, ctype, 2, tv,
                lambda vals, pa=pa, pb=pb, ctr=ctr: np.array([
                    0.5 * (vals[pa.x_var] + vals[pb.x_var]) - vals[ctr.x_var],
                    0.5 * (vals[pa.y_var] + vals[pb.y_var]) - vals[ctr.y_var],
                ]), ci,
            )

        if ctype == "collinear":
            la1, la2 = self._line_pts(str(con.get("a", "")), f"{cpath}.a")
            lb1, lb2 = self._line_pts(str(con.get("b", "")), f"{cpath}.b")
            tv = tuple(sorted({la1.x_var, la1.y_var, la2.x_var, la2.y_var,
                               lb1.x_var, lb1.y_var, lb2.x_var, lb2.y_var}))
            def _col(vals, la1=la1, la2=la2, lb1=lb1, lb2=lb2):
                dx = vals[la2.x_var] - vals[la1.x_var]
                dy = vals[la2.y_var] - vals[la1.y_var]
                ln = max(math.hypot(dx, dy), 1e-12)
                ux, uy = dx / ln, dy / ln
                r1 = (vals[lb1.x_var] - vals[la1.x_var]) * (-uy) + (vals[lb1.y_var] - vals[la1.y_var]) * ux
                r2 = (vals[lb2.x_var] - vals[la1.x_var]) * (-uy) + (vals[lb2.y_var] - vals[la1.y_var]) * ux
                return np.array([r1, r2])
            return _ConstraintTerm(cid, ctype, 2, tv, _col, ci)

        raise AttaError("bad_constraint", f"unhandled constraint type {ctype!r}", path=cpath)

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

    def _unpack(self, x: np.ndarray, base_vals: np.ndarray, free_var_indices: list[int]) -> np.ndarray:
        vals = base_vals.copy()
        if free_var_indices:
            vals[free_var_indices] = x
        return vals

    def _solve_subset(
        self,
        active_terms: list[_ConstraintTerm],
        *,
        tol_mm: float = 1e-4,
        max_nfev: int = 400,
        multistart: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        base_vals = self._get_vals_array()
        x0, lb, ub, free_vi, _ = self._free_spec()
        n_free = len(free_vi)
        n_eq = sum(t.nrows for t in active_terms)

        def _eval_res(x: np.ndarray) -> np.ndarray:
            vals = self._unpack(x, base_vals, free_vi)
            if not active_terms:
                return np.zeros(0, dtype=np.float64)
            parts = [t.eval_fn(vals) for t in active_terms]
            return np.concatenate(parts)

        if n_eq == 0:
            return base_vals, np.zeros(0, dtype=np.float64), 0
        if n_free == 0:
            r0 = _eval_res(x0)
            return base_vals, r0, 1

        from scipy.optimize import least_squares
        from scipy.sparse import lil_matrix

        # Build exact sparse Jacobian pattern (m x n_free)
        sparsity = lil_matrix((n_eq, n_free), dtype=int)
        row = 0
        for t in active_terms:
            cols = [self.vars[vi].free_idx for vi in t.touched_vars if not self.vars[vi].fixed]
            if cols:
                for r in range(row, row + t.nrows):
                    sparsity[r, cols] = 1
            row += t.nrows
        jac_sp = sparsity.tocsr() if n_free >= 6 else None

        best_x = x0.copy()
        best_r = _eval_res(best_x)
        best_max = float(np.max(np.abs(best_r))) if len(best_r) else 0.0
        total_nfev = 1

        if best_max <= tol_mm * 1e-3:
            return self._unpack(best_x, base_vals, free_vi), best_r, total_nfev

        starts = [x0]
        if multistart:
            rng = np.random.default_rng(13107)
            jitter_scale = max(0.25, 0.03 * self.l_ref)
            for _ in range(3):
                cand = np.clip(x0 + rng.normal(0.0, jitter_scale, size=n_free),
                               np.where(np.isfinite(lb), lb + 1e-3, -1e9),
                               np.where(np.isfinite(ub), ub - 1e-3, 1e9))
                starts.append(cand)

        for si, x_start in enumerate(starts):
            if si > 0 and best_max <= tol_mm:
                break
            try:
                res = least_squares(
                    _eval_res,
                    x_start,
                    bounds=(lb, ub),
                    method="trf",
                    jac_sparsity=jac_sp,
                    ftol=1e-12,
                    xtol=1e-12,
                    gtol=1e-12,
                    max_nfev=max_nfev,
                )
                total_nfev += int(res.nfev)
                cur_max = float(np.max(np.abs(res.fun))) if len(res.fun) else 0.0
                if cur_max < best_max:
                    best_x = res.x.copy()
                    best_r = res.fun.copy()
                    best_max = cur_max
            except Exception:  # noqa: BLE001
                continue

        return self._unpack(best_x, base_vals, free_vi), best_r, total_nfev

    def _svd_diagnostics(
        self, solved_vals: np.ndarray, active_terms: list[_ConstraintTerm]
    ) -> dict[str, Any]:
        _, _, _, free_vi, free_names = self._free_spec()
        n_free = len(free_vi)
        n_eq = sum(t.nrows for t in active_terms)
        if n_free == 0:
            return {
                "n_free_vars": 0, "n_equations": n_eq, "rank": 0,
                "dof": 0, "redundant": n_eq, "modes": [],
            }
        if n_eq == 0:
            modes = [{"index": i, "components": [{"var": name, "weight": 1.0}]}
                     for i, name in enumerate(free_names[:8])]
            return {
                "n_free_vars": n_free, "n_equations": 0, "rank": 0,
                "dof": n_free, "redundant": 0, "modes": modes,
            }

        # Central finite-difference Jacobian at solved_vals
        eps = 1e-6
        J = np.zeros((n_eq, n_free), dtype=np.float64)
        for j, vi in enumerate(free_vi):
            vp = solved_vals.copy()
            vm = solved_vals.copy()
            vp[vi] += eps
            vm[vi] = max(self.vars[vi].lb, vm[vi] - eps) if np.isfinite(self.vars[vi].lb) else vm[vi] - eps
            h = vp[vi] - vm[vi]
            if h <= 1e-12:
                continue
            rp = np.concatenate([t.eval_fn(vp) for t in active_terms])
            rm = np.concatenate([t.eval_fn(vm) for t in active_terms])
            J[:, j] = (rp - rm) / h

        _, s, Vt = np.linalg.svd(J, full_matrices=True)
        tol_s = max(1e-7 * float(s[0]), 1e-9) if len(s) and s[0] > 0 else 1e-9
        rank = int(np.sum(s > tol_s)) if len(s) else 0
        dof = max(0, n_free - rank)
        redundant = max(0, n_eq - rank)

        modes = []
        for k in range(rank, min(n_free, rank + 8)):
            vec = Vt[k]
            order = np.argsort(-np.abs(vec))
            comps = [
                {"var": free_names[idx], "weight": round(float(vec[idx]), 3)}
                for idx in order[:3]
                if abs(float(vec[idx])) >= 0.08
            ]
            if comps:
                modes.append({"index": k - rank, "components": comps})

        return {
            "n_free_vars": n_free,
            "n_equations": n_eq,
            "rank": rank,
            "dof": dof,
            "redundant": redundant,
            "modes": modes,
        }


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


def _extract_loops_and_segments(
    sys_obj: _SketchSystem, vals: np.ndarray, *, samples_per_arc: int = 16
) -> dict[str, Any]:
    """Chain non-construction lines/arcs + circles into closed loops & analytic segments."""
    snap = 1e-3  # 1 micron vertex snap tolerance (in mm)

    def _vkey(x: float, y: float) -> tuple[int, int]:
        return (int(round(x / snap)), int(round(y / snap)))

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
        k1, k2 = _vkey(x1, y1), _vkey(x2, y2)
        if k1 == k2:
            continue
        edges.append({
            "kind": "line", "id": lid, "k1": k1, "k2": k2,
            "p1": (x1, y1), "p2": (x2, y2), "tag": ln.tag,
        })
    for aid, ar in sys_obj.arcs.items():
        if ar.construction:
            continue
        cx, cy = sys_obj._pt_xy(vals, ar.center)
        x1, y1 = sys_obj._pt_xy(vals, ar.p1)
        x2, y2 = sys_obj._pt_xy(vals, ar.p2)
        r = float(vals[ar.r_var])
        k1, k2 = _vkey(x1, y1), _vkey(x2, y2)
        edges.append({
            "kind": "arc", "id": aid, "k1": k1, "k2": k2,
            "p1": (x1, y1), "p2": (x2, y2), "center": (cx, cy),
            "radius": r, "cw": ar.cw, "tag": ar.tag,
        })

    # Adjacency from vertex key -> list of edge indices
    adj: dict[tuple[int, int], list[int]] = {}
    for ei, ed in enumerate(edges):
        adj.setdefault(ed["k1"], []).append(ei)
        adj.setdefault(ed["k2"], []).append(ei)

    used_edges: set[int] = set()
    open_edge_ids: list[str] = []

    for start_ei, start_ed in enumerate(edges):
        if start_ei in used_edges:
            continue
        # Walk closed chain starting with start_ed (k1 -> k2)
        chain: list[tuple[int, bool]] = [(start_ei, False)]  # (edge_idx, reversed)
        used_local = {start_ei}
        start_key = start_ed["k1"]
        cur_key = start_ed["k2"]
        closed = (cur_key == start_key)

        while not closed:
            cands = [ei for ei in adj.get(cur_key, []) if ei not in used_edges and ei not in used_local]
            if not cands:
                break
            nxt_ei = cands[0]
            nxt_ed = edges[nxt_ei]
            rev = (nxt_ed["k2"] == cur_key)
            chain.append((nxt_ei, rev))
            used_local.add(nxt_ei)
            cur_key = nxt_ed["k1"] if rev else nxt_ed["k2"]
            if cur_key == start_key:
                closed = True

        if not closed:
            # Try walking backwards from start_key too to see if it's an open chain
            for ei, _ in chain:
                used_edges.add(ei)
                open_edge_ids.append(edges[ei]["id"])
            continue

        for ei, _ in chain:
            used_edges.add(ei)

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

        poly = np.vstack(pts_chunks)
        if len(poly) >= 3:
            area = abs(_signed_area(poly))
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
        rep_pt = (float(lp["points"][0, 0]), float(lp["points"][0, 1]))
        depth = 0
        for j in range(i):
            if _point_in_polygon(rep_pt, raw_loops[j]["points"]):
                depth += 1
        pts = lp["points"]
        if depth % 2 == 0:
            # Ensure CCW winding for outer loops
            if _signed_area(pts) < 0.0:
                pts = pts[::-1]
            lp["points"] = pts
            lp["role"] = "outer"
            outer_loops.append(lp)
        else:
            # Ensure CW winding for holes (extrude auto-handles winding)
            if _signed_area(pts) > 0.0:
                pts = pts[::-1]
            lp["points"] = pts
            lp["role"] = "hole"
            hole_loops.append(lp)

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
    leave-one-out conflict attribution (when conflicting), extracted closed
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

    # Leave-one-out conflict attribution if constraints disagree
    conflict_analysis: list[dict[str, Any]] = []
    if not converged:
        user_terms = [t for t in sys_obj.terms if t.user_index >= 0]
        if 0 < len(user_terms) <= 32:
            for drop_t in user_terms:
                subset = [t for t in sys_obj.terms if t is not drop_t]
                _, sub_r, _ = sys_obj._solve_subset(subset, tol_mm=tol_mm, max_nfev=200, multistart=False)
                sub_max = float(np.max(np.abs(sub_r))) if len(sub_r) else 0.0
                if sub_max < max_res * 0.5 or sub_max <= tol_mm:
                    conflict_analysis.append({
                        "constraint_id": drop_t.id,
                        "type": drop_t.ctype,
                        "residual_without_mm": round(sub_max, 6),
                        "resolves_conflict": bool(sub_max <= tol_mm),
                    })
            conflict_analysis.sort(key=lambda r: r["residual_without_mm"])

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

    Raises :class:`AttaError` if constraints conflict or no closed outer loop forms.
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
    if not report["outer_loops_xy"]:
        raise AttaError(
            "sketch_open",
            "2D sketch produced no closed non-construction loop",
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
