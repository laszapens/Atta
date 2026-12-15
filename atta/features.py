# -*- coding: utf-8 -*-
"""Feature DAG evaluation.  Feature arguments are **millimetres** (or the
unit given to ``evaluate``); the evaluator converts lengths to metres before
calling the geometry kernel.  Angles stay in degrees.

The graph is validated before geometry runs: unique ids, existing inputs,
acyclic dependencies, known ops and allowed arguments.  Every failure raises
``AttaError`` with a JSON path and an executable fix.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, MutableMapping
import ast
import copy
import importlib
import math
import sys
import threading

import numpy as np

from . import _dag_cache
from . import boolean as _B
from . import curves as _C
from . import primitives as _P
from . import surfaces as _S
from .errors import AttaError
from .mesh import Mesh

__all__ = [
    "FEATURE_OPS",
    "evaluate",
    "clear_dag_cache",
    "clear_disk_dag_cache",
    "dag_cache_stats",
    "register_op",
    "extra_ops",
    "ensure_op",
    "load_all_ops",
]

_UNIT = {"mm": 1e-3, "cm": 1e-2, "m": 1.0, "in": 0.0254}
_MAX_COMP_ITEMS = 2048


def _safe_range(*args):
    if len(args) not in (1, 2, 3):
        raise ValueError("range expects 1..3 arguments")
    iargs = [int(round(float(a))) for a in args]
    r = range(*iargs)
    if len(r) > _MAX_COMP_ITEMS:
        raise ValueError("range exceeds limit %d" % _MAX_COMP_ITEMS)
    return list(r)


def _safe_linspace(a, b, n):
    k = int(round(float(n)))
    if k < 1 or k > _MAX_COMP_ITEMS:
        raise ValueError("linspace count must be in 1..%d" % _MAX_COMP_ITEMS)
    return [float(x) for x in np.linspace(float(a), float(b), k)]


def _expr_circle(r, n=48, cx=0.0, cy=0.0):
    k = max(3, min(_MAX_COMP_ITEMS, int(round(float(n)))))
    ang = np.linspace(0.0, 2.0 * math.pi, k, endpoint=False)
    rad = float(r)
    return [[float(cx) + rad * float(math.cos(t)), float(cy) + rad * float(math.sin(t))] for t in ang]


def _expr_rect(w, h, r=0.0, n=8, cx=0.0, cy=0.0):
    from . import kit as _K
    pts = _K.rounded_rect(float(w), float(h), max(0.0, float(r)), per_corner=max(2, min(64, int(round(float(n))))))
    return [[float(p[0]) + float(cx), float(p[1]) + float(cy)] for p in pts]


def _expr_regpoly(r, n, phase_deg=0.0, cx=0.0, cy=0.0):
    k = max(3, min(_MAX_COMP_ITEMS, int(round(float(n)))))
    ph = math.radians(float(phase_deg))
    rad = float(r)
    return [[float(cx) + rad * math.cos(ph + 2.0 * math.pi * i / k),
             float(cy) + rad * math.sin(ph + 2.0 * math.pi * i / k)] for i in range(k)]


def _expr_gear2d(teeth, module):
    from . import kit as _K
    z = int(round(float(teeth)))
    m = float(module)
    pts = _K.gear_loop(z, 0.5 * z * m, m)
    return [[float(p[0]), float(p[1])] for p in pts]


def _expr_catmull(pts, samples=12):
    arr = np.asarray(pts, dtype=np.float64)
    out = _C.catmull_rom(arr, max(2, min(128, int(round(float(samples))))))
    return [[float(v) for v in row] for row in out]


def _expr_bezier(pts, samples=32):
    arr = np.asarray(pts, dtype=np.float64)
    n = len(arr) - 1
    k = max(2, min(_MAX_COMP_ITEMS, int(round(float(samples)))))
    ts = np.linspace(0.0, 1.0, k)
    out = []
    for t in ts:
        p = np.zeros(arr.shape[1], dtype=np.float64)
        for i in range(n + 1):
            b = math.comb(n, i) * ((1.0 - t) ** (n - i)) * (t ** i)
            p += b * arr[i]
        out.append([float(v) for v in p])
    return out


def _clamp(x, lo, hi):
    return max(float(lo), min(float(hi), float(x)))


def _lerp(a, b, t):
    return float(a) + (float(b) - float(a)) * float(t)


def _sign(x):
    fx = float(x)
    return 1.0 if fx > 0 else (-1.0 if fx < 0 else 0.0)


def _step(edge, x):
    return 0.0 if float(x) < float(edge) else 1.0


def _smoothstep(e0, e1, x):
    t = _clamp((float(x) - float(e0)) / max(float(e1) - float(e0), 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


_FUNCS = {
    "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan, "atan2": math.atan2,
    "hypot": math.hypot, "sinh": math.sinh, "cosh": math.cosh, "tanh": math.tanh,
    "exp": math.exp, "log": math.log, "log10": math.log10, "pow": math.pow,
    "floor": math.floor, "ceil": math.ceil, "abs": abs, "min": min, "max": max,
    "round": round, "sum": sum, "len": len, "int": int, "float": float,
    "pi": math.pi, "tau": math.tau, "e": math.e,
    "rad": math.radians, "deg": math.degrees,
    "clamp": _clamp, "lerp": _lerp, "sign": _sign, "step": _step,
    "smoothstep": _smoothstep,
    "range": _safe_range, "linspace": _safe_linspace,
    "circle": _expr_circle, "rect": _expr_rect, "regpoly": _expr_regpoly,
    "gear2d": _expr_gear2d, "catmull": _expr_catmull, "bezier": _expr_bezier,
}

#: op name -> callable, for ops registered by family modules on demand
_EXTRA_OPS: dict = {}
_ORIGINAL_EXTRAS: dict = {}

_BUILTIN_OPS: dict[str, dict] = {
    "box": {"required": ("size",), "optional": ("center", "align", "tags"), "arity": 0,
            "doc": "Axis-aligned box; size=[x,y,z] mm."},
    "cylinder": {"required": ("radius", "height"),
                 "optional": ("center", "axis", "segments", "caps", "tags"), "arity": 0,
                 "doc": "Solid cylinder along axis (default z)."},
    "sphere": {"required": ("radius",), "optional": ("center", "segments", "rings", "tags"),
               "arity": 0, "doc": "UV sphere."},
    "cone": {"required": ("r_bottom", "r_top", "height"),
             "optional": ("center", "axis", "segments", "tags"), "arity": 0,
             "doc": "Cone/frustum; a zero radius becomes an apex."},
    "torus": {"required": ("major_radius", "minor_radius"),
              "optional": ("center", "axis", "seg_major", "seg_minor", "tags"), "arity": 0,
              "doc": "Torus."},
    "revolve": {"required": (), "optional": ("profile_rz", "segments", "sketch", "samples_per_arc", "axis", "caps", "tags"),
                "arity": 0, "doc": "Revolve [r,z] profile, sketch segments, or constrained 2D sketch about the axis."},
    "loft": {"required": ("rings",), "optional": ("closed_ring", "caps"), "arity": 0,
             "doc": "Loft equally sized 3D rings."},
    "sweep": {"required": ("section_xy", "path"),
              "optional": ("sketch", "samples_per_arc", "closed", "twist_deg", "scale_end"), "arity": 0,
              "doc": "Sweep a 2D section (or constrained 2D sketch) along a 3D path."},
    "coons": {"required": ("edges",), "optional": ("u_samples", "v_samples", "flip"),
              "arity": 0, "doc": "Open Coons patch from (bottom,right,top,left)."},
    "gordon": {"required": ("u_curves", "v_curves"),
               "optional": ("u_samples", "v_samples", "flip"), "arity": 0,
               "doc": "Open Gordon patch from two curve families."},
    "extrude": {"required": ("height",),
                "optional": ("loop_xy", "segments", "sketch", "samples_per_arc", "direction", "caps", "holes_xy", "tags"),
                "arity": 0,
                "doc": "Extrude a closed 2D loop, sketch segments, or constrained 2D sketch (auto-cutting inner hole loops)."},
    "thicken": {"required": ("thickness",), "optional": ("offset",), "arity": 1,
                "doc": "Shell an open surface input."},
    "lobes": {"required": (), "optional": ("count", "amplitude", "phase_deg", "twist_deg"),
              "arity": 1, "doc": "Radial petal modulation of a solid input."},
    "union": {"required": (), "optional": (), "arity": 2,
              "doc": "Union two or more closed inputs."},
    "difference": {"required": (), "optional": (), "arity": 2,
                   "doc": "Subtract later inputs from the first."},
    "intersection": {"required": (), "optional": (), "arity": 2,
                     "doc": "Intersect two or more closed inputs."},
    "mirror": {"required": (), "optional": ("plane",), "arity": 1,
               "doc": "Mirror the input across a principal plane."},
    "pattern_linear": {"required": ("count", "spacing"), "optional": ("axis",), "arity": 1,
                       "doc": "Linear array of the input."},
    "pattern_polar": {"required": ("count",),
                      "optional": ("axis", "angle_deg", "center"), "arity": 1,
                      "doc": "Polar array of the input."},
    "transform": {"required": (),
                  "optional": ("translate", "rotate_deg", "scale", "pivot"), "arity": 1,
                  "doc": "Translate/rotate/scale the input about a pivot."},
    "macro": {"required": (),
              "optional": ("name", "seed", "params"), "arity": 0,
              "doc": "Instantiate a reusable sub-graph defined in spec.model.macros or a local ATTA-SEED macro."},
}

#: Declarative lazy provider table: op_name -> (module_path, optional_loader_fn).
#: Zero family modules are imported at startup; each provider loads on first use.
_LAZY_OP_PROVIDERS: dict[str, tuple[str, str | None]] = {
    # Engineering feature ops (atta.ops_engineering.register_all)
    **{op: ("atta.ops_engineering", "register_all") for op in (
        "bend", "boss", "gear_solid", "helix", "hole", "rib", "rounded_box",
        "shell", "slot", "slot_cut", "split_plane", "taper", "twist",
    )},
    # Bio / organic structural ops
    **{op: ("atta.families.bio", None) for op in (
        "branch_tree", "capsid", "diatom_frustule", "lattice_shell",
        "perforated_cylinder", "perforated_valve", "pore_field_shell",
        "pyramidal_neuron", "ring_stack", "weld_union",
    )},
    # Exact B-Rep detail ops
    "chamfer": ("atta.families.cad_ops", None),
    "fillet": ("atta.families.cad_ops", None),
    # Field / implicit / lattice / offset ops
    "field_tree": ("atta.families.field_ops", None),
    "sdf": ("atta.families.implicit", None),
    "gyroid": ("atta.families.lattice", None),
    "offset": ("atta.families.offset_ops", None),
    # Form / silhouette / skeleton ops
    "silhouette": ("atta.families.form_ops", None),
    "skeleton": ("atta.families.form_ops", None),
    # Spatial layout & procedural scattering ops
    **{op: ("atta.families.layout_ops", None) for op in (
        "place_on", "scatter_on", "distribute_along_curve",
    )},
    # Generic mesh & generative ops
    **{op: ("atta.families.generic_ops", None) for op in (
        "deform", "heightmap", "hull", "minkowski", "morph",
        "polyhedron", "projection_extrude",
    )},
    # Procedural grammars
    "lsystem": ("atta.families.grammar_ops", None),
    "shape_grammar": ("atta.families.grammar_ops", None),
    # Extended kernel ops
    **{op: ("atta.families.kernel_ops", None) for op in (
        "loft2", "pipe", "repair", "sdf_blend", "subdivide", "sweep2",
    )},
    # NURBS & surface / SubD / sparse SDF sculpt ops
    "nurbs_surface": ("atta.families.nurbs_ops", None),
    **{op: ("atta.families.quad_modeling_ops", None) for op in (
        "quad_box", "quad_cylinder", "quad_grid", "quad_edit",
    )},
    **{op: ("atta.families.surface_sculpt_ops", None) for op in (
        "canvas_sculpt", "curve_network", "loft_spline", "sculpt_field",
        "stitch_patches", "subd_cage", "surface_displace",
    )},
    # Text ops
    "text_emboss": ("atta.families.text", None),
    "text_engrave": ("atta.families.text", None),
}

_LOADED_OPS: dict[str, dict] = dict(_BUILTIN_OPS)
_LOADED_PROVIDERS: set[tuple[str, str | None]] = set()
_OP_LOCK = threading.RLock()


def ensure_op(op_name: str) -> bool:
    """Ensure ``op_name`` is registered, lazily importing its provider if needed."""
    key = str(op_name).strip().lower()
    if key in _LOADED_OPS:
        return True
    provider = _LAZY_OP_PROVIDERS.get(key)
    if provider is None:
        return False
    with _OP_LOCK:
        if key in _LOADED_OPS:
            return True
        mod_name, loader_fn = provider
        mod = importlib.import_module(mod_name)
        if loader_fn is not None:
            getattr(mod, loader_fn)()
        _LOADED_PROVIDERS.add(provider)
        return key in _LOADED_OPS


def load_all_ops() -> list[str]:
    """Eagerly load every lazy op provider and return all sorted op names."""
    seen: set[tuple[str, str | None]] = set()
    for op, provider in _LAZY_OP_PROVIDERS.items():
        if provider not in seen:
            seen.add(provider)
            ensure_op(op)
    return sorted(FEATURE_OPS)


class _LazyOpSpec(Mapping):
    """Deferred op spec proxy; triggers ``ensure_op`` only when inspected."""

    __slots__ = ("_op",)

    def __init__(self, op: str) -> None:
        self._op = op

    def _resolve(self) -> dict:
        ensure_op(self._op)
        return _LOADED_OPS.get(self._op, {})

    def __bool__(self) -> bool:
        return True

    def __getitem__(self, key):
        return self._resolve()[key]

    def __iter__(self):
        return iter(self._resolve())

    def __len__(self) -> int:
        return len(self._resolve())

    def __contains__(self, key) -> bool:
        return key in self._resolve()

    def get(self, key, default=None):
        return self._resolve().get(key, default)

    def copy(self) -> dict:
        return dict(self._resolve())

    def __repr__(self) -> str:
        if self._op in _LOADED_OPS:
            return repr(_LOADED_OPS[self._op])
        return f"<LazyOpSpec {self._op!r}>"


class _LazyFeatureOps(MutableMapping):
    """Lazy op registry: zero family imports on startup, O(1) lookup & catalog."""

    def __getitem__(self, key: str):
        k = str(key)
        if k in _LOADED_OPS:
            return _LOADED_OPS[k]
        if k in _LAZY_OP_PROVIDERS:
            return _LazyOpSpec(k)
        raise KeyError(key)

    def __setitem__(self, key: str, value: dict) -> None:
        _LOADED_OPS[str(key)] = value

    def __delitem__(self, key: str) -> None:
        del _LOADED_OPS[str(key)]

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        return key in _LOADED_OPS or key in _LAZY_OP_PROVIDERS

    def __iter__(self):
        seen = set(_LOADED_OPS)
        yield from _LOADED_OPS
        for k in _LAZY_OP_PROVIDERS:
            if k not in seen:
                yield k

    def __len__(self) -> int:
        return len(set(_LOADED_OPS) | set(_LAZY_OP_PROVIDERS))


FEATURE_OPS: MutableMapping[str, Any] = _LazyFeatureOps()


def extra_ops(*, load_all: bool = False) -> dict:
    """Ops contributed by family modules (name -> callable)."""
    if load_all:
        load_all_ops()
    return dict(_EXTRA_OPS)


#: Declared argument *kinds*, so spec validation can reject a bad arg before
#: geometry runs.  ``evaluate`` has always enforced these (``_num``/``_mat``/
#: ``vec``/``integer``/``flag``); the point of this table is that
#: ``spec.validate_spec`` can apply the same rules without evaluating.
#:
#: Kinds: number (finite scalar), int (whole, optionally bounded), length
#: (finite scalar in model units), vec3 (3 finite numbers), vec3_free (3 finite
#: numbers, not unit-scaled), mat2 (n>=2 x 2), mat3 (n>=3 x 3), rings (>=2
#: mat3), rings2 (>=2 x 2), loops (>=1 mat2), curves (>=2 mat3), curves4
#: (exactly 4 mat3), bool, enum (any string), enum:<a|b|...>, strings (list of
#: strings), points (>=1 vec3-or-vec2), anything (defer to the op).
_ARG_TYPES = {
    "box": {"size": "vec3", "center": "vec3", "align": "anything", "tags": "anything"},
    "cylinder": {"radius": "length", "height": "length", "center": "vec3",
                 "axis": "enum:x|y|z", "segments": ("int", 3), "caps": "bool",
                 "tags": "anything"},
    "sphere": {"radius": "length", "center": "vec3", "segments": ("int", 3),
               "rings": ("int", 2), "tags": "anything"},
    "cone": {"r_bottom": "length", "r_top": "length", "height": "length",
             "center": "vec3", "axis": "enum:x|y|z", "segments": ("int", 3),
             "tags": "anything"},
    "torus": {"major_radius": "length", "minor_radius": "length",
              "center": "vec3", "axis": "enum:x|y|z",
              "seg_major": ("int", 3), "seg_minor": ("int", 3),
              "tags": "anything"},
    "revolve": {"profile_rz": "mat2", "segments": "anything", "sketch": "anything",
                "samples_per_arc": ("int", 4), "axis": "enum:x|y|z", "caps": "bool",
                "tags": "anything"},
    "loft": {"rings": "rings", "closed_ring": "bool", "caps": "bool"},
    "sweep": {"section_xy": "mat2", "sketch": "anything", "samples_per_arc": ("int", 4),
              "path": "mat3", "closed": "bool",
              "twist_deg": "number", "scale_end": "number"},
    "coons": {"edges": "curves4", "u_samples": ("int", 2),
              "v_samples": ("int", 2), "flip": "bool"},
    "gordon": {"u_curves": "curves", "v_curves": "curves",
               "u_samples": ("int", 2), "v_samples": ("int", 2),
               "flip": "bool"},
    "extrude": {"loop_xy": "mat2", "segments": "anything", "sketch": "anything",
                "samples_per_arc": ("int", 4), "height": "length",
                "direction": "vec3_free", "caps": "bool", "holes_xy": "loops",
                "tags": "anything"},
    "thicken": {"thickness": "length", "offset": "number"},
    "lobes": {"count": ("int", 0), "amplitude": "number",
              "phase_deg": "number", "twist_deg": "number"},
    "union": {}, "difference": {}, "intersection": {},
    "mirror": {"plane": "enum:x|y|z"},
    "pattern_linear": {"count": ("int", 1), "spacing": "length",
                       "axis": "enum:x|y|z"},
    "pattern_polar": {"count": ("int", 1), "axis": "enum:x|y|z",
                      "angle_deg": "number", "center": "vec3"},
    "transform": {"translate": "vec3", "rotate_deg": "vec3_free",
                  "scale": "anything", "pivot": "vec3"},
}


def arg_kinds(op: str) -> dict:
    """Declared arg kinds for ``op`` (empty when nothing is declared).

    Family ops declare theirs via ``register_op(..., args={...})``; built-ins
    come from :data:`_ARG_TYPES`.  A missing entry means "not declared", and
    validation then only checks that the key is allowed.
    """
    ensure_op(str(op))
    entry = FEATURE_OPS.get(str(op)) or {}
    declared = entry.get("args")
    if isinstance(declared, dict):
        return dict(declared)
    return dict(_ARG_TYPES.get(str(op)) or {})

def register_op(name, spec, fn):
    """Register a geometry op contributed by a family module.

    ``spec`` uses the same shape as :data:`FEATURE_OPS` entries
    (``required``/``optional``/``arity``/``doc``).  Argument validation,
    unit conversion and graph wiring are handled by the core, so a new op
    only has to map validated keywords to geometry.
    """
    name = str(name)
    if not name or not name.replace("_", "").isalnum():
        raise AttaError("bad_arg", "op name must be an identifier", path="op",
                        fix="use snake_case, e.g. text_engrave")
    if name in _BUILTIN_OPS:
        raise AttaError("duplicate_op", "op %r is already a built-in" % name,
                        path="op", fix="pick a new name")
    spec = dict(spec or {})
    if "required" not in spec:
        raise AttaError("bad_arg", "op %r needs a 'required' tuple" % name,
                        path="op.spec", fix="pass required=() for a no-arg op")
    if spec.get("arity", 0) not in (0, 1, 2):
        raise AttaError("bad_arg", "op %r has bad arity" % name, path="op.spec",
                        fix="arity must be 0, 1 or 2")
    entry = {"required": tuple(spec["required"]),
             "optional": tuple(spec.get("optional", ())),
             "arity": int(spec.get("arity", 0)),
             "doc": str(spec.get("doc", ""))}
    # Variadic ops (``min_inputs=N``) accept N or more wired inputs and receive
    # them all as ``meshes=[...]`` (like the built-in booleans) instead of a
    # single ``mesh``.  ``arity`` is kept for display/back-compat: 1 when one
    # input suffices, otherwise 2.
    if spec.get("min_inputs") is not None:
        try:
            min_inputs = int(spec["min_inputs"])
        except (TypeError, ValueError):
            min_inputs = 0
        if min_inputs < 1:
            raise AttaError("bad_arg", "op %r has bad min_inputs" % name,
                            path="op.spec", fix="min_inputs must be an integer >= 1")
        entry["min_inputs"] = min_inputs
        entry["arity"] = 1 if min_inputs == 1 else 2
    for key in ("lengths", "vectors", "ints"):
        if spec.get(key):
            entry[key] = tuple(spec[key])
    # Declared arg kinds let spec.validate_spec type-check args without
    # building geometry.  An op may pass ``args={name: kind}`` verbatim, or
    # let the kinds be derived from lengths/vectors/ints.
    kinds = dict(spec.get("args") or {})
    for key in spec.get("lengths") or ():
        kinds.setdefault(key, "length")
    for key in spec.get("vectors") or ():
        kinds.setdefault(key, "vec3")
    for key in spec.get("ints") or ():
        kinds.setdefault(key, ("int", 0))
    if kinds:
        entry["args"] = kinds
    FEATURE_OPS[name] = entry
    _EXTRA_OPS[name] = fn
    provider = _LAZY_OP_PROVIDERS.get(name)
    if provider and getattr(fn, "__module__", None) == provider[0]:
        _ORIGINAL_EXTRAS.setdefault(name, (sys.modules.get(provider[0]), fn))
    return fn


# ---------------------------------------------------------------- safe eval

def _eval_expr(expr, scope, path, allow_bool=False):
    if isinstance(expr, bool):
        return bool(expr)
    if isinstance(expr, (int, float)):
        return float(expr)
    return _compile_expr(expr, path, allow_bool)(scope)


def _compile_expr(expr, path, allow_bool=False, *, referenced_names=None):
    """Parse once and reuse the same restricted AST interpreter across scopes."""
    try:
        tree = ast.parse(str(expr), mode="eval")
    except SyntaxError as exc:
        raise AttaError("bad_arg", "expression %r is not valid arithmetic: %s" % (expr, exc),
                        path=path, fix="use valid arithmetic/math/conditional/comprehension syntax")
    if referenced_names is not None:
        referenced_names.update(node.id for node in ast.walk(tree) if isinstance(node, ast.Name))

    def ev(node, local_scope, bool_ok):
        if isinstance(node, ast.Expression):
            return ev(node.body, local_scope, bool_ok)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                if bool_ok:
                    return bool(node.value)
                raise AttaError("bad_arg", "expression has a boolean constant", path=path,
                                fix="use numeric or string literals")
            if isinstance(node.value, str):
                return node.value
            if not isinstance(node.value, (int, float)):
                raise AttaError("bad_arg", "expression has a non-numeric constant", path=path,
                                fix="use numeric or string literals")
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id in local_scope:
                return local_scope[node.id]
            if node.id in _FUNCS:
                return _FUNCS[node.id]
            if bool_ok and node.id in ("true", "True"):
                return True
            if bool_ok and node.id in ("false", "False"):
                return False
            raise AttaError("bad_arg", "expression uses unknown name %r" % node.id, path=path,
                            fix="use the feature params, vars, or math functions")
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.USub):
                return -ev(node.operand, local_scope, bool_ok)
            if isinstance(node.op, ast.UAdd):
                return +ev(node.operand, local_scope, bool_ok)
            if isinstance(node.op, ast.Not):
                return not ev(node.operand, local_scope, True)
        if isinstance(node, ast.BinOp):
            a, b = ev(node.left, local_scope, bool_ok), ev(node.right, local_scope, bool_ok)
            try:
                if isinstance(node.op, ast.Add):
                    return a + b
                if isinstance(node.op, ast.Sub):
                    return a - b
                if isinstance(node.op, ast.Mult):
                    return a * b
                if isinstance(node.op, ast.Div):
                    return a / b
                if isinstance(node.op, ast.FloorDiv):
                    return a // b
                if isinstance(node.op, ast.Pow):
                    return a ** b
                if isinstance(node.op, ast.Mod):
                    return a % b
            except (ArithmeticError, ValueError, TypeError) as exc:
                raise AttaError("bad_arg", "expression arithmetic failed: %s" % exc,
                                path=path, fix="check divisors and exponents") from exc
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                val = True
                for v in node.values:
                    val = ev(v, local_scope, True)
                    if not val:
                        return False
                return True
            val = False
            for v in node.values:
                val = ev(v, local_scope, True)
                if val:
                    return True
            return False
        if isinstance(node, ast.IfExp):
            cond = bool(ev(node.test, local_scope, True))
            return ev(node.body if cond else node.orelse, local_scope, bool_ok)
        if isinstance(node, ast.Compare):
            left = ev(node.left, local_scope, True)
            for op, comp in zip(node.ops, node.comparators):
                right = ev(comp, local_scope, True)
                try:
                    if isinstance(op, ast.Lt):
                        ok = left < right
                    elif isinstance(op, ast.LtE):
                        ok = left <= right
                    elif isinstance(op, ast.Gt):
                        ok = left > right
                    elif isinstance(op, ast.GtE):
                        ok = left >= right
                    elif isinstance(op, ast.Eq):
                        ok = left == right
                    elif isinstance(op, ast.NotEq):
                        ok = left != right
                    elif isinstance(op, ast.In):
                        ok = left in right
                    elif isinstance(op, ast.NotIn):
                        ok = left not in right
                    else:
                        ok = False
                except TypeError as exc:
                    raise AttaError("bad_arg", "expression comparison failed: %s" % exc,
                                    path=path, fix="compare compatible types") from exc
                if not ok:
                    return False
                left = right
            return True
        if isinstance(node, (ast.List, ast.Tuple)):
            return [ev(el, local_scope, bool_ok) for el in node.elts]
        if isinstance(node, ast.Subscript):
            container = ev(node.value, local_scope, bool_ok)
            if isinstance(node.slice, ast.Slice):
                lo = None if node.slice.lower is None else int(round(float(ev(node.slice.lower, local_scope, False))))
                hi = None if node.slice.upper is None else int(round(float(ev(node.slice.upper, local_scope, False))))
                st = None if node.slice.step is None else int(round(float(ev(node.slice.step, local_scope, False))))
                return container[slice(lo, hi, st)]
            idx = ev(node.slice, local_scope, False)
            if isinstance(idx, float) and idx.is_integer():
                idx = int(idx)
            try:
                return container[idx]
            except (IndexError, KeyError, TypeError) as exc:
                raise AttaError("bad_arg", "expression indexing failed: %s" % exc,
                                path=path, fix="check list bounds") from exc
        if isinstance(node, ast.ListComp):
            if len(node.generators) != 1:
                raise AttaError("bad_arg", "only single-generator list comprehensions are supported",
                                path=path, fix="use [expr for i in range(n)]")
            gen = node.generators[0]
            if not isinstance(gen.target, ast.Name):
                raise AttaError("bad_arg", "comprehension target must be a simple variable name",
                                path=path, fix="use for i in ...")
            iterable = ev(gen.iter, local_scope, False)
            if not isinstance(iterable, (list, tuple)):
                raise AttaError("bad_arg", "comprehension iterable must be a list/range",
                                path=path, fix="use range(n) or linspace(a, b, n)")
            if len(iterable) > _MAX_COMP_ITEMS:
                raise AttaError("bad_arg", "comprehension exceeds %d items" % _MAX_COMP_ITEMS,
                                path=path, fix="keep loop counts <= %d" % _MAX_COMP_ITEMS)
            out_list = []
            var_name = gen.target.id
            for item in iterable:
                sub = dict(local_scope)
                sub[var_name] = item
                if all(bool(ev(cond, sub, True)) for cond in gen.ifs):
                    out_list.append(ev(node.elt, sub, bool_ok))
            return out_list
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCS:
                raise AttaError("bad_arg", "expression calls a disallowed function %r"
                                % (getattr(node.func, "id", "?"),), path=path,
                                fix="use allowed math/curve functions in _FUNCS")
            if node.keywords:
                raise AttaError("bad_arg", "expression calls cannot use keyword arguments",
                                path=path, fix="pass positional arguments")
            fn = _FUNCS[node.func.id]
            if not callable(fn):
                raise AttaError("bad_arg", "%s is a constant" % node.func.id, path=path,
                                fix="write %s directly" % node.func.id)
            try:
                return fn(*[ev(a, local_scope, bool_ok) for a in node.args])
            except (ArithmeticError, ValueError, TypeError) as exc:
                raise AttaError("bad_arg", "expression function failed: %s" % exc,
                                path=path, fix="check the function domain") from exc
        raise AttaError("bad_arg", "expression uses an unsupported operation", path=path,
                        fix="use arithmetic, math functions, conditionals, lists, or list comprehensions")

    return lambda scope: ev(tree, dict(scope), bool(allow_bool))


def _resolve(value, params, path):
    if isinstance(value, dict):
        if "$param" in value:
            key = str(value["$param"])
            if key not in params:
                raise AttaError("bad_arg", "unknown parameter %r" % key, path=path,
                                fix="available params: " + ", ".join(sorted(params)))
            return params[key]
        if "$expr" in value:
            return _eval_expr(value["$expr"], dict(params), path + ".$expr")
        return {str(k): _resolve(v, params, path + "." + str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_resolve(v, params, path + "[%d]" % i) for i, v in enumerate(value)]
    return value


# ---------------------------------------------------------------- arguments

def _num(v, name, path):
    if isinstance(v, bool):
        raise AttaError("bad_arg", "%s must be a number" % name, path=path,
                        fix="remove the boolean value")
    try:
        x = float(v)
    except (TypeError, ValueError) as exc:
        raise AttaError("bad_arg", "%s must be a number" % name, path=path,
                        fix="pass a numeric value") from exc
    if not math.isfinite(x):
        raise AttaError("bad_arg", "%s must be finite" % name, path=path,
                        fix="pass a finite value")
    return x


def _mat(v, name, cols, path, min_rows=2, scale=1.0):
    arr = np.asarray(v, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != cols or len(arr) < min_rows:
        raise AttaError("bad_arg", "%s must be (n>=%d,%d)" % (name, min_rows, cols),
                        path=path, fix="pass a rectangular array of coordinates")
    if not np.isfinite(arr).all():
        raise AttaError("bad_arg", "%s contains NaN or Inf" % name, path=path,
                        fix="remove non-finite coordinates")
    return arr * float(scale)


def _prepare(op, args, meshes, scale, path):
    ensure_op(op)
    spec = FEATURE_OPS[op]
    allowed = set(spec["required"]) | set(spec["optional"])
    for key in args:
        if key not in allowed:
            raise AttaError("bad_arg", "unexpected arg %r for %s" % (key, op),
                            path=path + ".args." + str(key),
                            fix="allowed args: " + (", ".join(sorted(allowed)) or "none"))

    def req(name):
        if name not in args:
            raise AttaError("bad_arg", "missing required arg %r for %s" % (name, op),
                            path=path + ".args", fix="add args.%s" % name)
        return args[name]

    def opt(name, default=None):
        return args.get(name, default)

    def leng(v, name):
        return _num(v, name, path + ".args." + name) * scale

    def integer(v, name, minimum=None):
        x = _num(v, name, path + ".args." + name)
        if abs(x - round(x)) > 1e-9:
            raise AttaError("bad_arg", "%s must be an integer" % name,
                            path=path + ".args." + name, fix="pass a whole number")
        k = int(round(x))
        if minimum is not None and k < minimum:
            raise AttaError("bad_arg", "%s must be >= %d" % (name, minimum),
                            path=path + ".args." + name, fix="use %s >= %d" % (name, minimum))
        return k

    def vec(v, name, n=3, scaled=True):
        arr = np.asarray(v, dtype=np.float64).reshape(-1)
        if arr.shape != (n,) or not np.isfinite(arr).all():
            raise AttaError("bad_arg", "%s must be %d finite numbers" % (name, n),
                            path=path + ".args." + name, fix="pass a %d-vector" % n)
        return arr * (scale if scaled else 1.0)

    def flag(v):
        if isinstance(v, str):
            return v.strip().lower() in ("1", "true", "yes", "on")
        return bool(v)

    if "tags" in args and args["tags"] is not None:
        raw_tags = args["tags"]
        if not isinstance(raw_tags, Mapping) or any(
            not isinstance(k, str) or not k or not isinstance(v, str) or not v
            for k, v in raw_tags.items()
        ):
            raise AttaError("bad_arg", "tags must be a dict of non-empty string -> string",
                            path=path + ".args.tags", fix="use e.g. {'end': 'cap', 'start': 'base'}")

    if op == "box":
        return {"size": vec(req("size"), "size"), "center": vec(opt("center", (0, 0, 0)), "center"),
                "align": str(opt("align", "center"))}
    if op == "cylinder":
        return {"radius": leng(req("radius"), "radius"), "height": leng(req("height"), "height"),
                "center": vec(opt("center", (0, 0, 0)), "center"), "axis": str(opt("axis", "z")),
                "segments": integer(opt("segments", 64), "segments", 3),
                "caps": flag(opt("caps", True))}
    if op == "sphere":
        return {"radius": leng(req("radius"), "radius"),
                "center": vec(opt("center", (0, 0, 0)), "center"),
                "segments": integer(opt("segments", 64), "segments", 3),
                "rings": integer(opt("rings", 32), "rings", 2)}
    if op == "cone":
        return {"r_bottom": leng(req("r_bottom"), "r_bottom"),
                "r_top": leng(req("r_top"), "r_top"), "height": leng(req("height"), "height"),
                "center": vec(opt("center", (0, 0, 0)), "center"), "axis": str(opt("axis", "z")),
                "segments": integer(opt("segments", 64), "segments", 3)}
    if op == "torus":
        return {"major_radius": leng(req("major_radius"), "major_radius"),
                "minor_radius": leng(req("minor_radius"), "minor_radius"),
                "center": vec(opt("center", (0, 0, 0)), "center"), "axis": str(opt("axis", "z")),
                "seg_major": integer(opt("seg_major", 96), "seg_major", 3),
                "seg_minor": integer(opt("seg_minor", 32), "seg_minor", 3)}
    if op == "revolve":
        raw_segs = opt("segments")
        raw_sketch = opt("sketch")
        has_segs = isinstance(raw_segs, (list, tuple))
        has_sketch = raw_sketch is not None
        has_prof = opt("profile_rz") is not None
        n_sources = int(has_segs) + int(has_sketch) + int(has_prof)
        if n_sources > 1:
            raise AttaError("bad_arg", "revolve takes only one of profile_rz, segments, or sketch",
                            path=path + ".args", fix="pass exactly one profile source")
        if has_sketch:
            from . import sketch2d as _S2
            spa = integer(opt("samples_per_arc", 16), "samples_per_arc", 4)
            outer_rz, _, _ = _S2.eval_sketch_profile(raw_sketch, samples_per_arc=spa,
                                                     path=path + ".args.sketch")
            prof = np.vstack([outer_rz, outer_rz[:1]]) * float(scale)
            rev_segs = integer(opt("segments", 96), "segments", 3) if not has_segs else 96
        elif has_segs:
            loop_rz, _ = _C.eval_sketch_segments(raw_segs)
            prof = np.vstack([loop_rz, loop_rz[:1]]) * float(scale)
            rev_segs = 96
        else:
            prof = _mat(req("profile_rz"), "profile_rz", 2,
                        path + ".args.profile_rz", min_rows=2, scale=scale)
            rev_segs = integer(opt("segments", 96), "segments", 3)
        return {"profile_rz": prof,
                "segments": rev_segs,
                "axis": str(opt("axis", "z")), "caps": flag(opt("caps", True))}
    if op == "loft":
        rings = req("rings")
        if not isinstance(rings, (list, tuple)) or len(rings) < 2:
            raise AttaError("bad_arg", "rings must be a list of >= 2 rings",
                            path=path + ".args.rings", fix="pass at least two rings")
        return {"rings": [_mat(r, "rings[%d]" % i, 3, path + ".args.rings[%d]" % i,
                               min_rows=3, scale=scale) for i, r in enumerate(rings)],
                "closed_ring": flag(opt("closed_ring", True)),
                "caps": flag(opt("caps", True))}
    if op == "sweep":
        raw_sketch = opt("sketch")
        if raw_sketch is not None and opt("section_xy") is not None:
            raise AttaError("bad_arg", "sweep takes either section_xy or sketch, not both",
                            path=path + ".args", fix="omit section_xy when passing sketch")
        if raw_sketch is not None:
            from . import sketch2d as _S2
            spa = integer(opt("samples_per_arc", 16), "samples_per_arc", 4)
            outer_xy, _, _ = _S2.eval_sketch_profile(raw_sketch, samples_per_arc=spa,
                                                     path=path + ".args.sketch")
            sec_xy = outer_xy * float(scale)
        else:
            sec_xy = _mat(req("section_xy"), "section_xy", 2,
                          path + ".args.section_xy", min_rows=3, scale=scale)
        return {"section_xy": sec_xy,
                "path": _mat(req("path"), "path", 3, path + ".args.path",
                             min_rows=2, scale=scale),
                "closed": flag(opt("closed", False)),
                "twist_deg": _num(opt("twist_deg", 0.0), "twist_deg", path + ".args.twist_deg"),
                "scale_end": _num(opt("scale_end", 1.0), "scale_end", path + ".args.scale_end")}
    if op == "coons":
        edges = req("edges")
        if not isinstance(edges, (list, tuple)) or len(edges) != 4:
            raise AttaError("bad_arg", "edges must contain 4 curves",
                            path=path + ".args.edges", fix="pass (bottom,right,top,left)")
        return {"edges": [_mat(c, "edges[%d]" % i, 3, path + ".args.edges[%d]" % i,
                               min_rows=2, scale=scale) for i, c in enumerate(edges)],
                "u_samples": integer(opt("u_samples", 32), "u_samples", 2),
                "v_samples": integer(opt("v_samples", 32), "v_samples", 2),
                "flip": flag(opt("flip", False))}
    if op == "gordon":
        def family(name, minimum=2):
            v = req(name) if name in args else opt(name, [])
            if not isinstance(v, (list, tuple)) or len(v) < minimum:
                raise AttaError("bad_arg", "%s must be a list of >= %d curves" % (name, minimum),
                                path=path + ".args." + name, fix="pass at least two curves")
            return [_mat(c, "%s[%d]" % (name, i), 3, path + ".args.%s[%d]" % (name, i),
                         min_rows=2, scale=scale) for i, c in enumerate(v)]
        return {"u_curves": family("u_curves"), "v_curves": family("v_curves"),
                "u_samples": integer(opt("u_samples", 32), "u_samples", 2),
                "v_samples": integer(opt("v_samples", 32), "v_samples", 2),
                "flip": flag(opt("flip", False))}
    if op == "extrude":
        raw_holes = opt("holes_xy", [])
        if raw_holes is None:
            raw_holes = []
        if not isinstance(raw_holes, (list, tuple)):
            raise AttaError("bad_arg", "holes_xy must be a list of 2D loops",
                            path=path + ".args.holes_xy",
                            fix="pass [[[x,y],...], ...]")
        holes = [_mat(hole, "holes_xy[%d]" % i, 2,
                      path + ".args.holes_xy[%d]" % i,
                      min_rows=3, scale=scale)
                 for i, hole in enumerate(raw_holes)]
        raw_segs = opt("segments")
        raw_sketch = opt("sketch")
        has_segs = raw_segs is not None
        has_sketch = raw_sketch is not None
        has_loop = opt("loop_xy") is not None
        n_sources = int(has_segs) + int(has_sketch) + int(has_loop)
        if n_sources > 1:
            raise AttaError("bad_arg", "extrude takes only one of loop_xy, segments, or sketch",
                            path=path + ".args", fix="pass exactly one 2D profile source")
        if n_sources == 0:
            raise AttaError("bad_arg", "missing required loop_xy, segments, or sketch for extrude",
                            path=path + ".args", fix="add args.loop_xy, args.segments, or args.sketch")
        if has_sketch:
            from . import sketch2d as _S2
            spa = integer(opt("samples_per_arc", 16), "samples_per_arc", 4)
            outer_xy, sketch_holes, _ = _S2.eval_sketch_profile(
                raw_sketch, samples_per_arc=spa, path=path + ".args.sketch",
            )
            loop = outer_xy * float(scale)
            holes.extend(h * float(scale) for h in sketch_holes)
        elif has_segs:
            loop_xy, _ = _C.eval_sketch_segments(raw_segs)
            loop = loop_xy * float(scale)
        else:
            loop = _mat(req("loop_xy"), "loop_xy", 2, path + ".args.loop_xy",
                        min_rows=3, scale=scale)
        return {"loop_xy": loop,
                "height": leng(req("height"), "height"),
                "direction": vec(opt("direction", (0, 0, 1)), "direction", scaled=False),
                "caps": flag(opt("caps", True)),
                "holes_xy": holes}
    if op == "thicken":
        return {"surface": meshes[0], "thickness": leng(req("thickness"), "thickness"),
                "offset": _num(opt("offset", 0.0), "offset", path + ".args.offset")}
    if op == "lobes":
        return {"mesh": meshes[0], "count": integer(opt("count", 12), "count", 0),
                "amplitude": _num(opt("amplitude", 0.03), "amplitude", path + ".args.amplitude"),
                "phase_deg": _num(opt("phase_deg", 0.0), "phase_deg", path + ".args.phase_deg"),
                "twist_deg": _num(opt("twist_deg", 0.0), "twist_deg", path + ".args.twist_deg")}
    if op in ("union", "difference", "intersection"):
        return {"meshes": meshes}
    if op == "mirror":
        return {"mesh": meshes[0], "plane": str(opt("plane", "x"))}
    if op == "pattern_linear":
        return {"mesh": meshes[0], "count": integer(req("count"), "count", 1),
                "spacing": leng(req("spacing"), "spacing"), "axis": str(opt("axis", "x"))}
    if op == "pattern_polar":
        return {"mesh": meshes[0], "count": integer(req("count"), "count", 1),
                "axis": str(opt("axis", "z")),
                "angle_deg": _num(opt("angle_deg", 360.0), "angle_deg", path + ".args.angle_deg"),
                "center": vec(opt("center", (0, 0, 0)), "center")}
    if op == "transform":
        try:
            raw_scale = np.asarray(opt("scale", 1.0), dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise AttaError("bad_arg", "scale must be a number or a 3-vector",
                            path=path + ".args.scale", fix="use scale=1.0") from exc
        if raw_scale.ndim == 0:
            if not np.isfinite(raw_scale) or float(raw_scale) == 0.0:
                raise AttaError("bad_arg", "scale must be finite and non-zero",
                                path=path + ".args.scale", fix="use scale=1.0")
            sc = float(raw_scale)
        elif raw_scale.shape == (3,) and np.isfinite(raw_scale).all() \
                and np.all(raw_scale != 0.0):
            sc = raw_scale
        else:
            raise AttaError("bad_arg", "scale must be a non-zero number or 3-vector",
                            path=path + ".args.scale", fix="use scale=1.0")
        return {"mesh": meshes[0],
                "translate": vec(opt("translate", (0, 0, 0)), "translate"),
                "rotate_deg": vec(opt("rotate_deg", (0, 0, 0)), "rotate_deg", scaled=False),
                "scale": sc, "pivot": vec(opt("pivot", (0, 0, 0)), "pivot")}
    extra_prepare = _EXTRA_OPS.get(op)
    if extra_prepare is not None:
        return _prepare_extra(op, args, path, scale, meshes)
    raise AttaError("unknown_feature", "unknown feature op %r" % op, path=path + ".op",
                    fix="use one of: " + ", ".join(sorted(FEATURE_OPS)))


def _prepare_extra(op, args, path, scale, meshes=()):
    """Validate/coerce arguments for an op contributed by a family module.

    An op may declare ``lengths``/``vectors``/``ints`` in its spec to get the
    same unit scaling and validation as the built-ins; anything else is passed
    through as-is.  A callable attached as ``fn.prepare`` takes full control
    (it receives ``(args, scale, path)`` and must return the keyword dict).
    """
    spec = FEATURE_OPS[op]
    fn = _EXTRA_OPS[op]
    allowed = set(spec["required"]) | set(spec["optional"])
    for key in args:
        if key not in allowed:
            raise AttaError("bad_arg", "unexpected arg %r for %s" % (key, op),
                            path=path + ".args." + str(key),
                            fix="allowed args: " + (", ".join(sorted(allowed)) or "none"))
    for name in spec["required"]:
        if name not in args:
            raise AttaError("bad_arg", "missing required arg %r for %s" % (name, op),
                            path=path + ".args", fix="add args.%s" % name)
    custom = getattr(fn, "prepare", None)
    if custom is not None:
        out = custom(dict(args), scale, path)
        # A custom prepare owns argument coercion but not graph wiring: the
        # wired input is injected here so an arity>=1 op can never silently
        # ignore its input mesh (this bit every custom prepare that forgot it).
        if FEATURE_OPS[op].get("min_inputs") is not None:
            if meshes:
                out.setdefault("meshes", list(meshes))
            elif "meshes" not in out:
                raise AttaError("bad_arg", "%s needs input meshes" % op,
                                path=path + ".inputs",
                                fix="pass inputs=[\"<id>\", ...]")
        elif int(FEATURE_OPS[op]["arity"]) >= 1:
            if meshes:
                out.setdefault("mesh", meshes[0])
            elif "mesh" not in out:
                raise AttaError("bad_arg", "%s needs an input mesh" % op,
                                path=path + ".inputs",
                                fix="pass inputs=[\"<id>\"]")
        return out

    lengths = set(spec.get("lengths") or ())
    vectors = set(spec.get("vectors") or ())
    ints = set(spec.get("ints") or ())
    required = set(spec.get("required") or ())
    out = {}
    for key, value in args.items():
        where = path + ".args." + str(key)
        if value is None and key not in required:
            out[key] = None
            continue
        if key in lengths:
            out[key] = _num(value, key, where) * scale
        elif key in vectors:
            arr = np.asarray(value, dtype=np.float64).reshape(-1)
            if not np.isfinite(arr).all():
                raise AttaError("bad_arg", "%s contains NaN or Inf" % key, path=where,
                                fix="pass finite coordinates")
            out[key] = arr * scale
        elif key in ints:
            x = _num(value, key, where)
            if abs(x - round(x)) > 1e-9:
                raise AttaError("bad_arg", "%s must be an integer" % key, path=where,
                                fix="pass a whole number")
            out[key] = int(round(x))
        else:
            out[key] = value
    # arity>=1 ops always receive their wired input, exactly as the built-ins
    # do by hand.  Without this an extra op silently ignores its input mesh.
    if FEATURE_OPS[op].get("min_inputs") is not None:
        if not meshes:
            raise AttaError("bad_arg", "%s needs input meshes" % op, path=path + ".inputs",
                            fix="pass inputs=[\"<id>\", ...]")
        out["meshes"] = list(meshes)
    elif int(FEATURE_OPS[op]["arity"]) >= 1 and meshes:
        out["mesh"] = meshes[0]
    elif int(FEATURE_OPS[op]["arity"]) >= 1:
        raise AttaError("bad_arg", "%s needs an input mesh" % op, path=path + ".inputs",
                        fix="pass inputs=[\"<id>\"]")
    return out


def _apply(op, p):
    if op == "box":
        return _P.box(**p)
    if op == "cylinder":
        return _P.cylinder(**p)
    if op == "sphere":
        return _P.sphere(**p)
    if op == "cone":
        return _P.cone(**p)
    if op == "torus":
        return _P.torus(**p)
    if op == "revolve":
        return _S.revolve(**p)
    if op == "loft":
        return _S.loft(**p)
    if op == "sweep":
        return _S.sweep(**p)
    if op == "coons":
        return _S.coons(**p)
    if op == "gordon":
        return _S.gordon(**p)
    if op == "extrude":
        return _S.extrude(**p)
    if op == "thicken":
        return _S.thicken(**p)
    if op == "lobes":
        return _S.lobes(**p)
    if op in ("union", "difference", "intersection"):
        meshes = p["meshes"]
        out = meshes[0]
        for other in meshes[1:]:
            out = _B.boolean(out, other, op)
        return out
    if op == "mirror":
        return _B.mirror(**p)
    if op == "pattern_linear":
        return _B.pattern_linear(**p)
    if op == "pattern_polar":
        return _B.pattern_polar(**p)
    if op == "transform":
        return p["mesh"].transform(translate=p["translate"], rotate_deg=p["rotate_deg"],
                                   scale=p["scale"], pivot=p["pivot"])
    ensure_op(op)
    fn = _EXTRA_OPS.get(op)
    if fn is not None:
        return fn(**p)
    raise AttaError("unknown_feature", "unknown feature op %r" % op, path="features.op",
                    fix="use one of: " + ", ".join(sorted(FEATURE_OPS)))


# ---------------------------------------------------------------- evaluate

def _snapshot(mesh):
    return Mesh(mesh.verts.copy(), mesh.faces.copy(), copy.deepcopy(mesh.meta))


class _DagCache:
    max_entries = 256
    max_bytes = 128 * 1024 * 1024

    def __init__(self):
        self.lock = threading.RLock()
        self.entries = OrderedDict()
        self.hits = self.misses = self.bytes = 0

    def get(self, key):
        with self.lock:
            entry = self.entries.get(key)
            if entry is None:
                self.misses += 1
                return None
            self.entries.move_to_end(key)
            self.hits += 1
        # Entries are private and immutable. Copy outside the lock.
        return _snapshot(entry[0]), entry[1]

    def put(self, key, mesh, signature, providers):
        size = mesh.verts.nbytes + mesh.faces.nbytes
        if size > self.max_bytes:
            return
        snapshot = _snapshot(mesh)
        with self.lock:
            if key in self.entries:  # concurrent miss
                return
            # Keep callables alive so their ids cannot be recycled on reload.
            self.entries[key] = snapshot, signature, providers, size
            self.bytes += size
            while len(self.entries) > self.max_entries or self.bytes > self.max_bytes:
                self.bytes -= self.entries.popitem(last=False)[1][-1]


_DAG_CACHE = _DagCache()


def clear_dag_cache(include_disk: bool = False) -> None:
    """Discard RAM snapshots and reset local counters. Keep disk data by default."""
    with _DAG_CACHE.lock:
        _DAG_CACHE.entries.clear()
        _DAG_CACHE.hits = _DAG_CACHE.misses = _DAG_CACHE.bytes = 0
    _dag_cache.disk_cache().clear(files=include_disk)


def clear_disk_dag_cache() -> None:
    """Clear this workspace's disk entries and disk counters, retaining L1."""
    _dag_cache.disk_cache().clear(files=True)


class _CacheStats(dict):
    """Keep equality with complete L1 snapshots from the original stats API."""

    def __eq__(self, other):
        if isinstance(other, dict) and other.keys() == {"hits", "misses", "entries", "bytes", "max_entries"}:
            return all(self[k] == v for k, v in other.items())
        return super().__eq__(other)

    def __ne__(self, other):
        return not self == other


def dag_cache_stats() -> dict[str, int | bool]:
    """Report local reuse counters and current RAM and shared disk occupancy."""
    with _DAG_CACHE.lock:
        stats = _CacheStats(hits=_DAG_CACHE.hits, misses=_DAG_CACHE.misses,
                            entries=len(_DAG_CACHE.entries), bytes=_DAG_CACHE.bytes,
                            max_entries=_DAG_CACHE.max_entries)
    stats.update(_dag_cache.disk_cache().stats())
    return stats


def _boolean_providers():
    return _B.boolean, _B._run, _B.difference, _B.union


def _extra_core():
    return (_prepare, _apply, _prepare_extra, _P.cylinder, _P.box, _S.extrude, *_boolean_providers())


def _providers(op):
    """Track live dispatch targets without importing optional providers."""
    common = (_prepare, _apply)
    if op == "brep:mesh":
        brep = sys.modules[__package__ + ".brep"]
        return (_resolve, _prepare, brep._require, brep.mesh_graph, brep.build_graph,
                brep._build_graph, brep.select_edges, brep.tessellate, brep._tessellate)
    if op.startswith("repeat:"):
        return (_combine_meshes, sys.modules[Mesh.__module__].concat, *_boolean_providers())
    if op in ("union", "difference", "intersection"):
        return common + _boolean_providers()
    if op == "transform":
        return common + (Mesh.transform, sys.modules[Mesh.__module__].transform)
    if op in _LAZY_OP_PROVIDERS:
        extra = _EXTRA_OPS.get(op)
        module = sys.modules.get(_LAZY_OP_PROVIDERS[op][0])
        return _extra_core() + (module, extra, getattr(extra, "prepare", None))
    if op in ("extrude", "revolve", "sweep"):
        return common + (getattr(_S, op), _C.eval_sketch_segments, *_boolean_providers())
    return common + (getattr(_P, op, None), getattr(_S, op, None), getattr(_B, op, None))


def _graph_closure(rows, index, output):
    """Validate the reachable DAG before dispatching an optional exact backend."""
    if output not in index:
        raise AttaError("unknown_input", "output %r is not a feature id" % output,
                        path="output", fix="use one of: " + ", ".join(index))
    visited, active = set(), set()
    # Iterative traversal also avoids Python recursion for a long CAD chain.
    pending = [(output, False)]
    while pending:
        fid, leaving = pending.pop()
        if leaving:
            active.remove(fid)
            visited.add(fid)
            continue
        if fid in visited:
            continue
        if fid in active:
            raise AttaError("cycle", "feature graph has a cycle at %r" % fid,
                            path="features[%d].inputs" % index[fid],
                            fix="remove a dependency so the graph is acyclic")
        row = rows[index[fid]]
        path = "features[%d]" % index[fid]
        op = str(row.get("op", "")).lower()
        ensure_op(op)
        entry = FEATURE_OPS.get(op)
        if entry is None:
            raise AttaError("unknown_feature", "unknown feature op %r" % op,
                            path=path + ".op", fix="use a registered feature op")
        inputs = row.get("inputs", [])
        if not isinstance(inputs, (list, tuple)):
            raise AttaError("bad_arg", "inputs must be an array", path=path + ".inputs",
                            fix="pass a list of feature ids")
        arity = int(entry["arity"])
        min_inputs = entry.get("min_inputs")
        if min_inputs is not None:
            if len(inputs) < min_inputs:
                raise AttaError("bad_arg", "%s has incorrect input count" % op,
                                path=path + ".inputs",
                                fix="use at least %d input(s)" % min_inputs)
        elif (arity < 2 and len(inputs) != arity) or (arity == 2 and len(inputs) < 2):
            raise AttaError("bad_arg", "%s has incorrect input count" % op,
                            path=path + ".inputs", fix="use %s inputs" % (
                                "at least two" if arity == 2 else str(arity)))
        args = row.get("args", {})
        if not isinstance(args, dict):
            raise AttaError("bad_arg", "args must be an object", path=path + ".args",
                            fix="pass a dict of arguments")
        allowed = set(entry["required"]) | set(entry["optional"])
        unexpected = set(args) - allowed
        missing = set(entry["required"]) - set(args)
        if unexpected or missing:
            raise AttaError("bad_arg", "invalid arguments for %s" % op,
                            path=path + ".args",
                            fix="required: %s; allowed: %s" % (
                                ", ".join(entry["required"]), ", ".join(sorted(allowed))))
        for name in inputs:
            if not isinstance(name, str) or name not in index:
                raise AttaError("unknown_input", "unknown input %r" % name,
                                path=path + ".inputs", fix="use an existing feature id")
        active.add(fid)
        pending.append((fid, True))
        pending.extend((name, False) for name in reversed(inputs))
    return visited


def _eval_vars(raw_vars, base_scope: dict) -> dict:
    """Evaluate derived variables into a new scope dict (dependency-order safe)."""
    scope = dict(base_scope)
    if not raw_vars:
        return scope
    if isinstance(raw_vars, Mapping):
        items = [(str(k), v) for k, v in raw_vars.items()]
    elif isinstance(raw_vars, (list, tuple)):
        items = []
        for idx, entry in enumerate(raw_vars):
            if not isinstance(entry, Mapping) or "name" not in entry or "expr" not in entry:
                raise AttaError("bad_arg", "vars[%d] must have name and expr" % idx,
                                path="vars[%d]" % idx, fix='use {"name": "r", "expr": "d/2"}')
            items.append((str(entry["name"]), entry["expr"]))
    else:
        raise AttaError("bad_arg", "vars must be a dict or list of {name, expr}",
                        path="vars", fix='use {"r_in": "r_out - wall"}')

    pending = list(items)
    for _pass in range(len(items) + 1):
        if not pending:
            break
        next_pending = []
        progressed = False
        last_err = None
        for key, expr in pending:
            where = "vars." + key
            try:
                if isinstance(expr, str):
                    val = _eval_expr(expr, scope, where, allow_bool=True)
                else:
                    val = _resolve(expr, scope, where)
                scope[key] = val
                progressed = True
            except AttaError as exc:
                if exc.code == "bad_arg" and "unknown name" in exc.message:
                    next_pending.append((key, expr))
                    last_err = exc
                else:
                    raise
        if not next_pending:
            break
        if not progressed:
            raise last_err if last_err is not None else AttaError(
                "cycle", "cyclic or unresolved graph vars: " + ", ".join(k for k, _ in next_pending),
                path="vars", fix="check variable references and break any cycle")
        pending = next_pending
    return scope


def _eval_when(cond, scope: dict, path: str) -> bool:
    if cond is None:
        return True
    if isinstance(cond, bool):
        return cond
    if isinstance(cond, (int, float)):
        return bool(cond)
    if isinstance(cond, Mapping) and "$expr" in cond:
        return bool(_eval_expr(cond["$expr"], scope, path, allow_bool=True))
    if isinstance(cond, Mapping) and "$param" in cond:
        return bool(_resolve(cond, scope, path))
    if isinstance(cond, str):
        return bool(_eval_expr(cond, scope, path, allow_bool=True))
    return bool(cond)


def _expand_repeat(rep, scope: dict, path: str) -> tuple[str, list, str]:
    """Return ``(var_name, values_list, combine_mode)`` for a ``repeat`` block."""
    if not isinstance(rep, Mapping):
        raise AttaError("bad_arg", "repeat must be an object", path=path,
                        fix='use {"var": "i", "count": 4, "combine": "union"}')
    var_name = str(rep.get("var") or "i")
    combine = str(rep.get("combine") or "union").strip().lower()
    if combine not in ("union", "concat", "difference"):
        raise AttaError("bad_arg", "repeat.combine must be union, concat, or difference",
                        path=path + ".combine", fix="use 'union'")
    if "values" in rep and rep["values"] is not None:
        raw_vals = rep["values"]
        if isinstance(raw_vals, str):
            vals = _eval_expr(raw_vals, scope, path + ".values", allow_bool=True)
        else:
            vals = _resolve(raw_vals, scope, path + ".values")
        if not isinstance(vals, (list, tuple)):
            raise AttaError("bad_arg", "repeat.values must evaluate to a list",
                            path=path + ".values", fix="pass a list or expression returning a list")
        if len(vals) > _MAX_COMP_ITEMS:
            raise AttaError("bad_arg", "repeat.values exceeds limit %d" % _MAX_COMP_ITEMS,
                            path=path + ".values", fix="reduce iteration count")
        return var_name, list(vals), combine
    if "count" not in rep:
        raise AttaError("bad_arg", "repeat needs 'count' or 'values'", path=path,
                        fix='pass {"var": "i", "count": 4}')
    raw_cnt = rep["count"]
    cnt_val = _eval_expr(raw_cnt, scope, path + ".count", allow_bool=False) \
        if isinstance(raw_cnt, str) else _resolve(raw_cnt, scope, path + ".count")
    cnt = int(round(_num(cnt_val, "count", path + ".count")))
    if cnt < 0 or cnt > _MAX_COMP_ITEMS:
        raise AttaError("bad_arg", "repeat.count must be in 0..%d" % _MAX_COMP_ITEMS,
                        path=path + ".count", fix="use a reasonable non-negative count")
    raw_start = rep.get("start", 0)
    raw_step = rep.get("step", 1)
    start_val = _eval_expr(raw_start, scope, path + ".start") \
        if isinstance(raw_start, str) else _resolve(raw_start, scope, path + ".start")
    step_val = _eval_expr(raw_step, scope, path + ".step") \
        if isinstance(raw_step, str) else _resolve(raw_step, scope, path + ".step")
    start_f = _num(start_val, "start", path + ".start")
    step_f = _num(step_val, "step", path + ".step")
    vals = []
    for k in range(cnt):
        v = start_f + k * step_f
        vals.append(int(round(v)) if abs(v - round(v)) < 1e-9 else float(v))
    return var_name, vals, combine


def _combine_meshes(meshes: list[Mesh], mode: str, base_mesh: Mesh | None = None) -> Mesh | None:
    valid = [m for m in meshes if m is not None]
    if mode == "difference":
        if base_mesh is None:
            return None
        out = base_mesh
        for cutter in valid:
            out = _B.difference(out, cutter)
        return out
    if not valid:
        return None
    if len(valid) == 1:
        return valid[0]
    if mode == "concat":
        from .mesh import concat as _concat
        return _concat(valid)
    out = valid[0]
    for other in valid[1:]:
        out = _B.union(out, other)
    return out


# Capture only already-imported functions. Lazy registrations finish attaching
# their preparation hooks after register_op returns.
_ORIGINAL_PROVIDERS = {
    op: _providers(op) for op in (*_BUILTIN_OPS, "repeat:concat", "repeat:union", "repeat:difference")
}
_EXTRA_CORE = _extra_core()
_ORIGINAL_PREPARE = {}
_BREP_CORE = (_resolve, _prepare)


def _disk_eligible(op, providers):
    """A patch or reload must never read or populate the shipped kernels' CAS."""
    if op == "brep:mesh":
        # OCCT enters only on an exact graph. Don't load it to populate the
        # registry, or treat an already-patched dispatch target as original.
        if any(getattr(fn, "__module__", None) != __package__ + ".brep" for fn in providers[2:]):
            return False
        expected = _ORIGINAL_PROVIDERS.setdefault(op, _BREP_CORE + providers[2:])
    elif op in _LAZY_OP_PROVIDERS:
        module, fn, prepare = providers[-3:]
        registered = _ORIGINAL_EXTRAS.get(op)
        if registered is None or module is not registered[0] or fn is not registered[1]:
            return False
        if prepare is not None and getattr(prepare, "__module__", None) != module.__name__:
            return False
        if _ORIGINAL_PREPARE.setdefault(op, prepare) is not prepare:
            return False
        expected = _EXTRA_CORE
        providers = providers[:-3]
    else:
        expected = _ORIGINAL_PROVIDERS.get(op, ())
    return len(providers) == len(expected) and all(a is b for a, b in zip(providers, expected))


def evaluate(features, params=None, units="mm", output=None, *,
             vars=None, macros=None, _prebound_meshes=None, use_cache: bool = True) -> Mesh:
    """Evaluate a declarative feature DAG and return the output mesh in metres.

    Set ``use_cache=False`` to bypass both cache levels, including macro bodies.

    Supports:
    * ``params`` — numeric/string/bool inputs referenced via ``{"$param": ...}`` or ``{"$expr": ...}``.
    * ``vars`` — ordered derived variables evaluated sequentially over ``params``.
    * ``macros`` — reusable parameterized sub-graph definitions invoked via ``op="macro"``.
    * ``when`` — per-feature conditional guard (skips generators; passes through unary modifiers).
    * ``repeat`` — declarative parametric loops (``var``, ``count``/``start``/``step`` or ``values``, ``combine``).
    """
    scale = _UNIT.get(str(units).lower())
    if scale is None:
        raise AttaError("bad_arg", "units must be mm, cm, m or in", path="units",
                        fix="use units='mm'")
    if not isinstance(features, (list, tuple)) or len(features) == 0:
        raise AttaError("bad_arg", "features must be a non-empty list", path="features",
                        fix="add at least one feature row")
    rows, index = [], {}
    for i, row in enumerate(features):
        if not isinstance(row, dict):
            raise AttaError("bad_arg", "feature row must be an object", path="features[%d]" % i,
                            fix='use {"id": "...", "op": "..."}')
        fid = row.get("id")
        if not isinstance(fid, str) or not fid:
            raise AttaError("bad_arg", "feature id must be a non-empty string",
                            path="features[%d].id" % i, fix="give the row a unique id")
        if fid in index:
            raise AttaError("duplicate_id", "feature id %r is used twice" % fid,
                            path="features[%d].id" % i, fix="rename one of the duplicate ids")
        index[fid] = i
        rows.append(row)

    base_scope = _eval_vars(vars, dict(params or {}))
    macros_map = dict(macros or {})

    memo: dict[str, Mesh | None] = dict(_prebound_meshes or {})
    state: dict[str, int] = {k: 2 for k in memo}

    # Only this evaluation owns these mesh identities. Prebound meshes and
    # macro outputs enter via their actual bytes, never a previous run's id.
    signatures = {}

    def signature(mesh):
        if id(mesh) not in signatures:
            signatures[id(mesh)] = _dag_cache.mesh_digest(mesh)
        return signatures[id(mesh)]

    def cached(op, args, inputs, compute):
        providers = _providers(op)
        try:
            content = _dag_cache.node_key(op, args, scale, [signature(m) for m in inputs])
        except (TypeError, ValueError, OverflowError, RecursionError):
            return compute()
        # Provider identities belong exclusively to the process-local key.
        key = content, tuple(map(id, providers))
        hit = _DAG_CACHE.get(key)
        disk = None
        if hit is None and _disk_eligible(op, providers):
            disk = _dag_cache.disk_cache()
            hit = disk.get(content)
            if hit is not None:
                _DAG_CACHE.put(key, *hit, providers)
        if hit is not None:
            result, digest = hit
            signatures[id(result)] = digest
            return result
        result = compute()
        if isinstance(result, Mesh):
            try:
                digest = signature(result)
                _DAG_CACHE.put(key, result, digest, providers)
                if disk is not None:
                    disk.put(content, result, digest)
            except (TypeError, ValueError, OverflowError, RecursionError):
                pass  # Opaque metadata must never prevent evaluation.
        return result

    # OCCT needs the complete reachable construction, including edge history.
    # Cache its final tessellation as one node, never intermediate solid handles.
    has_dynamic = bool(vars or macros_map or any(
        ("when" in r or "repeat" in r or str(r.get("op", "")).lower() == "macro")
        for r in rows
    ))
    if not has_dynamic and any(str(row.get("op", "")).lower() in ("fillet", "chamfer") for row in rows):
        out_id = rows[-1]["id"] if output is None else str(output)
        reachable = _graph_closure(rows, index, out_id)
        if any(str(rows[index[fid]].get("op", "")).lower() in ("fillet", "chamfer")
               for fid in reachable):
            from . import brep
            closure = [row for row in rows if row["id"] in reachable]

            def exact():
                return brep.mesh_graph(closure, params=base_scope, units=units, output=out_id)

            if use_cache:
                # Require the analytic backend even on a hit. Keep its version
                # and mesh budget in the key, alongside resolved feature args.
                backend = brep._require()
                try:
                    resolved = [dict(row, args=_resolve(dict(row.get("args") or {}), base_scope,
                                                        "features.%s.args" % row["id"])) for row in closure]
                except (AttaError, TypeError, ValueError, OverflowError, RecursionError):
                    mesh = exact()  # Preserve the backend's validation order and errors.
                else:
                    args = dict(features=resolved, output=out_id, max_triangles=brep.MAX_TRIANGLES,
                                build123d=getattr(backend, "__version__", None),
                                occt=getattr(sys.modules.get("OCP"), "__version__", None))
                    mesh = cached("brep:mesh", args, [], exact)
            else:
                mesh = exact()
            mesh.meta.update({"features": list(index), "output": out_id})
            return mesh

    def _run_single(op: str, row: dict, idx: int, meshes: list, scope: dict) -> Mesh | None:
        if "when" in row and row["when"] is not None:
            if not _eval_when(row["when"], scope, "features[%d].when" % idx):
                # Unary modifiers pass their input mesh through unchanged when disabled
                if len(meshes) == 1 and op not in ("union", "difference", "intersection"):
                    return meshes[0]
                return None

        args = row.get("args", {})
        if not isinstance(args, dict):
            raise AttaError("bad_arg", "args must be an object",
                            path="features[%d].args" % idx, fix="pass a dict of arguments")
        resolved = _resolve(args, scope, "features[%d].args" % idx)

        if op == "macro":
            seed_ref = resolved.get("seed")
            mname = str(resolved.get("name") or "")
            if seed_ref:
                from . import seeds as _seeds
                mdef = _seeds.sprout(str(seed_ref))["macro"]
            else:
                if not mname or mname not in macros_map:
                    raise AttaError("unknown_macro", "unknown macro %r" % mname,
                                    path="features[%d].args.name" % idx,
                                    fix="available macros: " + (", ".join(sorted(macros_map)) or "(none)"))
                mdef = macros_map[mname]
                if isinstance(mdef, Mapping) and "$seed" in mdef:
                    from . import seeds as _seeds
                    base_sp = _seeds.sprout(str(mdef["$seed"]), params=mdef.get("params"))
                    mdef = base_sp["macro"]
            m_params = dict(mdef.get("params") or {})
            # Resolve default macro params in outer scope first, then override with call args.params
            m_params = _resolve(m_params, scope, "macros.%s.params" % (mname or "seed"))
            call_params = resolved.get("params") or {}
            if not isinstance(call_params, Mapping):
                raise AttaError("bad_arg", "macro args.params must be an object",
                                path="features[%d].args.params" % idx, fix="pass a dict")
            m_params.update(call_params)
            prebound = {}
            if len(meshes) == 1 and meshes[0] is not None:
                prebound["$input"] = meshes[0]
            sub_macros = dict(macros_map)
            if isinstance(mdef.get("macros"), Mapping):
                sub_macros.update(mdef["macros"])
            return evaluate(
                mdef.get("features") or [],
                params=m_params,
                units=mdef.get("units") or units,
                output=mdef.get("output"),
                vars=mdef.get("vars"),
                macros=sub_macros,
                _prebound_meshes=prebound, use_cache=use_cache,
            )

        # Graceful handling of skipped (`None`) inputs in booleans & unary ops
        if op in ("union", "weld_union"):
            valid = [m for m in meshes if m is not None]
            if not valid:
                return None
            if len(valid) == 1:
                return valid[0]
            meshes = valid
        elif op == "difference":
            if not meshes or meshes[0] is None:
                return None
            cutters = [m for m in meshes[1:] if m is not None]
            if not cutters:
                return meshes[0]
            meshes = [meshes[0]] + cutters
        elif op == "intersection":
            valid = [m for m in meshes if m is not None]
            if not valid:
                return None
            if len(valid) == 1:
                return valid[0]
            meshes = valid
        elif any(m is None for m in meshes):
            return None

        def compute():
            prepared = _prepare(op, resolved, meshes, scale, "features[%d]" % idx)
            return _apply(op, prepared)

        try:
            # Third-party registrations may be stateful. Only reuse known
            # providers, whose random streams (if any) are seeded by args.
            if use_cache and (op in _BUILTIN_OPS or op in _LAZY_OP_PROVIDERS):
                return cached(op, resolved, meshes, compute)
            signatures.clear()
            return compute()
        except AttaError as exc:
            if exc.path and exc.path.startswith("features["):
                raise
            raise AttaError(exc.code, exc.message,
                            path="features[%d]" % idx + ("." + exc.path if exc.path else ""),
                            fix=exc.fix, details=exc.details, severity=exc.severity)

    def ev(fid, stack):
        if fid in memo:
            return memo[fid]
        # Support indexed reference to repeated feature: "rib[2]"
        if "[" in fid and fid.endswith("]") and fid not in index:
            base_id = fid[:fid.index("[")]
            if base_id in index:
                ev(base_id, stack)
                if fid in memo:
                    return memo[fid]
        if state.get(fid) == 1:
            cycle = stack[stack.index(fid):] + [fid]
            raise AttaError("cycle", "feature graph has a cycle: " + " -> ".join(cycle),
                            path="features[%d].inputs" % index[fid],
                            fix="remove one dependency so the graph is acyclic")
        i = index[fid]
        state[fid] = 1
        row = rows[i]
        op = str(row.get("op", "")).lower()
        ensure_op(op)
        spec = FEATURE_OPS.get(op)
        if spec is None:
            raise AttaError("unknown_feature", "unknown feature op %r" % op,
                            path="features[%d].op" % i,
                            fix="use one of: " + ", ".join(sorted(FEATURE_OPS)))
        inputs = row.get("inputs", [])
        if not isinstance(inputs, (list, tuple)):
            raise AttaError("bad_arg", "inputs must be a list of feature ids",
                            path="features[%d].inputs" % i, fix="pass a list of ids")
        arity = int(spec["arity"])
        min_inputs = spec.get("min_inputs")
        has_repeat_diff = (isinstance(row.get("repeat"), Mapping)
                           and str(row["repeat"].get("combine") or "").lower() == "difference")
        if op == "macro":
            if len(inputs) > 1:
                raise AttaError("bad_arg", "macro takes 0 or 1 input mesh",
                                path="features[%d].inputs" % i, fix="pass [] or [\"base\"]")
        elif has_repeat_diff and len(inputs) == 1 and arity == 0:
            pass  # repeat with combine="difference" subtracts generated items from inputs[0]
        elif min_inputs is not None:
            if len(inputs) < min_inputs:
                raise AttaError("bad_arg", "%s needs at least %d input(s)" % (op, min_inputs),
                                path="features[%d].inputs" % i,
                                fix="pass inputs=[\"<id>\", ...]")
        elif arity == 0 and len(inputs) != 0:
            raise AttaError("bad_arg", "%s takes no inputs" % op, path="features[%d].inputs" % i,
                            fix="remove inputs")
        elif arity == 1 and len(inputs) != 1:
            raise AttaError("bad_arg", "%s needs exactly one input" % op,
                            path="features[%d].inputs" % i, fix="pass inputs=[\"<id>\"]")
        elif arity == 2 and len(inputs) < 2:
            raise AttaError("bad_arg", "%s needs at least two inputs" % op,
                            path="features[%d].inputs" % i,
                            fix="pass inputs=[\"<id>\", \"<id>\"]")
        for j, name in enumerate(inputs):
            if not isinstance(name, str):
                raise AttaError("unknown_input", "feature %r has non-string input" % fid,
                                path="features[%d].inputs[%d]" % (i, j), fix="pass feature id strings")
            base_ref = name[:name.index("[")] if ("[" in name and name.endswith("]")) else name
            if name not in index and name not in memo and base_ref not in index:
                raise AttaError("unknown_input", "feature %r references unknown input %r"
                                % (fid, name), path="features[%d].inputs[%d]" % (i, j),
                                fix="available ids: " + ", ".join(index))
        meshes = [ev(str(name), stack + [fid]) for name in inputs]

        if "repeat" in row and row["repeat"] is not None:
            var_name, vals, combine = _expand_repeat(row["repeat"], base_scope, "features[%d].repeat" % i)
            base_mesh = meshes[0] if (combine == "difference" and len(meshes) == 1 and arity == 0) else None
            iter_inputs = [] if base_mesh is not None else meshes
            # Sequential modifier repeat (e.g. hole/slot_cut repeated on an input mesh)
            is_seq_modifier = (arity == 1 and len(iter_inputs) == 1 and combine != "concat")
            if is_seq_modifier:
                acc = iter_inputs[0]
                n_vals = len(vals)
                for k, val in enumerate(vals):
                    sub_scope = dict(base_scope)
                    sub_scope[var_name] = val
                    sub_scope[var_name + "_idx"] = k
                    sub_scope[var_name + "_norm"] = (k / max(1, n_vals - 1)) if n_vals > 1 else 0.0
                    acc = _run_single(op, row, i, [acc], sub_scope)
                    memo[f"{fid}[{k}]"] = acc
                out = acc
            else:
                produced = []
                n_vals = len(vals)
                for k, val in enumerate(vals):
                    sub_scope = dict(base_scope)
                    sub_scope[var_name] = val
                    sub_scope[var_name + "_idx"] = k
                    sub_scope[var_name + "_norm"] = (k / max(1, n_vals - 1)) if n_vals > 1 else 0.0
                    item_mesh = _run_single(op, row, i, iter_inputs, sub_scope)
                    memo[f"{fid}[{k}]"] = item_mesh
                    if item_mesh is not None:
                        produced.append(item_mesh)

                def combine_items():
                    return _combine_meshes(produced, combine, base_mesh=base_mesh)

                if use_cache and produced and (base_mesh is not None or len(produced) > 1):
                    operands = ([base_mesh] if base_mesh is not None else []) + produced
                    out = cached("repeat:" + combine, {}, operands, combine_items)
                else:
                    out = combine_items()
        else:
            out = _run_single(op, row, i, meshes, base_scope)

        state[fid] = 2
        memo[fid] = out
        return out

    if output is None:
        out_id = rows[-1]["id"]
    else:
        out_id = str(output)
        if out_id not in index:
            raise AttaError("unknown_input", "output %r is not a feature id" % out_id,
                            path="output", fix="use one of: " + ", ".join(index))
    mesh = ev(out_id, [])
    if mesh is None:
        raise AttaError("empty_graph_output",
                        "output feature %r evaluated to empty (disabled by when/repeat)" % out_id,
                        path="output", fix="ensure output feature produces a non-empty mesh")
    mesh = _snapshot(mesh)
    mesh.meta["features"] = list(index)
    mesh.meta["output"] = out_id
    return mesh
