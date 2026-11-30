# -*- coding: utf-8 -*-
"""Multi-part assembly: parts, ports, mates, DOF, collision and a receipt.

The kernel is deliberately mesh-native.  A part is any recipe/graph that
produces a closed mesh; a *port* is a local frame (origin, axis, normal,
optional explicit x_axis, radius) that a mate can reference.  Ports can be
declared in the spec or derived from the part's bounding box.  A part's attach
initializes a deterministic frame-to-frame pose before mate solving; it is
neither a mate nor a proof of clearance or manufacturability.

Mates are residual equations in SE(3).  The solver is a damped non-linear
least-squares (``scipy.optimize.least_squares``) over the free parts' six pose
variables, with a weak prior that keeps under-constrained assemblies near
their initial transforms.  Translation residuals are in metres; rotational
residuals are multiplied by a characteristic length so both are comparable.

The receipt reports:

* per-mate residual and which mates conflict,
* the Jacobian rank, remaining degrees of freedom, redundant rows and
  per-part local mobility,
* AABB broadphase pairs, exact boolean interference, and sampled clearance,
* per-part and whole-assembly metrics.

Nothing here fabricates a measurement: every collision/clearance number comes
from ``atta.probe`` on the actual transformed meshes.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from . import features, metrology, probe, recipes, state
from . import verify as verifymod
from .errors import AttaError
from .mesh import Mesh, concat, transform

MATE_TYPES = (
    "coincident", "concentric", "axis", "plane", "distance", "angle",
    "tangent", "gear", "insert", "parallel", "perpendicular", "lock",
    "point_on_plane",
    "hinge", "slider", "ball_joint", "cylindrical", "slot", "screw",
    "rack_pinion",
)

_DEFAULT_MATE_PORTS = {
    "concentric": ("axis_z", "axis_z"),
    "axis": ("axis_z", "axis_z"),
    "insert": ("axis_z", "axis_z"),
    "plane": ("face_z-", "face_z+"),
    "coincident": ("center", "center"),
    "distance": ("center", "center"),
    "angle": ("axis_z", "axis_z"),
    "tangent": ("center", "center"),
    "gear": ("axis_z", "axis_z"),
    "parallel": ("axis_z", "axis_z"),
    "perpendicular": ("axis_z", "axis_z"),
    "lock": ("center", "center"),
    "point_on_plane": ("center", "center"),
    "hinge": ("axis_z", "axis_z"),
    "slider": ("axis_z", "axis_z"),
    "ball_joint": ("center", "center"),
    "cylindrical": ("axis_z", "axis_z"),
    "slot": ("center", "center"),
    "screw": ("axis_z", "axis_z"),
    "rack_pinion": ("axis_z", "axis_z"),
}

_TRAVEL_M = 0.5          # free parts may move ±500 mm from their initial pose
_ROT_LIMIT = math.pi     # and rotate a half turn
_PRIOR_T = 1e-6          # metres
_PRIOR_R = 1e-6          # radians


# --------------------------------------------------------------------- math

def euler_xyz_matrix(deg) -> np.ndarray:
    """Rz @ Ry @ Rx, matching ``atta.mesh.transform``."""
    rx, ry, rz = (math.radians(float(x)) for x in (deg or (0.0, 0.0, 0.0)))
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    mx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    my = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    mz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return mz @ my @ mx


def rotvec_matrix(rv) -> np.ndarray:
    """Rodrigues exponential map."""
    rv = np.asarray(rv, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(rv))
    if theta < 1e-12:
        return np.eye(3)
    k = rv / theta
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(theta) * kx + (1.0 - math.cos(theta)) * (kx @ kx)


def matrix_rotvec(R) -> np.ndarray:
    """Inverse exponential map, stable through scipy when available."""
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    try:
        from scipy.spatial.transform import Rotation
        return Rotation.from_matrix(R).as_rotvec()
    except Exception:  # noqa: BLE001 - fallback for a minimal environment
        c = max(-1.0, min(1.0, (float(np.trace(R)) - 1.0) * 0.5))
        theta = math.acos(c)
        if theta < 1e-9:
            return np.zeros(3)
        axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0],
                         R[1, 0] - R[0, 1]], dtype=np.float64)
        n = np.linalg.norm(axis)
        if n < 1e-12:
            return np.zeros(3)
        return axis / n * theta


def _unit(v, default=(0.0, 0.0, 1.0)) -> np.ndarray:
    v = np.asarray(v if v is not None else default, dtype=np.float64).reshape(3)
    n = math.hypot(*v)
    if n < 1e-12:
        return np.asarray(default, dtype=np.float64)
    return v / n


def _basis(axis, x_axis=None) -> np.ndarray:
    """Right-handed columns X,Y,Z.  The legacy fallback is unchanged."""
    z = _unit(axis)
    if x_axis is not None:
        x = np.asarray(x_axis, dtype=np.float64).reshape(3)
        x = x - z * float(np.dot(x, z))
        if not np.all(np.isfinite(x)) or float(np.linalg.norm(x)) <= 1e-8:
            raise AttaError("bad_port_frame", "frame X must be transverse to frame Z",
                            path="ports.x_axis", fix="use a finite transverse direction")
        x = _unit(x)
        return np.column_stack([x, np.cross(z, x), z])
    helper = np.array([1.0, 0.0, 0.0])
    if abs(float(np.dot(z, helper))) > 0.9:
        helper = np.array([0.0, 1.0, 0.0])
    x = np.cross(helper, z)
    if np.linalg.norm(x) < 1e-12:
        x = np.cross(np.array([0.0, 0.0, 1.0]), z)
    x = _unit(x)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def _rot_error(R: np.ndarray) -> np.ndarray:
    return matrix_rotvec(R)


# --------------------------------------------------------------------- types

@dataclass
class Pose:
    t: np.ndarray = field(default_factory=lambda: np.zeros(3))
    R: np.ndarray = field(default_factory=lambda: np.eye(3))

    def point(self, p) -> np.ndarray:
        return self.t + self.R @ np.asarray(p, dtype=np.float64).reshape(3)

    def direction(self, d) -> np.ndarray:
        return self.R @ np.asarray(d, dtype=np.float64).reshape(3)

    def matrix(self) -> np.ndarray:
        m = np.eye(4)
        m[:3, :3] = self.R
        m[:3, 3] = self.t
        return m


@dataclass
class Port:
    name: str
    origin: np.ndarray                 # part-local metres
    axis: np.ndarray                   # unit, part-local
    normal: np.ndarray                 # unit, part-local (plane mates)
    radius: float = 0.0
    kind: str = "axis"
    x_axis: np.ndarray | None = None    # explicit local X; None keeps legacy roll


@dataclass
class Part:
    id: str
    mesh: Mesh
    local_bbox: dict
    ports: dict[str, Port]
    pose: Pose
    fixed: bool
    spec: dict
    material: str | None = None
    quality: str = "draft"


@dataclass
class PortFrame:
    origin: np.ndarray
    axis: np.ndarray
    normal: np.ndarray
    radius: float = 0.0
    kind: str = "axis"
    basis: np.ndarray | None = None

    @property
    def axes(self) -> np.ndarray:
        if self.basis is not None:
            return self.basis
        z = _unit(self.axis)
        helper = np.array([1.0, 0.0, 0.0])
        if abs(float(np.dot(z, helper))) > 0.9:
            helper = np.array([0.0, 1.0, 0.0])
        x = _unit(np.cross(helper, z))
        y = np.cross(z, x)
        return np.column_stack([x, y, z])


# ------------------------------------------------------------------ part load

def _part_source(part: Mapping) -> tuple[str, dict]:
    for key in ("recipe", "graph", "spec", "model_id", "subassembly"):
        if part.get(key) is not None:
            return key, dict(part)
    raise AttaError(
        "assembly_part_source",
        "part %r has no recipe/graph/spec/model_id/subassembly" % (part.get("id"),),
        path="parts",
        fix="give each part an inline graph, subassembly, spec, model_id, or external recipe",
    )


def _part_spec_doc(part: Mapping) -> dict:
    """Normalise a part definition into a standalone model spec."""
    source, raw = _part_source(part)
    if source == "recipe":
        return {
            "kind": "recipe",
            "id": str(part["recipe"]),
            "params": dict(part.get("params") or {}),
            "preset": str(part.get("preset") or "nominal"),
        }
    if source == "graph":
        graph = dict(part["graph"] or {})
        return {
            "kind": "graph",
            "features": graph.get("features") or [],
            "units": graph.get("units") or "mm",
            "output": graph.get("output"),
            "segments": graph.get("segments"),
            "params": dict(part.get("params", graph.get("params")) or {}),
            "vars": graph.get("vars"),
            "macros": graph.get("macros"),
        }
    if source == "spec":
        spec = dict(part["spec"] or {})
        # Accept either a model object ({kind, ...}) or a full Spec v3
        # document ({schema, model: {...}}).
        return dict(spec.get("model") or spec)
    if source == "subassembly":
        sub = dict(part["subassembly"] or {})
        return {"kind": "subassembly", "model": sub.get("model") or sub}
    # model_id: the referenced record is resolved by the engine before build;
    # storing the spec keeps the assembly rebuildable.
    return {"kind": "model_id", "id": str(part["model_id"])}


def _build_part_mesh(part_spec: dict, *, quality: str,
                     root=None) -> tuple[Mesh, dict]:
    kind = str(part_spec.get("kind") or "recipe")
    if kind == "recipe":
        recipe = recipes.get(str(part_spec.get("id")))
        resolved = recipe.resolve(patch=dict(part_spec.get("params") or {}),
                                  preset=str(part_spec.get("preset") or "nominal"))
        if getattr(resolved, "blocked", False):
            first = (resolved.issues or [{}])[0]
            raise AttaError(
                "assembly_part_blocked",
                "part recipe %s is blocked: %s" % (recipe.id, first.get("message")),
                path="parts",
                fix=first.get("fix") or "adjust the part parameters",
                details=resolved.issues,
            )
        mesh, _ = recipe.build_shape(resolved.values, quality)
        return mesh, {"kind": "recipe", "id": recipe.id,
                      "params": resolved.display, "preset": part_spec.get("preset")}
    if kind == "graph":
        mesh = features.evaluate(
            part_spec.get("features") or [],
            params=part_spec.get("params") or {},
            units=part_spec.get("units") or "mm",
            output=part_spec.get("output"),
            vars=part_spec.get("vars"),
            macros=part_spec.get("macros"),
        )
        return mesh, {"kind": "graph", "features": part_spec.get("features"),
                      "units": part_spec.get("units") or "mm",
                      "output": part_spec.get("output"),
                      "params": part_spec.get("params") or {},
                      "vars": part_spec.get("vars"),
                      "macros": part_spec.get("macros")}
    if kind == "model_id":
        rec = state.get(str(part_spec.get("id")), root=root)
        if not rec:
            raise AttaError(
                "assembly_model_missing",
                "part model_id %r is not in this workspace" % part_spec.get("id"),
                path="parts",
                fix="build/copy that model into this workspace, or inline its spec",
            )
        spec = rec.get("spec") or {}
        model = spec.get("model") or {}
        if model.get("kind") == "recipe":
            return _build_part_mesh({"kind": "recipe", "id": model.get("id"),
                                     "params": model.get("params") or {},
                                     "preset": model.get("preset")}, quality=quality,
                                    root=root)
        if model.get("kind") == "graph":
            return _build_part_mesh({"kind": "graph",
                                     "features": model.get("features") or [],
                                     "units": model.get("units") or "mm",
                                     "output": model.get("output"),
                                     "params": model.get("params") or {}}, quality=quality,
                                    root=root)
        raise AttaError("assembly_model_kind",
                        "model %r is not a recipe or graph" % part_spec.get("id"),
                        path="parts", fix="use an inline part spec instead")
    if kind == "subassembly":
        sub_model = dict(part_spec.get("model") or {})
        sub_spec = {"schema": "atta.spec/v3", "model": {**sub_model, "kind": "assembly"}}
        built_sub = build(sub_spec, quality=quality, root=root)
        mesh = built_sub["mesh"].copy()
        # Promote child ports in subassembly-local coordinates as "child_id.port_name"
        promoted_ports: dict[str, dict] = {}
        for cid, cpart in built_sub["parts"].items():
            cpose = cpart.pose
            for pname, cport in cpart.ports.items():
                promoted_ports[f"{cid}.{pname}"] = {
                    "origin": cpose.point(cport.origin).tolist(),
                    "axis": _unit(cpose.direction(cport.axis)).tolist(),
                    "normal": _unit(cpose.direction(cport.normal)).tolist(),
                    "radius": float(cport.radius),
                    "kind": cport.kind,
                    "x_axis": (_unit(cpose.direction(cport.x_axis)).tolist()
                               if cport.x_axis is not None else None),
                }
        mesh.meta["_subassembly_ports"] = promoted_ports
        return mesh, {"kind": "subassembly", "part_count": len(built_sub["parts"]),
                      "status": built_sub["status"]}
    raise AttaError("assembly_part_kind", "unknown part kind %r" % kind,
                    path="parts", fix="use graph, subassembly, model_id, or recipe")


def _auto_ports(mesh: Mesh) -> dict[str, Port]:
    b = mesh.meta.get("bbox") or None
    if b is None:
        from . import mesh as M
        b = M.bbox(mesh)
    mn = np.asarray(b["min"], dtype=np.float64)
    mx = np.asarray(b["max"], dtype=np.float64)
    c = (mn + mx) * 0.5
    size = mx - mn
    ports: dict[str, Port] = {}
    for name, axis in (("axis_x", (1, 0, 0)), ("axis_y", (0, 1, 0)),
                       ("axis_z", (0, 0, 1))):
        ports[name] = Port(name, c.copy(), _unit(axis), _unit(axis),
                           radius=float(max(size)) * 0.5)
    ports["center"] = Port("center", c.copy(), _unit((0, 0, 1)),
                           _unit((0, 0, 1)), radius=float(max(size)) * 0.5)
    for axis, i in (("x", 0), ("y", 1), ("z", 2)):
        for sign, key in ((1.0, "face_%s+" % axis), (-1.0, "face_%s-" % axis)):
            o = c.copy()
            o[i] = mx[i] if sign > 0 else mn[i]
            n = np.zeros(3)
            n[i] = sign
            ports[key] = Port(key, o, n.copy(), n.copy(),
                              radius=float(max(size)) * 0.25, kind="plane")
    return ports


def _declared_port(raw: Mapping) -> Port:
    # The same boundary for direct build callers and validated Spec v3.
    from .spec import _validate_ports
    errors = []
    validated = _validate_ports([raw], "ports", errors)
    if errors:
        err = errors[0]
        raise AttaError(err["code"], err["message"], path=err["path"], fix=err["fix"])
    raw = validated[0]
    origin = np.asarray(raw.get("origin_mm") or (0.0, 0.0, 0.0),
                        dtype=np.float64).reshape(3) / 1000.0
    axis = _unit(raw.get("axis") or (0.0, 0.0, 1.0))
    normal = _unit(raw.get("normal") or axis)
    x_axis = np.asarray(raw["x_axis"], dtype=np.float64) if "x_axis" in raw else None
    return Port(str(raw.get("name") or "port"), origin, axis, normal,
                radius=float(raw.get("radius_mm") or 0.0) / 1000.0,
                kind=str(raw.get("kind") or "axis"), x_axis=x_axis)


def _ports_for(part_spec: Mapping, mesh: Mesh) -> dict[str, Port]:
    from .spec import _validate_ports
    errors = []
    declared = _validate_ports(part_spec.get("ports"), "ports", errors)
    if errors:
        err = errors[0]
        raise AttaError(err["code"], err["message"], path=err["path"], fix=err["fix"])
    ports = _auto_ports(mesh)
    for sp_name, sp_info in (mesh.meta.get("_subassembly_ports") or {}).items():
        ports[sp_name] = Port(
            name=sp_name,
            origin=np.asarray(sp_info["origin"], dtype=np.float64),
            axis=_unit(sp_info["axis"]),
            normal=_unit(sp_info["normal"]),
            radius=float(sp_info.get("radius", 0.0)),
            kind=str(sp_info.get("kind", "axis")),
            x_axis=(np.asarray(sp_info["x_axis"], dtype=np.float64)
                    if sp_info.get("x_axis") is not None else None),
        )
    for raw in declared:
        port = _declared_port(raw)
        ports[port.name] = port
    return ports


def _initial_pose(part_spec: Mapping) -> Pose:
    tr = part_spec.get("transform") or {}
    # Keep direct assembly.build callers on the same boundary as Spec v3.
    from .spec import _validate_transform
    errors = []
    _validate_transform(tr, "transform", errors)
    if errors:
        err = errors[0]
        raise AttaError("bad_transform", err["message"], path=err["path"],
                        fix=err.get("fix"))
    if isinstance(tr.get("matrix"), (list, tuple)):
        m = np.asarray(tr["matrix"], dtype=np.float64)
        # Spec matrices are in millimetres, like every other public length.
        return Pose(t=m[:3, 3].copy() / 1000.0, R=m[:3, :3].copy())
    t = np.asarray(tr.get("translate_mm") or tr.get("translate") or (0, 0, 0),
                   dtype=np.float64).reshape(3) / 1000.0
    R = euler_xyz_matrix(tr.get("rotate_deg") or tr.get("rotate") or (0, 0, 0))
    return Pose(t=t, R=R)


# -------------------------------------------------------------------- mating

def _mate_type(mate: Mapping) -> str:
    typ = str(mate.get("type") or "").strip().lower()
    if typ not in MATE_TYPES:
        raise AttaError(
            "bad_mate_type",
            "unknown mate type %r" % typ,
            path="mates",
            fix="use one of: %s" % ", ".join(MATE_TYPES),
        )
    return typ


def _default_ports(mate: Mapping, typ: str) -> tuple[str, str]:
    return _DEFAULT_MATE_PORTS.get(typ, ("center", "center"))


_PERCEPTUAL_PORT_NAMES = {
    "cavity_center",
    "bore_x+", "bore_x-", "bore_y+", "bore_y-", "bore_z+", "bore_z-",
}


def _ensure_perceptual_port(part: Part, port_name: str) -> Port | None:
    """Lazily synthesize cavity/bore ports via internal sonar when referenced."""
    if port_name not in _PERCEPTUAL_PORT_NAMES:
        return None
    if part.ports.get(port_name) is not None:
        return part.ports[port_name]
    from . import assembly_perception
    discovered = assembly_perception.discover_perceptual_ports(part.mesh)
    for pname, info in discovered.items():
        if pname not in part.ports:
            part.ports[pname] = Port(
                name=pname,
                origin=np.asarray(info["origin_m"], dtype=np.float64),
                axis=_unit(info["axis"]),
                normal=_unit(info["normal"]),
                radius=float(info["radius_m"]),
                kind=str(info["kind"]),
            )
    return part.ports.get(port_name)


def _frame_for(part: Part, port_name: str) -> PortFrame:
    port = part.ports.get(port_name)
    if port is None:
        port = _ensure_perceptual_port(part, port_name)
    if port is None:
        raise AttaError(
            "unknown_port",
            "part %r has no port %r" % (part.id, port_name),
            path="mates",
            fix="available ports: %s" % ", ".join(sorted(part.ports)),
        )
    pose = part.pose
    return PortFrame(
        origin=pose.point(port.origin),
        axis=_unit(pose.direction(port.axis)),
        normal=_unit(pose.direction(port.normal)),
        radius=float(port.radius),
        kind=port.kind,
        # Construct the frame in part coordinates, then rotate the whole
        # basis.  Rebuilding it from the world axis loses roll about that axis
        # and makes a lock mate leave an unintended rotational DOF.
        basis=pose.R @ _basis(port.axis, port.x_axis),
    )


def _attachment_pose(source: Part, target: Part, attach: Mapping) -> Pose:
    """Place source local frame at target world frame with a proper rotation."""
    src_name = str(attach["source_port"])
    source_port = source.ports.get(src_name) or _ensure_perceptual_port(source, src_name)
    if source_port is None:
        raise AttaError(
            "unknown_port",
            "part %r has no port %r" % (source.id, src_name),
            path="attachments",
            fix="available ports: %s" % ", ".join(sorted(source.ports)),
        )
    target_frame = _frame_for(target, str(attach["target_port"]))
    turn = euler_xyz_matrix([0, 0, float(attach.get("roll_deg", 0.0))])
    if attach.get("facing", "opposite") == "opposite":
        # Rx(pi) keeps X, reverses Y/Z, and never introduces a reflection.
        turn = turn @ np.diag([1.0, -1.0, -1.0])
    R = target_frame.axes @ turn @ _basis(source_port.axis, source_port.x_axis).T
    origin = target_frame.origin + target_frame.axis * float(attach.get("gap_mm", 0.0)) / 1000.0
    return Pose(t=origin - R @ source_port.origin, R=R)


def _frame_receipt(frame: PortFrame) -> dict:
    return {"origin_mm": (frame.origin * 1000.0).tolist(),
            "x_axis": frame.axes[:, 0].tolist(), "y_axis": frame.axes[:, 1].tolist(),
            "axis": frame.axes[:, 2].tolist()}


def _place_attachments(parts: list[Part], raw_parts: list[Mapping],
                       order: list[str]) -> list[dict]:
    by_id = {p.id: p for p in parts}
    raw_by_id = {str(p["id"]): p for p in raw_parts}
    report = []
    for pid in order:
        attach = raw_by_id[pid].get("attach")
        if attach is None:
            continue
        source, target = by_id[pid], by_id[str(attach["target"])]
        source.pose = _attachment_pose(source, target, attach)
        matrix = source.pose.matrix()
        matrix[:3, 3] *= 1000.0
        report.append({
            "source": pid, "target": target.id,
            "source_port": str(attach["source_port"]), "target_port": str(attach["target_port"]),
            "gap_mm": float(attach.get("gap_mm", 0.0)),
            "roll_deg": float(attach.get("roll_deg", 0.0)),
            "facing": str(attach.get("facing", "opposite")),
            "initial_matrix": matrix.tolist(),
            "initial_source_frame": _frame_receipt(_frame_for(source, str(attach["source_port"]))),
            "initial_target_frame": _frame_receipt(_frame_for(target, str(attach["target_port"]))),
        })
    return report


def _offset_m(mate: Mapping) -> float:
    if "offset_mm" in mate:
        return float(mate["offset_mm"]) / 1000.0
    if "offset" in mate:
        return float(mate["offset"]) / 1000.0
    return 0.0


def _mate_rows(mate: Mapping, fa: PortFrame, fb: PortFrame, L: float,
               initial_rel: tuple[np.ndarray, np.ndarray] | None = None,
               *, weighted: bool = True) -> list[float]:
    """Residual rows in metres.  Rotational rows are scaled by ``L``."""
    typ = _mate_type(mate)
    za, zb = _unit(fa.axis), _unit(fb.axis)
    na, nb = _unit(fa.normal), _unit(fb.normal)
    oa, ob = fa.origin, fb.origin
    d = ob - oa
    off = _offset_m(mate)
    weight = float(mate.get("weight", 1.0))
    if not math.isfinite(weight) or weight <= 0.0:
        raise AttaError("bad_mate_value", "mate weight must be finite and positive",
                        path="mates.weight", fix="use weight > 0")
    if not weighted:
        weight = 1.0
    align = str(mate.get("align") or "auto").strip().lower()
    rows: list[float] = []

    def add(*values):
        for value in values:
            rows.append(float(value) * weight)

    if typ in ("concentric", "axis", "insert"):
        # Point on a line: kill the perpendicular component of d.
        perp = d - za * float(np.dot(d, za))
        add(*perp)
        add(float(np.dot(d, za)) - off)
        # Parallel axes (cross product zero; rank 2).
        add(*(np.cross(za, zb) * L))
        if align in ("parallel", "same"):
            add((float(np.dot(za, zb)) - 1.0) * L)
        elif align in ("antiparallel", "opposite", "flip"):
            add((float(np.dot(za, zb)) + 1.0) * L)
    elif typ == "coincident":
        add(*(d - za * off))
        if align in ("parallel", "same", "antiparallel", "opposite", "flip"):
            add(*(np.cross(za, zb) * L))
            want = 1.0 if align in ("parallel", "same") else -1.0
            add((float(np.dot(za, zb)) - want) * L)
    elif typ == "plane":
        add(*(np.cross(na, nb) * L))
        if align in ("parallel", "same"):
            add((float(np.dot(na, nb)) - 1.0) * L)
        elif align in ("antiparallel", "opposite", "flip"):
            add((float(np.dot(na, nb)) + 1.0) * L)
        add(float(np.dot(na, d)) - off)
    elif typ == "point_on_plane":
        add(float(np.dot(na, d)) - off)
    elif typ == "distance":
        axis = str(mate.get("axis") or "").strip().lower()
        value = float(mate.get("value_mm", mate.get("distance_mm", 0.0))) / 1000.0
        if axis in {"x", "y", "z"}:
            idx = "xyz".index(axis)
            add(float(np.dot(d, fa.axes[:, idx])) - value)
        elif axis in {"ax", "ay", "az", "a_x", "a_y", "a_z"}:
            idx = "xyz".index(axis[-1])
            add(float(np.dot(d, fa.axes[:, idx])) - value)
        else:
            add(float(np.linalg.norm(d)) - value)
    elif typ == "angle":
        value = math.radians(float(mate.get("value_deg",
                                              mate.get("angle_deg", 0.0))))
        dot = max(-1.0, min(1.0, float(np.dot(za, zb))))
        add((math.acos(dot) - value) * L)
    elif typ == "parallel":
        add(*(np.cross(za, zb) * L))
        add((float(np.dot(za, zb)) - 1.0) * L)
    elif typ == "perpendicular":
        add(float(np.dot(za, zb)) * L)
    elif typ == "tangent":
        mode = str(mate.get("mode") or "external").lower()
        want = (fa.radius + fb.radius) if mode != "internal" \
            else abs(fa.radius - fb.radius)
        add(float(np.linalg.norm(d)) - want)
    elif typ == "gear":
        ratio = mate.get("ratio")
        if ratio is not None and fa.radius > 0:
            want = fa.radius * (1.0 + abs(float(ratio)))
        else:
            want = fa.radius + fb.radius
        add(float(np.linalg.norm(d)) - want)
        add(*(np.cross(za, zb) * L))
        if align in ("parallel", "same", "antiparallel", "opposite", "flip"):
            want_dot = 1.0 if align in ("parallel", "same") else -1.0
            add((float(np.dot(za, zb)) - want_dot) * L)
    elif typ == "lock":
        if initial_rel is None:
            add(0.0)
        else:
            rel_t, rel_R = initial_rel
            cur_R = fa.axes.T @ fb.axes
            cur_t = fa.axes.T @ d
            add(*(cur_t - rel_t))
            add(*(_rot_error(cur_R @ rel_R.T) * L))
    elif typ == "hinge":
        # Revolute joint: coincident origin (with optional axial offset) + collinear axis (1 rot DOF).
        add(*(d - za * off))
        add(*(np.cross(za, zb) * L))
        want_dot = -1.0 if align in ("antiparallel", "opposite", "flip") else 1.0
        add((float(np.dot(za, zb)) - want_dot) * L)
        # Signed hinge angle around za between fa.axes[:,0] and fb.axes[:,0]
        xa, ya = fa.axes[:, 0], fa.axes[:, 1]
        xb = fb.axes[:, 0]
        theta = math.atan2(float(np.dot(xb, ya)), float(np.dot(xb, xa)))
        if "value_deg" in mate or "angle_deg" in mate:
            tgt_rad = math.radians(float(mate.get("value_deg", mate.get("angle_deg", 0.0))))
            err_ang = math.atan2(math.sin(theta - tgt_rad), math.cos(theta - tgt_rad))
            add(err_ang * L)
        else:
            if "angle_min_deg" in mate:
                lo_rad = math.radians(float(mate["angle_min_deg"]))
                add(max(0.0, lo_rad - theta) * L)
            if "angle_max_deg" in mate:
                hi_rad = math.radians(float(mate["angle_max_deg"]))
                add(max(0.0, theta - hi_rad) * L)
    elif typ == "slider":
        # Prismatic joint: collinear axis + locked roll + free translation along za (1 trans DOF).
        perp = d - za * float(np.dot(d, za))
        add(*perp)
        add(*(np.cross(za, zb) * L))
        want_dot = -1.0 if align in ("antiparallel", "opposite", "flip") else 1.0
        add((float(np.dot(za, zb)) - want_dot) * L)
        # Lock roll about za: align local x_axis of A and B
        xa, ya, xb = fa.axes[:, 0], fa.axes[:, 1], fb.axes[:, 0]
        roll_err = math.atan2(float(np.dot(xb, ya)), float(np.dot(xb, xa)))
        add(roll_err * L)
        s = float(np.dot(d, za))
        if "offset_mm" in mate or "offset" in mate:
            add(s - off)
        else:
            if "travel_min_mm" in mate:
                lo_m = float(mate["travel_min_mm"]) / 1000.0
                add(max(0.0, lo_m - s))
            if "travel_max_mm" in mate:
                hi_m = float(mate["travel_max_mm"]) / 1000.0
                add(max(0.0, s - hi_m))
    elif typ == "ball_joint":
        # Spherical joint: coincident pivot, 3 rotational DOFs + optional cone limit.
        add(*d)
        if "cone_limit_deg" in mate:
            lim = math.radians(max(0.0, float(mate["cone_limit_deg"])))
            dot = max(-1.0, min(1.0, float(np.dot(za, zb))))
            ang = math.acos(dot)
            add(max(0.0, ang - lim) * L)
    elif typ == "cylindrical":
        # 2-DOF joint: collinear axis, free axial slide & spin + optional travel limits.
        perp = d - za * float(np.dot(d, za))
        add(*perp)
        add(*(np.cross(za, zb) * L))
        if align in ("parallel", "same"):
            add((float(np.dot(za, zb)) - 1.0) * L)
        elif align in ("antiparallel", "opposite", "flip"):
            add((float(np.dot(za, zb)) + 1.0) * L)
        s = float(np.dot(d, za))
        if "travel_min_mm" in mate:
            lo_m = float(mate["travel_min_mm"]) / 1000.0
            add(max(0.0, lo_m - s))
        if "travel_max_mm" in mate:
            hi_m = float(mate["travel_max_mm"]) / 1000.0
            add(max(0.0, s - hi_m))
    elif typ == "slot":
        # Pin-in-slot: origin of B lies on segment [0, length_mm] along port A's local X (or slot_axis).
        slot_len = max(0.0, float(mate.get("length_mm", mate.get("slot_length_mm", 20.0))) / 1000.0)
        slot_ax_name = str(mate.get("slot_axis") or "x").strip().lower()
        idx_s = {"x": 0, "y": 1, "z": 2}.get(slot_ax_name, 0)
        sx = fa.axes[:, idx_s]
        u = float(np.dot(d, sx))
        perp = d - sx * u
        add(*perp)
        add(max(0.0, -u))
        add(max(0.0, u - slot_len))
        if align in ("parallel", "same", "antiparallel", "opposite", "flip"):
            add(*(np.cross(za, zb) * L))
            want_dot = 1.0 if align in ("parallel", "same") else -1.0
            add((float(np.dot(za, zb)) - want_dot) * L)
    elif typ == "screw":
        # Helical joint: collinear axis + coupled translation z = offset + pitch * theta / (2*pi).
        perp = d - za * float(np.dot(d, za))
        add(*perp)
        add(*(np.cross(za, zb) * L))
        want_dot = -1.0 if align in ("antiparallel", "opposite", "flip") else 1.0
        add((float(np.dot(za, zb)) - want_dot) * L)
        pitch_m = float(mate.get("pitch_mm", 2.0)) / 1000.0
        xa, ya, xb = fa.axes[:, 0], fa.axes[:, 1], fb.axes[:, 0]
        theta = math.atan2(float(np.dot(xb, ya)), float(np.dot(xb, xa)))
        s = float(np.dot(d, za))
        add(s - (off + pitch_m * (theta / (2.0 * math.pi))))
    elif typ == "rack_pinion":
        # Rack linear travel along fa.axes[:,0] coupled to pinion rotation about fb.axis:
        # s - offset = pitch_radius * theta (and pinion axis perpendicular to rack travel).
        r_pitch = float(mate.get("pitch_radius_mm", max(fb.radius * 1000.0, 10.0))) / 1000.0
        rack_dir = fa.axes[:, 0]
        add(float(np.dot(rack_dir, zb)) * L)
        # Maintain radial center distance along fa.normal if specified
        if "center_distance_mm" in mate:
            cd_m = float(mate["center_distance_mm"]) / 1000.0
            add(float(np.dot(d, na)) - cd_m)
        s = float(np.dot(d, rack_dir))
        # Pinion angle relative to rack normal
        xb, yb = fb.axes[:, 0], fb.axes[:, 1]
        theta = math.atan2(float(np.dot(na, yb)), float(np.dot(na, xb)))
        add((s - off) - r_pitch * theta)
    else:  # pragma: no cover - _mate_type guards this
        add(0.0)
    return rows


def mate_residuals(mates: Iterable[Mapping], parts: Mapping[str, Part],
                   *, L: float | None = None,
                   weighted: bool = True) -> tuple[np.ndarray, list[dict]]:
    """Evaluate every mate once; return rows and per-mate spans."""
    if L is None:
        L = _characteristic_length(parts)
    rows: list[float] = []
    report: list[dict] = []
    for mate in mates:
        mid = str(mate.get("id") or "mate")
        typ = _mate_type(mate)
        a, b = str(mate.get("a")), str(mate.get("b"))
        pa, pb = parts.get(a), parts.get(b)
        if pa is None or pb is None:
            raise AttaError("unknown_part", "mate %r references unknown part" % mid,
                            path="mates", fix="available parts: %s"
                            % ", ".join(sorted(parts)))
        dpa, dpb = _default_ports(mate, typ)
        fa = _frame_for(pa, str(mate.get("port_a") or dpa))
        fb = _frame_for(pb, str(mate.get("port_b") or dpb))
        initial_rel = None
        if typ == "lock":
            rel_t, rel_R = mate.get("_initial_rel") or (None, None)
            initial_rel = (rel_t, rel_R) if rel_t is not None else None
        block = _mate_rows(mate, fa, fb, L, initial_rel=initial_rel,
                           weighted=weighted)
        start = len(rows)
        rows.extend(block)
        report.append({
            "id": mid,
            "type": typ,
            "a": a,
            "b": b,
            "span": [start, len(rows)],
            "rows": len(block),
        })
    return np.asarray(rows, dtype=np.float64), report


def _characteristic_length(parts: Mapping[str, Part]) -> float:
    diag = 0.01
    for part in parts.values():
        b = part.local_bbox
        size = np.asarray(b.get("size") or (0.1, 0.1, 0.1), dtype=np.float64)
        diag = max(diag, float(np.linalg.norm(size)))
    return max(0.005, min(1.0, diag))


# ------------------------------------------------------------------ pose solve

def _pack(parts: list[Part]) -> tuple[np.ndarray, list[Part], list[np.ndarray]]:
    free = [p for p in parts if not p.fixed]
    x = []
    starts = []
    for part in free:
        starts.append(np.array(len(x), dtype=np.int64))
        t, rv = part.pose.t, matrix_rotvec(part.pose.R)
        x.extend([*t, *rv])
    return np.asarray(x, dtype=np.float64), free, starts


def _apply_x(parts: list[Part], free: list[Part], x: np.ndarray) -> dict[str, Part]:
    out = {}
    index = {p.id: i for i, p in enumerate(free)}
    for part in parts:
        if part.fixed:
            out[part.id] = part
            continue
        i = index[part.id]
        block = x[i * 6:(i + 1) * 6]
        p = Part(part.id, part.mesh, part.local_bbox, part.ports,
                 Pose(t=block[:3].copy(), R=rotvec_matrix(block[3:])),
                 part.fixed, part.spec, part.material, part.quality)
        out[part.id] = p
    return out


def _apply_lie_delta(parts: list[Part], free: list[Part], base_poses: list[Pose],
                     dx: np.ndarray) -> dict[str, Part]:
    """Apply tangent-space SE(3) perturbation ``(dt, drot)`` around ``base_poses``."""
    out = {}
    index = {p.id: i for i, p in enumerate(free)}
    for part in parts:
        if part.fixed:
            out[part.id] = part
            continue
        i = index[part.id]
        block = dx[i * 6:(i + 1) * 6]
        bp = base_poses[i]
        p = Part(part.id, part.mesh, part.local_bbox, part.ports,
                 Pose(t=bp.t + block[:3], R=bp.R @ rotvec_matrix(block[3:])),
                 part.fixed, part.spec, part.material, part.quality)
        out[part.id] = p
    return out


def _build_jac_sparsity(free: list[Part], spans: list[dict], n_prior: int):
    """Exact sparse connectivity matrix for SciPy TRF (enables 50+ part assemblies)."""
    from scipy.sparse import lil_matrix

    n_cols = 6 * len(free)
    n_mate_rows = spans[-1]["span"][1] if spans else 0
    n_rows = n_mate_rows + n_prior
    if n_rows == 0 or n_cols == 0:
        return None
    free_idx = {p.id: i for i, p in enumerate(free)}
    S = lil_matrix((n_rows, n_cols), dtype=np.int8)
    for entry in spans:
        lo_r, hi_r = entry["span"]
        for pid in (entry["a"], entry["b"]):
            col_i = free_idx.get(pid)
            if col_i is not None:
                S[lo_r:hi_r, col_i * 6:(col_i + 1) * 6] = 1
    for i in range(n_prior):
        if i < n_cols:
            S[n_mate_rows + i, i] = 1
    return S.tocsr()


def _conflict_attribution(parts: list[Part], mates: list[dict],
                          tol_mm: float, L: float) -> list[dict]:
    """Leave-one-out conflict attribution: identify which mates cause infeasibility."""
    if len(mates) <= 1 or len(mates) > 24:
        return []
    suspects = []
    for drop_i, dropped in enumerate(mates):
        sub_mates = [m for k, m in enumerate(mates) if k != drop_i]
        sub_res = solve_poses(parts, sub_mates, max_nfev=80, tol_mm=tol_mm,
                              _allow_conflict_analysis=False, _multi_start=False)
        suspects.append({
            "mate_id": str(dropped.get("id") or f"mate_{drop_i}"),
            "type": str(dropped.get("type") or ""),
            "residual_without_mm": float(sub_res["worst_residual_mm"]),
            "resolves_conflict": bool(sub_res["worst_residual_mm"] <= tol_mm),
        })
    suspects.sort(key=lambda r: (0 if r["resolves_conflict"] else 1, r["residual_without_mm"]))
    return suspects[:5]


def solve_poses(parts_in: list[Part], mates: list[dict], *,
                max_nfev: int = 200, tol_mm: float = 0.01,
                verbose: bool = False,
                _multi_start: bool = True,
                _allow_conflict_analysis: bool = True) -> dict:
    """Monster SE(3) Lie-algebra pose solver (sparse Jacobian, re-centering, closed-loop multi-start)."""
    if not parts_in:
        raise AttaError("assembly_empty", "assembly has no parts",
                        path="parts", fix="add at least one part")
    parts = [Part(p.id, p.mesh, p.local_bbox, p.ports,
                  Pose(p.pose.t.copy(), p.pose.R.copy()), p.fixed,
                  p.spec, p.material, p.quality) for p in parts_in]
    if not any(p.fixed for p in parts):
        parts[0].fixed = True
    L = _characteristic_length({p.id: p for p in parts})
    part_map = {p.id: p for p in parts}

    for mate in mates:
        if str(mate.get("type") or "").lower() != "lock":
            continue
        typ = "lock"
        dpa, dpb = _default_ports(mate, typ)
        a, b = str(mate.get("a")), str(mate.get("b"))
        fa = _frame_for(part_map[a], str(mate.get("port_a") or dpa))
        fb = _frame_for(part_map[b], str(mate.get("port_b") or dpb))
        mate["_initial_rel"] = (fa.axes.T @ (fb.origin - fa.origin),
                                fa.axes.T @ fb.axes)

    free = [p for p in parts if not p.fixed]
    init_poses = [Pose(p.pose.t.copy(), p.pose.R.copy()) for p in free]
    tol = max(1e-9, float(tol_mm) / 1000.0)

    def _run_lie_solve(seed_poses: list[Pose], budget: int, loss: str = "soft_l1") -> tuple[list[Pose], dict, float]:
        from scipy.optimize import least_squares

        cur_poses = [Pose(bp.t.copy(), bp.R.copy()) for bp in seed_poses]
        total_nfev = 0
        last_info: dict[str, Any] = {"status": "ok", "nfev": 0, "method": "lie_se3"}

        # Up to 2 Lie-tangent re-centering passes so rotations > pi have zero singularity
        for _pass in range(2):
            dx0 = np.zeros(6 * len(free), dtype=np.float64)
            lo = np.empty_like(dx0)
            hi = np.empty_like(dx0)
            for i in range(len(free)):
                lo[i * 6:i * 6 + 3] = -max(_TRAVEL_M, 5.0 * L)
                hi[i * 6:i * 6 + 3] = max(_TRAVEL_M, 5.0 * L)
                lo[i * 6 + 3:i * 6 + 6] = -_ROT_LIMIT
                hi[i * 6 + 3:i * 6 + 6] = _ROT_LIMIT

            # Probe spans once for exact sparse Jacobian pattern
            probe_rows, spans = mate_residuals(
                mates, _apply_lie_delta(parts, free, cur_poses, dx0), L=L, weighted=True
            )
            jac_sp = _build_jac_sparsity(free, spans, 6 * len(free)) if len(free) >= 3 else None

            def residuals(dx):
                mapped_p = _apply_lie_delta(parts, free, cur_poses, dx)
                rows, _ = mate_residuals(mates, mapped_p, L=L, weighted=True)
                prior = np.empty(6 * len(free), dtype=np.float64)
                for i in range(len(free)):
                    # Weak prior toward initial poses keeps under-constrained parts stable
                    t_cur = cur_poses[i].t + dx[i * 6:i * 6 + 3]
                    r_cur = cur_poses[i].R @ rotvec_matrix(dx[i * 6 + 3:i * 6 + 6])
                    prior[i * 6:i * 6 + 3] = (t_cur - init_poses[i].t) * _PRIOR_T
                    prior[i * 6 + 3:i * 6 + 6] = matrix_rotvec(r_cur @ init_poses[i].R.T) * _PRIOR_R
                return np.concatenate([rows, prior])

            res = least_squares(
                residuals, dx0, bounds=(lo, hi), method="trf",
                loss=loss, f_scale=1e-4,
                jac_sparsity=jac_sp,
                xtol=1e-11, ftol=1e-11, gtol=1e-11,
                max_nfev=max(20, int(budget)),
                x_scale="jac",
            )
            total_nfev += int(res.nfev)
            mapped_after = _apply_lie_delta(parts, free, cur_poses, res.x)
            cur_poses = [Pose(mapped_after[p.id].pose.t.copy(), mapped_after[p.id].pose.R.copy()) for p in free]
            raw_r, _ = mate_residuals(mates, mapped_after, L=L, weighted=False)
            worst_r = float(np.max(np.abs(raw_r))) if len(raw_r) else 0.0
            last_info = {
                "status": "ok" if res.success else "max_nfev",
                "nfev": total_nfev,
                "method": "lie_se3_sparse" if jac_sp is not None else "lie_se3",
                "cost": float(res.cost),
                "optimality": float(res.optimality),
            }
            # Only re-center if any rotation delta got near the pi chart boundary and residual still > tol
            max_rot_step = max((float(np.linalg.norm(res.x[i * 6 + 3:i * 6 + 6])) for i in range(len(free))), default=0.0)
            if worst_r <= tol or max_rot_step < 2.2:
                break
        return cur_poses, last_info, worst_r

    best_poses = init_poses
    info: dict[str, Any] = {"status": "ok", "nfev": 0, "method": "initial"}
    if len(free) and mates:
        try:
            best_poses, info, best_worst = _run_lie_solve(init_poses, max_nfev, loss="soft_l1")
            # Closed-loop polish: linear loss sharpens residuals when soft_l1 is close
            if best_worst > tol and best_worst < 0.05:
                p_lin, info_lin, w_lin = _run_lie_solve(best_poses, max(40, max_nfev // 2), loss="linear")
                if w_lin < best_worst:
                    best_poses, best_worst = p_lin, w_lin
                    info["nfev"] = info.get("nfev", 0) + info_lin.get("nfev", 0)
            # Closed-loop multi-start escape for cyclic mechanisms / flipped local minima
            if _multi_start and best_worst > tol:
                rng = np.random.default_rng(131)
                for trial in range(3):
                    seed_p = []
                    for bp in init_poses:
                        if trial == 0:
                            # 180-deg flip around Z/X escapes antiparallel lock-ins
                            R_pert = bp.R @ rotvec_matrix(np.array([0.0, 0.0, math.pi * 0.5]))
                            t_pert = bp.t + rng.normal(0.0, 0.05 * L, size=3)
                        else:
                            R_pert = bp.R @ rotvec_matrix(rng.normal(0.0, 0.8, size=3))
                            t_pert = bp.t + rng.normal(0.0, 0.15 * L, size=3)
                        seed_p.append(Pose(t_pert, R_pert))
                    cand_p, cand_info, cand_w = _run_lie_solve(seed_p, max(60, max_nfev // 2), loss="linear")
                    info["nfev"] = info.get("nfev", 0) + cand_info.get("nfev", 0)
                    if cand_w < best_worst - 1e-9:
                        best_poses, best_worst = cand_p, cand_w
                        info["restarts_used"] = trial + 1
                        if best_worst <= tol:
                            break
        except Exception as exc:  # noqa: BLE001 - report, never crash a build
            info = {"status": "solver_error", "nfev": 0,
                    "method": "lie_se3",
                    "error": "%s: %s" % (type(exc).__name__, exc)}
    elif len(free):
        info = {"status": "unconstrained", "nfev": 0, "method": "initial"}

    mapped = _apply_lie_delta(parts, free, best_poses, np.zeros(6 * len(free), dtype=np.float64))
    rows, spans = mate_residuals(mates, mapped, L=L, weighted=False)
    L_mm = L * 1000.0
    mate_report = []
    worst = 0.0
    for entry in spans:
        lo_i, hi_i = entry["span"]
        block = rows[lo_i:hi_i]
        norm = float(np.linalg.norm(block)) if len(block) else 0.0
        worst = max(worst, norm)
        mate_report.append(dict(entry,
                                residual_mm=round(norm * 1000.0, 6),
                                max_mm=round(float(np.max(np.abs(block)) if len(block)
                                                   else 0.0) * 1000.0, 6),
                                ok=bool(norm <= tol),
                                rows_values=[round(float(v), 9) for v in block]))
    conflicts = [m for m in mate_report if not m["ok"]]
    conflict_analysis = (_conflict_attribution(parts, mates, tol_mm, L)
                         if (conflicts and _allow_conflict_analysis) else [])

    dof = _dof_report(mapped, free, mates, L, tol=tol)
    status = "ok"
    if conflicts:
        status = "conflict"
    elif len(free) and (dof.get("dof") or 0) > 0:
        status = "under_constrained"
    return {
        "status": status,
        "parts": mapped,
        "mates": mate_report,
        "conflicts": conflicts,
        "conflict_analysis": conflict_analysis,
        "worst_residual_mm": round(worst * 1000.0, 6),
        "dof": dof,
        "solver": info,
        "scale_mm": round(L_mm, 6),
        "tolerance_mm": float(tol_mm),
    }


def _decode_mobility_modes(null: np.ndarray, free_ids: list[str], L: float) -> list[dict]:
    """Decode Jacobian nullspace basis vectors into readable kinematic twist modes."""
    modes = []
    for k, vec in enumerate(null[:12]):
        movers = []
        for i, pid in enumerate(free_ids):
            blk = vec[i * 6:(i + 1) * 6]
            v_t = blk[:3]
            v_r = blk[3:] * L
            nt = float(np.linalg.norm(v_t))
            nr = float(np.linalg.norm(v_r))
            if max(nt, nr) < 1e-3:
                continue
            if nt > 5.0 * nr:
                kind = "translate"
                ax = v_t / max(nt, 1e-12)
            elif nr > 5.0 * nt:
                kind = "rotate"
                ax = blk[3:] / max(float(np.linalg.norm(blk[3:])), 1e-12)
            else:
                kind = "screw_or_coupled"
                ax = blk[3:] / max(float(np.linalg.norm(blk[3:])), 1e-12)
            movers.append({
                "part": pid,
                "kind": kind,
                "axis": [round(float(x), 4) for x in ax],
                "trans_norm": round(nt, 4),
                "rot_norm": round(nr, 4),
            })
        if movers:
            modes.append({"mode": k, "coupled_parts": len(movers), "movers": movers})
    return modes


def _dof_report(parts: Mapping[str, Part], free: list[Part],
                mates: list[dict], L: float, *, tol: float) -> dict:
    n = 6 * len(free)
    if n == 0:
        return {"dof": 0, "rank": 0, "rows": 0, "redundant": 0,
                "under_constrained": False, "over_constrained": False,
                "per_part": {}, "modes": [], "note": "no free parts"}
    if n > 240:
        return {"dof": None, "rank": None, "rows": None, "redundant": None,
                "under_constrained": None, "over_constrained": None,
                "per_part": {}, "modes": [], "note": "assembly exceeds 40 free parts for Jacobian SVD"}

    free_ids = [p.id for p in free]
    base_poses = [Pose(parts[pid].pose.t.copy(), parts[pid].pose.R.copy()) for pid in free_ids]
    all_parts = list(parts.values())

    r0, spans = mate_residuals(mates, parts, L=L, weighted=False)
    J = np.zeros((len(r0), n), dtype=np.float64)
    h = 1e-6
    # Sparse per-part finite differences: only evaluate mates touching part `pid`!
    for i, pid in enumerate(free_ids):
        touching = [
            (mates[m_idx], spans[m_idx]["span"])
            for m_idx, sp in enumerate(spans)
            if sp["a"] == pid or sp["b"] == pid
        ]
        if not touching:
            continue
        p_orig = parts[pid]
        bp = base_poses[i]
        for k in range(6):
            delta = np.zeros(6, dtype=np.float64)
            delta[k] = h
            p_plus = Part(p_orig.id, p_orig.mesh, p_orig.local_bbox, p_orig.ports,
                          Pose(t=bp.t + delta[:3], R=bp.R @ rotvec_matrix(delta[3:])),
                          p_orig.fixed, p_orig.spec, p_orig.material, p_orig.quality)
            p_minus = Part(p_orig.id, p_orig.mesh, p_orig.local_bbox, p_orig.ports,
                           Pose(t=bp.t - delta[:3], R=bp.R @ rotvec_matrix(-delta[3:])),
                           p_orig.fixed, p_orig.spec, p_orig.material, p_orig.quality)
            map_p = dict(parts)
            map_p[pid] = p_plus
            map_m = dict(parts)
            map_m[pid] = p_minus
            col = i * 6 + k
            for m_obj, (lo_r, hi_r) in touching:
                rp, _ = mate_residuals([m_obj], map_p, L=L, weighted=False)
                rm, _ = mate_residuals([m_obj], map_m, L=L, weighted=False)
                J[lo_r:hi_r, col] = (rp - rm) / (2.0 * h)
    if len(r0) == 0:
        rank, s, Vh = 0, np.zeros(0), np.eye(n)
    else:
        try:
            _, s, Vh = np.linalg.svd(J, full_matrices=len(r0) < n)
            threshold = max(1e-9, 1e-7 * float(s[0]) if len(s) else 1e-9)
            rank = int(np.sum(s > threshold))
        except np.linalg.LinAlgError:
            rank, s, Vh = 0, np.zeros(0), np.zeros((0, n))
    dof = max(0, n - rank)
    per_part = {}
    modes = []
    if dof and len(Vh):
        null = Vh[rank:]
        modes = _decode_mobility_modes(null, free_ids, L)
        for i, pid in enumerate(free_ids):
            block = null[:, i * 6:(i + 1) * 6]
            if block.size == 0:
                per_part[pid] = 0
                continue
            try:
                per_part[pid] = int(np.linalg.matrix_rank(
                    block, tol=max(1e-9, 1e-7 * float(np.max(np.abs(block)))
                                   if block.size else 1e-9)))
            except np.linalg.LinAlgError:
                per_part[pid] = 0
    else:
        per_part = {pid: 0 for pid in free_ids}
    return {
        "dof": int(dof),
        "rank": int(rank),
        "rows": int(len(r0)),
        "redundant": int(max(0, len(r0) - rank)),
        "under_constrained": bool(dof > 0),
        "over_constrained": bool(len(r0) > rank and
                                 np.max(np.abs(r0)) > tol if len(r0) else False),
        "per_part": per_part,
        "modes": modes,
        "singular_values": [round(float(v), 9) for v in s[:8]],
        "note": "Lie-algebra SE(3) Jacobian rank & mobility modes; priors excluded",
    }


# ------------------------------------------------------------------ collision

def _bbox_of(mesh: Mesh) -> dict:
    from . import mesh as M
    return M.bbox(mesh)


def _bbox_gap_mm(a: dict, b: dict) -> float:
    mn_a, mx_a = np.asarray(a["min"]), np.asarray(a["max"])
    mn_b, mx_b = np.asarray(b["min"]), np.asarray(b["max"])
    gap = np.maximum(0.0, np.maximum(mn_a - mx_b, mn_b - mx_a))
    return float(np.linalg.norm(gap) * 1000.0)


def broadphase(items: Mapping[str, dict], *, margin_mm: float = 0.0) -> list[tuple[str, str]]:
    """Sweep-and-prune on x, then y/z; returns candidate pairs."""
    margin = max(0.0, float(margin_mm)) / 1000.0
    rows = []
    for name, b in items.items():
        mn = np.asarray(b["min"], dtype=np.float64) - margin
        mx = np.asarray(b["max"], dtype=np.float64) + margin
        rows.append((float(mn[0]), float(mx[0]), float(mn[1]), float(mx[1]),
                     float(mn[2]), float(mx[2]), str(name)))
    rows.sort(key=lambda r: r[0])
    active: list[tuple] = []
    pairs: list[tuple[str, str]] = []
    for row in rows:
        min_x = row[0]
        still = []
        for other in active:
            if other[1] < min_x:
                continue
            still.append(other)
            if (row[2] <= other[3] and other[2] <= row[3]
                    and row[4] <= other[5] and other[4] <= row[5]):
                pairs.append((other[6], row[6]))
        active = still + [row]
    return pairs


def collision_report(meshes: Mapping[str, Mesh], *,
                     allow: set[tuple[str, str]] | None = None,
                     max_samples: int = 4000) -> dict:
    allow = allow or set()
    bboxes = {name: _bbox_of(mesh) for name, mesh in meshes.items()}
    pairs = broadphase(bboxes, margin_mm=0.0)
    collisions = []
    unresolved = []
    methods = set()
    for a, b in pairs:
        key = tuple(sorted((a, b)))
        if key in allow:
            continue
        info = probe.interference(meshes[a], meshes[b])
        methods.add(str(info.get("method")))
        row = {"a": a, "b": b, "volume_mm3": info.get("volume_mm3"),
               "overlap_bbox_mm": info.get("overlap_bbox_mm"),
               "method": info.get("method"), "status": info.get("status"),
               "reliable": info.get("reliable", False)}
        if not row["reliable"]:
            unresolved.append(dict(row, error=info.get("error")))
        if info.get("intersects"):
            collisions.append(row)
    return {
        "pairs": len(pairs),
        "candidates": [list(p) for p in pairs],
        "collisions": collisions,
        "unresolved": unresolved,
        "has_collision": bool(collisions),
        "complete": not unresolved,
        "methods": sorted(methods),
        "method": ("sweep_and_prune+aabb+manifold_boolean" if not unresolved
                   else "sweep_and_prune+aabb+unresolved"),
    }


def clearance_report(meshes: Mapping[str, Mesh], *, threshold_mm: float = 5.0,
                     max_samples: int = 300) -> dict:
    threshold = max(0.0, float(threshold_mm))
    bboxes = {name: _bbox_of(mesh) for name, mesh in meshes.items()}
    pairs = broadphase(bboxes, margin_mm=threshold)
    rows = []
    for a, b in pairs:
        gap = _bbox_gap_mm(bboxes[a], bboxes[b])
        if gap > threshold + 1e-6:
            continue
        info = probe.clearance(meshes[a], meshes[b], max_samples=max_samples)
        rows.append({"a": a, "b": b, "min_mm": info.get("min_mm"),
                     "bbox_gap_mm": round(gap, 4),
                     "lower_bound_mm": info.get("lower_bound_mm"),
                     "upper_bound_mm": info.get("upper_bound_mm"),
                     "uncertainty_mm": info.get("uncertainty_mm"),
                     "method": info.get("method"),
                     "status": info.get("status"),
                     "reliable": info.get("reliable", False),
                     "exact": False,
                     "point_a_mm": info.get("point_a_mm"),
                     "point_b_mm": info.get("point_b_mm")})
    return {
        "threshold_mm": threshold,
        "pairs": len(rows),
        "clearances": rows,
        "min_mm": min((r["min_mm"] for r in rows), default=None),
        "method": "sweep_and_prune+sampled_clearance",
    }


# --------------------------------------------------------------------- build

def _part_cache_key(part_spec: dict, quality: str) -> str:
    import hashlib
    import json
    raw = json.dumps({"spec": part_spec, "quality": quality},
                     sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def build(spec: Mapping, *, quality: str = "draft", root=None,
          solve: bool = True, max_nfev: int = 200,
          tol_mm: float = 0.01, cache: dict | None = None) -> dict:
    """Build an assembly from a validated ``kind=assembly`` model spec.

    ``spec`` is the top-level Spec v3 document (the ``model`` object is used).
    Returns meshes and reports; the caller decides what to persist.
    """
    t0 = time.perf_counter()
    model = dict(spec.get("model") or {})
    raw_parts = model.get("parts")
    if not isinstance(raw_parts, list) or not raw_parts:
        raise AttaError("assembly_empty", "assembly has no parts", path="parts",
                        fix="add at least one part")
    q = str(quality or spec.get("quality") or "draft")
    if q not in ("draft", "review", "deliver"):
        q = "draft"
    mates = [dict(m) for m in (model.get("mates") or []) if isinstance(m, Mapping)]
    solver_opts = dict(model.get("solver") or {})
    max_nfev = int(solver_opts.get("max_nfev", max_nfev))
    tol_mm = float(solver_opts.get("tolerance_mm", tol_mm))
    if not math.isfinite(tol_mm) or tol_mm <= 0.0:
        raise AttaError("bad_solver", "tolerance_mm must be finite and positive",
                        path="model.solver.tolerance_mm", fix="use tolerance_mm > 0")

    from .spec import _validate_attachments
    errors = []
    ids = [raw.get("id") for raw in raw_parts if isinstance(raw, Mapping)]
    if len(ids) != len(raw_parts) or any(not isinstance(pid, str) or not pid for pid in ids):
        raise AttaError("assembly_part_id", "each part needs a non-empty id", path="parts",
                        fix="give each part a unique string id")
    if len(set(ids)) != len(ids):
        raise AttaError("duplicate_part_id", "part ids must be unique", path="parts",
                        fix="give each part a unique id")
    order = _validate_attachments(raw_parts, "parts", errors)
    if errors:
        err = errors[0]
        raise AttaError(err["code"], err["message"], path=err["path"], fix=err["fix"])
    has_attachments = any(raw.get("attach") is not None for raw in raw_parts)
    # Legacy assemblies keep their original order/implicit anchor unchanged.
    if has_attachments:
        raw_by_id = {str(raw["id"]): raw for raw in raw_parts}
        raw_parts = [raw_by_id[pid] for pid in order]
    parts: list[Part] = []
    part_reports: list[dict] = []
    for raw in raw_parts:
        if not isinstance(raw, Mapping):
            raise AttaError("assembly_part", "each part must be an object",
                            path="parts", fix='use {"id": "...", "recipe": "..."}')
        pid = str(raw.get("id") or "").strip()
        if not pid:
            raise AttaError("assembly_part_id", "every part needs an id",
                            path="parts", fix="give each part a unique id")
        part_spec = _part_spec_doc(raw)
        key = _part_cache_key(part_spec, q)
        if cache is not None and key in cache:
            cached_mesh, source_report = cache[key]
            mesh = cached_mesh.copy()
        else:
            mesh, source_report = _build_part_mesh(part_spec, quality=q, root=root)
            if cache is not None:
                cache[key] = (mesh.copy(), dict(source_report))
        if len(mesh.verts) == 0:
            raise AttaError("assembly_part_empty",
                            "part %r built an empty mesh" % pid, path="parts",
                            fix="check the part recipe/graph")
        mesh = mesh.copy()
        mesh.meta.setdefault("part_id", pid)
        ports = _ports_for(raw, mesh)
        pose = _initial_pose(raw)
        parts.append(Part(pid, mesh, _bbox_of(mesh), ports, pose,
                          bool(raw.get("fixed", False)), part_spec,
                          raw.get("material"), q))
        topo = mesh.topology()
        part_reports.append({
            "id": pid, "source": source_report,
            "material": raw.get("material") or spec.get("material"),
            "fixed": bool(raw.get("fixed", False)),
            "metrics": {
                "bbox_mm": metrology.bbox_mm(mesh),
                "volume_mm3": metrology.volume_mm3(mesh),
                "closed": bool(topo.get("closed")),
                "genus": topo.get("genus"),
                "n_components": topo.get("n_components"),
            },
            "ports": sorted(ports),
        })

    attachment_rows = _place_attachments(parts, raw_parts, order) if has_attachments else []
    solved = solve_poses(parts, mates, max_nfev=max_nfev, tol_mm=tol_mm) \
        if solve else _no_solve(parts, mates, tol_mm=tol_mm)
    placed = solved["parts"]
    # Diagnostics after mate solving; this is deliberately not an extra gate.
    for row in attachment_rows:
        source, target = placed[row["source"]], placed[row["target"]]
        expected = _attachment_pose(source, target, row)
        frame = _frame_for(source, row["source_port"])
        desired_origin = expected.point(source.ports[row["source_port"]].origin)
        row["final_position_error_mm"] = float(np.linalg.norm(frame.origin - desired_origin) * 1000.0)
        row["final_rotation_error_deg"] = float(np.linalg.norm(matrix_rotvec(source.pose.R @ expected.R.T)) * 180.0 / math.pi)
    attachments = {"method": "frame_to_frame/v1", "initialization_only": True,
                   "order": [r["source"] for r in attachment_rows], "items": attachment_rows,
                   "note": "Initial placement only; mates may move parts. Collision, clearance and DOF are separate checks."}

    world_meshes: dict[str, Mesh] = {}
    placements: dict[str, dict] = {}
    for part in placed.values():
        pose = part.pose
        wm = Mesh(part.mesh.verts @ pose.R.T + pose.t, part.mesh.faces.copy(),
                  dict(part.mesh.meta))
        world_meshes[part.id] = wm
        public_matrix = pose.matrix()
        public_matrix[:3, 3] *= 1000.0
        placements[part.id] = {
            "translate_mm": [round(float(x) * 1000.0, 6) for x in pose.t],
            "rotate_deg": _euler_deg(pose.R),
            "matrix": [[round(float(v), 9) for v in row] for row in public_matrix],
            "fixed": bool(part.fixed),
        }

    allow: set[tuple[str, str]] = set()
    for mate in mates:
        if mate.get("allow_interference") is True:
            allow.add(tuple(sorted((str(mate.get("a")), str(mate.get("b"))))))
    for row in model.get("allow_interference") or []:
        if isinstance(row, Mapping):
            allow.add(tuple(sorted((str(row.get("a")), str(row.get("b"))))))
    collision = collision_report(world_meshes, allow=allow)
    clearance_cfg = model.get("clearance") or {}
    threshold = float(clearance_cfg.get("threshold_mm", 5.0)) \
        if isinstance(clearance_cfg, Mapping) else 5.0
    clearance = clearance_report(world_meshes, threshold_mm=threshold)

    composite = concat([world_meshes[p.id] for p in placed.values()])
    metrics = metrology.measure(composite, wall=False, dihedral=True,
                                curvature=False)
    metrics["bbox_mm"] = metrology.bbox_mm(composite)

    from .assembly_advanced import mass_properties as _mass_props
    mp = _mass_props({"parts": placed, "part_meshes": world_meshes})

    assembly = {
        "part_count": len(placed),
        "parts": part_reports,
        "mates": solved["mates"],
        "conflicts": solved["conflicts"],
        "conflict_analysis": solved.get("conflict_analysis") or [],
        "worst_residual_mm": solved["worst_residual_mm"],
        "dof": solved["dof"],
        "solver": solved["solver"],
        "collision": collision,
        "clearance": clearance,
        "mass_properties": mp,
        "placements": placements,
        "attachments": attachments,
        "allow_interference": [list(p) for p in sorted(allow)],
        "units": "mm",
        "exact": False,
        "ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }
    return {
        "parts": placed,
        "part_meshes": world_meshes,
        "placements": placements,
        "mesh": composite,
        "metrics": metrics,
        "mass_properties": mp,
        "assembly": assembly,
        "status": solved["status"],
    }


def _no_solve(parts: list[Part], mates: list[dict], *, tol_mm: float = 0.01) -> dict:
    part_map = {p.id: p for p in parts}
    for mate in mates:
        if str(mate.get("type") or "").lower() == "lock":
            a, b = str(mate.get("a")), str(mate.get("b"))
            dpa, dpb = _default_ports(mate, "lock")
            fa = _frame_for(part_map[a], str(mate.get("port_a") or dpa))
            fb = _frame_for(part_map[b], str(mate.get("port_b") or dpb))
            mate["_initial_rel"] = (fa.axes.T @ (fb.origin - fa.origin),
                                    fa.axes.T @ fb.axes)
    rows, spans = mate_residuals(mates, part_map, weighted=False)
    report = []
    for entry in spans:
        lo, hi = entry["span"]
        block = rows[lo:hi]
        norm = float(np.linalg.norm(block)) if len(block) else 0.0
        report.append(dict(entry, residual_mm=round(norm * 1000.0, 6),
                           max_mm=round(float(np.max(np.abs(block)) if len(block)
                                              else 0.0) * 1000.0, 6),
                           ok=bool(norm <= float(tol_mm) / 1000.0),
                           rows_values=[round(float(v), 9) for v in block]))
    return {
        "status": "not_solved",
        "parts": {p.id: p for p in parts},
        "mates": report,
        "conflicts": [m for m in report if not m["ok"]],
        "worst_residual_mm": round(max((m["residual_mm"] for m in report),
                                       default=0.0), 6),
        "dof": {"dof": None, "note": "solve disabled"},
        "solver": {"status": "skipped", "nfev": 0},
        "scale_mm": 0.0,
        "tolerance_mm": float(tol_mm),
    }


def _euler_deg(R: np.ndarray) -> list[float]:
    """XYZ Euler degrees that reproduce R (Rz Ry Rx)."""
    R = np.asarray(R, dtype=np.float64)
    sy = -float(R[2, 0])
    sy = max(-1.0, min(1.0, sy))
    ry = math.asin(sy)
    if abs(math.cos(ry)) > 1e-8:
        rx = math.atan2(float(R[2, 1]), float(R[2, 2]))
        rz = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        rx = math.atan2(-float(R[1, 2]), float(R[1, 1]))
        rz = 0.0
    return [round(math.degrees(rx), 6), round(math.degrees(ry), 6),
            round(math.degrees(rz), 6)]


# -------------------------------------------------------------------- verify

def _check(checks: list[dict], cid: str, ok: bool, severity: str = "error",
           value=None, expected=None, message=None, fix=None) -> dict:
    row = {
        "id": str(cid),
        "ok": bool(ok),
        "severity": str(severity),
        "value": _plain(value),
        "expected": _plain(expected),
        "message": str(message) if message is not None
        else ("ok" if ok else "%s failed" % cid),
        "fix": None if ok else (fix or "inspect the assembly and re-run verify"),
    }
    checks.append(row)
    return row


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _rows(value):
    if value is None:
        return []
    if isinstance(value, Mapping):
        return [value]
    return [x for x in value if isinstance(x, Mapping)]


def perceive(build_result: Mapping, *,
             views: Sequence[str] = ("front", "top", "iso"),
             width: int = 44,
             include_part_pheromone: bool = False) -> dict:
    """Perceptually inspect a built assembly (multi-part X-Ray, mate sonar, pheromone graph)."""
    from . import assembly_perception
    return assembly_perception.perceive_assembly(
        build_result, views=views, width=width,
        include_part_pheromone=include_part_pheromone,
    )


def verify(build_result: Mapping, *,
           constraints: Mapping | None = None,
           level: str = "standard",
           perceptual: bool = False) -> dict:
    """Turn an assembly build into a three-state receipt with fixes."""
    t0 = time.perf_counter()
    level = str(level or "standard").lower()
    if level not in ("basic", "standard", "strict"):
        level = "standard"
    cons = dict(constraints or {})
    checks: list[dict] = []
    asm = build_result.get("assembly") or {}

    for part in asm.get("parts") or []:
        pid = part.get("id")
        m = part.get("metrics") or {}
        _check(checks, "part.%s.closed" % pid, bool(m.get("closed")),
               "error", m.get("closed"), True,
               "part %s is a closed solid" % pid if m.get("closed")
               else "part %s is not closed" % pid,
               "fix the part geometry; an open part has no reliable inside")
        _check(checks, "part.%s.volume" % pid,
               float(m.get("volume_mm3") or 0.0) > 1e-6, "error",
               m.get("volume_mm3"), "> 0",
               "part %s has positive volume" % pid if
               float(m.get("volume_mm3") or 0.0) > 1e-6
               else "part %s has zero volume" % pid,
               "rebuild the part or check its boolean inputs")

    # Reuse the mesh verifier for declared approximation failures, without
    # remeasuring every ordinary part or applying whole-assembly dimensions
    # to a local part. Only retain failures; disconnected part geometry is
    # legitimate unless a component-count constraint says otherwise.
    for pid, mesh in (build_result.get("part_meshes") or {}).items():
        if not (mesh.meta.get("issues") or mesh.meta.get("geometry_provenance")
                or mesh.meta.get("parts")
                or (mesh.meta.get("nurbs") or {}).get("target_met") is False):
            continue
        quality = verifymod.verify(mesh, level=level)
        checks.extend(dict(c, id="part.%s.%s" % (pid, c["id"]))
                      for c in quality["checks"]
                      if not c["ok"] and c["id"] != "components")

    for mate in asm.get("mates") or []:
        mid = mate.get("id")
        _check(checks, "mate.%s" % mid, bool(mate.get("ok")),
               "error", mate.get("residual_mm"), "<= tolerance",
               "mate %s is satisfied" % mid if mate.get("ok")
               else "mate %s cannot be satisfied (conflict)" % mid,
               "loosen the offset, change the port, or remove the redundant mate")

    dof = asm.get("dof") or {}
    require = bool(cons.get("fully_constrained", False))
    if require and dof.get("dof") is None:
        _check(checks, "dof", False, "error", None, "0",
               "remaining DOF was not measured",
               "enable the pose solver and use a smaller verified assembly")
    if dof.get("dof") is not None:
        _check(checks, "dof", (not require) or int(dof.get("dof") or 0) == 0,
               "warn" if not require else "error",
               dof.get("dof"), "0" if require else "informational",
               "assembly has %s remaining DOF" % dof.get("dof")
               if dof.get("dof") else "assembly is fully constrained",
               "add mates to remove the remaining degrees of freedom")

    collision = asm.get("collision") or {}
    unresolved = collision.get("unresolved") or []
    if unresolved:
        _check(checks, "collision.measurement", False, "error", unresolved,
               "all candidate pairs measured reliably",
               "interference could not be determined for %d pair(s)" % len(unresolved),
               "restore the boolean backend and re-run verify; voxel estimates "
               "cannot certify no interference")
    collisions = collision.get("collisions") or []
    _check(checks, "collision", not collisions and not unresolved, "error",
           [{"a": c.get("a"), "b": c.get("b"),
             "volume_mm3": c.get("volume_mm3")} for c in collisions],
           "no unintended interference",
           "interference is unresolved" if unresolved else (
               "no unintended interference" if not collisions
               else "%d part pair(s) interfere" % len(collisions)),
           "move the parts apart, adjust mates, or declare allow_interference")

    envelope = cons.get("envelope")
    bbox = (build_result.get("metrics") or {}).get("bbox_mm") or {}
    if envelope:
        mn = list(envelope.get("min") or [None, None, None])
        mx = list(envelope.get("max") or [None, None, None])
        for i, axis in enumerate("xyz"):
            lo = None if i >= len(mn) else mn[i]
            hi = None if i >= len(mx) else mx[i]
            got = bbox.get("min") if bbox else None
            got_max = bbox.get("max") if bbox else None
            ok = ((lo is None or (got and got[i] >= float(lo))) and
                  (hi is None or (got_max and got_max[i] <= float(hi))))
            _check(checks, "envelope.%s" % axis, ok, "error",
                   {"min": got[i] if got else None,
                    "max": got_max[i] if got_max else None},
                   {"min": lo, "max": hi},
                   "assembly envelope %s inside bounds" % axis if ok
                   else "assembly envelope %s outside bounds" % axis,
                   "move parts or reduce the overall size")

    # Pair constraints use part names exactly as declared.
    part_meshes = build_result.get("part_meshes") or {}
    for i, row in enumerate(_rows(cons.get("clearance"))):
        a, b = row.get("a"), row.get("b")
        need = float(row.get("min", row.get("min_mm", 0.0)))
        if a not in part_meshes or b not in part_meshes:
            _check(checks, "clearance.%d" % i, False, "error",
                   {"a": a, "b": b}, ">=%s" % need,
                   "clearance references an unknown part",
                   "available parts: %s" % ", ".join(sorted(part_meshes)))
            continue
        info = probe.clearance(part_meshes[a], part_meshes[b])
        lower = info.get("lower_bound_mm")
        ok = lower is not None and float(lower) + 1e-9 >= need
        _check(checks, "clearance.%d" % i, ok, "error",
               {"a": a, "b": b, "min_mm": info["min_mm"],
                "lower_bound_mm": lower, "upper_bound_mm": info.get("upper_bound_mm"),
                "exact": False}, ">=%s" % need,
               "clearance %s/%s is certified by its lower bound" % (a, b) if ok
               else "clearance %s/%s is below the limit or not certified" % (a, b),
               "increase the separation or obtain a tighter certified distance; "
               "the sampled estimate alone cannot prove minimum clearance")

    for i, row in enumerate(_rows(cons.get("interference"))):
        a, b = row.get("a"), row.get("b")
        cap = float(row.get("max", row.get("max_mm3", 1e-6)))
        if a not in part_meshes or b not in part_meshes:
            _check(checks, "interference.%d" % i, False, "error",
                   {"a": a, "b": b}, "<=%s mm3" % cap,
                   "interference references an unknown part",
                   "available parts: %s" % ", ".join(sorted(part_meshes)))
            continue
        info = probe.interference(part_meshes[a], part_meshes[b])
        got = float(info.get("volume_mm3_unrounded", info.get("volume_mm3")) or 0.0)
        ok = bool(info.get("reliable")) and got <= cap
        _check(checks, "interference.%d" % i, ok, "error",
               {"a": a, "b": b, "volume_mm3": got,
                "status": info.get("status"), "method": info.get("method"),
                "error": info.get("error")}, "<=%s" % cap,
               "interference %s/%s is unresolved" % (a, b) if not info.get("reliable")
               else ("interference %s/%s within allowance" % (a, b) if ok
                     else "interference %s/%s exceeds the allowance" % (a, b)),
               "restore the boolean backend or adjust the mate offset; "
               "declare allow_interference only for intentional overlap")

    # Whole-assembly dimensions/topology use the same predicates as a single
    # model. Keep the existing assembly-specific DOF, envelope and pair gates;
    # an unconstrained assembly does not pay for another full mesh analysis.
    general = {key: value for key, value in cons.items()
               if key not in {"fully_constrained", "envelope", "clearance", "interference"}}
    if general:
        mesh = build_result.get("mesh")
        if mesh is None:
            _check(checks, "constraints.mesh", False, "error", None, "assembled mesh",
                   "whole-assembly constraints require the final world mesh",
                   "rebuild the assembly before verification")
        else:
            receipt = verifymod.verify(mesh, constraints=general, level=level,
                                       parts=part_meshes)
            # An assembly intentionally contains multiple connected components.
            # Explicit n_components is a separate check and remains enforced.
            checks.extend(c for c in receipt["checks"] if c["id"] != "components")

    evaluated = [c for c in checks if not c.get("skipped")]
    failed = [c for c in evaluated if not c["ok"]]
    errors = [c for c in failed if c["severity"] == "error"]
    warns = [c for c in failed if c["severity"] != "error"]
    verdict = "fail" if errors else ("degraded" if warns else "pass")
    issues = [{"check": c["id"], "severity": c["severity"],
               "value": c["value"], "expected": c["expected"],
               "message": c["message"], "fix": c["fix"]} for c in failed]
    score = round((len(evaluated) - len(failed)) / max(1, len(evaluated)), 4)
    receipt = {
        "method": "atta.assembly.verify/v1",
        "verdict": verdict,
        "level": level,
        "score": score,
        "checks": checks,
        "issues": issues,
        "skipped": [c for c in checks if c.get("skipped")],
        "assembly": asm,
        "metrics": _plain(build_result.get("metrics") or {}),
        "ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }
    if perceptual:
        perc = perceive(build_result, views=("front", "top", "iso"), width=40)
        receipt["perceptual"] = perc
        receipt["perceptual_diagnostics"] = perc.get("diagnostics") or []
    return receipt


# -------------------------------------------------------------------- export

def _export_assembly_step(build_result: Mapping, path) -> dict:
    """Export the exact graph parts of an assembly as one placed STEP compound.

    Mesh-only parts (NURBS, field trees, recipes) have no analytic B-rep and
    are reported as omissions instead of being converted into a fake STEP.
    """
    from . import brep
    try:
        import build123d as b
        from OCP.gp import gp_Trsf
    except ImportError as exc:  # optional exact backend
        raise AttaError("brep_unavailable",
                        "STEP export requires build123d/OCCT: %s" % exc,
                        path="formats.step",
                        fix="install the optional CAD extra, or request GLB/OBJ/STL") from exc

    parts = build_result.get("parts") or {}
    shapes, exported, omitted = [], [], []
    for pid, part in parts.items():
        spec = part.spec or {}
        if str(spec.get("kind") or "") != "graph":
            omitted.append({"part": pid, "code": "brep_unsupported",
                            "message": "part source is not supported by the assembly STEP exporter",
                            "path": "parts.%s" % pid,
                            "fix": "inline a supported graph, or request GLB/OBJ/STL"})
            continue
        try:
            report = brep.build_graph(spec)
        except AttaError as exc:
            if exc.code != "brep_unsupported":
                # An exact-backend failure is not evidence of mesh-only
                # geometry. Abort this STEP and preserve the actionable error.
                raise
            omitted.append({"part": pid, **exc.to_dict()})
            continue
        R = np.asarray(part.pose.R, dtype=float)
        t = np.asarray(part.pose.t, dtype=float) * 1000.0
        trsf = gp_Trsf()
        trsf.SetValues(
            float(R[0, 0]), float(R[0, 1]), float(R[0, 2]), float(t[0]),
            float(R[1, 0]), float(R[1, 1]), float(R[1, 2]), float(t[1]),
            float(R[2, 0]), float(R[2, 1]), float(R[2, 2]), float(t[2]))
        shapes.append(report["shape"].moved(b.Location(trsf)))
        exported.append(pid)
    if not shapes:
        raise AttaError("brep_unsupported",
                        "no assembly part has an exact STEP representation",
                        path="formats.step",
                        fix="request GLB/OBJ/STL, or rebuild parts as supported graphs",
                        details={"omitted": omitted})
    compound = b.Compound(shapes)
    b.export_step(compound, str(path), unit=b.Unit.MM)
    size = path.stat().st_size if path.exists() else 0
    if size <= 0:
        raise AttaError("brep_export", "STEP export produced no bytes",
                        path="path", fix="check write permissions")
    import hashlib
    return {"path": str(path), "format": "step", "ok": True,
            "backend": "brep", "bytes": int(size),
            "parts": exported, "omitted": omitted,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def export_scene(build_result: Mapping, *, formats=("glb", "obj", "stl"),
                 outdir=None, stem: str = "assembly") -> dict:
    """Export the assembly with trimesh (preserves part names in GLB)."""
    from pathlib import Path
    import hashlib
    import trimesh

    wanted = [str(f).lower() for f in formats]
    out = Path(outdir).expanduser().resolve() if outdir else Path.cwd()
    out.mkdir(parents=True, exist_ok=True)
    files: list[dict] = []
    errors: list[dict] = []
    part_meshes = build_result.get("part_meshes") or {}
    placements = build_result.get("placements") or {}

    def add(path, kind, part=None, ok=True, error=None):
        row = {"path": str(path), "format": kind, "ok": bool(ok),
               "part": part}
        if path.exists():
            row["bytes"] = int(path.stat().st_size)
            row["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        if error:
            row["error"] = str(error)
        files.append(row)

    if "glb" in wanted or "gltf" in wanted:
        try:
            scene = trimesh.Scene()
            for pid, mesh in part_meshes.items():
                tm = trimesh.Trimesh(vertices=np.asarray(mesh.verts),
                                     faces=np.asarray(mesh.faces),
                                     process=False)
                scene.add_geometry(tm, node_name=str(pid),
                                   geom_name=str(pid))
            path = out / ("%s.glb" % stem)
            scene.export(str(path), file_type="glb")
            add(path, "glb")
        except Exception as exc:  # noqa: BLE001 - report, do not hide
            errors.append({"format": "glb", "error": "%s: %s"
                           % (type(exc).__name__, exc)})

    for pid, mesh in part_meshes.items():
        tm = trimesh.Trimesh(vertices=np.asarray(mesh.verts),
                             faces=np.asarray(mesh.faces), process=False)
        safe = str(pid).replace("/", "_")
        for fmt in wanted:
            if fmt in ("glb", "gltf", "step"):
                continue
            try:
                path = out / ("%s_%s.%s" % (stem, safe, fmt))
                tm.export(str(path), file_type=fmt)
                add(path, fmt, part=pid)
            except Exception as exc:  # noqa: BLE001
                errors.append({"format": fmt, "part": pid,
                               "error": "%s: %s" % (type(exc).__name__, exc)})

    if "step" in wanted:
        path = out / ("%s.step" % stem)
        try:
            row = _export_assembly_step(build_result, path)
            files.append(row)
            for omitted in row.get("omitted") or []:
                errors.append({"format": "step", **omitted})
        except AttaError as exc:
            errors.append({"format": "step", "error": exc.to_dict()})
        except Exception as exc:  # noqa: BLE001
            errors.append({"format": "step",
                           "error": "%s: %s" % (type(exc).__name__, exc)})
    return {"files": files, "errors": errors, "outdir": str(out)}


# Re-export Atta 1.3.1beta advanced assembly engines
from .assembly_advanced import (  # noqa: E402, F401
    MATERIAL_DENSITY_G_CM3,
    mass_properties,
    resolve_collisions,
    seat_contact,
    sweep_motion,
    tolerance_stack,
)



__all__ = [
    "MATE_TYPES", "Pose", "Port", "Part", "PortFrame", "build", "verify",
    "solve_poses", "mate_residuals", "broadphase", "collision_report",
    "clearance_report", "export_scene", "euler_xyz_matrix", "rotvec_matrix",
]
