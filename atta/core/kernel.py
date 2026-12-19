# -*- coding: utf-8 -*-
"""Atta v1.3.6 ("gauss-core") pure modular core kernel.

Implements the four core agent verbs plus ``doctor`` with zero eager imports
of heavy optional subsystems (``atta.engine``, ``atta.assembly``,
``atta.solve``, ``atta.sculpt``, ``atta.seeds``, ``atta.blender``,
``atta.brep``, or ``atta.families.*``).
"""

from __future__ import annotations

import copy
import importlib
import importlib.metadata
import importlib.util
import inspect as _py_inspect
import json
import math
import os
from pathlib import Path
import platform
import shutil
import sys
import time
from collections.abc import Mapping
from typing import Any

from atta.errors import AttaError
from atta.version import CODENAME, SCHEMA_DELIVER, VERSION
from .registry import MODULES, PROFILES, REGISTRY

__all__ = [
    "doctor",
    "model",
    "inspect",
    "deliver",
    "module",
    "load_model",
    "load_model_with_parts",
    "normalize_finish",
    "jsonable",
]

_DEFAULT_NATIVE_FORMATS = ("glb", "3mf", "stl", "obj")
_DEFAULT_PREVIEW_MODES = ("quad", "lit", "zebra", "curvature", "normal", "depth", "matcap")
_BEVEL_POLICY_TEXT = (
    "B-Rep fillet/chamfer for hard-surface; "
    "SDF smooth_union/sculpt_field for organic; no generic mesh bevel"
)


# --------------------------------------------------------------------------- #
# Pure lightweight helpers (zero heavy imports)
# --------------------------------------------------------------------------- #


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000.0, 2)


def _no_progress(value: int, message: str) -> None:
    """Default when no transport has supplied a progress callback."""


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(k): jsonable(v)
            for k, v in value.items()
            if not (isinstance(k, str) and k.startswith("_"))
        }
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    tolist = getattr(value, "tolist", None)
    if callable(tolist) and not isinstance(value, (str, bytes)):
        try:
            return jsonable(tolist())
        except Exception:  # noqa: BLE001
            return None
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ValueError, ModuleNotFoundError):
        return False


def _probe_blender_light() -> dict[str, Any]:
    """Check optional Blender binary presence without importing ``atta.blender``."""
    env_path = os.environ.get("ATTA_BLENDER")
    if env_path and Path(env_path).is_file():
        return {
            "installed": True,
            "path": str(Path(env_path).resolve()),
            "required": False,
            "note": "optional studio plugin (enable via atta_module profile='studio')",
        }
    found = shutil.which("blender")
    return {
        "installed": bool(found),
        "path": found,
        "required": False,
        "note": "optional studio plugin; never required for core CAD, export, or native_numpy preview",
    }


def normalize_finish(public: Mapping | None, material: str | None = None) -> dict[str, Any]:
    """Normalize a finish dict without touching ``atta.blender``."""
    src = dict(public or {})
    bevel_in = src.get("bevel") if isinstance(src.get("bevel"), Mapping) else {}
    width_m = 0.0
    if "bevel_mm" in src and src["bevel_mm"] is not None:
        width_m = max(0.0, float(src["bevel_mm"])) / 1000.0
    elif "width_mm" in bevel_in and bevel_in["width_mm"] is not None:
        width_m = max(0.0, float(bevel_in["width_mm"])) / 1000.0
    elif "width" in bevel_in and bevel_in["width"] is not None:
        width_m = max(0.0, float(bevel_in["width"]))

    smooth_deg = float(
        src.get("smooth_deg")
        if src.get("smooth_deg") is not None
        else src.get("smooth_angle_deg", 35.0)
    )
    out: dict[str, Any] = {
        "smooth": bool(src.get("smooth", True)),
        "smooth_angle_deg": smooth_deg,
        "bevel": {
            "width": width_m,
            "segments": max(1, int(src.get("bevel_segments", bevel_in.get("segments", 2)))),
            "angle_deg": float(src.get("bevel_angle_deg", bevel_in.get("angle_deg", 30.0))),
        },
    }
    mat = material or src.get("material")
    if mat:
        out["material"] = str(mat)
    return out


def _public_finish(finish: Mapping | None) -> dict[str, Any]:
    f = finish or {}
    out: dict[str, Any] = {
        "smooth": bool(f.get("smooth", True)),
        "smooth_deg": float(f.get("smooth_angle_deg", f.get("smooth_deg", 35.0))),
    }
    bevel = f.get("bevel") if isinstance(f.get("bevel"), Mapping) else {}
    w_m = float(bevel.get("width", 0.0) or 0.0)
    if w_m > 0.0:
        out["bevel_mm"] = round(w_m * 1000.0, 6)
        out["bevel_segments"] = max(1, int(bevel.get("segments", 2)))
        out["bevel_angle_deg"] = float(bevel.get("angle_deg", 30.0))
    if f.get("material"):
        out["material"] = str(f["material"])
    return out


def _check_bevel(finish: Mapping | None, *, strict: bool = False) -> dict[str, Any]:
    try:
        from . import bevel_policy as _bp
        return _bp.check_finish_bevel(dict(finish) if isinstance(finish, Mapping) else None, strict=strict)
    except ImportError:
        bevel_mm = 0.0
        if isinstance(finish, Mapping):
            if finish.get("bevel_mm"):
                bevel_mm = float(finish["bevel_mm"])
            elif isinstance(finish.get("bevel"), Mapping) and finish["bevel"].get("width"):
                bevel_mm = float(finish["bevel"]["width"]) * 1000.0
        if bevel_mm > 0.0:
            return {
                "has_mesh_bevel": True,
                "bevel_mm": round(bevel_mm, 6),
                "policy": "no_generic_mesh_bevel",
                "action": "skipped_in_core",
                "warning": _BEVEL_POLICY_TEXT,
            }
        return {
            "has_mesh_bevel": False,
            "bevel_mm": 0.0,
            "policy": "no_generic_mesh_bevel",
            "action": "clean",
        }


# --------------------------------------------------------------------------- #
# Model loading (state -> Mesh + optional assembly parts)
# --------------------------------------------------------------------------- #


def _require_record(model_id: str | None) -> dict[str, Any]:
    from atta import state

    rec = state.get(model_id) if model_id else state.last()
    if not rec:
        raise AttaError(
            "no_models",
            "no model found in workspace" if not model_id else f"model {model_id!r} not found",
            path="model_id",
            fix="build a model with atta_model first, or pass a valid model_id",
        )
    return rec


def load_model_with_parts(
    model_id: str | None = None,
) -> tuple[dict[str, Any], Any, dict[str, Any], dict[str, Any] | None]:
    """Rebuild ``(record, mesh, finish, parts_dict_or_None)`` from workspace state."""
    from atta import features, spec as specmod, state

    rec = _require_record(model_id)
    key = rec.get("cached_mesh_key")
    if rec.get("kind") == "sculpt_asset":
        # The spec describes the parent, not the edits. Never rebuild it as this asset.
        fix = ("restore the model's _atta/models.json entry and _atta/cache/<key>.npz "
               "from backup, or reapply the edit to the parent model")
        try:
            cached = state.load_mesh(key) if isinstance(key, str) and key else None
        except Exception:  # noqa: BLE001 - malformed NPZs can also raise ZIP and codec errors
            cached = None
        if cached is None:
            raise AttaError(
                "sculpt_mesh_unavailable", "edited mesh for model %r is missing or unreadable" % rec.get("model_id"),
                path="cached_mesh_key", fix=fix, details={"cached_mesh_key": key},
            )
        actual = cached.hash()
        if actual != rec.get("mesh_hash"):
            raise AttaError(
                "sculpt_mesh_mismatch", "edited mesh does not match model %r" % rec.get("model_id"),
                path="mesh_hash", fix=fix, details={"expected": rec.get("mesh_hash"), "actual": actual},
            )
    else:
        cached = state.load_mesh(str(key)) if key else None
    if cached is not None:
        finish = rec.get("finish") or normalize_finish(None, material=rec.get("material"))
        return rec, cached, finish, None

    spec_obj = rec.get("spec")
    if not isinstance(spec_obj, dict):
        raise AttaError(
            "bad_record",
            f"model {rec.get('model_id')!r} has no spec to rebuild from",
            path="model_id",
            fix="rebuild with atta_model",
        )
    comp = specmod.compile_spec(spec_obj)
    if not comp.get("ok"):
        raise AttaError(
            "rebuild_failed",
            f"model {rec.get('model_id')!r} could not be compiled from spec",
            path="spec",
            fix="fix spec validation errors and rebuild",
            details=jsonable(comp.get("errors")),
        )
    c = comp["compiled"]
    if c["kind"] == "assembly":
        asm_mod = importlib.import_module("atta.modules.assembly")
        built = asm_mod.rebuild_assembly(spec_obj, quality=c["quality"])
        finish = rec.get("finish") or normalize_finish(
            spec_obj.get("finish"), material=spec_obj.get("material")
        )
        raw_pm = built.get("part_meshes") or (built.get("assembly") or {}).get("part_meshes")
        parts_out: Any = raw_pm
        if isinstance(raw_pm, Mapping):
            part_objs = built.get("parts") or {}
            parts_out = []
            for pid, pmesh in raw_pm.items():
                pobj = part_objs.get(pid) if isinstance(part_objs, Mapping) else None
                pmat = getattr(pobj, "material", None) if pobj is not None else None
                parts_out.append({
                    "id": str(pid),
                    "mesh": pmesh,
                    "material": pmat or (None if rec.get("material_defaulted") else spec_obj.get("material")),
                })
        return rec, built["mesh"], finish, parts_out

    if c["kind"] == "recipe":
        recipes = importlib.import_module("atta.recipes")
        recipe = recipes.get(c["recipe"])
        mesh, base_finish = recipe.build_shape(c["params_m"], c["quality"])
        finish = rec.get("finish") or normalize_finish(
            {**(base_finish or {}), **(spec_obj.get("finish") or {})},
            material=spec_obj.get("material"),
        )
        return rec, mesh, finish, None

    mesh = features.evaluate(
        c["features"],
        params=c.get("params_m") or {},
        units=c.get("units", "mm"),
        output=c.get("output"),
        vars=c.get("vars"),
        macros=c.get("macros"),
    )
    finish = rec.get("finish") or normalize_finish(
        spec_obj.get("finish"), material=spec_obj.get("material")
    )
    return rec, mesh, finish, None


def load_model(model_id: str | None = None) -> tuple[dict[str, Any], Any, dict[str, Any]]:
    rec, mesh, finish, _ = load_model_with_parts(model_id)
    return rec, mesh, finish


# --------------------------------------------------------------------------- #
# 0. doctor
# --------------------------------------------------------------------------- #


def doctor(deep: bool = False) -> dict[str, Any]:
    """Fast, zero-heavy-import environment and kernel self-check."""
    t0 = time.perf_counter()
    from atta import features, state

    deps = {
        "numpy": _pkg_version("numpy"),
        "scipy": _pkg_version("scipy"),
        "trimesh": _pkg_version("trimesh"),
        "manifold3d": _pkg_version("manifold3d"),
        "pillow": _pkg_version("pillow") or _pkg_version("Pillow"),
        "build123d": _pkg_version("build123d"),
        "ezdxf": _pkg_version("ezdxf"),
    }

    has_brep = _has_module("build123d")
    has_ezdxf = _has_module("ezdxf")
    native_formats = list(_DEFAULT_NATIVE_FORMATS)
    all_formats = list(native_formats) + ["dxf", "svg_drawing"]
    if has_brep:
        all_formats.append("step")

    try:
        from . import export as _exp
        native_formats = list(getattr(_exp, "NATIVE_MESH_FORMATS", native_formats))
        all_formats = list(getattr(_exp, "ALL_FORMATS", all_formats))
    except ImportError:
        pass

    preview_modes = list(_DEFAULT_PREVIEW_MODES)
    try:
        from . import preview as _prev
        preview_modes = list(getattr(_prev, "PREVIEW_MODES", preview_modes))
    except ImportError:
        pass

    bevel_summary = _BEVEL_POLICY_TEXT
    try:
        from . import bevel_policy as _bp
        bevel_summary = getattr(_bp, "BEVEL_POLICY_SUMMARY", bevel_summary)
    except ImportError:
        pass

    studio_plugin = _probe_blender_light()
    workspace = state.workspace()

    checks: list[dict[str, Any]] = [
        {
            "id": "numpy",
            "ok": bool(deps["numpy"]),
            "severity": "error",
            "value": deps["numpy"],
            "message": "numpy available" if deps["numpy"] else "numpy missing",
        },
        {
            "id": "features",
            "ok": len(features.FEATURE_OPS) > 0,
            "severity": "error",
            "value": len(features.FEATURE_OPS),
            "message": f"{len(features.FEATURE_OPS)} declarative ops registered (lazy)",
        },
        {
            "id": "workspace_writable",
            "ok": os.access(workspace, os.W_OK),
            "severity": "error",
            "value": str(workspace),
            "message": "workspace writable",
            "fix": None if os.access(workspace, os.W_OK) else "set ATTA_HOME to a writable path",
        },
        {
            "id": "native_export",
            "ok": True,
            "severity": "info",
            "value": native_formats,
            "message": "Blender-free native mesh export ready",
        },
        {
            "id": "native_preview",
            "ok": True,
            "severity": "info",
            "value": preview_modes,
            "message": "Blender-free native_numpy preview ready",
        },
    ]

    smoke = None
    if deep:
        t1 = time.perf_counter()
        try:
            m = features.evaluate([
                {"id": "cube", "op": "box", "args": {"size": [10, 10, 10]}},
            ])
            topo = m.topology()
            smoke = {
                "ok": bool(topo["closed"]),
                "closed": bool(topo["closed"]),
                "volume_mm3": round(m.volume() * 1e9, 3),
                "ms": _ms(t1),
            }
            checks.append({
                "id": "smoke_cube",
                "ok": smoke["ok"],
                "severity": "error",
                "value": smoke,
                "message": "10 mm cube built and watertight",
            })
        except Exception as exc:  # noqa: BLE001
            smoke = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            checks.append({
                "id": "smoke_cube",
                "ok": False,
                "severity": "error",
                "value": smoke,
                "message": "10 mm cube build failed",
            })

    errors = [c for c in checks if not c["ok"] and c["severity"] == "error"]
    return {
        "ok": not errors,
        "version": VERSION,
        "codename": CODENAME,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "profile": REGISTRY.active_profile(),
        "enabled_modules": REGISTRY.enabled_modules(),
        "loaded_modules": REGISTRY.loaded_modules(),
        "available_modules": list(MODULES),
        "profiles": {k: list(v) for k, v in PROFILES.items()},
        "features": len(features.FEATURE_OPS),
        "recipes": [],
        "export": {
            "native_formats": native_formats,
            "brep_formats": ["step"] if has_brep else [],
            "drawing_formats": ["dxf", "svg_drawing"],
            "ezdxf_available": has_ezdxf,
            "all_formats": all_formats,
            "blender_required": False,
        },
        "preview": {
            "backend": "native_numpy",
            "modes": preview_modes,
            "blender_required": False,
        },
        "bevel_policy": bevel_summary,
        "optional_studio_plugin": studio_plugin,
        "deps": deps,
        "workspace": str(workspace),
        "models": len(state.load()["models"]),
        "checks": checks,
        "smoke": smoke,
        "ms": _ms(t0),
    }


# --------------------------------------------------------------------------- #
# 1. model
# --------------------------------------------------------------------------- #


def _commit_graph(
    mesh,
    spec_obj: dict[str, Any],
    finish: dict[str, Any],
    *,
    name: str,
    kind: str,
    quality: str,
    params_display: dict[str, Any],
    expected_genus: Any,
    applied_patches: list[Any],
    recipe_id: str | None = None,
    material_defaulted: bool = False,
    preset: str | None = None,
    bevel_info: dict[str, Any] | None = None,
    patch_delta: dict[str, Any] | None = None,
    t0: float,
) -> dict[str, Any]:
    from atta import facts as factsmod, metrology, spec as specmod, state

    mesh_hash = mesh.hash()
    metrics = metrology.measure(mesh, wall=False, dihedral=True, curvature=False)
    geometry = jsonable(mesh.meta)
    record: dict[str, Any] = {
        "schema": state.SCHEMA,
        "model_id": state.new_id(mesh_hash),
        "name": str(name),
        "kind": kind,
        "recipe": recipe_id,
        "spec": jsonable(spec_obj),
        "spec_hash": specmod.spec_hash(spec_obj),
        "mesh_hash": mesh_hash,
        "params": jsonable(params_display),
        "geometry": geometry,
        "preset": preset,
        "quality": quality,
        "material": finish.get("material"),
        "finish": jsonable(finish),
        "expected_genus": expected_genus,
        "constraints": jsonable(spec_obj.get("constraints") or {}),
        "assumptions": jsonable(spec_obj.get("assumptions") or []),
        "metrics": jsonable(metrics),
        "objects": [str(name)],
        "created": _now(),
        "units": "mm",
        "exact": False,
        "artifacts": {},
    }
    if material_defaulted:
        record["material_defaulted"] = True
    rec_with_m = dict(record)
    rec_with_m["_metrics"] = metrics
    record["facts"] = jsonable(factsmod.facts(mesh, rec_with_m, wall=False, curvature=False))
    record = jsonable(record)
    state.put(record)

    out: dict[str, Any] = {
        "status": "ok",
        "model_id": record["model_id"],
        "name": record["name"],
        "kind": kind,
        "facts": record["facts"],
        "metrics": record["metrics"],
        "bbox_mm": record["metrics"].get("bbox_mm"),
        "volume_mm3": record["metrics"].get("volume_mm3"),
        "topology": record["metrics"].get("topology"),
        "bevel_policy": bevel_info or _check_bevel(finish),
        "applied_patches": jsonable(applied_patches),
        "ms": _ms(t0),
    }
    if patch_delta is not None:
        out["patch_delta"] = jsonable(patch_delta)
    return out


def model(
    spec: dict[str, Any] | None = None,
    *,
    model_id: str | None = None,
    patches: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
    op: str = "build",
    name: str | None = None,
    material: str | None = None,
    finish: dict[str, Any] | None = None,
    quality: str | None = None,
    progress=_no_progress,
) -> dict[str, Any]:
    """Build, patch, validate, preflight, or solve a 2D sketch from Spec v3."""
    t0 = time.perf_counter()
    from atta import features, spec as specmod

    action = str(op or "build").strip().lower()
    progress(15, f"Reading Spec v3 for {action}")
    valid_ops = ("build", "validate", "preflight", "sketch", "propose", "compile", "patch", "schema")
    if action not in valid_ops:
        raise AttaError(
            "bad_arguments",
            f"unknown model op {action!r}",
            path="op",
            fix="use one of: " + ", ".join(valid_ops),
        )

    if action == "schema":
        res = specmod.spec_schema()
        res["ms"] = _ms(t0)
        return jsonable(res)

    if action == "sketch":
        sketch2d = importlib.import_module("atta.sketch2d")
        sketch_obj = spec
        if isinstance(spec, Mapping):
            if "sketch" in spec and isinstance(spec["sketch"], Mapping):
                sketch_obj = spec["sketch"]
            elif isinstance(spec.get("model"), Mapping) and isinstance(spec["model"].get("sketch"), Mapping):
                sketch_obj = spec["model"]["sketch"]
        if not isinstance(sketch_obj, Mapping):
            raise AttaError(
                "bad_arguments",
                "op='sketch' requires a sketch dict in spec",
                path="spec",
                fix="pass spec={'points': ..., 'segments': ..., 'constraints': ...}",
            )
        solved = sketch2d.solve_sketch(dict(sketch_obj), include_ascii=True)
        return jsonable({"op": "sketch", **solved, "ms": _ms(t0)})

    # Resolve base spec (either passed directly or loaded from model_id / last)
    base_spec = spec
    inherited_default = False
    if base_spec is None and (model_id is not None or patches is not None or params is not None):
        rec = _require_record(model_id)
        base_spec = copy.deepcopy(rec.get("spec"))
        inherited_default = rec.get("material_defaulted", False)

    if base_spec is None:
        raise AttaError(
            "bad_arguments",
            f"op={action!r} requires a Spec v3 object or model_id",
            path="spec",
            fix="pass spec={'schema':'atta.spec/v3','model':{'kind':'graph','features':[...]}}",
        )

    if action == "validate":
        res = specmod.validate_spec(base_spec)
        res["op"] = "validate"
        res["ms"] = _ms(t0)
        return jsonable(res)

    if action == "preflight":
        res = specmod.preflight_spec(base_spec)
        res["op"] = "preflight"
        res["ms"] = _ms(t0)
        return jsonable(res)

    if action == "propose":
        res = specmod.propose_spec(base_spec)
        res["op"] = "propose"
        res["ms"] = _ms(t0)
        return jsonable(res)

    if action == "compile":
        res = specmod.compile_spec(base_spec)
        res["op"] = "compile"
        res["ms"] = _ms(t0)
        return jsonable(res)

    if action == "patch":
        if patches is None:
            raise AttaError("bad_arguments", "op='patch' requires patches", path="patches",
                            fix="pass patches={'params': ...} or {'features': ...}")
        res = specmod.patch_spec(base_spec, patches)
        res["op"] = "patch"
        res["ms"] = _ms(t0)
        return jsonable(res)

    # action == "build"
    validated = specmod.validate_spec(base_spec)
    if not validated.get("ok"):
        raise AttaError(
            "spec_invalid",
            "spec validation failed",
            path="$",
            fix="fix errors[] or run atta_model(op='preflight', spec=...)",
            details=jsonable(validated.get("errors")),
        )
    s = validated["spec"]
    # Validation fills in a material even on a bare geometry spec. Preserve
    # that distinction outside the spec so default quad views retain clay
    # and the assembly palette without changing the document or its hash.
    material_defaulted = inherited_default or (
        base_spec.get("material") is None and not (base_spec.get("finish") or {}).get("material")
    )
    if (material or (finish or {}).get("material")
            or isinstance(patches, Mapping) and patches.get("material")):
        material_defaulted = False
    kind = s["model"]["kind"]
    patch_applied: list[Any] = []
    patch_delta: dict[str, Any] | None = None

    if params or patches:
        if kind in ("graph", "assembly"):
            combined = copy.deepcopy(dict(patches or {}))
            if params and kind == "graph":
                merged_p = dict(params)
                if isinstance(combined.get("params"), Mapping):
                    merged_p.update(combined["params"])
                combined["params"] = merged_p
            elif params and kind == "assembly" and not patches:
                raise AttaError(
                    "patches_not_supported",
                    "params without patches only apply to graph or recipe specs",
                    path="params",
                    fix="use patches={'parts': {part_id: {'params': ...}}}",
                )
            patched = specmod.patch_spec(s, combined)
            if not patched.get("ok"):
                raise AttaError(
                    "patch_failed",
                    "spec patch failed",
                    path="patches",
                    fix="fix errors[] in patch result",
                    details=jsonable(patched.get("errors")),
                )
            s = patched["spec"]
            patch_applied = list(patched.get("applied_patches") or [])
            patch_delta = patched.get("delta")
        elif kind == "recipe":
            if params:
                merged = dict(s["model"].get("params") or {})
                merged.update(params)
                s["model"]["params"] = merged
            if patches is not None:
                patched = specmod.patch_spec(s, patches)
                if not patched.get("ok"):
                    raise AttaError(
                        "patch_failed",
                        "spec patch failed",
                        path="patches",
                        fix="fix errors[] in patch result",
                        details=jsonable(patched.get("errors")),
                    )
                s = patched["spec"]
                patch_applied = list(patched.get("applied_patches") or [])
                patch_delta = patched.get("delta")

    if quality:
        s["quality"] = str(quality).strip().lower()
    if name:
        s["name"] = str(name)
    if material:
        s["material"] = str(material)
    if finish:
        s["finish"] = dict(s.get("finish") or {})
        s["finish"].update(finish)

    # Check bevel policy cleanly and honestly
    effective_finish_raw = dict(s.get("finish") or {})
    if finish:
        effective_finish_raw.update(finish)
    bevel_info = _check_bevel(effective_finish_raw)

    progress(35, "Compiling validated spec")
    compiled = specmod.compile_spec(s)
    if not compiled.get("ok"):
        raise AttaError(
            "spec_compile_failed",
            "spec could not be compiled",
            path="$",
            fix="fix errors[] in compile output",
            details=jsonable(compiled.get("errors")),
        )
    c = compiled["compiled"]
    progress(55, "Building " + c["kind"] + " geometry")

    if c["kind"] == "assembly":
        asm_mod = importlib.import_module("atta.modules.assembly")
        res = asm_mod.build_and_commit(
            s,
            quality=c["quality"],
            name=s["name"],
            applied_patches=patch_applied,
            patch_delta=patch_delta,
        )
        if material_defaulted:
            from atta import state

            state.touch(res, material_defaulted=True)
        res["bevel_policy"] = bevel_info
        res["ms"] = _ms(t0)
        return jsonable(res)

    if c["kind"] == "recipe":
        recipes = importlib.import_module("atta.recipes")
        recipe = recipes.get(c["recipe"])
        resolved = recipe.resolve(patch=c["params_display"], preset=c["preset"])
        if getattr(resolved, "blocked", False):
            raise AttaError(
                "recipe_blocked",
                f"recipe {recipe.id} cannot build with these parameters",
                path="spec.model.params",
                details=jsonable(resolved.issues),
            )
        mesh, base_finish = recipe.build_shape(c["params_m"], c["quality"])
        finish_final = normalize_finish(
            {**(base_finish or {}), **(c.get("finish") or {})},
            material=c["material"],
        )
        s["finish"] = _public_finish(finish_final)
        s["material"] = finish_final.get("material") or c["material"]
        return _commit_graph(
            mesh,
            s,
            finish_final,
            name=s["name"],
            kind="recipe",
            quality=c["quality"],
            params_display=c["params_display"],
            expected_genus=recipe.expected_genus,
            applied_patches=list(patch_applied) + list(resolved.applied_patches or []),
            recipe_id=recipe.id,
            material_defaulted=material_defaulted,
            preset=c.get("preset"),
            bevel_info=bevel_info,
            patch_delta=patch_delta,
            t0=t0,
        )

    # Pure core graph evaluation (lazy ops load on demand inside evaluate)
    mesh = features.evaluate(
        c["features"],
        params=c.get("params_m") or {},
        units=c.get("units", "mm"),
        output=c.get("output"),
        vars=c.get("vars"),
        macros=c.get("macros"),
    )
    progress(80, "Measuring geometry and recording model")
    finish_final = normalize_finish(c.get("finish"), material=c.get("material"))
    s["finish"] = _public_finish(finish_final)
    s["material"] = finish_final.get("material") or c.get("material")
    return _commit_graph(
        mesh,
        s,
        finish_final,
        name=s["name"],
        kind="graph",
        material_defaulted=material_defaulted,
        quality=c["quality"],
        params_display=dict(c.get("params_display") or {}),
        expected_genus=(c.get("constraints") or {}).get("genus"),
        applied_patches=patch_applied,
        bevel_info=bevel_info,
        patch_delta=patch_delta,
        t0=t0,
    )


# --------------------------------------------------------------------------- #
# 2. inspect (measure + probe + diff + verify + native_numpy preview)
# --------------------------------------------------------------------------- #


def _run_probe(mesh, probe_spec: Any) -> dict[str, Any]:
    from atta import metrology, probe as probemod

    if isinstance(probe_spec, str):
        rows = [(probe_spec, {})]
    elif isinstance(probe_spec, Mapping):
        op = probe_spec.get("op") or probe_spec.get("name")
        rows = [(op, {k: v for k, v in probe_spec.items() if k not in ("op", "name")})]
    elif isinstance(probe_spec, (list, tuple)):
        rows = []
        for item in probe_spec:
            if isinstance(item, str):
                rows.append((item, {}))
            elif isinstance(item, Mapping):
                op = item.get("op") or item.get("name")
                rows.append((op, {k: v for k, v in item.items() if k not in ("op", "name")}))
            else:
                raise AttaError("bad_arguments", "probe rows must be strings or objects", path="probe")
    else:
        raise AttaError("bad_arguments", "probe must be a string, object, or list", path="probe")

    out: dict[str, Any] = {}
    for i, (raw_op, args) in enumerate(rows):
        op = str(raw_op or "").strip().lower()
        key = op or f"probe_{i}"
        if key in out:
            key = f"{key}_{i}"
        if op in ("bbox", "bounding_box"):
            out[key] = metrology.bbox_mm(mesh)
        elif op in ("topology", "topo"):
            out[key] = mesh.topology()
        elif op in ("metrology", "measure"):
            out[key] = metrology.measure(
                mesh, wall=True, dihedral=True, curvature=True,
                density_kg_m3=args.get("density_kg_m3"),
            )
        elif op in ("wall", "thickness"):
            out[key] = metrology.wall_thickness(
                mesh,
                max_samples=int(args.get("max_samples", 600)),
                seed=int(args.get("seed", 0)),
            )
        elif op == "dihedral":
            out[key] = metrology.dihedral(mesh)
        elif op == "curvature":
            out[key] = metrology.curvature(mesh)
        elif op in ("mass", "mass_properties"):
            out[key] = metrology.mass_properties(mesh, float(args.get("density_kg_m3", 7850.0)))
        elif op in ("raycast", "ray"):
            out[key] = probemod.raycast_grid(
                mesh,
                axis=args.get("axis", "z"),
                res=tuple(args.get("res", (32, 32))),
                bounds=args.get("bounds"),
                direction=int(args.get("direction", 1)),
            )
        elif op in ("silhouette", "sil"):
            out[key] = probemod.silhouette(
                mesh,
                views=tuple(args.get("views", ("front", "top", "left", "iso"))),
                res=int(args.get("res", 32)),
            )
        elif op in ("section", "slice"):
            out[key] = probemod.section(
                mesh,
                plane=args.get("plane", "z"),
                offset_mm=float(args.get("offset_mm", 0.0)),
                res=int(args.get("res", 64)),
            )
        elif op in ("clearance", "interference"):
            other_id = args.get("other") or args.get("other_model_id") or args.get("model_id")
            if not other_id:
                raise AttaError("bad_arguments", f"{op} probe needs other model_id", path="probe.other")
            _, other_mesh, _ = load_model(str(other_id))
            if op == "clearance":
                out[key] = probemod.clearance(mesh, other_mesh, max_samples=int(args.get("max_samples", 2000)))
            else:
                out[key] = probemod.interference(mesh, other_mesh)
        elif op == "nearest":
            pt = args.get("point_mm") or args.get("point")
            if not pt:
                raise AttaError("bad_arguments", "nearest probe needs point_mm", path="probe.point_mm")
            out[key] = probemod.nearest(mesh, pt)
        elif op == "inside":
            pt = args.get("point_mm") or args.get("point")
            if not pt:
                raise AttaError("bad_arguments", "inside probe needs point_mm", path="probe.point_mm")
            out[key] = {"inside": bool(probemod.inside(mesh, pt))}
        else:
            raise AttaError(
                "unknown_probe",
                f"unknown probe {op!r}",
                path="probe",
                fix="use bbox|topology|metrology|wall|dihedral|curvature|mass|raycast|silhouette|section|clearance|interference|nearest|inside",
            )
    return jsonable(out)


def _compare_meshes(ref_mesh, cur_mesh, *, ref_id: str) -> dict[str, Any]:
    """Pure NumPy/SciPy 3D geometry diff (mm / mm^3)."""
    import numpy as np
    from scipy.spatial import cKDTree
    from atta import metrology

    def _sample(m, n: int = 2048):
        v = np.asarray(m.verts, dtype=np.float64) * 1000.0
        f = np.asarray(m.faces, dtype=np.int64)
        if len(f) == 0 or len(v) == 0:
            return v
        tri = v[f]
        areas = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        total = float(areas.sum())
        if total <= 1e-12:
            return v
        rng = np.random.default_rng(42)
        probs = areas / total
        idx = rng.choice(len(f), size=n, p=probs)
        r1 = np.sqrt(rng.random(n))
        r2 = rng.random(n)
        pts = (1.0 - r1)[:, None] * tri[idx, 0] + (r1 * (1.0 - r2))[:, None] * tri[idx, 1] + (r1 * r2)[:, None] * tri[idx, 2]
        return pts

    p_ref = _sample(ref_mesh)
    p_cur = _sample(cur_mesh)
    chamfer_mm = None
    hausdorff_p95_mm = None
    hausdorff_max_mm = None
    if len(p_ref) > 0 and len(p_cur) > 0:
        d1, _ = cKDTree(p_ref).query(p_cur)
        d2, _ = cKDTree(p_cur).query(p_ref)
        both = np.concatenate([d1, d2])
        chamfer_mm = round(float(0.5 * (d1.mean() + d2.mean())), 4)
        hausdorff_p95_mm = round(float(np.percentile(both, 95)), 4)
        hausdorff_max_mm = round(float(both.max()), 4)

    bb_ref = metrology.bbox_mm(ref_mesh)
    bb_cur = metrology.bbox_mm(cur_mesh)
    vol_ref = round(ref_mesh.volume() * 1e9, 3)
    vol_cur = round(cur_mesh.volume() * 1e9, 3)
    return {
        "reference_model_id": ref_id,
        "volume_ref_mm3": vol_ref,
        "volume_cur_mm3": vol_cur,
        "volume_delta_mm3": round(vol_cur - vol_ref, 3),
        "size_delta_mm": [
            round(float(bb_cur["size"][i]) - float(bb_ref["size"][i]), 3) for i in range(3)
        ],
        "chamfer_mm": chamfer_mm,
        "hausdorff_p95_mm": hausdorff_p95_mm,
        "hausdorff_max_mm": hausdorff_max_mm,
    }


def _run_verify(
    rec: dict[str, Any],
    mesh,
    *,
    level: str = "standard",
    constraints: dict[str, Any] | None = None,
    reference: str | None = None,
) -> dict[str, Any]:
    from atta import facts as factsmod, state, verify as verifymod

    t0 = time.perf_counter()
    lvl = str(level or "standard").strip().lower()
    if lvl not in ("basic", "standard", "strict"):
        raise AttaError("bad_arguments", f"unknown verify level {lvl!r}", path="level",
                        fix="use basic | standard | strict")

    if rec.get("kind") == "assembly":
        asm_mod = importlib.import_module("atta.modules.assembly")
        return asm_mod.verify_assembly(rec, level=lvl, constraints=constraints, reference=reference)

    cons = dict(rec.get("constraints") or {})
    if constraints:
        cons.update(constraints)

    reference_mesh = None
    ref_id = reference
    ma = cons.get("mesh_agreement")
    if isinstance(ma, Mapping) and ma.get("target_model_id"):
        ref_id = str(ma["target_model_id"])
    if ref_id:
        _, reference_mesh, _ = load_model(str(ref_id))

    kwargs: dict[str, Any] = {
        "constraints": cons,
        "expected_genus": rec.get("expected_genus"),
        "level": lvl,
        "assumptions": rec.get("assumptions") or [],
    }
    try:
        sig = _py_inspect.signature(verifymod.verify)
        if "intent" in sig.parameters:
            intent_val = (rec.get("spec") or {}).get("intent")
            if intent_val is not None:
                kwargs["intent"] = intent_val
        if "reference_mesh" in sig.parameters or any(
            p.kind == _py_inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        ):
            kwargs["reference_mesh"] = reference_mesh
    except (TypeError, ValueError):
        pass

    receipt = verifymod.verify(mesh, **kwargs)
    card = dict(receipt.get("facts") or {})
    card.update({
        "model_id": rec.get("model_id"),
        "recipe": rec.get("recipe"),
        "name": rec.get("name"),
        "quality": rec.get("quality"),
        "material": rec.get("material"),
    })
    card["one_line"] = factsmod.one_line(card)
    receipt["facts"] = card
    receipt.update({
        "model_id": rec["model_id"],
        "spec_hash": rec.get("spec_hash"),
        "mesh_hash": mesh.hash(),
        "mesh_source": {"evaluated": False, "backend": "gauss-core"},
        "evaluated": False,
        "ms": _ms(t0),
    })

    vpath = state.safe_child(state.out_dir(rec["model_id"]), "verify.json")
    vpath.write_text(json.dumps(jsonable(receipt), ensure_ascii=False, indent=2), encoding="utf-8")
    artifacts = dict(rec.get("artifacts") or {})
    artifacts["verify"] = str(vpath)
    state.touch(rec, artifacts=artifacts, last_verify=receipt.get("verdict"))
    receipt["receipt_path"] = str(vpath)
    return jsonable(receipt)


def _extract_image_list(preview_result: dict[str, Any]) -> list[dict[str, Any]]:
    raw = preview_result.get("images") or []
    out: list[dict[str, Any]] = []
    for item in raw:
        if isinstance(item, dict) and (item.get("path") or item.get("abs_path") or item.get("file")):
            out.append(dict(item))
        elif isinstance(item, (str, Path)):
            out.append({"path": str(item)})
    return out


def inspect(
    model_id: str | None = None,
    *,
    verify: bool = True,
    level: str = "standard",
    constraints: dict[str, Any] | None = None,
    reference: str | None = None,
    wall: bool = False,
    curvature: bool = False,
    probe: Any = None,
    compare_to: str | None = None,
    preview: bool = False,
    preview_modes: Any = ("quad",),
    views: Any = None,
    res: int = 512,
    outdir: str | None = None,
    zebra_freq: float = 10.0,
    crease_angle_deg: float = 40.0,
    progress=_no_progress,
) -> dict[str, Any]:
    """Measure geometry facts, run 3-state verify, probe/diff, and native_numpy preview."""
    t0 = time.perf_counter()
    from atta import facts as factsmod, state

    progress(15, "Loading model geometry")
    rec, mesh, _finish, parts = load_model_with_parts(model_id)
    progress(35, "Measuring geometry and probes")
    facts_card = jsonable(factsmod.facts(mesh, rec, wall=bool(wall), curvature=bool(curvature)))

    probe_out = _run_probe(mesh, probe) if probe is not None else None

    diff_out = None
    if compare_to:
        _, other_mesh, _ = load_model(str(compare_to))
        diff_out = _compare_meshes(other_mesh, mesh, ref_id=str(compare_to))

    ver_out = None
    if verify:
        progress(60, "Verifying model")
        ver_out = _run_verify(
            rec, mesh, level=level, constraints=constraints, reference=reference or compare_to
        )

    preview_out = None
    images: list[dict[str, Any]] = []
    if preview:
        progress(80, "Rendering preview images")
        from . import preview as previewmod
        from .export import export_stem

        if isinstance(preview_modes, str):
            modes_t = tuple(m.strip() for m in preview_modes.split(",") if m.strip()) or ("quad",)
        elif isinstance(preview_modes, (list, tuple)):
            modes_t = tuple(str(m).strip() for m in preview_modes if str(m).strip()) or ("quad",)
        else:
            modes_t = ("quad",)

        view_arg = "iso"
        if isinstance(views, str) and views.strip():
            view_arg = views.split(",")[0].strip()
        elif isinstance(views, (list, tuple)) and views:
            view_arg = str(views[0]).strip()

        workspace_preview = state.out_dir(rec["model_id"], sub="preview")
        p_outdir = Path(outdir).expanduser().resolve() if outdir else workspace_preview
        p_outdir.mkdir(parents=True, exist_ok=True)
        stem = export_stem(rec.get("name") or rec["model_id"])
        spec = rec.get("spec") or {}
        preview_out = jsonable(
            previewmod.render_preview(
                mesh,
                modes=modes_t,
                res=int(res),
                outdir=str(p_outdir),
                stem=stem,
                parts=parts,
                material=None if rec.get("material_defaulted") else spec.get("material", rec.get("material")),
                material_map=spec.get("material_map"),
                bake_ao=bool(spec.get("bake_ao")),
                zebra_freq=float(zebra_freq),
                crease_angle_deg=float(crease_angle_deg),
                view=view_arg,
                title=str(rec.get("name") or rec["model_id"]),
            )
        )
        images = _extract_image_list(preview_out)
        # Resource reads stay inside the model directory even for custom exports.
        if p_outdir != workspace_preview:
            for image in images:
                filename = Path(image["path"]).name
                source = state.safe_child(p_outdir, filename)
                shutil.copyfile(source, state.safe_child(workspace_preview, filename))

    status = "ok"
    if isinstance(ver_out, dict) and ver_out.get("verdict") == "fail":
        status = "fail"
    elif isinstance(ver_out, dict) and ver_out.get("verdict") == "degraded":
        status = "degraded"

    out: dict[str, Any] = {
        "status": status,
        "model_id": rec["model_id"],
        "name": rec.get("name"),
        "model": {
            "model_id": rec["model_id"],
            "name": rec.get("name"),
            "kind": rec.get("kind"),
            "spec_hash": rec.get("spec_hash"),
            "mesh_hash": rec.get("mesh_hash"),
            "material": rec.get("material"),
            "quality": rec.get("quality"),
        },
        "facts": facts_card,
        "geometry": jsonable(mesh.meta),
        "metrics": rec.get("metrics"),
        "verify": ver_out,
        "probes": probe_out,
        "diff": diff_out,
        "preview": preview_out,
        "ms": _ms(t0),
    }
    if rec.get("kind") == "assembly" or rec.get("assembly"):
        out["assembly"] = jsonable(rec.get("assembly"))
    if ver_out:
        out["verdict"] = ver_out.get("verdict")
    if images:
        out["images"] = images
    return out


# --------------------------------------------------------------------------- #
# 3. deliver (verify-gated native export + optional studio plugin)
# --------------------------------------------------------------------------- #


def deliver(
    model_id: str | None = None,
    *,
    formats: Any = ("glb",),
    outdir: str | None = None,
    name: str | None = None,
    allow_degraded: bool = False,
    material: str | None = None,
    materials: Any = None,
    studio_render: bool = False,
    progress=_no_progress,
) -> dict[str, Any]:
    """Enforce three-state verify gate and export deliverables (100% Blender-free core)."""
    t0 = time.perf_counter()
    from atta import state

    progress(15, "Loading model for export")
    rec, mesh, finish, parts = load_model_with_parts(model_id)
    progress(30, "Checking verification gate")
    ver = _run_verify(rec, mesh, level="standard")
    rec = state.get(rec["model_id"]) or rec

    verdict = ver.get("verdict")
    if verdict == "fail":
        return {
            "status": "blocked",
            "model_id": rec["model_id"],
            "reason": "verify fail",
            "verify": ver,
            "fix": "fix the issues in verify.issues, rebuild with atta_model, and re-verify",
            "ms": _ms(t0),
        }
    if verdict == "degraded" and not allow_degraded:
        return {
            "status": "blocked",
            "model_id": rec["model_id"],
            "reason": "verify degraded; pass only",
            "verify": ver,
            "fix": "fix verify.issues, or pass allow_degraded=true explicitly",
            "ms": _ms(t0),
        }

    from . import export as exportmod

    wanted = exportmod.delivery_formats(formats or ["glb"])
    blend_wanted = "blend" in wanted
    core_formats = [f for f in wanted if f not in ("blend", "bundle")]

    display_name = str(name or rec.get("name") or rec["model_id"])
    stem = exportmod.export_stem(display_name)
    workspace_delivery = state.out_dir(rec["model_id"], sub="deliver")
    out_path = Path(outdir).expanduser().resolve() if outdir else workspace_delivery
    out_path.mkdir(parents=True, exist_ok=True)

    files: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    images: list[dict[str, Any]] = []

    if core_formats:
        spec = rec.get("spec") or {}
        exp_res = exportmod.export_deliverables(
            mesh,
            core_formats,
            str(out_path),
            stem=stem,
            spec=rec.get("spec"),
            material=material or rec.get("material"),
            parts=parts,
            materials=materials,
            material_map=spec.get("material_map"),
            bake_ao=bool(spec.get("bake_ao")),
            finish=finish,
            metadata={
                "name": display_name, "model_id": rec["model_id"], "kind": rec.get("kind"),
                "quality": rec.get("quality"), "mesh_hash": rec.get("mesh_hash"),
                "spec_hash": rec.get("spec_hash"), "version": VERSION,
            },
            verify_receipt=ver,
            progress=progress,
        )
        raw_files = exp_res.get("files") or []
        if isinstance(raw_files, Mapping):
            for fmt_key, row in raw_files.items():
                entry = jsonable(row) if isinstance(row, Mapping) else {"path": str(row)}
                entry.setdefault("format", str(fmt_key))
                entry.setdefault("ok", True)
                files.append(entry)
                if entry.get("format") == "step" and entry.get("omitted"):
                    for om in entry.get("omitted") or []:
                        if isinstance(om, Mapping):
                            errors.append({"format": "step", **jsonable(om)})
        else:
            for row in raw_files:
                entry = jsonable(row) if isinstance(row, Mapping) else {"path": str(row)}
                entry.setdefault("ok", True)
                files.append(entry)
                if entry.get("format") == "step" and entry.get("omitted"):
                    for om in entry.get("omitted") or []:
                        if isinstance(om, Mapping):
                            errors.append({"format": "step", **jsonable(om)})
        raw_errs = exp_res.get("errors") or {}
        if isinstance(raw_errs, Mapping):
            for fmt_key, err_obj in raw_errs.items():
                errors.append({
                    "format": str(fmt_key),
                    "error": jsonable(err_obj),
                })
        elif isinstance(raw_errs, list):
            for err_obj in raw_errs:
                entry = jsonable(err_obj) if isinstance(err_obj, Mapping) else {"error": str(err_obj)}
                errors.append(entry)

    if blend_wanted or studio_render:
        progress(75, "Running studio export")
        studio = importlib.import_module("atta.modules.blender_studio")
        if blend_wanted:
            b_res = studio.dispatch("export_blend", {
                "model_id": rec["model_id"],
                "outdir": str(out_path),
                "name": stem,
            })
            for row in b_res.get("files") or []:
                entry = jsonable(row)
                if entry.get("ok") is False:
                    errors.append(entry)
                else:
                    files.append(entry)
        if studio_render:
            r_res = studio.dispatch("render", {
                "model_id": rec["model_id"],
                "outdir": str(out_path),
                "material": material or rec.get("material"),
            })
            images.extend(_extract_image_list(r_res))

    bevel_info = _check_bevel(finish)

    step_row = next((f for f in files if f.get("format") == "step" and f.get("ok") is not False), None)
    brep_summary = None
    if step_row is not None and (
        step_row.get("volume_mm3") is not None or step_row.get("engine") is not None
    ):
        brep_summary = {
            "volume_mm3": step_row.get("volume_mm3"),
            "engine": step_row.get("engine"),
            "ops": step_row.get("ops"),
        }
    backend_tag = "brep+mesh" if step_row is not None else "native"

    manifest = {
        "schema": SCHEMA_DELIVER,
        "version": VERSION,
        "codename": CODENAME,
        "created_at": _now(),
        "model_id": rec["model_id"],
        "name": stem,
        "spec_hash": rec.get("spec_hash"),
        "mesh_hash": rec.get("mesh_hash"),
        "units": "mm",
        "material": material or rec.get("material"),
        "finish": rec.get("finish"),
        "bevel_policy": bevel_info,
        "verify": {
            "verdict": ver.get("verdict"),
            "score": ver.get("score"),
            "level": ver.get("level"),
            "checks": len(ver.get("checks") or []),
            "issues": ver.get("issues") or [],
            "receipt": (rec.get("artifacts") or {}).get("verify"),
        },
        "files": files,
        "errors": errors,
    }
    if "bundle" in wanted:
        progress(85, "Packaging verified files and SHA-256 checksums")
        try:
            bundle = exportmod.export_bundle(
                out_path / f"{stem}.atta-bundle.zip", spec=rec.get("spec"),
                verify_receipt=ver, manifest=jsonable(manifest),
            )
            files.append({**bundle, "ok": True})
        except AttaError as exc:
            errors.append({"format": "bundle", "error": exc.to_dict()})
        except (OSError, ValueError, TypeError) as exc:
            errors.append({"format": "bundle", "error": {"code": "export_failed", "message": str(exc)}})

    progress(90, "Writing delivery manifest")
    mpath = state.safe_child(out_path, f"{stem}_manifest.json")
    manifest_text = json.dumps(jsonable(manifest), ensure_ascii=False, indent=2)
    mpath.write_text(manifest_text, encoding="utf-8")
    if out_path != workspace_delivery:
        state.safe_child(workspace_delivery, mpath.name).write_text(manifest_text, encoding="utf-8")

    artifacts = dict(rec.get("artifacts") or {})
    artifacts["deliver"] = str(mpath)
    state.touch(rec, artifacts=artifacts)

    status = "ok" if files and not errors else ("partial" if files else "failed")
    out: dict[str, Any] = {
        "status": status,
        "model_id": rec["model_id"],
        "backend": backend_tag,
        "files": files,
        "errors": errors,
        "manifest_path": str(mpath),
        "manifest": manifest,
        "verify": ver,
        "bevel_policy": bevel_info,
        "ms": _ms(t0),
    }
    if brep_summary is not None:
        out["brep"] = brep_summary
    if images:
        out["images"] = images
    return out


def catalog(verbose: bool = False) -> dict[str, Any]:
    """Return kernel capability catalog (blank-slate ops, materials, formats, modules)."""
    from atta import assembly as _asm
    from atta import features, materials, recipes
    from . import export as _export_mod
    from .preview import PREVIEW_MODES

    if verbose:
        features.load_all_ops()
    feats = (
        {k: dict(v) for k, v in features.FEATURE_OPS.items()}
        if verbose
        else sorted(features.FEATURE_OPS.keys())
    )
    mats = (
        materials.catalog() if hasattr(materials, "catalog") else sorted(materials.PRESETS.keys())
    )
    return {
        "version": VERSION,
        "codename": CODENAME,
        "kernel_mode": "blank_slate",
        "recipes": [r.id for r in recipes.all_recipes()],
        "features": feats,
        "materials": mats,
        "mates": sorted(_asm.MATE_TYPES),
        "formats": list(_export_mod.ALL_FORMATS),
        "native_formats": list(_export_mod.NATIVE_MESH_FORMATS),
        "preview_modes": list(PREVIEW_MODES),
        "modules": REGISTRY.list_modules(),
    }


# --------------------------------------------------------------------------- #
# 4. module (Lego module & profile manager)
# --------------------------------------------------------------------------- #


def module(
    action: str = "list",
    *,
    module: str | None = None,
    profile: str | None = None,
    op: str | None = None,
    args: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Manage Lego modules, profiles, progressive skills, and lazy dispatch."""
    act = str(action or "list").strip().lower()
    if act == "list":
        return REGISTRY.list_modules()
    if act == "profile":
        return REGISTRY.apply_profile(profile or "core")
    if act == "enable":
        return REGISTRY.enable(module or "")
    if act == "disable":
        return REGISTRY.disable(module or "")
    if act == "skill":
        target = str(module or "core").strip().lower()
        return {"module": target, "skill": REGISTRY.get_skill(target)}
    if act == "call":
        return REGISTRY.call(module or "", op=op, args=args)
    if act == "doctor":
        deep = bool((args or {}).get("deep", False))
        return doctor(deep=deep)
    raise AttaError(
        "bad_arguments",
        f"unknown module action {act!r}",
        path="action",
        fix="use list | profile | enable | disable | skill | call | doctor",
    )
