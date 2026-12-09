# -*- coding: utf-8 -*-
"""Thin backwards-compatibility facade over Atta v1.3.5 (``gauss-core``).

All core geometry, verification, native export, and lightweight preview live in
:mod:`atta.core.kernel`; all heavy capabilities live in lazy on-demand modules
under :mod:`atta.modules`.  This file intentionally performs ZERO eager imports
of optional/heavy subsystems and contains no duplicated kernel logic.
"""

from __future__ import annotations

import importlib
from typing import Any

from .core import export as _export_mod
from .core import kernel as _kernel

DRAWING_FORMATS = _export_mod.DRAWING_FORMATS
EXPORT_FORMATS = _export_mod.ALL_FORMATS
QUALITY = {
    "draft": {"res": 512, "samples": 8, "views": ["iso"]},
    "review": {"res": 768, "samples": 24, "views": ["iso", "front", "top"]},
    "deliver": {"res": 1200, "samples": 64, "views": ["iso", "front", "top"]},
}


def _mod(name: str):
    return importlib.import_module(f"atta.modules.{name}")


# --------------------------------------------------------------------------- #
# Core kernel delegations (zero Blender, zero heavy lazy modules)
# --------------------------------------------------------------------------- #


def _load(model_id: str | None = None):
    return _kernel.load_model(model_id)


def doctor(deep: bool = False) -> dict[str, Any]:
    return _kernel.doctor(deep=deep)


def catalog(verbose: bool = False) -> dict[str, Any]:
    from . import assembly as _asm
    from . import features, materials, recipes
    from .core.preview import PREVIEW_MODES
    from .core.registry import REGISTRY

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
        "kernel_mode": "blank_slate",
        "recipes": [r.id for r in recipes.all_recipes()],
        "features": feats,
        "materials": mats,
        "mates": sorted(_asm.MATE_TYPES),
        "formats": list(EXPORT_FORMATS),
        "native_formats": list(_export_mod.NATIVE_MESH_FORMATS),
        "preview_modes": list(PREVIEW_MODES),
        "modules": REGISTRY.list_modules(),
    }


def spec(
    spec: dict | None = None,
    op: str = "validate",
    assume: bool = False,
    patches: dict | None = None,
) -> dict[str, Any]:
    return _kernel.model(spec=spec, op=op, patches=patches)


def model(
    recipe: str | None = None,
    spec: dict | None = None,
    params: dict | None = None,
    patches: dict | None = None,
    preset: str = "nominal",
    quality: str = "draft",
    name: str | None = None,
    material: str | None = None,
    finish: dict | None = None,
    model_id: str | None = None,
) -> dict[str, Any]:
    if spec is None and recipe is not None:
        spec = {
            "schema": "atta.spec/v3",
            "name": name or recipe,
            "model": {
                "kind": "recipe",
                "id": recipe,
                "preset": preset,
                "params": dict(params or {}),
            },
            "quality": quality,
        }
    return _kernel.model(
        spec=spec,
        model_id=model_id,
        patches=patches,
        op="build",
        name=name,
        material=material,
        finish=finish,
    )


def describe(
    model_id: str | None = None,
    probe: Any = None,
    wall: bool = False,
    curvature: bool = False,
    perceive: bool = False,
    views=None,
    res: int = 24,
    sections=None,
    compare_to: str | None = None,
    trace: bool = False,
    channels=None,
    braille: bool = False,
) -> dict[str, Any]:
    if perceive or trace or channels is not None:
        op = "trace" if (trace and not perceive and channels is None) else "perceive"
        return _mod("perception").dispatch(op, {
            "model_id": model_id,
            "views": views,
            "res": res,
            "sections": sections,
            "compare_to": compare_to,
            "channels": channels,
            "braille": braille,
            "wall": wall,
            "curvature": curvature,
        })
    return _kernel.inspect(
        model_id=model_id,
        verify=False,
        wall=wall,
        curvature=curvature,
        probe=probe,
        compare_to=compare_to,
        preview=False,
    )


def verify(
    model_id: str | None = None,
    level: str = "standard",
    constraints: dict | None = None,
    reference: str | None = None,
) -> dict[str, Any]:
    out = _kernel.inspect(
        model_id=model_id,
        verify=True,
        level=level,
        constraints=constraints,
        compare_to=reference,
        preview=False,
    )
    ver = dict(out.get("verify") or {})
    ver.setdefault("model_id", out.get("model_id"))
    ver.setdefault("facts", out.get("facts"))
    return ver


def preview(
    model_id: str | None = None,
    *,
    mode: str = "quad",
    modes=None,
    res: int | None = None,
    outdir: str | None = None,
    backend: str = "native",
    **kwargs: Any,
) -> dict[str, Any]:
    if backend == "blender" or mode in ("beauty", "studio", "catalog", "dark", "clay", "diagnostic"):
        return _mod("blender_studio").render(
            model_id=model_id, mode=mode, res=res, outdir=outdir, **kwargs
        )
    chosen = list(modes) if modes is not None else [mode]
    out = _kernel.inspect(
        model_id=model_id,
        verify=False,
        preview=True,
        preview_modes=chosen,
        res=int(res or 512),
        outdir=outdir,
    )
    return out.get("preview") or out


def deliver(
    model_id: str | None = None,
    formats=None,
    outdir: str | None = None,
    allow_degraded: bool = False,
    name: str | None = None,
    materials=None,
    studio_render: bool = False,
) -> dict[str, Any]:
    return _kernel.deliver(
        model_id=model_id,
        formats=formats or ("glb",),
        outdir=outdir,
        name=name,
        allow_degraded=allow_degraded,
        materials=materials,
        studio_render=studio_render,
    )


def run(steps: list[dict[str, Any]], stop_on_error: bool = True) -> dict[str, Any]:
    from .agent.tools import call_tool

    results: list[dict[str, Any]] = []
    prev_id: str | None = None
    for idx, step in enumerate(steps or []):
        tool = str(step.get("tool") or step.get("op") or "").strip()
        if tool and not tool.startswith("atta_"):
            tool = f"atta_{tool}"
        args = dict(step.get("args") or {})
        if prev_id and args.get("model_id") == "$prev":
            args["model_id"] = prev_id
        res = call_tool(tool, args)
        results.append({"step": idx, "tool": tool, "result": res})
        if res.get("ok") and isinstance(res.get("data"), dict):
            mid = res["data"].get("model_id")
            if isinstance(mid, str) and mid:
                prev_id = mid
        elif stop_on_error:
            return {"ok": False, "steps": results, "last_model_id": prev_id}
    return {"ok": True, "steps": results, "last_model_id": prev_id}


# --------------------------------------------------------------------------- #
# Lazy module delegations (zero heavy code in this file)
# --------------------------------------------------------------------------- #


def variant(**kwargs: Any) -> dict[str, Any]:
    return _mod("solver").variant(**kwargs)


def assembly(**kwargs: Any) -> dict[str, Any]:
    return _mod("assembly").assembly(**kwargs)


def seed(**kwargs: Any) -> dict[str, Any]:
    op = str(kwargs.pop("op", "search"))
    return _mod("seeds").dispatch(op, kwargs)


def sculpt(**kwargs: Any) -> dict[str, Any]:
    return _mod("sculpt").sculpt(**kwargs)


def design(**kwargs: Any) -> dict[str, Any]:
    return _mod("design").design(**kwargs)


def conjure(**kwargs: Any) -> dict[str, Any]:
    return _mod("design").conjure(**kwargs)


def archetypes() -> dict[str, Any]:
    return _mod("design").archetypes()
