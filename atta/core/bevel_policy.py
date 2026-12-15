# -*- coding: utf-8 -*-
"""No-Mesh-Bevel Iron Law for Atta v1.3.6 (gauss-core).

Atta core never runs a generic triangle-mesh bevel algorithm: post-hoc mesh
beveling on arbitrary triangulations causes non-manifold pinches, self-
intersections, and destroys exact CAD dimensions.

Edge transitions are authored on the source geometry:
* Hard-surface industrial parts -> B-Rep ``fillet`` / ``chamfer`` ops
  (``atta.brep`` / OpenCASCADE).
* Quad/SubD cages -> ``quad_bevel`` strips or DeRose semi-sharp creases.
* Organic sculpted parts -> SDF smooth transitions (``smooth_union`` /
  ``sdf_blend`` / ``sculpt_field``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping

from ..errors import AttaError

__all__ = [
    "BEVEL_POLICY_SUMMARY",
    "check_finish_bevel",
    "recommend_edge_strategy",
]

BEVEL_POLICY_SUMMARY: str = (
    "No-Mesh-Bevel Iron Law: Atta core never performs generic triangle-mesh "
    "beveling. Use B-Rep fillet/chamfer ops (atta.brep / OpenCASCADE) for "
    "hard-surface industrial parts, quad_bevel or DeRose semi-sharp crease_edges "
    "on Quad/SubD cages (quad_edit / subd_cage), or SDF transitions (smooth_union / "
    "sdf_blend / sculpt_field) for organic sculpted parts."
)

_HARD_SURFACE_REC = (
    "Use exact B-Rep feature ops in your graph: 'fillet' (radius in mm) or "
    "'chamfer' (length in mm) with geometric or face-tag edge selectors "
    "(atta.brep / OpenCASCADE)."
)

_QUAD_REC = (
    "Use quad_edit on a polygon cage for quad_bevel strips (width in mm) or "
    "crease_edges (DeRose sharpness 0..10). Apply Catmull-Clark subdivision "
    "after editing, or supply an explicit cage with creases to subd_cage."
)

_ORGANIC_REC = (
    "Use SDF smooth transitions in the implicit/sculpt layer: 'smooth_union', "
    "'sdf_blend', or 'sculpt_field' with a smooth radius k in mm."
)

_DOMAIN_ALIASES = {
    "hard_surface": "hard_surface",
    "hard-surface": "hard_surface",
    "industrial": "hard_surface",
    "mechanical": "hard_surface",
    "cad": "hard_surface",
    "brep": "hard_surface",
    "quad": "quad_subd",
    "quad_subd": "quad_subd",
    "quad/subd": "quad_subd",
    "subd": "quad_subd",
    "subdivision": "quad_subd",
    "quad_edit": "quad_subd",
    "subd_cage": "quad_subd",
    "asset": "quad_subd",
    "organic": "organic",
    "sculpt": "organic",
    "sdf": "organic",
    "bio": "organic",
    "auto": "auto",
}


def _finite_pos(value) -> float:
    if value is None or isinstance(value, bool):
        return 0.0
    try:
        num = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(num) or num <= 0.0:
        return 0.0
    return num


def _extract_bevel_mm(finish: Mapping | None) -> float:
    """Extract requested mesh-level bevel width in millimetres (0.0 if none)."""
    if not isinstance(finish, Mapping):
        return 0.0

    for key in ("bevel_mm", "bevel_width_mm"):
        val = _finite_pos(finish.get(key))
        if val > 0.0:
            return val

    bevel = finish.get("bevel")
    if isinstance(bevel, Mapping):
        w_mm = _finite_pos(bevel.get("width_mm"))
        if w_mm > 0.0:
            return w_mm
        # Internal canonical finish.bevel.width is stored in metres.
        w_m = _finite_pos(bevel.get("width"))
        if w_m > 0.0:
            return w_m * 1000.0
    elif bevel is not None:
        w_m = _finite_pos(bevel)
        if w_m > 0.0:
            return w_m * 1000.0

    return 0.0


def recommend_edge_strategy(domain: str = "auto") -> dict:
    """Return structured edge-finishing guidance without generic mesh beveling."""
    key = _DOMAIN_ALIASES.get(str(domain or "auto").strip().lower(), "auto")
    hard_surface = {
        "domain": "hard_surface",
        "backend": "atta.brep (OpenCASCADE)",
        "ops": ["fillet", "chamfer"],
        "guidance": _HARD_SURFACE_REC,
        "example": {
            "op": "fillet",
            "args": {
                "radius": 1.0,
                "edges": {"at": {"axis": "z", "value": "max"}},
            },
        },
    }
    quad_subd = {
        "domain": "quad_subd",
        "backend": "QuadMesh / Catmull-Clark (quad_edit / subd_cage)",
        "ops": ["quad_bevel", "crease_edges"],
        "guidance": _QUAD_REC,
        "example": {
            "op": "quad_edit",
            "inputs": ["cage"],
            "args": {
                "ops": [{"op": "quad_bevel", "select": {"tag": "top"},
                         "width": 1.0, "segments": 2}],
                "subdivide_levels": 1,
            },
        },
    }
    organic = {
        "domain": "organic",
        "backend": "SDF / implicit field",
        "ops": ["smooth_union", "sdf_blend", "sculpt_field"],
        "guidance": _ORGANIC_REC,
        "example": {
            "op": "smooth_union",
            "args": {"k": 2.5},
        },
    }

    strategies = {"hard_surface": hard_surface, "quad_subd": quad_subd, "organic": organic}
    if key in strategies:
        return {
            "policy": "no_generic_mesh_bevel",
            "domain": key,
            "summary": BEVEL_POLICY_SUMMARY,
            "recommended": strategies[key],
        }
    return {
        "policy": "no_generic_mesh_bevel",
        "domain": "auto",
        "summary": BEVEL_POLICY_SUMMARY,
        "decision_rule": (
            "Choose hard_surface for analytic CAD edges, quad_subd for editable "
            "polygon cages, and organic for sculpted or blended fields."
        ),
        "strategies": strategies,
    }


def check_finish_bevel(finish: dict | None, *, strict: bool = False) -> dict:
    """Enforce the No-Mesh-Bevel policy against a finish dict.

    Inspects ``finish.get("bevel_mm")`` and ``finish.get("bevel", {}).get("width")``
    (plus ``bevel_width_mm`` / ``bevel.width_mm``). Never performs generic
    triangle-mesh beveling.
    """
    bevel_mm = _extract_bevel_mm(finish)
    if bevel_mm <= 0.0:
        return {
            "has_mesh_bevel": False,
            "bevel_mm": 0.0,
            "policy": "no_generic_mesh_bevel",
            "action": "clean",
        }

    bevel_mm_r = round(float(bevel_mm), 6)
    fix = (
        "Remove finish.bevel_mm (set to 0). For hard-surface CAD parts add a "
        "B-Rep 'fillet' or 'chamfer' feature op in the model graph. For "
        "Quad/SubD use 'quad_edit' with 'quad_bevel' or 'crease_edges'. For "
        "organic shapes use SDF 'smooth_union' / 'sdf_blend' / 'sculpt_field'."
    )
    warning = (
        "Mesh-level finish bevel (%.4g mm) was skipped by core under the "
        "No-Mesh-Bevel Iron Law: generic triangle-mesh beveling is disallowed."
        % bevel_mm_r
    )
    recommendations = {
        "hard_surface": _HARD_SURFACE_REC,
        "quad_subd": _QUAD_REC,
        "organic": _ORGANIC_REC,
    }

    if strict:
        raise AttaError(
            "mesh_bevel_disallowed",
            "Mesh-level finish bevel (%.4g mm) is disallowed in Atta core; "
            "generic triangle-mesh beveling is never performed." % bevel_mm_r,
            path="finish.bevel_mm",
            fix=fix,
            details={
                "bevel_mm": bevel_mm_r,
                "policy": "no_generic_mesh_bevel",
                "recommendations": recommendations,
            },
        )

    return {
        "has_mesh_bevel": True,
        "bevel_mm": bevel_mm_r,
        "policy": "no_generic_mesh_bevel",
        "action": "skipped_in_core",
        "warning": warning,
        "fix": fix,
        "recommendations": recommendations,
    }
