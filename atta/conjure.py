# -*- coding: utf-8 -*-
"""Blank-slate conjure module (Atta 1.3.1beta).

Built-in hardcoded object archetypes and style presets have been stripped so
the core kernel carries zero domain bias.  This module retains:

* Human-scale reference anchors (``HUMAN_SCALE_MM``) for ergonomic grounding.
* Natural-language dimension & constraint extraction (``parse_prompt``).
* A pluggable archetype/style registry (``register_archetype``,
  ``register_style``, ``archetypes``, ``archetype``) for external packs.
* Deterministic blank-slate sizing (``conjure``, ``conjure_from_prompt``) that
  uses caller-supplied measurements or generic neutral proportions without
  shipping baked-in recipes or object templates.
"""

from __future__ import annotations

import copy
import hashlib
import math
import re

from .errors import AttaError

__all__ = [
    "conjure",
    "conjure_from_prompt",
    "parse_prompt",
    "archetypes",
    "archetype",
    "register_archetype",
    "register_style",
    "ARCHETYPES",
    "STYLES",
    "HUMAN_SCALE_MM",
    "METHOD",
]

METHOD = "atta.conjure/v2-blank-slate"

HUMAN_SCALE_MM = {
    "finger_width": 18.0,
    "palm_width": 85.0,
    "hand_span": 200.0,
    "door_height": 2000.0,
    "human_height": 1700.0,
    "desk_height": 750.0,
}

#: Blank-slate registries — empty by default; external packs may register entries.
ARCHETYPES: dict[str, dict] = {}
STYLES: dict[str, dict] = {}

_NEUTRAL_STYLE = {"bulk": 1.0, "taper": 1.0, "detail": 1.0, "sharp": 0.5}
_UNIT_MM = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4, "inch": 25.4, "inches": 25.4}


def register_archetype(name: str, spec: dict) -> dict:
    """Register an external archetype definition at runtime."""
    key = str(name).strip().lower()
    if not key:
        raise AttaError("bad_arg", "archetype name must be non-empty", path="name",
                        fix="pass a non-empty identifier")
    ARCHETYPES[key] = copy.deepcopy(dict(spec))
    return ARCHETYPES[key]


def register_style(name: str, vector: dict) -> dict:
    """Register an external style vector at runtime."""
    key = str(name).strip().lower()
    if not key:
        raise AttaError("bad_arg", "style name must be non-empty", path="name",
                        fix="pass a non-empty identifier")
    STYLES[key] = {k: float(v) for k, v in dict(vector).items()}
    return STYLES[key]


def archetypes() -> list[dict]:
    """Return all currently registered archetypes (empty on blank-slate kernel)."""
    return [
        {
            "key": key,
            "category": v.get("category", "generic"),
            "size_mm": list(v.get("size_mm", [100.0, 100.0, 100.0])),
            "tags": list(v.get("tags", [])),
        }
        for key, v in sorted(ARCHETYPES.items())
    ]


def archetype(label: str) -> tuple[str, dict, str]:
    """Look up an external archetype by label, or fall back to blank-slate generic."""
    text = str(label or "").strip().lower()
    if text in ARCHETYPES:
        return text, copy.deepcopy(ARCHETYPES[text]), "exact"
    for key, val in ARCHETYPES.items():
        if key in text:
            return key, copy.deepcopy(val), "substring"
    return (
        "blank_slate",
        {
            "category": "generic",
            "size_mm": [100.0, 100.0, 100.0],
            "ratios": {},
            "parts": {"body": 1.0},
            "variation": 0.0,
            "tags": ["blank_slate"],
        },
        "blank_slate",
    )


def _to_mm(val: float, unit: str | None) -> float:
    return float(val) * _UNIT_MM.get((unit or "mm").lower(), 1.0)


def parse_prompt(prompt: str) -> dict:
    """Extract explicit 3D dimensions, wall thickness, counts, and bounds from text."""
    text = str(prompt or "")
    low = text.lower()
    explicit_xyz = None
    m3 = re.search(
        r"(\d+(?:\.\d+)?)\s*(mm|cm|m|in)?\s*[x×\*]\s*(\d+(?:\.\d+)?)\s*(mm|cm|m|in)?\s*[x×\*]\s*(\d+(?:\.\d+)?)\s*(mm|cm|m|in)?",
        low,
    )
    if m3:
        unit_fallback = m3.group(6) or m3.group(4) or m3.group(2) or "mm"
        explicit_xyz = [
            round(_to_mm(float(m3.group(1)), m3.group(2) or unit_fallback), 4),
            round(_to_mm(float(m3.group(3)), m3.group(4) or unit_fallback), 4),
            round(_to_mm(float(m3.group(5)), m3.group(6) or unit_fallback), 4),
        ]

    wall_mm = None
    mw = re.search(r"(?:wall|thickness|壁厚)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)\s*(mm|cm|m|in)?", low)
    if mw:
        wall_mm = round(_to_mm(float(mw.group(1)), mw.group(2)), 4)

    hole_count = None
    mh = re.search(r"(\d+)\s*(?:holes?|bolts?|孔)", low)
    if mh:
        hole_count = int(mh.group(1))

    return {
        "explicit_xyz_mm": explicit_xyz,
        "wall_mm": wall_mm,
        "hole_count": hole_count,
    }


def conjure(
    label: str,
    *,
    seed: int = 0,
    style: str = "neutral",
    size_mm=None,
    scale: float = 1.0,
    constraints: dict | None = None,
) -> dict:
    """Produce a blank-slate sizing plan with honest provenance (no built-in recipes)."""
    key, arch, how = archetype(label)
    style_vec = copy.deepcopy(STYLES.get(str(style).lower(), _NEUTRAL_STYLE))
    sc = float(scale)
    if not math.isfinite(sc) or sc <= 0.0:
        raise AttaError("bad_arg", "scale must be finite and positive", path="scale",
                        fix="pass scale > 0")

    if size_mm is not None:
        if isinstance(size_mm, (int, float)):
            dims = [float(size_mm)] * 3
        else:
            dims = [float(x) for x in size_mm]
        if len(dims) != 3 or any(not math.isfinite(x) or x <= 0.0 for x in dims):
            raise AttaError("bad_arg", "size_mm must be 3 positive numbers", path="size_mm",
                            fix="pass [x, y, z] in millimetres")
        dims = [round(d * sc, 4) for d in dims]
        src = "measured"
    else:
        dims = [round(float(d) * sc, 4) for d in arch.get("size_mm", [100.0, 100.0, 100.0])]
        src = "archetype" if how != "blank_slate" else "invented"

    digest = hashlib.sha256(f"{label}|{seed}|{style}|{dims}".encode("utf-8")).hexdigest()[:12]
    return {
        "schema": "atta.conjure/v2",
        "method": METHOD,
        "label": str(label),
        "archetype": key,
        "match": how,
        "seed": int(seed),
        "style": str(style),
        "style_vector": style_vec,
        "size_mm": dims,
        "constraints": dict(constraints or {}),
        "provenance": {"size_mm": src},
        "build_hint": None,
        "digest": digest,
        "note": (
            "Atta 1.3.1beta is a blank-slate kernel with no built-in recipes; "
            "build geometry directly via Spec v3 graph or assembly."
        ),
    }


def conjure_from_prompt(
    prompt: str,
    *,
    seed: int = 0,
    style: str | None = None,
    size_mm=None,
    scale: float = 1.0,
    constraints: dict | None = None,
) -> dict:
    """Parse explicit measurements from a prompt and return a blank-slate plan."""
    parsed = parse_prompt(prompt)
    eff_size = size_mm if size_mm is not None else parsed.get("explicit_xyz_mm")
    cons = dict(constraints or {})
    if parsed.get("wall_mm") is not None and "wall_mm" not in cons:
        cons["wall_mm"] = parsed["wall_mm"]
    if parsed.get("hole_count") is not None and "hole_count" not in cons:
        cons["hole_count"] = parsed["hole_count"]
    plan = conjure(
        prompt,
        seed=seed,
        style=style or "neutral",
        size_mm=eff_size,
        scale=scale,
        constraints=cons or None,
    )
    plan["prompt"] = str(prompt)
    plan["prompt_parsed"] = parsed
    return plan
