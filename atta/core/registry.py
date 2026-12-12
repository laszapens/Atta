# -*- coding: utf-8 -*-
"""Lego module registry, preset profiles, and progressive skill loader.

All 7 optional modules are registered declaratively here with zero eager
imports.  Enabling a module dynamically expands the active MCP tool surface,
triggers ``tools/list_changed`` listeners, and returns the module's skill
markdown from ``atta/skills/<module>.md`` (progressive disclosure).
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
from pathlib import Path
import sys
import threading
from typing import Any, Callable

from atta.errors import AttaError

__all__ = [
    "PROFILES",
    "MODULES",
    "ModuleDescriptor",
    "ModuleRegistry",
    "REGISTRY",
    "get_registry",
]

_SKILLS_DIR = Path(__file__).resolve().parent.parent / "skills"


def _schema(props: dict[str, Any], *, required: list[str] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "type": "object",
        "properties": props,
        "additionalProperties": True,
    }
    if required:
        out["required"] = list(required)
    return out


@dataclass(frozen=True)
class ModuleDescriptor:
    name: str
    tool_name: str
    one_liner: str
    ops: tuple[str, ...]
    skill_path: Path
    tool_schema: dict[str, Any]
    fallback_skill: str


def _desc(
    name: str,
    tool_name: str,
    one_liner: str,
    ops: tuple[str, ...],
    props: dict[str, Any],
    *,
    required: list[str] | None = None,
    fallback_skill: str,
) -> ModuleDescriptor:
    return ModuleDescriptor(
        name=name,
        tool_name=tool_name,
        one_liner=one_liner,
        ops=ops,
        skill_path=_SKILLS_DIR / f"{name}.md",
        tool_schema={
            "name": tool_name,
            "description": one_liner,
            "inputSchema": _schema(props, required=required),
        },
        fallback_skill=fallback_skill,
    )


_CORE_SKILL_FALLBACK = (
    "# Core Skill (`core` profile)\n"
    "4 core tools: `atta_model` (build/patch/validate/preflight/sketch), "
    "`atta_inspect` (facts/verify/probe/diff/native_numpy preview), "
    "`atta_deliver` (verify-gated glb/3mf/stl/obj/step/dxf/svg_drawing export), "
    "`atta_module` (list/profile/enable/disable/skill/call/doctor).\n"
    "Units: mm & deg, +Z up. Zero Blender required."
)

MODULES: dict[str, ModuleDescriptor] = {
    "assembly": _desc(
        "assembly",
        "atta_assembly",
        "SE(3) multi-part assemblies, 20 mates, mass_properties, sweep_motion, tolerance_stack, seat_contact & resolve_collisions.",
        ("mass_properties", "sweep_motion", "tolerance_stack", "seat_contact", "resolve_collisions", "build"),
        {
            "op": {"type": "string", "enum": [
                "mass_properties", "sweep_motion", "tolerance_stack",
                "seat_contact", "resolve_collisions", "build",
            ], "default": "mass_properties"},
            "model_id": {"type": "string"},
            "spec": {"type": "object", "additionalProperties": True},
            "driver": {"type": "object", "additionalProperties": True},
            "tolerances": {"type": "array", "items": {"type": "object", "additionalProperties": True}},
            "measurement": {"type": "object", "additionalProperties": True},
            "fixed_part": {"type": "string"},
            "moving_part": {"type": "string"},
            "commit": {"type": "boolean", "default": False},
        },
        fallback_skill=(
            "# Module `assembly` -> `atta_assembly`\n"
            "Ops: mass_properties, sweep_motion, tolerance_stack, seat_contact, resolve_collisions, build.\n"
            "Supports Spec v3 kind='assembly' with 20 SE(3) mate types."
        ),
    ),
    "solver": _desc(
        "solver",
        "atta_solve",
        "Inverse parameter solver & design-space explorer (LHS, RBF surrogate, SLSQP/COBYLA, NSGA-II Pareto).",
        ("solve", "sample", "pareto"),
        {
            "op": {"type": "string", "enum": ["solve", "sample", "pareto"]},
            "base": {"type": "string"},
            "spec": {"type": "object", "additionalProperties": True},
            "ranges": {"type": "object", "additionalProperties": True},
            "targets": {"type": "object", "additionalProperties": True},
            "objective": {},
            "constraints": {"type": "object", "additionalProperties": True},
            "strategy": {"type": "string", "default": "lhs"},
            "count": {"type": "integer", "default": 6},
            "solve": {"type": "boolean"},
            "pareto": {"type": "boolean"},
        },
        fallback_skill=(
            "# Module `solver` -> `atta_solve`\n"
            "Ops: solve, sample, pareto. Strategies: lhs, rbf/surrogate, slsqp, cobyla, auto, nsga2.\n"
            "Pass base (model_id) or spec, ranges, targets/objective, and verify-style constraints."
        ),
    ),
    "sculpt": _desc(
        "sculpt",
        "atta_sculpt",
        "SubD/NURBS, Scheme 4 sparse SDF sculpting with freeze_ports, 2.5D canvas, STM/laser micro_scan & QuadAsset.",
        ("sculpt", "canvas_export", "canvas_apply", "micro_scan", "quad_asset"),
        {
            "op": {"type": "string", "enum": [
                "sculpt", "canvas_export", "canvas_apply", "micro_scan", "quad_asset",
            ], "default": "micro_scan"},
            "model_id": {"type": "string"},
            "spec": {"type": "object", "additionalProperties": True},
            "ops": {"type": "array", "items": {"type": "object", "additionalProperties": True}},
            "voxel_size_mm": {"type": "number"},
            "freeze_ports": {"type": "array", "items": {"type": "object", "additionalProperties": True}},
            "channels": {},
            "commit": {"type": "boolean", "default": False},
        },
        fallback_skill=(
            "# Module `sculpt` -> `atta_sculpt`\n"
            "Ops: sculpt, canvas_export, canvas_apply, micro_scan, quad_asset.\n"
            "Organic fillets use SDF smooth_union/sdf_blend/sculpt_field, never mesh bevel."
        ),
    ),
    "perception": _desc(
        "perception",
        "atta_perceive",
        "4-channel deep non-visual perception: SEM/X-Ray CT, BVH radar/cavity sonar/FFT symmetry, Reeb skeleton & compare.",
        ("perceive", "compare", "trace"),
        {
            "op": {"type": "string", "enum": ["perceive", "compare", "trace"], "default": "perceive"},
            "model_id": {"type": "string"},
            "channels": {},
            "views": {"type": "array", "items": {"type": "string"}},
            "res": {"type": "integer", "default": 24},
            "sections": {},
            "braille": {"type": "boolean", "default": False},
            "wall": {"type": "boolean", "default": False},
            "compare_to": {"type": "string"},
        },
        fallback_skill=(
            "# Module `perception` -> `atta_perceive`\n"
            "Ops: perceive, compare, trace. Channels: sem_xray (sem/xray), radar, pheromone (skeleton/reeb), all."
        ),
    ),
    "seeds": _desc(
        "seeds",
        "atta_seed",
        "Local ATTA-SEED v1 hub (52 verified seeds: search, inspect, sprout, eject, distill, gate, stats, delete, rebuild_index).",
        ("search", "inspect", "sprout", "eject", "distill", "gate", "delete", "stats", "rebuild_index"),
        {
            "op": {"type": "string", "enum": [
                "search", "inspect", "sprout", "eject", "distill",
                "gate", "delete", "stats", "rebuild_index",
            ], "default": "search"},
            "query": {"type": "string"},
            "seed": {"type": "string"},
            "kind": {"type": "string", "enum": ["part", "assembly", "macro"]},
            "params": {"type": "object", "additionalProperties": True},
            "build": {"type": "boolean", "default": True},
            "limit": {"type": "integer", "default": 8},
        },
        fallback_skill=(
            "# Module `seeds` -> `atta_seed`\n"
            "Ops: search, inspect, sprout, eject, distill, gate, delete, stats, rebuild_index.\n"
            "52 bundled local declarative ATTA-SEED v1 seeds (part, macro, assembly)."
        ),
    ),
    "design": _desc(
        "design",
        "atta_design",
        "Audit printability, moldability, machinability, stability and structural weak sections, or plan an archetype.",
        ("audit", "conjure"),
        {
            "op": {"type": "string", "enum": ["audit", "conjure"], "default": "audit"},
            "model_id": {"type": "string"},
            "rules": {"type": "array", "items": {"type": "string"}},
            "pull_axis": {"type": "array", "items": {"type": "number"}, "minItems": 3,
                          "maxItems": 3, "default": [0.0, 0.0, 1.0]},
            "axes_mode": {"type": "string", "enum": ["3axis", "3+2", "6axis"], "default": "3axis"},
            "slenderness_limit": {"type": "number", "minimum": 0.0, "default": 15.0},
            "label": {"type": "string"},
            "size_mm": {"type": "array", "items": {"type": "number"}},
            "build": {"type": "boolean", "default": False},
        },
        fallback_skill=(
            "# Module `design` -> `atta_design`\n"
            "Use audit for DFM, stability, structural and readability checks. Use conjure for archetype planning."
        ),
    ),
    "blender_studio": _desc(
        "blender_studio",
        "atta_studio",
        "Optional Blender studio plugin: cinema EEVEE/Cycles renders, .blend export & OpenVDB/QuadriFlow refine_quad.",
        ("render", "export_blend", "refine_quad", "status"),
        {
            "op": {"type": "string", "enum": ["render", "export_blend", "refine_quad", "status"], "default": "render"},
            "model_id": {"type": "string"},
            "engine": {"type": "string", "enum": ["EEVEE", "CYCLES"]},
            "views": {"type": "array", "items": {"type": "string"}},
            "res": {"type": "integer"},
            "samples": {"type": "integer"},
            "outdir": {"type": "string"},
        },
        fallback_skill=(
            "# Module `blender_studio` -> `atta_studio`\n"
            "Optional external Blender plugin. Ops: render (EEVEE/Cycles), export_blend, refine_quad, status.\n"
            "Never required for core CAD, native export, or native_numpy preview."
        ),
    ),
}

PROFILES: dict[str, tuple[str, ...]] = {
    "core": (),
    "mechanical": ("assembly", "solver", "design"),
    "sculpt": ("sculpt", "perception"),
    "studio": ("blender_studio",),
    "full": ("assembly", "solver", "sculpt", "perception", "seeds", "design", "blender_studio"),
}

_TOOL_TO_MODULE: dict[str, str] = {
    desc.tool_name: name for name, desc in MODULES.items()
}


class ModuleRegistry:
    """Thread-safe Lego module manager with progressive disclosure and tool hooks."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._profile: str = "core"
        self._enabled: list[str] = []
        self._listeners: list[Callable[[], None]] = []

    # -- listener hooks ---------------------------------------------------

    def register_listener(self, cb: Callable[[], None]) -> None:
        with self._lock:
            if cb not in self._listeners:
                self._listeners.append(cb)

    def unregister_listener(self, cb: Callable[[], None]) -> None:
        with self._lock:
            if cb in self._listeners:
                self._listeners.remove(cb)

    def _notify(self) -> None:
        with self._lock:
            listeners = list(self._listeners)
        for cb in listeners:
            try:
                cb()
            except Exception:  # noqa: BLE001 - listener errors never break tool execution
                pass

    # -- inspection -------------------------------------------------------

    def active_profile(self) -> str:
        with self._lock:
            return self._profile

    def enabled_modules(self) -> list[str]:
        with self._lock:
            return list(self._enabled)

    def loaded_modules(self) -> list[str]:
        return [name for name in MODULES if f"atta.modules.{name}" in sys.modules]

    def module_for_tool(self, tool_name: str) -> str | None:
        return _TOOL_TO_MODULE.get(str(tool_name))

    def active_tool_schemas(self) -> list[dict[str, Any]]:
        with self._lock:
            return [MODULES[name].tool_schema for name in self._enabled]

    def schemas_for_profile(self, profile: str) -> list[dict[str, Any]]:
        key = self._validate_profile(profile)
        return [MODULES[name].tool_schema for name in PROFILES[key]]

    def list_modules(self) -> dict[str, Any]:
        with self._lock:
            enabled = set(self._enabled)
            profile = self._profile
        loaded = set(self.loaded_modules())
        rows = [
            {
                "name": desc.name,
                "tool": desc.tool_name,
                "enabled": desc.name in enabled,
                "loaded": desc.name in loaded,
                "ops": list(desc.ops),
                "one_liner": desc.one_liner,
            }
            for desc in MODULES.values()
        ]
        return {
            "profile": profile,
            "enabled_modules": self.enabled_modules(),
            "loaded_modules": sorted(loaded),
            "profiles": {k: list(v) for k, v in PROFILES.items()},
            "modules": rows,
        }

    # -- validation -------------------------------------------------------

    def _validate_module(self, module: str | None) -> str:
        key = str(module or "").strip().lower()
        if key not in MODULES:
            raise AttaError(
                "unknown_module",
                f"unknown module {module!r}",
                path="module",
                fix="use one of: " + ", ".join(MODULES),
            )
        return key

    def _validate_profile(self, profile: str | None) -> str:
        key = str(profile or "").strip().lower()
        if key not in PROFILES:
            raise AttaError(
                "unknown_profile",
                f"unknown profile {profile!r}",
                path="profile",
                fix="use one of: " + ", ".join(PROFILES),
            )
        return key

    # -- skill loading (progressive disclosure) ---------------------------

    def get_skill(self, module: str = "core") -> str:
        key = str(module or "core").strip().lower()
        if key == "core":
            p = _SKILLS_DIR / "core.md"
            if p.is_file():
                return p.read_text(encoding="utf-8")
            return _CORE_SKILL_FALLBACK
        mod = self._validate_module(key)
        desc = MODULES[mod]
        if desc.skill_path.is_file():
            return desc.skill_path.read_text(encoding="utf-8")
        return desc.fallback_skill

    # -- mutation ---------------------------------------------------------

    def enable(self, module: str) -> dict[str, Any]:
        key = self._validate_module(module)
        desc = MODULES[key]
        changed = False
        with self._lock:
            if key not in self._enabled:
                self._enabled.append(key)
                self._profile = self._infer_profile(self._enabled)
                changed = True
            enabled_now = list(self._enabled)
            profile_now = self._profile
        if changed:
            self._notify()
        return {
            "enabled": True,
            "module": key,
            "profile": profile_now,
            "enabled_modules": enabled_now,
            "tools_added": [desc.tool_name] if changed else [],
            "tool": desc.tool_name,
            "skill": self.get_skill(key),
            "how_to_call": {
                "direct_tool": desc.tool_name,
                "via_module": {
                    "tool": "atta_module",
                    "args": {
                        "action": "call",
                        "module": key,
                        "op": desc.ops[0],
                        "args": {},
                    },
                },
            },
        }

    def disable(self, module: str) -> dict[str, Any]:
        key = self._validate_module(module)
        desc = MODULES[key]
        changed = False
        with self._lock:
            if key in self._enabled:
                self._enabled.remove(key)
                self._profile = self._infer_profile(self._enabled)
                changed = True
            enabled_now = list(self._enabled)
            profile_now = self._profile
        if changed:
            self._notify()
        return {
            "disabled": True,
            "module": key,
            "profile": profile_now,
            "enabled_modules": enabled_now,
            "tools_removed": [desc.tool_name] if changed else [],
        }

    def apply_profile(self, profile: str, *, silent: bool = False) -> dict[str, Any]:
        key = self._validate_profile(profile)
        target = list(PROFILES[key])
        with self._lock:
            prev = set(self._enabled)
            changed = set(target) != prev
            self._profile = key
            self._enabled = list(target)
        if changed and not silent:
            self._notify()
        added = [MODULES[m].tool_name for m in target if m not in prev]
        skills = {m: self.get_skill(m) for m in target}
        if not target:
            skills["core"] = self.get_skill("core")
        return {
            "profile": key,
            "enabled_modules": list(target),
            "tools_added": added,
            "tools_active": [MODULES[m].tool_name for m in target],
            "skills": skills,
        }

    def reset(self, profile: str = "core", *, silent: bool = True) -> None:
        self.apply_profile(profile, silent=silent)

    def _infer_profile(self, enabled: list[str]) -> str:
        s = set(enabled)
        for name, mods in PROFILES.items():
            if set(mods) == s:
                return name
        return "custom"

    # -- lazy execution ---------------------------------------------------

    def call(
        self,
        module: str,
        op: str | None = None,
        args: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        key = self._validate_module(module)
        changed = False
        with self._lock:
            if key not in self._enabled:
                self._enabled.append(key)
                self._profile = self._infer_profile(self._enabled)
                changed = True
        if changed:
            self._notify()
        mod = importlib.import_module(f"atta.modules.{key}")
        dispatch = getattr(mod, "dispatch", None)
        if not callable(dispatch):
            raise AttaError(
                "module_broken",
                f"module atta.modules.{key} does not expose dispatch(op, args)",
                path="module",
                fix=f"implement dispatch(op, args) in atta/modules/{key}.py",
            )
        return dispatch(op, dict(args or {}))


REGISTRY = ModuleRegistry()


def get_registry() -> ModuleRegistry:
    return REGISTRY
