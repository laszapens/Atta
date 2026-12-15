# -*- coding: utf-8 -*-
"""Atta v1.4.0 ("forma-hands") ultra-compact 4-tool MCP & agent surface.

Default ``core`` profile exposes exactly 4 tools (< 4,200 JSON chars total):
``atta_model``, ``atta_inspect``, ``atta_deliver``, ``atta_module``.

Enabling Lego modules via ``atta_module`` dynamically appends each module's
tool schema and triggers ``tools/list_changed`` listeners in MCP servers.
Zero heavy geometry modules are imported at module load time.
"""

from __future__ import annotations

import base64
from contextlib import contextmanager
import importlib
from pathlib import Path
import sys
import threading
import time
from typing import Any

from atta.core.registry import MODULES, PROFILES, REGISTRY
from atta.errors import AttaError
from atta.version import VERSION

_CALL_LOCK = threading.RLock()
_PROGRESS = threading.local()


@contextmanager
def bind_progress(emit):
    """Scope notifications to a single request, even on a reused worker."""
    previous = getattr(_PROGRESS, "emit", None)
    _PROGRESS.emit = emit
    try:
        yield
    finally:
        _PROGRESS.emit = previous


def _progress(value: int, message: str) -> None:
    emit = getattr(_PROGRESS, "emit", None)
    if emit is not None:
        emit(value, message)


__all__ = [
    "bind_progress",
    "CORE_TOOLS",
    "TOOLS",
    "TOOL_NAMES",
    "TOOL_BY_NAME",
    "DEFAULT_TIMEOUTS",
    "tool_schemas",
    "call_tool",
    "images_for_result",
]


def _obj(props: dict[str, Any], *, required: list[str] | None = None, extra: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = {
        "type": "object",
        "properties": props,
        "additionalProperties": bool(extra),
    }
    if required:
        out["required"] = list(required)
    return out


_STR = {"type": "string"}
_BOOL = {"type": "boolean"}
_INT = {"type": "integer"}
_JSON = {"type": "object", "additionalProperties": True}
_STR_ARR = {"type": "array", "items": _STR}

CORE_TOOLS: list[dict[str, Any]] = [
    {
        "name": "atta_model",
        "description": "Build, patch, validate, preflight, or solve a 2D sketch from Spec v3 (mm/deg, +Z up).",
        "inputSchema": _obj({
            "op": {
                "type": "string",
                "enum": ["build", "validate", "preflight", "sketch", "propose", "compile", "patch"],
                "default": "build",
            },
            "spec": {**_JSON, "description": "Spec v3 JSON"},
            "model_id": {**_STR, "description": "Existing model_id to patch"},
            "patches": {**_JSON, "description": "Graph/assembly patch"},
            "params": {**_JSON, "description": "Param overrides (mm/deg)"},
            "name": _STR,
            "material": _STR,
            "finish": _JSON,
            "quality": {"type": "string", "enum": ["draft", "review", "deliver"]},
        }),
    },
    {
        "name": "atta_inspect",
        "description": "Measure facts, run 3-state verify receipt, probe/diff geometry, or render zero-Blender native PNG previews.",
        "inputSchema": _obj({
            "model_id": _STR,
            "verify": {**_BOOL, "default": True},
            "level": {"type": "string", "enum": ["basic", "standard", "strict"], "default": "standard"},
            "constraints": _JSON,
            "compare_to": {**_STR, "description": "Reference model_id for 3D diff"},
            "wall": _BOOL,
            "curvature": _BOOL,
            "probe": {"description": "Probe name, object, or array"},
            "preview": {**_BOOL, "default": False},
            "preview_modes": {**_STR_ARR, "description": "quad|lit|zebra|curvature|normal|depth|matcap"},
            "views": _STR_ARR,
            "res": {**_INT, "default": 512},
            "outdir": _STR,
        }),
    },
    {
        "name": "atta_deliver",
        "description": "Verify-gated CAD and mesh export, offline HTML viewer or checksummed ZIP bundle.",
        "inputSchema": _obj({
            "model_id": _STR,
            "formats": {**_STR_ARR, "description": "glb|3mf|stl|obj|step|dxf|svg_drawing|blend|viewer_html|bundle"},
            "outdir": _STR,
            "name": _STR,
            "allow_degraded": {**_BOOL, "default": False},
            "material": _STR,
            "materials": _JSON,
            "studio_render": {**_BOOL, "default": False},
        }),
    },
    {
        "name": "atta_module",
        "description": (
            "Progressive module & profile manager. Profiles: core, mechanical, sculpt, studio, full. "
            "Modules: assembly, solver, sculpt, perception, seeds, design, blender_studio. "
            "Use action='enable'|'profile'|'call'|'skill'|'list'|'doctor'."
        ),
        "inputSchema": _obj({
            "action": {
                "type": "string",
                "enum": ["list", "profile", "enable", "disable", "skill", "call", "doctor"],
                "default": "list",
            },
            "module": _STR,
            "profile": {"type": "string", "enum": ["core", "mechanical", "sculpt", "studio", "full"]},
            "op": _STR,
            "args": _JSON,
        }),
    },
]

TOOLS = CORE_TOOLS
TOOL_NAMES: tuple[str, ...] = tuple(t["name"] for t in CORE_TOOLS)
TOOL_BY_NAME: dict[str, dict[str, Any]] = {t["name"]: t for t in CORE_TOOLS}

DEFAULT_TIMEOUTS: dict[str, float] = {
    "atta_model": 600.0,
    "atta_inspect": 300.0,
    "atta_deliver": 600.0,
    "atta_assembly": 600.0,
    "atta_solve": 1200.0,
    "atta_sculpt": 600.0,
    "atta_perceive": 300.0,
    "atta_seed": 300.0,
    "atta_design": 300.0,
    "atta_studio": 1800.0,
}


# --------------------------------------------------------------------------- #
# Schema projection (dynamic with active Lego modules)
# --------------------------------------------------------------------------- #


def tool_schemas(profile: str | None = None, *, include_all: bool = False) -> list[dict[str, Any]]:
    """Return MCP ``tools/list`` definitions: 4 core tools + active module tools."""
    base = [
        {
            "name": t["name"],
            "description": t["description"],
            "inputSchema": t["inputSchema"],
        }
        for t in CORE_TOOLS
    ]
    if include_all:
        extras = REGISTRY.schemas_for_profile("full")
    elif profile is not None:
        extras = REGISTRY.schemas_for_profile(profile)
    else:
        extras = REGISTRY.active_tool_schemas()
    for t in extras:
        base.append({
            "name": t["name"],
            "description": t["description"],
            "inputSchema": t["inputSchema"],
        })
    return base


# --------------------------------------------------------------------------- #
# Error & reply ergonomics
# --------------------------------------------------------------------------- #

MAX_ARRAY = 64
MAX_STRING = 20000
_FIRST_KEYS = ("status", "verdict", "ok", "one_line", "text", "model_id", "profile", "module")


def _truncate_array(values: list) -> dict[str, Any]:
    n = len(values)
    head = MAX_ARRAY // 2
    tail = MAX_ARRAY - head
    return {
        "truncated": True,
        "n_total": n,
        "n_shown": MAX_ARRAY,
        "head": values[:head],
        "tail": values[-tail:],
    }


def _compact(value: Any, depth: int = 0, key: str | None = None) -> Any:
    if depth > 12:
        return value
    tolist = getattr(value, "tolist", None)
    if callable(tolist) and not isinstance(value, (str, bytes, dict, list, tuple)):
        try:
            value = tolist()
        except Exception:  # noqa: BLE001
            return None
    if isinstance(value, dict):
        return {
            k: _compact(v, depth + 1, k)
            for k, v in value.items()
            if not (isinstance(k, str) and k.startswith("_"))
        }
    if isinstance(value, (list, tuple)):
        if key in ("images", "files", "features", "modules", "tools_added", "tools_active"):
            return list(value)
        if key in ("steps", "checks", "issues"):
            return [_compact(v, depth + 1, None) for v in value]
        if len(value) > MAX_ARRAY:
            return _truncate_array(list(value))
        return [_compact(v, depth + 1, key) for v in value]
    if isinstance(value, str) and len(value) > MAX_STRING:
        return value[:MAX_STRING] + f"\n...[truncated {len(value) - MAX_STRING} chars]"
    return value


def _ergonomic(data: Any) -> Any:
    data = _compact(data)
    if isinstance(data, dict):
        if not data.get("one_line"):
            facts = data.get("facts")
            if isinstance(facts, dict) and isinstance(facts.get("one_line"), str) and facts["one_line"]:
                data = {**data, "one_line": facts["one_line"]}
        head = {k: data[k] for k in _FIRST_KEYS if k in data}
        if head:
            head.update({k: v for k, v in data.items() if k not in head})
            return head
    return data


def _envelope(
    tool: str,
    ok: bool,
    data: Any,
    error: dict[str, Any] | None,
    started: float,
    warnings: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ok": bool(ok),
        "tool": tool,
        "data": data,
        "error": error,
        "ms": round((time.perf_counter() - started) * 1000.0, 3),
    }
    if warnings:
        out["warnings"] = list(warnings)
    return out


def _error_from(exc: Exception) -> dict[str, Any]:
    if isinstance(exc, AttaError):
        return exc.to_dict()
    return {
        "code": "internal_error",
        "message": f"{type(exc).__name__}: {exc}",
        "path": None,
        "fix": "run atta_module(action='doctor') and verify input parameters",
    }


_LEGACY_ALLOWED_ARGS: dict[str, set[str]] = {
    "atta_doctor": {"deep"},
    "atta_catalog": {"verbose"},
    "atta_spec": {"op", "spec", "patches", "assume", "sketch"},
    "atta_verify": {"model_id", "level", "constraints", "reference"},
    "atta_describe": {
        "model_id", "probe", "wall", "curvature", "perceive", "views",
        "res", "sections", "compare_to", "trace", "channels", "braille",
    },
    "atta_run": {"steps", "stop_on_error"},
}


def _clean_core_args(name: str, arguments: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if arguments is None:
        return {}, []
    if not isinstance(arguments, dict):
        raise AttaError(
            "bad_arguments",
            f"arguments must be a JSON object, got {type(arguments).__name__}",
            path="arguments",
            fix='pass {"key": value}',
        )
    tool = TOOL_BY_NAME.get(name)
    if tool is not None:
        allowed = set((tool.get("inputSchema") or {}).get("properties") or {})
    elif name in _LEGACY_ALLOWED_ARGS:
        allowed = _LEGACY_ALLOWED_ARGS[name]
    else:
        return {k: v for k, v in arguments.items() if v is not None}, []
    cleaned: dict[str, Any] = {}
    warnings: list[dict[str, Any]] = []
    for k, v in arguments.items():
        if k not in allowed:
            warnings.append({
                "code": "ignored_argument",
                "argument": str(k),
                "message": f"unknown argument {k!r} for {name} was ignored",
                "fix": "allowed: " + ", ".join(sorted(allowed)),
            })
            continue
        if v is not None:
            cleaned[k] = v
    return cleaned, warnings


def _run_with_timeout(fn, timeout: float, name: str):
    if timeout <= 0:
        raise AttaError("bad_arguments", "timeout must be > 0", path="timeout")
    box: dict[str, Any] = {}

    def runner():
        try:
            box["value"] = fn()
        except BaseException as exc:  # noqa: BLE001
            box["error"] = exc

    t = threading.Thread(target=runner, name=f"atta-{name}", daemon=True)
    t.start()
    t.join(float(timeout))
    if t.is_alive():
        raise AttaError("timeout", f"{name} exceeded {float(timeout):.1f}s", path="timeout")
    if "error" in box:
        raise box["error"]
    return box.get("value")


# --------------------------------------------------------------------------- #
# Core & Lego tool dispatch
# --------------------------------------------------------------------------- #


def _get_path(data: Any, path: Any) -> Any:
    if not path:
        return data
    cur = data
    for part in str(path).split("."):
        if isinstance(cur, dict):
            cur = cur.get(part)
        elif isinstance(cur, (list, tuple)) and str(part).isdigit():
            idx = int(part)
            cur = cur[idx] if 0 <= idx < len(cur) else None
        else:
            return None
    return cur


def _resolve_refs(value: Any, results: dict[int, Any], prev: Any) -> Any:
    if isinstance(value, dict):
        if "$prev" in value:
            return _get_path(prev, value.get("$prev"))
        if "$step" in value:
            idx = int(value.get("$step"))
            return _get_path(results.get(idx), value.get("path"))
        if "$ref" in value:
            key = str(value.get("$ref"))
            for idx in sorted(results, reverse=True):
                found = _get_path(results[idx], key)
                if found is not None:
                    return found
            return None
        return {k: _resolve_refs(v, results, prev) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve_refs(v, results, prev) for v in value]
    if value == "$prev" and isinstance(prev, dict) and "model_id" in prev:
        return prev["model_id"]
    return value


def _dispatch_tool(tool_name: str, args: dict[str, Any]) -> Any:
    kernel = sys.modules.get("atta.core.kernel") or importlib.import_module("atta.core.kernel")
    progress_args = {"progress": _progress} if getattr(_PROGRESS, "emit", None) else {}

    if tool_name == "atta_model":
        return kernel.model(
            spec=args.get("spec"),
            model_id=args.get("model_id"),
            patches=args.get("patches"),
            params=args.get("params"),
            op=str(args.get("op") or "build"),
            name=args.get("name"),
            material=args.get("material"),
            finish=args.get("finish"),
            quality=args.get("quality"),
            **progress_args,
        )
    if tool_name == "atta_inspect":
        return kernel.inspect(
            model_id=args.get("model_id"),
            verify=bool(args.get("verify", True)),
            level=str(args.get("level") or "standard"),
            constraints=args.get("constraints"),
            compare_to=args.get("compare_to"),
            wall=bool(args.get("wall", False)),
            curvature=bool(args.get("curvature", False)),
            probe=args.get("probe"),
            preview=bool(args.get("preview", False)),
            preview_modes=args.get("preview_modes") or ("quad",),
            views=args.get("views"),
            res=int(args.get("res", 512)),
            outdir=args.get("outdir"),
            **progress_args,
        )
    if tool_name == "atta_deliver":
        return kernel.deliver(
            model_id=args.get("model_id"),
            formats=args.get("formats") or ("glb",),
            outdir=args.get("outdir"),
            name=args.get("name"),
            allow_degraded=bool(args.get("allow_degraded", False)),
            material=args.get("material"),
            materials=args.get("materials"),
            studio_render=bool(args.get("studio_render", False)),
            **progress_args,
        )
    if tool_name == "atta_module":
        _progress(25, "Running module action " + str(args.get("action") or "list"))
        return kernel.module(
            action=str(args.get("action") or "list"),
            module=args.get("module"),
            profile=args.get("profile"),
            op=args.get("op"),
            args=args.get("args"),
        )
    if tool_name == "atta_doctor":
        return kernel.doctor(deep=bool(args.get("deep", False)))
    if tool_name == "atta_catalog":
        return kernel.catalog(verbose=bool(args.get("verbose", False)))
    if tool_name == "atta_spec":
        op = str(args.get("op") or "validate")
        spec_arg = args.get("spec")
        if op == "sketch" and spec_arg is None and args.get("sketch") is not None:
            spec_arg = args.get("sketch")
        return kernel.model(
            spec=spec_arg,
            op=op,
            patches=args.get("patches"),
        )
    if tool_name == "atta_verify":
        res = kernel.inspect(
            model_id=args.get("model_id"),
            verify=True,
            level=str(args.get("level") or "standard"),
            constraints=args.get("constraints"),
            reference=args.get("reference"),
            preview=False,
        )
        return res.get("verify") or res
    if tool_name == "atta_describe":
        if args.get("perceive") or args.get("trace") or args.get("channels") is not None:
            op = "trace" if (args.get("trace") and not args.get("perceive") and args.get("channels") is None) else "perceive"
            return REGISTRY.call("perception", op=op, args=args)
        return kernel.inspect(
            model_id=args.get("model_id"),
            verify=False,
            wall=bool(args.get("wall", False)),
            curvature=bool(args.get("curvature", False)),
            probe=args.get("probe"),
            compare_to=args.get("compare_to"),
            preview=False,
        )
    if tool_name == "atta_variant":
        return REGISTRY.call("solver", op="solve", args=args)
    if tool_name == "atta_preview":
        return REGISTRY.call("blender_studio", op="render", args=args)
    if tool_name == "atta_conjure":
        return REGISTRY.call("design", op="conjure", args=args)
    if tool_name == "atta_run":
        steps = args.get("steps")
        if not isinstance(steps, list) or not steps:
            raise AttaError("bad_arguments", "steps must be a non-empty list", path="steps")
        stop_on_error = bool(args.get("stop_on_error", True))
        results_map: dict[int, Any] = {}
        rows: list[dict[str, Any]] = []
        last_model_id: str | None = None
        failed = False
        for idx, step in enumerate(steps):
            if not isinstance(step, dict) or not step.get("tool"):
                raise AttaError("bad_arguments", f"steps[{idx}] requires a tool name", path=f"steps[{idx}]")
            prev = results_map.get(idx - 1) if idx > 0 else None
            s_args = _resolve_refs(dict(step.get("args") or {}), results_map, prev)
            r = call_tool(str(step["tool"]), s_args)
            rows.append(r)
            if r.get("ok"):
                data = r.get("data")
                results_map[idx] = data
                if isinstance(data, dict) and data.get("model_id"):
                    last_model_id = str(data["model_id"])
                if isinstance(data, dict) and data.get("status") in ("blocked", "failed"):
                    failed = True
                    if stop_on_error:
                        break
            else:
                failed = True
                if stop_on_error:
                    break
        return {
            "status": "failed" if failed else "ok",
            "steps": rows,
            "results": results_map,
            "model_id": last_model_id,
        }

    mod_name = REGISTRY.module_for_tool(tool_name)
    if mod_name is not None:
        _progress(25, f"Loading and running {mod_name}")
        return REGISTRY.call(mod_name, op=args.get("op"), args=args)

    known = list(TOOL_NAMES) + [m.tool_name for m in MODULES.values()]
    raise AttaError(
        "unknown_tool",
        f"unknown tool {tool_name!r}",
        path="tool",
        fix="use one of: " + ", ".join(known),
    )


def call_tool(name: str, args: Any = None, timeout: float | None = None) -> dict[str, Any]:
    """Call one core or Lego module tool and always return the structured envelope."""
    started = time.perf_counter()
    tool_name = str(name)

    with _CALL_LOCK:
        warnings: list[dict[str, Any]] = []
        try:
            clean, warnings = _clean_core_args(tool_name, args)
            _progress(5, f"Dispatching {tool_name}")
            if timeout is None:
                data = _dispatch_tool(tool_name, clean)
            else:
                data = _run_with_timeout(
                    lambda: _dispatch_tool(tool_name, clean),
                    float(timeout),
                    tool_name,
                )
            _progress(95, f"Preparing {tool_name} result")
            return _envelope(tool_name, True, _ergonomic(data), None, started, warnings=warnings)
        except Exception as exc:  # noqa: BLE001 - protocol boundary receives values only
            return _envelope(tool_name, False, None, _error_from(exc), started, warnings=warnings)


# --------------------------------------------------------------------------- #
# Image discovery (MCP content blocks)
# --------------------------------------------------------------------------- #


def _iter_image_paths(obj: Any):
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key == "images" and isinstance(value, (list, tuple)):
                for item in value:
                    if isinstance(item, dict):
                        yield item.get("abs_path") or item.get("path") or item.get("file")
                    elif isinstance(item, (str, Path)):
                        yield item
            else:
                yield from _iter_image_paths(value)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _iter_image_paths(item)


def _existing_png(raw: Any) -> Path | None:
    if not raw:
        return None
    path = Path(str(raw))
    candidates = [path] if path.is_absolute() else [
        Path.cwd() / path,
        Path(__file__).resolve().parents[2] / path,
    ]
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if resolved.is_file() and resolved.suffix.lower() == ".png":
            return resolved
    return None


def images_for_result(result: Any, max_images: int = 4) -> list[dict[str, Any]]:
    """Recursively find PNG paths under ``images`` keys and encode as base64."""
    limit = int(max_images)
    if limit <= 0:
        return []
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in _iter_image_paths(result):
        path = _existing_png(raw)
        if path is None or str(path) in seen:
            continue
        try:
            if path.stat().st_size > 20 * 1024 * 1024:
                continue
            raw_bytes = path.read_bytes()
        except OSError:
            continue
        seen.add(str(path))
        out.append({
            "path": str(path),
            "mime_type": "image/png",
            "data_base64": base64.b64encode(raw_bytes).decode("ascii"),
        })
        if len(out) >= limit:
            break
    return out
