# -*- coding: utf-8 -*-
"""MCP stdio server (JSON-RPC 2.0, one message per line) with dynamic tool updates.

    python3 -m atta.agent.mcp [--profile core|mechanical|sculpt|studio|full]

stdout carries protocol JSON only.  Diagnostics go to stderr.  Advertises
``capabilities.tools.listChanged = True`` and emits
``notifications/tools/list_changed`` whenever ``atta_module`` enables/disables
a module or switches profiles.
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import re
import sys
import threading
from urllib.parse import quote, unquote

from atta.core.registry import PROFILES, REGISTRY
from atta.version import CODENAME, VERSION

from .tools import bind_progress, call_tool, images_for_result, tool_schemas

SERVER_NAME = "atta"
PROTOCOLS = ("2024-11-05", "2025-03-26", "2025-06-18")
DEFAULT_PROTOCOL = "2024-11-05"
MAX_IMAGES = 4

_WRITE_LOCK = threading.Lock()
_SKILLS = Path(__file__).resolve().parents[1] / "skills"
_JSON = "application/json"
_TEMPLATES = (
    ("skills/{name}", "Skill", "text/markdown"),
    ("models/{model_id}/spec", "Spec v3", _JSON),
    ("models/{model_id}/receipt", "Verification receipt", _JSON),
    ("models/{model_id}/manifest", "Delivery manifest", _JSON),
    ("models/{model_id}/preview/{filename}", "Preview", "image/png"),
)


def _log(*parts) -> None:
    print("[atta.mcp]", *parts, file=sys.stderr, flush=True)


def _dumps(value) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _write(message: dict | list) -> None:
    # ASCII escapes preserve arbitrary Unicode on legacy Windows pipe encodings.
    line = json.dumps(message, ensure_ascii=True, default=str)
    with _WRITE_LOCK:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()


def _err(req_id, code: int, message: str, data=None) -> None:
    error = {"code": int(code), "message": str(message)}
    if data is not None:
        error["data"] = data
    _write({"jsonrpc": "2.0", "id": req_id, "error": error})


def notify_tools_changed() -> None:
    """Emit MCP ``notifications/tools/list_changed`` over stdout."""
    _write({"jsonrpc": "2.0", "method": "notifications/tools/list_changed"})


def _initialize(params: dict) -> dict:
    requested = (params or {}).get("protocolVersion")
    version = requested if requested in PROTOCOLS else DEFAULT_PROTOCOL
    return {
        "protocolVersion": version,
        "capabilities": {
            "tools": {"listChanged": True},
            "resources": {},
            "prompts": {},
            "logging": {},
        },
        "serverInfo": {
            "name": SERVER_NAME,
            "version": VERSION,
            "codename": CODENAME,
        },
    }


def _tool_result(params: dict, notify=None) -> dict:
    name = (params or {}).get("name")
    arguments = (params or {}).get("arguments")
    if not isinstance(name, str) or not name:
        return {
            "content": [{"type": "text", "text": "tools/call requires a name"}],
            "isError": True,
        }
    meta = params.get("_meta")
    token = meta.get("progressToken") if isinstance(meta, dict) else None
    enabled = notify is not None and (
        isinstance(token, str) or type(token) is int or
        (type(token) is float and math.isfinite(token))
    )
    last = -1

    def emit(value, message):
        nonlocal last
        # Nested tools can report stages within the same outer request.
        if value > last:
            last = value
            notify({"jsonrpc": "2.0", "method": "notifications/progress", "params": {
                "progressToken": token, "progress": value, "total": 100, "message": message,
            }})

    with bind_progress(emit if enabled else None):
        if enabled:
            emit(0, f"Starting {name}")
        result = call_tool(name, arguments if isinstance(arguments, dict) else {})
    content = [{
        "type": "text",
        "text": json.dumps(result, ensure_ascii=False, indent=2, default=str),
    }]
    for image in images_for_result(result, MAX_IMAGES):
        content.append({
            "type": "image",
            "data": image["data_base64"],
            "mimeType": image["mime_type"],
        })
    if enabled:
        emit(100, f"{name} finished" if result.get("ok") else f"{name} failed")
    return {"content": content, "isError": not bool(result.get("ok"))}


def _skills() -> dict[str, Path]:
    return {p.stem: p for p in sorted(_SKILLS.glob("*.md"))
            if p.is_file() and not p.is_symlink()}


def _model_files(record: dict):
    """Only publish files in the model's workspace, never arbitrary stored paths."""
    from atta import state

    mid = record["model_id"]
    folder = state.output_path(mid)
    receipt = state.safe_child(folder, "verify.json")
    if receipt.is_file():
        yield "receipt", receipt
    delivered = (record.get("artifacts") or {}).get("deliver")
    if delivered:
        name = Path(delivered).name
        if name.endswith("_manifest.json"):
            manifest = state.safe_child(state.safe_child(folder, "deliver"), name)
            if manifest.is_file():
                yield "manifest", manifest
    preview = state.safe_child(folder, "preview")
    for path in sorted(preview.glob("*.png")):
        try:
            if state.safe_child(preview, path.name).is_file():
                yield "preview/" + path.name, path
        except (OSError, ValueError):
            continue


def _resources() -> list[dict]:
    from atta import state

    rows = [
        {"uri": "atta://skills/" + quote(name), "name": name, "mimeType": "text/markdown"}
        for name in _skills()
    ]
    rows.append({"uri": "atta://models", "name": "Workspace models", "mimeType": _JSON})
    for record in state.list_models(limit=None):
        mid = record["model_id"]
        base = "atta://models/" + quote(mid, safe="") + "/"
        try:
            state.output_path(mid)
            if isinstance(record.get("spec"), dict):
                rows.append({"uri": base + "spec", "name": mid + " spec", "mimeType": _JSON})
            for key, path in _model_files(record):
                rows.append({"uri": base + quote(key), "name": mid + " " + key,
                             "mimeType": "image/png" if path.suffix == ".png" else _JSON})
        except (OSError, ValueError):
            continue
    return rows


def _read_resource(uri: str) -> dict:
    from atta import state

    if (not isinstance(uri, str) or not uri.startswith("atta://")
            or re.search(r"[?#]|%(?![0-9a-fA-F]{2})", uri)):
        raise ValueError("invalid resource URI")
    parts = [unquote(s, errors="strict") for s in uri[len("atta://"):].split("/")]
    if any(not s or ".." in s or "/" in s or "\\" in s or ":" in s or "\0" in s for s in parts):
        raise ValueError("invalid resource path")
    content = {"uri": uri, "mimeType": _JSON}
    if len(parts) == 2 and parts[0] == "skills":
        path = _skills().get(parts[1].removesuffix(".md"))
        if path is None:
            raise FileNotFoundError
        return {**content, "mimeType": "text/markdown", "text": path.read_text(encoding="utf-8")}
    if parts == ["models"]:
        return {**content, "text": _dumps(state.model_summaries())}
    if parts[0] != "models" or not (
        (len(parts) == 3 and parts[2] in ("spec", "receipt", "manifest"))
        or (len(parts) == 4 and parts[2] == "preview" and parts[3].endswith(".png"))
    ):
        raise ValueError("invalid model resource")
    mid = parts[1]
    state.output_path(mid)
    record = state.get(mid)
    if not record or record.get("model_id") != mid:
        raise FileNotFoundError
    if parts[2] == "spec":
        if not isinstance(record.get("spec"), dict):
            raise FileNotFoundError
        return {**content, "text": _dumps(record["spec"])}
    target = "/".join(parts[2:])
    for key, path in _model_files(record):
        if key != target:
            continue
        if parts[2] == "preview":
            raw = path.read_bytes()
            if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
                raise FileNotFoundError
            return {**content, "mimeType": "image/png",
                    "blob": base64.b64encode(raw).decode("ascii")}
        return {**content, "text": path.read_text(encoding="utf-8")}
    raise FileNotFoundError


_PROMPTS = {
    "universal_asset": (
        "Create a multi-zone 3D prop, character or concept asset.",
        {"brief": "Subject, silhouette and style", "materials": "Semantic tags and materials/colors"},
        "Build with quad_box/quad_cylinder/quad_edit (extrude_face, inset_face, quad_bevel, "
        "crease_edges, subdivide_levels) or expressive skeleton/silhouette. Set intent='asset', "
        "material_map and bake_ao=true, then inspect with preview_modes=['lit','quad'] and deliver "
        "GLB or interactive viewer_html.",
    ),
    "scene_composition": (
        "Compose and ground a multi-object 3D scene.",
        {"brief": "Objects, layout relationships and environment", "bounds": "Scene footprint in mm"},
        "Author or sprout scene parts, position them cleanly with place_on, scatter_on or "
        "distribute_along_curve, set intent='scene' and material_map, then verify grounding, "
        "inspect with lit/quad previews and deliver GLB or viewer_html.",
    ),
    "organic_sculpt": (
        "Develop an organic character or sculptural form.",
        {"brief": "Shape, pose and silhouette", "constraints": "Optional frozen ports or symmetry"},
        "Start from skeleton (backend='sparse_dc', pose, profile_scale, tags) or smooth silhouette, "
        "then refine with sculpt_field (reuse_sdf=true, mirror_x=true, paint_tag). Set intent='asset' "
        "(or 'manufacture' with freeze_ports), check lit/curvature previews and export GLB or 3MF.",
    ),
    "cad_hard_surface": (
        "Build and verify a dimensioned hard-surface part.",
        {"brief": "Part and function", "dimensions": "Critical dimensions and fits in mm"},
        "Set datums, name the driving dimensions, then build the feature graph with atta_model. "
        "Use B-Rep fillet or chamfer on analytic edges. Inspect hole clearance, wall thickness "
        "and zebra previews. Use the solver module for constrained fits. Request STEP only "
        "when the graph supports exact export.",
    ),
    "se3_assembly": (
        "Constrain an SE(3) assembly and check its motion.",
        {"parts": "Parts, ports and fixed reference", "mates": "Mate types, limits and travel"},
        "Anchor one part, define local port frames and build the assembly with atta_model. "
        "Enable assembly and use atta_assembly to sweep the driver and evaluate the tolerance "
        "stack. Report free degrees of freedom, mate residuals, collisions and worst clearance.",
    ),
    "dfm_review": (
        "Review manufacturability and propose measurable changes.",
        {"model_id": "Workspace model to review", "process": "Process, material and limits"},
        "Read the model spec and run strict verification. Enable design and use atta_design "
        "with op='audit' for the requested process. Locate each issue, cite measured and "
        "required limits, then propose a minimal atta_model patch and compare the revision "
        "to the original before recommending release.",
    ),
}


def _prompt_list() -> list[dict]:
    return [
        {"name": name, "description": description, "arguments": [
            {"name": key, "type": "string", "description": help_text, "required": False}
            for key, help_text in fields.items()
        ]}
        for name, (description, fields, _) in _PROMPTS.items()
    ]


def _get_prompt(params: dict) -> dict:
    name = params.get("name")
    args = params.get("arguments", {})
    if not isinstance(name, str) or name not in _PROMPTS or not isinstance(args, dict):
        raise ValueError("unknown prompt or invalid arguments")
    description, fields, steps = _PROMPTS[name]
    if any(k not in fields or not isinstance(v, str) for k, v in args.items()):
        raise ValueError("invalid prompt arguments")
    text = (
        f"{description} Work in Spec v3 (mm, degrees, +Z up). Clarify missing design inputs. "
        "Load optional modules lazily via atta_module(action='enable'). "
        f"{steps} Run atta_inspect with verify=true and report the receipt and model_id. "
        "On a pass, use atta_deliver. For a degraded result, explain the issues and request "
        "approval before setting allow_degraded=true. Stop on failure.\nDesign inputs\n" + _dumps(args)
    )
    return {"description": description, "messages": [
        {"role": "user", "content": {"type": "text", "text": text}},
    ]}


def process_request(req, *, notify=None):
    """Dispatch JSON-RPC, emitting progress only on a transport with a notifier."""
    if not isinstance(req, dict):
        return {
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32600, "message": "invalid request: expected object"},
        }

    req_id = req.get("id")
    method = req.get("method")
    params = req.get("params") or {}
    if not isinstance(params, dict):
        params = {}

    if req.get("jsonrpc") != "2.0":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32600, "message": "invalid request: jsonrpc must be '2.0'"},
        }

    if "id" not in req:
        return None

    if method == "initialize":
        return {"jsonrpc": "2.0", "id": req_id, "result": _initialize(params)}
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": tool_schemas()}}
    if method == "tools/call":
        return {"jsonrpc": "2.0", "id": req_id, "result": _tool_result(params, notify)}
    response = {"jsonrpc": "2.0", "id": req_id}
    try:
        if method == "resources/list":
            return {**response, "result": {"resources": _resources()}}
        if method == "resources/templates/list":
            templates = [
                {"uriTemplate": "atta://" + uri, "name": name, "mimeType": mime}
                for uri, name, mime in _TEMPLATES
            ]
            return {**response, "result": {"resourceTemplates": templates}}
        if method == "resources/read":
            return {**response, "result": {"contents": [_read_resource(params.get("uri"))]}}
        if method == "prompts/list":
            return {**response, "result": {"prompts": _prompt_list()}}
        if method == "prompts/get":
            return {**response, "result": _get_prompt(params)}
    except OSError:
        return {**response, "error": {"code": -32002, "message": "resource not found"}}
    except ValueError:
        return {**response, "error": {"code": -32602, "message": "invalid parameters"}}
    if method == "logging/setLevel":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"method not found: {method!r}"},
    }


def _stdio_request(req):
    try:
        return process_request(req, notify=_write)
    except Exception as exc:  # noqa: BLE001
        _log("request failed:", type(exc).__name__, exc)
        return {
            "jsonrpc": "2.0",
            "id": req.get("id") if isinstance(req, dict) else None,
            "error": {"code": -32603, "message": "internal error"},
        }


def _serve_line(line: str | bytes, executor: ThreadPoolExecutor) -> None:
    line = line.strip()
    if not line:
        return
    try:
        req = json.loads(line)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        _err(None, -32700, f"parse error: {exc}")
        return

    def worker():
        if isinstance(req, list):
            responses = [r for item in req if (r := _stdio_request(item)) is not None]
            if responses:
                _write(responses)
        else:
            resp = _stdio_request(req)
            if resp is not None:
                _write(resp)

    # Reads must observe earlier model builds and lazy module activations. Keep
    # pings responsive without retaining completed futures for a whole session.
    if isinstance(req, dict) and req.get("method") == "ping":
        worker()
    else:
        executor.submit(worker)


def serve(*, profile: str | None = None) -> int:
    selected = str(profile or os.environ.get("ATTA_PROFILE") or "core").strip().lower()
    if selected not in PROFILES:
        _log(f"unknown profile {selected!r}, falling back to 'core'")
        selected = "core"
    REGISTRY.apply_profile(selected, silent=True)

    REGISTRY.register_listener(notify_tools_changed)
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="atta-mcp")
    try:
        # Let the JSON decoder handle UTF-8 bytes independently of the console code page.
        for line in getattr(sys.stdin, "buffer", sys.stdin):
            _serve_line(line, executor)
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown(wait=True)
        REGISTRY.unregister_listener(notify_tools_changed)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Atta MCP stdio server")
    parser.add_argument("--version", action="store_true", help="print version and exit")
    parser.add_argument(
        "--profile",
        default=None,
        choices=sorted(PROFILES),
        help="initial module profile (default: ATTA_PROFILE or 'core')",
    )
    args = parser.parse_args(argv)
    if args.version:
        print(f"{VERSION} ({CODENAME})", file=sys.stderr)
        return 0
    chosen = args.profile or os.environ.get("ATTA_PROFILE") or "core"
    _log(f"starting stdio server v{VERSION} ({CODENAME}) profile={chosen}")
    return serve(profile=chosen)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
