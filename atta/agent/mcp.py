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
from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
import threading

from atta.core.registry import PROFILES, REGISTRY
from atta.version import CODENAME, VERSION

from .tools import call_tool, images_for_result, tool_schemas

SERVER_NAME = "atta"
PROTOCOLS = ("2024-11-05", "2025-03-26", "2025-06-18")
DEFAULT_PROTOCOL = "2024-11-05"
MAX_IMAGES = 4

_WRITE_LOCK = threading.Lock()


def _log(*parts) -> None:
    print("[atta.mcp]", *parts, file=sys.stderr, flush=True)


def _dumps(value) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _write(message: dict) -> None:
    line = _dumps(message)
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


def _tool_result(params: dict) -> dict:
    name = (params or {}).get("name")
    arguments = (params or {}).get("arguments")
    if not isinstance(name, str) or not name:
        return {
            "content": [{"type": "text", "text": "tools/call requires a name"}],
            "isError": True,
        }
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
    return {"content": content, "isError": not bool(result.get("ok"))}


def process_request(req):
    """Pure JSON-RPC dispatch.  Returns a response dict or ``None`` for notifications."""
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
        return {"jsonrpc": "2.0", "id": req_id, "result": _tool_result(params)}
    if method == "resources/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"resources": []}}
    if method == "prompts/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"prompts": []}}
    if method == "logging/setLevel":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"method not found: {method!r}"},
    }


def _serve_line(
    line: str,
    executor: ThreadPoolExecutor,
    futures: list,
    module_futures: list | None = None,
) -> None:
    line = line.strip()
    if not line:
        return
    try:
        req = json.loads(line)
    except json.JSONDecodeError as exc:
        _err(None, -32700, f"parse error: {exc}")
        return

    if isinstance(req, list):
        responses = []
        for item in req:
            try:
                resp = process_request(item)
            except Exception as exc:  # noqa: BLE001
                _log("batch item failed:", type(exc).__name__, exc)
                resp = {
                    "jsonrpc": "2.0",
                    "id": item.get("id") if isinstance(item, dict) else None,
                    "error": {"code": -32603, "message": "internal error"},
                }
            if resp is not None:
                responses.append(resp)
        if responses:
            _write(responses)
        return

    if not isinstance(req, dict):
        _err(None, -32600, "invalid request")
        return

    if req.get("method") == "tools/call" and "id" in req:
        def worker(payload=req):
            try:
                resp = process_request(payload)
            except Exception as exc:  # noqa: BLE001
                _log("tools/call failed:", type(exc).__name__, exc)
                resp = {
                    "jsonrpc": "2.0",
                    "id": payload.get("id"),
                    "result": {
                        "content": [{
                            "type": "text",
                            "text": f"tool failed: {type(exc).__name__}: {exc}",
                        }],
                        "isError": True,
                    },
                }
            if resp is not None:
                _write(resp)

        fut = executor.submit(worker)
        futures.append(fut)
        tool_name = (req.get("params") or {}).get("name")
        if module_futures is not None and tool_name == "atta_module":
            module_futures.append(fut)
        return

    if req.get("method") == "tools/list" and module_futures:
        # Ensure pipelined tools/list observes immediately preceding atta_module mutations.
        pending = list(module_futures)
        module_futures.clear()
        for fut in pending:
            try:
                fut.result()
            except Exception:  # noqa: BLE001
                pass

    resp = process_request(req)
    if resp is not None:
        _write(resp)


def serve(*, profile: str | None = None) -> int:
    selected = str(profile or os.environ.get("ATTA_PROFILE") or "core").strip().lower()
    if selected not in PROFILES:
        _log(f"unknown profile {selected!r}, falling back to 'core'")
        selected = "core"
    REGISTRY.apply_profile(selected, silent=True)

    REGISTRY.register_listener(notify_tools_changed)
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="atta-mcp")
    futures: list = []
    module_futures: list = []
    try:
        for line in sys.stdin:
            _serve_line(line, executor, futures, module_futures)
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
