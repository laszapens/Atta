# -*- coding: utf-8 -*-
"""Manifests for OpenAI, Anthropic, MCP, and generic hosts.

All four are dynamic projections of :func:`atta.agent.tools.tool_schemas`.
"""

from __future__ import annotations

from atta.core.registry import REGISTRY
from atta.version import CODENAME, VERSION

from .tools import DEFAULT_TIMEOUTS, tool_schemas

__all__ = ["build_manifest"]


def _openai(profile: str | None = None) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["inputSchema"],
            },
        }
        for tool in tool_schemas(profile=profile)
    ]


def _anthropic(profile: str | None = None) -> list[dict]:
    return [
        {
            "name": tool["name"],
            "description": tool["description"],
            "input_schema": tool["inputSchema"],
        }
        for tool in tool_schemas(profile=profile)
    ]


def _generic(profile: str | None = None) -> dict:
    tools = tool_schemas(profile=profile)
    return {
        "schema": "atta.agent/v2",
        "name": "atta",
        "version": VERSION,
        "codename": CODENAME,
        "profile": profile or REGISTRY.active_profile(),
        "enabled_modules": REGISTRY.enabled_modules() if profile is None else None,
        "tools": [
            {
                "name": tool["name"],
                "description": tool["description"],
                "input_schema": tool["inputSchema"],
                "long": tool["name"] in DEFAULT_TIMEOUTS,
                "timeout_s": DEFAULT_TIMEOUTS.get(tool["name"]),
            }
            for tool in tools
        ],
        "call": {
            "module": "atta.agent.tools:call_tool",
            "cli": "python3 -m atta --json tool <tool> --args-file <json>",
            "mcp_stdio": "python3 -m atta.agent.mcp --profile core",
            "http": "POST /call {tool, args} | POST /mcp <json-rpc>",
        },
    }


def build_manifest(fmt: str = "generic", *, profile: str | None = None):
    """Return the tool manifest in the requested host format."""
    key = str(fmt or "generic").strip().lower()
    if key in {"openai", "function", "functions"}:
        return _openai(profile=profile)
    if key in {"anthropic", "claude"}:
        return _anthropic(profile=profile)
    if key in {"mcp", "raw"}:
        return tool_schemas(profile=profile)
    if key in {"generic", "json"}:
        return _generic(profile=profile)
    raise ValueError(
        f"unknown manifest format {fmt!r} (supported: openai, anthropic, mcp, generic)"
    )
