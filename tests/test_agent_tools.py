# -*- coding: utf-8 -*-
"""Contract tests for the Atta v1.3.5beta (gauss-core) 4-tool progressive agent surface."""

from __future__ import annotations

import json
import sys
import time
import types

import pytest

from atta.agent import tools
from atta.core.registry import MODULES, REGISTRY
from atta.errors import AttaError

EXPECTED_CORE = [
    "atta_model",
    "atta_inspect",
    "atta_deliver",
    "atta_module",
]


def _fake_kernel(calls, *, error=None):
    """A stand-in atta.core.kernel whose calls are recorded."""
    def make(name):
        def handler(*args, **kwargs):
            calls.append((name, kwargs))
            if error is not None:
                raise error
            return {"tool": f"atta_{name}", "kwargs": kwargs}
        return handler

    return types.SimpleNamespace(
        model=make("model"),
        inspect=make("inspect"),
        deliver=make("deliver"),
        module=make("module"),
        doctor=make("doctor"),
        catalog=make("catalog"),
    )


def test_every_core_tool_listed_exactly_once_in_order():
    REGISTRY.reset()
    assert [tool["name"] for tool in tools.CORE_TOOLS] == EXPECTED_CORE
    assert [tool["name"] for tool in tools.tool_schemas()] == EXPECTED_CORE
    assert tuple(tools.TOOL_NAMES) == tuple(EXPECTED_CORE)
    assert list(tools.TOOL_BY_NAME) == EXPECTED_CORE


def test_every_tool_has_a_usable_json_schema():
    REGISTRY.reset()
    for tool in tools.tool_schemas(include_all=True):
        assert set(tool) == {"name", "description", "inputSchema"}
        assert tool["name"].startswith("atta_")
        assert isinstance(tool["description"], str) and len(tool["description"]) > 20

        schema = tool["inputSchema"]
        assert schema["type"] == "object"
        assert isinstance(schema["properties"], dict)
        assert isinstance(schema.get("required", []), list)
        for key, prop in schema["properties"].items():
            assert isinstance(key, str) and key
            assert isinstance(prop, dict)
        # Must be JSON serialisable as-is (MCP/manifest contracts).
        json.dumps(tool)

    assert len(tools.tool_schemas(include_all=True)) == len(EXPECTED_CORE) + len(MODULES)


def test_unknown_tool_is_a_structured_error():
    out = tools.call_tool("atta_nope", {})
    assert out["ok"] is False
    assert out["tool"] == "atta_nope"
    assert out["data"] is None
    assert set(out) == {"ok", "tool", "data", "error", "ms"}
    error = out["error"]
    assert set(error) >= {"code", "message", "path", "fix"}
    assert error["code"] == "unknown_tool"
    assert "atta_model" in error["fix"]
    assert isinstance(out["ms"], float)


def test_bad_arguments_are_a_value_not_a_crash():
    out = tools.call_tool("atta_module", ["not", "an", "object"])
    assert out["ok"] is False
    assert out["error"]["code"] == "bad_arguments"
    assert out["error"]["path"] == "arguments"
    assert out["error"]["fix"]
    assert "Traceback" not in json.dumps(out)


def test_success_envelope_and_unknown_arg_warnings(monkeypatch):
    calls = []
    fake = _fake_kernel(calls)
    monkeypatch.setitem(sys.modules, "atta.core.kernel", fake)

    out = tools.call_tool("atta_model", {
        "op": "validate",
        "spec": {"schema": "atta.spec/v3", "model": {"kind": "graph", "features": []}},
        "bogus_field": "must be dropped",
        "name": None,
    })

    assert out["ok"] is True
    assert out["tool"] == "atta_model"
    assert out["error"] is None
    assert out["data"]["tool"] == "atta_model"
    assert out["ms"] >= 0
    assert out["warnings"][0]["code"] == "ignored_argument"
    assert out["warnings"][0]["argument"] == "bogus_field"

    assert len(calls) == 1
    name, kwargs = calls[0]
    assert name == "model"
    assert kwargs["op"] == "validate"
    assert "bogus_field" not in kwargs


@pytest.mark.parametrize("name,args,expected_fn", [
    ("atta_model", {"op": "validate", "spec": {"schema": "atta.spec/v3", "model": {"kind": "graph", "features": []}}}, "model"),
    ("atta_inspect", {"verify": True}, "inspect"),
    ("atta_deliver", {"formats": ["glb"]}, "deliver"),
    ("atta_module", {"action": "list"}, "module"),
    ("atta_doctor", {}, "doctor"),
    ("atta_catalog", {}, "catalog"),
])
def test_core_and_compat_handlers_dispatch(monkeypatch, name, args, expected_fn):
    calls = []
    monkeypatch.setitem(sys.modules, "atta.core.kernel", _fake_kernel(calls))
    out = tools.call_tool(name, args)
    assert out["ok"] is True, out
    assert calls and calls[0][0] == expected_fn
    assert out["data"]["tool"] == f"atta_{expected_fn}"


def test_attaerror_becomes_code_message_path_fix(monkeypatch):
    calls = []
    err = AttaError(
        "blender_missing",
        "Blender was not found",
        path="blender",
        fix="install Blender or set ATTA_BLENDER",
    )
    monkeypatch.setitem(sys.modules, "atta.core.kernel", _fake_kernel(calls, error=err))

    out = tools.call_tool("atta_module", {"action": "doctor"})
    assert out["ok"] is False
    assert out["data"] is None
    assert out["error"]["code"] == "blender_missing"
    assert out["error"]["message"] == "Blender was not found"
    assert out["error"]["path"] == "blender"
    assert out["error"]["fix"].startswith("install Blender")
    assert "traceback" not in out
    assert "Traceback" not in json.dumps(out)


def test_unexpected_exception_is_redacted(monkeypatch):
    calls = []
    monkeypatch.setitem(
        sys.modules,
        "atta.core.kernel",
        _fake_kernel(calls, error=RuntimeError("kaboom")),
    )

    out = tools.call_tool("atta_module", {"action": "list"})
    assert out["ok"] is False
    assert out["error"]["code"] == "internal_error"
    assert "kaboom" in out["error"]["message"]
    assert set(out["error"]) >= {"code", "message", "path", "fix"}
    assert "traceback" not in out
    assert "Traceback" not in json.dumps(out)


def test_timeout_is_enforced_when_requested(monkeypatch):
    def slow(*args, **kwargs):
        time.sleep(0.4)
        return {"too": "late"}

    fake = types.SimpleNamespace(
        model=slow, inspect=slow, deliver=slow, module=slow, doctor=slow, catalog=slow,
    )
    monkeypatch.setitem(sys.modules, "atta.core.kernel", fake)

    started = time.perf_counter()
    out = tools.call_tool("atta_model", {"op": "build"}, timeout=0.05)
    elapsed = time.perf_counter() - started

    assert out["ok"] is False
    assert out["error"]["code"] == "timeout"
    assert elapsed < 0.35


def test_manifests_have_core_tools():
    from atta.agent import manifest

    REGISTRY.reset()
    assert len(manifest("openai")) == len(EXPECTED_CORE)
    assert len(manifest("anthropic")) == len(EXPECTED_CORE)
    assert len(manifest("mcp")) == len(EXPECTED_CORE)
    generic = manifest("generic")
    assert generic["name"] == "atta"
    assert len(generic["tools"]) == len(EXPECTED_CORE)
    with pytest.raises(ValueError):
        manifest("bogus")
