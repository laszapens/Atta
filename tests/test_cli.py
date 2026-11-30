# -*- coding: utf-8 -*-
"""CLI contract: JSON envelopes, tool bridge, version (blank-slate 1.3.1beta)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from atta.version import VERSION

ROOT = Path(__file__).resolve().parents[1]


def _cup_spec() -> dict:
    return {
        "schema": "atta.spec/v3",
        "name": "cli_cup",
        "model": {
            "kind": "graph",
            "features": [
                {"id": "body", "op": "cylinder", "args": {"radius": 38.0, "height": 90.0}},
                {"id": "cav", "op": "cylinder", "args": {"radius": 34.0, "height": 88.0, "center": [0, 0, 52.0]}},
                {"id": "cup", "op": "difference", "inputs": ["body", "cav"]},
            ],
        },
    }


def run(args, home, timeout=120):
    env = dict(os.environ)
    env["ATTA_HOME"] = str(home)
    env["PYTHONPATH"] = str(ROOT)
    return subprocess.run(
        [sys.executable, "-m", "atta", *args],
        cwd=str(ROOT), env=env, text=True, capture_output=True, timeout=timeout,
    )


def test_version(tmp_path):
    p = run(["--version"], tmp_path)
    assert p.returncode == 0
    assert p.stdout.strip() == VERSION


def test_doctor_json_envelope(tmp_path):
    p = run(["--json", "doctor"], tmp_path)
    assert p.returncode == 0, p.stderr
    data = json.loads(p.stdout)
    assert data["ok"] is True
    assert data["data"]["recipes"] == []
    assert data["data"]["features"] >= 70


def test_tool_bridge(tmp_path):
    p = run(["--json", "tool", "atta_catalog", "--args", "{}"], tmp_path)
    assert p.returncode == 0, p.stderr
    data = json.loads(p.stdout)
    assert data["ok"] is True
    assert data["tool"] == "atta_catalog"
    assert data["data"]["kernel_mode"] == "blank_slate"
    assert len(data["data"]["features"]) >= 70


def test_model_and_describe(tmp_path):
    spec_file = tmp_path / "cup.json"
    spec_file.write_text(json.dumps(_cup_spec()), encoding="utf-8")
    p = run(["--json", "model", "--spec-file", str(spec_file), "--quality", "draft"], tmp_path)
    assert p.returncode == 0, p.stderr
    data = json.loads(p.stdout)
    mid = data["data"]["model_id"]
    assert data["data"]["facts"]["closed"] is True
    p2 = run(["--json", "describe", "--model-id", mid, "--probe", "bbox"], tmp_path)
    assert p2.returncode == 0, p2.stderr
    d2 = json.loads(p2.stdout)
    assert "bbox" in d2["data"]["probes"]


def test_perceive_cli(tmp_path):
    spec_file = tmp_path / "cup.json"
    spec_file.write_text(json.dumps(_cup_spec()), encoding="utf-8")
    p = run(["--json", "model", "--spec-file", str(spec_file), "--quality", "draft"], tmp_path)
    assert p.returncode == 0, p.stderr
    mid = json.loads(p.stdout)["data"]["model_id"]
    p2 = run(["--json", "perceive", "--model-id", mid, "--res", "12"], tmp_path)
    assert p2.returncode == 0, p2.stderr
    data = json.loads(p2.stdout)["data"]
    pack = data["perception"]
    assert "mm" in pack["text"]
    assert pack["views"]["front"]["coverage"] > 0.0
    assert len(pack["sections"]) == 1


def test_perceive_human_viewer(tmp_path):
    spec_file = tmp_path / "cup.json"
    spec_file.write_text(json.dumps(_cup_spec()), encoding="utf-8")
    p = run(["--json", "model", "--spec-file", str(spec_file), "--quality", "draft"], tmp_path)
    assert p.returncode == 0, p.stderr
    mid = json.loads(p.stdout)["data"]["model_id"]
    p2 = run(["perceive", "--model-id", mid, "--res", "10",
              "--views", "front,top"], tmp_path)
    assert p2.returncode == 0, p2.stderr
    assert "[front]" in p2.stdout
    assert "[top]" in p2.stdout
    assert "#" in p2.stdout
    assert not p2.stdout.lstrip().startswith("{")


def test_error_is_structured(tmp_path):
    p = run(["--json", "model", "--recipe", "does.not.exist"], tmp_path)
    assert p.returncode == 1
    data = json.loads(p.stdout)
    assert data["ok"] is False
    assert data["error"]["code"]
    assert data["error"]["fix"]
