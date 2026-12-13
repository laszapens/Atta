# -*- coding: utf-8 -*-
"""CLI contract for the gauss-core kernel and progressive modules."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from atta.version import CODENAME, VERSION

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
    env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(
        [sys.executable, "-m", "atta", *args],
        cwd=str(ROOT), env=env, encoding="utf-8", capture_output=True, timeout=timeout,
    )


def test_version(tmp_path):
    p = run(["--version"], tmp_path)
    assert p.returncode == 0
    assert p.stdout.strip() == f"{VERSION} ({CODENAME})"


def test_doctor_json_envelope(tmp_path):
    p = run(["--json", "doctor"], tmp_path)
    assert p.returncode == 0, p.stderr
    data = json.loads(p.stdout)
    assert data["ok"] is True
    assert data["data"]["recipes"] == []
    assert data["data"]["features"] >= 77
    assert data["data"]["export"]["blender_required"] is False
    assert data["data"]["preview"]["backend"] == "native_numpy"


def test_tool_bridge(tmp_path):
    p = run(["--json", "tool", "atta_module", "--args", '{"action":"list"}'], tmp_path)
    assert p.returncode == 0, p.stderr
    data = json.loads(p.stdout)
    assert data["ok"] is True
    assert data["tool"] == "atta_module"
    assert data["data"]["profile"] == "core"
    assert data["data"]["enabled_modules"] == []
    assert "atta_seed" in {row["tool"] for row in data["data"]["modules"]}


def test_model_and_inspect(tmp_path):
    spec_file = tmp_path / "cup.json"
    spec_file.write_text(json.dumps(_cup_spec()), encoding="utf-8")
    p = run(["--json", "model", "--spec-file", str(spec_file), "--quality", "draft"], tmp_path)
    assert p.returncode == 0, p.stderr
    data = json.loads(p.stdout)
    mid = data["data"]["model_id"]
    assert data["data"]["facts"]["closed"] is True
    p2 = run(["--json", "inspect", "--model-id", mid, "--probe", "bbox"], tmp_path)
    assert p2.returncode == 0, p2.stderr
    d2 = json.loads(p2.stdout)
    assert "bbox" in d2["data"]["probes"]
    assert d2["data"]["verify"]["verdict"] == "pass"
    assert d2["data"]["model_id"] == mid
    delivery = run(["--json", "deliver", "--model-id", mid, "--formats", "stl",
                    "--outdir", str(tmp_path / "delivery")], tmp_path)
    assert delivery.returncode == 0, delivery.stderr
    receipt = json.loads(delivery.stdout)["data"]
    assert receipt["backend"] == "native" and receipt["verify"]["verdict"] == "pass"
    assert Path(receipt["files"][0]["path"]).stat().st_size > 84


def test_perceive_cli(tmp_path):
    spec_file = tmp_path / "cup.json"
    spec_file.write_text(json.dumps(_cup_spec()), encoding="utf-8")
    p = run(["--json", "model", "--spec-file", str(spec_file), "--quality", "draft"], tmp_path)
    assert p.returncode == 0, p.stderr
    mid = json.loads(p.stdout)["data"]["model_id"]
    p2 = run(["--json", "module", "call", "perception", "--op", "perceive",
              "--args", json.dumps({"model_id": mid, "res": 12})], tmp_path)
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
    p2 = run(["module", "call", "perception", "--op", "perceive", "--args",
              json.dumps({"model_id": mid, "res": 10, "views": ["front", "top"]})], tmp_path)
    assert p2.returncode == 0, p2.stderr
    header, _, body = p2.stdout.partition("{")
    assert mid in header and "mm" in header
    views = json.loads("{" + body)["perception"]["views"]
    assert set(views) == {"front", "top"}
    for view in views.values():
        assert len(view["ascii"]) == 10 and "#" in "".join(view["ascii"])


def test_error_is_structured(tmp_path):
    bad = {"model": {"kind": "recipe", "id": "does.not.exist"}}
    p = run(["--json", "model", "--spec", json.dumps(bad)], tmp_path)
    assert p.returncode == 1
    data = json.loads(p.stdout)
    assert data["ok"] is False
    assert data["error"]["code"] == "spec_invalid"
    assert data["error"]["details"][0]["path"] == "$.model.id"
    assert data["error"]["fix"]
