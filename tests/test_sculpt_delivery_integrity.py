# -*- coding: utf-8 -*-
"""A sculpt's retained parent graph must not replace the mesh that passed verification."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np
import pytest
import trimesh

from atta import spec, state
from atta.agent.tools import call_tool
from atta.core import kernel
from atta.core.export import export_deliverables
from atta.modules.sculpt import _commit_sculpt_asset


@pytest.fixture
def parent(tmp_path, monkeypatch):
    monkeypatch.setenv("ATTA_HOME", str(tmp_path))
    return kernel.model(spec={
        "schema": spec.SCHEMA,
        "name": "parent",
        "model": {"kind": "graph", "units": "mm", "features": [
            {"id": "body", "op": "box", "args": {"size": [40, 20, 10]}},
        ]},
    })["model_id"]


@pytest.fixture
def sculpt(parent):
    rec, mesh, finish = kernel.load_model(parent)
    edited = mesh.transform(scale=(0.5, 0.75, 3))  # 20 x 15 x 30 mm
    assert edited.is_watertight and edited.hash() != mesh.hash()
    asset = _commit_sculpt_asset(edited, rec, finish, name="edited", op_label="stretch")
    record = state.get(asset["model_id"])
    assert record["spec"] == rec["spec"]
    assert record["mesh_hash"] == edited.hash()
    return record


def test_verified_sculpt_rejects_step_but_delivers_edited_stl(sculpt, tmp_path):
    result = call_tool("atta_deliver", {
        "model_id": sculpt["model_id"], "formats": ["step", "stl"], "outdir": str(tmp_path),
    })
    assert result["ok"], result["error"]
    data = result["data"]
    assert data["verify"]["verdict"] == "pass"
    assert data["verify"]["mesh_hash"] == sculpt["mesh_hash"]
    files = {row["format"]: row for row in data["files"]}
    stl = trimesh.load_mesh(files["stl"]["path"])
    assert stl.is_watertight
    assert stl.extents == pytest.approx([20, 15, 30])
    assert data["status"] == "partial"
    assert set(files) == {"stl"}
    assert not list(tmp_path.glob("*.step"))
    failure, = data["errors"]
    assert failure["format"] == "step"
    error = failure["error"]
    assert error["code"] == "brep_unsupported"
    assert error["path"] == "formats.step"
    assert "stl" in error["fix"]


def test_direct_sculpt_step_cannot_use_part_specs(sculpt, tmp_path):
    _, mesh, _ = kernel.load_model(sculpt["model_id"])
    result = export_deliverables(
        None, ["step"], tmp_path, metadata={"kind": sculpt["kind"]},
        parts=[{"id": "edited", "mesh": mesh, "spec": sculpt["spec"]}],
    )
    assert result["status"] == "failed"
    assert result["errors"]["step"]["code"] == "brep_unsupported"
    assert not result["files"] and not list(tmp_path.glob("*.step"))


def _front_aspect(path):
    # The title block uses the mesh bbox even if the projected lines came from the parent.
    lines = ET.parse(path).findall(".//{*}g[@id='view-front']/{*}polyline")
    points = [xy.split(",") for line in lines for xy in line.attrib["points"].split()]
    width, height = np.ptp(np.asarray(points, dtype=float), axis=0)
    return width / height


def test_sculpt_svg_projects_edited_outline(sculpt):
    result = kernel.deliver(sculpt["model_id"], formats=["svg_drawing"])
    assert result["status"] == "ok", result["errors"]
    drawing, = result["files"]
    assert _front_aspect(drawing["path"]) == pytest.approx(20 / 30, rel=1e-3)
    assert drawing["backend"] == "mesh_hlr"


def test_sculpt_dxf_dimensions_measure_edited_outline(sculpt):
    ezdxf = pytest.importorskip("ezdxf")
    result = kernel.deliver(sculpt["model_id"], formats=["dxf"])
    assert result["status"] == "ok", result["errors"]
    drawing, = result["files"]
    entities = ezdxf.readfile(drawing["path"]).modelspace()
    dims = sorted(dim.get_measurement() for dim in entities.query("DIMENSION"))
    assert dims == pytest.approx([20, 30])
    assert drawing["backend"] == "mesh_hlr"


def test_unedited_graph_keeps_analytic_step_and_hlr(parent):
    b = pytest.importorskip("build123d")
    result = kernel.deliver(parent, formats=["step", "svg_drawing"])
    assert result["status"] == "ok", result["errors"]
    files = {row["format"]: row for row in result["files"]}
    assert b.import_step(files["step"]["path"]).volume == pytest.approx(40 * 20 * 10)
    assert files["svg_drawing"]["backend"] == "occt_hlr"
    assert _front_aspect(files["svg_drawing"]["path"]) == pytest.approx(40 / 10, rel=1e-3)
