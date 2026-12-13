# -*- coding: utf-8 -*-
"""Verify package manifests, plugin metadata, docs, and live engine counts match 1.3.6beta."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from atta import assembly, engine, version
from atta.agent import tools
from atta.core.registry import MODULES

REPO = Path(__file__).resolve().parents[1]


def _read(rel: str) -> str:
    return (REPO / rel).read_text(encoding="utf-8")


def _pyproject_version() -> str:
    text = _read("pyproject.toml")
    try:
        import tomllib
        return tomllib.loads(text)["project"]["version"]
    except ImportError:
        m = re.search(r'^version\s*=\s*"([^"]+)"', text, re.MULTILINE)
        assert m, "version not found in pyproject.toml"
        return m.group(1)


def _semver_from_pep440(py_ver: str) -> str:
    # "1.3.6b0" -> "1.3.6-beta.0"
    m = re.fullmatch(r"(\d+\.\d+\.\d+)b(\d+)", py_ver)
    if m:
        return f"{m.group(1)}-beta.{m.group(2)}"
    return py_ver


def test_package_and_plugin_versions_match():
    assert version.VERSION == "1.4.0beta"
    assert version.CODENAME == "forma-hands"
    pep_ver = _pyproject_version()
    assert pep_ver == "1.4.0b0"
    js_ver = _semver_from_pep440(pep_ver)
    assert js_ver == "1.4.0-beta.0"

    root_pkg = json.loads(_read("package.json"))
    plugin_pkg = json.loads(_read("plugin/package.json"))
    zcode_pkg = json.loads(_read("plugins/atta/.zcode-plugin/plugin.json"))
    market = json.loads(_read("plugins/marketplace.json"))
    ag_pkg = json.loads(_read("plugins/antigravity/plugin.json"))

    assert root_pkg["version"] == js_ver
    assert plugin_pkg["version"] == js_ver
    assert zcode_pkg["version"] == js_ver
    assert market["plugins"][0]["version"] == js_ver
    assert ag_pkg["version"] == js_ver

    index_js = _read("plugin/lib/index.js")
    m = re.search(r"const VERSION = '([^']+)'", index_js)
    assert m and m.group(1) == js_ver


def test_live_engine_counts():
    cat = engine.catalog()
    assert [t["name"] for t in tools.CORE_TOOLS] == [
        "atta_model", "atta_inspect", "atta_deliver", "atta_module",
    ]
    assert set(MODULES) == {
        "assembly", "solver", "sculpt", "perception", "seeds", "design", "blender_studio",
    }
    assert cat["version"] == "1.4.0beta"
    assert cat["codename"] == "forma-hands"
    assert cat["kernel_mode"] == "blank_slate"
    assert len(cat["recipes"]) == 0
    assert len(cat["materials"]) == 53
    assert len(cat["features"]) >= 84
    assert len(assembly.MATE_TYPES) == 20


def test_install_and_handoff_guides_match_current():
    install_md = _read("INSTALL_ANTIGRAVITY.md")
    handoff_md = _read("HANDOFF_ATTA_1.3.5BETA.md")
    release_md = _read("docs/RELEASE-1.4.0beta.md")
    readme_md = _read("README.md")
    readme_zh = _read("README.zh-CN.md")
    llms_txt = _read("llms.txt")
    skill_md = _read("SKILL.md")
    for text in (install_md, release_md, readme_md, readme_zh, llms_txt, skill_md):
        assert "1.4.0beta" in text
        assert "forma-hands" in text
        assert "atta_module" in text
    assert "1.3.5beta" in handoff_md and "gauss-core" in handoff_md
    for text in (install_md, handoff_md, release_md):
        assert "atta_model" in text
        assert "atta_inspect" in text
        assert "atta_deliver" in text


def test_current_guides_use_progressive_tools_and_geometry_policy():
    core = {tool["name"] for tool in tools.CORE_TOOLS}
    obsolete = re.compile(r"\batta_(?:catalog|doctor|spec|verify|describe|preview|variant|run|conjure)\b")
    for rel in ("docs/QUALITY.md", "docs/ROADMAP.md", "docs/ARCHITECTURE.md",
                "docs/BASID.md", "docs/SHAPE_COVERAGE.md",
                "plugin/README.md", "plugin/skills/atta/SKILL.md"):
        text = _read(rel)
        assert version.VERSION in text and version.CODENAME in text, rel
        assert all(name in text for name in core), rel
        assert not obsolete.search(text) and "15-tool" not in text, rel
    for rel in ("docs/QUALITY.md", "plugin/skills/atta/SKILL.md"):
        text = _read(rel)
        assert "bevel_mm" not in text
        assert all(term in text for term in ("graph", "assembly", "atta_seed", "fillet", "chamfer", "SDF"))
    for ref in (REPO / "plugin/skills/atta/references").glob("*.md"):
        text = ref.read_text(encoding="utf-8")
        assert not obsolete.search(text) and "bevel_mm" not in text, ref


@pytest.mark.parametrize("rel", [
    "docs/ARCHITECTURE.md",
    "plugin/skills/atta/SKILL.md",
    "plugin/skills/atta/references/spec-v3.md",
    "plugin/skills/atta/references/assembly.md",
])
def test_published_spec_examples_build_and_inspect(rel, tmp_path, monkeypatch):
    monkeypatch.setenv("ATTA_HOME", str(tmp_path))
    examples = [json.loads(block) for block in re.findall(r"```json\n(.*?)\n```", _read(rel), re.S)]
    spec, = [doc for doc in examples if doc.get("schema") == "atta.spec/v3"]
    built = tools.call_tool("atta_model", {"spec": spec})
    assert built["ok"], built
    mid = built["data"]["model_id"]
    result = tools.call_tool("atta_inspect", {"model_id": mid})
    assert result["ok"], result
    data = result["data"]
    assert data["verify"]["verdict"] == "pass", data["verify"]["issues"]
    if spec["model"]["kind"] == "assembly":
        assert data["assembly"]["dof"]["dof"] == 1
        assert not data["assembly"]["collision"]["collisions"]
    else:
        assert data["facts"]["closed"] and data["facts"]["n_components"] == 1
        assert data["facts"]["genus"] == 1


def test_sculpt_skill_covers_wp8_field_ops_and_offset_units():
    from atta.families.surface_sculpt_ops import _scale_sculpt_op

    text = _read("atta/skills/sculpt.md")
    for op in ("reinitialize", "morph_offset", "morph_open", "morph_close", "curvature_smooth"):
        assert f"`{op}`" in text
    # The current adapter scales radius but passes signed offset distances through.
    example = re.search(r'`(\{"op":"morph_offset",[^}]*\})`', text)
    assert example and "+0.5 mm" in text
    operation = _scale_sculpt_op(json.loads(example.group(1)), 1e-3, "ops[0]")
    assert operation["distance"] == pytest.approx(0.0005)
