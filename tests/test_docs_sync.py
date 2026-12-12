# -*- coding: utf-8 -*-
"""Verify package manifests, plugin metadata, docs, and live engine counts match 1.3.6beta."""

from __future__ import annotations

import json
import re
from pathlib import Path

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
    assert version.VERSION == "1.3.6beta"
    assert version.CODENAME == "gauss-core"
    pep_ver = _pyproject_version()
    assert pep_ver == "1.3.6b0"
    js_ver = _semver_from_pep440(pep_ver)
    assert js_ver == "1.3.6-beta.0"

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
    assert cat["version"] == "1.3.6beta"
    assert cat["codename"] == "gauss-core"
    assert cat["kernel_mode"] == "blank_slate"
    assert len(cat["recipes"]) == 0
    assert len(cat["materials"]) == 53
    assert len(cat["features"]) >= 77
    assert len(assembly.MATE_TYPES) == 20


def test_install_and_handoff_guides_match_current():
    install_md = _read("INSTALL_ANTIGRAVITY.md")
    handoff_md = _read("HANDOFF_ATTA_1.3.5BETA.md")
    release_md = _read("docs/RELEASE-1.3.6beta.md")
    readme_md = _read("README.md")
    readme_zh = _read("README.zh-CN.md")
    llms_txt = _read("llms.txt")
    skill_md = _read("SKILL.md")
    for text in (install_md, release_md, readme_md, readme_zh, llms_txt, skill_md):
        assert "1.3.6beta" in text
        assert "gauss-core" in text
        assert "atta_module" in text
    assert "1.3.5beta" in handoff_md and "gauss-core" in handoff_md
    for text in (install_md, handoff_md, release_md):
        assert "atta_model" in text
        assert "atta_inspect" in text
        assert "atta_deliver" in text
