# -*- coding: utf-8 -*-
"""Atta — Modular, zero-Blender LLM-native parametric CAD & SDF kernel.

Design commitments
------------------
* **Facts before pixels.** Geometry is measured, not guessed from renders.
* **One spec, one receipt.** Every model is rebuildable from its spec; every
  verdict carries a receipt.
* **Four core tools, progressive Lego modules.** Minimal cold-start MCP surface;
  heavy capabilities and skills load strictly on demand.
* **Zero hidden eager imports.** Importing ``atta`` never preloads extended
  shape families, assembly, solver, sculpt, seeds, B-Rep, or Blender.
"""

from __future__ import annotations

import importlib

from .version import CODENAME, VERSION

__version__ = VERSION
__all__ = ["__version__", "VERSION", "CODENAME"]

_LAZY_SUBMODULES = frozenset({
    "core",
    "features",
    "mesh",
    "spec",
    "state",
})


def __getattr__(name: str):
    if name in _LAZY_SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    if name == "kernel":
        return importlib.import_module(f"{__name__}.core.kernel")
    if name == "registry":
        return importlib.import_module(f"{__name__}.core.registry")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
