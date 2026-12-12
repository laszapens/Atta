# -*- coding: utf-8 -*-
"""Atta v1.3.6 ("gauss-core") pure modular kernel package.

Submodules load lazily on demand to preserve <50ms cold-start and zero hidden
imports of optional backends (Blender, build123d, ezdxf, or heavy Lego modules).
"""

from __future__ import annotations

import importlib

__all__ = [
    "bevel_policy",
    "export",
    "kernel",
    "preview",
    "registry",
]


def __getattr__(name: str):
    if name in __all__:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
