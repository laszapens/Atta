# -*- coding: utf-8 -*-
"""Lazy Lego modules for Atta v1.3.5 ("gauss-core").

Modules are never imported eagerly at startup.  Each module exposes
``dispatch(op: str | None, args: dict) -> dict`` and imports its underlying
geometry/solver/plugin libraries strictly inside function bodies.
"""

from __future__ import annotations

__all__ = [
    "assembly",
    "solver",
    "sculpt",
    "perception",
    "seeds",
    "design",
    "blender_studio",
]
