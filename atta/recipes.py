# -*- coding: utf-8 -*-
"""Blank-slate recipe registry interface (Atta 1.3.1beta).

All built-in parametric recipes and presets have been stripped from the core
kernel so Atta operates as a pure, unbiased geometry, perception, solving, and
assembly kernel.

External recipe packs or future seed hubs may register recipes dynamically via
:func:`register` or :func:`recipe` at runtime.  The core registry machinery
lives in :mod:`atta.registry` and is re-exported here for compatibility.
"""

from __future__ import annotations

from .registry import (
    GenusRule,
    ParamSpec,
    Recipe,
    Resolved,
    REGISTRY,
    all_recipes,
    evaluate_genus,
    get,
    recipe,
    register,
)

__all__ = [
    "GenusRule",
    "ParamSpec",
    "Recipe",
    "Resolved",
    "REGISTRY",
    "all_recipes",
    "evaluate_genus",
    "get",
    "recipe",
    "register",
    "unregister",
    "clear",
]


def unregister(recipe_id: str) -> bool:
    """Remove a registered recipe by id; return True if it existed."""
    return REGISTRY.pop(str(recipe_id), None) is not None


def clear() -> int:
    """Clear all registered recipes; return count removed."""
    n = len(REGISTRY)
    REGISTRY.clear()
    return n
