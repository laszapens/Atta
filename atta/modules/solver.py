# -*- coding: utf-8 -*-
"""Lazy Lego module: ``solver`` (LHS, RBF surrogate, SLSQP/COBYLA, NSGA-II Pareto)."""

from __future__ import annotations

from typing import Any

from atta.core.kernel import jsonable
from atta.errors import AttaError

__all__ = ["dispatch"]


def dispatch(op: str | None, args: dict[str, Any]) -> dict[str, Any]:
    from atta import engine

    action = str(op or args.get("op") or "").strip().lower()
    solve_flag = bool(args.get("solve", False))
    pareto_flag = bool(args.get("pareto", False))
    strategy = str(args.get("strategy") or "lhs")

    if action == "solve":
        solve_flag = True
        if "strategy" not in args:
            strategy = "auto"
    elif action == "pareto":
        pareto_flag = True
        solve_flag = True
        if "strategy" not in args:
            strategy = "nsga2"
    elif action == "sample":
        solve_flag = False
    elif action and action not in ("variant", ""):
        raise AttaError(
            "bad_arguments",
            f"unknown solver op {action!r}",
            path="op",
            fix="use solve | sample | pareto",
        )

    count = int(args.get("count", 6))
    if count < 1:
        raise AttaError("bad_arguments", "count must be >= 1", path="count")

    return jsonable(
        engine.variant(
            recipe=args.get("recipe"),
            base=args.get("base") or args.get("model_id"),
            count=count,
            ranges=args.get("ranges"),
            strategy=strategy,
            seed=int(args.get("seed", 42)),
            objective=args.get("objective"),
            constraints=args.get("constraints"),
            quality=str(args.get("quality") or "draft"),
            targets=args.get("targets"),
            max_evaluations=int(args["max_evaluations"]) if args.get("max_evaluations") is not None else None,
            tolerance=float(args["tolerance"]) if args.get("tolerance") is not None else 1e-6,
            initial=args.get("initial"),
            pareto=pareto_flag,
            free=args.get("free"),
            fixed=args.get("fixed"),
            solve=solve_flag,
            spec=args.get("spec"),
            algebraic_constraints=args.get("algebraic_constraints"),
        )
    )
