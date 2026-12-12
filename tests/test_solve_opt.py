"""Regression tests for the inverse solver and its numerical search methods."""

from __future__ import annotations

import ast
import subprocess
import sys
from collections import Counter

import numpy as np
import pytest

from atta import solve as S


def _problem(evaluate, *, targets=None, objectives=None, budget=60):
    return S._Problem(evaluate, S._normalize_variables({"x": [0, 1]}),
                      S.normalize_targets(targets), S._objective_rows(objectives),
                      max_evaluations=budget, seed=42)


def test_solver_imports_stay_lazy():
    subprocess.run([sys.executable, "-c", """
import sys
import atta, atta.agent.tools, atta.agent.mcp
assert "atta.solve" not in sys.modules
assert "scipy" not in sys.modules
import atta.solve
assert "scipy" not in sys.modules
"""], check=True)


def test_pareto_front_dominates_the_discarded_rows():
    objectives = S._objective_rows({"volume": "min", "strength": "max"})
    rows = [{"ok": True, "feasible": True, "metrics": {"volume_mm3": v, "strength": s}}
            for v, s in [(100, 1), (10, 2), (12, 4), (15, 3), (10, 2), (14, None)]]
    rows.append({"ok": True, "feasible": False, "metrics": {"volume": 1, "strength": 9}})
    assert S._pareto_front(rows, objectives) == [rows[1], rows[2]]
    assert S._pareto_front(rows, objectives[:1]) == [rows[1]]
    assert S._pareto_front(rows, objectives[1:]) == [rows[2]]


def test_nsga2_only_flattens_once_per_real_evaluation(monkeypatch):
    original = S.flatten_metrics
    calls = []

    def flatten(metrics):
        calls.append(metrics)
        return original(metrics)

    monkeypatch.setattr(S, "flatten_metrics", flatten)
    prob = _problem(lambda p: {"metrics": {"bbox_mm": {"size": [1, 2, p["x"]]},
                                           "volume": p["x"] ** 2}},
                    targets={"height": {"min": 0.2}},
                    objectives={"volume": "min", "height": "max"})
    pop = S._nsga2_pareto(prob, pop_size=10, generations=4)
    assert len(pop) == 10 and all(r["feasible"] for r in pop)
    assert S._pareto_front(prob.rows, prob.objectives)
    assert S.metric_value(pop[0]["metrics"], "missing") is None
    assert len(calls) == prob.n_eval


@pytest.mark.parametrize("direction,offset,start,expected", [
    ("min", 100.0, 0.8, 0.0), ("max", 100.0, 0.0, 1.0),
    ("min", -100.0, 0.8, 0.0), ("max", -100.0, 0.2, 1.0),
])
def test_local_polish_optimizes_large_quantized_objectives(direction, offset, start, expected):
    prob = _problem(lambda p: {"metrics": {"value": offset + 5 * round(p["x"], 3)}},
                    objectives={"value": direction})
    row = S._local_polish(prob, {"x": start}, max_nfev=40)
    assert row["params"]["x"] == pytest.approx(expected, abs=0.002)


def test_cobyla_zero_window_and_equality_tolerance(monkeypatch):
    from scipy import optimize

    prob = _problem(lambda p: {"metrics": {"zero": 0.0, "position": p["x"]}},
                    targets={"zero": [0, 0], "position": {"eq": 0.6, "tol": 0.03}})
    minimize = optimize.minimize
    observed = []

    def inspect(fun, x0, **kwargs):
        cons = kwargs["constraints"]
        observed.extend(c["type"] for c in cons)
        for x in (0.0, 0.59, 0.65):
            u = np.array([x])
            observed.append(np.atleast_1d(cons[0]["fun"](u)).tolist())
            observed.append(cons[1]["fun"](u))
        return minimize(fun, x0, **kwargs)

    monkeypatch.setattr(optimize, "minimize", inspect)
    result = S._cobyla_polish(prob, {"x": 0.1})
    assert observed[:2] == ["ineq", "ineq"]
    assert observed[2::2] == [[0.0, 0.0]] * 3
    assert observed[3::2] == pytest.approx([-0.57, 0.02, -0.02])
    assert result["params"]["x"] == pytest.approx(0.6, abs=0.03)


@pytest.mark.parametrize("cobyla", [True, False])
def test_missing_metric_never_passes_a_zero_constraint(cobyla):
    prob = _problem(lambda p: {"metrics": {"other": 0}},
                    targets={"unknown": 0, "absent": [0, 1]})
    constraints = S._polish_constraints(prob, cobyla=cobyla)
    assert all(np.all(np.asarray(c["fun"]([0.5])) < 0) for c in constraints)


def test_slsqp_linear_objective_stays_linear_across_active_constraint(monkeypatch):
    from scipy import optimize

    prob = _problem(lambda p: {"metrics": {"x": p["x"], "cost": 2 + 3 * p["x"]}},
                    targets={"x": [0.5, 0.9]}, objectives="cost")
    minimize = optimize.minimize
    samples = []

    def inspect(fun, x0, **kwargs):
        samples.extend(fun(np.array([x])) for x in (0.4, 0.5, 0.6))
        return minimize(fun, x0, **kwargs)

    monkeypatch.setattr(optimize, "minimize", inspect)
    row = S._slsqp_polish(prob, {"x": 0.8})
    assert len(samples) == 3 and samples[0] < samples[1] < samples[2]
    assert samples[0] + samples[2] == pytest.approx(2 * samples[1])
    assert row["params"]["x"] == pytest.approx(0.5)


def test_expressions_recheck_integer_solution_and_diagnostics():
    result = S.solve_expressions(["2 * n == 5"], {"n": [0, 5, "int"]})
    assert result["ok"] is result["feasible"] is False
    n = result["params"]["n"]
    row, = result["constraints"]
    assert isinstance(n, int) and row["lhs"] == 2 * n
    assert row["slack"] == 2 * n - 5 and not row["ok"]
    assert result["violation"] == row["violation"] > 0


def test_integer_counts_and_strict_inequalities_survive_normalization():
    result = S.solve_expressions(["n == 1000000.5"], {"n": [1000000, 1000001, "int"]})
    assert not result["ok"] and result["violation"] > 0
    mixed = S.solve_expressions(["n + y == 1000000.5", "y == 0"],
                                {"n": [1000000, 1000001, "int"], "y": [0, 1]})
    assert not mixed["ok"] and not mixed["constraints"][0]["ok"]
    result = S.solve_expressions(["n < 2"], {"n": [2, 5, "int"]})
    assert not result["ok"] and not result["constraints"][0]["ok"]


def test_expressions_parse_once_and_scale_large_constraint(monkeypatch):
    parse = ast.parse
    calls = Counter()

    def track(source, *args, **kwargs):
        if kwargs.get("mode") == "eval":
            calls[source] += 1
        return parse(source, *args, **kwargs)

    monkeypatch.setattr(ast, "parse", track)
    result = S.solve_expressions(["1e9 * x >= 3e9"], {"x": [0, 10]}, objective="x**2")
    assert result["feasible"] and result["params"]["x"] == pytest.approx(3)
    assert [calls[e] for e in ("1e9 * x", "3e9", "x**2")] == [1, 1, 1]


def test_expression_domain_error_at_another_start_preserves_solution():
    out = S.solve_expressions(["sqrt(x) == 0.5"], {"x": [-1, 1]}, objective="x")
    assert out["ok"] and out["params"]["x"] == pytest.approx(0.25)


def test_tps_and_constrained_ei_analytical_gradients():
    x = np.random.default_rng(0).random((16, 3))
    y = np.column_stack((x[:, 0] ** 2 + x[:, 1], x[:, 2] * x[:, 1], x[:, 1] ** 2))
    model = S._ThinPlateSpline(x, y * [1e7, 0.01, 1.0])
    u = np.array([0.12, 0.77, 0.69])
    value, jac = model.predict(u)
    assert value == pytest.approx(S._ThinPlateSpline(x, y).predict(u)[0])
    assert np.isfinite(model.predict(x[0])[1]).all()
    limits = [(0, -2.0, 0.1), (1, 0, np.inf), (2, -np.inf, 1)]
    acquire = S._surrogate_acquisition(model, limits, np.array([1.0, 0.0, 0.0]), -0.1)

    def central(fn):
        h = 1e-6
        return np.array([(fn(u + du)[0] - fn(u - du)[0]) / (2 * h)
                         for du in np.eye(len(u)) * h]).T

    np.testing.assert_allclose(jac, central(model.predict), rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(acquire(u)[1], central(acquire), rtol=1e-5, atol=1e-7)


def test_surrogate_extreme_probability_tails_and_constant_measurements():
    x = np.linspace(0, 1, 6)[:, None]
    model = S._ThinPlateSpline(x, np.full((6, 1), 0.1))
    np.testing.assert_array_equal(model.z, 0)
    acquire = S._surrogate_acquisition(model, [(0, 1e9, np.inf)], np.ones(1), -100)
    loss, grad = acquire(np.array([0.01]))
    assert np.isfinite(loss) and np.isfinite(grad).all()
    assert grad[0] < 0


@pytest.mark.parametrize("strategy", ["surrogate", "nsga2"])
def test_seed_and_evaluation_budget_include_diagnostics(strategy):
    def run():
        calls = []

        def evaluate(p):
            calls.append(p["x"])
            return {"metrics": {"thickness": p["x"], "cost": 1e7 * (p["x"] - 0.6) ** 2}}

        result = S.solve(evaluate, {"x": [0, 1]}, targets={"thickness": {"min": 0.3}},
                         objectives={"cost": "min", "thickness": "max"},
                         strategy=strategy, seed=23, count=6, max_evaluations=28)
        assert result["feasible"] and result["sensitivity"]
        assert len(calls) == result["diagnostics"]["evaluations"] <= 28
        assert all(0 <= x <= 1 for x in calls)
        return calls, result["best"], result["pareto"]

    assert run() == run()


@pytest.mark.parametrize("budget", [0, 1, 7, 30])
def test_infeasible_probes_never_escape_bounds_or_budget(budget):
    calls = []

    def evaluate(p):
        calls.append(p["x"])
        return {"metrics": {"length": p["x"]}}

    out = S.solve(evaluate, {"x": [0, 1]}, targets={"length": 2}, strategy="compass",
                  count=4, max_evaluations=budget)
    assert not out["feasible"]
    assert out["diagnostics"]["evaluations"] == len(calls) <= budget
    assert all(0 <= x <= 1 for x in calls)
    if budget >= 7:
        move = out["recommendations"][0]["moves"][0]
        assert move["direction"] == "increase" and "side_effects" in move


def test_a_feasible_diagnostic_probe_beats_the_sampled_incumbent():
    target = _problem(lambda p: p).lhs(2)[0]["x"] + 0.001
    result = S.solve(lambda p: {"metrics": p}, {"x": [0, 1]}, targets={"x": target},
                     strategy="lhs", count=2, max_evaluations=4, seed=42)
    assert result["feasible"] and result["solution"]["params"]["x"] == target
    assert result["diagnostics"]["evaluations"] == 4


def test_failures_count_real_attempts_only():
    def evaluate(p):
        if p["x"] == 0:
            raise ValueError("build failed")
        return {"ok": False}

    prob = _problem(evaluate, objectives="score", budget=2)
    for x in (0, 0, 1, 0.5):
        prob.run({"x": x})
    assert prob.n_fail == prob.n_eval == 2
    assert prob.n_cache == 1


def test_auto_shares_budget_between_distinct_basins(monkeypatch):
    starts = []
    compass = S._Problem.compass

    def record(self, start, **kwargs):
        starts.append((start["x"], self.n_eval))
        return compass(self, start, **kwargs)

    monkeypatch.setattr(S._Problem, "compass", record)
    S.solve(lambda p: {"metrics": {"cost": (p["x"] - 0.5) ** 2}},
            {"x": [0, 1]}, objective="cost", strategy="auto",
            count=8, max_evaluations=30, sensitivity=False)
    assert len(starts) == 2 and abs(starts[0][0] - starts[1][0]) >= 0.1
    assert starts[0][1] < starts[1][1] < 18
