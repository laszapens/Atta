"""Numerical and topological regression checks for the assembly and sketch solvers."""

import math
import time

import numpy as np
import pytest
from scipy.sparse import isspmatrix_csr

from atta import assembly as asm, assembly_advanced as advanced, sketch2d as sk


def box(pid, *, fixed=False, at=(0, 0, 0), size=(8, 8, 8)):
    return {"id": pid, "fixed": fixed, "transform": {"translate_mm": list(at)},
            "graph": {"features": [{"id": "block", "op": "box", "args": {"size": list(size)}}]}}


def doc(parts, mates):
    return {"schema": "atta.spec/v3", "model": {"kind": "assembly", "parts": parts, "mates": mates}}


def chain(n, angle=None):
    parts = [box(str(i), fixed=i == 0) for i in range(n)]
    for part in parts:
        part["ports"] = [{"name": "end", "origin_mm": [16, 0, 0], "axis": [0, 0, 1]}]
    mates = [{"type": "hinge", "id": f"h{i}", "a": str(i-1), "port_a": "end", "b": str(i)}
             for i in range(1, n)]
    if angle is not None:
        for m in mates:
            m["angle_deg"] = angle
    return doc(parts, mates)


def test_open_chain_build():
    spec = chain(12)
    start = time.perf_counter()
    built = asm.build(spec)
    elapsed = time.perf_counter() - start
    report = built["assembly"]
    assert report["solver"]["nfev"] == 0
    assert report["solver"]["tree_edges"] == 11
    assert report["dof"]["dof"] == 11
    assert report["worst_residual_mm"] == 0.
    np.testing.assert_allclose(built["parts"]["11"].pose.t, [0.176, 0, 0], atol=1e-14)
    assert elapsed < .5, elapsed


def test_long_chain_dof_and_driven_closed_loop_with_tail():
    assert asm.build(chain(43))["assembly"]["dof"]["dof"] == 42
    spec = chain(6, 90.)
    spec["model"]["mates"].append({"type": "hinge", "a": "3", "port_a": "end",
                                   "b": "0", "angle_deg": 90})
    result = asm.build(spec)
    report = result["assembly"]
    assert report["solver"]["coupled_blocks"] == 1
    assert report["solver"]["tree_edges"] == 2
    assert report["worst_residual_mm"] < 1e-5
    assert report["dof"]["dof"] == 0
    for p in result["parts"].values():
        assert np.linalg.det(p.pose.R) == pytest.approx(1., abs=1e-12)


def _central(fun, x, h=1e-7):
    return np.column_stack([(fun(x + v) - fun(x - v)) / (2*h) for v in h*np.eye(len(x))])


@pytest.mark.parametrize("kind", asm.MATE_TYPES)
def test_all_mate_derivatives(kind):
    parts = []
    for i, name in enumerate("ab"):
        port = asm.Port("p", np.array([.007, .012, -.003]),
                        asm._unit([i, 2, 3]), asm._unit([.3, -.2, 1.]), .01 + .003*i)
        pose = asm.Pose(np.array([.021, .012, -.011])*i, asm.euler_xyz_matrix([18*i, 25, -23*i]))
        parts.append(asm.Part(name, None, {}, {"p": port}, pose, False, {}))
    mate = {"type": kind, "a": "a", "b": "b", "port_a": "p", "port_b": "p",
            "align": "opposite", "value_mm": 13, "weight": 1.7, "pitch_mm": 5.,
            "length_mm": 12., "center_distance_mm": 20., "cone_limit_deg": 4.,
            "travel_min_mm": 20., "angle_min_deg": 65.}
    if kind == "lock":
        mate["_initial_rel"] = (np.array([.003, .005, -.001]), asm.euler_xyz_matrix([5, -3, 13]))
    if kind == "angle":
        mate["angle_deg"] = 65.
    sys = asm._MateSystem(parts, [mate])
    t0, R0 = sys.t.copy(), sys.R.copy()
    dx = np.array([0., 0., 0., .15, -.02, .07, 0., 0., 0., -.04, .11, .03])

    def residual(v):
        sys.perturb(sys.free, t0, R0, v)
        return sys.evaluate(weighted=True, jacobian=False)[0]

    residual(dx)
    chart = [asm.right_jacobian(v[3:]) for v in dx.reshape(-1, 6)]
    _, J, _ = sys.evaluate(chart=chart, weighted=True)
    assert isspmatrix_csr(J)
    numeric = _central(residual, dx)
    assert np.linalg.norm(J.toarray() - numeric) / np.linalg.norm(numeric) < 1e-6


@pytest.mark.parametrize("joint,angle", [("screw", 810.), ("rack_pinion", 275.)])
def test_multiple_turns(joint, angle):
    a, b = box("a", fixed=True), box("b")
    a["ports"] = [{"name": "rack", "axis": [0, 0, 1], "x_axis": [1, 0, 0]}]
    b["ports"] = [{"name": "pin", "axis": [0, 1, 0] if joint == "rack_pinion" else [0, 0, 1],
                   "x_axis": [0, 0, 1] if joint == "rack_pinion" else [1, 0, 0]}]
    mate = {"type": joint, "id": "drive", "a": "a", "b": "b", "port_a": "rack", "port_b": "pin",
            "pitch_mm": 8., "pitch_radius_mm": 10., "angle_deg": angle}
    built = asm.build(doc([a, b], [mate]))
    assert built["assembly"]["worst_residual_mm"] == 0.
    t = built["placements"]["b"]["translate_mm"]
    if joint == "screw":
        assert t[2] == pytest.approx(18.)
    else:
        assert t[0] == pytest.approx(10 * math.radians(angle))
    # Travel alone identifies the same turn even after dropping the actuator.
    del mate["angle_deg"]
    assert np.linalg.norm(asm.mate_residuals([mate], built["parts"])[0]) < 1e-10


def test_all_sketch_derivatives_and_pin_elimination():
    entities = [{"type": "line", "id": "l", "p1": [1, 3], "p2": [5, 6]},
                {"type": "line", "id": "m", "p1": [7, 11], "p2": [6, 15]},
                {"type": "circle", "id": "c", "center": [12, 10], "radius": 3},
                {"type": "circle", "id": "d", "center": [10, 1], "radius": 7},
                {"type": "arc", "id": "arc", "center": [3, 6], "p1": "l.p1", "p2": [0, 2]}]
    constraints = [{"type": "fix", "entity": "m.p1", "x": 7},
                   {"type": "coincident", "a": "l.p1", "b": "m.p2"},
                   {"type": "distance", "a": "l.p2", "b": "m", "value": 3},
                   {"type": "distance", "a": "l.p1", "b": "m.p1", "value": 5},
                   {"type": "radius", "entity": "c", "value": 4},
                   {"type": "diameter", "entity": "d", "value": 8},
                   {"type": "angle", "a": "l", "value_deg": 20},
                   {"type": "tangent", "a": "l", "b": "arc"},
                   {"type": "tangent", "a": "l", "b": "c"},
                   {"type": "tangent", "a": "c", "b": "d", "mode": "internal"},
                   {"type": "tangent", "a": "c", "b": "d", "mode": "external"},
                   {"type": "equal", "a": "c", "b": "d"},
                   {"type": "concentric", "a": "c", "b": "d"},
                   {"type": "point_on_line", "point": "m.p2", "line": "l"},
                   {"type": "point_on_circle", "point": "m.p1", "circle": "c"},
                   {"type": "midpoint", "point": "m.p2", "line": "l"},
                   {"type": "symmetric", "a": "c", "b": "d", "axis": "m"}]
    constraints += [{"type": k, "entity": "l", "value": 2, "signed": False}
                    for k in ("horizontal", "vertical", "length", "distance_x", "distance_y")]
    constraints += [{"type": k, "a": "l", "b": "m", "value_deg": 25}
                    for k in ("parallel", "perpendicular", "angle", "collinear", "equal")]
    assert {c["type"] for c in constraints} == set(sk.CONSTRAINT_TYPES)
    sys = sk._SketchSystem({"entities": entities, "constraints": constraints})
    vals = sys._get_vals_array()
    r, full = sys.equations.evaluate(vals, full=True)
    assert isspmatrix_csr(full)
    numeric = _central(lambda v: sys.equations.evaluate(v)[0], vals, h=1e-6)
    for actual, expected in zip(full.toarray(), numeric):
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=5e-9)
    assert sys.equations.evaluate(vals)[1].shape == (len(r), len(vals) - 1)


def test_signed_tangent_on_centre_and_minimum_displacement():
    result = sk.solve_sketch({"entities": [
        {"id": "c", "type": "circle", "center": [0., 0.], "radius": 5., "fixed_radius": True},
        {"id": "l", "type": "line", "p1": [-10., 0.], "p2": [10., 0.]}],
        "constraints": [{"type": "fix", "entity": "c.center"},
                        {"type": "horizontal", "entity": "l"},
                        {"type": "tangent", "a": "l", "b": "c"}]})
    assert result["ok"] and result["dof"]["n_free_vars"] == 4
    assert result["lines"]["l"]["p1"] == [-10., -5.]
    assert result["lines"]["l"]["p2"] == [10., -5.]
    conflict = sk.solve_sketch({"entities": [{"id": "a", "type": "point"}],
                                "constraints": [{"type": "fix", "id": "x1", "entity": "a", "x": 1},
                                                {"type": "fix", "id": "x2", "entity": "a", "x": 2}]})
    assert not conflict["ok"]
    assert {c["constraint_id"] for c in conflict["conflict_analysis"]} == {"x1", "x2"}


def _lines(edges):
    return [{"id": f"e{i}", "type": "line", "p1": a, "p2": b} for i, (a, b) in enumerate(edges)]


def test_snap_grid_boundary_faces_and_open_tail():
    edges = [((2, 2), (2, 4)), ((.0004999, 0), (2, 0)), ((2, 0), (2, 2)),
             ((2, 2), (0, 2)), ((0, 2), (.0005001, 0)), ((2, 0), (4, 0)),
             ((4, 0), (4, 2)), ((4, 2), (2, 2)), ((4, 2), (5, 2)),
             ((5, 2), (5, 3)), ((5, 3), (4, 2))]
    report = sk.solve_sketch({"entities": _lines(edges)})
    assert report["open_entities"] == ["e0"]
    assert report["n_outer_loops"] == 3 and report["n_holes"] == 0
    assert report["net_area_mm2"] == pytest.approx(8.4995)
    for loop in report["outer_loops_xy"]:
        assert sk._signed_area(np.array(loop)) > 0.


def test_chain_and_arc_windings_follow_sampled_points():
    entities = []
    for r in (12., 6., 3.):
        entities += [{"id": f"arc{r}", "type": "arc", "center": [0, 0],
                      "p1": [-r, 0], "p2": [r, 0], "cw": True, "tag": f"curve{r}"},
                     {"id": f"arcB{r}", "type": "arc", "center": [0, 0],
                      "p1": [r, 0], "p2": [-r, 0], "cw": True}]
    result = sk.solve_sketch({"entities": entities})
    assert (result["n_outer_loops"], result["n_holes"]) == (2, 1)
    for hole, loops, paths in [(False, result["outer_loops_xy"], result["outer_segments"]),
                               (True, result["holes_xy"], result["hole_segments"])]:
        for pts, path in zip(loops, paths):
            assert bool(sk._signed_area(np.array(pts)) < 0) == hole
            assert path[0]["at"] == pts[0] == path[-1]["end"]
            cursor = pts[0]
            for seg in path[1:]:
                assert seg["start"] == cursor
                assert seg["cw"] is hole
                assert seg["to"] == seg["end"]
                cursor = seg["end"]


def test_projected_repair_respects_slider_lock_and_interference_opt_out():
    # The shortest separation (X) is blocked. Only Z travel is possible.
    parts = [box("a", fixed=True, size=(2, 5, 10)), box("b", size=(2, 5, 10))]
    mates = [{"type": "slider", "id": "slide", "a": "a", "b": "b"}]
    built = asm.build(doc(parts, mates))
    repair = advanced.resolve_collisions(built, target_clearance_mm=.5)
    assert repair["ok"] and repair["repaired"]
    assert repair["final_collision_mm3"] == 0.
    assert np.linalg.norm(asm.mate_residuals(mates, repair["parts"])[0]) < 1e-12
    assert abs(repair["adjustments_mm"]["b"][2]) == pytest.approx(10.5)
    np.testing.assert_array_equal(built["parts"]["b"].pose.t, np.zeros(3))
    mates[0]["type"] = "lock"
    blocked = advanced.resolve_collisions(asm.build(doc(parts, mates)))
    assert not blocked["ok"] and blocked["adjustments_mm"] == {}
    mates[0]["allow_interference"] = True
    allowed = advanced.resolve_collisions(asm.build(doc(parts, mates)))
    assert allowed["ok"] and not allowed["repaired"]


def test_mate_tolerances_one_build_and_warm_monte_carlo(monkeypatch):
    parts = [box("a", fixed=True), box("b"), box("c")]
    mates = [{"id": "ab", "type": "slider", "a": "a", "b": "b", "offset_mm": 12},
             {"id": "bc", "type": "slider", "a": "b", "b": "c", "offset_mm": 20}]
    tolerances = [{"mate_id": "ab", "tol_mm": .3}, {"mate_id": "bc", "tol_mm": .4}]
    calls = []
    build = asm.build

    def counted(*args, **kw):
        calls.append(1)
        return build(*args, **kw)

    monkeypatch.setattr(asm, "build", counted)
    start = time.perf_counter()
    report = advanced.tolerance_stack(doc(parts, mates), tolerances,
                                      {"kind": "port_distance", "a": "a", "b": "c", "axis": "z"},
                                      monte_carlo=128)
    assert time.perf_counter() - start < 1.
    assert len(calls) == 1
    assert report["nominal_mm"] == 32.
    assert report["worst_case"]["half_band_mm"] == pytest.approx(.7)
    assert report["rss_3sigma"]["half_band_mm"] == pytest.approx(.5)
    expected = np.random.default_rng(42).normal(size=(128, 2)) @ np.array([.1, .4/3])
    assert report["monte_carlo"]["std_mm"] == pytest.approx(expected.std(), abs=1e-5)


def test_thin_contact_and_cached_motion(monkeypatch):
    parts = [box("a", fixed=True, size=(15, 20, .1)), box("b", at=(0, 0, 17), size=(8, 8, .1))]
    built = asm.build(doc(parts, []))
    fixed, moving = built["part_meshes"].values()
    solids = []
    native = advanced._solid

    def counted(mesh):
        solids.append(mesh)
        return native(mesh)

    monkeypatch.setattr(advanced, "_solid", counted)
    start = time.perf_counter()
    result = advanced.seat_contact(fixed, moving, target_gap_mm=.25, tol_mm=.001)
    assert time.perf_counter() - start < .5
    assert result["ok"] and result["complete"]
    assert len(solids) == 2
    assert result["shift_mm"] == pytest.approx(16.65, abs=.001)
    assert result["final_gap_mm"] == pytest.approx(.25, abs=.001)
    assert not advanced.seat_contact(fixed, moving, max_travel_mm=10.)["ok"]
    solids.clear()
    mates = [{"type": "slider", "id": "drive", "a": "a", "b": "b", "offset_mm": 15.}]
    sweep = advanced.sweep_motion(doc(parts, mates), {"mate_id": "drive", "field": "offset_mm",
                                                      "values": [3., 2., .05, 0., -2.]})
    assert sweep["complete"] and sweep["has_dynamic_collision"]
    assert len(solids) == 2
    assert [r["step"] for r in sweep["collision_frames"]] == [2, 3]
    assert sweep["frames"][0]["min_clearance_mm"] == pytest.approx(2.9)
    assert max(f["nfev"] for f in sweep["frames"]) <= 2


def test_uncertified_native_intersection_cannot_pass(monkeypatch):
    def fail(*_):
        raise RuntimeError("controlled backend failure")

    monkeypatch.setattr(advanced, "_volume", fail)
    parts = [box("a", fixed=True), box("b", at=(0, 0, 12))]
    spec = doc(parts, [{"id": "m", "type": "slider", "a": "a", "b": "b", "offset_mm": 12}])
    sweep = advanced.sweep_motion(spec, {"mate_id": "m", "field": "offset_mm", "values": [1.]})
    assert not sweep["complete"] and not sweep["ok"]
    result = advanced.seat_contact(*asm.build(spec)["part_meshes"].values())
    assert not result["complete"] and not result["ok"]


@pytest.mark.parametrize("kind,axis", [("screw", "z"), ("rack_pinion", "x")])
def test_travel_driven_continuation_across_branch_cut(kind, axis):
    a, b = box("a", fixed=True), box("b")
    for part in (a, b):
        part["ports"] = [{"name": "p", "axis": [0, 0, 1], "x_axis": [1, 0, 0]}]
    ports = {"a": "a", "b": "b", "port_a": "p", "port_b": "p"}
    lead = 8. / math.tau if kind == "screw" else 10.
    travel = np.deg2rad([150., 179., 181., 330., 405., 545., 810.]) * lead
    mates = [dict(ports, id="pair", type=kind, pitch_mm=8., pitch_radius_mm=10.),
             dict(ports, id="travel", type="distance", axis=axis, value_mm=float(travel[0]))]
    sweep = asm.sweep_motion(doc([a, b], mates), {"mate_id": "travel", "field": "value_mm",
                                                  "values": travel.tolist()},
                             check_collision=False, check_clearance=False)
    assert sweep["ok"] and sweep["max_residual_mm"] < 1e-6
    for frame, delta in zip(sweep["frames"], travel):
        theta = math.radians(frame["poses"]["b"]["rotate_deg"][2])
        expected = (1 if axis == "z" else -1) * delta / lead
        assert abs(math.remainder(theta - expected, math.tau)) < 1e-6


def test_two_fixed_anchors_form_one_coupled_block_and_reversed_fk():
    parts = [box("a", fixed=True), box("b"), box("c", fixed=True, at=(0, 0, 30)), box("d")]
    mates = [{"id": "ab", "type": "slider", "a": "a", "b": "b", "offset_mm": 15.},
             {"id": "bc", "type": "slider", "a": "b", "b": "c", "offset_mm": 15.},
             {"id": "db", "type": "hinge", "a": "d", "b": "b", "offset_mm": -30.,
              "align": "opposite", "angle_deg": 180.}]
    built = asm.build(doc(parts, mates))
    assert built["assembly"]["solver"]["coupled_blocks"] == 1
    assert built["assembly"]["solver"]["tree_edges"] == 1
    assert built["assembly"]["worst_residual_mm"] < 1e-6
    assert built["placements"]["d"]["translate_mm"][2] == pytest.approx(-15.)
    assert built["assembly"]["dof"]["dof"] == 0


def test_angular_ift_and_half_turn():
    a, b = box("a", fixed=True), box("b")
    b["ports"] = [{"name": "tip", "origin_mm": [25, 0, 0], "axis": [0, 0, 1]}]
    drive = dict(id="h", type="hinge", a="a", b="b", angle_deg=90., offset_mm=20.)
    spec = doc([a, b], [drive])
    stack = asm.tolerance_stack(spec, [{"mate_id": "h", "field": "angle_deg", "tol": 1.}],
                                {"a": "a", "b": "b", "port_b": "tip", "axis": "x"})
    assert stack["contributors"][0]["sensitivity"] == pytest.approx(-25.*math.pi/180, abs=1e-6)
    drive.update(angle_deg=180.)
    parts = asm.build(spec, solve=False)["parts"]
    sys = asm._MateSystem(parts.values(), [drive])
    t, R = sys.t[sys.free], sys.R[sys.free]
    J = sys.evaluate()[1]

    def residual(dx):
        sys.perturb(sys.free, t, R, dx)
        return sys.evaluate(jacobian=False)[0]

    np.testing.assert_allclose(J.toarray(), _central(residual, np.zeros(6)), atol=1e-8)


def test_rotating_repair_persists_and_rebuilds(tmp_path, monkeypatch):
    from atta import state
    from atta.modules.assembly import assembly

    monkeypatch.setenv("ATTA_HOME", str(tmp_path))
    a, b = box("anchor", fixed=True, size=(1, 1, 1)), box("lever", size=(40, 5, 5))
    b["ports"] = [{"name": "pivot", "origin_mm": [-20, 0, 0], "axis": [0, 0, 1]}]
    spec = doc([a, b, box("obstacle", fixed=True, at=(30, 0, 0))],
               [dict(type="hinge", id="joint", a="anchor", b="lever",
                     port_b="pivot", allow_interference=True)])
    repaired = assembly("resolve_collisions", spec=spec, commit=True)
    assert repaired["ok"] and repaired["rotations_deg"]["lever"]
    rebuilt = asm.build(state.get(repaired["committed_model_id"])["spec"])
    assert rebuilt["assembly"]["worst_residual_mm"] == 0.
    assert not rebuilt["assembly"]["collision"]["has_collision"]
    assert rebuilt["placements"]["lever"]["rotate_deg"] == repaired["rotations_deg"]["lever"]


def test_sketch_mus_beyond_32_and_fail_closed():
    from atta.errors import AttaError

    sketch = {"entities": [{"type": "point", "id": "p"}],
              "constraints": [{"type": "fix", "entity": "p", "x": 1., "id": "one"},
                              {"type": "fix", "entity": "p", "x": 2., "id": "two"}]
                             + [{"type": "fix", "entity": "p", "y": 0.} for _ in range(35)]}
    report = sk.solve_sketch(sketch)
    assert {row["constraint_id"] for row in report["conflict_analysis"]
            if row["in_minimal_conflict"]} == {"one", "two"}
    for raw, code in [(sketch, "sketch_conflict"),
                      ({"entities": _lines([((1, 2), (3, 4))])}, "sketch_open"),
                      ({"entities": [{"type": "circle", "radius": 5}]}, "sketch_under_constrained")]:
        with pytest.raises(AttaError) as exc:
            sk.eval_sketch_profile(raw, allow_under_constrained=code != "sketch_under_constrained")
        assert exc.value.code == code


def test_unsigned_zero_and_internal_tangency_with_equal_seed_radii():
    result = sk.solve_sketch({
        "entities": [{"id": "small", "type": "circle", "radius": 5., "center": [0., 0.]},
                     {"id": "large", "type": "circle", "radius": 5., "center": [3., 0.]},
                     {"id": "line", "type": "line", "p1": [0, 0], "p2": [0, 0]}],
        "constraints": [{"type": "tangent", "mode": "internal", "a": "small", "b": "large"},
                        {"type": "radius", "entity": "small", "value": 2.},
                        {"type": "diameter", "entity": "large", "value": 10.},
                        {"type": "distance_x", "entity": "line", "signed": False, "value": 4.},
                        {"type": "distance_y", "entity": "line", "signed": False, "value": 3.}]})
    assert result["ok"]
    assert result["lines"]["line"]["length_mm"] == pytest.approx(5.)
    assert result["circles"]["small"]["radius_mm"] == 2.
    assert result["circles"]["large"]["radius_mm"] == 5.


def test_collapsed_travel_limit_counts_as_equality_and_keeps_fixed_anchor():
    spec = doc([box("first", at=(0, 0, 20)), box("anchor", fixed=True)],
               [{"type": "slider", "a": "anchor", "b": "first",
                 "travel_min_mm": 12., "travel_max_mm": 12.}])
    built = asm.build(spec)
    assert built["assembly"]["dof"]["dof"] == 0
    assert built["placements"]["first"]["translate_mm"] == [0., 0., 12.]
    assert built["placements"]["anchor"]["translate_mm"] == [0., 0., 0.]


def test_lazy_imports_in_clean_process():
    import subprocess
    import sys

    subprocess.run([sys.executable, "-c", """
import sys, atta, atta.agent.tools, atta.agent.mcp
forbidden = {'atta.assembly', 'atta.assembly_advanced', 'atta.sketch2d', 'scipy',
             'trimesh', 'manifold3d', 'build123d', 'atta.engine'}
assert not forbidden.intersection(sys.modules), forbidden.intersection(sys.modules)
"""], check=True)
