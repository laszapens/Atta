"""Numerical and topology regressions for WP7."""

import math

import numpy as np
import pytest

from atta import assembly, assembly_advanced, canvas2d, curves, design, primitives, sketch2d, sweepkit
from atta.core import preview
from atta.errors import AttaError
from atta.mesh import Mesh


def _reflected_normal(chord, t0, t1, normal):
    def reflection(v):
        return np.eye(3) - 2 * np.outer(v, v) / (v @ v)

    first = reflection(chord)
    return reflection(t1 - first @ t0) @ first @ normal


@pytest.mark.parametrize("closed", [False, True])
def test_wang_transport_and_arc_weighted_seam(closed):
    u = np.linspace(0., 1., 53, endpoint=False)
    angle = 2 * math.pi * u**1.25
    r = 1 + .22 * np.cos(3 * angle)
    path = np.column_stack((r * np.cos(angle), r * np.sin(angle), .24 * np.sin(3 * angle)))
    frames = curves.parallel_frames(path, closed=closed)
    np.testing.assert_allclose(frames, sweepkit.sweep_frames(path, closed=closed), atol=1e-14)
    t, n, b = frames
    basis = np.stack(frames, axis=1)
    np.testing.assert_allclose(basis @ basis.transpose(0, 2, 1),
                               np.broadcast_to(np.eye(3), basis.shape), atol=2e-14)
    np.testing.assert_allclose(np.cross(t, n), b, atol=1e-14)
    if closed:
        loop = curves.parallel_frames(np.vstack((path, path[0])), closed=True)
        for full, unique in zip(loop, frames):
            np.testing.assert_array_equal(full[0], full[-1])
            np.testing.assert_array_equal(full[:-1], unique)

    # Test every chord including the seam. Copying only the initial normal
    # to the endpoint would leave one large discontinuity on this loop.
    twist_rates = []
    for i in range(len(path) if closed else len(path) - 1):
        j = (i + 1) % len(path)
        chord = path[j] - path[i]
        transported = _reflected_normal(chord, t[i], t[j], n[i])
        angle = math.atan2(np.cross(transported, n[j]) @ t[j], transported @ n[j])
        twist_rates.append(angle / np.linalg.norm(chord))
    if closed:
        assert abs(twist_rates[0]) > .01
    np.testing.assert_allclose(twist_rates, twist_rates[0] if closed else 0., atol=2e-12)


def test_spline_and_rational_arclength():
    # The interpolating quadratic is y=x^2, with an analytic length integral.
    x, y = curves.resample_arclength([[0, 0], [1, 1], [2, 4]], 17, kind="spline").T
    length = .5 * x * np.sqrt(1 + 4*x*x) + .25 * np.arcsinh(2*x)
    np.testing.assert_allclose(length, np.linspace(0., length[-1], 17), atol=1e-12)
    np.testing.assert_allclose(y, x*x, atol=1e-13)

    quarter = dict(kind="nurbs", degree=2, weights=[1., math.sqrt(.5), 1.],
                   knots=[3., 3., 3., 7., 7., 7.])
    control = [[1., 0., 0.], [1., 1., 0.], [0., 1., 0.]]
    arc = curves.resample_arclength(control, 17, **quarter)
    theta = np.linspace(0., math.pi / 2, 17)
    np.testing.assert_allclose(arc[:, :2], np.column_stack((np.cos(theta), np.sin(theta))),
                               atol=2e-13)
    path = dict(quarter, control_points=control, samples=17)
    assert sweepkit.pipe(path, .03).is_watertight


def test_periodic_nurbs_keeps_all_knot_spans_and_omits_duplicate_endpoint():
    circle = dict(control_points=[[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0],
                                  [-1, -1], [0, -1], [1, -1], [1, 0]],
                  degree=2, weights=[1., math.sqrt(.5)] * 4 + [1.],
                  knots=[0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4])
    theta = np.arange(32) * math.tau / 32
    actual = curves.resample_arclength(circle, 32, closed=True)
    np.testing.assert_allclose(actual, np.column_stack((np.cos(theta), np.sin(theta))), atol=2e-13)


@pytest.mark.parametrize("inner", [None, .025])
def test_miters_keep_section_and_reject_overlapping_joints(inner):
    path = [[0, 0, 0], [1, 0, 0], [1, 2, 0]]
    solid = sweepkit.pipe(path, .05, inner_radius=inner, segments=16)
    assert solid.is_watertight
    area = 8 * math.sin(math.pi / 8) * (.05**2 - (inner or 0.)**2)
    assert solid.volume() == pytest.approx(3 * area, rel=1e-12)
    with pytest.raises(AttaError, match="miter_limit"):
        sweepkit.pipe(path, .05, inner_radius=inner, miter_limit=1.2)
    with pytest.raises(AttaError, match="self-intersect"):
        sweepkit.pipe([[0, 0, 0], [1, 0, 0], [1, .04, 0]], .05, inner_radius=inner)


def test_loft_phase_searches_both_windings_in_world_space():
    base = np.array([[0., 0., 0.], [3., 0., 0.], [4., 1., 0.], [1., 3., 0.], [0., 2., 0.]])
    top = np.roll(base[::-1], 2, axis=0) + [1., -.5, 5.]
    aligned = sweepkit.align_loops(base, top)
    np.testing.assert_array_equal(aligned, base + [1., -.5, 5.])
    loft = sweepkit.loft_sections([base, top])
    assert loft.is_watertight
    assert loft.volume() == pytest.approx(8. * 5.)


def test_batched_capsules_have_one_profile_per_stroke():
    path = np.array([[-6., 0.], [0., 3.], [0., 3.], [5., -2.]])
    strokes = [
        dict(op="polyline", points=path, closed=True, width_mm=3., profile="v", depth=-.8),
        dict(op="line", a=[0., -4.], b=[0., 4.], width_mm=2., profile="u", depth=.7),
        dict(op="line", a=[1., 1.], b=[1., 1.], width_mm=4., profile="round", depth=.2),
    ]
    x = np.linspace(-8., 8., 129)
    u, v = np.meshgrid(x, x[::-1])
    points = np.stack((u, v), axis=-1)
    distance = np.full(u.shape, np.inf)
    for a, b in zip(path, np.roll(path, -1, axis=0)):
        d = b - a
        f = np.clip(((points - a) @ d) / max(d @ d, 1e-18), 0., 1.)
        distance = np.minimum(distance, np.linalg.norm(points - a - f[..., None] * d, axis=-1))
    vertical = np.hypot(u, v - v.clip(-4., 4.))
    spot = np.minimum(np.hypot(u - 1., v - 1.) / 2., 1.)
    expected = (-.8 * np.maximum(0., 1. - distance / 1.5)
                + .7 * np.sqrt(np.maximum(0., 1. - vertical**2))
                + .1 * (1. + np.cos(math.pi * spot)))
    actual = canvas2d.rasterize_2d_strokes(strokes, res=129, radius_mm=8., clamp=False)
    assert actual.dtype == np.float32
    np.testing.assert_allclose(actual, expected, atol=5e-8)
    strokes.append(dict(op="line", a=[20., 20.], b=[30., 30.], blend="min"))
    clipped = canvas2d.rasterize_2d_strokes(strokes, res=129, radius_mm=8., clamp=False)
    np.testing.assert_array_equal(clipped, np.minimum(actual, 0.))


def test_refinement_is_conforming_and_preserves_planar_relief():
    mesh = primitives.box([.04, .04, .02])
    spec = dict(center_mm=[0, 0, 10], radius_mm=6, normal=[0, 0, 1], e1=[1, 0, 0], e2=[0, 1, 0])
    sculpted, report = canvas2d.apply_canvas_to_mesh(
        mesh, spec, np.full((16, 16), .75, dtype=np.float32), depth_mm=2., max_edge_mm=1.)
    assert report["roi_verts_refined"] > 0 and report["watertight"]
    assert sculpted.topology()["inconsistent_winding_edges"] == 0
    assert report["max_disp_mm"] == pytest.approx(1.5)
    assert sculpted.verts[:, 2].max() == pytest.approx(.0115)
    assert mesh.verts[:, 2].max() == .01


@pytest.mark.parametrize("apex, margin", [
    ([100., 100.], -30. / math.sqrt(2.)),  # inside bbox, beyond the diagonal
    ([200., -120.], -math.hypot(20., 20.)),  # nearest support is a corner
    ([0., 0.], 10.),
])
def test_triangular_support_signed_distance(apex, margin):
    v = np.array([[0., 0., 0.], [40., 0., 0.], [0., 40., 0.], [*apex, 40.]])
    mesh = Mesh(v / 1000., [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
    check = design.stability(mesh)
    assert check["ok"] is (margin > 0)
    assert check["value"]["hull_vertices"] == 3
    assert check["value"]["clearance_to_hull_mm"] == pytest.approx(margin, abs=5e-5)
    assert check["detail"]["hull_area_mm2"] == 800.


def test_silhouette_is_independent_of_coplanar_subdivision():
    coarse = primitives.box([.04, .04, .02])
    fine, _ = canvas2d._subdivide_roi_red_green(coarse, np.array([0., 0., .01]), .006, .001)
    assert design.silhouette_readability(coarse) == design.silhouette_readability(fine)


def _polygon(n):
    theta = np.arange(n) * math.tau / n
    seed = 20 * np.column_stack((np.cos(theta), np.sin(theta)))
    seed += np.random.default_rng(43).normal(0., .5, seed.shape)
    points = [dict(type="point", id=f"p{i}", at=xy.tolist()) for i, xy in enumerate(seed)]
    lines = [dict(type="line", id=f"l{i}", p1=f"p{i}", p2=f"p{(i+1) % n}") for i in range(n)]
    cons = [dict(type="fix", entity="p0", x=20., y=0.)]
    for i in range(n):
        cons.append(dict(type="length", entity=f"l{i}", value=40 * math.sin(math.pi / n)))
        cons.append(dict(type="angle", a=f"l{i}", value_deg=90 + (i + .5) * 360 / n))
    return dict(entities=points + lines, constraints=cons)


def test_sketch_fast_path_matches_trf(monkeypatch):
    from scipy import optimize

    sketch = _polygon(16)
    with monkeypatch.context() as ctx:
        ctx.setattr(sketch2d, "_damped_solve", lambda *args: (None, 0))
        reference = sketch2d.solve_sketch(sketch)
    monkeypatch.setattr(optimize, "least_squares", lambda *a, **kw: pytest.fail("unexpected TRF"))
    fast = sketch2d.solve_sketch(sketch)
    assert reference["ok"] and fast["ok"]
    assert fast["status"] == reference["status"]
    assert fast["dof"] == reference["dof"]
    assert fast["points"] == reference["points"]
    assert fast["net_area_mm2"] == pytest.approx(reference["net_area_mm2"])
    assert fast["max_residual_mm"] < 1e-6
    assert sketch2d.solve_sketch(_polygon(50))["ok"]  # sparse branch


def test_sketch_active_bound_uses_trf(monkeypatch):
    from scipy import optimize

    trf = optimize.least_squares
    methods = []

    def tracked(*args, **kwargs):
        methods.append(kwargs["method"])
        return trf(*args, **kwargs)

    monkeypatch.setattr(optimize, "least_squares", tracked)
    result = sketch2d.solve_sketch({
        "entities": [dict(id="c", type="circle", radius=1e-4)],
        "constraints": [dict(type="radius", entity="c", value=2.)],
    })
    assert methods == ["trf"]
    assert result["ok"] and result["circles"]["c"]["radius_mm"] == 2.


def test_assembly_integrates_shape_once_across_materials_and_poses(monkeypatch):
    graph = {"features": [dict(id="box", op="box", args=dict(size=[3, 7, 11], center=[2, 3, 4]))]}
    parts = [dict(id="a", graph=graph, fixed=True, material="steel"),
             dict(id="b", graph=graph, fixed=True, material="aluminum",
                  transform=dict(translate_mm=[50, 0, 0], rotate_deg=[20, 30, 40]))]
    integrate = assembly_advanced._mesh_mass_props
    calls = []

    def counted(*args):
        calls.append(1)
        return integrate(*args)

    with monkeypatch.context() as ctx:
        ctx.setattr(assembly_advanced, "_mesh_mass_props", counted)
        built = assembly.build({"model": {"kind": "assembly", "parts": parts}})
    assert len(calls) == 1
    assert built["mass_properties"] == assembly.mass_properties(built)
    a, b = built["parts"].values()
    assert not np.shares_memory(a.mesh.verts, b.mesh.verts)
    assert a.mesh.meta["part_id"] == "a" and b.mesh.meta["part_id"] == "b"


def test_native_matcap_gradient_crease_and_depth_jump():
    # Reference bytes for background, silhouette, flat, crease, and depth
    # discontinuity pixels from the original float32 compositor.
    hit = np.zeros((9, 12), dtype=bool)
    hit[1:-1, 2:-2] = True
    z = np.where(hit, 1., -np.inf).astype(np.float32)
    z[3:6, 6:8] = 2.
    normal = np.zeros((*hit.shape, 3), dtype=np.float32)
    normal[hit, 2] = 1.
    normal[4, 4] = [1., 0., 0.]
    image = preview._shade_matcap({"zbuf": z}, hit, normal, np.zeros(1, dtype=int), 1)
    pixels = image[[0, 1, 2, 3, 4, 4, 4, 8], [0, 2, 3, 4, 4, 6, 8, 0]]
    np.testing.assert_array_equal(pixels, [
        [244, 247, 251], [111, 112, 115], [220, 216, 209], [175, 173, 170],
        [153, 154, 157], [141, 141, 141], [220, 216, 209], [226, 232, 238],
    ])
