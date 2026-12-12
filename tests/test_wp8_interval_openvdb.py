"""WP8 regression oracles for interval sampling and narrow-band evolution."""
import numpy as np
import pytest

from atta import _interval as iv, fieldtree as F, sculpt as S, sdfkit
from atta.errors import AttaError


BALL = dict(op='sphere', radius=.44, center=[.21, -.14, .12])
BOX = dict(op='box', size=[.92, .8, 1.12], round=.12)
CYL = dict(op='cylinder', axis='y', height=2., radius=.21)
TORUS = dict(op='torus', axis='x', major_radius=.52, minor_radius=.19)
CAP = dict(op='capsule', a=[-.4, .3, 0], b=[.3, -.2, .51], radius=.13)
NOISE = dict(op='noise', amplitude=.08, wavelength=.29, seed=13, child=BOX)
TREES = [BALL, dict(op='offset', distance=.04, child=dict(op='difference', children=[BOX, CYL])),
         dict(op='twist', angle_deg=80, length=1.5, child=NOISE),
         dict(op='intersection', children=[BOX, dict(op='gyroid', period=.73, band=.48)]),
         dict(op='shell', thickness=.19, child=BALL),
         dict(op='smooth_union', radius=.17, children=[BALL, TORUS]),
         dict(op='transform', translate=[.24, .12, 0], scale=1.12, rotate_deg=[17, 25, 39], child=CAP),
         dict(op='sphere', center=[1.35, 1.35, 1.35], radius=.032),
         dict(op='smooth_difference', radius=.09, children=[BOX, CYL]),
         dict(op='smooth_intersection', radius=.14, children=[BOX, BALL]),
         dict(op='union', children=[CAP, TORUS]),
         dict(op='intersection', children=[BALL, dict(op='diamond', period=1.1, thickness=.17)])]


@pytest.mark.parametrize('tree', TREES, ids=lambda t: t['op'])
def test_exact_pruning(tree):
    f = F.compile_tree(tree)
    args = f, [[-2]*3, [2]*3], .1
    dense = F.mesh_field(*args, prune=False, chunk_points=8192)
    sparse = F.mesh_field(*args, prune=True, chunk_points=127)
    assert sparse.verts.tobytes() == dense.verts.tobytes()
    assert sparse.faces.tobytes() == dense.faces.tobytes()
    assert sparse.hash() == dense.hash()
    assert sparse.topology() == dense.topology()
    assert sparse.bbox() == dense.bbox()
    stats = sparse.meta['sampling']
    assert stats['interval_pruning'] and stats['pruned_fraction'] > .5
    assert stats['pruned_fraction'] == round(1 - stats['evaluated_samples']/stats['samples'], 4)
    if tree['op'] == 'sphere':
        assert stats['pruned_fraction'] > .75
    assert dense.meta['sampling']['evaluated_samples'] == stats['samples']
    print(tree['op'], stats['evaluated_samples'], stats['samples'], stats['pruned_fraction'])


def test_trig_extrema_and_smooth_endpoints():
    x = np.pi * np.array([-4., -1.5, -.5, 0., .5, 1., 1.5, 2.])
    for func, exact in [(iv.iv_sin, np.sin), (iv.iv_cos, np.cos)]:
        lo, hi = func(x - .11, x + .07)
        v = np.stack([exact(x-.11), exact(x), exact(x+.07)])
        np.testing.assert_allclose(lo, v.min(0), atol=1e-12)
        np.testing.assert_allclose(hi, v.max(0), atol=1e-12)
        assert func(-10., 1.) == pytest.approx((-1., 1.))
    a, b = (x, x+1), (x-.3, x+1.4)
    for bound, u, v in zip(iv.iv_smooth_min(a, b, 1.), a, b):
        np.testing.assert_allclose(bound, sdfkit.smooth_union(u, v, 1.), atol=1e-12)
    assert iv.iv_smooth_min(iv.iv_const(0), iv.iv_const(0), 1.) == pytest.approx((-.25, -.25))


@pytest.mark.parametrize('tree', TREES + [dict(op=kind, period=1.1, phase_deg=[10, -45, 90], **mode)
                         for kind in ('diamond', 'gyroid', 'schwarz_p', 'neovius')
                         for mode in ({'band': .17}, {'thickness': .12})], ids=lambda t: t['op'])
def test_box_enclosure(tree):
    rng = np.random.default_rng(129)
    a = rng.uniform(-1, 1, (64, 3))
    b = a + rng.uniform(0, .12, a.shape)
    f = F.compile_tree(tree)
    lo, hi = f.interval(a, b)
    assert np.isfinite([lo, hi]).all()
    for p in (a, b, rng.uniform(a, b), rng.uniform(a, b)):
        value = f(p)
        assert np.all((lo <= value) & (value <= hi))


@pytest.mark.parametrize('tree,code,path', [
    (dict(op='sphere', radius=3), 'sdf_open', 'bounds'),
    (dict(op='sphere', radius=.2, center=[2.3, .1, -.2]), 'sdf_open', 'bounds'),
    (dict(op='union', children=[BALL, dict(NOISE, wavelength=1e-10)]), 'bad_arg', 'tree.children[1]'),
    (dict(op='transform', child=BALL, scale=1e-310), 'field_invalid', 'tree')])
def test_errors(tree, code, path):
    for prune in (True, False):
        with pytest.raises(AttaError) as exc:
            F.mesh_field(F.compile_tree(tree), [[-2]*3, [2]*3], .1, prune=prune)
        assert (exc.value.code, exc.value.path) == (code, path)


def test_work_budget_ignores_pruning():
    with pytest.raises(AttaError) as exc:
        F.mesh_field(F.compile_tree(NOISE), [[-2]*3, [2]*3], .1, max_evaluations=100000)
    assert exc.value.code == 'field_budget'


H = .001
R = .0103


def grid_of(fn, band=4):
    grid = S.SparseBrickSDF([0]*3, H, band_voxels=band)
    for key in grid.allocate_bbox(np.full(3, -.015), np.full(3, .015), pad=0):
        grid.bricks[key][:] = fn(grid.brick_world_coords(key)).reshape(8, 8, 8)
    return grid


def sphere(p):
    return np.linalg.norm(p, axis=1) - R


@pytest.mark.parametrize('factor,iters', [(10., 6), (.2, 24)])
def test_eikonal(factor, iters):
    g = grid_of(lambda p: factor * sphere(p))
    _, points = g.active_voxel_coords()
    near = points[abs(sphere(points)) < H]
    def error():
        return abs(np.linalg.norm(g.gradient(near), axis=1) - 1).mean()
    before = error()
    report = S.reinitialize_sdf(g, iterations=iters)
    after = error()
    print(report, 'one-voxel shell', before, after)
    assert after < .15 and after < before / 4
    assert report['mean_grad_error_after'] < .15
    mesh = S.dual_contour_extract(g)['mesh']
    assert abs(sphere(mesh.verts)).max() < .5 * H


def test_port_unchanged():
    g = grid_of(lambda p: 10 * sphere(p))
    fm = S.FreezeMask.from_specs(freeze_ports=[dict(origin=[0, 0, R], radius=.003, height=.004)])
    ijk, points = g.active_voxel_coords()
    locked = ijk[fm.evaluate(points) == 1]
    original = g.values_at_ijk(locked)
    assert len(locked) > 10
    for op in [dict(op='reinitialize'), dict(op='curvature_smooth'), dict(op='morph_offset', distance=.001)]:
        S.apply_sculpt_op(g, op, freeze_mask=fm)
        np.testing.assert_array_equal(g.values_at_ijk(locked), original)


def manifold(g):
    mesh = S.dual_contour_extract(g)['mesh']
    topo = mesh.topology()
    assert topo['closed'] and topo['non_manifold_edges'] == 0 and topo['n_components'] == 1
    return mesh


def test_close_gap():
    def boxes(p):
        return np.minimum(*(sdfkit.box(*p.T, size=[.011, .019, .019], center=[x, 0, 0])
                            for x in [-.007, .007]))
    g = grid_of(boxes, 3)
    assert S.dual_contour_extract(g)['mesh'].topology()['n_components'] == 2
    report = S.apply_sculpt_op(g, dict(op='morph_close', radius=.003))
    assert report['offsets'][0]['substeps'] >= 3
    assert g.sample(np.zeros((1, 3)))[0] < 0
    assert manifold(g).bbox()['size'][0] == pytest.approx(.025, abs=H)


def test_open_fin():
    def fin(p):
        return np.minimum(sdfkit.box(*p.T, size=[.021, .021, .011]),
                          sdfkit.box(*p.T, size=[.0024, .014, .009], center=[0, 0, .009]))
    g = grid_of(fin, 3)
    assert manifold(g).bbox()['max'][2] > .012
    S.apply_sculpt_op(g, dict(op='morph_open', radius=.003))
    assert manifold(g).bbox()['max'][2] == pytest.approx(.0055, abs=H)


def test_curvature_and_reinit():
    g = grid_of(sphere)
    volume = manifold(g).volume()
    reports = S.apply_sculpt_ops(g, [dict(op='curvature_smooth', dt=.4), dict(op='reinitialize')])
    assert reports[0]['dt'] == .2 and reports[1]['iterations'] == 6
    assert .9 * volume < manifold(g).volume() < volume


def test_cross_brick_offset_and_budget():
    g = grid_of(sphere)
    report = S.morph_offset(g, .007)
    assert report['expanded'] > 0 and report['substeps'] == 5
    assert manifold(g).bbox()['size'][0] == pytest.approx(2*(R+.007), abs=H)
    S.morph_offset(g, -.007)
    assert manifold(g).bbox()['size'][0] == pytest.approx(2*R, abs=H)
    g = S.SparseBrickSDF([0]*3, H, max_bricks=1)
    tile = g.ensure_brick((0, 0, 0))
    tile[0] = 0
    with pytest.raises(AttaError) as exc:
        S.morph_offset(g, H)
    assert exc.value.code == 'sculpt_budget' and len(g.bricks) == 1


def test_interior_noise_underflow_is_not_pruned():
    field = F.compile_tree(dict(NOISE, wavelength=1e152, amplitude=.1,
                                child=dict(BALL, center=[1.5]*3, radius=.15)))
    for prune in (False, True):
        with pytest.raises(AttaError) as error:
            F.mesh_field(field, [[-2.05]*3, [2]*3], .1, prune=prune)
        assert (error.value.code, error.value.path) == ('field_invalid', 'tree')


def test_strictly_negative_interior_blocks_and_shared_zero_vertices():
    field = F.compile_tree(dict(op='box', size=[3.1]*3))
    dense = F.mesh_field(field, [[-2]*3, [2]*3], .1, prune=False)
    sparse = F.mesh_field(field, [[-2]*3, [2]*3], .1, chunk_points=511)
    assert dense.hash() == sparse.hash()
    assert dense.verts.tobytes() == sparse.verts.tobytes()
    assert dense.faces.tobytes() == sparse.faces.tobytes()


def test_legacy_field_and_small_grid_skip_intervals():
    f = F.compile_tree(BALL)
    legacy = F.Field(f.evaluate, f.nodes, f.cost, f.depth)
    for field, spacing in ((legacy, .1), (f, .3)):
        stats = F.mesh_field(field, [[-1]*3, [1]*3], spacing).meta['sampling']
        assert not stats['interval_pruning'] and stats['pruned_fraction'] == 0
