"""Local surface edits on curved solids, open sheets and touching shells."""

import numpy as np
import pytest

from atta import mesh as M, primitives as P, repair
from atta._remesh import EdgeMesh


def _grid(n):
    x, y = np.meshgrid(np.arange(n), np.arange(n))
    verts = np.column_stack((x.ravel(), y.ravel(), np.zeros(n * n))) * .01
    a = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel()
    faces = np.vstack((np.column_stack((a, a + 1, a + 1 + n)),
                       np.column_stack((a, a + 1 + n, a + n))))
    return M.Mesh(verts, faces)


def test_weld_same_cell_distinct_points_and_transitive_pairs():
    # 0 and 1 share a cell but are farther apart than tol. Only 0 is
    # near 2, and vertex 3 joins that group transitively via 2.
    v = [[.01, .01, .01], [.99, .99, .99], [-.85, .01, .01], [-1.7, .01, .01],
         [0., 3., 0.], [0., 0., 3.]]
    f = [[0, 4, 5], [1, 4, 5], [2, 4, 5], [3, 4, 5], [2, 3, 4]]
    out = repair.weld(M.Mesh(v, f), 1.)
    np.testing.assert_array_equal(out.verts, np.asarray(v)[[0, 1, 4, 5]])
    np.testing.assert_array_equal(out.faces, [[0, 2, 3], [1, 2, 3]])


def test_liepa_curved_cap_and_pinch_loops():
    n = 12
    t = np.arange(n) * (2 * np.pi / n)
    verts = np.column_stack((np.cos(t), np.sin(t), .2 * np.cos(2 * t)))
    v = np.vstack((verts, [0., 0., -1.]))
    f = np.column_stack((np.arange(n), np.full(n, n), np.roll(np.arange(n), -1)))
    open_cap = M.Mesh(v, f)
    out = repair.fill_holes(open_cap, mode="liepa")
    assert out.topology()["closed"] and out.topology()["genus"] == 0
    assert len(out.faces) == 2 * n - 2
    np.testing.assert_array_equal(out.verts, v)
    assert len(repair.fill_holes(open_cap, mode="liepa", max_edges=n - 1).faces) == n

    pinch = M.Mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]],
                   [[0, 1, 2], [0, 3, 4]])
    assert sorted(map(sorted, repair.boundary_loops(pinch))) == [[0, 1, 2], [0, 3, 4]]
    assert repair.remove_non_manifold(pinch).topology()["n_components"] == 2


def test_fan_decomposition_preserves_both_closed_sheets():
    box = P.box([.02] * 3)
    pair = M.concat([box, box.transform(translate=(.02, .02, 0.))])
    touching = repair.weld(pair)
    assert touching.topology()["non_manifold_edges"] == 1
    clean = repair.remove_non_manifold(touching)
    assert clean.topology()["closed"] and clean.topology()["n_components"] == 2
    np.testing.assert_array_equal(clean.verts[clean.faces], pair.verts[pair.faces])


def test_per_component_winding_nested_cavity_and_disjoint_solid():
    outer, inner = P.box([.04] * 3), P.box([.02] * 3)
    small = P.box([.01] * 3, center=(.09, 0, 0))
    mesh = M.concat([outer, inner, small]).transform(translate=(1e6, -1e6, 1e6))
    mesh.faces[::3] = mesh.faces[::3, ::-1]
    mesh.faces[24:] = mesh.faces[24:, ::-1]
    fixed = repair.orient_consistently(mesh)
    assert fixed.topology()["closed"]
    volumes = [M._signed_volume_and_centroid(M.Mesh(fixed.verts, f))[0]
               for f in np.split(fixed.faces, 3)]
    np.testing.assert_allclose(volumes, [.04**3, -.02**3, .01**3], rtol=1e-7)


def test_qem_open_boundary_and_metric_budget():
    sheet = _grid(10)
    original = sheet.verts.copy()
    default = repair.quadric_decimate(sheet, 60)
    assert default.meta["decimation"]["reason"] == "input_not_closed_manifold"
    simplified = repair.quadric_decimate(sheet, 60, method="qem")
    assert simplified.meta["decimation"]["method"] == "qem"
    assert len(simplified.faces) <= 60
    assert simplified.topology()["euler"] == 1 and len(repair.boundary_loops(simplified)) == 1
    assert simplified.area() == pytest.approx(sheet.area())
    rim = simplified.verts[repair.boundary_loops(simplified)[0], :2]
    assert np.all(np.any(np.isclose(rim, 0) | np.isclose(rim, .09), axis=1))
    limited = repair.quadric_decimate(sheet, 10, method="qem", max_error=.006)
    assert limited.meta["decimation"]["surface_error_bound"] <= .006
    np.testing.assert_array_equal(sheet.verts, original)


def test_link_and_normal_guard_reject_invalid_contractions():
    tetra = M.Mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
                   [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
    # Both endpoints have two common neighbors, but their links also
    # share an edge. A collapse would leave two coincident triangles.
    np.testing.assert_array_equal(repair._collapse_short(tetra, 2.).faces, tetra.faces)
    edit = EdgeMesh(_grid(5))
    assert edit.contract(12, 13, [2, 2, 0]) == 0
    assert edit.contract(12, 13, (edit.v[12] + edit.v[13]) / 2) == 2


def test_qem_and_isotropic_remesh_preserve_torus():
    torus = P.torus(.025, .005, seg_major=28, seg_minor=12)
    qem = repair.quadric_decimate(torus, 200, method="qem")
    assert len(qem.faces) <= 200 and qem.meta["decimation"]["contractions"] > 0
    iso = repair.remesh_isotropic(torus, target_edge=.0038, iterations=2)
    for out in (qem, iso):
        top = out.topology()
        assert top["closed"] and top["genus"] == 1 and top["degenerate_faces"] == 0
        assert out.volume() == pytest.approx(torus.volume(), rel=.1)


def test_valence_flip_and_tangential_relaxation():
    grid = _grid(7)
    grid.faces[14] = [16, 17, 23]
    grid.faces[14 + 36] = [17, 24, 23]
    grid.verts[24, :2] += [.001, -.001]
    out = repair.remesh_isotropic(grid, target_edge=.01, split_factor=2.)
    assert out.topology()["boundary_edges"] == 24
    assert out.topology()["inconsistent_winding_edges"] == 0
    assert np.linalg.norm(out.verts[24, :2] - .03) < np.linalg.norm(grid.verts[24, :2] - .03)
    assert len(EdgeMesh(out).neighbors[24]) == 6
