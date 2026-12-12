"""Numerical and topology regressions for the sparse and tensor geometry kernels."""
import math
import sys
import subprocess

import numpy as np
import pytest
from scipy.interpolate import BSpline, PchipInterpolator

from atta import nurbs, repair, subdiv, surfaces
from atta.errors import AttaError
from atta.mesh import Mesh, area, topology, volume
from atta.quadmesh import QuadMesh


def test_lightweight_geometry_imports():
    subprocess.run([sys.executable, "-c",
                    "import sys, atta.nurbs, atta.subdiv\n"
                    "assert not {'scipy', 'bpy', 'atta.blender', 'trimesh'} & sys.modules.keys()"],
                   check=True)


@pytest.mark.parametrize("fade", [0, 1e-9, .05, .5, .99, 1])
def test_fractional_third_edge_blends_crease_to_corner(fade):
    cage = QuadMesh.box_cage(2, creases={(0, 1): 10, (0, 4): 10, (0, 3): fade})
    cage.weights = {"x": (cage.verts[:, 0] + 1) / 2, "z": (cage.verts[:, 2] + 1) / 2}
    child = subdiv.catmull_clark_quad(cage, 1)
    crease = (6 * cage.verts[0] + cage.verts[1] + cage.verts[4]) / 8
    np.testing.assert_allclose(child.verts[0], (1-fade)*crease + fade*cage.verts[0], atol=1e-15)
    for k, name in ((0, "x"), (2, "z")):
        np.testing.assert_allclose(child.weights[name], (child.verts[:, k]+1)/2, atol=2e-16)
    assert len(child.creases) == 4 and set(child.creases.values()) == {9}


def test_mixed_cage_preserves_list_types_seam_indices_and_tags():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, .5, 0]])
    cage = QuadMesh(vertices, [(0, 1, 2, 3), (1, 4, 2)], face_tags=["q", "t"],
                    uvs=np.vstack((vertices[:, :2], [[0, 0], [0, 1]])),
                    uv_faces=[(0, 1, 2, 3), (5, 4, 6)])
    child = subdiv.catmull_clark_quad(cage, 1)
    assert child.face_tags == ["q"] * 4 + ["t"] * 3
    for faces in (child.faces, child.uv_faces):
        assert type(faces) is list and all(type(f) is tuple and len(f) == 4 for f in faces)
        assert all(type(i) is int for f in faces for i in f)
    assert child.faces[1][1] == child.faces[4][-1]
    assert child.uv_faces[1][1] != child.uv_faces[4][-1]
    assert topology(child.to_tri_mesh())["non_manifold_edges"] == 0
    with pytest.raises(AttaError):
        QuadMesh(vertices, np.array([[0, 1, 2, 5]]))


def test_triangle_stencils_and_pinched_boundary():
    verts = np.array([[0, 0, 1], [1, 0, 0], [1, 1, 0], [0, 2, 0], [-1, 0, 0], [0, -1, 0]])
    mesh = Mesh(verts, [[0, 1, 2], [0, 2, 3], [0, 4, 5]])
    refined = subdiv.loop(mesh)
    np.testing.assert_array_equal(refined.verts[0], verts[0])
    np.testing.assert_allclose(refined.verts[1], (6*verts[1] + verts[0] + verts[2])/8)
    np.testing.assert_allclose(refined.verts[7], (3*(verts[0]+verts[2]) + verts[1]+verts[3])/8)
    simple = subdiv.subdivide(mesh, "simple")
    np.testing.assert_array_equal(simple.faces, refined.faces)
    assert area(simple) == pytest.approx(area(mesh))
    assert (0, 2) in subdiv.crease_from_angle(mesh, 1)


@pytest.mark.parametrize("scale", [1e-12, 1., 1e5])
def test_earclip_concave_loop_with_collinear_boundary(scale):
    p = np.array([[0, 0], [1, 0], [3, 0], [3, 3], [2, 3], [2, 1], [1, 1], [1, 3], [0, 3]])
    v = np.column_stack((p, np.zeros(len(p)))) * scale
    for faces in (surfaces._earclip(v[:, :2]), repair._earclip_3d(v),
                  QuadMesh(v, [tuple(range(len(v)))]).to_tri_mesh().faces):
        assert len(faces) == len(v) - 2
        mesh = Mesh(v / scale, faces)
        assert area(mesh) == pytest.approx(7.0)
        assert topology(mesh)["degenerate_faces"] == 0
    bow = v[[0, 3, 8, 2]]
    assert repair._earclip_3d(bow) is None
    with pytest.raises(AttaError):
        surfaces._earclip(bow[:, :2])


def _patch(p):
    rng = np.random.default_rng(573+p)
    return nurbs.NURBSSurface(rng.random((p+3, p+2, 3)), degree_u=p, degree_v=p,
                              knots_u=np.arange(2*p+4, dtype=float) - 2,
                              weights=rng.uniform(.1, 1, size=(p+3, p+2)))


@pytest.mark.parametrize("degree", range(1, 9))
def test_tensor_and_rational_hessian_against_scipy(degree):
    patch = _patch(degree)
    u = np.linspace(*patch.domain_u, 9)
    v = np.linspace(*patch.domain_v, 7)
    grid = nurbs._grid_positions(patch, (u-u[0]) / (u[-1]-u[0]), v)
    np.testing.assert_allclose(grid*patch.scale+patch.origin, patch.evaluate(u[:, None], v), atol=1e-14)
    a = BSpline(patch.knots_u, np.eye(len(patch.weights)), degree)
    b = BSpline(patch.knots_v, np.eye(patch.weights.shape[1]), degree)
    w = patch.weights
    cp = np.concatenate((patch.control_points*w[..., None], w[..., None]), axis=2)

    def h(i, j):
        if max(i, j) > degree:
            return np.zeros((len(u), len(v), 4))
        return np.einsum("ai,bj,ijk->abk", a(u, i), b(v, j), cp)

    weight = h(0, 0)[..., 3:]
    pos = h(0, 0)[..., :3] / weight
    du, dv = patch.derivatives(u[:, None], v)
    second = patch.second_derivatives(u[:, None], v)
    for (i, j), result in zip(((2, 0), (1, 1), (0, 2)), second):
        d = h(i, j)
        num = d[..., :3] - pos * d[..., 3:]
        if i:
            num -= i * du * h(i-1, j)[..., 3:]
        if j:
            num -= j * dv * h(i, j-1)[..., 3:]
        np.testing.assert_allclose(result, num / weight, atol=1e-11, rtol=1e-11)


def test_boehm_and_bounded_newton_original_domain():
    s = nurbs.NURBSSurface([[[1, 0, 0], [1, 0, 2]], [[1, 1, 0], [1, 1, 2]],
                            [[0, 1, 0], [0, 1, 2]]], weights=[[1, 1], [math.sqrt(.5)]*2, [1, 1]],
                           knots_u=[2, 2, 2, 5, 5, 5], knots_v=[-2, -2, 2, 2])
    other = s.insert_knot_u(3.4, 2).insert_knot_v(0)
    assert s.weights.shape == (3, 2) and other.weights.shape == (5, 3)
    u, v = np.linspace(2, 5, 19), np.linspace(-2, 2, 19)
    for method in ("evaluate", "derivatives", "second_derivatives"):
        np.testing.assert_allclose(getattr(other, method)(u, v), getattr(s, method)(u, v), atol=2e-14)
    for a, b in [(2, -2), (3.4, .21), (4.57, -.48), (5, 2)]:
        assert other.closest_param(s.evaluate(a, b)) == pytest.approx((a, b), abs=5e-12)
    assert s.closest_param([2, 2, 3]) == pytest.approx((3.5, 2))
    with pytest.raises(AttaError):
        other.insert_knot_u(3.4)
    with pytest.raises(AttaError):
        s.insert_knot_v(2.1)


def test_preflight_cache_and_precision_guards(monkeypatch):
    s = _patch(2)
    with monkeypatch.context() as mp:
        mp.setattr(nurbs, "MAX_BASIS_PRODUCTS", 10)
        mp.setattr(nurbs, "_axis_basis", lambda *args: pytest.fail("evaluated before preflight"))
        with pytest.raises(AttaError) as exc:
            nurbs.tessellate(s)
        assert exc.value.code == "nurbs_budget"
    cp = np.zeros((3, 2, 3))
    cp[:, :, 0] = np.arange(3)[:, None]
    cp[:, 1, 1] = 1
    cp[1, :, 2] = 1
    simple = nurbs.NURBSSurface(cp)
    # 9 vertices + 12 edge midpoints + 20 interior probes. The next grid
    # reuses the 9 vertices and adds 16 vertices + 40 midpoints + 80 probes.
    info = nurbs.tessellate(simple, tolerance=.04, max_evaluations=177).meta["nurbs"]
    assert info["evaluations"] == 177 and info["refinements"] == 1
    assert info["bezier_flatness"] == pytest.approx(.03125)
    tiny = np.array([[[0., 0, 0], [0, 1, 0]], [[2, 0, 0], [2, 1, 0]]]) + [1e16, 0, 0]
    with pytest.raises(AttaError) as exc:
        nurbs.tessellate(nurbs.NURBSSurface(tiny))
    assert exc.value.code == "nurbs_precision"


def test_bezier_flatness_catches_a_bump_between_all_nine_probes():
    # z vanishes on every boundary, the diagonal, and the two barycentres.
    u, v = np.meshgrid(np.linspace(0, 1, 6), np.linspace(0, 1, 4), indexing="ij")
    z = u * (1-u) * v * (1-v) * (u-v) * (u-1/3) * (u-2/3)

    def bernstein(n):
        return BSpline([0]*n + [1]*n, np.eye(n), n-1)(np.linspace(0, 1, n))

    control_z = np.linalg.solve(bernstein(4), np.linalg.solve(bernstein(6), z).T).T
    surface = nurbs.NURBSSurface(np.stack((u, v, control_z), axis=2), degree_u=5)
    patch = nurbs.tessellate(surface, u_samples=2, v_samples=2, max_refinements=0,
                             tolerance=1e-5, fail_on_tolerance=False)
    info = patch.meta["nurbs"]
    assert info["sampled_error"] < 1e-14
    assert info["bezier_flatness"] > 1e-5 and not info["target_met"]


def test_doubly_periodic_self_seams_share_one_corner():
    u, v = np.meshgrid(np.linspace(0, 2*np.pi, 17), np.linspace(0, 2*np.pi, 13), indexing="ij")
    grid = np.stack(((3+np.cos(v))*np.cos(u), (3+np.cos(v))*np.sin(u), np.sin(v)), axis=2)
    open_patch = QuadMesh.from_grid(grid).to_tri_mesh()
    torus, report = nurbs.stitch_nurbs_patches([open_patch])
    assert report["closed"] and topology(torus)["genus"] == 1
    assert report["n_seams"] == 2 and report["n_seam_edges"] == 28


def test_t_junctions_and_periodic_boundary_identity():
    def sheet(x, count, flip):
        s = nurbs.NURBSSurface([[[x, 0, 0], [x, 1, 0]], [[x+1, 0, 0], [x+1, 1, 0]]])
        return nurbs.tessellate(s, v_samples=count, adaptive=True, flip=flip)

    merged, report = nurbs.stitch_nurbs_patches([sheet(0, 3, False), sheet(1, 6, True)])
    assert report["n_seam_edges"] == 6 and report["n_boundary_splits"] == 5
    assert report["g1_continuous"] and report["n_seams"] == 1
    assert report["boundary_edges"] == 15
    assert topology(merged)["inconsistent_winding_edges"] == 0
    assert area(merged) == pytest.approx(2)
    theta, z = np.meshgrid(np.linspace(0, 2*np.pi, 101), np.arange(8), indexing="ij")
    ring = QuadMesh.from_grid(np.stack((np.cos(theta), np.sin(theta), z), axis=2))
    tube, report = nurbs.stitch_nurbs_patches([ring.to_tri_mesh()])
    assert report["n_seams"] == 1 and report["n_seam_edges"] == 7
    assert report["g1_continuous"] and report["max_gap_m"] < 1e-14
    assert topology(tube)["boundary_edges"] == 200
    assert nurbs.stitch_nurbs_patches([sheet(0, 3, False)])[1]["n_seams"] == 0


def test_gordon_off_sample_crossings_reversed_curve_and_average_parameters():
    def xyz(x, y):
        x, y = np.broadcast_arrays(x, y)
        return np.stack((x, y, x*y), axis=-1)

    t = np.linspace(0, 1, 9)
    rows = [xyz(t, 0), xyz(t**2, .27)[::-1], xyz(t, 1)]
    cols = [xyz(x, t) for x in (0, .16, 1)]
    surface = surfaces.gordon(rows, cols, 25, 25, return_quad=True)
    nodes = surface.meta["gordon_nodes"]
    # x=.16 occurs at native parameters .16, .4, .16.
    assert nodes["alpha"] == pytest.approx([0, .24, 1])
    assert nodes["beta"] == pytest.approx([0, .27, 1])
    grid = surface.verts.reshape(26, 26, 3)
    uv = surface.uvs.reshape(26, 26, 2)
    u, v = uv[:, 0, 0], uv[0, :, 1]
    mapped = PchipInterpolator(nodes["alpha"], [0, .4, 1])(u)
    np.testing.assert_allclose(grid[:, np.argmin(abs(v-.27))], xyz(mapped**2, .27), atol=1e-11)
    np.testing.assert_allclose(grid[np.argmin(abs(u-.24))], xyz(.16, v), atol=1e-11)
    with pytest.raises(AttaError):
        surfaces.gordon(rows, [cols[0], cols[1] + [0, 0, 1]])


def test_adini_twists_reproduce_bilinear_saddle():
    t = np.linspace(0, 1, 17)
    u, v = np.meshgrid(t, t, indexing="ij")
    grid = np.stack((u, v, u*v), axis=2)
    edges = [grid[:, 0], grid[-1], grid[::-1, -1], grid[0, ::-1]]
    implicit = surfaces.coons(edges, 16, 16, tangents={})
    explicit = surfaces.coons(edges, 16, 16, tangents={"twists": [[0, 0, 1]]*4})
    np.testing.assert_allclose(implicit.verts.reshape(grid.shape), grid, atol=1e-14)
    np.testing.assert_allclose(implicit.verts, explicit.verts, atol=1e-14)


@pytest.mark.parametrize("scale", [1e-12, 1., 1e5])
def test_miter_preserves_both_facing_plane_offsets(scale):
    verts = np.array([[-1, 0, 0], [-1, 1, 0], [0, 0, 0], [0, 1, 0], [0, 0, 1], [0, 1, 1]])
    patch = Mesh(scale * verts, [[0, 2, 3], [0, 3, 1], [2, 4, 5], [2, 5, 3]])
    solid = surfaces.thicken(patch, .1 * scale, offset=.4)
    delta = (solid.verts[:6] - solid.verts[6:]) / scale
    np.testing.assert_allclose(delta[2:4], [[-.1, 0, .1]]*2, atol=1e-14)
    assert topology(solid)["closed"]
    assert volume(solid) / scale**3 == pytest.approx(.196)


def test_miter_near_fold_back_clamps_both_ends_consistently():
    verts = [[-1, 0, 0], [-1, 1, 0], [0, 0, 0], [0, 1, 0], [-1, 0, 1e-7], [-1, 1, 1e-7]]
    patch = Mesh(verts, [[0, 2, 3], [0, 3, 1], [2, 4, 5], [2, 5, 3]])
    solid = surfaces.thicken(patch, 1e-9)
    delta = (solid.verts[2:4] - solid.verts[8:10]) / 1e-9
    np.testing.assert_allclose(delta[:, 0], -4., atol=1e-9)
    assert np.all(np.linalg.norm(delta, axis=1) <= 4 + 1e-12)


def test_odd_canopy_samples_include_rail_crossings():
    views = {"front": {"top": [[0, 0], [.05, .02], [.1, 0]]},
             "top": {"right": [[0, .01], [.05, .03], [.1, .01]]}}
    surf = surfaces.curve_network_surface(views=views, u_samples=17, v_samples=17)
    assert len(surf.verts) == 18 * 18
    assert surf.meta["gordon_nodes"]["beta"] == pytest.approx([0, .5, 1])

