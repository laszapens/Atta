# -*- coding: utf-8 -*-
"""Tests for Atta 1.3.2beta Scientific Micro-Perception & 2.5D Sculpting Canvas.

Covers:
1. Core dependency invariant (zero bpy / openvdb / open3d / torch / build123d).
2. STM / AFM Contact Microscope (Discrete Exponential Maps, reference &
   zero-shrinkage Taubin/biharmonic baselines, ASCII/Braille, PNG output).
3. 3D Laser Line Profilometer & Curvature Comb (sphere/cylinder constant
   curvature & high fairness vs box 90-deg G1 breaks vs rippled surface).
4. 50ms Headless Optical Scanner (MatCap clay, Zebra stripes, Curvature,
   Deviation heatmaps, speed, and MCP ``images_for_result`` integration).
5. 2.5D Surface Sculpting Canvas (``export_stm_canvas``, all 2D vector stroke
   ops, heightmap/VDM loading, crack-free local Red-Green refinement,
   watertight round-trip groove measurement, and ZERO drift in ``freeze_ports``).
"""

from __future__ import annotations

import ast
import math
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from atta import canvas2d, mesh as M, perception_micro as pmicro, primitives as P
from atta.agent.tools import images_for_result
from atta.errors import AttaError


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _make_grooved_cylinder(radius_m: float = 0.030, height_m: float = 0.060,
                           groove_depth_m: float = 0.002,
                           groove_width_m: float = 0.005,
                           n_theta: int = 96, n_z: int = 48) -> tuple[M.Mesh, M.Mesh]:
    """Build a dense closed cylinder and an identical copy with an exact 2mm axial groove.

    Groove runs along Z on the +X face (``theta = 0``), tapered smoothly along Z
    inside ``|z| <= 0.012`` so it sits squarely inside a 15mm STM scan stage.
    """
    th = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    zs = np.linspace(-0.5 * height_m, 0.5 * height_m, n_z)
    tt, zz = np.meshgrid(th, zs)  # (n_z, n_theta)

    # Signed angular arc distance from theta=0 (wrapped to [-pi, pi])
    d_th = np.arctan2(np.sin(tt), np.cos(tt))
    arc_u = radius_m * d_th  # metres along circumference

    # Smooth groove profile along u and tapered along z
    hw = 0.5 * groove_width_m
    u_prof = np.clip(1.0 - np.abs(arc_u) / hw, 0.0, 1.0)
    u_prof = 0.5 * (1.0 - np.cos(math.pi * u_prof))  # smooth raised cosine, peak = 1.0 at u=0

    z_half = 0.010
    z_prof = np.clip(1.0 - np.maximum(np.abs(zz) - 0.004, 0.0) / (z_half - 0.004), 0.0, 1.0)
    z_prof = z_prof * z_prof * (3.0 - 2.0 * z_prof)

    r_base = np.full_like(tt, radius_m)
    r_grooved = radius_m - groove_depth_m * (u_prof * z_prof)

    def _build(r_grid: np.ndarray) -> M.Mesh:
        xs = r_grid * np.cos(tt)
        ys = r_grid * np.sin(tt)
        side_v = np.column_stack([xs.ravel(), ys.ravel(), zz.ravel()])
        cb = np.array([[0.0, 0.0, -0.5 * height_m]])
        ct = np.array([[0.0, 0.0, 0.5 * height_m]])
        verts = np.vstack([side_v, cb, ct])
        cb_id = len(side_v)
        ct_id = len(side_v) + 1

        faces = []
        for j in range(n_z - 1):
            for k in range(n_theta):
                k1 = (k + 1) % n_theta
                a = j * n_theta + k
                b = j * n_theta + k1
                c = (j + 1) * n_theta + k1
                d = (j + 1) * n_theta + k
                faces.append([a, b, c])
                faces.append([a, c, d])
        # Bottom and top caps
        top_off = (n_z - 1) * n_theta
        for k in range(n_theta):
            k1 = (k + 1) % n_theta
            faces.append([cb_id, k1, k])
            faces.append([ct_id, top_off + k, top_off + k1])
        return M.oriented(M.Mesh(verts, np.asarray(faces, dtype=np.int64)))

    return _build(r_base), _build(r_grooved)


def _make_rippled_cylinder(radius_m: float = 0.025, height_m: float = 0.040,
                           amp_m: float = 0.0008, freq: int = 16,
                           n_theta: int = 128) -> M.Mesh:
    """Cylinder with high-frequency circumferential corrugation for ripple detection."""
    th = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    r = radius_m + amp_m * np.sin(freq * th)
    zb, zt = -0.5 * height_m, 0.5 * height_m
    vb = np.column_stack([r * np.cos(th), r * np.sin(th), np.full(n_theta, zb)])
    vt = np.column_stack([r * np.cos(th), r * np.sin(th), np.full(n_theta, zt)])
    verts = np.vstack([vb, vt, [[0.0, 0.0, zb], [0.0, 0.0, zt]]])
    cb, ct = 2 * n_theta, 2 * n_theta + 1
    faces = []
    for k in range(n_theta):
        k1 = (k + 1) % n_theta
        faces.append([k, k1, n_theta + k1])
        faces.append([k, n_theta + k1, n_theta + k])
        faces.append([cb, k1, k])
        faces.append([ct, n_theta + k, n_theta + k1])
    return M.oriented(M.Mesh(verts, np.asarray(faces, dtype=np.int64)))


# --------------------------------------------------------------------------- #
# 0. Dependency Invariant
# --------------------------------------------------------------------------- #

def test_core_dependency_invariant():
    """Core modules must NEVER import bpy, openvdb, open3d, torch, build123d, or matplotlib."""
    forbidden = {"bpy", "openvdb", "open3d", "torch", "build123d", "matplotlib"}
    root = Path(__file__).resolve().parents[1] / "atta"
    for fname in ("perception_micro.py", "canvas2d.py"):
        tree = ast.parse((root / fname).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in forbidden, f"{fname} imports forbidden module {top}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in forbidden, f"{fname} imports from forbidden module {top}"


# --------------------------------------------------------------------------- #
# 1. STM / AFM Contact Microscope
# --------------------------------------------------------------------------- #

def test_stm_scan_curved_cylinder_known_2mm_groove(tmp_path):
    """STM scan accurately measures a known 2.0mm groove on a curved cylinder with & without reference."""
    base_cyl, grooved_cyl = _make_grooved_cylinder(
        radius_m=0.030, height_m=0.060, groove_depth_m=0.002, groove_width_m=0.005,
    )
    assert M.topology(grooved_cyl)["closed"]

    center = (0.030, 0.0, 0.0)
    png_ref = tmp_path / "stm_ref.png"
    png_self = tmp_path / "stm_self.png"

    # A. Exact reference_mesh mode
    res_ref = pmicro.stm_scan(
        grooved_cyl, center=center, radius=0.014, grid_res=48,
        reference_mesh=base_cyl, out_png=png_ref,
    )
    assert res_ref["ok"] is True
    assert res_ref["baseline_mode"] == "reference_mesh"
    assert abs(res_ref["groove_depth_mm"] - 2.0) < 0.15, f"got {res_ref['groove_depth_mm']}"
    assert res_ref["ridge_height_mm"] < 0.15
    assert res_ref["_height_grid_mm"].shape == (48, 48)
    assert len(res_ref["ascii"]) >= 8
    assert len(res_ref["braille"]) >= 4
    assert set(res_ref["canvas_frame"].keys()) == {"center_mm", "normal", "e1", "e2", "radius_mm"}
    assert png_ref.is_file()
    img = np.asarray(Image.open(png_ref).convert("RGB"))
    assert img.ndim == 3 and img.shape[2] == 3
    assert img.std() > 15.0
    # MCP image autodiscovery compatibility
    discovered = images_for_result(res_ref)
    assert len(discovered) == 1 and discovered[0]["mime_type"] == "image/png"

    # B. Reference-free zero-shrinkage Taubin/biharmonic curved baseline mode
    res_self = pmicro.stm_scan(
        grooved_cyl, center=center, radius=0.014, grid_res=48,
        reference_mesh=None, out_png=png_self,
    )
    assert res_self["baseline_mode"] == "taubin_biharmonic"
    assert 1.65 <= res_self["groove_depth_mm"] <= 2.35, f"got {res_self['groove_depth_mm']}"
    assert png_self.is_file()

    # C. Smooth ungrooved curved cylinder must read near-zero relief & high smoothness
    res_smooth = pmicro.stm_scan(base_cyl, center=center, radius=0.014, grid_res=48)
    assert res_smooth["groove_depth_mm"] < 0.15
    assert res_smooth["ridge_height_mm"] < 0.15
    assert res_smooth["smoothness_score"] > 85.0
    # Cylinder mean curvature H = 1/(2R) = 1/60 = 0.0167 1/mm
    assert 0.010 <= res_smooth["mean_curvature_p95_inv_mm"] <= 0.028


def test_stm_scan_auto_center_on_sphere():
    """STM scan with center=None auto-selects a valid surface point on a sphere."""
    sph = P.sphere(0.025, segments=64, rings=32)
    res = pmicro.stm_scan(sph, center=None, radius=0.010, grid_res=36)
    assert res["ok"] is True
    assert res["smoothness_score"] > 85.0
    # Sphere H = 1/R = 1/25 = 0.04 1/mm
    assert 0.030 <= res["mean_curvature_p95_inv_mm"] <= 0.055


# --------------------------------------------------------------------------- #
# 2. 3D Laser Line Profilometer & Curvature Comb
# --------------------------------------------------------------------------- #

def test_laser_profile_smooth_sphere_vs_box_and_ripple(tmp_path):
    """Smooth sphere has fairness > 85 and kappa=1/R; box detects 4x 90-deg G1 breaks."""
    r_m = 0.025
    sph = P.sphere(r_m, segments=64, rings=32)
    png_sph = tmp_path / "laser_sphere.png"

    res_sph = pmicro.laser_profile(sph, origin=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), out_png=png_sph)
    assert res_sph["ok"] is True
    assert res_sph["n_polylines"] == 1
    assert res_sph["g1_break_count"] == 0
    assert res_sph["fairness_score"] > 85.0, f"sphere fairness={res_sph['fairness_score']}"
    expected_k = 1.0 / (r_m * 1000.0)  # 0.04 1/mm
    assert abs(res_sph["curvature_inv_mm"]["abs_median"] - expected_k) < 0.004
    assert abs(res_sph["curvature_inv_mm"]["radius_median_mm"] - 25.0) < 1.5
    assert png_sph.is_file()
    assert np.asarray(Image.open(png_sph)).std() > 10.0
    assert len(images_for_result(res_sph)) == 1

    # Also test meridian cut (y=0, hits exact UV sphere meridian vertices -> Simulation of Simplicity!)
    res_mer = pmicro.laser_profile(sph, origin=(0.0, 0.0, 0.0), normal=(0.0, 1.0, 0.0))
    assert res_mer["n_polylines"] == 1
    assert res_mer["g1_break_count"] == 0
    assert res_mer["fairness_score"] > 85.0

    # Faceted / kinked box: must detect 4 exact ~90-deg G1 breaks
    bx = P.box((0.040, 0.040, 0.040))
    png_box = tmp_path / "laser_box.png"
    res_box = pmicro.laser_profile(bx, origin=(0.0, 0.0, 0.0), normal=(0.0, 1.0, 0.0), out_png=png_box)
    assert res_box["n_polylines"] == 1
    assert res_box["g1_break_count"] == 4
    for br in res_box["g1_breaks"]:
        assert abs(br["angle_deg"] - 90.0) < 2.0
    assert res_box["fairness_score"] < 65.0
    assert res_box["fairness_score"] < res_sph["fairness_score"] - 25.0
    assert png_box.is_file()

    # Rippled cylinder: must exhibit high ripple_rms and lower fairness than smooth cylinder
    smooth_cyl = P.cylinder(0.025, 0.040, segments=96)
    rippled_cyl = _make_rippled_cylinder(0.025, 0.040, amp_m=0.0008, freq=16, n_theta=128)
    res_sc = pmicro.laser_profile(smooth_cyl, origin=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
    res_rc = pmicro.laser_profile(rippled_cyl, origin=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
    assert res_sc["fairness_score"] > 90.0
    assert res_rc["ripple_rms"] > res_sc["ripple_rms"] * 5.0 + 0.005
    assert res_rc["fairness_score"] < res_sc["fairness_score"] - 10.0


def test_laser_profile_roi_clip():
    """ROI clipping slices only the localized arc inside the ROI sphere."""
    sph = P.sphere(0.025, segments=64, rings=32)
    full = pmicro.laser_profile(sph, origin=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
    clipped = pmicro.laser_profile(
        sph, origin=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0),
        roi_center=(0.025, 0.0, 0.0), roi_radius=0.012,
    )
    assert clipped["n_polylines"] >= 1
    assert clipped["total_arc_length_mm"] < full["total_arc_length_mm"] * 0.45
    assert clipped["g1_break_count"] == 0


# --------------------------------------------------------------------------- #
# 3. 50ms Headless Optical Scanner
# --------------------------------------------------------------------------- #

def test_optical_scan_matcap_zebra_curvature_deviation(tmp_path):
    """Headless optical scanner renders crisp MatCap, Zebra, Curvature & Deviation PNGs fast."""
    base_cyl, grooved_cyl = _make_grooved_cylinder(
        radius_m=0.030, height_m=0.060, groove_depth_m=0.002, groove_width_m=0.005,
        n_theta=64, n_z=32,
    )
    t0 = time.perf_counter()
    res = pmicro.optical_scan(
        grooved_cyl,
        views=("iso", "front"),
        modes=("matcap", "zebra", "curvature"),
        res=384,
        outdir=tmp_path,
        zebra_freq=10.0,
    )
    elapsed_s = time.perf_counter() - t0

    assert res["ok"] is True
    assert len(res["images"]) == 6
    assert elapsed_s < 1.5, f"optical_scan too slow: {elapsed_s:.3f}s"

    # Verify every rendered PNG is crisp, exact 384x384, non-blank
    for rec in res["images"]:
        p = Path(rec["abs_path"])
        assert p.is_file()
        arr = np.asarray(Image.open(p).convert("RGB"))
        assert arr.shape == (384, 384, 3)
        assert arr.std() > 15.0, f"{rec['view']}/{rec['mode']} looks blank (std={arr.std():.2f})"
        if rec["mode"] == "zebra":
            # Class-A zebra must have strong bright AND dark reflection bands
            lum = arr.mean(axis=2)
            assert lum.max() > 210.0
            assert lum.min() < 55.0

    # MCP images_for_result autodiscovery
    mcp_imgs = images_for_result(res, max_images=6)
    assert len(mcp_imgs) == 6

    # Deviation mode with reference_mesh
    res_dev = pmicro.optical_scan(
        grooved_cyl, views=("right",), modes=("deviation",),
        res=256, outdir=tmp_path / "dev", reference_mesh=base_cyl,
        roi_center=(0.030, 0.0, 0.0), roi_radius=0.015,
    )
    assert res_dev["ok"] is True
    assert len(res_dev["images"]) == 1
    assert res_dev["stats"]["deviation_mm"]["min_mm"] < -1.8

    # Deviation mode without reference_mesh must raise honest AttaError
    with pytest.raises(AttaError) as exc_info:
        pmicro.optical_scan(grooved_cyl, views=("front",), modes=("deviation",))
    assert exc_info.value.code == "missing_reference_mesh"


# --------------------------------------------------------------------------- #
# 4. 2.5D Surface Sculpting Canvas & Round-Trip Verification
# --------------------------------------------------------------------------- #

def test_rasterize_2d_strokes_all_ops_and_loader(tmp_path):
    """All declarative 2D vector stroke ops and PNG/VDM loaders work cleanly & deterministically."""
    strokes = [
        {"op": "line", "a": [-12, 0], "b": [12, 0], "width_mm": 4.0, "depth": -1.0, "profile": "v"},
        {"op": "polyline", "points": [[-8, -8], [0, -5], [8, -8]], "width_mm": 2.5, "depth": -0.6, "profile": "u"},
        {"op": "arc", "center": [0, 6], "radius_mm": 4.0, "start_deg": 0, "end_deg": 180, "width_mm": 2.0, "depth": 0.5, "profile": "round"},
        {"op": "circle", "center": [-8, 8], "radius_mm": 3.0, "depth": 0.8, "softness": 0.25},
        {"op": "circle", "center": [8, 8], "radius_mm": 3.0, "ring_width_mm": 1.2, "depth": 0.7},
        {"op": "rect", "center": [0, 10], "size_mm": [5.0, 3.0], "angle_deg": 25.0, "round_mm": 0.6, "depth": 0.5},
        {"op": "polygon", "points": [[-10, -2], [-7, -2], [-8.5, 2]], "depth": -0.5, "softness": 0.2},
        {"op": "noise", "kind": "fbm", "scale_mm": 5.0, "depth": 0.15, "seed": 42},
        {"op": "noise", "kind": "ridged", "scale_mm": 6.0, "depth": 0.10, "seed": 7},
        {"op": "noise", "kind": "worley", "scale_mm": 4.0, "depth": 0.10, "seed": 9},
    ]
    h1 = canvas2d.rasterize_2d_strokes(strokes, res=128, radius_mm=16.0)
    h2 = canvas2d.rasterize_2d_strokes(strokes, res=128, radius_mm=16.0)
    assert h1.shape == (128, 128) and h1.dtype == np.float32
    assert np.array_equal(h1, h2), "rasterize_2d_strokes must be deterministic"
    assert float(h1.min()) >= -1.0 and float(h1.max()) <= 1.0
    assert float(h1.min()) < -0.5 and float(h1.max()) > 0.3

    # PNG heightmap round-trip via load_heightmap_or_vdm
    png_h = tmp_path / "height.png"
    u8 = np.clip((h1 * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(u8, mode="L").save(png_h)
    loaded, is_vdm = canvas2d.load_heightmap_or_vdm(png_h)
    assert not is_vdm and loaded.shape == (128, 128)
    assert float(np.abs(loaded - h1).max()) < 0.02

    # RGB VDM PNG load
    png_vdm = tmp_path / "vdm.png"
    vdm_u8 = np.zeros((64, 64, 3), dtype=np.uint8)
    vdm_u8[..., 0] = 255  # +1 along t_u
    vdm_u8[..., 1] = 128  # ~0 along t_v
    vdm_u8[..., 2] = 200  # positive along n
    Image.fromarray(vdm_u8, mode="RGB").save(png_vdm)
    vdm_arr, is_vdm2 = canvas2d.load_heightmap_or_vdm(png_vdm, vdm=True)
    assert is_vdm2 is True and vdm_arr.shape == (64, 64, 3)
    assert float(vdm_arr[..., 0].mean()) > 0.95

    # Unknown stroke op must raise AttaError
    with pytest.raises(AttaError) as exc_info:
        canvas2d.rasterize_2d_strokes([{"op": "magic_wand"}], res=64, radius_mm=10.0)
    assert exc_info.value.code == "bad_stroke"


def test_canvas2d_curved_roundtrip_and_freeze_ports(tmp_path):
    """Full loop: export_stm_canvas -> strokes -> apply_canvas_to_mesh -> stm_scan + ZERO port drift."""
    cyl = P.cylinder(0.025, 0.060, segments=64, caps=True)
    assert M.topology(cyl)["closed"]

    center = (0.025, 0.0, 0.0)
    radius_m = 0.015

    # Place a frozen mounting port on the upper half of the STM stage (z = +8mm on the +X surface)
    freeze_port = {
        "name": "mount_boss",
        "origin": [0.025, 0.0, 0.008],
        "axis": [1.0, 0.0, 0.0],
        "radius": 0.0045,   # 4.5 mm keepout radius
        "height": 0.010,
        "falloff": 0.002,
    }

    guide_png = tmp_path / "stm_guide.png"
    exported = canvas2d.export_stm_canvas(
        cyl, center=center, radius=radius_m, res=256,
        out_png=guide_png, freeze_ports=[freeze_port],
    )
    assert exported["ok"] is True
    assert guide_png.is_file()
    guide_rgb = np.asarray(Image.open(guide_png).convert("RGB"))
    assert guide_rgb.shape == (256, 256, 3)
    # Red keepout overlay must appear on the guide canvas
    red_dom = (guide_rgb[..., 0].astype(int) - guide_rgb[..., 2].astype(int)) > 45
    assert int(red_dom.sum()) > 100
    spec = exported["canvas_spec"]
    assert len(spec["freeze_regions_2d"]) == 1
    assert len(images_for_result(exported)) == 1

    # Draw a deep 2.0mm vertical groove crossing BOTH the free center (v=-6..+2mm)
    # AND straight through the frozen port (v=+8mm)!
    strokes = [
        {"op": "line", "a": [0.0, -10.0], "b": [0.0, 11.0],
         "width_mm": 4.5, "depth": -1.0, "profile": "u"},
    ]
    sculpted, report = canvas2d.apply_canvas_to_mesh(
        cyl, spec, strokes,
        depth_mm=2.0, mode="mesh", max_edge_mm=1.2,
        freeze_ports=[freeze_port], edge_falloff=0.15,
    )

    # 1. Strictly watertight crack-free manifold topology!
    topo = M.topology(sculpted)
    assert report["ok"] is True
    assert report["watertight"] is True
    assert topo["closed"] is True
    assert topo["boundary_edges"] == 0
    assert topo["non_manifold_edges"] == 0
    assert topo["inconsistent_winding_edges"] == 0
    assert report["roi_verts_refined"] > 100
    assert report["port_protected_verts"] > 5

    # 2. ZERO displacement inside the frozen port keepout zone!
    port_mask_strict = canvas2d.evaluate_freeze_mask(sculpted.verts, [freeze_port])
    inside_port = port_mask_strict >= 1.0 - 1e-9
    assert int(inside_port.sum()) > 5
    # Distance from every vertex inside the frozen port to the original base cylinder must be ~0!
    cl_port = pmicro.closest_points_on_mesh(sculpted.verts[inside_port], cyl)
    max_port_drift_mm = float(cl_port["distances"].max()) * 1000.0
    assert max_port_drift_mm < 0.05, f"frozen port drifted by {max_port_drift_mm:.4f} mm!"

    # Also verify original vertices inside the port did NOT move by even 1e-12 m
    orig_nv = len(cyl.verts)
    orig_in_port = canvas2d.evaluate_freeze_mask(cyl.verts, [freeze_port]) >= 1.0 - 1e-9
    if orig_in_port.any():
        max_orig_move = float(np.linalg.norm(
            sculpted.verts[:orig_nv][orig_in_port] - cyl.verts[orig_in_port], axis=1
        ).max())
        assert max_orig_move == 0.0

    # 3. Round-trip STM measurement confirms ~2.0 mm groove depth on the curved cylinder!
    stm_check_ref = pmicro.stm_scan(
        sculpted, center=(0.025, 0.0, -0.002), radius=0.012, grid_res=48,
        reference_mesh=cyl,
    )
    assert 1.70 <= stm_check_ref["groove_depth_mm"] <= 2.25, (
        f"round-trip groove_depth_mm={stm_check_ref['groove_depth_mm']}"
    )

    stm_check_self = pmicro.stm_scan(
        sculpted, center=(0.025, 0.0, -0.002), radius=0.012, grid_res=48,
        reference_mesh=None,
    )
    assert 1.50 <= stm_check_self["groove_depth_mm"] <= 2.45, (
        f"self-baseline groove_depth_mm={stm_check_self['groove_depth_mm']}"
    )


def test_canvas2d_vdm_tangent_displacement_and_error_paths(monkeypatch):
    """RGB VDM applies tangent-space overhang displacement and keeps mesh watertight."""
    import sys

    sph = P.sphere(0.025, segments=48, rings=24)
    exp = canvas2d.export_stm_canvas(sph, center=(0.025, 0.0, 0.0), radius=0.010, res=64)

    # Create a localized Gaussian VDM with both tangential (+u) and normal (+n) displacement
    lin = np.linspace(-1.0, 1.0, 64, dtype=np.float32)
    uu, vv = np.meshgrid(lin, -lin)
    gauss = np.exp(-6.0 * (uu * uu + vv * vv)).astype(np.float32)
    vdm_arr = np.zeros((64, 64, 3), dtype=np.float32)
    vdm_arr[..., 0] = 0.6 * gauss   # tangential shear along t_u
    vdm_arr[..., 2] = 0.9 * gauss   # outward normal lift

    sculpted, rep = canvas2d.apply_canvas_to_mesh(
        sph, exp["canvas_spec"], vdm_arr,
        depth_mm=2.0, mode="mesh", vdm=True, max_edge_mm=1.2,
    )
    assert rep["vdm"] is True
    assert rep["watertight"] is True
    assert M.topology(sculpted)["closed"] is True
    assert rep["max_disp_mm"] > 1.2

    # Coarse 12-triangle box: STM covers full circular stage and Red-Green subdiv refines locally
    bx = P.box((0.06, 0.06, 0.06))
    stm_bx = pmicro.stm_scan(bx, center=(0.03, 0.0, 0.0), radius=0.015, grid_res=32)
    assert stm_bx["coverage"] > 0.72
    assert stm_bx["smoothness_score"] > 99.0
    exp_bx = canvas2d.export_stm_canvas(bx, center=(0.03, 0.0, 0.0), radius=0.015, res=128)
    sc_bx, rep_bx = canvas2d.apply_canvas_to_mesh(
        bx, exp_bx["canvas_spec"],
        [{"op": "circle", "center": [0, 0], "radius_mm": 5.0, "depth": -1.0, "softness": 0.25}],
        depth_mm=2.0, max_edge_mm=1.5,
    )
    assert rep_bx["watertight"] is True
    assert M.topology(sc_bx)["closed"] is True
    stm_dimple = pmicro.stm_scan(sc_bx, center=(0.03, 0.0, 0.0), radius=0.014)
    assert 1.75 <= stm_dimple["groove_depth_mm"] <= 2.25

    # Torus saddle + outer convex curvature smoothness check
    tor = P.torus(0.035, 0.012, seg_major=64, seg_minor=32)
    r_tor_in = pmicro.stm_scan(tor, center=(0.023, 0.0, 0.0), radius=0.006, grid_res=32)
    assert r_tor_in["smoothness_score"] > 90.0

    # mode='sdf' gracefully raises AttaError('sculpt_unavailable') when atta.sculpt is absent
    monkeypatch.setitem(sys.modules, "atta.sculpt", None)
    with pytest.raises(AttaError) as exc_sdf:
        canvas2d.apply_canvas_to_mesh(sph, exp["canvas_spec"], vdm_arr, mode="sdf", vdm=True)
    assert exc_sdf.value.code == "sculpt_unavailable"

    # Verify bad mode raises AttaError
    with pytest.raises(AttaError):
        canvas2d.apply_canvas_to_mesh(sph, exp["canvas_spec"], vdm_arr, mode="bogus")

    # Verify empty mesh raises AttaError in micro probes
    empty = M.Mesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64))
    with pytest.raises(AttaError):
        pmicro.stm_scan(empty)
    with pytest.raises(AttaError):
        pmicro.laser_profile(empty)
    with pytest.raises(AttaError):
        pmicro.optical_scan(empty)
