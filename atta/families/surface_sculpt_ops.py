# -*- coding: utf-8 -*-
"""Atta 1.3.2beta Surface & Sculpt Feature-Graph Ops.

Registers 7 blank-slate pure geometry ops (0 built-in recipes) bridging
true Quad SubD, smooth spline surfaces, 2D-to-3D curve networks, Scheme 4
local ROI sparse SDF sculpting, and 2.5D STM canvas sculpting directly into
Spec v3 ``graph`` DAGs:

* ``subd_cage`` — Quad/N-gon control cage + DeRose semi-sharp creases -> smooth solid
* ``loft_spline`` — Longitudinal spline loft with optional 3D guide rails
* ``curve_network`` — 2D multi-view blueprint curves or 3D curve network -> smooth surface/solid
* ``stitch_patches`` — Multi-patch boundary seam stitching + G1 seam telemetry
* ``sculpt_field`` — Scheme 4 local ROI sparse narrow-band SDF + Hermite QEF Dual Contouring
* ``canvas_sculpt`` — 2.5D STM tangent-space heightmap / vector-stroke / VDM sculpting
* ``surface_displace`` — Adaptive ROI mesh-domain procedural micro-relief with port freeze

Public Spec v3 arguments are in model units (default **mm**) and **degrees**;
prepare functions convert lengths to **metres** exactly once at the boundary.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..errors import AttaError
from ..features import register_op
from ..mesh import Mesh, oriented

__all__ = []


def _need_mesh(meshes, op: str, path: str) -> Mesh:
    if not meshes:
        raise AttaError("bad_arg", f"{op} needs an input mesh",
                        path=path + ".inputs", fix='pass inputs=["<id>"]')
    return meshes[0]


def _scale_ports(raw_ports, scale: float, path: str) -> list[dict[str, Any]]:
    out = []
    for i, p in enumerate(raw_ports or []):
        if not isinstance(p, dict):
            raise AttaError("bad_arg", f"freeze_ports[{i}] must be an object",
                            path=f"{path}.freeze_ports[{i}]",
                            fix='pass {"origin":[x,y,z],"axis":[0,0,1],"radius":r,"height":h}')
        item = {
            "id": str(p.get("id") or f"port_{i}"),
            "origin": [float(v) * scale for v in p.get("origin", [0, 0, 0])],
            "axis": [float(v) for v in p.get("axis", [0, 0, 1])],
            "radius": float(p.get("radius", 5.0)) * scale,
            "height": float(p.get("height", float(p.get("radius", 5.0)) * 2.0)) * scale,
        }
        if "falloff" in p and p["falloff"] is not None:
            item["falloff"] = float(p["falloff"]) * scale
        out.append(item)
    return out


def _scale_boxes(raw_boxes, scale: float, path: str) -> list[dict[str, Any]]:
    out = []
    for i, b in enumerate(raw_boxes or []):
        item = {
            "min": [float(v) * scale for v in b["min"]],
            "max": [float(v) * scale for v in b["max"]],
        }
        if "falloff" in b and b["falloff"] is not None:
            item["falloff"] = float(b["falloff"]) * scale
        out.append(item)
    return out


def _scale_paint_region(region, scale, path):
    """Scale nested and inline predicates once, preserving directions and labels."""
    out = dict(region)
    for key, value in region.items():
        if value is None:
            continue
        if isinstance(value, dict):
            out[key] = _scale_paint_region(value, scale, f"{path}.{key}")
        elif key in ("radius", "height", "falloff", "center", "size", "points",
                     "min", "max", "bbox", "box", "z_range"):
            try:
                out[key] = (np.asarray(value, dtype=np.float64) * scale).tolist()
            except (ValueError, TypeError, OverflowError) as exc:
                raise AttaError("bad_arg", f"invalid paint region {key}", path=f"{path}.{key}") from exc
    return out


def _scale_sculpt_op(op_raw: dict[str, Any], scale: float, path: str) -> dict[str, Any]:
    """Scale length fields of one declarative sculpt op from model units to metres."""
    if not isinstance(op_raw, dict) or not op_raw.get("op"):
        raise AttaError("bad_arg", "each sculpt op requires an 'op' name",
                        path=path, fix='use {"op":"curve_carve",...}')
    out = dict(op_raw)
    if str(out["op"]).lower() in ("paint_tag", "tag_region"):
        return _scale_paint_region(out, scale, path)
    # The documented WP8 `distance` is already in metres. Use the explicit
    # model-unit key to scale signed offsets without re-scaling legacy specs.
    if out.get("distance_mm") is not None and out["op"] == "morph_offset":
        out["distance"] = float(out.pop("distance_mm")) * scale
    scalar_len_keys = (
        "blend", "k", "smooth_radius", "width", "depth", "radius", "strength",
        "amplitude", "wavelength", "height", "major_radius", "minor_radius",
        "r_bottom", "r_top", "round", "size_u", "size_v", "tile_size",
        "normal_depth", "falloff",
    )
    vec3_len_keys = ("center", "origin", "a", "b", "size", "radii")
    for k in scalar_len_keys:
        if k in out and out[k] is not None:
            out[k] = float(out[k]) * scale
    for k in vec3_len_keys:
        if k in out and out[k] is not None:
            out[k] = [float(v) * scale for v in out[k]]
    if "points" in out and out["points"] is not None:
        out["points"] = [[float(v) * scale for v in pt] for pt in out["points"]]
    if "bbox" in out and out["bbox"] is not None:
        out["bbox"] = [[float(v) * scale for v in corner] for corner in out["bbox"]]
    if isinstance(out.get("target"), dict):
        t = dict(out["target"])
        for k in ("radius", "height", "major_radius", "minor_radius", "r_bottom", "r_top", "round"):
            if k in t and t[k] is not None:
                t[k] = float(t[k]) * scale
        for k in ("center", "a", "b", "size"):
            if k in t and t[k] is not None:
                t[k] = [float(v) * scale for v in t[k]]
        out["target"] = t
    if isinstance(out.get("mask"), dict):
        m = dict(out["mask"])
        for k in ("radius", "falloff"):
            if k in m and m[k] is not None:
                m[k] = float(m[k]) * scale
        if "center" in m and m["center"] is not None:
            m["center"] = [float(v) * scale for v in m["center"]]
        if "bbox" in m and m["bbox"] is not None:
            m["bbox"] = [[float(v) * scale for v in c] for c in m["bbox"]]
        if isinstance(m.get("sphere"), dict):
            sp = dict(m["sphere"])
            sp["center"] = [float(v) * scale for v in sp["center"]]
            sp["radius"] = float(sp["radius"]) * scale
            if "falloff" in sp and sp["falloff"] is not None:
                sp["falloff"] = float(sp["falloff"]) * scale
            m["sphere"] = sp
        out["mask"] = m
    return out


# ---------------------------------------------------------------- 1. subd_cage

def _subd_cage_op(*, verts, faces, creases=None, vertex_creases=None,
                  levels=2, crease_angle_deg=None, face_tags=None,
                  compute_uv=True) -> Mesh:
    from ..quadmesh import QuadMesh
    from ..subdiv import catmull_clark_quad

    qm = QuadMesh(
        verts=np.asarray(verts, dtype=np.float64),
        faces=[tuple(int(i) for i in f) for f in faces],
        creases=creases or {},
        vertex_creases=vertex_creases or {},
        face_tags=list(face_tags) if face_tags is not None else None,
        meta={"kind": "subd_cage"},
    )
    if levels > 0:
        qm = catmull_clark_quad(qm, levels=int(levels), crease_angle_deg=crease_angle_deg)
    if compute_uv and qm.uvs is None:
        qm = qm.compute_box_uv()
    mesh = oriented(qm.to_tri_mesh(keep_quad_meta=True))
    mesh.meta["op"] = "subd_cage"
    mesh.meta["levels"] = int(levels)
    mesh.meta["_quadmesh"] = qm
    return mesh


def _subd_cage_prepare(args, scale, path):
    raw_v = args.get("verts")
    raw_f = args.get("faces")
    if raw_v is None or raw_f is None:
        raise AttaError("bad_arg", "subd_cage requires verts and faces",
                        path=path + ".args",
                        fix='pass verts=[[x,y,z],...] and faces=[[i,j,k,l],...]')
    verts = np.asarray(raw_v, dtype=np.float64) * float(scale)
    if verts.ndim != 2 or verts.shape[1] != 3 or len(verts) < 4:
        raise AttaError("bad_arg", "subd_cage.verts must be (N>=4, 3)",
                        path=path + ".args.verts", fix="pass at least 4 3D vertices in mm")
    faces = [[int(i) for i in f] for f in raw_f]
    if not faces or any(len(f) < 3 for f in faces):
        raise AttaError("bad_arg", "every subd_cage face needs >= 3 vertex indices",
                        path=path + ".args.faces", fix="pass quad or polygon index loops")
    creases = {}
    for row in (args.get("creases") or []):
        if len(row) == 2:
            a, b, w = int(row[0]), int(row[1]), 10.0
        elif len(row) >= 3:
            a, b, w = int(row[0]), int(row[1]), float(row[2])
        else:
            raise AttaError("bad_arg", "each crease must be [u, v] or [u, v, weight]",
                            path=path + ".args.creases", fix="pass [[0, 1, 2.5], ...]")
        creases[(min(a, b), max(a, b))] = w
    vcreases = {}
    raw_vc = args.get("vertex_creases")
    if isinstance(raw_vc, dict):
        vcreases = {int(k): float(v) for k, v in raw_vc.items()}
    elif isinstance(raw_vc, list):
        for row in raw_vc:
            if isinstance(row, (list, tuple)) and len(row) >= 2:
                vcreases[int(row[0])] = float(row[1])
            else:
                vcreases[int(row)] = 10.0
    levels = int(round(float(args.get("levels", 2))))
    if not 0 <= levels <= 5:
        raise AttaError("bad_arg", "subd_cage.levels must be in 0..5",
                        path=path + ".args.levels", fix="use levels in 1..4")
    c_ang = args.get("crease_angle_deg")
    return {
        "verts": verts,
        "faces": faces,
        "creases": creases,
        "vertex_creases": vcreases,
        "levels": levels,
        "crease_angle_deg": float(c_ang) if c_ang is not None else None,
        "face_tags": args.get("face_tags"),
        "compute_uv": bool(args.get("compute_uv", True)),
    }


# ---------------------------------------------------------------- 2. loft_spline

def _loft_spline_op(*, rings, samples_per_seg=4, closed_ring=True, caps=True,
                    guide_rails=None, tension=0.0) -> Mesh:
    from .. import surfaces as _S

    qm = _S.loft_spline(
        rings,
        samples_per_seg=int(samples_per_seg),
        closed_ring=bool(closed_ring),
        caps=bool(caps),
        guide_rails=guide_rails,
        tension=float(tension),
        return_quad=True,
    )
    mesh = qm.to_tri_mesh(keep_quad_meta=True)
    if closed_ring and caps:
        mesh = oriented(mesh)
    mesh.meta["op"] = "loft_spline"
    mesh.meta["_quadmesh"] = qm
    return mesh


def _loft_spline_prepare(args, scale, path):
    raw_rings = args.get("rings")
    if not isinstance(raw_rings, (list, tuple)) or len(raw_rings) < 2:
        raise AttaError("bad_arg", "loft_spline needs >= 2 rings",
                        path=path + ".args.rings", fix="pass at least two 3D section rings")
    rings = [np.asarray(r, dtype=np.float64) * float(scale) for r in raw_rings]
    rails = args.get("guide_rails")
    if rails is not None:
        rails = [np.asarray(c, dtype=np.float64) * float(scale) for c in rails]
    sps = int(round(float(args.get("samples_per_seg", 4))))
    if not 1 <= sps <= 32:
        raise AttaError("bad_arg", "samples_per_seg must be in 1..32",
                        path=path + ".args.samples_per_seg", fix="use samples_per_seg=4")
    return {
        "rings": rings,
        "samples_per_seg": sps,
        "closed_ring": bool(args.get("closed_ring", True)),
        "caps": bool(args.get("caps", True)),
        "guide_rails": rails,
        "tension": float(args.get("tension", 0.0)),
    }


# ---------------------------------------------------------------- 3. curve_network

def _curve_network_op(*, views=None, u_curves=None, v_curves=None,
                      u_samples=32, v_samples=32, thickness=0.0) -> Mesh:
    from .. import surfaces as _S

    out = _S.curve_network_surface(
        views=views,
        u_curves=u_curves,
        v_curves=v_curves,
        u_samples=int(u_samples),
        v_samples=int(v_samples),
        thickness=float(thickness),
        return_quad=False,
    )
    out.meta["op"] = "curve_network"
    return out


def _curve_network_prepare(args, scale, path):
    s = float(scale)
    views = args.get("views")
    scaled_views = None
    if views is not None:
        scaled_views = {}
        for vname, vobj in views.items():
            if isinstance(vobj, dict):
                scaled_views[vname] = {
                    k: (np.asarray(val, dtype=np.float64) * s).tolist()
                    for k, val in vobj.items()
                }
            else:
                scaled_views[vname] = (np.asarray(vobj, dtype=np.float64) * s).tolist()
    u_c = args.get("u_curves")
    v_c = args.get("v_curves")
    if scaled_views is None and (u_c is None or v_c is None):
        raise AttaError("bad_arg", "curve_network needs views or both u_curves and v_curves",
                        path=path + ".args",
                        fix='pass views={"front":{...},"top":{...}} or u_curves/v_curves')
    return {
        "views": scaled_views,
        "u_curves": ([np.asarray(c, dtype=np.float64) * s for c in u_c] if u_c is not None else None),
        "v_curves": ([np.asarray(c, dtype=np.float64) * s for c in v_c] if v_c is not None else None),
        "u_samples": max(4, min(256, int(round(float(args.get("u_samples", 32)))))),
        "v_samples": max(4, min(256, int(round(float(args.get("v_samples", 32)))))),
        "thickness": max(0.0, float(args.get("thickness", 0.0))) * s,
    }


# ---------------------------------------------------------------- 4. stitch_patches

def _stitch_patches_op(*, meshes, tol=1e-5, g1_angle_tol_deg=5.0) -> Mesh:
    from .. import nurbs as _N

    if not meshes or len(meshes) < 2:
        raise AttaError("bad_arg", "stitch_patches needs >= 2 input patch meshes",
                        path="inputs", fix='pass inputs=["patch_a", "patch_b", ...]')
    mesh, report = _N.stitch_nurbs_patches(
        meshes, tol=float(tol), g1_angle_tol_deg=float(g1_angle_tol_deg)
    )
    mesh.meta["op"] = "stitch_patches"
    mesh.meta["stitch"] = report
    return mesh


def _stitch_patches_prepare(args, scale, path):
    tol = float(args.get("tol", 0.05)) * float(scale)
    if tol <= 0.0:
        raise AttaError("bad_arg", "stitch_patches.tol must be > 0",
                        path=path + ".args.tol", fix="use tol=0.05 (mm)")
    return {
        "tol": tol,
        "g1_angle_tol_deg": float(args.get("g1_angle_tol_deg", 5.0)),
    }


# ---------------------------------------------------------------- 5. sculpt_field

def _sculpt_field_op(*, meshes, ops, voxel_size=None, roi_bbox=None,
                     freeze_ports=None, freeze_boxes=None, freeze_spheres=None, qef_lambda=0.05,
                     sharp_angle_deg=35.0, clamp_margin=0.0,
                     post_smooth_iters=2, reproject_sdf=False, base_tag=None,
                     band_voxels=3, max_bricks=16000, reuse_sdf=True,
                     mirror_x=False, mirror_y=False) -> Mesh:
    from .. import sculpt as _SC

    base = _need_mesh(meshes, "sculpt_field", "sculpt_field")
    extra_meshes = {f"input_{i}": m for i, m in enumerate(meshes)}
    res = _SC.sculpt_mesh_roi(
        base,
        ops,
        voxel_size=voxel_size,
        roi_bbox=roi_bbox,
        freeze_ports=freeze_ports,
        freeze_boxes=freeze_boxes,
        freeze_spheres=freeze_spheres,
        qef_lambda=float(qef_lambda),
        sharp_angle_deg=float(sharp_angle_deg),
        clamp_margin=float(clamp_margin),
        post_smooth_iters=int(post_smooth_iters),
        reproject_sdf=bool(reproject_sdf),
        base_tag=base_tag,
        band_voxels=int(band_voxels),
        max_bricks=int(max_bricks),
        input_meshes=extra_meshes,
        reuse_sdf=reuse_sdf,
        mirror_x=mirror_x,
        mirror_y=mirror_y,
    )
    return res["mesh"]


def _sculpt_field_prepare(args, scale, path):
    s = float(scale)
    raw_ops = args.get("ops")
    if not isinstance(raw_ops, list) or not raw_ops:
        raise AttaError("bad_arg", "sculpt_field requires a non-empty ops list",
                        path=path + ".args.ops",
                        fix='pass ops=[{"op":"curve_carve",...}]')
    ops = [_scale_sculpt_op(o, s, f"{path}.args.ops[{i}]") for i, o in enumerate(raw_ops)]
    voxel = args.get("voxel_size", args.get("voxel_size_mm"))
    vs = float(voxel) * s if voxel is not None else None
    roi = None
    if args.get("roi_bbox") is not None:
        roi = [[float(v) * s for v in corner] for corner in args["roi_bbox"]]
    return {
        "ops": ops,
        "voxel_size": vs,
        "roi_bbox": roi,
        "freeze_ports": _scale_ports(args.get("freeze_ports"), s, path + ".args"),
        "freeze_boxes": _scale_boxes(args.get("freeze_boxes"), s, path + ".args"),
        "freeze_spheres": [_scale_paint_region(sphere, s, f"{path}.args.freeze_spheres[{i}]")
                           for i, sphere in enumerate(args.get("freeze_spheres") or [])],
        "qef_lambda": float(args.get("qef_lambda", 0.05)),
        "sharp_angle_deg": float(args.get("sharp_angle_deg", 35.0)),
        "clamp_margin": float(args.get("clamp_margin", 0.0)),
        "post_smooth_iters": max(0, min(10, int(args.get("post_smooth_iters", 2)))),
        "reproject_sdf": bool(args.get("reproject_sdf", False)),
        "base_tag": args.get("base_tag"),
        "band_voxels": int(args.get("band_voxels", 3)),
        "max_bricks": int(args.get("max_bricks", 16000)),
        "reuse_sdf": bool(args.get("reuse_sdf", True)),
        "mirror_x": bool(args.get("mirror_x", False)),
        "mirror_y": bool(args.get("mirror_y", False)),
    }


# ---------------------------------------------------------------- 6. canvas_sculpt

def _canvas_sculpt_op(*, mesh, center=None, radius=0.02, strokes=None,
                      heightmap=None, depth_mm=2.0, mode="mesh", vdm=False,
                      max_edge_mm=None, freeze_ports=None, edge_falloff=0.15,
                      res=128) -> Mesh:
    from .. import canvas2d as _C2D

    exp = _C2D.export_stm_canvas(
        mesh, center=center, radius=float(radius), res=int(res),
        freeze_ports=freeze_ports,
    )
    source = strokes if strokes is not None else heightmap
    if source is None:
        raise AttaError("bad_arg", "canvas_sculpt needs strokes or heightmap",
                        path="args", fix='pass strokes=[{"op":"line",...}] or heightmap')
    out_mesh, rep = _C2D.apply_canvas_to_mesh(
        mesh,
        exp["canvas_spec"],
        source,
        depth_mm=float(depth_mm),
        mode=str(mode),
        vdm=bool(vdm),
        max_edge_mm=max_edge_mm,
        freeze_ports=freeze_ports,
        edge_falloff=float(edge_falloff),
    )
    out_mesh.meta["op"] = "canvas_sculpt"
    out_mesh.meta["canvas_sculpt"] = rep
    return out_mesh


def _canvas_sculpt_prepare(args, scale, path):
    s = float(scale)
    center = ([float(v) * s for v in args["center"]] if args.get("center") is not None else None)
    radius = float(args.get("radius", 20.0)) * s
    depth_mm = float(args.get("depth", args.get("depth_mm", 2.0))) * (s * 1000.0)
    max_edge_mm = (
        float(args["max_edge"]) * (s * 1000.0)
        if args.get("max_edge") is not None else None
    )
    return {
        "center": center,
        "radius": radius,
        "strokes": args.get("strokes"),
        "heightmap": args.get("heightmap"),
        "depth_mm": depth_mm,
        "mode": str(args.get("mode", "mesh")),
        "vdm": bool(args.get("vdm", False)),
        "max_edge_mm": max_edge_mm,
        "freeze_ports": _scale_ports(args.get("freeze_ports"), s, path + ".args"),
        "edge_falloff": float(args.get("edge_falloff", 0.15)),
        "res": max(32, min(512, int(round(float(args.get("res", 128)))))),
    }


# ---------------------------------------------------------------- 7. surface_displace

def _surface_displace_op(*, mesh, pattern="worley", amplitude=0.001,
                         wavelength=0.008, octaves=3, seed=0,
                         center=None, radius=None, max_edge=None,
                         freeze_ports=None) -> Mesh:
    from .. import canvas2d as _C2D

    bb = mesh.bbox()
    diag = float(bb["diag"])
    c = np.asarray(center, dtype=np.float64) if center is not None else np.asarray(bb["center"], dtype=np.float64)
    r = float(radius) if radius is not None else 0.5 * diag
    # Build a synthetic canvas_spec + noise stroke when localized, or direct adaptive displace
    exp = _C2D.export_stm_canvas(mesh, center=c, radius=min(r, 0.45 * diag), res=128,
                                 freeze_ports=freeze_ports)
    strokes = [{
        "op": "noise",
        "kind": str(pattern).lower(),
        "scale_mm": float(wavelength) * 1000.0,
        "depth": 1.0,
        "seed": int(seed),
    }]
    out_mesh, rep = _C2D.apply_canvas_to_mesh(
        mesh,
        exp["canvas_spec"],
        strokes,
        depth_mm=float(amplitude) * 1000.0,
        mode="mesh",
        max_edge_mm=(float(max_edge) * 1000.0 if max_edge is not None else None),
        freeze_ports=freeze_ports,
        edge_falloff=0.18,
    )
    out_mesh.meta["op"] = "surface_displace"
    out_mesh.meta["surface_displace"] = rep
    return out_mesh


def _surface_displace_prepare(args, scale, path):
    s = float(scale)
    pattern = str(args.get("pattern", "worley")).lower()
    if pattern not in ("fbm", "ridged", "worley"):
        raise AttaError("bad_arg", f"unknown displacement pattern {pattern!r}",
                        path=path + ".args.pattern", fix="use fbm, ridged, or worley")
    return {
        "pattern": pattern,
        "amplitude": float(args.get("amplitude", 1.0)) * s,
        "wavelength": max(1e-6, float(args.get("wavelength", 8.0)) * s),
        "octaves": max(1, min(6, int(args.get("octaves", 3)))),
        "seed": int(args.get("seed", 0)),
        "center": ([float(v) * s for v in args["center"]] if args.get("center") is not None else None),
        "radius": (float(args["radius"]) * s if args.get("radius") is not None else None),
        "max_edge": (float(args["max_edge"]) * s if args.get("max_edge") is not None else None),
        "freeze_ports": _scale_ports(args.get("freeze_ports"), s, path + ".args"),
    }


# ---------------------------------------------------------------- registration

def register() -> None:
    _subd_cage_op.prepare = _subd_cage_prepare
    register_op(
        "subd_cage",
        {
            "required": ("verts", "faces"),
            "optional": ("creases", "vertex_creases", "levels",
                         "crease_angle_deg", "face_tags", "compute_uv"),
            "arity": 0,
            "doc": "Quad/N-gon control cage + DeRose-Kass-Truong semi-sharp Catmull-Clark subdivision (mm).",
            "args": {
                "verts": "mat3", "faces": "anything", "creases": "anything",
                "vertex_creases": "anything", "levels": ("int", 0),
                "crease_angle_deg": "number", "face_tags": "anything",
                "compute_uv": "bool",
            },
        },
        _subd_cage_op,
    )

    _loft_spline_op.prepare = _loft_spline_prepare
    register_op(
        "loft_spline",
        {
            "required": ("rings",),
            "optional": ("samples_per_seg", "closed_ring", "caps",
                         "guide_rails", "tension"),
            "arity": 0,
            "doc": "Smooth longitudinal Catmull-Rom/Cardinal spline loft with optional 3D guide rails (mm).",
            "args": {
                "rings": "anything", "samples_per_seg": ("int", 1),
                "closed_ring": "bool", "caps": "bool",
                "guide_rails": "anything", "tension": "number",
            },
        },
        _loft_spline_op,
    )

    _curve_network_op.prepare = _curve_network_prepare
    register_op(
        "curve_network",
        {
            "required": (),
            "optional": ("views", "u_curves", "v_curves", "u_samples",
                         "v_samples", "thickness"),
            "arity": 0,
            "doc": "Reconstruct smooth cubic surface/shell from 2D multi-view blueprints or 3D curve networks (mm).",
            "args": {
                "views": "anything", "u_curves": "anything", "v_curves": "anything",
                "u_samples": ("int", 4), "v_samples": ("int", 4), "thickness": "length",
            },
        },
        _curve_network_op,
    )

    _stitch_patches_op.prepare = _stitch_patches_prepare
    register_op(
        "stitch_patches",
        {
            "required": (),
            "optional": ("tol", "g1_angle_tol_deg"),
            "min_inputs": 2,
            "doc": "Stitch multiple open NURBS/Coons/Gordon patches along shared seams with G1 continuity telemetry.",
            "args": {"tol": "length", "g1_angle_tol_deg": "number"},
        },
        _stitch_patches_op,
    )

    _sculpt_field_op.prepare = _sculpt_field_prepare
    register_op(
        "sculpt_field",
        {
            "required": ("ops",),
            "optional": ("voxel_size", "voxel_size_mm", "roi_bbox", "freeze_ports",
                         "freeze_boxes", "freeze_spheres", "reuse_sdf", "mirror_x", "mirror_y",
                         "qef_lambda", "sharp_angle_deg", "clamp_margin",
                         "post_smooth_iters", "reproject_sdf", "base_tag",
                         "band_voxels", "max_bricks"),
            "min_inputs": 1,
            "doc": "Sparse SDF brushes with direct field reuse, X/Y symmetry, freeze masks "
                   "and Hermite QEF dual contouring. paint_tag or tag_region labels a "
                   "sphere, box, cylinder, curve, normal_dir or z_range without deformation (mm).",
            "args": {
                "ops": "anything", "voxel_size": "length", "voxel_size_mm": "length",
                "roi_bbox": "anything", "freeze_spheres": "anything",
                "reuse_sdf": "bool", "mirror_x": "bool", "mirror_y": "bool",
                "freeze_ports": "anything", "freeze_boxes": "anything",
                "qef_lambda": "number", "sharp_angle_deg": "number",
                "clamp_margin": "number", "post_smooth_iters": ("int", 0),
                "reproject_sdf": "bool", "base_tag": "string",
                "band_voxels": ("int", 2), "max_bricks": ("int", 1),
            },
        },
        _sculpt_field_op,
    )

    _canvas_sculpt_op.prepare = _canvas_sculpt_prepare
    register_op(
        "canvas_sculpt",
        {
            "required": (),
            "optional": ("center", "radius", "strokes", "heightmap", "depth",
                         "depth_mm", "mode", "vdm", "max_edge", "freeze_ports",
                         "edge_falloff", "res"),
            "arity": 1,
            "doc": "2.5D STM surface-conforming sculpting canvas (vector strokes / heightmap / VDM -> 3D, mm).",
            "args": {
                "center": "vec3_free", "radius": "length", "strokes": "anything",
                "heightmap": "anything", "depth": "length", "depth_mm": "number",
                "mode": "enum:mesh|sdf", "vdm": "bool", "max_edge": "length",
                "freeze_ports": "anything", "edge_falloff": "number",
                "res": ("int", 32),
            },
        },
        _canvas_sculpt_op,
    )

    _surface_displace_op.prepare = _surface_displace_prepare
    register_op(
        "surface_displace",
        {
            "required": (),
            "optional": ("pattern", "amplitude", "wavelength", "octaves", "seed",
                         "center", "radius", "max_edge", "freeze_ports"),
            "arity": 1,
            "doc": "Adaptive ROI procedural surface micro-displacement (fbm/ridged/worley) with freeze_ports protection (mm).",
            "args": {
                "pattern": "enum:fbm|ridged|worley", "amplitude": "length",
                "wavelength": "length", "octaves": ("int", 1), "seed": ("int", 0),
                "center": "vec3_free", "radius": "length", "max_edge": "length",
                "freeze_ports": "anything",
            },
        },
        _surface_displace_op,
    )


register()
