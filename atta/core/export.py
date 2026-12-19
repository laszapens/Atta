# -*- coding: utf-8 -*-
"""Blender-free native export engine for Atta v1.3.6 (gauss-core).

Design invariants
-----------------
* Zero Blender dependency for mesh, B-Rep, and 2D drawing deliverables
  (``.glb``, ``.3mf``, ``.stl``, ``.obj``, ``.step``, ``.dxf``, ``.svg_drawing``).
* Zero eager imports of heavy optional packages (``trimesh``, ``scipy``,
  ``build123d``, ``ezdxf``, ``atta.brep``, ``atta.drawing``, ``atta.assembly``,
  ``atta.blender``, ``atta.modules.*``).
* Units discipline: internal ``atta.mesh.Mesh`` coordinates are **metres**;
  glTF/GLB stays in **metres** (Z-up -> glTF Y-up via proper rotation
  ``[x, z, -y]``); STL, OBJ, and 3MF export in **millimetres** (``* 1000``).
* Exactness discipline: STEP is exported strictly from analytic B-Rep graphs
  (``atta.brep`` / OpenCASCADE) — never tessellated into a fake STEP.
* No-Mesh-Bevel Iron Law: checks ``bevel_policy.check_finish_bevel`` and never
  applies generic triangle-mesh beveling.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import re
import tempfile
import time
import zipfile
from collections.abc import Iterable, Mapping
from pathlib import Path, PureWindowsPath
from xml.sax.saxutils import escape as _xml_escape

import numpy as np

from .. import materials as materials_mod
from .. import mesh as mesh_mod
from ..errors import AttaError
from ..version import SCHEMA_DELIVER, VERSION
from . import bevel_policy

__all__ = [
    "NATIVE_MESH_FORMATS",
    "BREP_FORMATS",
    "DRAWING_FORMATS",
    "BLENDER_ONLY_FORMATS",
    "ALL_FORMATS",
    "resolve_pbr_material",
    "delivery_formats",
    "export_stem",
    "export_mesh",
    "export_bundle",
    "export_deliverables",
]

NATIVE_MESH_FORMATS: tuple[str, ...] = ("glb", "3mf", "stl", "obj")
BREP_FORMATS: tuple[str, ...] = ("step",)
DRAWING_FORMATS: tuple[str, ...] = ("dxf", "svg_drawing")
BLENDER_ONLY_FORMATS: tuple[str, ...] = ("blend",)
ALL_FORMATS: tuple[str, ...] = (
    "glb", "3mf", "stl", "obj", "step", "dxf", "svg_drawing", "blend",
    "viewer_html", "bundle",
)

_DEFAULT_RGB = (0.66, 0.62, 0.53)


# ------------------------------------------------------------------ helpers

def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000.0, 2)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_stem(name: str) -> str:
    """Make a single portable file stem for all sibling artifacts and the ZIP."""
    stem = re.sub(r'[\\/:*?"<>|\x00-\x1f]|\.\.+', "_", str(name or "")).strip(" .") or "model"
    return "_" + stem if PureWindowsPath(stem).is_reserved() else stem


def _clamp01(value, default: float) -> float:
    if value is None or isinstance(value, bool):
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    return 0.0 if num < 0.0 else 1.0 if num > 1.0 else num


def resolve_pbr_material(material: object = None) -> dict:
    """Resolve a preset name or inline dict into safe glTF/3MF PBR scalars.

    Unknown preset names fall back cleanly to default PBR factors without
    raising. Colors remain in linear 0..1 (glTF 2.0 native space).
    """
    if (isinstance(material, (Mapping, list, tuple, np.ndarray))
            or isinstance(material, str) and material.startswith("#")):
        from ..appearance import resolve_color_rgba

        raw_name = material.get("name") if isinstance(material, Mapping) else None
        mat_name = str(raw_name).strip() if isinstance(raw_name, str) and raw_name.strip() else "custom"
        try:
            _, resolved = resolve_color_rgba(material)
        except (AttaError, ValueError, TypeError):
            if not isinstance(material, Mapping):
                raise
            # Retain the existing clamped fallback for malformed inline PBR fields.
            base = materials_mod.get(mat_name if materials_mod.is_preset(mat_name) else None)
            base.update({k: v for k, v in material.items() if k in materials_mod.BASE})
            resolved = base
    elif isinstance(material, str) and material.strip():
        mat_name = material.strip()
        resolved = materials_mod.get(mat_name)
    else:
        resolved = materials_mod.get(None)
        mat_name = str(resolved.get("name") or materials_mod.DEFAULT)

    rgb_raw = resolved.get("base_color") if isinstance(resolved, Mapping) else None
    if isinstance(rgb_raw, (list, tuple)) and len(rgb_raw) >= 3:
        r = _clamp01(rgb_raw[0], _DEFAULT_RGB[0])
        g = _clamp01(rgb_raw[1], _DEFAULT_RGB[1])
        b = _clamp01(rgb_raw[2], _DEFAULT_RGB[2])
        a_default = _clamp01(rgb_raw[3], 1.0) if len(rgb_raw) >= 4 else 1.0
    else:
        r, g, b, a_default = (*_DEFAULT_RGB, 1.0)

    alpha = _clamp01(resolved.get("alpha", a_default) if isinstance(resolved, Mapping) else a_default, 1.0)
    metallic = _clamp01(resolved.get("metallic", 0.0) if isinstance(resolved, Mapping) else 0.0, 0.0)
    roughness = _clamp01(resolved.get("roughness", 0.42) if isinstance(resolved, Mapping) else 0.42, 0.42)

    return {
        "name": mat_name or materials_mod.DEFAULT,
        "base_color_factor": [round(r, 6), round(g, 6), round(b, 6), round(alpha, 6)],
        "metallic_factor": round(metallic, 6),
        "roughness_factor": round(roughness, 6),
    }


def _linear_rgba_to_3mf_hex(rgba: list[float]) -> str:
    """Convert linear 0..1 RGBA to 3MF sRGB ``#RRGGBBAA`` hex string."""
    def _srgb_byte(c: float) -> int:
        c = max(0.0, min(1.0, float(c)))
        s = 12.92 * c if c <= 0.0031308 else 1.055 * (c ** (1.0 / 2.4)) - 0.055
        return int(round(max(0.0, min(1.0, s)) * 255.0))

    r, g, b = _srgb_byte(rgba[0]), _srgb_byte(rgba[1]), _srgb_byte(rgba[2])
    a = int(round(max(0.0, min(1.0, float(rgba[3]))) * 255.0))
    return "#%02X%02X%02X%02X" % (r, g, b, a)


def _normalize_parts(
    mesh: mesh_mod.Mesh | None,
    *,
    name: str = "model",
    material: object = None,
    parts: list[dict] | Mapping | None = None,
    materials: Mapping | object = None,
) -> list[dict]:
    """Normalise single mesh or multi-part assembly into uniform part entries."""
    entries: list[dict] = []
    mat_map = materials if isinstance(materials, Mapping) else None
    global_mat = materials if (materials is not None and mat_map is None) else material

    if parts is not None:
        if isinstance(parts, Mapping):
            raw_items = [({**v, "id": str(k)} if isinstance(v, Mapping) else {"id": str(k), "mesh": v})
                         for k, v in parts.items()]
        else:
            raw_items = list(parts)
        for idx, item in enumerate(raw_items):
            if isinstance(item, Mapping):
                pmesh = item.get("mesh")
                pid = str(item.get("id") or item.get("name") or ("part_%d" % idx))
                pmat = item.get("material")
                extra = {k: v for k, v in item.items() if k not in ("id", "name", "mesh", "material")}
            elif isinstance(item, mesh_mod.Mesh):
                pmesh = item
                pid = "part_%d" % idx
                pmat = None
                extra = {}
            else:
                raise AttaError(
                    "bad_part",
                    "part entry %d must be a dict with 'mesh' or an atta.mesh.Mesh" % idx,
                    path="parts[%d]" % idx,
                    fix="pass parts=[{'id': 'body', 'mesh': mesh, 'material': 'steel'}]",
                )
            if pmesh is None or len(pmesh.faces) == 0 or len(pmesh.verts) == 0:
                continue
            if mat_map is not None and pid in mat_map:
                pmat = mat_map[pid]
            elif pmat is None:
                pmat = global_mat
            entries.append({"id": pid, "mesh": pmesh, "material": pmat, **extra})
    elif mesh is not None and len(mesh.faces) > 0 and len(mesh.verts) > 0:
        pid = str(name or "model")
        pmat = mat_map.get(pid, global_mat) if mat_map is not None else global_mat
        if pmat is None and mat_map is not None and len(mat_map) == 1:
            pmat = next(iter(mat_map.values()))
        entries.append({"id": pid, "mesh": mesh, "material": pmat})

    if not entries:
        raise AttaError(
            "empty_mesh",
            "cannot export empty geometry (no triangles)",
            path="mesh",
            fix="pass a non-empty atta.mesh.Mesh or non-empty parts list",
        )

    # Guarantee unique node names so Scene exports never collide silently.
    seen: dict[str, int] = {}
    for entry in entries:
        base_id = entry["id"].strip() or "part"
        count = seen.get(base_id, 0)
        seen[base_id] = count + 1
        entry["id"] = base_id if count == 0 else ("%s_%d" % (base_id, count))
    return entries


def _z_up_to_gltf_y_up(verts_m: np.ndarray) -> np.ndarray:
    """Convert Atta Z-up (x, y, z) to glTF 2.0 Y-up (x, z, -y).

    Proper rotation Rx(-90 deg) with determinant +1; preserves outward winding.
    """
    out = np.empty_like(verts_m, dtype=np.float64)
    out[:, 0] = verts_m[:, 0]
    out[:, 1] = verts_m[:, 2]
    out[:, 2] = -verts_m[:, 1]
    return out


# ------------------------------------------------------------ native 3MF XML

_CONTENT_TYPES_XML = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
    '  <Default Extension="rels" '
    'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\n'
    '  <Default Extension="model" '
    'ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>\n'
    '</Types>\n'
)

_RELS_XML = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
    '  <Relationship Target="/3D/3dmodel.model" Id="rel0" '
    'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>\n'
    '</Relationships>\n'
)


def _export_3mf_native(entries: list[dict], out_path: Path) -> None:
    """Pure-Python 3MF (Core 1.2) ZIP+XML writer in millimetres.

    Requires zero external XML libraries (no lxml) and preserves named parts
    and base material display colors.
    """
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<model unit="millimeter" xml:lang="en-US" '
        'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">',
        '  <metadata name="Application">Atta gauss-core</metadata>',
        '  <resources>',
        '    <basematerials id="1">',
    ]
    pbr_list = [resolve_pbr_material(e.get("material")) for e in entries]
    for idx, pbr in enumerate(pbr_list):
        color_hex = _linear_rgba_to_3mf_hex(pbr["base_color_factor"])
        lines.append(
            '      <base name="%s" displaycolor="%s"/>'
            % (_xml_escape(pbr["name"]), color_hex)
        )
    lines.append('    </basematerials>')

    obj_ids: list[int] = []
    for idx, entry in enumerate(entries):
        oid = idx + 2
        obj_ids.append(oid)
        verts_mm = np.asarray(entry["mesh"].verts, dtype=np.float64) * 1000.0
        faces = np.asarray(entry["mesh"].faces, dtype=np.int64)
        lines.append(
            '    <object id="%d" name="%s" type="model" pid="1" pindex="%d">'
            % (oid, _xml_escape(entry["id"]), idx)
        )
        lines.append('      <mesh>')
        lines.append('        <vertices>')
        lines.extend(
            '          <vertex x="%.6f" y="%.6f" z="%.6f"/>' % (float(x), float(y), float(z))
            for x, y, z in verts_mm
        )
        lines.append('        </vertices>')
        lines.append('        <triangles>')
        lines.extend(
            '          <triangle v1="%d" v2="%d" v3="%d"/>' % (int(a), int(b), int(c))
            for a, b, c in faces
        )
        lines.append('        </triangles>')
        lines.append('      </mesh>')
        lines.append('    </object>')

    lines.append('  </resources>')
    lines.append('  <build>')
    for oid in obj_ids:
        lines.append('    <item objectid="%d"/>' % oid)
    lines.append('  </build>')
    lines.append('</model>')

    model_xml = ("\n".join(lines) + "\n").encode("utf-8")
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", _CONTENT_TYPES_XML.encode("utf-8"))
        zf.writestr("_rels/.rels", _RELS_XML.encode("utf-8"))
        zf.writestr("3D/3dmodel.model", model_xml)


def _is_valid_3mf(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        with zipfile.ZipFile(path, "r") as zf:
            names = set(zf.namelist())
            if "3D/3dmodel.model" not in names:
                return False
            data = zf.read("3D/3dmodel.model")
            return len(data) > 0 and b"<model" in data
    except Exception:  # noqa: BLE001
        return False


# --------------------------------------------------------------- mesh export

def _has_appearance(entries, material_map):
    return bool(material_map) or any(
        part.get("material") is not None or part.get("material_map")
        or part["mesh"].meta.get("material") is not None or part["mesh"].meta.get("material_map")
        or part["mesh"].meta.get("vertex_colors") is not None
        or part["mesh"].meta.get("_vertex_factors") is not None for part in entries)


def _bake_parts(entries):
    from ..appearance import bake_scene_ao

    meshes = bake_scene_ao([part["mesh"] for part in entries])
    return [{**part, "mesh": mesh} for part, mesh in zip(entries, meshes)]


def _export_glb(scene, entry, material_map):
    """Append one part, splitting only at distinct materials and indexed UV seams."""
    import trimesh

    mesh = entry["mesh"]
    meta = mesh.meta
    material = entry.get("material")
    if material is None:
        material = meta.get("material")
    mapping = entry.get("material_map", material_map)
    if mapping is None:
        mapping = meta.get("material_map")
    colors = uvs = uv_faces = None
    if mapping or meta.get("vertex_colors") is not None or meta.get("_vertex_factors") is not None:
        from ..appearance import material_slots, vertex_factors

        slots, ids = material_slots(mesh, material, mapping)
        colors = vertex_factors(mesh)
        if colors is None and meta.get("vertex_colors") is not None:
            # Applied colours are already represented by the PBR base factors.
            colors = np.ones((len(mesh.verts), 4), dtype=np.float32)
    else:
        slots, ids = {"default": material}, None
    if meta.get("uvs") is not None or getattr(meta.get("_quadmesh"), "uvs", None) is not None:
        from ..appearance import mesh_uvs

        uvs, uv_faces = mesh_uvs(mesh)
    verts = _z_up_to_gltf_y_up(mesh.verts)
    for index, (tag, spec) in enumerate(slots.items()):
        name = entry["id"] if len(slots) == 1 else f"{entry['id']}__{tag}"
        selection = slice(None) if len(slots) == 1 else ids == index
        faces = mesh.faces[selection]
        uv = None
        if uvs is not None:
            # glTF has a single index stream for all attributes. A vertex may
            # have different texture coordinates on either side of a seam.
            keys = faces * len(uvs) + uv_faces[selection]
            pairs, inverse = np.unique(keys.ravel(), return_inverse=True)
            vertices, tex = np.divmod(pairs, len(uvs))
            faces, uv = inverse.reshape(-1, 3), uvs[tex]
        elif len(slots) > 1:
            vertices, inverse = np.unique(faces.ravel(), return_inverse=True)
            faces = inverse.reshape(-1, 3)
        else:
            vertices = slice(None)
        pbr = resolve_pbr_material(spec)
        rgba = pbr["base_color_factor"]
        tint = colors[vertices] if colors is not None else None
        translucent = rgba[3] < 1 or (tint is not None and np.any(tint[:, 3] < 1))
        mat = trimesh.visual.material.PBRMaterial(
            name=pbr["name"], baseColorFactor=rgba,
            metallicFactor=pbr["metallic_factor"], roughnessFactor=pbr["roughness_factor"],
            alphaMode="BLEND" if translucent else None,
        )
        visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)
        if tint is not None:
            visual.vertex_attributes["color"] = np.rint(tint * 255).astype(np.uint8)
        tm = trimesh.Trimesh(vertices=verts[vertices], faces=faces, visual=visual, process=False)
        scene.add_geometry(tm, node_name=name, geom_name=name)


def export_mesh(
    mesh: mesh_mod.Mesh | None,
    fmt: str,
    out_path,
    *,
    material: object = None,
    name: str = "model",
    parts: list[dict] | Mapping | None = None,
    material_map: Mapping | None = None,
    bake_ao: bool = False,
) -> dict:
    """Export a single mesh or multi-part assembly without Blender.

    Supported formats: ``glb`` (metres, Y-up, PBR), ``3mf`` (mm, named parts),
    ``stl`` (mm, binary), ``obj`` (mm, named object groups).
    """
    t0 = time.perf_counter()
    fmt_norm = str(fmt or "").strip().lower().lstrip(".")
    if fmt_norm not in NATIVE_MESH_FORMATS:
        raise AttaError(
            "unsupported_format",
            "export_mesh does not support format %r" % fmt,
            path="fmt",
            fix="use one of: %s" % ", ".join(NATIVE_MESH_FORMATS),
        )

    entries = _normalize_parts(mesh, name=name, material=material, parts=parts)
    path = Path(out_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    total_tris = sum(int(len(e["mesh"].faces)) for e in entries)

    units = "m" if fmt_norm == "glb" else "mm"
    backend = "trimesh"

    if fmt_norm == "3mf":
        exported_ok = False
        try:
            import trimesh

            scene = trimesh.Scene()
            for entry in entries:
                verts_mm = np.asarray(entry["mesh"].verts, dtype=np.float64) * 1000.0
                faces = np.asarray(entry["mesh"].faces, dtype=np.int64)
                tm = trimesh.Trimesh(vertices=verts_mm, faces=faces, process=False)
                scene.add_geometry(tm, node_name=entry["id"], geom_name=entry["id"])
            scene.units = "millimeter"
            scene.export(str(path), file_type="3mf")
            exported_ok = _is_valid_3mf(path)
        except Exception:  # noqa: BLE001 - fall back to pure-Python 3MF writer
            exported_ok = False

        if not exported_ok:
            _export_3mf_native(entries, path)
            backend = "native_3mf"
            if not _is_valid_3mf(path):
                raise AttaError(
                    "export_failed",
                    "3MF export did not produce a valid archive",
                    path=str(path),
                    fix="check write permissions on the output directory",
                )
    else:
        try:
            import trimesh
        except ImportError as exc:
            raise AttaError(
                "export_backend_unavailable",
                "trimesh is required to export %s: %s" % (fmt_norm, exc),
                path="fmt",
                fix="pip install trimesh, or export 3mf via native_3mf",
            ) from exc

        scene = trimesh.Scene()
        if fmt_norm == "glb" and bake_ao:
            entries = _bake_parts(entries)
        for entry in entries:
            if fmt_norm == "glb":
                _export_glb(scene, entry, material_map)
                continue
            verts = np.asarray(entry["mesh"].verts, dtype=np.float64) * 1000.0
            faces = np.asarray(entry["mesh"].faces, dtype=np.int64)
            tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
            scene.add_geometry(tm, node_name=entry["id"], geom_name=entry["id"])

        try:
            if fmt_norm == "glb":
                scene.export(str(path), file_type="glb")
            elif fmt_norm == "stl":
                scene.export(str(path), file_type="stl")
            elif fmt_norm == "obj":
                scene.export(str(path), file_type="obj", include_texture=False)
        except Exception as exc:  # noqa: BLE001
            raise AttaError(
                "export_failed",
                "failed to export %s: %s" % (fmt_norm, exc),
                path=str(path),
                fix="verify mesh geometry is finite and the output path is writable",
            ) from exc

    size = int(path.stat().st_size) if path.exists() else 0
    if size <= 0:
        raise AttaError(
            "export_failed",
            "%s export produced an empty file" % fmt_norm,
            path=str(path),
            fix="check disk space and output directory permissions",
        )

    return {
        "format": fmt_norm,
        "path": str(path),
        "bytes": size,
        "sha256": _sha256_file(path),
        "backend": backend,
        "units": units,
        "n_parts": len(entries),
        "n_tris": int(total_tris),
        "ms": _ms(t0),
    }


# ----------------------------------------------------------- optional exports

def _spec_model_kind(spec: Mapping | None) -> tuple[str, Mapping | None]:
    if not isinstance(spec, Mapping):
        return "", None
    model = spec.get("model") if isinstance(spec.get("model"), Mapping) else spec
    kind = str((model or {}).get("kind") or "").strip().lower()
    if not kind:
        if "parts" in (model or {}):
            kind = "assembly"
        elif "features" in (model or {}):
            kind = "graph"
    return kind, model


def _export_step_from_parts(parts: list[dict], step_path: Path) -> dict | None:
    """Export analytic STEP compound directly when part entries carry graph specs."""
    part_specs = [p for p in parts if isinstance(p.get("spec"), Mapping)]
    if not part_specs:
        return None

    from .. import brep as brepmod
    import build123d as b
    from OCP.gp import gp_Trsf

    shapes, exported, omitted = [], [], []
    for entry in parts:
        pid = entry["id"]
        pspec = entry.get("spec")
        if not isinstance(pspec, Mapping):
            omitted.append({"part": pid, "code": "brep_unsupported",
                            "message": "part has no exact B-Rep spec"})
            continue
        pkind, _ = _spec_model_kind(pspec)
        if pkind != "graph":
            omitted.append({"part": pid, "code": "brep_unsupported",
                            "message": "part kind %r has no analytic STEP mapping" % pkind})
            continue
        try:
            rep = brepmod.build_graph(pspec)
        except AttaError as exc:
            if exc.code != "brep_unsupported":
                raise
            omitted.append({"part": pid, **exc.to_dict()})
            continue

        shape = rep["shape"]
        pose = entry.get("pose")
        if pose is not None:
            if hasattr(pose, "R") and hasattr(pose, "t"):
                R = np.asarray(pose.R, dtype=np.float64)
                t_mm = np.asarray(pose.t, dtype=np.float64) * 1000.0
            elif isinstance(pose, Mapping):
                R = np.asarray(pose.get("R", np.eye(3)), dtype=np.float64)
                if "t_mm" in pose:
                    t_mm = np.asarray(pose["t_mm"], dtype=np.float64)
                else:
                    t_mm = np.asarray(pose.get("t", (0.0, 0.0, 0.0)), dtype=np.float64) * 1000.0
            else:
                R = np.eye(3, dtype=np.float64)
                t_mm = np.zeros(3, dtype=np.float64)
            trsf = gp_Trsf()
            trsf.SetValues(
                float(R[0, 0]), float(R[0, 1]), float(R[0, 2]), float(t_mm[0]),
                float(R[1, 0]), float(R[1, 1]), float(R[1, 2]), float(t_mm[1]),
                float(R[2, 0]), float(R[2, 1]), float(R[2, 2]), float(t_mm[2]),
            )
            shape = shape.moved(b.Location(trsf))
        shapes.append(shape)
        exported.append(pid)

    if not shapes:
        raise AttaError(
            "brep_unsupported",
            "no assembly part has an analytic STEP representation",
            path="formats.step",
            fix="use exact feature-graph parts for STEP, or deliver glb/3mf/stl/obj",
            details={"omitted": omitted},
        )
    compound = b.Compound(shapes)
    step_path.parent.mkdir(parents=True, exist_ok=True)
    b.export_step(compound, str(step_path), unit=b.Unit.MM)
    size = int(step_path.stat().st_size) if step_path.exists() else 0
    if size <= 0:
        raise AttaError("brep_export", "STEP export produced no bytes", path=str(step_path))
    return {
        "format": "step",
        "path": str(step_path),
        "bytes": size,
        "sha256": _sha256_file(step_path),
        "backend": "brep",
        "units": "mm",
        "parts": exported,
        "omitted": omitted,
    }


def _export_step(spec: Mapping | None, parts: list[dict] | None, step_path: Path) -> tuple[dict, list[str]]:
    """Lazily export analytic STEP via ``atta.brep`` — never tessellated."""
    t0 = time.perf_counter()
    warnings: list[str] = []
    from .. import brep as brepmod

    if not brepmod.available():
        raise AttaError(
            "brep_unavailable",
            "STEP export requires build123d/OpenCASCADE, which is not installed",
            path="formats.step",
            fix="pip install build123d, or deliver glb/3mf/stl/obj instead",
        )

    if parts:
        direct = _export_step_from_parts(parts, step_path)
        if direct is not None:
            for om in direct.get("omitted") or []:
                warnings.append("STEP omitted mesh-only part %r: %s" % (om.get("part"), om.get("message")))
            direct["ms"] = _ms(t0)
            return direct, warnings

    if not isinstance(spec, Mapping):
        raise AttaError(
            "brep_unsupported",
            "STEP export requires an analytic feature-graph or assembly spec; "
            "a triangle mesh cannot be converted into a fake STEP",
            path="spec",
            fix="pass spec={'model': {'kind': 'graph', 'features': [...]}} or deliver glb/3mf/stl/obj",
        )

    kind, _ = _spec_model_kind(spec)
    if kind == "graph":
        rep = brepmod.export_step(spec, str(step_path))
        size = int(step_path.stat().st_size) if step_path.exists() else int(rep.get("bytes") or 0)
        return {
            "format": "step",
            "path": str(step_path),
            "bytes": size,
            "sha256": _sha256_file(step_path),
            "backend": "brep",
            "engine": rep.get("engine"),
            "units": "mm",
            "volume_mm3": rep.get("volume_mm3"),
            "ops": rep.get("ops"),
            "ms": _ms(t0),
        }, warnings

    if kind == "assembly":
        from .. import assembly as assembly_mod

        built = assembly_mod.build(dict(spec), quality=str(spec.get("quality") or "draft"))
        row = assembly_mod._export_assembly_step(built, step_path)
        for om in row.get("omitted") or []:
            warnings.append("STEP omitted mesh-only part %r: %s" % (om.get("part"), om.get("message")))
        return {
            "format": "step",
            "path": str(step_path),
            "bytes": int(row.get("bytes") or step_path.stat().st_size),
            "sha256": row.get("sha256") or _sha256_file(step_path),
            "backend": "brep",
            "units": "mm",
            "parts": row.get("parts") or [],
            "omitted": row.get("omitted") or [],
            "ms": _ms(t0),
        }, warnings

    raise AttaError(
        "brep_unsupported",
        "model kind %r has no analytic B-Rep STEP mapping; Atta never writes tessellated STEP" % (kind or "unknown"),
        path="spec.model.kind",
        fix="use a supported feature graph for STEP, or deliver glb/3mf/stl/obj instead",
    )


def _try_hlr_shape(spec: Mapping | None):
    """Best-effort OCCT shape for crisp analytic drawing HLR when spec is a graph."""
    kind, _ = _spec_model_kind(spec)
    if kind != "graph":
        return None
    try:
        from .. import brep as brepmod
        if not brepmod.available():
            return None
        return brepmod.build_graph(spec).get("shape")
    except Exception:  # noqa: BLE001 - mesh_hlr fallback handles mesh-only graphs
        return None


def _export_drawing(fmt: str, draw_mesh: mesh_mod.Mesh, spec: Mapping | None, out: Path, stem: str) -> dict:
    """Lazily export 2D engineering drawing via ``atta.drawing``."""
    t0 = time.perf_counter()
    from .. import drawing as drawing_mod

    hlr_shape = _try_hlr_shape(spec)
    if fmt == "dxf":
        fpath = out / ("%s.dxf" % stem)
        try:
            res = dict(drawing_mod.export_dxf(str(fpath), draw_mesh, shape=hlr_shape, title=stem))
        except ImportError as exc:
            raise AttaError(
                "dxf_unavailable",
                "DXF export requires ezdxf, which is not installed: %s" % exc,
                path="formats.dxf",
                fix="pip install ezdxf, or request svg_drawing instead",
            ) from exc
    else:
        fpath = out / ("%s_drawing.svg" % stem)
        res = dict(drawing_mod.export_svg(str(fpath), draw_mesh, shape=hlr_shape, title=stem))

    size = int(fpath.stat().st_size) if fpath.exists() else int(res.get("bytes") or 0)
    res.update({
        "format": fmt,
        "path": str(fpath),
        "bytes": size,
        "sha256": _sha256_file(fpath) if fpath.exists() else None,
        "units": res.get("units", "mm"),
        "ms": _ms(t0),
    })
    return res


def _export_blend(
    mesh: mesh_mod.Mesh | None,
    out: Path,
    stem: str,
    *,
    finish: Mapping | None = None,
    material: object = None,
    parts: list[dict] | None = None,
) -> dict:
    """Lazily delegate ``.blend`` export to optional ``atta.modules.blender_studio``."""
    t0 = time.perf_counter()
    fix_msg = (
        "Blender is optional; .glb, .3mf, .stl, .obj, .step, .dxf, and "
        ".svg_drawing all work without Blender. Install Blender and enable "
        "atta.modules.blender_studio only when you specifically need a .blend file."
    )
    try:
        studio = importlib.import_module("atta.modules.blender_studio")
    except Exception as exc:  # noqa: BLE001
        raise AttaError(
            "blender_studio_unavailable",
            "Optional module atta.modules.blender_studio is not available: %s" % exc,
            path="formats.blend",
            fix=fix_msg,
        ) from exc

    is_avail = False
    status_fn = getattr(studio, "status", None)
    avail_fn = getattr(studio, "available", None)
    if callable(status_fn):
        is_avail = bool((status_fn() or {}).get("available"))
    elif callable(avail_fn):
        is_avail = bool(avail_fn())
    if not is_avail:
        raise AttaError(
            "blender_studio_unavailable",
            "Blender executable is not installed or not configured (ATTA_BLENDER)",
            path="formats.blend",
            fix=fix_msg,
        )

    blend_path = out / ("%s.blend" % stem)
    export_fn = getattr(studio, "export_blend", None) or getattr(studio, "export", None)
    if callable(export_fn):
        res = export_fn(mesh, out_path=str(blend_path), finish=finish, material=material, parts=parts)
        if isinstance(res, Mapping) and res.get("path"):
            blend_path = Path(res["path"])
    else:
        from .. import state as state_mod
        from ..blender import finish as finish_mod
        from ..blender import runtime as get_runtime

        norm_finish = finish_mod.normalize_finish(dict(finish) if isinstance(finish, Mapping) else {})
        if material and isinstance(material, str):
            norm_finish["material"] = material
        ex = get_runtime(root=str(state_mod.workspace())).export(
            mesh, norm_finish, formats=["blend"], stem=stem, workdir=out,
        )
        files_out = ex.get("files") or []
        if files_out and isinstance(files_out[0], Mapping) and files_out[0].get("path"):
            blend_path = Path(files_out[0]["path"])
    size = int(blend_path.stat().st_size) if blend_path.exists() else 0
    if size <= 0:
        raise AttaError(
            "blend_export_failed",
            "Blender studio did not write a non-empty .blend file",
            path=str(blend_path),
            fix=fix_msg,
        )
    return {
        "format": "blend",
        "path": str(blend_path),
        "bytes": size,
        "sha256": _sha256_file(blend_path),
        "backend": "blender_studio",
        "ms": _ms(t0),
    }


def export_bundle(out_path, *, spec: Mapping, verify_receipt: Mapping, manifest: Mapping) -> dict:
    """Package this delivery's siblings only. Hash the exact bytes written to the ZIP."""
    from ..state import safe_child

    t0 = time.perf_counter()
    path = Path(out_path).expanduser()
    parent = path.parent.resolve()
    path = safe_child(parent, path.name)
    if not isinstance(spec, Mapping) or not isinstance(verify_receipt, Mapping):
        raise AttaError("missing_evidence", "bundle requires a spec and verification receipt")
    rows = manifest.get("files") or []
    if isinstance(rows, Mapping):
        rows = rows.values()
    members = {}
    portable_rows = []
    reserved = {"spec.json", "verify_receipt.json", "manifest.json", "checksums.sha256",
                path.name.casefold()}
    for row in rows:
        if row.get("format") == "bundle" or row.get("ok") is False:
            continue
        source = Path(row["path"])
        name = source.name
        local = safe_child(parent, name)
        if (name.casefold() in reserved or not local.is_file()
                or (source != Path(name) and source.resolve() != local)):
            raise AttaError("invalid_bundle_member", "expected a unique sibling file", path=name)
        reserved.add(name.casefold())
        members[name] = local
        portable_rows.append({**row, "path": name})
    if not members:
        raise AttaError("empty_bundle", "no successfully exported files to bundle")

    receipt = {**verify_receipt, "receipt_path": "verify_receipt.json"}
    portable = {
        "schema": SCHEMA_DELIVER, "version": VERSION, **manifest, "files": portable_rows,
        "verify": {
            **(manifest.get("verify") or {}),
            "verdict": receipt.get("verdict"), "level": receipt.get("level"),
            "score": receipt.get("score"), "receipt": "verify_receipt.json",
        },
    }
    docs = {"spec.json": spec, "verify_receipt.json": receipt, "manifest.json": portable}
    sums = {}
    tmp = tempfile.NamedTemporaryFile(dir=parent, delete=False)
    try:
        with tmp, zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for row in portable_rows:
                name = row["path"]
                digest = hashlib.sha256()
                with members[name].open("rb") as src, archive.open(name, "w", force_zip64=True) as dst:
                    for chunk in iter(lambda: src.read(1 << 20), b""):
                        digest.update(chunk)
                        dst.write(chunk)
                sums[name] = digest.hexdigest()
                if row.get("sha256") and row["sha256"] != sums[name]:
                    raise AttaError("bundle_file_changed", "file changed during delivery", path=name)
                row["sha256"] = sums[name]
            for name, doc in docs.items():
                raw = json.dumps(doc, ensure_ascii=False, allow_nan=False, indent=2).encode("utf-8")
                archive.writestr(name, raw)
                sums[name] = hashlib.sha256(raw).hexdigest()
            archive.writestr("CHECKSUMS.sha256", "".join(
                f"{digest}  {name}\n" for name, digest in sums.items()
            ))
        Path(tmp.name).replace(path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return {
        "format": "bundle", "path": str(path), "bytes": path.stat().st_size,
        "sha256": _sha256_file(path), "backend": "zip", "ms": _ms(t0),
    }


# ------------------------------------------------------- public orchestrator

def delivery_formats(formats) -> list[str]:
    if formats is None:
        return ["glb", "3mf", "stl"]
    if isinstance(formats, str):
        raw = [x.strip() for x in formats.split(",") if x.strip()]
    elif isinstance(formats, Iterable):
        raw = [str(x).strip() for x in formats if str(x).strip()]
    else:
        raw = [str(formats).strip()]
    out: list[str] = []
    for item in raw:
        f = item.lower().lstrip(".")
        if f and f not in out:
            out.append(f)
    if "bundle" in out:
        out.remove("bundle")
        return (out or ["glb", "stl"]) + ["bundle"]
    return out or ["glb", "3mf", "stl"]


def export_deliverables(
    mesh: mesh_mod.Mesh | None,
    formats,
    outdir,
    *,
    stem: str = "model",
    spec: Mapping | None = None,
    material: object = None,
    parts: list[dict] | Mapping | None = None,
    materials: Mapping | object = None,
    material_map: Mapping | None = None,
    bake_ao: bool | None = None,
    finish: Mapping | None = None,
    metadata: Mapping | None = None,
    verify_receipt: Mapping | None = None,
    progress=None,
) -> dict:
    """Export one or more CAD/3D deliverables without requiring Blender.

    The kernel supplies the model's receipt. For direct mesh calls, generate
    a mesh receipt on demand for the viewer and bundle. A bundle requires a spec.

    Returns ``{ok, status, files, errors, warnings, bevel_policy, ms}``.
    """
    t0 = time.perf_counter()
    wanted = delivery_formats(formats)
    out = Path(outdir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    safe_stem = export_stem(stem)

    effective_finish = finish if finish is not None else (
        spec.get("finish") if isinstance(spec, Mapping) else None
    )
    bevel_info = bevel_policy.check_finish_bevel(effective_finish, strict=False)
    warnings: list[str] = []
    if bevel_info.get("has_mesh_bevel") and bevel_info.get("warning"):
        warnings.append(str(bevel_info["warning"]))

    effective_material = material
    if effective_material is None and isinstance(effective_finish, Mapping):
        effective_material = effective_finish.get("material")
    if effective_material is None and isinstance(spec, Mapping):
        effective_material = spec.get("material")
    if material_map is None and isinstance(spec, Mapping):
        material_map = spec.get("material_map")
    if bake_ao is None and isinstance(spec, Mapping):
        bake_ao = spec.get("bake_ao", False)

    norm_parts: list[dict] | None = None
    if mesh is not None or parts is not None:
        try:
            norm_parts = _normalize_parts(
                mesh,
                name=safe_stem,
                material=effective_material,
                parts=parts,
                materials=materials,
            )
        except AttaError:
            norm_parts = None

    # A sculpt retains its parent's spec for provenance, not as geometry for STEP or HLR.
    is_sculpt = (metadata or {}).get("kind") == "sculpt_asset"
    combined_mesh = mesh
    if combined_mesh is None and norm_parts:
        combined_mesh = mesh_mod.concat([p["mesh"] for p in norm_parts])
    colored_parts = None

    files: dict[str, dict] = {}
    errors: dict[str, dict] = {}

    for index, fmt in enumerate(wanted):
        if progress:
            progress(50 + 25 * index // len(wanted), f"Exporting {fmt}")
        if fmt not in ALL_FORMATS:
            errors[fmt] = {
                "code": "unsupported_format",
                "message": "unknown deliverable format %r" % fmt,
                "path": "formats",
                "fix": "use one or more of: %s" % ", ".join(ALL_FORMATS),
            }
            continue

        try:
            if fmt in ("glb", "viewer_html") and colored_parts is None and norm_parts:
                colored_parts = _bake_parts(norm_parts) if bake_ao else norm_parts
            if fmt in ("viewer_html", "bundle") and verify_receipt is None and combined_mesh is not None:
                from ..verify import verify

                verify_receipt = verify(combined_mesh, constraints=(spec or {}).get("constraints"))
                verify_receipt["mesh_hash"] = combined_mesh.hash()
            if fmt in NATIVE_MESH_FORMATS:
                fpath = out / ("%s.%s" % (safe_stem, fmt))
                files[fmt] = export_mesh(
                    combined_mesh,
                    fmt,
                    fpath,
                    material=effective_material,
                    name=safe_stem,
                    parts=colored_parts if fmt == "glb" else norm_parts,
                    material_map=material_map,
                )
            elif fmt in BREP_FORMATS:
                if is_sculpt:
                    raise AttaError(
                        "brep_unsupported",
                        "sculpt_asset is mesh-only; STEP from the parent spec would omit the edits",
                        path="formats.step",
                        fix="deliver glb/3mf/stl/obj instead, or model the edits as an analytic feature graph",
                    )
                step_path = out / ("%s.step" % safe_stem)
                res, step_warnings = _export_step(spec, norm_parts, step_path)
                files[fmt] = res
                warnings.extend(step_warnings)
            elif fmt in DRAWING_FORMATS:
                if combined_mesh is None or len(combined_mesh.faces) == 0:
                    raise AttaError(
                        "empty_mesh",
                        "cannot generate %s drawing from empty geometry" % fmt,
                        path="mesh",
                        fix="pass a non-empty mesh or parts list",
                    )
                drawing_spec = None if is_sculpt else spec
                files[fmt] = _export_drawing(fmt, combined_mesh, drawing_spec, out, safe_stem)
            elif fmt == "viewer_html":
                from .viewer import export_viewer

                files[fmt] = export_viewer(
                    combined_mesh, out / "viewer.html",
                    metadata={"name": safe_stem, "material": effective_material, **(metadata or {})},
                    verify=verify_receipt, parts=colored_parts, material_map=material_map,
                )
                files[fmt]["sha256"] = _sha256_file(out / "viewer.html")
            elif fmt == "bundle":
                files[fmt] = export_bundle(
                    out / f"{safe_stem}.atta-bundle.zip",
                    spec=spec, verify_receipt=verify_receipt,
                    manifest={**(metadata or {}), "name": safe_stem, "units": "mm",
                              "files": files, "errors": errors},
                )
            elif fmt in BLENDER_ONLY_FORMATS:
                files[fmt] = _export_blend(
                    combined_mesh,
                    out,
                    safe_stem,
                    finish=effective_finish,
                    material=effective_material,
                    parts=norm_parts,
                )
        except AttaError as exc:
            errors[fmt] = exc.to_dict()
        except Exception as exc:  # noqa: BLE001
            errors[fmt] = {
                "code": "export_failed",
                "message": "%s export failed: %s" % (fmt, exc),
                "severity": "error",
            }

    if files and not errors:
        status = "ok"
    elif files:
        status = "partial"
    else:
        status = "failed"

    return {
        "ok": status == "ok",
        "status": status,
        "files": files,
        "errors": errors,
        "warnings": warnings,
        "bevel_policy": bevel_info,
        "ms": _ms(t0),
    }
