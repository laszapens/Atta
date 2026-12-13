"""Linear material colours, per-corner attributes and CPU ambient occlusion."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from . import materials
from .errors import AttaError
from .mesh import Mesh


def _unit(value, name):
    value = float(value)
    if not np.isfinite(value) or not 0 <= value <= 1:
        raise AttaError("bad_arg", f"{name} must be in [0, 1]", path=name)
    return value


def _rgba(value, default_alpha):
    hex_color = isinstance(value, str)
    if hex_color:
        try:
            if not value.startswith("#") or len(value) not in (7, 9):
                raise ValueError
            value = list(bytes.fromhex(value[1:]))
        except ValueError as exc:
            raise AttaError("bad_arg", "expected #RRGGBB or #RRGGBBAA", path="color") from exc
    channels = np.asarray(value, dtype=float)
    if (channels.shape not in ((3,), (4,)) or not np.isfinite(channels).all()
            or channels.min() < 0 or channels.max() > 255):
        raise AttaError("bad_arg", "expected RGB or RGBA channels in 0..1 or 0..255", path="color")
    rgb = channels[:3]
    if hex_color or rgb.max() > 1:
        # Hex and byte colours are display sRGB. Alpha is always linear.
        rgb = rgb / 255.
        rgb = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    alpha = float(channels[3]) if len(channels) == 4 else default_alpha
    if len(channels) == 4 and (hex_color or alpha > 1):
        alpha /= 255.
    return [*rgb.tolist(), alpha]


def resolve_color_rgba(spec_or_name):
    """Return linear RGBA and the expanded Atta PBR dictionary.

    Presets and normalised float channels are linear. Hex and byte triples
    are sRGB. Inline materials may override a named preset's BSDF fields.
    """
    spec = spec_or_name
    if spec is None or (isinstance(spec, str) and not spec.startswith("#")):
        pbr = materials.get(spec)
        return [*pbr["base_color"], pbr["alpha"]], pbr
    if not isinstance(spec, Mapping):
        spec = {"base_color": spec}
    spec = dict(spec)
    for alias, key in (("color", "base_color"), ("baseColorFactor", "base_color"),
                       ("metallicFactor", "metallic"), ("roughnessFactor", "roughness")):
        if alias in spec:
            spec.setdefault(key, spec[alias])
    pbr = materials.resolve(spec)
    pbr["name"] = str(spec.get("name") or "custom")
    alpha = _unit(pbr["alpha"], "alpha")
    rgba = _rgba(pbr["base_color"], alpha)
    if "alpha" in spec:
        rgba[3] = alpha
    pbr["base_color"], pbr["alpha"] = rgba[:3], rgba[3]
    for field in ("metallic", "roughness"):
        pbr[field] = _unit(pbr[field], field)
    return rgba, pbr


def face_tags(mesh):
    """Read triangle tags or expand the authoring polygons in triangulation order."""
    tags = mesh.meta.get("face_tags")
    quad = mesh.meta.get("_quadmesh")
    if tags is None and getattr(quad, "face_tags", None) is not None:
        sizes = np.fromiter(map(len, quad.faces), dtype=int)
        tags = np.repeat(quad.face_tags, sizes - 2)
    if tags is None:
        return None
    tags = np.asarray(tags, dtype=str)
    if tags.shape != (len(mesh.faces),):
        raise AttaError("bad_arg", "supply one face tag per triangle", path="face_tags")
    return tags


def material_slots(mesh, material=None, material_map=None):
    """Build an ordered tag-to-PBR table and one integer slot index per face.

    Tags resolving to the same colour, metalness and roughness share a slot.
    """
    mapping = material_map if material_map is not None else mesh.meta.get("material_map")
    if mapping is None:
        mapping = {}
    if not isinstance(mapping, Mapping):
        raise AttaError("bad_arg", "expected a mapping of tags to materials", path="material_map")
    if material is None:
        material = mesh.meta.get("material")
    if material is None and mesh.meta.get("vertex_colors") is not None:
        material = [1., 1., 1.]
    fallback = mapping.get("*", mapping.get("default", material))
    tags = face_tags(mesh) if mapping else None
    if tags is None or not len(tags):
        names, inverse = ["default"], np.zeros(len(mesh.faces), dtype=int)
    else:
        names, inverse = np.unique(tags, return_inverse=True)
    slots, keys, ids = {}, {}, []
    for name in names:
        rgba, pbr = resolve_color_rgba(mapping.get(name, fallback) if tags is not None else fallback)
        key = (*rgba, pbr["metallic"], pbr["roughness"])
        if key not in keys:
            keys[key] = len(slots)
            slots[str(name)] = pbr
        ids.append(keys[key])
    return slots, np.asarray(ids)[inverse.reshape(-1)]


def resolve_face_colors(mesh, *, material=None, material_map=None):
    """Return (M,4) float32 base colours and the distinct material slots."""
    slots, ids = material_slots(mesh, material, material_map)
    palette = np.array([[*s["base_color"], s["alpha"]] for s in slots.values()], dtype=np.float32)
    return palette[ids], slots


def vertex_factors(mesh):
    """Linear RGBA multipliers for material colours, including any baked occlusion.

    An applied appearance has already multiplied its public vertex colours by
    the face palette. Retaining the factors avoids tinting twice at export.
    """
    colors = mesh.meta.get("_vertex_factors", mesh.meta.get("vertex_colors"))
    if colors is None:
        return None
    raw = np.asarray(colors)
    if (raw.shape not in ((len(mesh.verts), 3), (len(mesh.verts), 4))
            or not np.isfinite(raw).all()):
        raise AttaError("bad_arg", "expected RGB or RGBA per vertex", path="vertex_colors")
    rgba = raw.astype(np.float32, copy=False)
    if raw.dtype == np.uint8 or rgba.max(initial=0) > 1:
        rgba = rgba / 255.
    if rgba.shape[1] == 3:
        rgba = np.column_stack((rgba, np.ones(len(raw), dtype=np.float32)))
    return np.clip(rgba, 0., 1.)


def compute_box_uv(mesh, *, tile_m=0.2):
    """Project each triangle on its dominant signed plane, sharing UVs within a plane."""
    tile = float(tile_m)
    if not np.isfinite(tile) or tile <= 0:
        raise AttaError("bad_arg", "tile_m must be positive and finite", path="tile_m")
    a, b, c = mesh.verts[mesh.faces.T]
    normals = np.cross(b - a, c - a)
    axis = np.abs(normals).argmax(axis=1)
    negative = normals[np.arange(len(axis)), axis] < 0
    plane = axis * 2 + negative
    n = max(1, len(mesh.verts))
    keys, inverse = np.unique((plane[:, None] * n + mesh.faces).ravel(), return_inverse=True)
    planes, vertices = np.divmod(keys, n)
    x, y, z = mesh.verts[vertices].T
    ax, sign = planes // 2, 1 - 2 * (planes % 2)
    u = np.choose(ax, (sign * y, -sign * x, x))
    v = np.where(ax == 2, sign * y, z)
    return np.column_stack((u, v)) / tile, inverse.reshape(-1, 3)


def mesh_uvs(mesh):
    """Resolve per-vertex or indexed UVs, including polygon seams on a QuadMesh."""
    uvs, faces = mesh.meta.get("uvs"), mesh.meta.get("uv_faces")
    quad = mesh.meta.get("_quadmesh")
    if uvs is None and getattr(quad, "uvs", None) is not None:
        uvs = quad.uvs
        if getattr(quad, "uv_faces", None) is not None:
            from ._polygons import face_buffer

            # Match corners by polygon and vertex, independent of the chosen
            # diagonal or ear-clipping order within each polygon.
            vids, sizes = face_buffer(quad.faces)
            tids, _ = face_buffer(quad.uv_faces)
            offsets = np.arange(len(sizes)) * len(mesh.verts)
            corners = np.repeat(offsets, sizes) + vids
            order = np.argsort(corners)
            owners = np.repeat(offsets, sizes - 2)
            if len(owners) != len(mesh.faces):
                raise AttaError("bad_arg", "quad topology does not match triangles", path="_quadmesh")
            keys = owners[:, None] + mesh.faces
            idx = np.searchsorted(corners[order], keys)
            if np.any(idx >= len(order)) or not np.array_equal(corners[order[idx]], keys):
                raise AttaError("bad_arg", "triangle corner missing from polygon", path="_quadmesh")
            faces = tids[order[idx]]
    if uvs is None:
        return None, None
    uvs = np.asarray(uvs, dtype=float)
    if uvs.ndim != 2 or uvs.shape[1] != 2 or not np.isfinite(uvs).all():
        raise AttaError("bad_arg", "expected finite (N, 2) UV coordinates", path="uvs")
    if faces is None and len(uvs) != len(mesh.verts):
        raise AttaError("bad_arg", "supply UV faces for non-vertex UVs", path="uv_faces")
    faces = mesh.faces if faces is None else np.asarray(faces)
    if (faces.shape != mesh.faces.shape or faces.dtype.kind not in "iu"
            or np.any(faces < 0) or np.any(faces >= len(uvs))):
        raise AttaError("bad_arg", "invalid triangle UV indices", path="uv_faces")
    return uvs, faces


def bake_vertex_ao(mesh, *, rays=16, radius_m=None, seed=0):
    """Estimate hemispherical visibility, with 1 fully exposed and 0 occluded.

    A Fibonacci disk lifted to the hemisphere gives cosine-weighted samples.
    Each vertex gets a seeded azimuth phase. Cast packets with a bounded
    working set, including on dense meshes.
    """
    from .bvh import get_bvh
    from .metrology import vertex_normals

    if isinstance(rays, bool) or int(rays) != rays or rays < 1:
        raise AttaError("bad_arg", "expected a positive integer ray count", path="rays")
    rays = int(rays)
    visibility = np.ones(len(mesh.verts), dtype=np.float32)
    if not len(mesh.faces):
        return visibility
    diag = mesh.bbox()["diag"]
    radius = diag if radius_m is None else float(radius_m)
    if not np.isfinite(radius) or radius <= 0:
        raise AttaError("bad_arg", "expected a finite positive AO radius", path="radius_m")
    epsilon = max(diag * 1e-7, np.spacing(np.abs(mesh.verts).max()) * 8)
    tree = get_bvh(mesh)
    normals = vertex_normals(mesh)
    rng = np.random.default_rng(seed)
    j = np.arange(rays)
    r2 = (j + .5) / rays
    r, z = np.sqrt(r2), np.sqrt(1. - r2)
    phi = j * (np.pi * (3. - np.sqrt(5.)))
    chunk = max(1, 16384 // rays)
    for start in range(0, len(normals), chunk):
        sl = slice(start, start + chunk)
        n = normals[sl]
        tangent = np.cross(np.eye(3)[np.argmin(np.abs(n), axis=1)], n)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-15)
        bitangent = np.cross(n, tangent)
        angle = phi + rng.uniform(0., 2 * np.pi, (len(n), 1))
        dirs = ((r * np.cos(angle))[..., None] * tangent[:, None]
                + (r * np.sin(angle))[..., None] * bitangent[:, None]
                + z[None, :, None] * n[:, None])
        origins = np.repeat(mesh.verts[sl] + epsilon * n, rays, axis=0)
        hits = tree.raycast_first(origins, dirs.reshape(-1, 3), t_min=epsilon, t_max=radius)
        visibility[sl] = np.isinf(hits.reshape(-1, rays)).mean(axis=1)
    return visibility


def _occluded(mesh, visibility, strength):
    factors = vertex_factors(mesh)
    if factors is None:
        factors = np.ones((len(mesh.verts), 4), dtype=np.float32)
    factors[:, :3] *= 1 - strength * (1 - visibility[:, None])
    return factors


def bake_scene_ao(meshes):
    """Bake once across parts so neighbouring objects can occlude each other."""
    from .mesh import concat

    visibility = bake_vertex_ao(meshes[0] if len(meshes) == 1 else concat(meshes))
    out, start = [], 0
    for mesh in meshes:
        end = start + len(mesh.verts)
        factors = _occluded(mesh, visibility[start:end], .45)
        out.append(Mesh(mesh.verts, mesh.faces, {**mesh.meta, "_vertex_factors": factors}))
        start = end
    return out


def apply_appearance(mesh, *, material=None, material_map=None, bake_ao=False,
                     ao_strength=0.45, compute_uv=False):
    """Shallow-copy geometry and add linear vertex colours and optional UVs.

    Vertices on a boundary carry the mean of incident face colours for simple
    consumers. The tag map and separate multipliers preserve sharp boundaries
    in the native preview, viewer and glTF.
    """
    meta = dict(mesh.meta)
    if material is None:
        material = meta.get("material")
    if material is None:
        material = materials.DEFAULT if meta.get("vertex_colors") is None else [1., 1., 1.]
    if material_map is None:
        material_map = meta.get("material_map") or {}
    colors, _ = resolve_face_colors(mesh, material=material, material_map=material_map)
    n = len(mesh.verts)
    rgba = np.zeros((n, 4), dtype=np.float32)
    for col in mesh.faces.T:
        np.add.at(rgba, col, colors)
    counts = np.bincount(mesh.faces.ravel(), minlength=n)
    rgba /= np.maximum(counts, 1)[:, None]
    rgba[counts == 0] = resolve_color_rgba(material)[0]
    if bake_ao:
        strength = _unit(ao_strength, "ao_strength")
        factors = _occluded(mesh, bake_vertex_ao(mesh), strength)
    else:
        factors = vertex_factors(mesh)
    if factors is not None:
        rgba *= factors
    meta.update(material=material, material_map=dict(material_map),
                vertex_colors=rgba, _vertex_factors=factors)
    if compute_uv:
        meta["uvs"], meta["uv_faces"] = compute_box_uv(mesh)
    return Mesh(mesh.verts, mesh.faces, meta)
