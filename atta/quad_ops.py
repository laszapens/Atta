"""Declarative polygon-cage modeling in mm and degrees.

All geometry below the argument boundary lives in metres. Edits work on
polygon corners, never the diagonals of the evaluation triangulation. Only
the optional final Catmull-Clark pass needs the subdivision backend.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping

import numpy as np

from ._polygons import corners, face_buffer, polygon_normal
from .errors import AttaError
from .mesh import Mesh
from .quadmesh import QuadMesh, _face_normals

__all__ = ["quad_box", "quad_cylinder", "quad_grid", "quad_edit"]

_MM = 0.001
_ORIGIN = (0, 0, 0)
_AXES = ("x", "y", "z")
_BOX_TAGS = ("bottom", "top", "front", "back", "left", "right")
# One million quads already produces a two-million-triangle evaluation mesh.
_MAX_CAGE_FACES = 1_000_000


def _bad(path, message, fix):
    raise AttaError("bad_arg", message, path=path, fix=fix)


def _budget(count, path):
    if count > _MAX_CAGE_FACES:
        _bad(path, f"cage exceeds {_MAX_CAGE_FACES} faces",
             "reduce the grid, ring counts, edit repetitions or subdivision levels")


def _number(value, path, low=None, high=None):
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))):
        _bad(path, "expected a finite number", "supply a number in model units")
    try:
        x = float(value)
    except OverflowError:
        x = math.inf
    if not math.isfinite(x) or (low is not None and x < low) or (high is not None and x > high):
        _bad(path, "number outside its allowed range",
             "use a finite number" + (f" >= {low}" if low is not None else "")
             + (f" <= {high}" if high is not None else ""))
    return x


def _positive(value, path):
    x = _number(value, path)
    if x <= 0:
        _bad(path, "expected a positive dimension", "supply a length greater than zero")
    return x


def _integer(value, path, low=1, high=None):
    x = _number(value, path, low, high)
    if not x.is_integer():
        _bad(path, "expected an integer", "use a whole number")
    return int(x)


def _vector(value, n, path, scalar=_number):
    if (not isinstance(value, (list, tuple, np.ndarray))
            or (isinstance(value, np.ndarray) and value.ndim != 1) or len(value) != n):
        _bad(path, f"expected a vector of length {n}", f"supply {n} finite coordinates")
    return np.array([scalar(v, f"{path}[{i}]") for i, v in enumerate(value)])


def _axis(value, path="axis"):
    if value not in _AXES:
        _bad(path, "invalid axis", "choose x, y or z")
    return _AXES.index(value)


def _tag(value, path):
    if not isinstance(value, str) or not value.strip() or "\n" in value or "\r" in value:
        _bad(path, "invalid face tag", "use a non-empty single-line string")
    return value


def _tags(tags, slots):
    if tags is None:
        return {}
    if not isinstance(tags, Mapping):
        _bad("tags", "invalid tag mapping", "use a dictionary of slot to tag name")
    for key, value in tags.items():
        if key not in slots:
            _bad("tags", f"unknown tag slot {key!r}", "choose from " + ", ".join(slots))
        _tag(value, "tags." + key)
    return tags


def _rect_args(kind, size, center, subdiv, tags, unit):
    n = 3 if kind == "quad_box" else 2
    counts = _vector(subdiv, n, "subdiv", _integer).tolist()
    x, y = counts[:2]
    _budget(x * y if n == 2 else 2 * (x * y + (x + y) * counts[2]), "subdiv")
    return (_vector(size, n, "size", _positive) * unit, _vector(center, 3, "center") * unit,
            counts, _tags(tags, _BOX_TAGS))


def _box_cage(size, center, subdiv, tags):
    # Integer lattice keys make opposite patches share exactly the same rim.
    verts, faces, names, ids = [], [], [], {}

    def vertex(axis, side, i, j):
        key = [0, 0, 0]
        key[axis] = side * subdiv[axis]
        key[(axis + 1) % 3], key[(axis + 2) % 3] = i, j
        key = tuple(key)
        if key not in ids:
            ids[key] = len(verts)
            verts.append(key)
        return ids[key]

    for k, slot in enumerate(_BOX_TAGS):
        axis, side = 2 - k // 2, k % 2
        for i in range(subdiv[(axis + 1) % 3]):
            for j in range(subdiv[(axis + 2) % 3]):
                f = tuple(vertex(axis, side, x, y) for x, y in (
                    (i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)))
                faces.append(f if side else f[::-1])
                names.append(tags.get(slot, slot))
    xyz = (np.asarray(verts) / subdiv - 0.5) * size + center
    return QuadMesh(xyz, faces, face_tags=names)


def _output(qm, op):
    qm.meta["op"] = op
    mesh = qm.to_mesh()
    a, b, c = (mesh.verts[col] for col in mesh.faces.T)
    normals = np.cross(b - a, c - a)
    if not len(normals) or not np.isfinite(normals).all() or np.any(~normals.any(axis=1)):
        _bad("ops", "edit produced empty or collapsed geometry",
             "reduce the edit distance or width and check the selected faces")
    return mesh


def quad_box(size, center=_ORIGIN, subdiv=(1, 1, 1), tags=None, *, _unit=_MM) -> Mesh:
    """Watertight gridded box. Front faces -Y, top faces +Z."""
    qm = _box_cage(*_rect_args("quad_box", size, center, subdiv, tags, _unit))
    return _output(qm.compute_box_uv(), "quad_box")


def quad_grid(size, center=_ORIGIN, subdiv=(1, 1), thickness=0, tags=None, *, _unit=_MM) -> Mesh:
    """Single-sided XY sheet, or a slab centered on the sheet for positive thickness."""
    dims, origin, counts, tags = _rect_args("quad_grid", size, center, subdiv, tags, _unit)
    depth = _number(thickness, "thickness", 0) * _unit
    if depth > 0:
        _budget(2 * (math.prod(counts) + sum(counts)), "subdiv")
        qm = _box_cage(np.r_[dims, depth], origin, counts + [1], tags).compute_box_uv()
    else:
        u, v = (np.linspace(-d / 2, d / 2, n + 1) for d, n in zip(dims, counts))
        x, y = np.meshgrid(u, v, indexing="ij")
        grid = np.stack([x, y, np.zeros_like(x)], axis=-1) + origin
        qm = QuadMesh.from_grid(grid, face_tag=tags.get("top", "top"))
    return _output(qm, "quad_grid")


def _cylinder_args(radius, height, center, axis, segments, rings, cap_rings, tags, unit):
    n = _integer(segments, "segments", 4)
    if n % 2:
        _bad("segments", "a quad cap needs an even perimeter", "use an even segment count >= 4")
    rings, cap_rings = _integer(rings, "rings"), _integer(cap_rings, "cap_rings")
    cap_cells = (n // 4) * (n // 2 - n // 4)
    _budget(n * (rings + 2 * (cap_rings - 1)) + 2 * cap_cells, "segments")
    return (_positive(radius, "radius") * unit, _positive(height, "height") * unit,
            _vector(center, 3, "center") * unit, _axis(axis), n,
            rings, cap_rings, _tags(tags, ("bottom", "top", "side")))


def _grid_cap(verts, rim, interior=None):
    """Fill a 2*(m+n) perimeter by transfinite interpolation of its four arcs."""
    m = len(rim) // 4
    n = len(rim) // 2 - m
    grid = np.empty((m + 1, n + 1), dtype=int)
    grid[:-1, 0], grid[m, :-1] = rim[:m], rim[m:m + n]
    grid[m:0:-1, n], grid[0, n:0:-1] = rim[m + n:2 * m + n], rim[2 * m + n:]
    for i in range(1, m):
        u = i / m
        for j in range(1, n):
            v = j / n
            bottom = (1 - u) * verts[grid[0, 0]] + u * verts[grid[m, 0]]
            top = (1 - u) * verts[grid[0, n]] + u * verts[grid[m, n]]
            p = ((1 - v) * (verts[grid[i, 0]] - bottom) + v * (verts[grid[i, n]] - top)
                 + (1 - u) * verts[grid[0, j]] + u * verts[grid[m, j]])
            if interior is None:
                grid[i, j] = len(verts)
                verts.append(p)
            else:
                grid[i, j] = interior(p)
    for i in range(m):
        for j in range(n):
            yield (grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1])


def quad_cylinder(radius, height, center=_ORIGIN, axis="z", segments=16, rings=1,
                  cap_rings=1, tags=None, *, _unit=_MM) -> Mesh:
    """All-quad cylinder with axial bands, optional support rings and gridded caps."""
    r, h, origin, ax, n, nr, nc, tags = _cylinder_args(
        radius, height, center, axis, segments, rings, cap_rings, tags, _unit)
    theta = np.arange(n) * (2 * np.pi / n)
    xy = np.column_stack((np.cos(theta), np.sin(theta))) * r
    verts, faces, names = [], [], []

    def ring(z, factor=1):
        start = len(verts)
        verts.extend(np.column_stack((xy * factor, np.full(n, z))))
        return list(range(start, start + n))

    def add(f, slot):
        faces.append(f[::-1] if slot == "bottom" else f)
        names.append(tags.get(slot, slot))

    def band(a, b, slot):
        for i in range(n):
            j = (i + 1) % n
            add((a[i], a[j], b[j], b[i]), slot)

    bottom = rim = ring(-h / 2)
    for z in np.linspace(-h / 2, h / 2, nr + 1)[1:]:
        top = ring(z)
        band(rim, top, "side")
        rim = top
    for slot, rim, z in (("bottom", bottom, -h / 2), ("top", top, h / 2)):
        for k in range(1, nc):
            inner = ring(z, 1 - k / nc)
            band(rim, inner, slot)
            rim = inner
        for f in _grid_cap(verts, rim):
            add(f, slot)
    # A cyclic permutation preserves handedness for all three axes.
    xyz = np.roll(np.asarray(verts), ax - 2, axis=1) + origin
    return _output(QuadMesh(xyz, faces, face_tags=names).compute_box_uv(), "quad_cylinder")


# ---------------------------------------------------------------- edit arguments

_FIELDS = {
    "extrude_face": ("distance", "select direction scale taper new_tag side_tag individual"),
    "inset_face": ("", "select thickness ratio depth inner_tag rim_tag individual"),
    "quad_bevel": ("width", "select segments crease bevel_tag angle_deg"),
    "loop_cut": ("axis", "cuts at"),
    "bridge_loops": ("select_a select_b", "segments smooth tag"),
    "crease_edges": ("weight", "select angle_deg"),
    "transform_faces": ("", "select translate rotate_deg scale pivot"),
    "mirror_weld": ("", "plane weld_tol remove_seam_faces"),
    "tag_faces": ("tag", "select"),
}


def _flag(value, path):
    if not isinstance(value, bool):
        _bad(path, "expected a boolean", "use true or false")
    return value


def _unit_vector(v, path):
    length = np.linalg.norm(v)
    if length == 0 or not np.isfinite(length):
        _bad(path, "undefined direction", "use a non-zero direction or a smaller face selection")
    return v / length


def _direction(value, path):
    if isinstance(value, str):
        if value not in ("+x", "-x", "+y", "-y", "+z", "-z"):
            _bad(path, "invalid direction", "use a signed axis such as +z or an XYZ vector")
        return np.eye(3)[_axis(value[1])] * (1 if value[0] == "+" else -1)
    return _unit_vector(_vector(value, 3, path), path)


def _selection(value, path, unit, *, edges=False, bridge=False):
    """Normalize selectors once, including nested length arguments."""
    if value is None or value == "all":
        return "all"
    if edges and value == "boundary":
        return value
    if not isinstance(value, Mapping) or not value:
        _bad(path, "expected a face selector", "use all, a tag, normal, indices or bbox")
    sel = dict(value)
    if edges and set(sel) == {"boundary"}:
        return {"boundary": _selection(sel["boundary"], path + ".boundary", unit)}
    if bridge and set(sel) == {"boundary"}:
        return {"boundary": _integer(sel["boundary"], path + ".boundary", 0)}
    if bridge and set(sel) == {"loop"}:
        loop = sel["loop"]
        if not isinstance(loop, (tuple, list)) or len(loop) < 3:
            _bad(path, "invalid boundary loop", "pass at least three ordered vertex indices")
        return {"loop": [_integer(v, path + ".loop", 0) for v in loop]}
    allowed = {"tag", "tags", "normal", "indices", "bbox"}
    if "normal" in sel or (edges and len(sel) == 1):
        allowed.add("angle_deg")
    if set(sel) - allowed:
        _bad(path, "unknown selection field", "choose from " + ", ".join(sorted(allowed)))
    if "tag" in sel:
        _tag(sel["tag"], path + ".tag")
    for key in ("tags", "indices"):
        if key in sel:
            if not isinstance(sel[key], (list, tuple)) or not sel[key]:
                _bad(path + "." + key, "expected a non-empty list", "supply one or more values")
            sel[key] = {_tag(v, path + ".tags") if key == "tags" else
                        _integer(v, path + ".indices", 0) for v in sel[key]}
    if "normal" in sel:
        sel["normal"] = _direction(sel["normal"], path + ".normal")
    if "angle_deg" in sel:
        sel["angle_deg"] = _number(sel["angle_deg"], path + ".angle_deg", 0, 180)
    if "bbox" in sel:
        box = sel["bbox"]
        if not isinstance(box, Mapping) or set(box) != {"min", "max"}:
            _bad(path + ".bbox", "invalid bounding box", "use min and max XYZ vectors")
        lo, hi = (_vector(box[k], 3, path + ".bbox." + k) * unit for k in ("min", "max"))
        if np.any(lo > hi):
            _bad(path + ".bbox", "inverted bounds", "use min <= max for each axis")
        sel["bbox"] = (lo, hi)
    return sel


def _parse_step(raw, unit):
    if not isinstance(raw, Mapping) or not isinstance(raw.get("op"), str) or raw["op"] not in _FIELDS:
        _bad("op", "unknown cage operation", "choose one of " + ", ".join(_FIELDS))
    o = dict(raw)
    op = o["op"]
    required, optional = _FIELDS[op]
    allowed = {"op", *required.split(), *optional.split()}
    for key in o:
        if key not in allowed:
            _bad(str(key), f"unexpected argument for {op}", "choose from " + ", ".join(sorted(allowed)))
    for key in required.split():
        if key not in o:
            _bad(key, f"{op} requires {key}", f"provide {key} for this edit")
    if "angle_deg" in o:
        if "select" in o:
            _bad("angle_deg", "two edge selectors", "place angle_deg inside select")
        o["select"] = {"angle_deg": o.pop("angle_deg")}
    for key in ("select", "select_a", "select_b"):
        if key in allowed:
            o[key] = _selection(o.get(key), key, unit, edges=op in ("crease_edges", "quad_bevel"),
                                bridge=op == "bridge_loops")
    for key in ("tag", "new_tag", "side_tag", "inner_tag", "rim_tag", "bevel_tag"):
        if key in o:
            _tag(o[key], key)
    for key in ("individual", "remove_seam_faces"):
        if key in o:
            _flag(o[key], key)
    for key in ("distance", "depth", "width", "thickness", "weld_tol"):
        if key in o:
            o[key] = _number(o[key], key) * unit
    for key in ("translate", "pivot", "rotate_deg"):
        if key in o:
            o[key] = _vector(o[key], 3, key) * (1 if key == "rotate_deg" else unit)
    if "scale" in o:
        n = 2 if op == "extrude_face" else 3
        s = o["scale"]
        o["scale"] = _vector([s] * n if np.isscalar(s) else s, n, "scale", _positive)
    if "segments" in o:
        o["segments"] = _integer(o["segments"], "segments", 1, 3 if op == "quad_bevel" else 8)
    for key in ("crease", "weight", "ratio", "smooth"):
        if key in o:
            o[key] = _number(o[key], key, 0, 10 if key in ("crease", "weight") else 1)
    if op == "extrude_face":
        if o.get("direction") is not None:
            o["direction"] = _direction(o["direction"], "direction")
        if o["distance"] == 0:
            _bad("distance", "zero extrusion", "use a non-zero distance in mm")
        taper = _number(o.get("taper", 0), "taper")
        if taper >= 1:
            _bad("taper", "taper would collapse the cap", "use a fractional taper below 1")
        o["scale"] = o.get("scale", np.ones(2)) * (1 - taper)
    elif op == "inset_face":
        if ("thickness" in o) == ("ratio" in o):
            _bad("thickness", "inset needs one size", "use either thickness in mm or ratio in 0..1")
        if "thickness" in o:
            _positive(o["thickness"], "thickness")
        if o.get("ratio") == 1:
            _bad("ratio", "inset would collapse the cap", "use a fraction less than 1")
    elif op == "quad_bevel":
        _positive(o["width"], "width")
    elif op == "mirror_weld":
        o["plane"] = _axis(o.get("plane", "x"), "plane")
        o["weld_tol"] = _number(o.get("weld_tol", 0.05 * _MM), "weld_tol", 0)
    elif op == "loop_cut":
        o["axis"] = _axis(o["axis"])
        if "at" in o:
            if "cuts" in o or not isinstance(o["at"], (tuple, list)) or not o["at"]:
                _bad("at", "invalid cut positions", "use either cuts or a list of coordinates")
            o["at"] = sorted({_number(x, "at") * unit for x in o["at"]})
        else:
            o["cuts"] = _integer(o.get("cuts", 1), "cuts", 1, 8)
    return o


def _steps(ops, subdivide_levels, crease_angle_deg, compute_uv, unit):
    if not isinstance(ops, (tuple, list)):
        _bad("ops", "expected a list of cage edits", "use an ordered array of op objects")
    levels = _integer(subdivide_levels, "subdivide_levels", 0)
    if crease_angle_deg is not None:
        crease_angle_deg = _number(crease_angle_deg, "crease_angle_deg", 0, 180)
    _flag(compute_uv, "compute_uv")
    steps = []
    for i, raw in enumerate(ops):
        try:
            steps.append(_parse_step(raw, unit))
        except AttaError as exc:
            exc.path = f"ops[{i}].{exc.path}"
            raise
    return steps, levels, crease_angle_deg


def validate_args(op, args):
    """Spec preflight for literal arguments. No geometry is built here."""
    if op == "quad_edit":
        _steps(args.get("ops", []), args.get("subdivide_levels", 0), args.get("crease_angle_deg"),
               args.get("compute_uv", True), _MM)
    elif op == "quad_cylinder":
        _cylinder_args(args.get("radius"), args.get("height"), args.get("center", _ORIGIN),
                       args.get("axis", "z"), args.get("segments", 16), args.get("rings", 1),
                       args.get("cap_rings", 1), args.get("tags"), _MM)
    else:
        _rect_args(op, args.get("size"), args.get("center", _ORIGIN),
                   args.get("subdiv", [1] * (3 if op == "quad_box" else 2)), args.get("tags"), _MM)
        if op == "quad_grid":
            _number(args.get("thickness", 0), "thickness", 0)


# ---------------------------------------------------------------- polygon topology

def _edge(a, b):
    return (a, b) if a < b else (b, a)


def _edges(f):
    return zip(f, f[1:] + f[:1])


def _incidence(faces, indices=None):
    table = defaultdict(list)
    for i in range(len(faces)) if indices is None else indices:
        for a, b in _edges(faces[i]):
            table[_edge(a, b)].append((i, a, b))
    return table


def _check_fans(faces):
    """Each vertex link must be one oriented cycle or one open chain.

    Counting edge incidences alone misses two surfaces pinched at one vertex.
    """
    links = defaultdict(dict)
    for face in faces:
        if len(set(face)) != len(face):
            _bad("ops", "a polygon repeats a vertex", "reduce the weld tolerance or edit width")
        for i, v in enumerate(face):
            incoming = face[i - 1]
            if incoming in links[v]:
                _bad("ops", "non-manifold edge or inconsistent winding",
                     "check the input winding and select disjoint, consistently oriented regions")
            links[v][incoming] = face[(i + 1) % len(face)]
    for v, link in links.items():
        starts = link.keys() - set(link.values())
        node = next(iter(starts or link))
        for _ in range(len(link)):
            if node not in link:
                break
            node = link.pop(node)
        if link or len(starts) > 1:
            _bad("ops", f"disconnected face fans at vertex {v}",
                 "avoid regions that touch at just one corner")


def _loops(edges):
    """Order directed boundary edges, with stable start vertices and loop order."""
    follow = dict(edges)
    if len(follow) != len(edges) or follow.keys() != set(follow.values()):
        _bad("select", "boundary branches or is open", "select a region bounded by simple loops")
    loops = []
    for start in sorted(follow):
        if start not in follow:
            continue
        loop, v = [], start
        while v in follow:
            loop.append(v)
            v = follow.pop(v)
        loops.append(loop)
    return loops


def _normals(qm):
    ids, sizes = face_buffer(qm.faces)
    return _face_normals(qm.verts, ids, *corners(sizes))


def _select(qm, sel):
    if sel == "all":
        return list(range(len(qm.faces)))
    if "indices" in sel and max(sel["indices"]) >= len(qm.faces):
        _bad("select.indices", "face index out of range", "index the current polygon cage from zero")
    choices = sorted(sel["indices"]) if "indices" in sel else range(len(qm.faces))
    result = []
    if "normal" in sel:
        matches = _normals(qm) @ sel["normal"] >= math.cos(math.radians(sel.get("angle_deg", 35))) - 1e-12
    for i in choices:
        if "tag" in sel and qm.face_tags[i] != sel["tag"]:
            continue
        if "tags" in sel and qm.face_tags[i] not in sel["tags"]:
            continue
        if "normal" in sel and not matches[i]:
            continue
        if "bbox" in sel:
            lo, hi = sel["bbox"]
            center = qm.verts[list(qm.faces[i])].mean(axis=0)
            if np.any(center < lo - 1e-12) or np.any(center > hi + 1e-12):
                continue
        result.append(i)
    if not result:
        _bad("select", "no cage faces matched", "check the current tags, normals, indices or bounds")
    return result


def _selected_edges(qm, sel):
    if sel == "all":
        return set(_incidence(qm.faces))
    if sel == "boundary":
        sel = "all"
    elif "boundary" in sel:
        sel = sel["boundary"]
    elif set(sel) == {"angle_deg"}:
        return set(qm.extract_sharp_edges(sel["angle_deg"]))
    return {edge for edge, uses in _incidence(qm.faces, _select(qm, sel)).items() if len(uses) == 1}


def _components(nodes, neighbors):
    seen = set()
    for i in sorted(nodes):
        if i in seen:
            continue
        group, stack = [], [i]
        seen.add(i)
        while stack:
            j = stack.pop()
            group.append(j)
            for k in neighbors.get(j, ()):
                if k not in seen:
                    stack.append(k)
                    seen.add(k)
        yield sorted(group)


class _Builder:
    """Rebuild faces, retaining authored corner UVs and per-vertex attributes.

    New points receive an explicit interpolation stencil. Compaction removes
    orphaned cap interiors and remaps only creases still present on the cage.
    """

    def __init__(self, qm):
        self.q = qm
        self.verts = list(qm.verts)
        self.weights = {key: list(values) for key, values in qm.weights.items()}
        self.vertex_creases = dict(qm.vertex_creases)
        self.creases = dict(qm.creases)
        self.faces, self.tags = [], []
        self.uvs = list(qm.uvs) if qm.uvs is not None else []
        self.uv_faces = []

    def vertex(self, point, source, weights=None):
        i = len(self.verts)
        self.verts.append(point)
        if isinstance(source, (int, np.integer)):
            if source in self.vertex_creases:
                self.vertex_creases[i] = self.vertex_creases[source]
            for values in self.weights.values():
                values.append(values[source])
        else:
            for values in self.weights.values():
                a = [values[v] for v in source]
                values.append(np.mean(a) if weights is None else np.dot(a, weights))
        return i

    def between(self, a, b, t, point=None):
        if point is None:
            point = (1 - t) * self.verts[a] + t * self.verts[b]
        return self.vertex(point, (a, b), (1 - t, t))

    def add(self, face, tag, uv=None):
        _budget(len(self.faces) + 1, "ops")
        self.faces.append(tuple(face))
        self.tags.append(tag)
        self.uv_faces.append(uv)

    def copy_face(self, i, face=None, tag=None):
        src = self.q.faces[i]
        face = src if face is None else tuple(face)
        if self.q.creases and face != src:
            for (a, b), (c, d) in zip(_edges(src), _edges(face)):
                w = self.q.creases.get(_edge(a, b))
                if w:
                    self.creases[_edge(c, d)] = w
        uv = self.q.uv_faces[i] if self.q.uv_faces is not None else None
        self.add(face, tag or self.q.face_tags[i], uv)

    def finish(self):
        if not self.faces:
            _bad("ops", "edit removed every face", "retain a non-empty cage")
        _check_fans(self.faces)
        used = sorted({v for f in self.faces for v in f})
        remap = dict(zip(used, range(len(used))))
        faces = [tuple(remap[v] for v in f) for f in self.faces]
        creases = {}
        if self.creases:
            for f in self.faces:
                for a, b in _edges(f):
                    w = self.creases.get(_edge(a, b))
                    if w:
                        creases[_edge(remap[a], remap[b])] = w
        result = QuadMesh(np.asarray(self.verts)[used], faces, creases=creases,
                          vertex_creases={remap[v]: w for v, w in self.vertex_creases.items() if v in remap},
                          weights={k: np.asarray(vals)[used] for k, vals in self.weights.items()},
                          face_tags=self.tags, meta=dict(self.q.meta))
        if self.uvs:
            if None in self.uv_faces:
                # Newly exposed strips have no source UVs. Project only these
                # patches, retaining authored seams on every inherited face.
                missing = [i for i, uv in enumerate(self.uv_faces) if uv is None]
                patches = QuadMesh(result.verts, [faces[i] for i in missing]).compute_box_uv()
                start = len(self.uvs)
                self.uvs.extend(patches.uvs)
                for i, uv in zip(missing, patches.uv_faces):
                    self.uv_faces[i] = tuple(start + v for v in uv)
            uv_used = sorted({v for f in self.uv_faces for v in f})
            uv_ids = dict(zip(uv_used, range(len(uv_used))))
            result.uvs = np.asarray(self.uvs)[uv_used]
            result.uv_faces = [tuple(uv_ids[v] for v in f) for f in self.uv_faces]
        return result


def _joined_cage(mesh):
    """Reassemble the authored cages saved by mesh.concat, in vertex order."""
    parts = mesh.meta.get("parts")
    if not isinstance(parts, list) or not parts:
        return None
    sources = [part.get("_quadmesh") if isinstance(part, Mapping) else None for part in parts]
    if not all(isinstance(q, QuadMesh) for q in sources):
        return None
    if (sum(len(q.verts) for q in sources) != len(mesh.verts)
            or sum(len(f) - 2 for q in sources for f in q.faces) != len(mesh.faces)):
        return None
    faces, tags, sharp, pins = [], [], {}, {}
    uvs, uv_faces = [], []
    offset = uv_offset = 0
    with_uv = all(q.uvs is not None for q in sources)
    for q in sources:
        faces.extend(tuple(v + offset for v in f) for f in q.faces)
        tags.extend(q.face_tags or ["surface"] * len(q.faces))
        sharp.update({(a + offset, b + offset): w for (a, b), w in q.creases.items()})
        pins.update({v + offset: w for v, w in q.vertex_creases.items()})
        if with_uv:
            uvs.append(q.uvs)
            uv_faces.extend(tuple(v + uv_offset for v in f) for f in q.uv_faces)
            uv_offset += len(q.uvs)
        offset += len(q.verts)
    names = sorted({name for q in sources for name in q.weights})
    weights = {name: np.concatenate([q.weights.get(name, np.zeros(len(q.verts))) for q in sources])
               for name in names}
    return QuadMesh(mesh.verts.copy(), faces, creases=sharp, vertex_creases=pins, weights=weights,
                    uvs=np.vstack(uvs) if with_uv else None, uv_faces=uv_faces if with_uv else None,
                    face_tags=tags, meta=dict(mesh.meta))


def _recover(mesh):
    if not isinstance(mesh, Mesh) or not len(mesh):
        _bad("mesh", "quad_edit needs a non-empty mesh", "supply one primitive or cage")
    src = mesh.meta.get("_quadmesh")
    if (isinstance(src, QuadMesh) and len(src.verts) == len(mesh.verts)
            and sum(len(f) - 2 for f in src.faces) == len(mesh.faces)):
        qm = src.copy()
        # Mesh.transform preserves metadata. Use the current world positions.
        qm.verts[:] = mesh.verts
    else:
        qm = _joined_cage(mesh)
        if qm is None:
            qm = QuadMesh.from_tri_mesh(mesh, crease_angle_deg=None)
    if qm.face_tags is None:
        qm.face_tags = ["surface"] * len(qm.faces)
        if mesh.meta.get("kind") == "box":
            for i, normal in enumerate(_normals(qm)):
                axis = np.abs(normal).argmax()
                qm.face_tags[i] = _BOX_TAGS[2 * (2 - axis) + int(normal[axis] > 0)]
    _check_fans(qm.faces)
    if any(len(f) == 3 for f in qm.faces):
        # A triangulation that could not be paired cleanly (e.g. a material
        # seam) needs a real polygon cage before any edge edit is applied.
        return _quadrangulate(qm)
    return qm


def _apply_edit(qm, o):
    op = o["op"]
    if op in ("extrude_face", "inset_face"):
        return _extend(qm, o)
    if op == "loop_cut":
        return _cut(qm, o)
    if op == "mirror_weld":
        return _mirror(qm, o)
    if op == "bridge_loops":
        return _bridge(qm, o)
    if op in ("crease_edges", "quad_bevel"):
        chosen = _selected_edges(qm, o["select"])
        if op == "quad_bevel":
            return _bevel(qm, chosen, o)
        for edge in sorted(chosen):
            if o["weight"]:
                qm.creases[edge] = o["weight"]
            else:
                qm.creases.pop(edge, None)
    elif op == "tag_faces":
        for i in _select(qm, o["select"]):
            qm.face_tags[i] = o["tag"]
    elif op == "transform_faces":
        indices = _select(qm, o["select"])
        ids = sorted({v for i in indices for v in qm.faces[i]})
        points = Mesh(qm.verts[ids], np.empty((0, 3), dtype=np.int64))
        qm.verts[ids] = points.transform(translate=o.get("translate", _ORIGIN),
                                         rotate_deg=o.get("rotate_deg", _ORIGIN),
                                         scale=o.get("scale", 1),
                                         pivot=o.get("pivot", points.verts.mean(axis=0))).verts
    return qm


def quad_edit(mesh, ops=(), subdivide_levels=0, crease_angle_deg=None, compute_uv=True,
              *, _unit=_MM) -> Mesh:
    """Apply edits to a private cage, optionally refining it with semi-sharp SubD.

    Selectors address the current polygon list, never triangle indices. Positive
    extrusion and inset depth point outward. Taper and inset ratio are fractions
    removed from the local cap size. Directed explicit bridge loops use vertex
    indices in a selector of the form {"loop": [0, 1, 2, 3]}.
    """
    steps, levels, angle = _steps(ops, subdivide_levels, crease_angle_deg, compute_uv, _unit)
    qm = _recover(mesh)
    for i, step in enumerate(steps):
        try:
            qm = _apply_edit(qm, step)
        except AttaError as exc:
            exc.path = f"ops[{i}]" + (f".{exc.path}" if exc.path and exc.path != "ops" else "")
            raise
    if compute_uv and qm.uvs is None:
        qm = qm.compute_box_uv()
    if angle is not None:
        qm.creases.update(dict.fromkeys(qm.extract_sharp_edges(angle), 10.0))
    if levels:
        count = sum(map(len, qm.faces))
        for _ in range(levels):
            _budget(count, "subdivide_levels")
            count *= 4
        from .subdiv import catmull_clark_quad
        qm = catmull_clark_quad(qm, levels=levels)
    return _output(qm, "quad_edit")


# ---------------------------------------------------------------- region edits

def _inset_positions(qm, ids, border, normal, width):
    """Intersect inward offset lines, including concave corners and holes."""
    v = qm.verts
    offsets = {}
    for loop in _loops(border):
        points = v[loop]
        edges = np.roll(points, -1, axis=0) - points
        inward = np.cross(normal, edges)
        lengths = np.linalg.norm(inward, axis=1)
        if np.any(lengths == 0):
            _bad("select", "edge parallel to inset normal", "use a planar region or individual faces")
        inward /= lengths[:, None]
        prev = np.roll(inward, 1, axis=0)
        denom = 1 + (prev * inward).sum(axis=1)
        if np.any(denom < 1e-10):
            _bad("select", "inset would fold at a corner", "use a simpler outline")
        delta = width * (prev + inward) / denom[:, None]
        # Collinear cuts are samples on one side, not additional miter corners.
        # Redistribute them between the moved endpoints in their original ratio.
        turns = np.flatnonzero(denom < 2 - 1e-10)
        for i, j in zip(turns, np.roll(turns, -1)):
            n = (j - i) % len(loop)
            if n <= 1:
                continue
            run = (i + np.arange(1, n)) % len(loop)
            t = np.linalg.norm(points[run] - points[i], axis=1) / np.linalg.norm(points[j] - points[i])
            delta[run] = delta[i] + t[:, None] * (delta[j] - delta[i])
        moved = points + delta
        if np.any(((np.roll(moved, -1, axis=0) - moved) * edges).sum(axis=1) <= 0):
            _bad("thickness", "inset collapses an edge", "reduce thickness or use a smaller ratio")
        offsets.update(zip(loop, delta))
    out = v[ids].copy()
    if len(offsets) < len(ids):
        # Extend the boundary motion to interior grid vertices. The affine fit
        # reproduces uniform rescaling of a rectangular or circular patch.
        basis = np.column_stack((v - out.mean(axis=0), np.ones(len(v))))
        coeff = np.linalg.lstsq(basis[list(offsets)], np.asarray(list(offsets.values())), rcond=None)[0]
        out += basis[ids] @ coeff
    for i, vid in enumerate(ids):
        if vid in offsets:
            out[i] = v[vid] + offsets[vid]
    return out


def _regions(qm, selected, normals, o):
    neighbors = defaultdict(list)
    individual = o.get("individual", False)
    # Adjacent coplanar individual extrusions of identical displacement
    # coincide. Share the edge instead of creating two internal side walls.
    merge_flat = o["op"] == "extrude_face" and np.all(o["scale"] == 1)
    for uses in _incidence(qm.faces, selected).values():
        if len(uses) != 2:
            continue
        i, j = uses[0][0], uses[1][0]
        if (not individual or (merge_flat and (
                o.get("direction") is not None or normals[i] @ normals[j] > 1 - 1e-12))):
            neighbors[i].append(j)
            neighbors[j].append(i)
    for group in _components(selected, neighbors):
        border = [(a, b) for uses in _incidence(qm.faces, group).values()
                  if len(uses) == 1 for _, a, b in uses]
        if not border and o["op"] == "inset_face":
            # A completely closed selection has no perimeter to offset.
            for i in group:
                yield [i], list(_edges(qm.faces[i]))
        else:
            yield group, border


def _extend(qm, o):
    extrude = o["op"] == "extrude_face"
    if not extrude and o.get("ratio") == 0 and not o.get("depth"):
        return qm
    selected = _select(qm, o["select"])
    normals = _normals(qm)
    out = _Builder(qm)
    caps, sides = {}, []
    for group, border in _regions(qm, selected, normals, o):
        ids = sorted({v for i in group for v in qm.faces[i]})
        pts = qm.verts[ids]
        center = pts.mean(axis=0)
        avg = normals[group].mean(axis=0)
        normal = _unit_vector(avg, "select") if np.linalg.norm(avg) > 1e-10 else None
        if extrude:
            direction = o.get("direction")
            if direction is None:
                direction = normal
            if direction is None:
                # Full shells and cylindrical bands have cancelling normals.
                local = defaultdict(list)
                for i in group:
                    for v in qm.faces[i]:
                        local[v].append(normals[i])
                direction = np.array([_unit_vector(np.sum(local[v], axis=0), "select") for v in ids])
            moved = pts + o["distance"] * direction
            if np.any(o["scale"] != 1):
                n = normal if normal is not None else _unit_vector(o.get("direction", np.eye(3)[2]), "scale")
                ref = np.eye(3)[np.argmin(np.abs(n))]
                u = _unit_vector(ref - n * (ref @ n), "scale")
                basis = np.column_stack((u, np.cross(n, u)))
                moved += ((pts - center) @ basis * (o["scale"] - 1)) @ basis.T
        else:
            if normal is None:
                _bad("select", "inset has no common normal", "use a planar patch or individual=true")
            if "thickness" in o:
                moved = _inset_positions(qm, ids, border, normal, o["thickness"])
            else:
                moved = pts + (center - pts) * o["ratio"]
            moved += normal * o.get("depth", 0)
        new = {v: out.vertex(p, v) for v, p in zip(ids, moved)}
        for i in group:
            caps[i] = tuple(new[v] for v in qm.faces[i])
        for a, b in border:
            sides.append((a, b, new[b], new[a]))
    for i in range(len(qm.faces)):
        label = o.get("new_tag" if extrude else "inner_tag") if i in caps else None
        out.copy_face(i, caps.get(i), label)
    for side in sides:
        out.add(side, o.get("side_tag", "side") if extrude else o.get("rim_tag", "rim"))
    return out.finish()


# ---------------------------------------------------------------- cuts and symmetry

def _quadrangulate(qm):
    """Linear face split for cuts through corners or adjacent edges.

    Split shared edges on both incident faces, including uncut neighbors. This
    prevents T-junctions and keeps the cut exactly on its plane, without any
    smoothing or semi-sharp decay.
    """
    if all(len(f) == 4 for f in qm.faces):
        return qm
    out = _Builder(qm)
    mid, uv_mid = {}, {}
    for i, f in enumerate(qm.faces):
        center = out.vertex(qm.verts[list(f)].mean(axis=0), f)
        ring, uv_ring = [], []
        for a, b in _edges(f):
            edge = _edge(a, b)
            if edge not in mid:
                m = mid[edge] = out.between(a, b, 0.5)
                if edge in qm.creases:
                    out.creases[_edge(a, m)] = out.creases[_edge(m, b)] = qm.creases[edge]
            ring.append(mid[edge])
        if qm.uv_faces is not None:
            uv = qm.uv_faces[i]
            uv_center = len(out.uvs)
            out.uvs.append(qm.uvs[list(uv)].mean(axis=0))
            for a, b in _edges(uv):
                edge = _edge(a, b)
                if edge not in uv_mid:
                    uv_mid[edge] = len(out.uvs)
                    out.uvs.append((qm.uvs[a] + qm.uvs[b]) / 2)
                uv_ring.append(uv_mid[edge])
        for j, v in enumerate(f):
            child_uv = (uv[j], uv_ring[j], uv_center, uv_ring[j - 1]) if uv_ring else None
            out.add((v, ring[j], center, ring[j - 1]), qm.face_tags[i], child_uv)
    return out.finish()


def _slice(qm, axis, at, *, keep_positive=False):
    """Split every intersected polygon, using one intersection per cage edge."""
    d = qm.verts[:, axis] - at
    eps = 32 * np.finfo(float).eps * max(abs(at), np.abs(d).max())
    d[np.abs(d) <= eps] = 0
    if not (d.min() < 0 < d.max()):
        return qm
    qm.verts[d == 0, axis] = at
    out = _Builder(qm)
    splits, uv_splits = {}, {}
    for i, face in enumerate(qm.faces):
        signs = d[list(face)]
        if signs.min() >= 0 or signs.max() <= 0:
            if not keep_positive or signs.min() >= 0:
                out.copy_face(i)
            continue
        if sum(d[a] * d[b] < 0 for a, b in _edges(face)) > 2:
            _bad("at", "plane crosses a folded polygon more than twice",
                 "move the cut or split the folded patch first")
        uv = qm.uv_faces[i] if qm.uv_faces is not None else None
        polygons = ([], [])
        tex = ([], [])
        for j, (a, b) in enumerate(_edges(face)):
            for k, inside in enumerate((d[a] >= 0, d[a] <= 0)):
                if inside:
                    polygons[k].append(a)
                    if uv is not None:
                        tex[k].append(uv[j])
            if d[a] * d[b] >= 0:
                continue
            edge = _edge(a, b)
            t = d[a] / (d[a] - d[b])
            if edge not in splits:
                v = splits[edge] = out.between(a, b, t)
                out.verts[v][axis] = at
                if edge in qm.creases:
                    out.creases[_edge(a, v)] = out.creases[_edge(v, b)] = qm.creases[edge]
            if uv is not None:
                first, second = uv[j], uv[(j + 1) % len(face)]
                key = (edge, _edge(first, second))
                if key not in uv_splits:
                    uv_splits[key] = len(out.uvs)
                    out.uvs.append((1 - t) * qm.uvs[first] + t * qm.uvs[second])
            for k in range(2):
                polygons[k].append(splits[edge])
                if uv is not None:
                    tex[k].append(uv_splits[key])
        for k in range(1 if keep_positive else 2):
            out.add(polygons[k], qm.face_tags[i], tuple(tex[k]) if uv is not None else None)
    return out.finish()


def _cut(qm, o):
    axis = o["axis"]
    positions = o.get("at")
    if positions is None:
        x = qm.verts[:, axis]
        positions = np.linspace(x.min(), x.max(), o["cuts"] + 2)[1:-1]
    for at in positions:
        qm = _slice(qm, axis, at)
    return _quadrangulate(qm)


def _mirror(qm, o):
    axis, tol = o["plane"], o["weld_tol"]
    qm.verts[np.abs(qm.verts[:, axis]) <= tol, axis] = 0
    if np.all(qm.verts[:, axis] == 0):
        return qm
    # A straddling cage is bisected first so the reflected surfaces never
    # overlap the opposite half. A wholly negative input is also a valid half.
    qm = _slice(qm, axis, 0, keep_positive=True)
    on_plane = qm.verts[:, axis] == 0
    seam = {i for i, f in enumerate(qm.faces) if on_plane[list(f)].all()}
    remove = o.get("remove_seam_faces", True)
    # An explicitly retained cap must stay a separate closed shell, since
    # welding it to both sides would give three faces on each perimeter edge.
    separate = set() if remove else {v for i in seam for v in qm.faces[i]}
    out = _Builder(qm)
    reflected = {}
    for i, p in enumerate(qm.verts):
        if on_plane[i] and i not in separate:
            reflected[i] = i
        else:
            xyz = p.copy()
            xyz[axis] *= -1
            reflected[i] = out.vertex(xyz, i)
    for i, _face in enumerate(qm.faces):
        if not (remove and i in seam):
            out.copy_face(i)
    for i, face in enumerate(qm.faces):
        if remove and i in seam:
            continue
        uv = qm.uv_faces[i][::-1] if qm.uv_faces is not None else None
        out.add(tuple(reflected[v] for v in reversed(face)), qm.face_tags[i], uv)
    for (a, b), w in qm.creases.items():
        out.creases[_edge(reflected[a], reflected[b])] = w
    return _quadrangulate(out.finish())


# ---------------------------------------------------------------- bridges

def _bridge_end(qm, sel, table):
    """Orient one mouth in the direction a removed cap would have used."""
    open_edges = [(uses[0][2], uses[0][1]) for uses in table.values() if len(uses) == 1]
    if "boundary" in sel:
        loops = _loops(open_edges)
        if sel["boundary"] >= len(loops):
            _bad("select", "boundary loop index out of range", "choose an existing open boundary")
        return loops[sel["boundary"]], set()
    if "loop" in sel:
        loop = sel["loop"]
        if loop[0] == loop[-1]:
            loop = loop[:-1]
        if len(set(loop)) != len(loop) or len(loop) < 3:
            _bad("select", "loop repeats vertices", "use one simple perimeter")
        for ordered in (loop, loop[::-1]):
            if set(_edges(ordered)) <= set(open_edges):
                return ordered, set()
        _bad("select", "loop does not follow a boundary", "provide ordered open boundary vertices")
    if "bbox" in sel and len(sel) == 1 and open_edges:
        lo, hi = sel["bbox"]
        matches = [ring for ring in _loops(open_edges)
                   if (qm.verts[ring] >= lo - 1e-12).all() and (qm.verts[ring] <= hi + 1e-12).all()]
        if len(matches) == 1:
            return matches[0], set()
    selected = _select(qm, sel)
    border = [(a, b) for uses in _incidence(qm.faces, selected).values() if len(uses) == 1
              for _, a, b in uses]
    loops = _loops(border)
    existing = [ring for ring in loops if all(len(table[_edge(a, b)]) == 1 for a, b in _edges(ring))]
    if len(existing) == 1:
        return existing[0][::-1], set()
    if len(loops) != 1 or any(len(table[_edge(a, b)]) != 2 for a, b in border):
        _bad("select", "bridge needs one mouth per selector",
             "select a disk of cap faces or one open boundary loop at each end")
    return loops[0], set(selected)


def _align_loops(verts, a, b):
    # The two join boundaries must have opposite winding. Resolve the cyclic
    # offset in a common frame, so even parallel, outward-facing sockets can
    # form an arch without a half twist.
    b = b[::-1]
    p, q = verts[a], verts[b]
    na, nb = polygon_normal(p), polygon_normal(q)
    direction = q.mean(axis=0) - p.mean(axis=0)
    p, q = p - p.mean(axis=0), q - q.mean(axis=0)
    if na @ nb < -1 + 1e-8:
        across = _unit_vector(direction - na * (na @ direction), "select_b")
        p = p - 2 * (p @ across)[:, None] * across
    else:
        cross = np.cross(na, nb)
        p += np.cross(cross, p) + np.cross(cross, np.cross(cross, p)) / (1 + na @ nb)
    costs = [np.sum((p - np.roll(q, -i, axis=0)) ** 2) for i in range(len(b))]
    shift = int(np.argmin(costs))
    return b[shift:] + b[:shift], na, -nb


def _bridge(qm, o):
    table = _incidence(qm.faces)
    a, cap_a = _bridge_end(qm, o["select_a"], table)
    b, cap_b = _bridge_end(qm, o["select_b"], table)
    if len(a) != len(b) or set(a) & set(b) or cap_a & cap_b:
        _bad("select_b", "bridge loops must be disjoint and have equal counts",
             "select two separate regions with matching boundary vertex counts")
    b, na, nb = _align_loops(qm.verts, a, b)
    out = _Builder(qm)
    tag = o.get("tag", "bridge")
    segments, smooth = o.get("segments", 1), o.get("smooth", 0.0)
    removed = cap_a | cap_b
    for i in range(len(qm.faces)):
        if i not in removed:
            out.copy_face(i)

    def band(first, second):
        for i in range(len(first)):
            out.add((first[i - 1], first[i], second[i], second[i - 1]), tag)

    p, q = qm.verts[a], qm.verts[b]
    travel = q.mean(axis=0) - p.mean(axis=0)
    if cap_a and cap_b and na @ travel < 0 and nb @ travel > 0:
        # Opposite full caps can already share the outer wall. In that case
        # form two annular lips before bridging the bore, avoiding doubled faces.
        links = dict(zip(a, b))
        for f in out.faces:
            for u, v in _edges(f):
                if u not in links:
                    continue
                d, e = qm.verts[links[u]] - qm.verts[u], qm.verts[v] - qm.verts[u]
                if d @ e > 0 and np.linalg.norm(np.cross(d, e)) <= 1e-10 * (d @ e):
                    break
            else:
                continue
            p = 0.8 * p + 0.2 * p.mean(axis=0)
            q = 0.8 * q + 0.2 * q.mean(axis=0)
            inner_a = [out.vertex(point, v) for point, v in zip(p, a)]
            inner_b = [out.vertex(point, v) for point, v in zip(q, b)]
            band(a, inner_a)
            band(inner_b, b)
            a, b = inner_a, inner_b
            break
        na, nb = -na, -nb
    previous = a
    span = np.linalg.norm(q - p, axis=1)[:, None]
    for j in range(1, segments):
        t = j / segments
        linear = (1 - t) * p + t * q
        curved = p + (3 - 2 * t) * t**2 * (q - p) + (
            2 * t * (1 - t) * span * ((1 - t) * na + t * nb))
        ring = [out.between(u, v, t, point)
                for u, v, point in zip(a, b, linear + smooth * (curved - linear))]
        band(previous, ring)
        previous = ring
    band(previous, b)
    return out.finish()


# ---------------------------------------------------------------- bevel strips

def _bevel_corners(qm, out, table, chosen, width):
    """Offset each connected fan sector between two selected edges once.

    Inward lines on the adjacent face planes define the miter. Faces connected
    through untouched edges must use the very same new vertex. At a terminating
    edge the remaining fan is truncated instead of pinching the strip to zero.
    """
    normals = _normals(qm)
    incident = defaultdict(list)
    for edge in table:
        for v in edge:
            incident[v].append(edge)
    corners_at, degree = {}, {}
    for v, edges in incident.items():
        k = sum(e in chosen for e in edges)
        if k == 0:
            continue
        degree[v] = k
        neighbors = defaultdict(list)
        faces, offsets, boundary = set(), defaultdict(list), defaultdict(list)
        for edge in edges:
            uses = table[edge]
            for i, a, b in uses:
                faces.add(i)
                if edge in chosen or len(uses) == 1:
                    vec = _unit_vector(np.cross(normals[i], qm.verts[b] - qm.verts[a]), "width")
                    (offsets if edge in chosen else boundary)[i].append(vec)
            if edge not in chosen and len(uses) == 2:
                i, j = uses[0][0], uses[1][0]
                neighbors[i].append(j)
                neighbors[j].append(i)
        if k == 1 and all(len(table[e]) == 2 for e in edges):
            # An isolated endpoint has no two separate sectors. Put a shared
            # point on every uncut spoke and trim the intervening face corners.
            spoke = {}
            for edge in edges:
                if edge in chosen:
                    continue
                u = edge[0] if edge[1] == v else edge[1]
                ray = _unit_vector(qm.verts[u] - qm.verts[v], "width")
                cosines = [d @ ray for i, _, _ in table[edge] for d in offsets[i]]
                amount = width / max(min(cosines, default=1), 1e-8)
                spoke[u] = out.vertex(qm.verts[v] + ray * amount, v)
            for i in faces:
                f = qm.faces[i]
                j = f.index(v)
                corners_at[i, v] = [spoke[u] for u in (f[j - 1], f[(j + 1) % len(f)]) if u in spoke]
            continue
        for group in _components(faces, neighbors):
            inset = [d for i in group for d in offsets[i]]
            planes = [normals[i] for i in group] + [d for i in group for d in boundary[i]]
            equations = inset + planes
            rhs = [width] * len(inset) + [0.0] * len(planes)
            delta = np.linalg.lstsq(equations, rhs, rcond=1e-10)[0]
            idx = out.vertex(qm.verts[v] + delta, v)
            for i in group:
                corners_at[i, v] = [idx]
    return corners_at, degree


def _bevel_patch(out, loop, v, degree, spans, tag):
    """Tile a junction with four-sided patches meeting at its center."""
    def fill(rim):
        for f in _grid_cap(out.verts, rim, lambda point: out.vertex(point, v)):
            out.add(f, tag)

    if len(loop) != degree * spans or degree < 3:
        out.add(loop, tag)
    elif degree == 4:
        fill(loop)
    else:
        half = spans // 2
        center = out.vertex(np.mean([out.verts[u] for u in loop], axis=0), v)
        # Radial lines from profile midpoints are shared by both patches.
        spokes = []
        for i in range(half, len(loop), spans):
            spokes.append([out.between(loop[i], center, j / half) for j in range(1, half)])
        for i in range(degree):
            rim = [loop[j % len(loop)] for j in range(i * spans - half, i * spans + half + 1)]
            fill(rim + spokes[i] + [center] + spokes[i - 1][::-1])


def _bevel(qm, chosen, o):
    if not chosen:
        return qm
    width, segments = o["width"], o.get("segments", 1)
    tag = o.get("bevel_tag", "bevel")
    table = _incidence(qm.faces)
    out = _Builder(qm)
    at, degree = _bevel_corners(qm, out, table, chosen, width)
    gaps = defaultdict(list)
    for i, f in enumerate(qm.faces):
        replacement = [at.get((i, v), [v]) for v in f]
        for j, (a, b) in enumerate(_edges(f)):
            u, v = replacement[j][-1], replacement[(j + 1) % len(f)][0]
            if (out.verts[v] - out.verts[u]) @ (qm.verts[b] - qm.verts[a]) <= 0:
                _bad("width", "bevel consumes an entire edge", "use a smaller width or fewer cuts")
            if len(replacement[j]) == 2:
                gaps[a].append(tuple(reversed(replacement[j])))
            if _edge(a, b) in qm.creases:
                out.creases[_edge(u, v)] = qm.creases[_edge(a, b)]
        face = tuple(v for row in replacement for v in row)
        if len(face) == len(f):
            out.copy_face(i, face)
        else:
            out.add(face, qm.face_tags[i])

    # At an odd-valence junction each profile span gets a collinear midpoint.
    # Thus a three-way corner can be tiled with quads even for a flat chamfer.
    # The requested number of angular segments is unchanged.
    split = any(k >= 3 and k != 4 for k in degree.values())
    profiles = {}

    def profile(v, other, start, end):
        key = (v, *_edge(start, end))
        if key in profiles:
            path = profiles[key]
            return path if path[0] == start else path[::-1]
        p, q = out.verts[start], out.verts[end]
        control = qm.verts[v]
        if degree[v] > 2:
            along = _unit_vector(qm.verts[other] - control, "width")
            control = control + along * (((p + q) / 2 - control) @ along)
        path = [start]
        for j in range(1, segments + 1):
            if j == segments:
                idx = end
            else:
                t = math.pi * j / (2 * segments)
                xyz = control + (1 - math.sin(t)) * (p - control) + (1 - math.cos(t)) * (q - control)
                idx = out.vertex(xyz, v)
            if split:
                path.append(out.between(path[-1], idx, 0.5))
            path.append(idx)
        profiles[key] = path
        return path

    for edge in sorted(chosen):
        uses = table[edge]
        i, a, b = uses[0]
        j = uses[1][0] if len(uses) == 2 else None
        left = profile(a, b, at[i, a][-1], at[j, a][0] if j is not None else a)
        right = profile(b, a, at[i, b][0], at[j, b][-1] if j is not None else b)
        for k in range(len(left) - 1):
            out.add((left[k], left[k + 1], right[k + 1], right[k]), tag)
            gaps[a].append((left[k + 1], left[k]))
            gaps[b].append((right[k], right[k + 1]))
        if "crease" in o:
            for k in (0, -1):
                out.creases[_edge(left[k], right[k])] = o["crease"]

    # A strip ending at a three-valent corner shares its entire end profile
    # with the third face. Insert its samples in that polygon. A separate cap
    # between a straight chamfer and its midpoint would have zero area.
    for (i, v), pair in at.items():
        if len(pair) != 2:
            continue
        path = profiles.get((v, *_edge(*pair)))
        if path is not None:
            face = out.faces[i]
            j = face.index(pair[0])
            path = path if path[0] == pair[0] else path[::-1]
            out.faces[i] = face[:j] + tuple(path) + face[j + 2:]
            gaps.pop(v, None)

    for v, edges in gaps.items():
        directed = set(edges)
        border = [(a, b) for a, b in edges if (b, a) not in directed]
        if not border:
            continue
        if {a for a, _ in border} != {b for _, b in border}:
            continue  # strip ends on the open boundary of a sheet
        for loop in _loops(border):
            _bevel_patch(out, loop, v, degree[v], segments * (2 if split else 1), tag)
    return _quadrangulate(out.finish())
