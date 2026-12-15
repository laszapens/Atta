"""Lazy Spec v3 adapters for polygon-cage authoring.

Pass the graph's length scale through to the cage parser so nested edit
coordinates and primitive dimensions share exactly one unit conversion.
"""

from __future__ import annotations

from ..features import register_op


def _prepare(args, scale, path):
    return dict(args, _unit=scale)


def _register(name, required, kinds, doc):
    def build(**kwargs):
        from .. import quad_ops
        return getattr(quad_ops, name)(**kwargs)

    build.prepare = _prepare
    register_op(name, {
        "required": required,
        "optional": tuple(key for key in kinds if key not in required),
        "arity": int(name == "quad_edit"),
        "args": kinds,
        "doc": doc,
    }, build)


_register("quad_box", ("size",), {
    "size": "vec3", "center": "vec3", "subdiv": "anything", "tags": "anything",
}, "Closed, tagged quad box in mm. subdiv=[nx,ny,nz] counts cells on each axis.")

_register("quad_cylinder", ("radius", "height"), {
    "radius": "length", "height": "length", "center": "vec3", "axis": "enum:x|y|z",
    "segments": ("int", 4), "rings": ("int", 1), "cap_rings": ("int", 1), "tags": "anything",
}, "Closed quad cylinder in mm with even segments, axial rings and gridded caps.")

_register("quad_grid", ("size",), {
    "size": "anything", "center": "vec3", "subdiv": "anything",
    "thickness": "length", "tags": "anything",
}, "XY quad sheet in mm with size=[x,y], subdiv=[nx,ny]. Positive thickness closes the slab.")

_register("quad_edit", (), {
    "ops": "anything", "subdivide_levels": ("int", 0),
    "crease_angle_deg": "anything", "compute_uv": "bool",
}, "Edit one cage in sequence (mm, degrees) using extrude_face, inset_face, quad_bevel, "
   "loop_cut, bridge_loops, crease_edges, transform_faces, mirror_weld or tag_faces. "
   "Select by tag(s), normal, indices or bbox. Optional semi-sharp Catmull-Clark subdivision.")
