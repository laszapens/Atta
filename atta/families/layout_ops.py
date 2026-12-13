"""Scene features. Explicit *_mm arguments always use millimetres, angles use degrees."""

from ..errors import AttaError
from ..features import register_op


def _pair(meshes, order):
    if len(meshes) != 2:
        raise AttaError("bad_arg", f"expected exactly two inputs [{order}]", path="inputs")
    return meshes


def _place(*, meshes, **args):
    from ..layout import place_on_mm

    return place_on_mm(*_pair(meshes, "item, surface"), **args)


def _scatter(*, meshes, **args):
    from ..layout import scatter_on_surface_mm

    mesh, report = scatter_on_surface_mm(*_pair(meshes, "surface, item"), **args)
    mesh.meta["scatter"] = report
    return mesh


def _distribute(*, mesh, curve_mm, **args):
    from ..layout import distribute_along_curve_mm

    return distribute_along_curve_mm(curve_mm, mesh, **args)


def register():
    # min_inputs makes the registry forward every connected mesh to a family op.
    register_op("place_on", {
        "required": (), "arity": 2, "min_inputs": 2,
        "optional": ("align", "offset_mm", "raycast", "slope_align"),
        "args": {"align": "anything", "offset_mm": "vec3", "raycast": "bool", "slope_align": "bool"},
        "doc": "Rest inputs=[item, surface] at a named edge, centre or world XY (mm). Returns the item.",
    }, _place)
    register_op("scatter_on", {
        "required": (), "arity": 2, "min_inputs": 2,
        "optional": ("count", "min_dist_mm", "normal_align", "up_bias", "scale_range",
                     "yaw_random", "slope_max_deg", "z_range_mm", "seed"),
        "ints": ("count", "seed"),
        "args": {"min_dist_mm": "length", "normal_align": "bool", "up_bias": "number",
                 "scale_range": "anything", "yaw_random": "bool", "slope_max_deg": "number",
                 "z_range_mm": "anything"},
        "doc": "Scatter inputs=[surface, item] by area with seeded spacing (mm). Returns the instances.",
    }, _scatter)
    register_op("distribute_along_curve", {
        "required": ("curve_mm",), "arity": 1,
        "optional": ("count", "align_tangent", "twist_deg", "scale_end"),
        "ints": ("count",),
        "args": {"curve_mm": "mat3", "align_tangent": "bool", "twist_deg": "number", "scale_end": "number"},
        "doc": "Repeat inputs=[item] at equal arc lengths along curve_mm, local +Y tangent.",
    }, _distribute)


register()
