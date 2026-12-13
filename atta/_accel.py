"""Optional CPU kernels. Importing this registry performs no backend probes.

Set ATTA_ACCEL=numpy to force the reference paths. Numba availability is
informational. The default installation requires neither a JIT nor a compiler.
"""
from __future__ import annotations

from functools import lru_cache
import importlib
import importlib.util
import os

_KERNELS = ("bvh_closest_points", "bvh_raycast_first", "eikonal_step_narrowband")


@lru_cache(maxsize=1)
def _native():
    for name in ("_atta_native", "atta._atta_native"):
        try:
            module = importlib.import_module(name)
        except (ImportError, OSError, RuntimeError, ValueError, AttributeError, TypeError):
            continue
        if getattr(module, "API_VERSION", None) == 1:
            return module
    return None


def _kernel(name):
    if os.environ.get("ATTA_ACCEL", "").lower() == "numpy":
        return None
    fn = getattr(_native(), name, None)
    return fn if callable(fn) else None


def accel_info():
    """Report the selected backend for each kernel without importing Numba."""
    kernels = {name: "native" if _kernel(name) else "numpy" for name in _KERNELS}
    native = "native" in kernels.values()
    try:
        numba = importlib.util.find_spec("numba") is not None
    except (ImportError, OSError, ValueError):
        numba = False
    return dict(backend="native" if native else "numpy", native=native, numba=numba,
                kernels=kernels)


def _tree_buffers(tree):
    """Flat BVH ABI v1. Each right child immediately follows its left sibling."""
    import numpy as np
    from .bvh import _PACKET, _PAIR_LIMIT

    return (tree.bmin, tree.bmax, np.ascontiguousarray(tree.left, dtype=np.int64),
            np.ascontiguousarray(tree.tri_start, dtype=np.int64),
            np.ascontiguousarray(tree.tri_end, dtype=np.int64), tree.v0, tree.e1, tree.e2,
            np.ascontiguousarray(tree.faces_orig_idx, dtype=np.int64), tree.tmin, tree.tmax,
            (_PACKET, _PAIR_LIMIT, tree.leaf_size))


def bvh_closest_points(tree, points, max_dist, return_barycentrics):
    import numpy as np

    kernel = _kernel("bvh_closest_points")
    if kernel is not None:
        try:
            result = kernel(_tree_buffers(tree), points, max_dist)
            n = len(points)
            layout = [((n,), np.float64), ((n, 3), np.float64),
                      ((n,), np.int64), ((n, 3), np.float64)]
            if len(result) == 4 and all(isinstance(a, np.ndarray) and a.shape == shape
                                        and a.dtype == dtype
                                        for a, (shape, dtype) in zip(result, layout)):
                return result if return_barycentrics else result[:3]
        except (TypeError, ValueError, RuntimeError, OverflowError):
            pass
    return tree._closest_points_numpy(points, max_dist, return_barycentrics)


def bvh_raycast_first(tree, origins, dirs, t_min, limit, normals, min_dot):
    import numpy as np

    kernel = _kernel("bvh_raycast_first")
    if kernel is not None and min_dot is None:
        try:
            result = kernel(_tree_buffers(tree), origins, dirs, t_min, np.ascontiguousarray(limit))
            if (isinstance(result, np.ndarray) and result.shape == (len(origins),)
                    and result.dtype == np.float64):
                return result
        except (TypeError, ValueError, RuntimeError, OverflowError):
            pass
    return tree._raycast_first_numpy(origins, dirs, t_min, limit, normals, min_dot)


def eikonal_step_narrowband(halo, speed, fixed, h):
    """Godunov update on (B, 8, 8, 8) cells with one ghost layer on each side.

    speed is the frozen smoothed sign times CFL. NaNs in the float32 fixed
    field mark the cells to update. Arithmetic and the result use float64.
    """
    import numpy as np

    kernel = _kernel("eikonal_step_narrowband")
    if kernel is not None:
        try:
            result = kernel(halo, speed, fixed, h)
            if (isinstance(result, np.ndarray) and result.shape == speed.shape
                    and result.dtype == np.float64):
                return result
        except (TypeError, ValueError, RuntimeError, OverflowError):
            pass
    center = halo[:, 1:-1, 1:-1, 1:-1]
    direction = np.sign(speed)
    norm2 = np.zeros_like(speed)
    backward = np.empty_like(speed)
    forward = np.empty_like(speed)
    for axis in range(1, 4):
        view = halo.swapaxes(1, axis)
        left = view[:, :-2, 1:-1, 1:-1].swapaxes(1, axis)
        right = view[:, 2:, 1:-1, 1:-1].swapaxes(1, axis)
        np.subtract(center, left, out=backward)
        np.subtract(center, right, out=forward)
        backward *= direction
        forward *= direction
        np.maximum(backward, forward, out=backward)
        np.maximum(backward, 0., out=backward)
        np.square(backward, out=backward)
        norm2 += backward
    np.sqrt(norm2, out=norm2)
    updated = center + speed * (h - norm2)
    np.copyto(updated, fixed, where=~np.isnan(fixed))
    return updated
