# Optional Atta CPU kernels

Atta runs the NumPy implementations out of the box. This independent PyO3
extension accelerates flat BVH queries and the Godunov update for sparse SDF
bricks. It does not change the Python package build.

## Build and check

Use a Rust toolchain and a Python environment with NumPy and maturin. From
the repository root, with that environment active, run

```sh
maturin develop --release --manifest-path native/atta_accel/Cargo.toml
python -c "from atta._accel import accel_info; print(accel_info())"
python -m pytest tests/test_wp12_perf_cache.py tests/test_bvh_kernel.py tests/test_wp8_interval_openvdb.py
```

The extension is named `_atta_native`. Atta checks for it on first use.
`ATTA_ACCEL=numpy` forces NumPy for comparisons. The registry reports Numba
availability separately. It does not import a JIT or compile code at startup.
First-hit queries with a normal filter use NumPy.

## Array contract, API version 1

All buffers use native byte order. Distances and coordinates use metres.
The kernels borrow input arrays and allocate outputs. Keep inputs unchanged
until the call returns.

Both BVH calls take a tuple produced by `atta._accel._tree_buffers`. For
`N` nodes and `T` triangles, the tuple follows this order.

| Arrays | Dtype | Shape per array |
| --- | --- | --- |
| `bmin`, `bmax` | float64 | (N, 3) |
| `left`, `tri_start`, `tri_end` | int64 | (N,) |
| `v0`, `e1`, `e2` | float64 | (T, 3) |
| `faces_orig_idx` | int64 | (T,) |
| `tmin`, `tmax` | float64 | (T, 3) |
| `(packet_size, pair_limit, leaf_size)` | positive integers | 3-tuple |

Node 0 is the root. A leaf has `left = -1`. Each right child immediately
follows the left child. Each node spans `[tri_start, tri_end)`. Original
triangle bounds and batch limits preserve NumPy's projection and pruning order
when several triangles share a vertex.

* `bvh_closest_points(buffers, points, max_dist)` takes float64 points of
  shape (Q, 3) and an inclusive scalar limit. It returns float64 distances
  (Q,), float64 positions (Q, 3), int64 face indices (Q,) and float64
  barycentrics (Q, 3). Ties select the lowest original face number. Misses
  yield positive infinity, NaN coordinates and weights, and face -1.
* `bvh_raycast_first(buffers, origins, dirs, t_min, t_max)` takes float64
  origins and directions (Q, 3), a scalar lower bound and float64 upper
  bounds (Q,). Both bounds are inclusive. The float64 result (Q,) uses
  positive infinity for misses. Direction vectors can have any length.
* `eikonal_step_narrowband(halo, speed, fixed, h)` takes C-contiguous arrays
  in row-major brick order. The inputs are float64 halo data
  (B, 10, 10, 10), float64 CFL-scaled smoothed signs (B, 8, 8, 8), float32
  subcell distances (B, 8, 8, 8) and scalar voxel spacing. A NaN subcell
  distance selects the upwind update. The float64 output (B, 8, 8, 8)
  passes through the same band clipping and freeze mask as NumPy.
