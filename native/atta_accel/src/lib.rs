//! Optional NumPy kernels. Geometry stays in metres and in the caller's BVH order.
use numpy::{
    ndarray::{Array2, Array4, ArrayView1, ArrayView2},
    IntoPyArray, PyArray1, PyArray2, PyArray4, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray4,
};
use pyo3::{exceptions::PyValueError, prelude::*};

type Point = [f64; 3];
type Buffers<'py> = (
    PyReadonlyArray2<'py, f64>, // lower and upper node bounds
    PyReadonlyArray2<'py, f64>,
    PyReadonlyArray1<'py, i64>, // left child, triangle range
    PyReadonlyArray1<'py, i64>,
    PyReadonlyArray1<'py, i64>,
    PyReadonlyArray2<'py, f64>, // triangle origin and edges
    PyReadonlyArray2<'py, f64>,
    PyReadonlyArray2<'py, f64>,
    PyReadonlyArray1<'py, i64>, // original face numbers
    PyReadonlyArray2<'py, f64>, // bounds before edge reconstruction
    PyReadonlyArray2<'py, f64>,
    (usize, usize, usize), // packet size, pair limit, leaf size
);

struct Tree<'a> {
    lo: ArrayView2<'a, f64>,
    hi: ArrayView2<'a, f64>,
    left: ArrayView1<'a, i64>,
    start: ArrayView1<'a, i64>,
    end: ArrayView1<'a, i64>,
    a: ArrayView2<'a, f64>,
    e1: ArrayView2<'a, f64>,
    e2: ArrayView2<'a, f64>,
    original: ArrayView1<'a, i64>,
    tmin: ArrayView2<'a, f64>,
    tmax: ArrayView2<'a, f64>,
    batch: (usize, usize, usize),
}

impl<'a> Tree<'a> {
    fn new(buf: &'a Buffers<'_>) -> PyResult<Self> {
        let tree = Self {
            lo: buf.0.as_array(),
            hi: buf.1.as_array(),
            left: buf.2.as_array(),
            start: buf.3.as_array(),
            end: buf.4.as_array(),
            a: buf.5.as_array(),
            e1: buf.6.as_array(),
            e2: buf.7.as_array(),
            original: buf.8.as_array(),
            tmin: buf.9.as_array(),
            tmax: buf.10.as_array(),
            batch: buf.11,
        };
        let n = tree.left.len();
        let t = tree.original.len();
        if tree.lo.dim() != (n, 3)
            || tree.hi.dim() != (n, 3)
            || tree.start.len() != n
            || tree.end.len() != n
            || tree.a.dim() != (t, 3)
            || tree.e1.dim() != (t, 3)
            || tree.e2.dim() != (t, 3)
            || tree.tmin.dim() != (t, 3)
            || tree.tmax.dim() != (t, 3)
            || tree.batch.0 == 0
            || tree.batch.1 == 0
            || tree.batch.2 == 0
            || (n == 0) != (t == 0)
        {
            return Err(PyValueError::new_err("inconsistent flat BVH dimensions"));
        }
        // Children are adjacent, have larger indices, and partition the parent.
        for i in 0..n {
            let (l, s, e) = (tree.left[i], tree.start[i], tree.end[i]);
            if s < 0 || s >= e || e > t as i64 || l < -1 {
                return Err(PyValueError::new_err("invalid BVH range"));
            }
            if l >= 0 {
                let left = l as usize;
                if left <= i
                    || left >= n - 1
                    || tree.start[left] != s
                    || tree.end[left] != tree.start[left + 1]
                    || tree.end[left + 1] != e
                {
                    return Err(PyValueError::new_err("invalid BVH children"));
                }
            }
        }
        if tree.original.iter().any(|&f| f < 0 || f >= t as i64) {
            return Err(PyValueError::new_err("invalid original triangle index"));
        }
        Ok(tree)
    }

    /// Reuse one stack across the packet. Deferred siblings see the new limit.
    fn visit(
        &self,
        stack: &mut Vec<(usize, f64)>,
        mut limit: f64,
        bound: impl Fn(usize) -> f64,
        mut triangle: impl FnMut(usize, f64) -> f64,
    ) {
        if self.left.is_empty() {
            return;
        }
        stack.push((0, bound(0)));
        while let Some((node, cost)) = stack.pop() {
            if !cost.is_finite() || cost > limit {
                continue;
            }
            let child = self.left[node];
            if child < 0 {
                for t in self.start[node]..self.end[node] {
                    limit = triangle(t as usize, limit);
                }
            } else {
                let l = child as usize;
                let (a, b) = (bound(l), bound(l + 1));
                if a <= b {
                    stack.push((l + 1, b));
                    stack.push((l, a));
                } else {
                    stack.push((l, a));
                    stack.push((l + 1, b));
                }
            }
        }
    }

    /// Follow the same near-first packets as the NumPy walk. Reconstruction
    /// from edges can move a shared vertex by one ulp. Tightening a triangle
    /// bound midway through a packet would then change which face wins.
    fn closest(
        &self,
        points: ArrayView2<'_, f64>,
        best: &mut [f64],
        faces: &mut [i64],
        mut save: impl FnMut(usize, Point, Point),
    ) {
        if self.left.is_empty() {
            return;
        }
        let (packet, pairs, leaf_size) = self.batch;
        let cost = |i, k| box_dist2(row(&points, i), row(&self.lo, k), row(&self.hi, k));
        for base in (0..points.nrows()).step_by(packet) {
            let end = base.saturating_add(packet).min(points.nrows());
            let mut limits = vec![0.; end - base];
            let mut stack = vec![(base..end).map(|i| (i, 0, cost(i, 0))).collect::<Vec<_>>()];
            while let Some(mut active) = stack.pop() {
                while active.len() < packet && !stack.is_empty() {
                    active.extend(stack.pop().unwrap());
                }
                if active.len() > packet {
                    stack.push(active.split_off(packet));
                }
                active.retain(|&(i, _, d)| d.is_finite() && d <= best[i]);
                let mut leaves = Vec::with_capacity(active.len());
                while !active.is_empty() {
                    let mut deferred = Vec::new();
                    active.retain_mut(|query| {
                        let (i, node, _) = *query;
                        if self.left[node] < 0 {
                            leaves.push((i, self.start[node] as usize, self.end[node] as usize));
                            return false;
                        }
                        let l = self.left[node] as usize;
                        let mut near = (i, l, cost(i, l));
                        let mut far = (i, l + 1, cost(i, l + 1));
                        if near.2 > far.2 {
                            std::mem::swap(&mut near, &mut far);
                        }
                        if far.2.is_finite() && far.2 <= best[i] {
                            deferred.push(far);
                        }
                        *query = near;
                        near.2.is_finite() && near.2 <= best[i]
                    });
                    if !deferred.is_empty() {
                        stack.push(deferred);
                    }
                }

                let mut project_batch = |ranges: &[(usize, usize, usize)]| {
                    limits.copy_from_slice(&best[base..end]);
                    if faces[base..end].iter().any(|&f| f < 0) {
                        for &(i, first, last) in ranges {
                            let p = row(&points, i);
                            let limit = &mut limits[i - base];
                            for t in first..last {
                                *limit = limit.min(dist2(p, row(&self.a, t)));
                            }
                        }
                    }
                    for &(i, first, last) in ranges {
                        let p = row(&points, i);
                        for t in first..last {
                            if box_dist2(p, row(&self.tmin, t), row(&self.tmax, t))
                                > limits[i - base]
                            {
                                continue;
                            }
                            let a = row(&self.a, t);
                            let (d2, q, weights) =
                                project(p, a, add(a, row(&self.e1, t)), add(a, row(&self.e2, t)));
                            let face = self.original[t];
                            if d2 < best[i] || (d2 == best[i] && (faces[i] < 0 || face < faces[i]))
                            {
                                best[i] = d2;
                                faces[i] = face;
                                save(i, q, weights);
                            }
                        }
                    }
                };
                if leaf_size > pairs {
                    for (i, first, last) in leaves {
                        for t in (first..last).step_by(pairs) {
                            project_batch(&[(i, t, t.saturating_add(pairs).min(last))]);
                        }
                    }
                } else {
                    for ranges in leaves.chunks(pairs / leaf_size) {
                        project_batch(ranges);
                    }
                }
            }
        }
    }
}

fn row(a: &ArrayView2<'_, f64>, i: usize) -> Point {
    [a[[i, 0]], a[[i, 1]], a[[i, 2]]]
}

fn add(a: Point, b: Point) -> Point {
    std::array::from_fn(|i| a[i] + b[i])
}

fn sub(a: Point, b: Point) -> Point {
    std::array::from_fn(|i| a[i] - b[i])
}

fn scale(a: Point, u: f64) -> Point {
    a.map(|v| v * u)
}

fn dot(a: Point, b: Point) -> f64 {
    // NumPy's contiguous 3-component einsum sums the even lanes first.
    a[0] * b[0] + a[2] * b[2] + a[1] * b[1]
}

fn cross(a: Point, b: Point) -> Point {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dist2(p: Point, q: Point) -> f64 {
    let d = sub(p, q);
    dot(d, d)
}

fn box_dist2(p: Point, lo: Point, hi: Point) -> f64 {
    let d = std::array::from_fn(|j| (lo[j] - p[j]).max(p[j] - hi[j]).max(0.));
    dot(d, d)
}

/// Signed subareas retain precision for skinny faces. Collinear faces test
/// all three segments, including collapsed edges.
fn project(p: Point, a: Point, b: Point, c: Point) -> (f64, Point, Point) {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let normal = cross(ab, ac);
    let va = dot(cross(sub(b, p), sub(c, p)), normal);
    let vb = dot(cross(ap, ac), normal);
    let vc = dot(cross(ab, ap), normal);
    let area = dot(normal, normal);
    if va >= 0. && vb >= 0. && vc >= 0. && area > 0. {
        let weights = [va / area, vb / area, vc / area];
        let q = add(add(a, scale(ab, weights[1])), scale(ac, weights[2]));
        return (dist2(p, q), q, weights);
    }
    let mut best = (f64::INFINITY, [f64::NAN; 3], [f64::NAN; 3]);
    for (sign, x, y, i, j) in [(vc, a, b, 0, 1), (vb, a, c, 0, 2), (va, b, c, 1, 2)] {
        if sign > 0. {
            continue;
        }
        let edge = sub(y, x);
        let length2 = dot(edge, edge);
        let u = if length2 > 0. {
            (dot(sub(p, x), edge) / length2).clamp(0., 1.)
        } else {
            0.
        };
        let q = add(x, scale(edge, u));
        let d2 = dist2(p, q);
        if d2 < best.0 {
            let mut weights = [0.; 3];
            weights[i] = 1. - u;
            weights[j] = u;
            best = (d2, q, weights);
        }
    }
    best
}

type Closest<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray2<f64>>,
);

#[pyfunction]
fn bvh_closest_points<'py>(
    py: Python<'py>,
    buffers: Buffers<'py>,
    points: PyReadonlyArray2<'py, f64>,
    max_dist: f64,
) -> PyResult<Closest<'py>> {
    let tree = Tree::new(&buffers)?;
    let points = points.as_array();
    if points.ncols() != 3 || max_dist.is_nan() || max_dist < 0. {
        return Err(PyValueError::new_err(
            "expected (N, 3) points and a nonnegative limit",
        ));
    }
    let n = points.nrows();
    let mut ds = vec![max_dist * max_dist; n];
    let mut qs = Array2::from_elem((n, 3), f64::NAN);
    let mut faces = vec![-1_i64; n];
    let mut bary = Array2::from_elem((n, 3), f64::NAN);
    py.allow_threads(|| {
        tree.closest(points, &mut ds, &mut faces, |i, q, weights| {
            for j in 0..3 {
                qs[[i, j]] = q[j];
                bary[[i, j]] = weights[j];
            }
        });
        for (d, face) in ds.iter_mut().zip(&faces) {
            *d = if *face < 0 { f64::INFINITY } else { d.sqrt() };
        }
    });
    Ok((
        ds.into_pyarray(py),
        qs.into_pyarray(py),
        faces.into_pyarray(py),
        bary.into_pyarray(py),
    ))
}

fn slab(lo: Point, hi: Point, o: Point, inv: Point, mut near: f64) -> f64 {
    let mut far = f64::INFINITY;
    for j in 0..3 {
        let a = (lo[j] - o[j]) * inv[j];
        let b = (hi[j] - o[j]) * inv[j];
        if a.is_nan() || b.is_nan() {
            // Parallel to the slab and exactly on a bounding plane.
            continue;
        }
        near = near.max(a.min(b));
        far = far.min(a.max(b));
    }
    if near <= far {
        near
    } else {
        f64::INFINITY
    }
}

fn ray_triangle(o: Point, d: Point, a: Point, e1: Point, e2: Point) -> Option<f64> {
    let h = cross(d, e2);
    let det = dot(e1, h);
    if det.abs() <= 8. * f64::EPSILON * (dot(e1, e1) * dot(h, h)).sqrt() {
        return None;
    }
    let inv = det.recip();
    let s = sub(o, a);
    let u = dot(s, h) * inv;
    let q = cross(s, e1);
    let v = dot(d, q) * inv;
    (u >= -1e-9 && v >= -1e-9 && u + v <= 1. + 1e-9).then(|| dot(e2, q) * inv)
}

#[pyfunction]
fn bvh_raycast_first<'py>(
    py: Python<'py>,
    buffers: Buffers<'py>,
    origins: PyReadonlyArray2<'py, f64>,
    dirs: PyReadonlyArray2<'py, f64>,
    t_min: f64,
    t_max: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let tree = Tree::new(&buffers)?;
    let origins = origins.as_array();
    let dirs = dirs.as_array();
    let limits = t_max.as_array();
    if origins.dim() != (limits.len(), 3) || dirs.dim() != origins.dim() {
        return Err(PyValueError::new_err(
            "expected one direction and upper limit per ray",
        ));
    }
    let mut hits = vec![f64::INFINITY; origins.nrows()];
    py.allow_threads(|| {
        let mut stack = Vec::new();
        for i in 0..origins.nrows() {
            let o = row(&origins, i);
            let d = row(&dirs, i);
            let inv = d.map(f64::recip);
            tree.visit(
                &mut stack,
                limits[i],
                |k| slab(row(&tree.lo, k), row(&tree.hi, k), o, inv, t_min),
                |t, limit| {
                    if let Some(depth) =
                        ray_triangle(o, d, row(&tree.a, t), row(&tree.e1, t), row(&tree.e2, t))
                    {
                        if depth >= t_min && depth <= limit {
                            hits[i] = depth;
                            return depth;
                        }
                    }
                    limit
                },
            );
        }
    });
    Ok(hits.into_pyarray(py))
}

#[pyfunction]
fn eikonal_step_narrowband<'py>(
    py: Python<'py>,
    halo: PyReadonlyArray4<'py, f64>,
    speed: PyReadonlyArray4<'py, f64>,
    fixed: PyReadonlyArray4<'py, f32>,
    h: f64,
) -> PyResult<Bound<'py, PyArray4<f64>>> {
    let halo = halo.as_array();
    let speed = speed.as_array();
    let fixed = fixed.as_array();
    let n = halo.dim().0;
    if halo.dim() != (n, 10, 10, 10)
        || speed.dim() != (n, 8, 8, 8)
        || fixed.dim() != speed.dim()
        || h <= 0.
        || !h.is_finite()
    {
        return Err(PyValueError::new_err(
            "expected 8^3 bricks, a one-voxel halo and positive spacing",
        ));
    }
    let shape = speed.dim();
    let contiguous = || PyValueError::new_err("expected C-contiguous brick buffers");
    let halo = halo.as_slice().ok_or_else(contiguous)?;
    let speed = speed.as_slice().ok_or_else(contiguous)?;
    let fixed = fixed.as_slice().ok_or_else(contiguous)?;
    let mut out = Vec::with_capacity(speed.len());
    py.allow_threads(|| {
        // Contiguous 10x10x10 bricks have constant strides. Stream the
        // interior in row-major order without materializing six neighbors.
        for (brick, tile) in halo.chunks_exact(1000).enumerate() {
            let mut i = brick * 512;
            for x in 1..9 {
                for y in 1..9 {
                    let line = x * 100 + y * 10;
                    for z in 1..9 {
                        let j = line + z;
                        let v = speed[i];
                        let pin = fixed[i];
                        i += 1;
                        if !pin.is_nan() {
                            out.push(f64::from(pin));
                            continue;
                        }
                        let c = tile[j];
                        let sign = if v == 0. { 0. } else { v.signum() };
                        let mut norm2 = 0.;
                        for stride in [100, 10, 1] {
                            let upwind = (sign * (c - tile[j - stride]))
                                .max(sign * (c - tile[j + stride]))
                                .max(0.);
                            norm2 += upwind * upwind;
                        }
                        out.push(c + v * (h - norm2.sqrt()));
                    }
                }
            }
        }
    });
    let out = Array4::from_shape_vec(shape, out)
        .map_err(|_| PyValueError::new_err("invalid brick dimensions"))?;
    Ok(out.into_pyarray(py))
}

#[pymodule]
fn _atta_native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("API_VERSION", 1)?;
    module.add_function(wrap_pyfunction!(bvh_closest_points, module)?)?;
    module.add_function(wrap_pyfunction!(bvh_raycast_first, module)?)?;
    module.add_function(wrap_pyfunction!(eikonal_step_narrowband, module)?)?;
    Ok(())
}
