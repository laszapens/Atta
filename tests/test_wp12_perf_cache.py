"""WP12 disk cache, spawned numerical batches, and optional kernel parity."""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from atta import features


@pytest.fixture(autouse=True)
def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("ATTA_HOME", str(tmp_path))
    for name in ("ATTA_DAG_CACHE_DIR", "ATTA_DAG_DISK_CACHE", "ATTA_DAG_DISK_MAX_MB",
                 "ATTA_DAG_DISK_MAX_ENTRIES", "ATTA_WORKERS"):
        monkeypatch.delenv(name, raising=False)
    features.clear_dag_cache()
    yield tmp_path / "_atta" / "cache" / "dag"
    features.clear_dag_cache()


def _fresh(script, **settings):
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=str(root), ATTA_FAMILIES_STRICT="1", **settings)
    proc = subprocess.run([sys.executable, "-c", script], cwd=root, env=env,
                          capture_output=True, text=True, timeout=90)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


_GRAPH = """
from atta import features
from time import perf_counter
import hashlib, json, os
spec = dict(schema="atta.spec/v3", model=dict(kind="graph", units="mm", features=[
    dict(id="base", op="extrude", args=dict(loop_xy={"$expr":"gear2d(36, 2)"}, height=6)),
    dict(id="boss", op="boss", args=dict(radius=8, height=10, segments=64, hole_radius=2)),
    dict(id="body", op="union", inputs=["base", "boss"]),
    dict(id="slot", op="slot_cut", inputs=["body"], args=dict(length=15, width=3, center=[0,17,0])),
    dict(id="out", op="transform", inputs=["slot"], args=dict(translate=[{"$param":"x"},0,0])),
]))
def build(x, enabled=True):
    return features.evaluate(spec["model"]["features"], {"x":x}, use_cache=enabled)
m = build(1)
report = dict(stats=features.dag_cache_stats(), mesh=m.hash(), meta=m.meta,
              buffers=[hashlib.sha256(a).hexdigest() for a in (m.verts, m.faces)])
if os.getenv("SWEEP"):
    build(0, False)  # load geometry dependencies outside both timers
    def sweep(enabled):
        elapsed, signatures = 0., []
        for x in range(2, 6):
            features.clear_dag_cache()
            start = perf_counter()
            mesh = build(x, enabled)
            elapsed += perf_counter() - start
            signatures.append(mesh.hash())
        return elapsed, signatures
    warm, cached = sweep(True)
    report["prefix"] = features.dag_cache_stats()
    cold, plain = sweep(False)
    assert cached == plain and len(set(plain)) == 4
    report["speedup"] = cold / warm
print(json.dumps(report))
"""


def test_cross_process_merkle_prefix_and_fidelity(workspace):
    first = _fresh(_GRAPH, PYTHONHASHSEED="7")
    fresh = _fresh(_GRAPH, PYTHONHASHSEED="932", SWEEP="1")
    assert first["stats"]["disk_misses"] == fresh["stats"]["disk_hits"] == 5
    assert fresh["stats"]["hits"] == fresh["stats"]["disk_misses"] == 0
    for key in ("mesh", "meta", "buffers"):
        assert fresh[key] == first[key]
    assert fresh["prefix"]["disk_hits"] == 4 and fresh["prefix"]["disk_misses"] == 1
    print(f"Shared prefix from disk, {fresh['speedup']:.2f}x speedup")
    assert fresh["speedup"] > 1.
    files = list(workspace.glob("*.npz"))
    assert len(files) == 9 and first["stats"]["disk_bytes"] > 0
    disabled = _fresh(_GRAPH, ATTA_DAG_DISK_CACHE="0")
    assert not disabled["stats"]["disk_enabled"]
    assert disabled["stats"]["disk_misses"] == disabled["stats"]["disk_hits"] == 0
    assert disabled["buffers"] == first["buffers"]


def test_exact_graph_reuses_only_the_final_tessellation(monkeypatch):
    pytest.importorskip("build123d")
    from atta import _dag_cache, brep

    rows = [
        dict(id="block", op="box", args=dict(size=[30, 20, 10])),
        dict(id="round", op="fillet", inputs=["block"],
             args=dict(radius={"$param": "r"}, edges=dict(parallel="z", expect_count=4))),
    ]
    m = features.evaluate(rows, {"r": 1.})
    assert m.meta["selection_receipts"] and features.dag_cache_stats()["disk_entries"] == 1
    fresh = _fresh(f"""
import json
from atta import features, _dag_cache
mesh = features.evaluate({rows!r}, dict(r=1.))
print(json.dumps([_dag_cache.mesh_digest(mesh), features.dag_cache_stats()["disk_hits"]]))
""")
    assert fresh == [_dag_cache.mesh_digest(m), 1]
    assert features.evaluate(rows, {"r": 2.}).hash() != m.hash()

    def patched(*args):
        raise RuntimeError("patched tessellator")

    monkeypatch.setattr(brep, "tessellate", patched)
    with pytest.raises(RuntimeError, match="patched tessellator"):
        features.evaluate(rows, {"r": 1.})


def _box(width=1, **kwargs):
    return features.evaluate([dict(id="base", op="box", args=dict(size=[width, 2, 3]))], **kwargs)


def test_disk_typed_metadata_exact_inputs_and_bypass(workspace):
    mesh = _box(use_cache=False)
    assert not workspace.exists()
    mesh.meta["nested"] = {1: ("name", [np.int32(2)]), "1": False}
    rows = [dict(id="out", op="transform", inputs=["input"])]

    def transform():
        return features.evaluate(rows, _prebound_meshes={"input": mesh})

    a = transform()
    features.clear_dag_cache()
    b = transform()
    assert features.dag_cache_stats()["disk_hits"] == 1
    assert a.meta == b.meta and isinstance(b.meta["nested"][1][1][0], np.int32)
    b.meta["nested"][1][1].clear()
    assert transform().meta == a.meta
    mesh.verts[0, 0] += 1e-12
    assert transform().verts[0, 0] != a.verts[0, 0]
    assert features.dag_cache_stats()["disk_misses"] == 1
    assert _box(units="cm").hash() != _box(units="mm").hash()
    before = features.dag_cache_stats()
    _box(4, use_cache=False)
    assert features.dag_cache_stats() == before
    features.clear_disk_dag_cache()
    assert features.dag_cache_stats()["disk_entries"] == 0
    assert features.dag_cache_stats()["entries"] == before["entries"]


def test_disk_lru_limits_override_and_damage(workspace, monkeypatch, tmp_path):
    directory = tmp_path / "override"
    monkeypatch.setenv("ATTA_DAG_CACHE_DIR", str(directory))
    monkeypatch.setenv("ATTA_DAG_DISK_MAX_ENTRIES", "2")

    def load(width):
        features.clear_dag_cache()
        return _box(width)

    expected = load(1)
    first, = directory.glob("*.npz")
    load(2)
    load(1)
    load(3)
    assert first.exists() and not workspace.exists()
    assert features.dag_cache_stats()["disk_entries"] == 2
    load(2)
    assert features.dag_cache_stats()["disk_misses"] == 1
    features.clear_dag_cache(include_disk=True)
    assert not list(directory.glob("*.npz"))
    load(1)
    size = first.stat().st_size
    first.write_bytes(b"truncated zip")
    assert load(1).hash() == expected.hash()
    assert features.dag_cache_stats()["disk_misses"] == 1
    assert load(1).meta == expected.meta and features.dag_cache_stats()["disk_hits"] == 1
    monkeypatch.setenv("ATTA_DAG_DISK_MAX_MB", str(1.5 * size / 1024**2))
    load(3)
    assert features.dag_cache_stats()["disk_bytes"] <= 1.5 * size
    assert features.dag_cache_stats()["disk_entries"] == 1


def test_reopen_with_smaller_limits_and_cwd_fallback(workspace, monkeypatch, tmp_path):
    monkeypatch.delenv("ATTA_HOME")
    monkeypatch.chdir(tmp_path)
    for width in range(1, 4):
        _box(width)
    files = sorted(workspace.glob("*.npz"))
    assert len(files) == 3
    for age, path in enumerate(files):
        os.utime(path, (1_700_000_000 + age,) * 2)
    unrelated = workspace / "unrelated.npz"
    unrelated.write_bytes(b"keep")
    monkeypatch.setenv("ATTA_DAG_DISK_MAX_ENTRIES", "2")
    assert features.dag_cache_stats()["disk_entries"] == 2
    assert not files[0].exists() and all(path.exists() for path in files[1:])
    monkeypatch.setenv("ATTA_DAG_DISK_MAX_MB", "0.0001")
    assert features.dag_cache_stats()["disk_bytes"] == 0
    features.clear_disk_dag_cache()
    assert unrelated.read_bytes() == b"keep"


def test_patched_provider_cannot_read_or_poison_disk(monkeypatch):
    original = _box()
    original_box = features._P.box
    features.clear_dag_cache()

    class Patched:
        def __eq__(self, other):
            return True

        def __call__(self, **kwargs):
            mesh = original_box(**kwargs)
            mesh.meta["patched"] = True
            return mesh

    with monkeypatch.context() as patch:
        patch.setattr(features._P, "box", Patched())
        assert _box().meta["patched"] and _box().meta["patched"]
        stats = features.dag_cache_stats()
        assert stats["hits"] == 1 and stats["disk_hits"] == stats["disk_misses"] == 0
    features.clear_dag_cache()
    assert _box().meta == original.meta
    assert features.dag_cache_stats()["disk_hits"] == 1


def test_cache_unwritable_and_disabled_are_nonfatal(tmp_path, monkeypatch):
    blocked = tmp_path / "file"
    blocked.write_text("keep", encoding="utf-8")
    monkeypatch.setenv("ATTA_DAG_CACHE_DIR", str(blocked))
    assert _box().hash() == _box(use_cache=False).hash()
    assert blocked.read_text(encoding="utf-8") == "keep"
    assert features.dag_cache_stats()["disk_entries"] == 0
    directory = tmp_path / "disabled"
    monkeypatch.setenv("ATTA_DAG_CACHE_DIR", str(directory))
    monkeypatch.setenv("ATTA_DAG_DISK_CACHE", "0")
    features.clear_dag_cache()
    _box()
    _box()
    assert not directory.exists()
    assert features.dag_cache_stats()["hits"] == 1


def test_concurrent_process_writers_and_atomic_retry(workspace, monkeypatch):
    script = """
from atta import features
import json
for i in range(10):
    mesh = features.evaluate([dict(id="b", op="box", args=dict(size=[1, 2, i+1]))])
print(json.dumps(mesh.hash()))
"""
    monkeypatch.setenv("ATTA_DAG_DISK_MAX_ENTRIES", "4")
    with ThreadPoolExecutor(3) as pool:
        hashes = list(pool.map(_fresh, [script] * 3))
    assert len(set(hashes)) == 1
    assert features.dag_cache_stats()["disk_entries"] == 4
    assert not list(workspace.glob("*.tmp"))
    for path in workspace.glob("*.npz"):
        with np.load(path, allow_pickle=False) as data:
            assert data["verts"].dtype == np.float64 and data["faces"].dtype == np.int64
            assert json.loads(data["meta"].item())["key"] == path.stem

    attempts = []
    replace = os.replace

    def retry(src, dest):
        attempts.append(dest)
        if len(attempts) == 1:
            raise PermissionError("transient sharing violation")
        replace(src, dest)

    monkeypatch.setattr(os, "replace", retry)
    _box(23)
    assert len(attempts) == 2 and not list(workspace.glob("*.tmp"))


def _worker_pid(params):
    return {"metrics": {"pid": os.getpid(), "cost": params["x"]}}


@pytest.fixture
def spawned_batches(monkeypatch):
    """Check the real executor, including pool reuse across generations."""
    from atta.solve import _ProcessBatches

    batches = []
    original = _ProcessBatches.map

    def record(self, items):
        requested = self.workers > 1 and len(items) > 1
        result = original(self, items)
        if requested:
            assert self.pool is not None and self.workers > 1
            assert self.pool._mp_context.get_start_method() == "spawn"
            batches.append(self.pool)
        return result

    monkeypatch.setattr(_ProcessBatches, "map", record)
    yield batches
    if (os.cpu_count() or 1) > 1:
        assert batches


def _without_time(report):
    return {k: v for k, v in report.items() if k != "ms"}


def _graph():
    return dict(schema="atta.spec/v3", name="wp12", model=dict(
        kind="graph", params=dict(h=10., r=3.), vars={"diameter": "2*r"},
        features=[
            dict(id="block", op="box", args=dict(size=[15, 12, {"$param": "h"}])),
            dict(id="out", op="hole", inputs=["block"],
                 args=dict(radius={"$expr": "diameter/2"}, segments=16)),
        ]))


def _assembly():
    parts = [dict(id=pid, fixed=pid == "a", graph=dict(params=dict(w=8.),
                  features=[dict(id="box", op="box", args=dict(size=[{"$param": "w"}, 8, 8]))]))
             for pid in ("a", "b")]
    return dict(schema="atta.spec/v3", model=dict(kind="assembly", parts=parts, mates=[
        dict(id="ab", type="slider", a="a", b="b", offset_mm=12)]))


def test_spawn_workers_budget_duplicates_and_local_fallback(monkeypatch):
    from atta import solve

    monkeypatch.setenv("ATTA_WORKERS", "2")
    assert solve._worker_count(None) == min(os.cpu_count() or 1, 2)
    assert solve._worker_count(-4) == 1 and solve._worker_count(999) <= (os.cpu_count() or 1)
    settings = dict(ranges={"x": [0, 3, "int"]}, objective="cost", count=40,
                    max_evaluations=3, strategy="sample", sensitivity=False)
    result = solve.solve(_worker_pid, **settings)
    if (os.cpu_count() or 1) > 1:
        assert result["best"]["metrics"]["pid"] != os.getpid()
    assert result["diagnostics"]["evaluations"] == 3
    assert result["diagnostics"]["cache_hits"] > 0
    calls = []
    shared = {"metrics": {}}

    def local(params):
        calls.append(params["x"])
        shared["metrics"].update(_worker_pid(params)["metrics"])
        return shared

    explicit = solve.solve(_worker_pid, **settings, workers=1)
    assert _without_time(solve.solve(local, **settings)) == _without_time(explicit)
    assert len(calls) == len(set(calls)) == 3
    tiny = solve.solve(_worker_pid, **dict(settings, max_evaluations=1), workers=2)
    assert tiny["best"]["metrics"]["pid"] == os.getpid()


@pytest.mark.parametrize("strategy", ["lhs", "pareto"])
def test_spawn_spec_solver(strategy, spawned_batches):
    from functools import partial
    from atta import solve
    from atta.modules import solver

    settings = dict(ranges={"h": [8., 16.], "r": [1., 4.]}, count=8, seed=315,
                    objective={"volume": "min", "height": "max"}, strategy=strategy,
                    max_evaluations=42, targets={"height": {"min": 9.}})
    evaluate = partial(solver._evaluate_graph, graph=_graph()["model"],
                       wall=False, curvature=False, channels=[])
    a = solve.solve(evaluate, **settings, workers=1)
    b = solve.solve(evaluate, **settings, workers=2)
    assert a["feasible"] and a["pareto"] and not a["diagnostics"]["failures"]
    assert _without_time(a) == _without_time(b)
    if strategy == "pareto" and spawned_batches:
        assert len(spawned_batches) > 1 and len(set(spawned_batches)) == 1


@pytest.mark.parametrize("assembly", [False, True])
def test_module_spawn_sample_and_dispatch(assembly, spawned_batches):
    from atta.modules import solver

    settings = dict(spec=_assembly() if assembly else _graph(), count=5, seed=16,
                    ranges={"b.w": [5., 9.]} if assembly else {"h": [6., 14.]})
    a = solver.dispatch("sample", dict(settings, workers=2), workers=1)
    assert _without_time(a) == _without_time(solver.variant(**settings, workers=1))
    b = solver.dispatch("sample", dict(settings, workers=2))
    assert all(c["ok"] for c in a["candidates"])
    assert _without_time(a) == _without_time(b)


def test_module_solve_and_pareto_dispatch(spawned_batches):
    from atta.modules import solver

    options = dict(spec=_graph(), ranges={"h": [8., 12.], "r": [1., 4.]},
                   count=8, max_evaluations=38, seed=14, strategy="pareto",
                   objective={"volume": "min", "height": "max"})
    serial = solver.solve(**options, workers=1)
    parallel = solver.dispatch("pareto", dict(options, workers=2))
    assert serial["solution"] and parallel["solution"]
    for key in ("pareto", "pareto_knee", "diagnostics", "sensitivity"):
        assert serial[key] == parallel[key]
    for key in ("params", "metrics", "verdict", "score"):
        assert serial["solution"][key] == parallel["solution"][key]
    assert serial["model"]["mesh_hash"] == parallel["model"]["mesh_hash"]


def test_spawn_monte_carlo_seed_sequence(monkeypatch, spawned_batches):
    from atta.assembly_advanced import tolerance_stack

    args = (_assembly(), [dict(mate_id="ab", tol_mm=.3)],
            dict(kind="port_distance", a="a", b="b", axis="z", min_limit_mm=12.))
    opts = dict(seed=27, monte_carlo=32)
    a = tolerance_stack(*args, **opts, workers=1)
    b = tolerance_stack(*args, **opts, workers=2)
    assert _without_time(a) == _without_time(b)
    seeds = np.random.SeedSequence(27).spawn(32)
    expected = np.array([12. + .1 * np.random.default_rng(child).normal() for child in seeds])
    assert a["monte_carlo"]["mean_mm"] == round(float(expected.mean()), 5)
    assert a["monte_carlo"]["std_mm"] == round(float(expected.std()), 5)
    monkeypatch.setenv("ATTA_WORKERS", "1")
    assert _without_time(a) == _without_time(tolerance_stack(*args, **opts))


def test_spawn_geometry_tolerances_from_environment(monkeypatch, spawned_batches):
    from atta.assembly_advanced import tolerance_stack

    args = (_assembly(), [dict(part="b", param="w", tol_mm=.5), dict(mate_id="ab", tol_mm=.2)],
            dict(kind="bbox", axis="x", min_limit_mm=8.1))
    monkeypatch.setenv("ATTA_WORKERS", "2")
    a = tolerance_stack(*args, monte_carlo=12, seed=145, workers=1)
    b = tolerance_stack(*args, monte_carlo=12, seed=145)
    assert _without_time(a) == _without_time(b)
    assert a["monte_carlo"]["std_mm"] > 0


def test_acceleration_is_lazy_and_optional(monkeypatch):
    from atta import _accel

    info = _fresh("""
import json, sys
import atta
assert not {'numba', '_atta_native', 'atta._accel', 'atta._dag_cache'}.intersection(sys.modules)
from atta import _accel
assert not {'numba', '_atta_native', 'atta._atta_native'}.intersection(sys.modules)
print(json.dumps(_accel.accel_info()))
""")
    assert info["backend"] in {"native", "numpy"}
    assert isinstance(info["native"], bool) and isinstance(info["numba"], bool)
    assert set(info["kernels"]) == {"bvh_closest_points", "bvh_raycast_first",
                                    "eikonal_step_narrowband"}
    monkeypatch.setenv("ATTA_ACCEL", "numpy")
    assert set(_accel.accel_info()["kernels"].values()) == {"numpy"}


def test_incompatible_kernels_use_numpy(monkeypatch):
    from types import SimpleNamespace
    from atta import _accel, bvh, primitives

    def unavailable(*args):
        raise RuntimeError("unsupported array layout")

    backend = SimpleNamespace(
        bvh_closest_points=lambda *args: (),
        bvh_raycast_first=lambda *args: np.zeros(1, np.float32),
        eikonal_step_narrowband=unavailable,
    )
    monkeypatch.delenv("ATTA_ACCEL", raising=False)
    monkeypatch.setattr(_accel, "_native", lambda: backend)
    tree = bvh.MeshBVH(primitives.box([2., 2., 2.]))
    p = np.array([[0., 0., 3.]])
    np.testing.assert_array_equal(tree.closest_points(p)[0], [2.])
    np.testing.assert_array_equal(tree.raycast_first(p, [[0., 0., -1.]]), [2.])
    halo = np.zeros((1, 10, 10, 10))
    speed = np.ones((1, 8, 8, 8))
    fixed = np.full(speed.shape, np.nan, np.float32)
    np.testing.assert_array_equal(_accel.eikonal_step_narrowband(halo, speed, fixed, .1),
                                  np.full(speed.shape, .1))


def test_bvh_backend_parity_and_face_ties(monkeypatch):
    from atta import _accel, bvh, primitives

    rng = np.random.default_rng(52)
    mesh = primitives.sphere(.05, segments=24, rings=12)
    tree = bvh.MeshBVH(mesh.verts, np.tile(mesh.faces, (2, 1)), leaf_size=4)
    points = rng.uniform(-.065, .065, (500, 3))
    dirs = rng.normal(size=points.shape)
    dirs[::2] = [0., -0., 1.]
    limits = rng.uniform(.01, .08, len(points))
    with monkeypatch.context() as patch:
        patch.setenv("ATTA_ACCEL", "numpy")
        closest = tree.closest_points(points, max_dist=.03, return_barycentrics=True)
        hits = tree.raycast_first(points, dirs, t_max=limits)
    assert (closest[2] < len(mesh.faces)).all() and (closest[2] == -1).any()
    assert np.isfinite(hits).any() and np.isinf(hits).any()
    native = _accel._native()
    if native is not None:
        # Direct calls keep a broken extension from passing via fallback.
        buffers = _accel._tree_buffers(tree)
        result = native.bvh_closest_points(buffers, points, .03)
        depths = native.bvh_raycast_first(buffers, points, dirs, 1e-9, limits)
    else:
        result = tree.closest_points(points, max_dist=.03, return_barycentrics=True)
        depths = tree.raycast_first(points, dirs, t_max=limits)
    for a, b in zip(closest, result):
        assert a.dtype == b.dtype and a.shape == b.shape
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(hits, depths, rtol=1e-12, atol=1e-14)


def test_projection_shared_vertices_across_packets(monkeypatch):
    from atta import _accel, bvh

    rng = np.random.default_rng(539)
    v = rng.normal(size=(45, 3))
    f = rng.integers(0, len(v), size=(60, 3))
    points = np.vstack([rng.uniform(v.min(axis=0), v.max(axis=0), (256, 3)), v])
    tree = bvh.MeshBVH(v, f, leaf_size=9)
    monkeypatch.setattr(bvh, "_PACKET", 71)
    monkeypatch.setattr(bvh, "_PAIR_LIMIT", 41)
    expected = tree._closest_points_numpy(points, 1., True)
    native = _accel._native()
    actual = (native.bvh_closest_points(_accel._tree_buffers(tree), points, 1.)
              if native is not None else tree.closest_points(points, max_dist=1., return_barycentrics=True))
    for a, b in zip(expected, actual):
        np.testing.assert_array_equal(a, b)


def test_eikonal_reference_and_optional_kernel(monkeypatch):
    from atta import _accel, sculpt

    rng = np.random.default_rng(89)
    halo = rng.normal(size=(5, 10, 10, 10))
    center, neighbors = sculpt._stencil(halo)
    speed = .45 * center / np.hypot(center, .1)
    speed[0] = 0.
    fixed = np.full(center.shape, np.nan, dtype=np.float32)
    fixed[1, :, ::3] = -.125
    norm2 = 0.
    for left, right in neighbors:
        a = np.sign(speed) * (center - left)
        b = np.sign(speed) * (center - right)
        norm2 += np.maximum(0., np.maximum(a, b)) ** 2
    expected = np.where(np.isnan(fixed), center + speed * (.1 - np.sqrt(norm2)), fixed)
    native = _accel._native()
    if native is not None:
        np.testing.assert_array_equal(native.eikonal_step_narrowband(halo, speed, fixed, .1), expected)
    monkeypatch.setenv("ATTA_ACCEL", "numpy")
    np.testing.assert_array_equal(_accel.eikonal_step_narrowband(halo, speed, fixed, .1), expected)


def test_raster_stream_matches_packed_scalar_reference():
    from atta._raster import depth_winners, expanded_indices

    rng = np.random.default_rng(73)
    counts = rng.integers(0, 16, 500)
    original = counts.copy()
    for budget in (3, 113, 65_536):
        ids, offsets = map(np.concatenate, zip(*expanded_indices(counts, budget)))
        np.testing.assert_array_equal(ids, np.repeat(np.arange(len(counts)), counts))
        np.testing.assert_array_equal(offsets, np.concatenate([np.arange(c) for c in counts]))
        np.testing.assert_array_equal(counts, original)

    for step in (1, 2):
        buf = np.zeros(79 * step, np.uint64)[::step]
        last = {}
        for _ in range(3):
            pixels = rng.integers(0, 79, 1024)
            z = rng.choice([-np.inf, -2., -.0, 0., 1., np.inf], size=len(pixels)).astype("f4")
            original_z = z.copy()
            expected = {}
            for i, pixel in enumerate(pixels):
                bits = int(z[i].view("u4"))
                depth = bits ^ (0xffffffff if bits & 0x80000000 else 0x80000000)
                if depth >= last.get(pixel, 0):
                    last[pixel] = depth
                    expected[pixel] = i
            np.testing.assert_array_equal(depth_winners(buf, pixels, z), sorted(expected.values()))
            assert original_z.tobytes() == z.tobytes()
            assert all(int(buf[p]) == d << 32 for p, d in last.items())
