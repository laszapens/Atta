# -*- coding: utf-8 -*-
"""A sculpt's parent graph is provenance, not a recipe for the edited mesh."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from atta import state
from atta.core import kernel
from atta.errors import AttaError
from atta.modules.sculpt import _commit_sculpt_asset
from atta.primitives import box


@pytest.fixture
def parent(tmp_path, monkeypatch):
    monkeypatch.setenv("ATTA_HOME", str(tmp_path))
    spec = {"schema": "atta.spec/v3", "name": "parent", "model": {"kind": "graph", "features": [
        {"id": "base", "op": "box", "args": {"size": [40, 20, 8]}},
    ]}}
    return state.put({"model_id": "parent", "kind": "graph", "spec": spec})


def _commit(parent):
    edited = box((0.123456789123, 0.020, 0.008))
    result = _commit_sculpt_asset(edited, parent, {"material": "clay"}, name="edited", op_label="sculpt")
    record = state.get(result["model_id"])
    path = state.atta_dir() / "cache" / (record["cached_mesh_key"] + ".npz")
    return record, path


def test_clear_cache_keeps_only_live_and_in_progress_meshes(parent):
    record, path = _commit(parent)
    stale = state.save_mesh("orphan", box((0.01,) * 3))
    pending = path.with_suffix(".tmp-1-1.npz")
    pending.write_bytes(b"in progress")
    result = state.clear_cache()
    assert path.is_file() and pending.is_file()
    assert not stale.exists() and result["removed"] == 1
    assert kernel.load_model(record["model_id"])[1].hash() == record["mesh_hash"]


@pytest.mark.parametrize("broken", ['{', '{"models":{"parent":null}}',
                                    '{"models":{"a":{"model_id":"a","kind":"sculpt_asset"}}}'])
def test_clear_cache_refuses_damaged_registry(parent, broken):
    _, path = _commit(parent)
    state.models_path().write_text(broken, encoding="utf-8")
    with pytest.raises(ValueError):
        state.clear_cache()
    assert path.is_file()


def test_cleanup_cannot_split_mesh_write_and_registration(parent, monkeypatch):
    save_mesh = state.save_mesh

    def try_cleanup():
        # Simulate cleanup at the instant the npz appears, without blocking a locked writer.
        if state._STATE_LOCK.acquire(blocking=False):
            try:
                state.clear_cache()
            finally:
                state._STATE_LOCK.release()

    with ThreadPoolExecutor(max_workers=1) as pool:
        def save_and_race(*args, **kwargs):
            path = save_mesh(*args, **kwargs)
            pool.submit(try_cleanup).result(timeout=5)
            return path

        monkeypatch.setattr(state, "save_mesh", save_and_race)
        record, path = _commit(parent)
    assert path.is_file()
    assert kernel.load_model()[1].hash() == record["mesh_hash"]


@pytest.mark.parametrize("damage", ["missing_key", "missing_file", "garbage", "truncated_zip",
                                    "different_mesh", "missing_hash"])
def test_sculpt_never_returns_parent_or_an_impostor(parent, damage):
    record, path = _commit(parent)
    if damage in ("missing_key", "missing_hash"):
        del record["cached_mesh_key" if damage == "missing_key" else "mesh_hash"]
        state.put(record)
    elif damage == "missing_file":
        path.unlink()
    elif damage == "garbage":
        path.write_bytes(b"not a mesh")
    elif damage == "truncated_zip":
        path.write_bytes(path.read_bytes()[:32])
    else:
        state.save_mesh(record["cached_mesh_key"], box((0.03,) * 3))
    with pytest.raises(AttaError) as caught:
        kernel.load_model_with_parts(record["model_id"])
    assert caught.value.path in ("cached_mesh_key", "mesh_hash")
    assert caught.value.fix and record["model_id"] in caught.value.message


def test_legacy_mesh_round_trip_preserves_full_precision(parent):
    mesh = box((0.123456789123, 0.020, 0.008))
    state.save_mesh("legacy", mesh)
    state.put({**parent, "model_id": "edited", "kind": "sculpt_asset",
               "cached_mesh_key": "legacy", "mesh_hash": mesh.hash()})
    _, restored, _, parts = kernel.load_model_with_parts("edited")
    np.testing.assert_array_equal(restored.verts, mesh.verts)
    assert parts is None and restored.hash() == mesh.hash()


def test_regular_graph_still_rebuilds_on_cache_miss(parent):
    state.put({**parent, "cached_mesh_key": "optional"})
    assert kernel.load_model("parent")[1].hash() == box((0.040, 0.020, 0.008)).hash()
