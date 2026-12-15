"""Best-effort, content-addressed mesh storage shared by local Atta processes.

Directory entries are the persistent index. Each successful read refreshes an
entry's mtime. Writers serialize only publication and eviction, so an interrupted
write cannot leave an index out of sync with its payload. No pickle is used.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from contextlib import contextmanager, suppress
from functools import lru_cache
from pathlib import Path

import numpy as np

from .mesh import Mesh
from .version import VERSION

# Bump when a kernel or the wire format changes within an Atta release.
SCHEMA = "dag-v1"
_ENTRY = re.compile(r"[0-9a-f]{64}\.npz")
_LOCK = threading.RLock()


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def node_key(op, args, scale, inputs):
    """Only resolved values and ordered exact input digests cross processes."""
    return hashlib.sha256(_canonical([SCHEMA, VERSION, op, args, scale, inputs])).hexdigest()


def _pack(value):
    # Tag all containers so an arbitrary user dict cannot impersonate a tag.
    # Pair lists preserve insertion order and distinguish numeric keys from text.
    if type(value) is dict:
        return ["dict", [[_pack(k), _pack(v)] for k, v in value.items()]]
    if type(value) in (list, tuple):
        return [type(value).__name__, [_pack(v) for v in value]]
    if value is None or type(value) in (str, bool, float, int):
        return value
    if isinstance(value, np.generic) and value.dtype.kind in "biuf" and value.itemsize <= 8:
        return ["scalar", value.dtype.str, value.item()]
    raise TypeError("unsupported mesh metadata")


def _unpack(value):
    if not isinstance(value, list):
        return value
    tag, items = value[:2]
    if tag == "dict":
        return {_unpack(k): _unpack(v) for k, v in items}
    if tag == "list":
        return [_unpack(v) for v in items]
    if tag == "tuple":
        return tuple(_unpack(v) for v in items)
    if tag == "scalar" and re.fullmatch(r"[<>|][biuf][1248]", items):
        dtype = np.dtype(items)
        if dtype.kind in "biuf" and dtype.itemsize <= 8:
            return dtype.type(value[2])
    raise ValueError("unsupported mesh metadata tag")


def mesh_digest(mesh):
    """Mesh.hash quantizes coordinates and omits order and provenance."""
    digest = hashlib.sha256(_canonical(_pack(mesh.meta)))
    for data in (mesh.verts, mesh.faces):
        digest.update(_canonical([data.dtype.str, data.shape]))
        digest.update(np.ascontiguousarray(data))
    return digest.hexdigest()


@contextmanager
def _writer(directory):
    # Never acquire the project build lock here. A parent holding it can be
    # waiting for geometry from several spawned solver processes.
    from .locks import _open_lock_file, _try_lock, _unlock

    with _LOCK, _open_lock_file(directory / ".dag.lock") as handle:
        deadline = time.monotonic() + 2.
        while not _try_lock(handle, exclusive=True):
            if time.monotonic() >= deadline:
                raise TimeoutError("DAG cache busy")
            time.sleep(.005)
        try:
            yield
        finally:
            _unlock(handle)


def _index(directory):
    with os.scandir(directory) as entries:
        for entry in entries:
            if _ENTRY.fullmatch(entry.name) and entry.is_file(follow_symlinks=False):
                with suppress(FileNotFoundError):
                    stat = entry.stat(follow_symlinks=False)
                    yield stat.st_mtime_ns, entry.path, stat.st_size


def _remove(path):
    for attempt in range(5):
        try:
            os.unlink(path)
            return
        except FileNotFoundError:
            return
        except PermissionError:  # Windows reader still closing the archive
            if attempt == 4:
                raise
            time.sleep(.005 * (attempt + 1))


class _DiskCache:
    def __init__(self, directory, max_disk_bytes, max_disk_entries):
        self.directory = directory
        self.max_disk_bytes = max_disk_bytes
        self.max_disk_entries = max_disk_entries
        self.enabled = directory is not None and min(max_disk_bytes, max_disk_entries) > 0
        self.hits = self.misses = 0
        # A new process can open a populated cache with smaller limits.
        # Recheck under the writer lock only if the initial scan exceeds them.
        if not self._fits(*self._occupancy()):
            with suppress(OSError), _writer(self.directory):
                self._trim()

    def _occupancy(self):
        count = size = 0
        if self.enabled:
            with suppress(OSError):
                for _, _, nbytes in _index(self.directory):
                    count += 1
                    size += nbytes
        return count, size

    def _fits(self, count, size):
        return count <= self.max_disk_entries and size <= self.max_disk_bytes

    def get(self, key):
        if not self.enabled:
            return None
        path = self.directory / (key + ".npz")
        try:
            with np.load(path, allow_pickle=False) as data:
                record = json.loads(data["meta"].item())
                if record["key"] != key:
                    raise ValueError("misplaced cache entry")
                verts, faces = data["verts"], data["faces"]
                if verts.dtype != np.float64 or faces.dtype != np.int64:
                    raise ValueError("invalid mesh buffers")
                meta = _unpack(record["meta"])
                if not isinstance(meta, dict):
                    raise ValueError("invalid mesh metadata")
                mesh = Mesh(verts, faces, meta)
            signature = mesh_digest(mesh)
            if signature != record["digest"]:
                raise ValueError("damaged mesh")
        except Exception:
            # Missing, corrupt, incompatible or concurrently evicted. A fresh
            # computation will atomically replace a bad archive if possible.
            with _LOCK:
                self.misses += 1
            return None
        with suppress(OSError):
            os.utime(path)
        with _LOCK:
            self.hits += 1
        return mesh, signature

    def put(self, key, mesh, signature):
        if not self.enabled or mesh.verts.nbytes + mesh.faces.nbytes > self.max_disk_bytes:
            return
        from .state import _atomic_replace

        tmp = self.directory / f".{key}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            meta = _canonical(dict(key=key, digest=signature, meta=_pack(mesh.meta)))
            with tmp.open("wb") as handle:
                np.savez(handle, verts=mesh.verts, faces=mesh.faces, meta=meta)
                if handle.tell() > self.max_disk_bytes:
                    return
            with _writer(self.directory):
                _atomic_replace(tmp, self.directory / (key + ".npz"))
                tmp = None
                self._trim()
        except (OSError, TypeError, ValueError, OverflowError, RecursionError):
            pass  # A read-only workspace or full volume must not break a build.
        finally:
            if tmp is not None:
                with suppress(OSError):
                    tmp.unlink()

    def _trim(self):
        entries = list(_index(self.directory))
        size = sum(row[2] for row in entries)
        count = len(entries)
        if self._fits(count, size):
            return
        for _, path, nbytes in sorted(entries):
            if self._fits(count, size):
                break
            try:
                _remove(path)
            except OSError:
                # A long-lived Windows reader can still hold the oldest file.
                # Evict the next available entry, including our own if needed.
                continue
            count -= 1
            size -= nbytes

    def clear(self, *, files):
        with _LOCK:
            self.hits = self.misses = 0
            if files and self.enabled and self.directory.is_dir():
                with _writer(self.directory):
                    for _, path, _ in _index(self.directory):
                        _remove(path)

    def stats(self):
        with _LOCK:
            count, size = self._occupancy()
            return dict(disk_enabled=self.enabled, disk_hits=self.hits, disk_misses=self.misses,
                        disk_entries=count, disk_bytes=size)


def _limit(name, default, unit=1):
    try:
        return max(0, int(float(os.environ.get(name, default)) * unit))
    except (ValueError, OverflowError):
        return default * unit


@lru_cache(maxsize=16)
def _cache(directory, max_bytes, max_entries):
    return _DiskCache(directory, max_bytes, max_entries)


def disk_cache():
    """Resolve settings at use time so switching workspaces needs no reload."""
    if os.environ.get("ATTA_DAG_DISK_CACHE", "1").strip().lower() in {"0", "false", "off", "no"}:
        return _cache(None, 0, 0)
    try:
        override = os.environ.get("ATTA_DAG_CACHE_DIR")
        directory = (Path(override) if override else
                     Path(os.environ.get("ATTA_HOME") or os.getcwd()) / "_atta" / "cache" / "dag")
        directory = directory.expanduser().absolute()
    except (OSError, RuntimeError, ValueError):
        return _cache(None, 0, 0)
    # A concurrent cold start must share one set of local hit counters.
    with _LOCK:
        return _cache(directory, _limit("ATTA_DAG_DISK_MAX_MB", 512, 1024 ** 2),
                      _limit("ATTA_DAG_DISK_MAX_ENTRIES", 1024))
