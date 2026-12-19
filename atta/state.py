# -*- coding: utf-8 -*-
"""Workspace state: what was built, how to rebuild it, where the evidence is.

A record stores **how to rebuild**, never a large mesh.  This is what makes
``model_id`` portable: the spec, quality, finish and expected topology are
enough to reconstruct the geometry on demand.

Layout::

    $ATTA_HOME/_atta/models.json
    $ATTA_HOME/_atta/out/<model_id>/
    $ATTA_HOME/_atta/cache/<key>.npz      # optional geometry cache
"""

from __future__ import annotations

import errno
import json
import math
import os
import shutil
import stat
import threading
import time
from datetime import datetime
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import mesh as M

SCHEMA = "atta.models/v3"
_STATE_LOCK = threading.RLock()


def workspace(root=None) -> Path:
    p = Path(root or os.environ.get("ATTA_HOME") or os.getcwd()).expanduser().resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


def _is_link(path: Path) -> bool:
    """Include Windows junctions on Python versions before Path.is_junction."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def safe_child(parent: Path, name: str) -> Path:
    """Resolve one literal workspace component without following links or drives."""
    if (not isinstance(name, str) or not name or ".." in name or name.endswith((".", " "))
            or any(c in '/\\:*?"<>|' or ord(c) < 32 for c in name)
            or PureWindowsPath(name).is_reserved()):
        raise ValueError("invalid workspace path component")
    path = parent / name
    if _is_link(path):
        raise ValueError("workspace links are not supported")
    return path


def _state_dir(root=None) -> Path:
    home = Path(root or os.environ.get("ATTA_HOME") or os.getcwd()).expanduser().resolve()
    return safe_child(home, "_atta")


def atta_dir(root=None) -> Path:
    p = _state_dir(root)
    for name in ("out", "cache"):
        safe_child(p, name).mkdir(parents=True, exist_ok=True)
    return p


def models_path(root=None) -> Path:
    return safe_child(atta_dir(root), "models.json")


def load(root=None, *, strict: bool = False) -> dict:
    p = safe_child(_state_dir(root), "models.json")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("models"), dict):
            return data
        raise ValueError("invalid workspace registry")
    except FileNotFoundError:
        pass
    except (OSError, ValueError):
        if strict:
            raise
    return {"schema": SCHEMA, "models": {}}


def _atomic_replace(tmp: Path, target: Path, *, attempts: int = 5) -> None:
    """Move ``tmp`` onto ``target`` atomically, tolerating Windows sharing.

    ``os.replace`` is atomic on both POSIX and Windows, so it is the right
    primitive -- unlike ``os.rename``, which fails on Windows when the target
    exists.  What differs is that Windows raises ``PermissionError`` (errno
    EACCES) while another process merely has the file open for reading, which
    a concurrent reader (a second Atta process, an editor, antivirus) can do
    at any moment.  A short retry turns that transient sharing violation into
    a delay instead of a failed build.
    """
    last = None
    for attempt in range(max(1, int(attempts))):
        try:
            os.replace(str(tmp), str(target))
            return
        except PermissionError as exc:  # pragma: no cover - Windows behaviour
            last = exc
            if attempt == attempts - 1:
                break
            time.sleep(0.05 * (attempt + 1))
        except OSError as exc:  # pragma: no cover - exotic filesystems
            if getattr(exc, "errno", None) not in (errno.EACCES, errno.EBUSY,
                                                   errno.EPERM):
                raise
            last = exc
            if attempt == attempts - 1:
                break
            time.sleep(0.05 * (attempt + 1))
    try:
        tmp.unlink()
    except OSError:
        pass
    raise last if last is not None else OSError("atomic replace failed")


def _registry_bytes(data: dict) -> bytes:
    return json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")


def save(data: dict, root=None) -> None:
    p = models_path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    # pid + thread id: two threads of one process must not share a temp name
    tmp = p.with_name("%s.tmp-%d-%d" % (p.name, os.getpid(),
                                        threading.get_ident()))
    try:
        tmp.write_bytes(_registry_bytes(data))
        _atomic_replace(tmp, p)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def put(record: dict, root=None, *, mesh: M.Mesh | None = None) -> dict:
    with _STATE_LOCK:
        data = load(root, strict=mesh is not None)
        if mesh is not None:
            # Cleanup must not see the only copy as an orphan before registration.
            save_mesh(record["cached_mesh_key"], mesh, root)
        data["models"][str(record["model_id"])] = record
        save(data, root)
    return record


def get(model_id: str, root=None) -> dict | None:
    return load(root)["models"].get(str(model_id))


def _created(record: dict) -> float:
    value = record.get("created")
    try:
        if isinstance(value, (int, float)) and math.isfinite(value):
            return float(value)
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except (ValueError, OverflowError, OSError):
        return float("-inf")


def _newest_first(models: dict) -> list[dict]:
    # Creation timestamps have one-second resolution. Later inserts win ties.
    return sorted(reversed(models.values()), key=_created, reverse=True)


def list_models(root=None, limit: int | None = 20) -> list[dict]:
    rows = _newest_first(load(root)["models"])
    return rows if limit is None else rows[:max(1, int(limit))]


def model_summaries(root=None, limit: int | None = None) -> list[dict]:
    keys = ("model_id", "name", "kind", "quality", "created", "last_verify")
    return [{key: row.get(key) for key in keys} for row in list_models(root, limit)]


def last(root=None) -> dict | None:
    rows = list_models(root, 1)
    return rows[0] if rows else None


def new_id(mesh_hash: str, root=None) -> str:
    base = "mdl_%s" % str(mesh_hash)[:10]
    existing = load(root)["models"]
    if base not in existing:
        return base
    i = 2
    while "%s_%d" % (base, i) in existing:
        i += 1
    return "%s_%d" % (base, i)


def output_path(model_id: str, root=None, sub: str | None = None) -> Path:
    """Return a checked model path, without creating missing directories."""
    p = safe_child(safe_child(_state_dir(root), "out"), model_id)
    if sub:
        p = safe_child(p, sub)
    return p


def out_dir(model_id: str, root=None, sub: str | None = None) -> Path:
    p = output_path(model_id, root, sub)
    p.mkdir(parents=True, exist_ok=True)
    return p


def cache_key(*parts) -> str:
    import hashlib
    h = hashlib.sha256()
    for part in parts:
        h.update(str(part).encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def save_mesh(key: str, mesh: M.Mesh, root=None) -> Path:
    import numpy as np

    p = safe_child(atta_dir(root) / "cache", "%s.npz" % str(key)[:64])
    tmp = p.with_name("%s.tmp-%d-%d.npz" % (p.stem, os.getpid(),
                                            threading.get_ident()))
    try:
        np.savez_compressed(tmp, verts=mesh.verts, faces=mesh.faces)
        _atomic_replace(tmp, p)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return p


def load_mesh(key: str, root=None) -> M.Mesh | None:
    import numpy as np
    from . import mesh as M

    p = safe_child(atta_dir(root) / "cache", "%s.npz" % str(key)[:64])
    if not p.is_file():
        return None
    try:
        with np.load(p) as data:
            return M.Mesh(data["verts"], data["faces"], {"cached": True})
    except (OSError, ValueError, KeyError):
        return None


def _live_mesh_paths(cache: Path, models: dict) -> set[Path]:
    # A damaged registry cannot tell us which meshes are safe to discard.
    live = set()
    for mid, record in models.items():
        if not isinstance(record, dict) or record.get("model_id") != mid:
            raise ValueError("invalid model in workspace registry")
        key = record.get("cached_mesh_key")
        if record.get("kind") == "sculpt_asset" and (not isinstance(key, str) or not key):
            raise ValueError("missing sculpt mesh key in workspace registry")
        if key:
            live.add(safe_child(cache, "%s.npz" % str(key)[:64]))
    return live


def clear_cache(root=None) -> dict:
    with _STATE_LOCK:
        p = atta_dir(root) / "cache"
        live = _live_mesh_paths(p, load(root, strict=True)["models"])
        n = 0
        for f in _children(p):
            if f in live or ".tmp-" in f.name:
                continue
            try:
                if f.is_file():
                    f.unlink()
                else:
                    shutil.rmtree(f)
                n += 1
            except OSError:
                pass
    return {"removed": n, "dir": str(p)}


def _children(folder: Path):
    if folder.is_dir():
        for child in folder.iterdir():
            if not _is_link(child):
                yield child


def _files(folder: Path):
    for child in _children(folder):
        if child.is_dir():
            yield from _files(child)
        elif child.is_file():
            yield child


def workspace_stats(root=None) -> dict:
    """Count registered models, immediate output directories and file bytes."""
    with _STATE_LOCK:
        base = _state_dir(root)
        out = safe_child(base, "out")
        cache = safe_child(base, "cache")
        stats = {
            "models": len(load(root, strict=True)["models"]),
            "out_dirs": sum(p.is_dir() for p in _children(out)),
            "cache_files": 0, "cache_bytes": 0, "out_bytes": 0, "total_bytes": 0,
        }
        for p in _files(base):
            size = p.stat().st_size
            stats["total_bytes"] += size
            if cache in p.parents:
                stats["cache_files"] += 1
                stats["cache_bytes"] += size
            elif out in p.parents:
                stats["out_bytes"] += size
        return stats


def _prune(root, data, ids, *, orphans=False, mesh_cache=False, dry_run=False) -> dict:
    """Plan against one locked snapshot. Only immediate output children are removable."""
    base = _state_dir(root)
    out = safe_child(base, "out")
    cache = safe_child(base, "cache")
    models = data["models"]
    removed = {safe_child(out, mid) for mid in ids}
    for mid in ids:
        del models[mid]

    # Path comparisons also respect case-insensitive workspace names on Windows.
    kept = {out / mid for mid in models}
    dirs = sorted(p for p in _children(out)
                  if p.is_dir() and p not in kept and (orphans or p in removed))
    caches = []
    if mesh_cache:
        live = _live_mesh_paths(cache, models)
        caches = sorted(p for p in _children(cache) if p.is_file() and p.suffix == ".npz"
                        and p not in live and ".tmp-" not in p.name)

    reclaimed = sum(f.stat().st_size for p in dirs for f in _files(p))
    reclaimed += sum(p.stat().st_size for p in caches)
    if ids:
        reclaimed += (base / "models.json").stat().st_size - len(_registry_bytes(data))
    if not dry_run:
        for p in dirs:
            if _is_link(p) or p.resolve().parent != out:
                raise ValueError("unsafe workspace output directory")
            shutil.rmtree(p)
        # A failed directory removal leaves the rebuild recipe available.
        if ids:
            save(data, root)
        for p in caches:
            if _is_link(p) or p.resolve().parent != cache:
                raise ValueError("unsafe mesh cache file")
            p.unlink()
    return {
        "dry_run": dry_run,
        "deleted_models": ids,
        "deleted_dirs": [p.name for p in dirs],
        "deleted_cache_files": [p.name for p in caches],
        "reclaimed_bytes": max(0, reclaimed),
    }


def delete_model(model_id: str, root=None) -> dict:
    """Delete one registered model and its local output, never external exports."""
    with _STATE_LOCK:
        output_path(model_id, root)
        data = load(root, strict=True)
        found = model_id in data["models"]
        result = _prune(root, data, [model_id] if found else [])
        return {"model_id": model_id, "deleted": found, **result}


def _model_refs(value):
    if isinstance(value, dict):
        for key, child in value.items():
            if key in ("model_id", "target_model_id") and isinstance(child, str):
                yield child
            elif isinstance(child, (dict, list)):
                yield from _model_refs(child)
    elif isinstance(value, list):
        for child in value:
            yield from _model_refs(child)


def gc(root=None, *, keep_last: int = 20, max_age_days: float | None = None,
       clear_orphan_out: bool = True, clear_mesh_cache: bool = False,
       dry_run: bool = False) -> dict:
    """Protect the newest keep_last models and their dependencies.

    With an age limit, only collect older records beyond that protected set.
    Use keep_last=0 for age-only collection. A dry run has no filesystem writes.
    """
    if type(keep_last) is not int or keep_last < 0:
        raise ValueError("keep_last must be a non-negative integer")
    cutoff = None
    if max_age_days is not None:
        if not math.isfinite(max_age_days) or max_age_days < 0:
            raise ValueError("max_age_days must be finite and non-negative")
        cutoff = time.time() - max_age_days * 86400
    with _STATE_LOCK:
        # Never treat a damaged registry as an empty workspace of orphans.
        data = load(root, strict=True)
        models = data["models"]
        for mid, record in models.items():
            if not isinstance(record, dict) or record.get("model_id") != mid:
                raise ValueError("invalid model in workspace registry")
            output_path(mid, root)
        candidates = {
            r["model_id"] for r in _newest_first(models)[keep_last:]
            if cutoff is None or float("-inf") < _created(r) < cutoff
        }
        pending = list(models.keys() - candidates)
        while pending:
            record = models[pending.pop()]
            for ref in _model_refs([record.get("spec"), record.get("constraints")]):
                if ref in candidates:
                    candidates.remove(ref)
                    pending.append(ref)
        return _prune(root, data, sorted(candidates), orphans=clear_orphan_out,
                      mesh_cache=clear_mesh_cache, dry_run=dry_run)


def touch(record: dict, **updates) -> dict:
    """Merge updates into a record already in the registry."""
    with _STATE_LOCK:
        data = load()
        current = data["models"].get(str(record.get("model_id")), {})
        current.update({k: v for k, v in updates.items() if v is not None})
        current["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        data["models"][str(current["model_id"])] = current
        save(data)
    return current


__all__ = [
    "SCHEMA", "workspace", "atta_dir", "models_path", "load", "save", "put",
    "get", "list_models", "last", "new_id", "out_dir", "cache_key",
    "save_mesh", "load_mesh", "clear_cache", "touch",
    "safe_child", "output_path", "model_summaries", "delete_model", "workspace_stats", "gc",
]
