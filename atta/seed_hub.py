# -*- coding: utf-8 -*-
"""Local-first decentralized CAS seed hub & hybrid search engine (ATTA-SEED v1).

Storage layout (zero server, static Git/HTTP compatible)::

    <seed_home>/
    ├── manifest.json          # protocol version, count, index sha256
    ├── sources.json           # local + optional read-only federated sources
    ├── index.tsv              # lightweight metadata + phenotype index (~200B/row)
    └── objects/
        └── <h[:2]>/<h>.json   # immutable content-addressed seed object

Default ``seed_home`` prioritizes the active workspace:
``$ATTA_SEED_HOME`` -> ``$ATTA_HOME/seeds`` -> ``<workspace>/.atta/seeds``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from . import mesh as M
from . import seeds as seedsmod
from . import state
from .errors import AttaError

__all__ = [
    "MANIFEST_SCHEMA",
    "SOURCES_SCHEMA",
    "INDEX_COLUMNS",
    "seed_home",
    "bundled_seed_home",
    "ensure_hub",
    "put_seed",
    "distill_and_store",
    "get_object",
    "delete_seed",
    "build_index",
    "load_index",
    "search",
    "stats",
    "list_sources",
    "add_source",
    "remove_source",
    "find_twins",
]

MANIFEST_SCHEMA = "atta.seed.manifest/v1"
SOURCES_SCHEMA = "atta.seed.sources/v1"

INDEX_COLUMNS = (
    "hash",
    "name",
    "kind",
    "domain",
    "process",
    "tags",
    "codon",
    "params",
    "genus",
    "sym",
    "cavity",
    "max_layers",
    "size_mm",
    "wall_mm",
    "tortuosity",
    "vec",
    "summary",
)

_HUB_LOCK = threading.RLock()
_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]+")


# --------------------------------------------------------------------------- #
# 1. Path resolution & atomic file helpers
# --------------------------------------------------------------------------- #


def bundled_seed_home() -> Path | None:
    """Return the read-only seed hub bundled alongside the Atta repository, if present."""
    cand = Path(__file__).resolve().parents[1] / "seeds"
    if (cand / "index.tsv").is_file() and (cand / "objects").is_dir():
        return cand
    return None


def seed_home(root: str | Path | None = None) -> Path:
    """Resolve the active seed hub directory (workspace-local by default)."""
    if root is not None:
        return Path(root).expanduser().resolve()
    env_seed = os.environ.get("ATTA_SEED_HOME")
    if env_seed:
        return Path(env_seed).expanduser().resolve()
    env_home = os.environ.get("ATTA_HOME")
    if env_home:
        return (Path(env_home).expanduser().resolve() / "seeds")
    # Workspace-local preference: check cwd/.atta then repo-parent/.atta
    cwd_dot = Path.cwd().resolve() / ".atta"
    if cwd_dot.is_dir():
        return cwd_dot / "seeds"
    pkg_parent_dot = Path(__file__).resolve().parents[2] / ".atta"
    if pkg_parent_dot.is_dir():
        return pkg_parent_dot / "seeds"
    return state.atta_dir() / "seeds"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("%s.tmp-%d-%d" % (path.name, os.getpid(), threading.get_ident()))
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        state._atomic_replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _clean_tsv(value: Any) -> str:
    return re.sub(r"[\t\r\n]+", " ", str(value if value is not None else "")).strip()


def _object_path(base: Path, h: str) -> Path:
    h = str(h).strip().lower()
    return base / "objects" / h[:2] / f"{h}.json"


def ensure_hub(root: str | Path | None = None) -> Path:
    """Initialize hub directory, manifest, sources.json, and empty index.tsv."""
    base = seed_home(root)
    with _HUB_LOCK:
        (base / "objects").mkdir(parents=True, exist_ok=True)
        idx_p = base / "index.tsv"
        if not idx_p.exists():
            _atomic_write_text(idx_p, "\t".join(INDEX_COLUMNS) + "\n")
        src_p = base / "sources.json"
        if not src_p.exists():
            default_sources = {
                "schema": SOURCES_SCHEMA,
                "sources": [
                    {
                        "name": "local",
                        "type": "local",
                        "path": ".",
                        "enabled": True,
                        "writable": True,
                    }
                ],
            }
            _atomic_write_text(src_p, json.dumps(default_sources, ensure_ascii=False, indent=2) + "\n")
        man_p = base / "manifest.json"
        if not man_p.exists():
            _write_manifest(base, [])
    return base


def _write_manifest(base: Path, rows: list[dict]) -> dict:
    idx_p = base / "index.tsv"
    idx_bytes = idx_p.read_bytes() if idx_p.is_file() else b""
    counts = {"part": 0, "assembly": 0, "macro": 0}
    for r in rows:
        k = str(r.get("kind") or "part")
        counts[k] = counts.get(k, 0) + 1
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "protocol": "AS1",
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "count": len(rows),
        "counts_by_kind": counts,
        "index_sha256": hashlib.sha256(idx_bytes).hexdigest(),
    }
    _atomic_write_text(base / "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


# --------------------------------------------------------------------------- #
# 2. Index row serialization & parsing
# --------------------------------------------------------------------------- #


def _row_from_object(obj: Mapping) -> dict:
    tpl = obj["template"]
    phen = obj.get("phenotype") or {}
    m = phen.get("metrics") or {}
    sz = m.get("size_mm") or [0.0, 0.0, 0.0]
    vec = phen.get("vector") or []
    return {
        "hash": str(obj["hash"]).lower(),
        "name": str(tpl.get("name") or ""),
        "kind": str(tpl.get("kind") or "part"),
        "domain": str(tpl.get("domain") or "general"),
        "process": str(tpl.get("process") or "any"),
        "tags": list(tpl.get("tags") or []),
        "codon": str(phen.get("codon") or ""),
        "params": sorted(str(k) for k in (tpl.get("params") or {}).keys()),
        "genus": m.get("genus"),
        "sym": str(m.get("symmetry") or "C1"),
        "cavity": str(m.get("cavity_code") or "0"),
        "max_layers": int(m.get("max_layers") or 1),
        "size_mm": [round(float(x), 2) for x in sz[:3]],
        "wall_mm": round(float(m.get("wall_min_mm") or 0.0), 2),
        "tortuosity": round(float(m.get("tortuosity") or 1.0), 2),
        "vec": [round(float(x), 4) for x in vec],
        "summary": str(tpl.get("summary") or ""),
    }


def _format_tsv_row(row: Mapping) -> str:
    sz = row.get("size_mm") or [0, 0, 0]
    sz_s = ",".join(f"{float(x):.2f}" for x in sz[:3])
    vec_s = ",".join(f"{float(x):.4f}" for x in (row.get("vec") or []))
    g_s = "" if row.get("genus") is None else str(int(row["genus"]))
    vals = [
        row["hash"],
        row["name"],
        row["kind"],
        row["domain"],
        row["process"],
        ",".join(row.get("tags") or []),
        row.get("codon") or "",
        ",".join(row.get("params") or []),
        g_s,
        row.get("sym") or "C1",
        row.get("cavity") or "0",
        str(int(row.get("max_layers") or 1)),
        sz_s,
        f"{float(row.get('wall_mm') or 0.0):.2f}",
        f"{float(row.get('tortuosity') or 1.0):.2f}",
        vec_s,
        row.get("summary") or "",
    ]
    return "\t".join(_clean_tsv(v) for v in vals)


def _parse_tsv_line(line: str, source_name: str = "local") -> dict | None:
    parts = line.rstrip("\r\n").split("\t")
    if len(parts) < len(INDEX_COLUMNS):
        return None
    raw = dict(zip(INDEX_COLUMNS, parts))
    if raw["hash"] == "hash":
        return None
    try:
        genus = int(raw["genus"]) if raw["genus"] != "" else None
    except ValueError:
        genus = None
    try:
        sz = [float(x) for x in raw["size_mm"].split(",") if x]
        if len(sz) != 3:
            sz = [0.0, 0.0, 0.0]
    except ValueError:
        sz = [0.0, 0.0, 0.0]
    try:
        vec = [float(x) for x in raw["vec"].split(",") if x]
    except ValueError:
        vec = []
    return {
        "hash": raw["hash"].strip().lower(),
        "name": raw["name"].strip(),
        "kind": raw["kind"].strip(),
        "domain": raw["domain"].strip(),
        "process": raw["process"].strip(),
        "tags": [t for t in raw["tags"].split(",") if t],
        "codon": raw["codon"].strip(),
        "params": [p for p in raw["params"].split(",") if p],
        "genus": genus,
        "sym": raw["sym"].strip(),
        "cavity": raw["cavity"].strip(),
        "max_layers": int(raw["max_layers"] or 1),
        "size_mm": sz,
        "wall_mm": float(raw["wall_mm"] or 0.0),
        "tortuosity": float(raw["tortuosity"] or 1.0),
        "vec": vec,
        "summary": raw["summary"].strip(),
        "source": source_name,
    }


def _write_index_rows(base: Path, rows: list[dict]) -> None:
    ordered = sorted(rows, key=lambda r: (r["kind"], r["domain"], r["name"], r["hash"]))
    lines = ["\t".join(INDEX_COLUMNS)]
    for r in ordered:
        lines.append(_format_tsv_row(r))
    _atomic_write_text(base / "index.tsv", "\n".join(lines) + "\n")
    _write_manifest(base, ordered)


# --------------------------------------------------------------------------- #
# 3. Sources management (local-first, ready for future read-only static hubs)
# --------------------------------------------------------------------------- #


def list_sources(root: str | Path | None = None, *, include_bundled: bool | None = None) -> list[dict]:
    base = ensure_hub(root)
    srcs = None
    try:
        data = json.loads((base / "sources.json").read_text(encoding="utf-8"))
        raw = data.get("sources")
        if isinstance(raw, list) and raw:
            srcs = list(raw)
    except (OSError, ValueError):
        pass
    if not srcs:
        srcs = [{"name": "local", "type": "local", "path": ".", "enabled": True, "writable": True}]

    # Auto-attach the repo-bundled read-only seed hub for out-of-the-box usage
    # unless the caller explicitly isolated a custom root or ATTA_SEED_HOME.
    auto_bundled = (root is None and not os.environ.get("ATTA_SEED_HOME"))
    want_bundled = auto_bundled if include_bundled is None else bool(include_bundled)
    if want_bundled:
        bdir = bundled_seed_home()
        if bdir is not None and bdir.resolve() != base.resolve():
            if not any(s.get("name") == "bundled" for s in srcs):
                srcs.append({
                    "name": "bundled",
                    "type": "local",
                    "path": str(bdir),
                    "enabled": True,
                    "writable": False,
                })
    return srcs


def add_source(
    name: str,
    path_or_url: str,
    *,
    source_type: str | None = None,
    root: str | Path | None = None,
) -> dict:
    base = ensure_hub(root)
    sname = str(name).strip()
    if not sname or sname == "local":
        raise AttaError("bad_source", "source name must be non-empty and not 'local'", path="name")
    stype = source_type or ("http" if str(path_or_url).startswith(("http://", "https://")) else "local")
    with _HUB_LOCK:
        srcs = [s for s in list_sources(base, include_bundled=False) if s.get("name") != sname]
        entry = {
            "name": sname,
            "type": stype,
            "path": str(path_or_url),
            "enabled": True,
            "writable": False,
        }
        srcs.append(entry)
        _atomic_write_text(
            base / "sources.json",
            json.dumps({"schema": SOURCES_SCHEMA, "sources": srcs}, ensure_ascii=False, indent=2) + "\n",
        )
    return entry


def remove_source(name: str, *, root: str | Path | None = None) -> bool:
    base = ensure_hub(root)
    sname = str(name).strip()
    if sname == "local":
        raise AttaError("bad_source", "cannot remove primary 'local' source", path="name")
    with _HUB_LOCK:
        before = list_sources(base, include_bundled=False)
        after = [s for s in before if s.get("name") != sname]
        if len(after) == len(before):
            return False
        _atomic_write_text(
            base / "sources.json",
            json.dumps({"schema": SOURCES_SCHEMA, "sources": after}, ensure_ascii=False, indent=2) + "\n",
        )
    return True


def _resolve_source_dir(base: Path, src: Mapping) -> Path | None:
    if not src.get("enabled", True):
        return None
    if src.get("type") != "local":
        return None
    p = Path(str(src.get("path") or "."))
    return (base / p).resolve() if not p.is_absolute() else p.resolve()


# --------------------------------------------------------------------------- #
# 4. CAS object CRUD & index rebuild
# --------------------------------------------------------------------------- #


def load_index(root: str | Path | None = None, *, include_sources: bool = True) -> list[dict]:
    """Load index rows from the primary hub (and enabled local federated sources)."""
    base = ensure_hub(root)
    want_bundled = (root is None and not os.environ.get("ATTA_SEED_HOME"))
    rows: list[dict] = []
    seen: set[str] = set()
    sources = list_sources(base, include_bundled=want_bundled) if include_sources else [
        {"name": "local", "type": "local", "path": ".", "enabled": True}
    ]
    for src in sources:
        sdir = _resolve_source_dir(base, src)
        if sdir is None:
            continue
        idx_p = sdir / "index.tsv"
        if not idx_p.is_file():
            continue
        sname = str(src.get("name") or "local")
        try:
            text = idx_p.read_text(encoding="utf-8")
        except OSError:
            continue
        for line in text.splitlines()[1:]:
            if not line.strip():
                continue
            parsed = _parse_tsv_line(line, source_name=sname)
            if parsed is None or parsed["hash"] in seen:
                continue
            seen.add(parsed["hash"])
            rows.append(parsed)
    return rows


def get_object(
    hash_or_name: str,
    *,
    root: str | Path | None = None,
    verify_hash: bool = True,
) -> dict | None:
    """Fetch a seed CAS object by exact hash, unique hash prefix, or exact name."""
    base = ensure_hub(root)
    want_bundled = (root is None and not os.environ.get("ATTA_SEED_HOME"))
    key = str(hash_or_name or "").strip()
    if not key:
        return None
    key_lo = key.lower()

    # If user passed a full AS1 URI, extract its hash first
    if key.startswith(seedsmod.SEED_PREFIX):
        key_lo = seedsmod.parse_seed_uri(key)["hash"]

    target_hash = None
    if re.fullmatch(r"[0-9a-f]{16}", key_lo):
        target_hash = key_lo
    else:
        rows = load_index(root, include_sources=True)
        # Exact name match first (prefer local)
        name_hits = [r for r in rows if r["name"].lower() == key_lo]
        if name_hits:
            target_hash = name_hits[0]["hash"]
        else:
            # Hash prefix match
            pref_hits = [r for r in rows if r["hash"].startswith(key_lo)]
            if len(pref_hits) == 1:
                target_hash = pref_hits[0]["hash"]
            elif len(pref_hits) > 1:
                raise AttaError(
                    "ambiguous_seed",
                    "seed prefix %r matches %d seeds" % (key, len(pref_hits)),
                    path="seed",
                    fix="pass the full 16-hex hash or exact seed name",
                )

    if not target_hash:
        return None

    for src in list_sources(base, include_bundled=want_bundled):
        sdir = _resolve_source_dir(base, src)
        if sdir is None:
            continue
        p = _object_path(sdir, target_hash)
        if p.is_file():
            try:
                obj = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise AttaError(
                    "corrupt_seed_object",
                    "failed to read seed object %s: %s" % (target_hash, exc),
                    path="seed",
                    fix="rebuild or delete the corrupted seed object",
                )
            if verify_hash:
                actual = seedsmod.template_hash(obj.get("template") or {})
                if actual != target_hash:
                    raise AttaError(
                        "seed_hash_mismatch",
                        "CAS object %s failed integrity check (computed %s)" % (target_hash, actual),
                        path="seed",
                        fix="remove or replace the corrupted CAS file",
                    )
            return obj
    return None


def _vec_distance(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 999.0
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    # Weighted L2 emphasizing topology (genus/symmetry/cavity) + aspect + fill
    w = np.array([0.6, 0.6, 0.6, 1.2, 1.2, 1.1, 1.0, 1.0, 2.0, 1.5, 1.6, 0.8], dtype=np.float64)
    if len(va) != len(w):
        return float(np.linalg.norm(va - vb))
    return float(np.sqrt(np.mean(w * (va - vb) ** 2)))


def find_twins(
    phenotype_vec: list[float],
    *,
    kind: str | None = None,
    domain: str | None = None,
    exclude_hash: str | None = None,
    threshold: float = 0.08,
    root: str | Path | None = None,
) -> list[dict]:
    """Find near-identical phenotype twins in the same kind/domain."""
    rows = load_index(root, include_sources=True)
    twins = []
    for r in rows:
        if exclude_hash and r["hash"] == exclude_hash:
            continue
        if kind and r["kind"] != kind:
            continue
        if domain and r["domain"] != domain:
            continue
        dist = _vec_distance(phenotype_vec, r.get("vec") or [])
        if dist <= threshold:
            twins.append({"hash": r["hash"], "name": r["name"], "codon": r["codon"], "distance": round(dist, 4)})
    twins.sort(key=lambda x: x["distance"])
    return twins[:5]


def put_seed(
    gate_result: Mapping,
    *,
    root: str | Path | None = None,
    overwrite: bool = False,
) -> dict:
    """Persist a seed that passed ``seeds.seed_gate()`` into the local CAS hub."""
    if not gate_result.get("passed"):
        raise AttaError(
            "seed_gate_failed",
            "refusing to store seed that did not pass seed_gate",
            path="gate_result",
            fix="fix the reported gate errors and re-run seed_gate",
            details={"errors": gate_result.get("errors") or []},
        )
    base = ensure_hub(root)
    tpl = seedsmod._genotype_body(gate_result["template"])
    h = seedsmod.template_hash(tpl)
    phen = gate_result["phenotype"]
    receipt = gate_result["quality_receipt"]
    seed_uri = gate_result.get("seed_uri") or seedsmod.encode_seed(tpl, phen["codon"])

    obj = {
        "schema": seedsmod.SEED_OBJECT_SCHEMA,
        "hash": h,
        "seed_uri": seed_uri,
        "template": tpl,
        "phenotype": phen,
        "quality_receipt": receipt,
        "signature": None,
    }
    obj_path = _object_path(base, h)

    with _HUB_LOCK:
        existed = obj_path.is_file()
        twins = find_twins(
            phen.get("vector") or [],
            kind=tpl["kind"],
            domain=tpl["domain"],
            exclude_hash=h,
            root=base,
        )
        if existed and not overwrite:
            return {
                "status": "duplicate_exact",
                "hash": h,
                "name": tpl["name"],
                "kind": tpl["kind"],
                "codon": phen["codon"],
                "seed_uri": seed_uri,
                "path": str(obj_path),
                "twins": twins,
            }
        _atomic_write_text(obj_path, json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
        # Atomically update local index.tsv
        local_rows = [r for r in load_index(base, include_sources=False) if r["hash"] != h]
        local_rows.append(_row_from_object(obj))
        _write_index_rows(base, local_rows)

    return {
        "status": "updated" if existed else "stored",
        "hash": h,
        "name": tpl["name"],
        "kind": tpl["kind"],
        "domain": tpl["domain"],
        "codon": phen["codon"],
        "seed_uri": seed_uri,
        "path": str(obj_path),
        "twins": twins,
    }


def distill_and_store(
    source: Mapping,
    *,
    name: str,
    kind: str | None = None,
    params: Mapping | None = None,
    summary: str = "",
    domain: str = "general",
    process: str = "any",
    tags: list[str] | tuple[str, ...] | None = None,
    constraints: list[str] | tuple[str, ...] | None = None,
    presets: Mapping | None = None,
    parent: str | None = None,
    genus_rules: list[dict] | None = None,
    thin_feature: bool = False,
    root: str | Path | None = None,
    dry_run: bool = False,
    check_sensitivity: bool = True,
    n_lhs: int = 6,
) -> dict:
    """One-shot distill -> unified seed_gate -> store into local hub."""
    tpl = seedsmod.distill(
        source,
        name=name,
        kind=kind,
        params=params,
        summary=summary,
        domain=domain,
        process=process,
        tags=tags,
        constraints=constraints,
        presets=presets,
        parent=parent,
        genus_rules=genus_rules,
        thin_feature=thin_feature,
    )
    gate = seedsmod.seed_gate(tpl, check_sensitivity=check_sensitivity, n_lhs=n_lhs)
    if not gate["passed"]:
        return {
            "status": "rejected",
            "passed": False,
            "hash": gate["hash"],
            "name": tpl["name"],
            "kind": tpl["kind"],
            "errors": gate["errors"],
            "warnings": gate["warnings"],
            "quality_receipt": gate["quality_receipt"],
            "ms": gate["ms"],
        }
    if dry_run:
        return {
            "status": "dry_run_passed",
            "passed": True,
            "hash": gate["hash"],
            "name": tpl["name"],
            "kind": tpl["kind"],
            "codon": gate["phenotype"]["codon"],
            "seed_uri": gate["seed_uri"],
            "phenotype": gate["phenotype"],
            "quality_receipt": gate["quality_receipt"],
            "warnings": gate["warnings"],
            "ms": gate["ms"],
        }
    stored = put_seed(gate, root=root)
    return {
        "status": stored["status"],
        "passed": True,
        "hash": stored["hash"],
        "name": stored["name"],
        "kind": tpl["kind"],
        "domain": tpl["domain"],
        "codon": stored["codon"],
        "seed_uri": stored["seed_uri"],
        "path": stored["path"],
        "twins": stored["twins"],
        "quality_receipt": gate["quality_receipt"],
        "warnings": gate["warnings"],
        "ms": gate["ms"],
    }


def delete_seed(hash_or_name: str, *, root: str | Path | None = None) -> dict:
    """Remove a seed from the writable local hub and update index.tsv."""
    base = ensure_hub(root)
    obj = get_object(hash_or_name, root=base, verify_hash=False)
    if obj is None:
        return {"deleted": False, "query": str(hash_or_name), "message": "seed not found"}
    h = str(obj["hash"]).lower()
    p = _object_path(base, h)
    with _HUB_LOCK:
        if p.is_file():
            p.unlink()
        local_rows = [r for r in load_index(base, include_sources=False) if r["hash"] != h]
        _write_index_rows(base, local_rows)
    return {"deleted": True, "hash": h, "name": (obj.get("template") or {}).get("name")}


def build_index(root: str | Path | None = None) -> dict:
    """Rebuild ``index.tsv`` and ``manifest.json`` from all valid CAS objects."""
    base = ensure_hub(root)
    obj_root = base / "objects"
    rows: list[dict] = []
    skipped: list[dict] = []
    with _HUB_LOCK:
        for p in sorted(obj_root.rglob("*.json")):
            try:
                obj = json.loads(p.read_text(encoding="utf-8"))
                h = str(obj.get("hash") or "").lower()
                actual = seedsmod.template_hash(obj.get("template") or {})
                if h != actual:
                    skipped.append({"path": str(p), "reason": f"hash mismatch ({h} != {actual})"})
                    continue
                rows.append(_row_from_object(obj))
            except Exception as exc:  # noqa: BLE001
                skipped.append({"path": str(p), "reason": str(exc)})
        _write_index_rows(base, rows)
    return {
        "hub": str(base),
        "indexed": len(rows),
        "skipped": skipped,
    }


# --------------------------------------------------------------------------- #
# 5. Hybrid two-stage search: Faceted + Phenotype + BM25 + Shape Vector RRF
# --------------------------------------------------------------------------- #


def _tokenize(text: str) -> list[str]:
    """Mixed English word + Chinese unigram/bigram tokenizer (zero deps)."""
    s = str(text or "").lower().replace("_", " ").replace("-", " ")
    tokens: list[str] = []
    for m in _TOKEN_RE.finditer(s):
        chunk = m.group(0)
        if chunk.isascii():
            tokens.append(chunk)
        else:
            # CJK: emit both individual chars and overlapping bigrams for recall & precision
            for ch in chunk:
                tokens.append(ch)
            for i in range(len(chunk) - 1):
                tokens.append(chunk[i:i + 2])
    return tokens


def _bm25_scores(query: str, rows: list[dict]) -> dict[str, float]:
    q_tokens = _tokenize(query)
    if not q_tokens or not rows:
        return {}
    q_low = str(query).strip().lower()
    docs: list[tuple[str, list[str], dict]] = []
    df: dict[str, int] = {}
    for r in rows:
        # Boost name & tags by repeating them in the virtual document
        text = " ".join([
            r["name"], r["name"], r["name"],
            " ".join(r.get("tags") or []),
            " ".join(r.get("tags") or []),
            r.get("domain") or "",
            r.get("kind") or "",
            r.get("summary") or "",
            " ".join(r.get("params") or []),
        ])
        toks = _tokenize(text)
        docs.append((r["hash"], toks, r))
        for t in set(toks):
            df[t] = df.get(t, 0) + 1

    N = len(docs)
    avgdl = sum(len(t) for _, t, _ in docs) / max(1, N)
    k1, b = 1.5, 0.75
    scores: dict[str, float] = {}
    for h, toks, r in docs:
        tf: dict[str, int] = {}
        for t in toks:
            tf[t] = tf.get(t, 0) + 1
        dl = len(toks)
        sc = 0.0
        for qt in q_tokens:
            f = tf.get(qt, 0)
            if f == 0:
                continue
            idf = math.log(1.0 + (N - df.get(qt, 0) + 0.5) / (df.get(qt, 0) + 0.5))
            sc += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / max(avgdl, 1.0)))
        # Exact / substring name boost
        name_lo = r["name"].lower()
        if q_low == name_lo:
            sc += 8.0
        elif q_low and q_low in name_lo:
            sc += 3.0
        elif q_low and any(q_low == t.lower() for t in (r.get("tags") or [])):
            sc += 2.5
        if sc > 0.0:
            scores[h] = sc
    return scores


def _normalize_cavity_filter(raw: str | None) -> str | None:
    if not raw:
        return None
    s = str(raw).strip().lower()
    aliases = {
        "solid_core": "0", "solid": "0", "k0": "0", "0": "0",
        "open_cavity": "1o", "open": "1o", "k1o": "1o", "1o": "1o",
        "sealed_cavity": "1s", "sealed": "1s", "k1s": "1s", "1s": "1s",
        "through_passage": "1t", "through": "1t", "passage": "1t", "k1t": "1t", "1t": "1t",
    }
    return aliases.get(s, s)


def _resolve_similarity_vector(similar_to: Any, root: Path) -> list[float] | None:
    if similar_to is None:
        return None
    if isinstance(similar_to, (list, tuple)) and len(similar_to) == 12:
        return [float(x) for x in similar_to]
    if isinstance(similar_to, M.Mesh):
        return seedsmod.extract_phenotype(similar_to)["vector"]
    if isinstance(similar_to, Mapping):
        if "vector" in similar_to and isinstance(similar_to["vector"], list):
            return [float(x) for x in similar_to["vector"]]
        if "phenotype" in similar_to and isinstance(similar_to["phenotype"], Mapping):
            v = similar_to["phenotype"].get("vector")
            if isinstance(v, list):
                return [float(x) for x in v]
    if isinstance(similar_to, str):
        s = similar_to.strip()
        # Try existing seed hash/name first
        obj = get_object(s, root=root, verify_hash=False)
        if obj is not None:
            v = (obj.get("phenotype") or {}).get("vector")
            if isinstance(v, list):
                return [float(x) for x in v]
        # Try workspace model_id
        if s.startswith("mdl_"):
            from .core import kernel as _kernel
            _, mesh, _ = _kernel.load_model(s)
            return seedsmod.extract_phenotype(mesh)["vector"]
    return None


def search(
    query: str | None = None,
    *,
    kind: str | None = None,
    domain: str | None = None,
    process: str | None = None,
    tags: list[str] | tuple[str, ...] | None = None,
    genus: int | None = None,
    genus_min: int | None = None,
    genus_max: int | None = None,
    symmetry: str | None = None,
    cavity: str | None = None,
    wall_min_mm: float | None = None,
    wall_max_mm: float | None = None,
    layers_min: int | None = None,
    layers_max: int | None = None,
    similar_to: Any = None,
    limit: int = 8,
    root: str | Path | None = None,
) -> dict:
    """Two-stage funnel search returning compact LLM-friendly seed cards."""
    t0 = time.perf_counter()
    base = ensure_hub(root)
    rows = load_index(root, include_sources=True)
    total_indexed = len(rows)

    # Stage 1a: Exact faceted & phenotype filters
    cav_f = _normalize_cavity_filter(cavity)
    sym_f = str(symmetry).strip().upper().replace("C_INF", "CINF") if symmetry else None
    req_tags = {str(t).strip().lower() for t in (tags or []) if str(t).strip()}

    filtered: list[dict] = []
    for r in rows:
        if kind and r["kind"] != str(kind).strip().lower():
            continue
        if domain and r["domain"] != str(domain).strip().lower():
            continue
        if process and r["process"] not in (str(process).strip().lower(), "any"):
            continue
        if req_tags and not req_tags.issubset({t.lower() for t in (r.get("tags") or [])}):
            continue
        if genus is not None and r.get("genus") != int(genus):
            continue
        if genus_min is not None and (r.get("genus") is None or int(r["genus"]) < int(genus_min)):
            continue
        if genus_max is not None and (r.get("genus") is None or int(r["genus"]) > int(genus_max)):
            continue
        if cav_f and r.get("cavity") != cav_f:
            continue
        if sym_f and str(r.get("sym") or "").upper() != sym_f:
            continue
        if wall_min_mm is not None and float(r.get("wall_mm") or 0.0) < float(wall_min_mm):
            continue
        if wall_max_mm is not None and float(r.get("wall_mm") or 0.0) > float(wall_max_mm):
            continue
        if layers_min is not None and int(r.get("max_layers") or 1) < int(layers_min):
            continue
        if layers_max is not None and int(r.get("max_layers") or 1) > int(layers_max):
            continue
        filtered.append(r)

    # Stage 1b: Dual-channel ranking with Reciprocal Rank Fusion (RRF)
    q_str = str(query or "").strip()
    bm25 = _bm25_scores(q_str, filtered) if q_str else {}
    sim_vec = _resolve_similarity_vector(similar_to, base)
    sim_dists: dict[str, float] = {}
    if sim_vec is not None:
        for r in filtered:
            sim_dists[r["hash"]] = _vec_distance(sim_vec, r.get("vec") or [])

    # When text query is provided (without shape similarity), require text match
    if q_str and sim_vec is None:
        candidates = [r for r in filtered if r["hash"] in bm25]
    else:
        candidates = list(filtered)

    bm25_rank = {
        h: idx + 1
        for idx, (h, _) in enumerate(sorted(bm25.items(), key=lambda kv: kv[1], reverse=True))
    }
    sim_rank = {
        h: idx + 1
        for idx, (h, _) in enumerate(sorted(sim_dists.items(), key=lambda kv: kv[1]))
    }

    scored: list[tuple[float, dict]] = []
    for r in candidates:
        h = r["hash"]
        rrf = 0.0
        if h in bm25_rank:
            rrf += 1.0 / (60.0 + bm25_rank[h])
        if h in sim_rank:
            rrf += 1.0 / (60.0 + sim_rank[h])
        if not q_str and sim_vec is None:
            rrf = 1.0
        scored.append((rrf, r))

    scored.sort(key=lambda pair: (-pair[0], pair[1]["name"], pair[1]["hash"]))
    lim = max(1, min(50, int(limit)))
    top = scored[:lim]

    cards = []
    for sc, r in top:
        card: dict[str, Any] = {
            "hash": r["hash"],
            "name": r["name"],
            "kind": r["kind"],
            "domain": r["domain"],
            "process": r["process"],
            "codon": r["codon"],
            "params": r["params"],
            "tags": r["tags"][:8],
            "summary": r["summary"],
            "score": round(sc, 5),
            "source": r.get("source", "local"),
        }
        if r["hash"] in sim_dists:
            card["shape_distance"] = round(sim_dists[r["hash"]], 4)
        cards.append(card)

    return {
        "hub": str(base),
        "total_indexed": total_indexed,
        "matched": len(candidates),
        "shown": len(cards),
        "query": q_str or None,
        "cards": cards,
        "ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def stats(root: str | Path | None = None) -> dict:
    """Return compact hub statistics grouped by kind and domain."""
    base = ensure_hub(root)
    want_bundled = (root is None and not os.environ.get("ATTA_SEED_HOME"))
    rows = load_index(root, include_sources=True)
    by_kind: dict[str, int] = {}
    by_domain: dict[str, int] = {}
    for r in rows:
        by_kind[r["kind"]] = by_kind.get(r["kind"], 0) + 1
        by_domain[r["domain"]] = by_domain.get(r["domain"], 0) + 1
    return {
        "hub": str(base),
        "total": len(rows),
        "by_kind": by_kind,
        "by_domain": by_domain,
        "sources": list_sources(base, include_bundled=want_bundled),
    }
