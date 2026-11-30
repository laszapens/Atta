# -*- coding: utf-8 -*-
"""ATTA-SEED v1 — Declarative geometric DNA protocol & unified quality gate.

Zero-RCE, pure-declarative parametric seeds for Atta 1.3.1beta's blank-slate
kernel.  Supports three first-class citizen kinds:

* ``part``     — Spec v3 ``kind="graph"`` single parametric part template
* ``assembly`` — Spec v3 ``kind="assembly"`` multi-part parametric assembly
* ``macro``    — Reusable local feature gene (0-input generator or 1-input
  ``$input`` modifier) that any graph can import via ``{"$seed": "..."}``.

Seed URI format (dual-segment DNA)::

    Inline (payload <= 2048 chars):
        AS1:<phenotype_codon>@<16-hex-blake2s>~<zlib+base64url>[?k=v&...]
    Ref (large assembly > 2048 chars):
        AS1:<phenotype_codon>@<16-hex-blake2s>[?k=v&...]

All algorithms use only Python stdlib + NumPy + SciPy + Atta's pure kernel
(zero new third-party dependencies, zero ``bpy``).
"""

from __future__ import annotations

import ast
import base64
import copy
import hashlib
import json
import math
import re
import time
import urllib.parse
import zlib
from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy.stats import qmc

from . import assembly as assemblymod
from . import assembly_perception as asmp
from . import features
from . import mesh as M
from . import perception
from . import recipes as recipesmod
from . import spec as specmod
from .errors import AttaError
from .version import SCHEMA_SPEC, VERSION

__all__ = [
    "SEED_SCHEMA",
    "SEED_OBJECT_SCHEMA",
    "SEED_PREFIX",
    "INLINE_PAYLOAD_LIMIT",
    "VALID_KINDS",
    "VALID_DOMAINS",
    "VALID_PROCESSES",
    "canonical_json",
    "template_hash",
    "encode_seed",
    "decode_seed",
    "parse_seed_uri",
    "extract_phenotype",
    "distill",
    "seed_gate",
    "sprout",
    "eject",
    "register_as_recipe",
]

SEED_SCHEMA = "atta.recipe.template/v1"
SEED_OBJECT_SCHEMA = "atta.seed.object/v1"
SEED_PREFIX = "AS1:"
INLINE_PAYLOAD_LIMIT = 2048
MAX_COMPRESSED_BYTES = 65536
MAX_DECOMPRESSED_BYTES = 524288

VALID_KINDS = ("part", "assembly", "macro")
VALID_DOMAINS = (
    "enclosure",
    "bracket",
    "transmission",
    "fastener",
    "fluid",
    "robotics",
    "optics",
    "architecture",
    "furniture",
    "surface",
    "lattice",
    "organic",
    "consumer",
    "general",
)
VALID_PROCESSES = (
    "fdm_print",
    "sla",
    "cnc_3axis",
    "injection",
    "sheet_metal",
    "any",
)

# Resource & safety limits enforced by Gate 1
MAX_FEATURES = 80
MAX_ASSEMBLY_PARTS = 32
MAX_REPEAT_ITEMS = 256
MAX_TRIS = 150000
MIN_WALL_MM = 0.35

_SAFE_AST_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.IfExp,
    ast.Call,
    ast.Name,
    ast.Constant,
    ast.List,
    ast.Tuple,
    ast.ListComp,
    ast.comprehension,
    ast.Subscript,
    ast.Slice,
    ast.Load,
    ast.Store,
    # Operators
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.UAdd,
    ast.USub,
    ast.Not,
    ast.And,
    ast.Or,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
)

_SAFE_FUNCS = set(features._FUNCS.keys()) | {"bool", "True", "False"}
_HASH_RE = re.compile(r"^[0-9a-f]{16}$")
_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.\-]{0,79}$")


# --------------------------------------------------------------------------- #
# 1. RFC 8785-inspired canonical JSON & BLAKE2s content addressing
# --------------------------------------------------------------------------- #


def _canonicalize_value(val: Any) -> Any:
    """Recursively normalize values for deterministic cross-platform hashing.

    * Object keys sorted by UTF-16 code unit order (RFC 8785 / JCS).
    * Negative zero normalized to ``0``; ``NaN`` / ``Infinity`` rejected.
    * Floating dust rounded to 9 decimal places so identical CAD templates
      hash identically across platforms.
    """
    if val is None or isinstance(val, bool) or isinstance(val, str):
        return val
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        f = float(val)
        if not math.isfinite(f):
            raise AttaError(
                "bad_seed",
                "seed template contains non-finite float (%r)" % (val,),
                path="template",
                fix="replace NaN/Infinity with finite numbers",
            )
        r = round(f, 9)
        if r == 0.0:
            return 0
        if abs(r - round(r)) < 1e-12 and abs(r) < 1e15:
            return int(round(r))
        return r
    if isinstance(val, np.ndarray):
        return [_canonicalize_value(x) for x in val.tolist()]
    if isinstance(val, (list, tuple)):
        return [_canonicalize_value(x) for x in val]
    if isinstance(val, Mapping):
        items = [(str(k), _canonicalize_value(v)) for k, v in val.items()]
        items.sort(key=lambda kv: kv[0].encode("utf-16-be"))
        return dict(items)
    raise AttaError(
        "bad_seed",
        "unsupported non-JSON value type in seed template: %s" % type(val).__name__,
        path="template",
        fix="use only plain JSON types (dict, list, str, int, float, bool, null)",
    )


def canonical_json(obj: Any) -> str:
    """Serialize ``obj`` into deterministic, whitespace-free canonical JSON."""
    norm = _canonicalize_value(obj)
    return json.dumps(norm, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _genotype_body(template: Mapping) -> dict:
    """Extract the canonical genotype dict hashed for content addressing."""
    if not isinstance(template, Mapping):
        raise AttaError(
            "bad_seed",
            "template must be a JSON object",
            path="template",
            fix="pass a valid atta.recipe.template/v1 dict",
        )
    if "template" in template and template.get("schema") == SEED_OBJECT_SCHEMA:
        template = template["template"]
    kind = str(template.get("kind") or "part").strip().lower()
    body: dict[str, Any] = {
        "schema": SEED_SCHEMA,
        "kind": kind,
        "name": str(template.get("name") or "").strip(),
        "summary": str(template.get("summary") or "").strip(),
        "domain": str(template.get("domain") or "general").strip().lower(),
        "process": str(template.get("process") or "any").strip().lower(),
        "tags": sorted({str(t).strip().lower() for t in (template.get("tags") or []) if str(t).strip()}),
        "parent": str(template["parent"]).strip() if template.get("parent") else None,
        "thin_feature": bool(template.get("thin_feature", False)),
        "genus_rules": list(template.get("genus_rules") or []),
        "params": dict(template.get("params") or {}),
        "constraints": [str(c).strip() for c in (template.get("constraints") or []) if str(c).strip()],
        "presets": dict(template.get("presets") or {}),
    }
    if kind == "macro":
        body["macro"] = copy.deepcopy(template.get("macro") or {})
    else:
        body["spec"] = copy.deepcopy(template.get("spec") or {})
    return _canonicalize_value(body)


def template_hash(template: Mapping) -> str:
    """Compute the 16-hex (64-bit) BLAKE2s content hash of a template."""
    raw = canonical_json(_genotype_body(template)).encode("utf-8")
    return hashlib.blake2s(raw, digest_size=8).hexdigest()


# --------------------------------------------------------------------------- #
# 2. Dual-segment DNA encoding & decoding
# --------------------------------------------------------------------------- #


def _format_query_val(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        r = round(float(v), 6)
        if r == 0.0:
            return "0"
        if abs(r - round(r)) < 1e-9:
            return str(int(round(r)))
        return ("%g" % r)
    return str(v)


def _parse_query_val(raw: str) -> Any:
    s = raw.strip()
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    try:
        iv = int(s)
        if str(iv) == s:
            return iv
    except ValueError:
        pass
    try:
        fv = float(s)
        if math.isfinite(fv):
            return fv
    except ValueError:
        pass
    return s


def encode_seed(
    template: Mapping,
    codon: str,
    *,
    overrides: Mapping | None = None,
    force_ref: bool = False,
) -> str:
    """Encode a template + objective phenotype codon into an ``AS1:...`` URI."""
    body = _genotype_body(template)
    h = template_hash(body)
    raw_bytes = canonical_json(body).encode("utf-8")
    comp = zlib.compress(raw_bytes, level=9)
    b64 = base64.urlsafe_b64encode(comp).decode("ascii").rstrip("=")
    if force_ref or len(b64) > INLINE_PAYLOAD_LIMIT:
        uri = f"{SEED_PREFIX}{codon}@{h}"
    else:
        uri = f"{SEED_PREFIX}{codon}@{h}~{b64}"
    if overrides:
        pairs = sorted((str(k), _format_query_val(v)) for k, v in overrides.items())
        uri += "?" + urllib.parse.urlencode(pairs)
    return uri


def parse_seed_uri(uri: str) -> dict:
    """Parse an ``AS1:...`` URI without decompressing its payload."""
    if not isinstance(uri, str) or not uri.strip().startswith(SEED_PREFIX):
        raise AttaError(
            "bad_seed_uri",
            "seed URI must start with %r" % SEED_PREFIX,
            path="seed",
            fix="pass an AS1:<codon>@<hash>[~<payload>][?k=v] string",
        )
    s = uri.strip()[len(SEED_PREFIX):]
    query_str = ""
    if "?" in s:
        s, query_str = s.split("?", 1)
    payload_b64 = None
    if "~" in s:
        s, payload_b64 = s.split("~", 1)
    if "@" not in s:
        raise AttaError(
            "bad_seed_uri",
            "seed URI missing '@<hash>' segment",
            path="seed",
            fix="use AS1:<codon>@<16-hex-hash>",
        )
    codon, h = s.rsplit("@", 1)
    h = h.strip().lower()
    if not _HASH_RE.fullmatch(h):
        raise AttaError(
            "bad_seed_uri",
            "invalid seed hash %r (expected 16 lowercase hex chars)" % h,
            path="seed",
            fix="verify the seed hash",
        )
    overrides: dict[str, Any] = {}
    if query_str:
        for k, v in urllib.parse.parse_qsl(query_str, keep_blank_values=False):
            overrides[k] = _parse_query_val(v)
    return {
        "codon": codon.strip(),
        "hash": h,
        "inline": payload_b64 is not None,
        "payload_b64": payload_b64,
        "overrides": overrides,
    }


def decode_seed(uri: str, *, hub: Any = None) -> dict:
    """Decode an ``AS1:...`` URI, verifying content hash integrity."""
    parsed = parse_seed_uri(uri)
    h = parsed["hash"]
    template = None
    if parsed["inline"]:
        b64 = str(parsed["payload_b64"] or "")
        pad = "=" * ((4 - len(b64) % 4) % 4)
        try:
            comp = base64.urlsafe_b64decode(b64 + pad)
        except Exception as exc:  # noqa: BLE001
            raise AttaError(
                "bad_seed_payload",
                "invalid base64url seed payload: %s" % exc,
                path="seed",
                fix="check that the seed string was not truncated",
            )
        if len(comp) > MAX_COMPRESSED_BYTES:
            raise AttaError(
                "seed_too_large",
                "compressed seed payload exceeds %d bytes" % MAX_COMPRESSED_BYTES,
                path="seed",
                fix="store large seeds as ref-only CAS objects",
            )
        try:
            dobj = zlib.decompressobj()
            raw = dobj.decompress(comp, MAX_DECOMPRESSED_BYTES + 1)
            if len(raw) > MAX_DECOMPRESSED_BYTES or dobj.unconsumed_tail:
                raise AttaError(
                    "seed_zip_bomb",
                    "decompressed seed payload exceeds %d bytes" % MAX_DECOMPRESSED_BYTES,
                    path="seed",
                    fix="reject oversized or zip-bomb seed payloads",
                )
            template = json.loads(raw.decode("utf-8"))
        except AttaError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise AttaError(
                "bad_seed_payload",
                "failed to decompress/parse seed payload: %s" % exc,
                path="seed",
                fix="verify the seed payload is intact",
            )
    else:
        if hub is None:
            from . import seed_hub as _hub
            hub = _hub
        obj = hub.get_object(h)
        if obj is None:
            raise AttaError(
                "seed_not_found",
                "ref-only seed %r not found in local seed hub" % h,
                path="seed",
                fix="sync or store the seed object in the local seed hub first",
            )
        template = obj.get("template")

    actual_hash = template_hash(template)
    if actual_hash != h:
        raise AttaError(
            "seed_hash_mismatch",
            "seed content hash mismatch: expected %s, got %s" % (h, actual_hash),
            path="seed",
            fix="the seed payload or CAS object was corrupted or tampered with",
        )
    return {
        "hash": h,
        "codon": parsed["codon"],
        "inline": parsed["inline"],
        "overrides": parsed["overrides"],
        "template": _genotype_body(template),
    }


# --------------------------------------------------------------------------- #
# 3. Safe AST & declarative purity verification (Gate 1)
# --------------------------------------------------------------------------- #


def _check_expr_ast(expr: str, path: str, errors: list[dict]) -> None:
    if not isinstance(expr, str) or not expr.strip():
        return
    if len(expr) > 4096:
        errors.append({
            "gate": "security",
            "code": "expr_too_long",
            "path": path,
            "message": "expression exceeds 4096 chars",
        })
        return
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        errors.append({
            "gate": "security",
            "code": "expr_syntax",
            "path": path,
            "message": "invalid expression syntax: %s" % exc.msg,
        })
        return
    for node in ast.walk(tree):
        if not isinstance(node, _SAFE_AST_NODES):
            errors.append({
                "gate": "security",
                "code": "forbidden_ast",
                "path": path,
                "message": "forbidden syntax %s in declarative expression" % type(node).__name__,
            })
            return
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCS:
                fn = getattr(node.func, "id", type(node.func).__name__)
                errors.append({
                    "gate": "security",
                    "code": "forbidden_call",
                    "path": path,
                    "message": "function %r is not in Atta safe expression whitelist" % fn,
                })
                return
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            errors.append({
                "gate": "security",
                "code": "forbidden_dunder",
                "path": path,
                "message": "dunder name %r is forbidden" % node.id,
            })
            return


def _scan_value_for_security(val: Any, path: str, errors: list[dict]) -> None:
    if isinstance(val, Mapping):
        if "$expr" in val and isinstance(val["$expr"], str):
            _check_expr_ast(val["$expr"], path + ".$expr", errors)
        for k, v in val.items():
            if k == "$expr":
                continue
            _scan_value_for_security(v, f"{path}.{k}", errors)
    elif isinstance(val, list):
        for i, item in enumerate(val):
            _scan_value_for_security(item, f"{path}[{i}]", errors)


def _scan_features_security(
    feats: list,
    path: str,
    errors: list[dict],
    vars_map: Mapping | None = None,
    macros_map: Mapping | None = None,
) -> None:
    if not isinstance(feats, list) or not feats:
        errors.append({
            "gate": "security",
            "code": "empty_features",
            "path": path,
            "message": "features list must be non-empty",
        })
        return
    if len(feats) > MAX_FEATURES:
        errors.append({
            "gate": "security",
            "code": "too_many_features",
            "path": path,
            "message": "feature count %d exceeds limit %d" % (len(feats), MAX_FEATURES),
        })
        return
    if isinstance(vars_map, Mapping):
        for vk, vv in vars_map.items():
            if isinstance(vv, str):
                _check_expr_ast(vv, f"{path}.vars.{vk}", errors)
            else:
                _scan_value_for_security(vv, f"{path}.vars.{vk}", errors)
    if isinstance(macros_map, Mapping):
        for mk, mv in macros_map.items():
            if isinstance(mv, Mapping) and "$seed" in mv:
                continue
            if isinstance(mv, Mapping):
                _scan_features_security(
                    mv.get("features") or [],
                    f"{path}.macros.{mk}",
                    errors,
                    vars_map=mv.get("vars"),
                    macros_map=None,
                )
    for i, row in enumerate(feats):
        rpath = f"{path}[{i}]"
        if not isinstance(row, Mapping):
            errors.append({
                "gate": "security",
                "code": "bad_feature_row",
                "path": rpath,
                "message": "feature row must be a JSON object",
            })
            continue
        op = str(row.get("op") or "").strip().lower()
        if op not in features.FEATURE_OPS:
            errors.append({
                "gate": "security",
                "code": "unknown_op",
                "path": rpath + ".op",
                "message": "unknown or disallowed feature op %r" % op,
            })
        if "when" in row and isinstance(row["when"], str):
            _check_expr_ast(row["when"], rpath + ".when", errors)
        elif "when" in row:
            _scan_value_for_security(row["when"], rpath + ".when", errors)
        rep = row.get("repeat")
        if isinstance(rep, Mapping):
            for rk in ("count", "start", "step", "values"):
                rv = rep.get(rk)
                if isinstance(rv, str):
                    _check_expr_ast(rv, f"{rpath}.repeat.{rk}", errors)
                elif rv is not None:
                    _scan_value_for_security(rv, f"{rpath}.repeat.{rk}", errors)
            cnt = rep.get("count")
            if isinstance(cnt, (int, float)) and cnt > MAX_REPEAT_ITEMS:
                errors.append({
                    "gate": "security",
                    "code": "repeat_limit",
                    "path": rpath + ".repeat.count",
                    "message": "repeat.count %s exceeds limit %d" % (cnt, MAX_REPEAT_ITEMS),
                })
        _scan_value_for_security(row.get("args") or {}, rpath + ".args", errors)


def _gate1_security(template: dict) -> list[dict]:
    errors: list[dict] = []
    kind = template.get("kind")
    if kind not in VALID_KINDS:
        errors.append({
            "gate": "security",
            "code": "bad_kind",
            "path": "kind",
            "message": "kind must be one of %s" % (VALID_KINDS,),
        })
        return errors
    name = str(template.get("name") or "")
    if not _NAME_RE.fullmatch(name):
        errors.append({
            "gate": "security",
            "code": "bad_name",
            "path": "name",
            "message": "name %r must match ^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}$" % name,
        })
    domain = str(template.get("domain") or "general")
    if domain not in VALID_DOMAINS:
        errors.append({
            "gate": "security",
            "code": "bad_domain",
            "path": "domain",
            "message": "domain %r must be one of %s" % (domain, VALID_DOMAINS),
        })
    process = str(template.get("process") or "any")
    if process not in VALID_PROCESSES:
        errors.append({
            "gate": "security",
            "code": "bad_process",
            "path": "process",
            "message": "process %r must be one of %s" % (process, VALID_PROCESSES),
        })
    for idx, expr in enumerate(template.get("constraints") or []):
        _check_expr_ast(str(expr), f"constraints[{idx}]", errors)

    if kind == "part":
        sp = template.get("spec")
        model = (sp or {}).get("model") if isinstance(sp, Mapping) else None
        if not isinstance(model, Mapping) or model.get("kind") != "graph":
            errors.append({
                "gate": "security",
                "code": "bad_part_spec",
                "path": "spec.model.kind",
                "message": "part seed must contain a Spec v3 model with kind='graph'",
            })
        else:
            _scan_features_security(
                model.get("features") or [],
                "spec.model.features",
                errors,
                vars_map=model.get("vars"),
                macros_map=model.get("macros"),
            )
    elif kind == "assembly":
        sp = template.get("spec")
        model = (sp or {}).get("model") if isinstance(sp, Mapping) else None
        if not isinstance(model, Mapping) or model.get("kind") != "assembly":
            errors.append({
                "gate": "security",
                "code": "bad_assembly_spec",
                "path": "spec.model.kind",
                "message": "assembly seed must contain a Spec v3 model with kind='assembly'",
            })
        else:
            parts = model.get("parts") or []
            if not isinstance(parts, list) or not parts:
                errors.append({
                    "gate": "security",
                    "code": "empty_assembly",
                    "path": "spec.model.parts",
                    "message": "assembly seed must define at least one part",
                })
            elif len(parts) > MAX_ASSEMBLY_PARTS:
                errors.append({
                    "gate": "security",
                    "code": "too_many_parts",
                    "path": "spec.model.parts",
                    "message": "assembly part count %d exceeds limit %d" % (len(parts), MAX_ASSEMBLY_PARTS),
                })
            else:
                def _scan_asm_parts(plist, pbase):
                    for pi, prow in enumerate(plist):
                        if not isinstance(prow, Mapping):
                            continue
                        if isinstance(prow.get("graph"), Mapping):
                            gobj = prow["graph"]
                            _scan_features_security(
                                gobj.get("features") or [],
                                f"{pbase}[{pi}].graph.features",
                                errors,
                                vars_map=gobj.get("vars"),
                                macros_map=gobj.get("macros"),
                            )
                        elif isinstance(prow.get("subassembly"), Mapping):
                            _scan_asm_parts(
                                prow["subassembly"].get("parts") or [],
                                f"{pbase}[{pi}].subassembly.parts",
                            )
                        elif prow.get("recipe") or str(prow.get("kind") or "").lower() == "recipe":
                            errors.append({
                                "gate": "security",
                                "code": "non_declarative_recipe_ref",
                                "path": f"{pbase}[{pi}]",
                                "message": "assembly seeds must use pure declarative graph/subassembly parts, not external recipe ids",
                            })
                        elif isinstance(prow.get("features"), list):
                            _scan_features_security(
                                prow.get("features") or [],
                                f"{pbase}[{pi}].features",
                                errors,
                                vars_map=prow.get("vars"),
                                macros_map=prow.get("macros"),
                            )
                        _scan_value_for_security(prow, f"{pbase}[{pi}]", errors)
                _scan_asm_parts(parts, "spec.model.parts")
            _scan_value_for_security(model.get("mates") or [], "spec.model.mates", errors)
    elif kind == "macro":
        mdef = template.get("macro")
        if not isinstance(mdef, Mapping):
            errors.append({
                "gate": "security",
                "code": "bad_macro",
                "path": "macro",
                "message": "macro seed must provide a macro definition object",
            })
        else:
            arity = int(mdef.get("arity", 0))
            if arity not in (0, 1):
                errors.append({
                    "gate": "security",
                    "code": "bad_macro_arity",
                    "path": "macro.arity",
                    "message": "macro.arity must be 0 (generator) or 1 ($input modifier)",
                })
            _scan_features_security(
                mdef.get("features") or [],
                "macro.features",
                errors,
                vars_map=mdef.get("vars"),
                macros_map=mdef.get("macros"),
            )
    return errors


# --------------------------------------------------------------------------- #
# 4. Parameter schema validation, constraint evaluation & template instantiation
# --------------------------------------------------------------------------- #


def _normalize_param_spec(name: str, raw: Any) -> dict:
    if isinstance(raw, Mapping):
        default = raw.get("default")
        ptype = str(raw.get("type") or "").strip().lower()
        choices = raw.get("choices")
        if not ptype:
            if choices is not None:
                ptype = "enum"
            elif isinstance(default, bool):
                ptype = "bool"
            elif isinstance(default, int) and not isinstance(default, bool):
                ptype = "int"
            elif isinstance(default, str):
                ptype = "enum"
            else:
                ptype = "float"
        out: dict[str, Any] = {"type": ptype, "default": default}
        if "min" in raw and raw["min"] is not None:
            out["min"] = int(raw["min"]) if ptype == "int" else float(raw["min"])
        if "max" in raw and raw["max"] is not None:
            out["max"] = int(raw["max"]) if ptype == "int" else float(raw["max"])
        if choices is not None:
            out["choices"] = list(choices)
        if raw.get("unit"):
            out["unit"] = str(raw["unit"])
        if raw.get("doc"):
            out["doc"] = str(raw["doc"])
        if raw.get("step") is not None:
            out["step"] = float(raw["step"])
        return out
    # Scalar shorthand -> auto-inferred bounds for distill()
    if isinstance(raw, bool):
        return {"type": "bool", "default": raw}
    if isinstance(raw, int):
        lo = max(1, int(round(raw * 0.5))) if raw > 0 else raw - 2
        hi = max(lo + 1, int(round(raw * 1.5))) if raw > 0 else raw + 2
        return {"type": "int", "default": raw, "min": lo, "max": hi}
    if isinstance(raw, float):
        if raw > 0:
            return {"type": "float", "default": raw, "min": round(raw * 0.6, 6), "max": round(raw * 1.4, 6)}
        span = max(1.0, abs(raw) * 0.4)
        return {"type": "float", "default": raw, "min": round(raw - span, 6), "max": round(raw + span, 6)}
    return {"type": "enum", "default": str(raw), "choices": [str(raw)]}


def _nominal_params(template: Mapping) -> dict[str, Any]:
    out = {}
    for k, ps in (template.get("params") or {}).items():
        spec = _normalize_param_spec(k, ps)
        out[str(k)] = spec["default"]
    return out


def _validate_param_defs(template: Mapping) -> list[dict]:
    errors = []
    params = template.get("params") or {}
    if not isinstance(params, Mapping):
        return [{"gate": "params", "code": "bad_params", "path": "params", "message": "params must be an object"}]
    for k, raw in params.items():
        if not isinstance(raw, Mapping):
            errors.append({
                "gate": "params",
                "code": "missing_param_schema",
                "path": f"params.{k}",
                "message": "param %r must declare {type, default, min, max} (or choices/bool)" % k,
            })
            continue
        ps = _normalize_param_spec(k, raw)
        ptype = ps["type"]
        default = ps.get("default")
        if default is None:
            errors.append({
                "gate": "params",
                "code": "missing_default",
                "path": f"params.{k}.default",
                "message": "param %r is missing default value" % k,
            })
            continue
        if ptype in ("float", "int"):
            lo, hi = ps.get("min"), ps.get("max")
            if lo is None or hi is None:
                errors.append({
                    "gate": "params",
                    "code": "missing_bounds",
                    "path": f"params.{k}",
                    "message": "numeric param %r must declare min and max" % k,
                })
                continue
            if not (float(lo) < float(hi)):
                errors.append({
                    "gate": "params",
                    "code": "bad_bounds",
                    "path": f"params.{k}",
                    "message": "param %r requires min < max (got %s..%s)" % (k, lo, hi),
                })
            elif not (float(lo) - 1e-12 <= float(default) <= float(hi) + 1e-12):
                errors.append({
                    "gate": "params",
                    "code": "default_out_of_bounds",
                    "path": f"params.{k}.default",
                    "message": "default %s outside [%s, %s]" % (default, lo, hi),
                })
        elif ptype == "enum":
            choices = ps.get("choices") or []
            if len(choices) < 2:
                errors.append({
                    "gate": "params",
                    "code": "enum_too_few_choices",
                    "path": f"params.{k}.choices",
                    "message": "enum param %r needs at least 2 choices" % k,
                })
            elif default not in choices:
                errors.append({
                    "gate": "params",
                    "code": "default_not_in_choices",
                    "path": f"params.{k}.default",
                    "message": "default %r not in choices %r" % (default, choices),
                })
    return errors


def _coerce_params(template: Mapping, overrides: Mapping | None = None, *, preset: str | None = None) -> dict[str, Any]:
    params_schema = template.get("params") or {}
    vals = _nominal_params(template)
    if preset:
        presets = template.get("presets") or {}
        if preset not in presets:
            raise AttaError(
                "unknown_preset",
                "unknown preset %r (available: %s)" % (preset, ", ".join(sorted(presets)) or "(none)"),
                path="preset",
                fix="pick one of the declared presets or omit preset",
            )
        vals.update(presets[preset])
    if overrides:
        for k, v in overrides.items():
            if k not in params_schema:
                raise AttaError(
                    "unknown_param",
                    "unknown seed param %r (known: %s)" % (k, ", ".join(sorted(params_schema)) or "(none)"),
                    path=f"params.{k}",
                    fix="pass only parameters declared in template.params",
                )
            vals[k] = v
    # Type coerce & bounds check
    out: dict[str, Any] = {}
    for k, raw in params_schema.items():
        ps = _normalize_param_spec(k, raw)
        ptype = ps["type"]
        v = vals[k]
        if ptype == "bool":
            if isinstance(v, str):
                v = v.strip().lower() in ("1", "true", "yes", "on")
            else:
                v = bool(v)
        elif ptype == "int":
            v = int(round(float(v)))
            if "min" in ps and v < int(ps["min"]):
                v = int(ps["min"])
            if "max" in ps and v > int(ps["max"]):
                v = int(ps["max"])
        elif ptype == "float":
            v = float(v)
            if "min" in ps and v < float(ps["min"]):
                v = float(ps["min"])
            if "max" in ps and v > float(ps["max"]):
                v = float(ps["max"])
        elif ptype == "enum":
            choices = ps.get("choices") or []
            if choices and v not in choices:
                raise AttaError(
                    "bad_param",
                    "param %r value %r not in choices %r" % (k, v, choices),
                    path=f"params.{k}",
                    fix="choose one of %r" % (choices,),
                )
        out[k] = v
    return out


def _constraints_ok(template: Mapping, params: Mapping[str, Any]) -> tuple[bool, list[str]]:
    constraints = template.get("constraints") or []
    if not constraints:
        return True, []
    failed = []
    for expr in constraints:
        try:
            ok = bool(features._eval_expr(str(expr), dict(params), "constraints", allow_bool=True))
        except Exception:  # noqa: BLE001
            ok = False
        if not ok:
            failed.append(str(expr))
    return (len(failed) == 0), failed


def _subst_assembly_params(obj: Any, scope: Mapping[str, Any]) -> Any:
    """Resolve top-level ``$param`` / ``$expr`` bindings inside an assembly template."""
    if isinstance(obj, Mapping):
        if len(obj) == 1 and "$param" in obj:
            key = str(obj["$param"])
            if key in scope:
                return scope[key]
            return obj
        if len(obj) == 1 and "$expr" in obj:
            expr = str(obj["$expr"])
            try:
                return features._eval_expr(expr, dict(scope), "assembly.$expr", allow_bool=True)
            except AttaError:
                # Leave part-local $expr untouched if it depends on part vars/repeat
                return obj
        return {k: _subst_assembly_params(v, scope) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_subst_assembly_params(v, scope) for v in obj]
    return obj


def _instantiate_spec(template: Mapping, params: Mapping[str, Any]) -> dict:
    """Instantiate a concrete Spec v3 dict for a ``part`` or ``assembly`` template."""
    kind = str(template.get("kind") or "part")
    if kind == "part":
        sp = copy.deepcopy(template["spec"])
        sp.setdefault("schema", SCHEMA_SPEC)
        model = sp.setdefault("model", {})
        merged = dict(model.get("params") or {})
        merged.update(params)
        model["params"] = merged
        return sp
    if kind == "assembly":
        sp = copy.deepcopy(template["spec"])
        sp.setdefault("schema", SCHEMA_SPEC)
        model = sp.setdefault("model", {})
        def _inject_parts(plist):
            for prow in plist or []:
                if not isinstance(prow, dict):
                    continue
                if isinstance(prow.get("graph"), dict):
                    g = prow["graph"]
                    p_params = dict(g.get("params") or {})
                    for pk, pv in params.items():
                        if pk not in p_params:
                            p_params[pk] = pv
                    g["params"] = p_params
                elif isinstance(prow.get("subassembly"), dict):
                    _inject_parts(prow["subassembly"].get("parts"))
                elif isinstance(prow.get("features"), list):
                    p_params = dict(prow.get("params") or {})
                    for pk, pv in params.items():
                        if pk not in p_params:
                            p_params[pk] = pv
                    prow["params"] = p_params
        _inject_parts(model.get("parts"))
        sp["model"] = _subst_assembly_params(model, params)
        return sp
    raise AttaError(
        "bad_kind",
        "cannot build full Spec v3 directly for kind=%r (use macro harness or sprout)" % kind,
        path="kind",
        fix="use kind='part' or kind='assembly'",
    )


def _instantiate_macro_harness(template: Mapping, params: Mapping[str, Any]) -> tuple[dict, M.Mesh | None]:
    """Build a test Spec v3 (and optional host mesh) for a ``macro`` template."""
    mdef = copy.deepcopy(template["macro"])
    arity = int(mdef.get("arity", 0))
    mname = str(template.get("name") or "seed_macro")
    macro_entry = {
        "params": dict(mdef.get("params") or {}),
        "features": list(mdef.get("features") or []),
    }
    if mdef.get("vars"):
        macro_entry["vars"] = dict(mdef["vars"])
    if mdef.get("macros"):
        macro_entry["macros"] = dict(mdef["macros"])
    if mdef.get("output"):
        macro_entry["output"] = mdef["output"]
    if mdef.get("units"):
        macro_entry["units"] = mdef["units"]

    if arity == 0:
        sp = {
            "schema": SCHEMA_SPEC,
            "model": {
                "kind": "graph",
                "units": "mm",
                "macros": {mname: macro_entry},
                "features": [
                    {"id": "out", "op": "macro", "args": {"name": mname, "params": dict(params)}},
                ],
                "output": "out",
            },
        }
        return sp, None

    harness = mdef.get("harness") or {}
    hsize = harness.get("size") or [80.0, 60.0, 20.0]
    hcenter = harness.get("center") or [0.0, 0.0, float(hsize[2]) / 2.0]
    host_row = {"id": "host", "op": "box", "args": {"size": list(hsize), "center": list(hcenter)}}
    host_mesh = features.evaluate([host_row], units="mm")
    sp = {
        "schema": SCHEMA_SPEC,
        "model": {
            "kind": "graph",
            "units": "mm",
            "macros": {mname: macro_entry},
            "features": [
                host_row,
                {"id": "out", "op": "macro", "inputs": ["host"], "args": {"name": mname, "params": dict(params)}},
            ],
            "output": "out",
        },
    }
    return sp, host_mesh


def _build_case(template: Mapping, params: Mapping[str, Any]) -> dict:
    """Build one parameter combination and return mesh + optional assembly dict."""
    kind = str(template.get("kind") or "part")
    if kind == "part":
        sp = _instantiate_spec(template, params)
        model = sp["model"]
        mesh = features.evaluate(
            model["features"],
            params=model.get("params"),
            units=model.get("units", "mm"),
            output=model.get("output"),
            vars=model.get("vars"),
            macros=model.get("macros"),
        )
        return {"kind": kind, "mesh": mesh, "spec": sp}
    if kind == "macro":
        sp, host_mesh = _instantiate_macro_harness(template, params)
        model = sp["model"]
        mesh = features.evaluate(
            model["features"],
            params=model.get("params"),
            units=model.get("units", "mm"),
            output=model.get("output"),
            vars=model.get("vars"),
            macros=model.get("macros"),
        )
        return {"kind": kind, "mesh": mesh, "spec": sp, "host_mesh": host_mesh}
    if kind == "assembly":
        sp = _instantiate_spec(template, params)
        v = specmod.validate_spec(sp)
        if not v.get("ok"):
            msg = "; ".join(str(e.get("message") or e) for e in (v.get("errors") or []))
            raise AttaError("bad_assembly_spec", msg or "invalid assembly spec", path="spec")
        built = assemblymod.build(v["spec"])
        return {"kind": kind, "mesh": built["mesh"], "built": built, "spec": v["spec"]}
    raise AttaError("bad_kind", "unsupported kind %r" % kind, path="kind", fix="use part, assembly, or macro")


# --------------------------------------------------------------------------- #
# 5. Four-channel objective phenotype passport & 12-D shape vector
# --------------------------------------------------------------------------- #


def _fmt_num(x: float) -> str:
    if not math.isfinite(x):
        return "0"
    if abs(x) >= 10.0:
        return str(int(round(x)))
    r = round(x, 1)
    if abs(r - round(r)) < 1e-6:
        return str(int(round(r)))
    return "%.1f" % r


def _cavity_code(enclosure_kind: str | None) -> tuple[str, float]:
    ek = str(enclosure_kind or "solid_core").strip().lower()
    mapping = {
        "solid_core": ("0", 0.0),
        "open_cavity": ("1o", 0.35),
        "sealed_cavity": ("1s", 0.7),
        "through_passage": ("1t", 1.0),
    }
    return mapping.get(ek, ("0", 0.0))


def _sym_norm(sym_str: str | None, order: Any) -> tuple[str, float]:
    s = str(sym_str or "C1").strip()
    if s.startswith("C_inf") or s.startswith("Cinf") or s.lower() == "inf":
        return "Cinf", 1.0
    try:
        o = int(order) if order is not None else int(re.sub(r"[^0-9]", "", s) or "1")
    except ValueError:
        o = 1
    if o <= 0:
        return "Cinf", 1.0
    o = max(1, min(36, o))
    return f"C{o}", round(math.log1p(o) / math.log1p(36.0), 4)


def extract_phenotype(
    mesh: M.Mesh,
    *,
    kind: str = "part",
    n_params: int = 0,
    built_assembly: Mapping | None = None,
    macro_arity: int = 0,
) -> dict:
    """Measure a mesh/assembly via 4-channel perception and build its passport."""
    pack = perception.perceive(
        mesh,
        views=("front", "top", "right"),
        res=20,
        sections=(),
        channels="all",
        braille=False,
    )
    tr = pack["traits"]
    size = tr.get("size_mm") or [0.0, 0.0, 0.0]
    sx, sy, sz = float(size[0]), float(size[1]), float(size[2])
    genus = tr.get("genus")
    g_str = "?" if genus is None else str(int(genus))

    # X-Ray channel
    sx_views = (pack.get("sem_xray") or {}).get("views") or {}
    max_layers = 1
    hollow_ratio = 0.0
    xray_t_candidates: list[float] = []
    for vdata in sx_views.values():
        tel = vdata.get("telemetry") or {}
        max_layers = max(max_layers, int(tel.get("max_layers") or 1))
        hollow_ratio = max(hollow_ratio, float(tel.get("hollow_ratio") or 0.0))
        tmm = tel.get("thickness_mm") or {}
        for tk in ("p10", "min", "median"):
            tv = tmm.get(tk)
            if tv is not None and float(tv) > 0:
                xray_t_candidates.append(float(tv))
                break

    # Radar channel
    radar = pack.get("radar") or {}
    sonar = radar.get("internal_sonar") or {}
    ang = radar.get("angular_spectrum") or {}
    cav_str, cav_num = _cavity_code(sonar.get("enclosure_kind"))
    sym_str, sym_num = _sym_norm(ang.get("dominant_symmetry"), ang.get("dominant_order"))
    wall_sonar = (sonar.get("echo2_wall_mm") or {}).get("median")

    # Pheromone channel
    phero = pack.get("pheromone") or {}
    geod = phero.get("geodesic") or {}
    tort = float(geod.get("tortuosity") or 1.0)
    bns = (phero.get("skeleton") or {}).get("bottlenecks") or []
    bn_thick = float(bns[0]["approx_thickness_mm"]) if bns and bns[0].get("approx_thickness_mm") else None

    # Robust objective wall thickness estimate (mm)
    wall_candidates = []
    if wall_sonar is not None and float(wall_sonar) > 0:
        wall_candidates.append(float(wall_sonar))
    if bn_thick is not None and bn_thick > 0:
        wall_candidates.append(bn_thick)
    if xray_t_candidates:
        wall_candidates.append(min(xray_t_candidates))
    min_dim = min(d for d in (sx, sy, sz) if d > 0) if any(d > 0 for d in (sx, sy, sz)) else 0.0
    if wall_candidates:
        wall_mm = min(wall_candidates)
    else:
        wall_mm = min_dim
    wall_mm = round(max(0.0, float(wall_mm)), 2)

    s_str = f"S{_fmt_num(sx)}x{_fmt_num(sy)}x{_fmt_num(sz)}"

    if kind == "assembly" and built_assembly is not None:
        n_parts = len(built_assembly.get("part_meshes") or {})
        n_mates = len((built_assembly.get("assembly") or {}).get("mates") or [])
        codon = f"A{n_parts}M{n_mates}.{sym_str}.{s_str}.P{int(n_params)}"
    elif kind == "macro":
        codon = f"MAC{int(macro_arity)}.G{g_str}.{sym_str}.{s_str}.P{int(n_params)}"
    else:
        codon = (
            f"G{g_str}.{sym_str}.K{cav_str}.L{max_layers}."
            f"{s_str}.W{_fmt_num(wall_mm)}.T{round(tort, 1):.1f}.P{int(n_params)}"
        )

    # 12-D normalized phenotype vector for shape-by-shape nearest-neighbor search
    dims_sorted = sorted((sx, sy, sz), reverse=True)
    dmax = max(dims_sorted[0], 1e-6)
    aspect_mid = dims_sorted[1] / dmax
    aspect_min = dims_sorted[2] / dmax
    bbox_fill = float(tr.get("bbox_fill") or 0.0)
    sphericity = float(tr.get("sphericity") or 0.0)
    convexity = float(tr.get("convexity") or 0.0)
    g_norm = min(max(int(genus or 0), 0), 10) / 10.0
    t_norm = min(max(tort, 1.0), 10.0) / 10.0
    vec = [
        round(math.log1p(max(sx, 0.0)) / 6.0, 4),
        round(math.log1p(max(sy, 0.0)) / 6.0, 4),
        round(math.log1p(max(sz, 0.0)) / 6.0, 4),
        round(aspect_mid, 4),
        round(aspect_min, 4),
        round(min(max(bbox_fill, 0.0), 1.5), 4),
        round(min(max(sphericity, 0.0), 1.2), 4),
        round(min(max(convexity, 0.0), 1.2), 4),
        round(g_norm, 4),
        round(sym_num, 4),
        round(cav_num, 4),
        round(t_norm, 4),
    ]

    metrics: dict[str, Any] = {
        "genus": int(genus) if genus is not None else None,
        "symmetry": sym_str,
        "cavity": str(sonar.get("enclosure_kind") or "solid_core"),
        "cavity_code": cav_str,
        "max_layers": int(max_layers),
        "hollow_ratio": round(hollow_ratio, 4),
        "size_mm": [round(sx, 2), round(sy, 2), round(sz, 2)],
        "wall_min_mm": wall_mm,
        "tortuosity": round(tort, 3),
        "volume_mm3": round(float(tr.get("volume_mm3") or 0.0), 3),
        "area_mm2": round(float(tr.get("area_mm2") or 0.0), 3),
        "components": int(tr.get("components") or 1),
        "n_tris": int(tr.get("n_tris") or 0),
        "n_params": int(n_params),
        "bbox_fill": round(bbox_fill, 4),
        "sphericity": round(sphericity, 4),
        "convexity": round(convexity, 4),
    }
    if kind == "assembly" and built_assembly is not None:
        metrics["n_parts"] = len(built_assembly.get("part_meshes") or {})
        metrics["n_mates"] = len((built_assembly.get("assembly") or {}).get("mates") or [])
    if kind == "macro":
        metrics["macro_arity"] = int(macro_arity)

    return {
        "codon": codon,
        "vector": vec,
        "metrics": metrics,
    }


# --------------------------------------------------------------------------- #
# 6. Unified seed_gate (Single-tier ironclad 4-stage gate)
# --------------------------------------------------------------------------- #


def _sample_fuzz_cases(template: Mapping, nominal: dict[str, Any], n_lhs: int) -> list[tuple[str, dict[str, Any]]]:
    """Generate deterministic nominal + extreme + constrained LHS test cases."""
    cases: list[tuple[str, dict[str, Any]]] = [("nominal", dict(nominal))]
    params_schema = template.get("params") or {}
    if not params_schema:
        return cases

    # Declared presets
    for pname in sorted((template.get("presets") or {}).keys()):
        try:
            pc = _coerce_params(template, preset=pname)
            ok, _ = _constraints_ok(template, pc)
            if ok:
                cases.append((f"preset:{pname}", pc))
        except Exception:  # noqa: BLE001
            pass

    norm_specs = {k: _normalize_param_spec(k, v) for k, v in params_schema.items()}
    num_keys = [k for k, ps in norm_specs.items() if ps["type"] in ("float", "int")]

    # Extreme shrink & expand (pulled toward nominal if joint constraints reject corners)
    def _pull_valid(target: dict[str, Any]) -> dict[str, Any] | None:
        ok, _ = _constraints_ok(template, target)
        if ok:
            return target
        for alpha in (0.75, 0.5, 0.25):
            cand = dict(nominal)
            for k in num_keys:
                ps = norm_specs[k]
                v = float(nominal[k]) + alpha * (float(target[k]) - float(nominal[k]))
                cand[k] = int(round(v)) if ps["type"] == "int" else round(v, 6)
            ok, _ = _constraints_ok(template, cand)
            if ok:
                return cand
        return None

    if num_keys:
        lo_cand = dict(nominal)
        hi_cand = dict(nominal)
        for k in num_keys:
            lo_cand[k] = norm_specs[k]["min"]
            hi_cand[k] = norm_specs[k]["max"]
        lo_ok = _pull_valid(lo_cand)
        if lo_ok and lo_ok != nominal:
            cases.append(("extreme:min", lo_ok))
        hi_ok = _pull_valid(hi_cand)
        if hi_ok and hi_ok != nominal and hi_ok != lo_ok:
            cases.append(("extreme:max", hi_ok))

    # Deterministic Latin Hypercube over all variable params, with oversampling & maximin selection
    all_keys = list(norm_specs.keys())
    if n_lhs > 0 and all_keys:
        d = len(all_keys)
        pool_n = max(48, int(n_lhs) * 10)
        sampler = qmc.LatinHypercube(d=d, seed=2026131)
        unit = sampler.random(n=pool_n)
        valid_pool: list[tuple[np.ndarray, dict[str, Any]]] = []
        for row_u in unit:
            cand = {}
            for j, k in enumerate(all_keys):
                ps = norm_specs[k]
                u = float(row_u[j])
                pt = ps["type"]
                if pt == "float":
                    cand[k] = round(float(ps["min"]) + u * (float(ps["max"]) - float(ps["min"])), 6)
                elif pt == "int":
                    lo, hi = int(ps["min"]), int(ps["max"])
                    cand[k] = min(hi, lo + int(math.floor(u * (hi - lo + 1))))
                elif pt == "bool":
                    cand[k] = bool(u >= 0.5)
                elif pt == "enum":
                    ch = ps.get("choices") or [ps["default"]]
                    cand[k] = ch[min(len(ch) - 1, int(math.floor(u * len(ch))))]
                else:
                    cand[k] = ps["default"]
            ok, _ = _constraints_ok(template, cand)
            if ok:
                valid_pool.append((row_u, cand))

        # Maximin greedy selection for spatial coverage
        chosen: list[tuple[np.ndarray, dict[str, Any]]] = []
        if valid_pool:
            chosen.append(valid_pool[0])
            while len(chosen) < int(n_lhs) and len(chosen) < len(valid_pool):
                best_idx = -1
                best_dist = -1.0
                for idx, (u_vec, _) in enumerate(valid_pool):
                    if any(u_vec is c[0] for c in chosen):
                        continue
                    dmin = min(float(np.linalg.norm(u_vec - c[0])) for c in chosen)
                    if dmin > best_dist:
                        best_dist = dmin
                        best_idx = idx
                if best_idx < 0:
                    break
                chosen.append(valid_pool[best_idx])
            for ci, (_, cand) in enumerate(chosen):
                cases.append((f"lhs:{ci + 1}", cand))

    return cases


def _mesh_signature_quick(mesh: M.Mesh) -> tuple[float, tuple[float, float, float], int, int, str]:
    b = M.bbox(mesh)
    size = tuple(round(float(x) * 1000.0, 4) for x in b["size"])
    vol = round(float(mesh.volume()) * 1e9, 4)
    return (vol, size, len(mesh.verts), len(mesh.faces), mesh.hash()[:12])


def _sigs_differ(a, b) -> bool:
    vol_a, sz_a, nv_a, nf_a, ha = a
    vol_b, sz_b, nv_b, nf_b, hb = b
    if ha != hb:
        return True
    if abs(vol_a - vol_b) > max(1e-3, abs(vol_a) * 1e-5):
        return True
    if any(abs(x - y) > 1e-3 for x, y in zip(sz_a, sz_b)):
        return True
    return nv_a != nv_b or nf_a != nf_b


def _check_param_sensitivity(
    template: Mapping,
    nominal: dict[str, Any],
    nom_sig,
) -> tuple[list[str], list[str]]:
    """OAT sensitivity check to reject dead / hardcoded zombie parameters."""
    params_schema = template.get("params") or {}
    if not params_schema:
        return [], []
    norm_specs = {k: _normalize_param_spec(k, v) for k, v in params_schema.items()}
    bool_keys = [k for k, ps in norm_specs.items() if ps["type"] == "bool"]

    def _candidates_for(k: str, base: dict[str, Any]) -> list[Any]:
        ps = norm_specs[k]
        pt = ps["type"]
        cur = base[k]
        cands: list[Any] = []
        if pt == "bool":
            cands.append(not bool(cur))
        elif pt == "enum":
            for ch in ps.get("choices") or []:
                if ch != cur:
                    cands.append(ch)
        elif pt == "int":
            lo, hi = int(ps["min"]), int(ps["max"])
            for delta in (1, -1, max(2, (hi - lo) // 3), -max(2, (hi - lo) // 3)):
                nv = cur + delta
                if lo <= nv <= hi and nv != cur and nv not in cands:
                    cands.append(nv)
            for bound in (hi, lo):
                if bound != cur and bound not in cands:
                    cands.append(bound)
        elif pt == "float":
            lo, hi = float(ps["min"]), float(ps["max"])
            span = hi - lo
            for frac in (0.2, -0.2, 0.1, -0.1, 0.05, -0.05, 0.02, -0.02, 0.4, -0.4):
                nv = round(min(hi, max(lo, float(cur) + frac * span)), 6)
                if abs(nv - float(cur)) > 1e-6 and nv not in cands:
                    cands.append(nv)
            for bound in (hi, lo):
                if abs(bound - float(cur)) > 1e-6 and bound not in cands:
                    cands.append(bound)
        return cands

    sensitive: list[str] = []
    dead: list[str] = []

    def _test_param(k: str, base_p: dict[str, Any], base_sig) -> bool:
        for val in _candidates_for(k, base_p):
            trial = dict(base_p)
            trial[k] = val
            ok, _ = _constraints_ok(template, trial)
            if not ok:
                continue
            try:
                built = _build_case(template, trial)
                sig = _mesh_signature_quick(built["mesh"])
                if _sigs_differ(base_sig, sig):
                    return True
            except Exception:  # noqa: BLE001
                continue
        return False

    # First pass against nominal
    unresolved: list[str] = []
    for k in norm_specs:
        if _test_param(k, nominal, nom_sig):
            sensitive.append(k)
        else:
            unresolved.append(k)

    # Second pass for gated sub-params: if bool flags exist and are False in nominal,
    # enable them so conditional parameters inside `when` branches are tested fairly.
    if unresolved and bool_keys:
        alt_base = dict(nominal)
        changed = False
        for bk in bool_keys:
            if not alt_base.get(bk):
                alt_base[bk] = True
                changed = True
        if changed and _constraints_ok(template, alt_base)[0]:
            try:
                alt_sig = _mesh_signature_quick(_build_case(template, alt_base)["mesh"])
                still_dead = []
                for k in unresolved:
                    if _test_param(k, alt_base, alt_sig):
                        sensitive.append(k)
                    else:
                        still_dead.append(k)
                unresolved = still_dead
            except Exception:  # noqa: BLE001
                pass

    dead.extend(unresolved)
    return sensitive, dead


def _evaluate_genus_rules(template: Mapping, params: Mapping[str, Any]) -> int | None:
    rules = template.get("genus_rules") or []
    for rule in rules:
        if not isinstance(rule, Mapping):
            continue
        cond = rule.get("when")
        try:
            matched = True if cond is None else bool(
                features._eval_expr(str(cond), dict(params), "genus_rules", allow_bool=True)
            )
        except Exception:  # noqa: BLE001
            matched = False
        if matched and rule.get("genus") is not None:
            return int(rule["genus"])
    return None


def _has_dynamic_topology(template: Mapping) -> bool:
    if template.get("genus_rules"):
        return True
    for ps in (template.get("params") or {}).values():
        if isinstance(ps, Mapping) and str(ps.get("type") or "").lower() in ("bool", "enum", "int"):
            return True
    raw = json.dumps(template.get("spec") or template.get("macro") or {})
    if '"when"' in raw or '"repeat"' in raw:
        return True
    # Periodic implicit/TPMS lattices naturally vary genus with domain-to-cell ratio
    return any(tok in raw for tok in ('"gyroid"', '"sdf"', '"lattice_shell"'))


def seed_gate(
    template: Mapping,
    *,
    check_sensitivity: bool = True,
    n_lhs: int = 6,
    timeout_s: float = 45.0,
) -> dict:
    """Run the unified 4-stage quality gate on a candidate seed template.

    Returns ``{passed, hash, seed_uri, phenotype, quality_receipt, errors, warnings}``.
    """
    t0 = time.perf_counter()
    errors: list[dict] = []
    warnings: list[dict] = []
    checks: list[dict] = []

    try:
        body = _genotype_body(template)
    except AttaError as exc:
        return {
            "passed": False,
            "hash": None,
            "seed_uri": None,
            "phenotype": None,
            "quality_receipt": {"passed": False, "kernel_version": VERSION, "checks": []},
            "errors": [{"gate": "security", "code": exc.code, "path": exc.path, "message": exc.message}],
            "warnings": [],
            "ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    # --- Gate 1: Security & declarative purity ---
    g1_errs = _gate1_security(body)
    errors.extend(g1_errs)
    checks.append({"gate": "security", "ok": len(g1_errs) == 0, "errors": len(g1_errs)})
    if g1_errs:
        return {
            "passed": False,
            "hash": template_hash(body),
            "seed_uri": None,
            "phenotype": None,
            "quality_receipt": {"passed": False, "kernel_version": VERSION, "checks": checks},
            "errors": errors,
            "warnings": warnings,
            "ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    # --- Gate 2a: Parameter schema completeness ---
    g2_errs = _validate_param_defs(body)
    errors.extend(g2_errs)
    if g2_errs:
        checks.append({"gate": "params", "ok": False, "errors": len(g2_errs)})
        return {
            "passed": False,
            "hash": template_hash(body),
            "seed_uri": None,
            "phenotype": None,
            "quality_receipt": {"passed": False, "kernel_version": VERSION, "checks": checks},
            "errors": errors,
            "warnings": warnings,
            "ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    nominal = _coerce_params(body)
    nom_ok, nom_failed_c = _constraints_ok(body, nominal)
    if not nom_ok:
        errors.append({
            "gate": "params",
            "code": "nominal_violates_constraints",
            "path": "constraints",
            "message": "default params violate constraints: %s" % ", ".join(nom_failed_c),
        })
        checks.append({"gate": "params", "ok": False, "errors": 1})
        return {
            "passed": False,
            "hash": template_hash(body),
            "seed_uri": None,
            "phenotype": None,
            "quality_receipt": {"passed": False, "kernel_version": VERSION, "checks": checks},
            "errors": errors,
            "warnings": warnings,
            "ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    # --- Gate 3: Build nominal + extreme + LHS fuzz cases ---
    kind = body["kind"]
    fuzz_cases = _sample_fuzz_cases(body, nominal, n_lhs=n_lhs)
    nom_built = None
    nom_topo = None
    nom_sig = None
    cases_passed = 0
    cases_tested = 0
    dyn_topo = _has_dynamic_topology(body)

    for label, pdict in fuzz_cases:
        if (time.perf_counter() - t0) > timeout_s and cases_tested >= 1:
            warnings.append({
                "gate": "fuzz",
                "code": "fuzz_time_budget",
                "message": "stopped remaining fuzz cases after %.1fs budget (%d tested)" % (timeout_s, cases_tested),
            })
            break
        cases_tested += 1
        try:
            built = _build_case(body, pdict)
        except Exception as exc:  # noqa: BLE001
            errors.append({
                "gate": "fuzz",
                "code": "build_failed",
                "case": label,
                "params": pdict,
                "message": "%s: %s" % (type(exc).__name__, exc),
            })
            continue

        mesh: M.Mesh = built["mesh"]
        topo = M.topology(mesh)
        vol_mm3 = float(mesh.volume()) * 1e9
        n_tris = int(topo["n_tris"])
        case_errs: list[str] = []

        if not topo["closed"]:
            case_errs.append("mesh is not watertight/closed (boundary_edges=%d)" % int(topo.get("boundary_edges", 0)))
        if not math.isfinite(vol_mm3) or vol_mm3 <= 1e-3:
            case_errs.append("volume must be positive (got %.4f mm3)" % vol_mm3)
        if n_tris > MAX_TRIS:
            case_errs.append("triangle count %d exceeds limit %d" % (n_tris, MAX_TRIS))

        # 1-input macro must actually alter the host block
        if kind == "macro" and built.get("host_mesh") is not None:
            if not _sigs_differ(_mesh_signature_quick(built["host_mesh"]), _mesh_signature_quick(mesh)):
                case_errs.append("1-input macro produced no geometric change on harness host block")

        # Assembly per-part watertight + solved checks
        if kind == "assembly":
            ab = built["built"]
            asm_info = ab.get("assembly") or {}
            if ab.get("status") == "conflict" or float(asm_info.get("worst_residual_mm") or 0.0) > 0.2:
                case_errs.append("assembly constraints did not converge (status=%s, worst_residual=%.4fmm)"
                                 % (ab.get("status"), float(asm_info.get("worst_residual_mm") or 0.0)))
            for pid, pm in (ab.get("part_meshes") or {}).items():
                ptopo = M.topology(pm)
                if not ptopo["closed"]:
                    case_errs.append("assembly part %r is not watertight" % pid)

        if label == "nominal":
            nom_built = built
            nom_topo = topo
            nom_sig = _mesh_signature_quick(mesh)
            # Assembly nominal perception check: zero unexpected interference & zero floating parts
            if kind == "assembly":
                ap = asmp.perceive_assembly(built["built"], views=("front", "top"), width=36)
                floating = (ap.get("pheromone_graph") or {}).get("floating_parts") or []
                if floating:
                    case_errs.append("assembly has floating ungrounded part(s): %s" % ", ".join(floating))
                for diag in ap.get("diagnostics") or []:
                    if diag.get("severity") == "error":
                        case_errs.append("assembly interference: %s (%s)" % (diag.get("code"), diag.get("fix") or ""))
        else:
            # Topology stability relative to nominal
            if nom_topo is not None and kind != "assembly":
                exp_g = _evaluate_genus_rules(body, pdict)
                if exp_g is not None and topo["genus"] != exp_g:
                    case_errs.append("genus=%s does not match declared genus_rule=%d" % (topo["genus"], exp_g))
                elif not dyn_topo:
                    if int(topo["n_components"]) > int(nom_topo["n_components"]):
                        case_errs.append(
                            "unexpected fragmentation: components jumped %d -> %d"
                            % (nom_topo["n_components"], topo["n_components"])
                        )
                    if (
                        nom_topo["genus"] is not None
                        and topo["genus"] is not None
                        and int(topo["genus"]) != int(nom_topo["genus"])
                    ):
                        case_errs.append(
                            "unexpected genus drift %s -> %s (declare genus_rules if intentional)"
                            % (nom_topo["genus"], topo["genus"])
                        )

        if case_errs:
            errors.append({
                "gate": "fuzz",
                "code": "geometry_invalid",
                "case": label,
                "params": pdict,
                "message": "; ".join(case_errs),
            })
        else:
            cases_passed += 1

    checks.append({
        "gate": "fuzz",
        "ok": cases_tested > 0 and cases_passed == cases_tested,
        "cases_tested": cases_tested,
        "cases_passed": cases_passed,
    })

    # --- Gate 2b: Parameter sensitivity (OAT) ---
    sensitive_params: list[str] = []
    dead_params: list[str] = []
    if check_sensitivity and nom_built is not None and nom_sig is not None:
        sensitive_params, dead_params = _check_param_sensitivity(body, nominal, nom_sig)
        if dead_params:
            errors.append({
                "gate": "params",
                "code": "dead_parameters",
                "path": "params",
                "params": dead_params,
                "message": "zombie/unused parameter(s) had zero geometric effect: %s" % ", ".join(dead_params),
            })
    checks.append({
        "gate": "sensitivity",
        "ok": len(dead_params) == 0,
        "sensitive": sensitive_params,
        "dead": dead_params,
    })

    # --- Gate 4: Objective 4-channel phenotype passport & physical sanity ---
    phenotype = None
    if nom_built is not None:
        macro_arity = int((body.get("macro") or {}).get("arity", 0)) if kind == "macro" else 0
        phenotype = extract_phenotype(
            nom_built["mesh"],
            kind=kind,
            n_params=len(body.get("params") or {}),
            built_assembly=nom_built.get("built"),
            macro_arity=macro_arity,
        )
        wall_mm = float(phenotype["metrics"]["wall_min_mm"])
        if kind == "part" and not body.get("thin_feature") and wall_mm < MIN_WALL_MM:
            errors.append({
                "gate": "phenotype",
                "code": "paper_thin_wall",
                "path": "phenotype.wall_min_mm",
                "message": "measured min wall %.2f mm < %.2f mm floor (set thin_feature=true if intentional)"
                % (wall_mm, MIN_WALL_MM),
            })
        checks.append({
            "gate": "phenotype",
            "ok": not any(e.get("gate") == "phenotype" for e in errors),
            "codon": phenotype["codon"],
            "wall_min_mm": wall_mm,
        })
    else:
        checks.append({"gate": "phenotype", "ok": False, "message": "nominal build failed"})

    passed = len(errors) == 0 and phenotype is not None
    h = template_hash(body)
    seed_uri = encode_seed(body, phenotype["codon"]) if (passed and phenotype is not None) else None
    ms = round((time.perf_counter() - t0) * 1000.0, 1)

    receipt = {
        "passed": passed,
        "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "kernel_version": VERSION,
        "cases_tested": cases_tested,
        "cases_passed": cases_passed,
        "sensitive_params": sensitive_params,
        "dead_params": dead_params,
        "checks": checks,
        "ms": ms,
    }
    return {
        "passed": passed,
        "hash": h,
        "seed_uri": seed_uri,
        "template": body,
        "phenotype": phenotype,
        "quality_receipt": receipt,
        "errors": errors,
        "warnings": warnings,
        "ms": ms,
    }


# --------------------------------------------------------------------------- #
# 7. Core user/agent verbs: distill, sprout, eject, register_as_recipe
# --------------------------------------------------------------------------- #


def distill(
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
) -> dict:
    """Distill a Spec v3 graph/assembly or macro definition into a seed template."""
    if not isinstance(source, Mapping):
        raise AttaError("bad_seed", "source must be a dict", path="source", fix="pass a Spec v3 or macro dict")

    # Auto-detect kind
    det_kind = kind
    if det_kind is None:
        if "model" in source and isinstance(source["model"], Mapping):
            mk = str(source["model"].get("kind") or "graph").lower()
            det_kind = "assembly" if mk == "assembly" else "part"
        elif "features" in source and "arity" in source:
            det_kind = "macro"
        elif "features" in source:
            det_kind = "part"
        elif "parts" in source:
            det_kind = "assembly"
        else:
            det_kind = "part"
    det_kind = str(det_kind).strip().lower()

    # Build param schema
    inferred_params: dict[str, Any] = {}
    if params:
        for k, v in params.items():
            inferred_params[str(k)] = _normalize_param_spec(str(k), v)
    else:
        raw_p = {}
        if det_kind == "macro":
            raw_p = dict(source.get("params") or {})
        elif "model" in source and isinstance(source["model"], Mapping):
            raw_p = dict(source["model"].get("params") or {})
        elif "params" in source:
            raw_p = dict(source.get("params") or {})
        for k, v in raw_p.items():
            inferred_params[str(k)] = _normalize_param_spec(str(k), v)

    tpl: dict[str, Any] = {
        "schema": SEED_SCHEMA,
        "kind": det_kind,
        "name": str(name).strip(),
        "summary": str(summary or f"Parametric {det_kind}: {name}").strip(),
        "domain": str(domain or "general").strip().lower(),
        "process": str(process or "any").strip().lower(),
        "tags": list(tags or []),
        "parent": parent,
        "thin_feature": bool(thin_feature),
        "genus_rules": list(genus_rules or []),
        "params": inferred_params,
        "constraints": list(constraints or []),
        "presets": dict(presets or {}),
    }

    if det_kind == "macro":
        mdef = copy.deepcopy(dict(source))
        mdef.setdefault("arity", 0)
        # Keep default scalar params inside macro so standalone invocation works
        mdef["params"] = {k: ps["default"] for k, ps in inferred_params.items()}
        tpl["macro"] = mdef
    else:
        if "model" in source:
            sp = copy.deepcopy(dict(source))
        else:
            mk = "assembly" if det_kind == "assembly" else "graph"
            model_dict = copy.deepcopy(dict(source))
            model_dict["kind"] = mk
            sp = {"schema": SCHEMA_SPEC, "model": model_dict}
        sp["schema"] = SCHEMA_SPEC
        if det_kind == "part":
            sp["model"]["params"] = {k: ps["default"] for k, ps in inferred_params.items()}
        tpl["spec"] = sp

    return _genotype_body(tpl)


def _resolve_template_input(seed_or_template: str | Mapping, *, hub: Any = None) -> tuple[dict, dict, str]:
    """Return ``(template, uri_overrides, content_hash)`` from URI, hash, or dict."""
    if isinstance(seed_or_template, str):
        s = seed_or_template.strip()
        if s.startswith(SEED_PREFIX):
            dec = decode_seed(s, hub=hub)
            return dec["template"], dec["overrides"], dec["hash"]
        # Lookup by hash or name in hub
        if hub is None:
            from . import seed_hub as _hub
            hub = _hub
        obj = hub.get_object(s)
        if obj is None:
            raise AttaError(
                "seed_not_found",
                "seed %r not found in local seed hub" % s,
                path="seed",
                fix="run atta_seed(op='search') to find available seed hashes/names",
            )
        tpl = _genotype_body(obj["template"])
        return tpl, {}, template_hash(tpl)
    if isinstance(seed_or_template, Mapping):
        if seed_or_template.get("schema") == SEED_OBJECT_SCHEMA and "template" in seed_or_template:
            tpl = _genotype_body(seed_or_template["template"])
        else:
            tpl = _genotype_body(seed_or_template)
        return tpl, {}, template_hash(tpl)
    raise AttaError("bad_seed", "seed must be an AS1 URI, hash, name, or template dict", path="seed")


def sprout(
    seed_or_template: str | Mapping,
    params: Mapping | None = None,
    *,
    preset: str | None = None,
    hub: Any = None,
) -> dict:
    """Sprout a seed into a ready-to-build Spec v3 dict (or macro definition)."""
    tpl, uri_ov, h = _resolve_template_input(seed_or_template, hub=hub)
    merged_ov = dict(uri_ov)
    if params:
        merged_ov.update(params)
    resolved = _coerce_params(tpl, merged_ov, preset=preset)
    ok, failed = _constraints_ok(tpl, resolved)
    if not ok:
        raise AttaError(
            "seed_constraint_failed",
            "sprout params violate seed constraints: %s" % ", ".join(failed),
            path="params",
            fix="adjust params to satisfy: " + "; ".join(failed),
        )
    kind = tpl["kind"]
    if kind == "macro":
        mdef = copy.deepcopy(tpl["macro"])
        mdef["params"] = resolved
        return {
            "kind": "macro",
            "hash": h,
            "name": tpl["name"],
            "params": resolved,
            "macro": mdef,
        }
    sp = _instantiate_spec(tpl, resolved)
    return {
        "kind": kind,
        "hash": h,
        "name": tpl["name"],
        "params": resolved,
        "spec": sp,
    }


def eject(
    seed_or_template: str | Mapping,
    *,
    params: Mapping | None = None,
    preset: str | None = None,
    hub: Any = None,
) -> dict:
    """Break open a seed into editable, human/LLM-readable Spec v3 + lineage pointer."""
    res = sprout(seed_or_template, params=params, preset=preset, hub=hub)
    tpl, _, h = _resolve_template_input(seed_or_template, hub=hub)
    out = {
        "kind": tpl["kind"],
        "name": tpl["name"],
        "parent": h,
        "summary": tpl.get("summary") or "",
        "domain": tpl.get("domain") or "general",
        "process": tpl.get("process") or "any",
        "tags": list(tpl.get("tags") or []),
        "params_schema": copy.deepcopy(tpl.get("params") or {}),
        "constraints": list(tpl.get("constraints") or []),
        "presets": copy.deepcopy(tpl.get("presets") or {}),
        "params": res["params"],
    }
    if tpl["kind"] == "macro":
        out["macro"] = res["macro"]
    else:
        out["spec"] = res["spec"]
    return out


def register_as_recipe(
    seed_or_template: str | Mapping,
    *,
    recipe_id: str | None = None,
    hub: Any = None,
) -> recipesmod.Recipe:
    """Dynamically mount a ``part`` seed into Atta's blank-slate recipe registry."""
    tpl, _, _ = _resolve_template_input(seed_or_template, hub=hub)
    if tpl["kind"] != "part":
        raise AttaError(
            "bad_kind",
            "only kind='part' seeds can be registered as parametric recipes (got %r)" % tpl["kind"],
            path="kind",
            fix="use sprout() directly for assembly or macro seeds",
        )
    rid = str(recipe_id or tpl["name"])
    param_specs: dict[str, recipesmod.ParamSpec] = {}
    for k, raw in (tpl.get("params") or {}).items():
        ps = _normalize_param_spec(k, raw)
        pt = ps["type"]
        if pt == "float":
            param_specs[k] = recipesmod.ParamSpec(
                type="float", default=float(ps["default"]),
                min=float(ps["min"]), max=float(ps["max"]),
                unit=ps.get("unit") or "mm", description=ps.get("doc") or "",
            )
        elif pt == "int":
            param_specs[k] = recipesmod.ParamSpec(
                type="int", default=int(ps["default"]),
                min=int(ps["min"]), max=int(ps["max"]),
                unit=ps.get("unit") or "count", description=ps.get("doc") or "",
            )
        elif pt == "bool":
            param_specs[k] = recipesmod.ParamSpec(
                type="bool", default=bool(ps["default"]),
                description=ps.get("doc") or "",
            )
        elif pt == "enum":
            param_specs[k] = recipesmod.ParamSpec(
                type="enum", default=ps["default"],
                enum=tuple(ps.get("choices") or [ps["default"]]),
                description=ps.get("doc") or "",
            )

    def _build_fn(p: dict, quality: str = "draft") -> M.Mesh:
        res = sprout(tpl, p)
        model = res["spec"]["model"]
        return features.evaluate(
            model["features"],
            params=model.get("params"),
            units=model.get("units", "mm"),
            output=model.get("output"),
            vars=model.get("vars"),
            macros=model.get("macros"),
        )

    rec = recipesmod.Recipe(
        id=rid,
        name=tpl.get("name") or rid,
        description=tpl.get("summary") or rid,
        params=param_specs,
        presets=dict(tpl.get("presets") or {}),
        tags=tuple(tpl.get("tags") or ()),
        build=_build_fn,
    )
    recipesmod.register(rec)
    return rec
