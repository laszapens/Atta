# -*- coding: utf-8 -*-
"""Command line for Atta v1.3.6 ("gauss-core") — zero-Blender by default.

Examples::

    python3 -m atta doctor
    python3 -m atta model --spec-file part.json
    python3 -m atta inspect --verify --preview --preview-modes quad,zebra
    python3 -m atta deliver --formats glb,3mf,step
    python3 -m atta models stats
    python3 -m atta gc --keep-last 20 --dry-run
    python3 -m atta bundle --formats glb,stl,viewer_html
    python3 -m atta viewer --outdir review
    python3 -m atta module list
    python3 -m atta module enable assembly
    python3 -m atta --profile mechanical mcp
    python3 -m atta --json tool atta_model --args-file args.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from .errors import AttaError, fail, ok
from .version import CODENAME, VERSION


def _read_json_or_text(text: str | None):
    if text is None:
        return None
    try:
        return json.loads(text)
    except ValueError:
        return text


def _read_json_arg(text: str | None, path: str | None, what: str):
    if path:
        try:
            return json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
        except OSError as exc:
            raise AttaError("file_not_found", f"cannot read {what}: {exc}", path=path) from exc
        except ValueError as exc:
            raise AttaError("bad_json", f"{what} is not valid JSON: {exc}", path=path) from exc
    if text:
        try:
            return json.loads(text)
        except ValueError as exc:
            raise AttaError("bad_json", f"{what} is not valid JSON: {exc}") from exc
    return None


def _print(data, as_json: bool) -> None:
    if as_json:
        print(json.dumps(data, ensure_ascii=False, indent=2, default=str))
        return
    if isinstance(data, dict):
        for key in ("one_line", "status", "verdict", "model_id"):
            val = data.get(key)
            if isinstance(val, str) and val:
                print(val)
                break
        facts = data.get("facts")
        if isinstance(facts, dict) and facts.get("one_line"):
            print(facts["one_line"])
    print(json.dumps(data, ensure_ascii=False, indent=2, default=str))


def _add_common(p) -> None:
    p.add_argument("--home", default=None,
                   help="workspace (sets ATTA_HOME); default: $ATTA_HOME or cwd")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="atta",
        description=f"Atta {VERSION} ({CODENAME}) — modular zero-Blender parametric CAD & SDF kernel",
    )
    p.add_argument("--json", action="store_true", default=False,
                   help="emit the {ok,data,error} envelope")
    p.add_argument("--version", action="store_true", help="print version and exit")
    p.add_argument("--profile", default=None,
                   choices=["core", "mechanical", "sculpt", "studio", "full"],
                   help="activate module profile before executing")
    sub = p.add_subparsers(dest="verb")

    def cmd(name: str, help_text: str, **options):
        sp = sub.add_parser(name, help=help_text, **options)
        _add_common(sp)
        return sp

    sp = cmd("doctor", "zero-Blender kernel and environment self-check")
    sp.add_argument("--deep", action="store_true")

    sp = cmd("model", "build, patch, validate, preflight, or solve 2D sketch from Spec v3")
    sp.add_argument("--op", default="build",
                    choices=["build", "validate", "preflight", "sketch", "propose", "compile", "patch", "schema"])
    sp.add_argument("--spec", default=None)
    sp.add_argument("--spec-file", default=None)
    sp.add_argument("--recipe", help="recipe ID for a Spec v3 recipe model")
    sp.add_argument("--model-id", default=None)
    sp.add_argument("--patches", default=None)
    sp.add_argument("--patches-file", default=None)
    sp.add_argument("--params", default=None)
    sp.add_argument("--params-file", default=None)
    sp.add_argument("--name", default=None)
    sp.add_argument("--material", default=None)
    sp.add_argument("--finish", default=None)
    sp.add_argument("--quality", default=None, choices=["draft", "review", "deliver"])

    sp = cmd("inspect", "measure facts, verify, probe/diff, and render native_numpy previews",
             aliases=["describe"])
    sp.add_argument("--model-id", default=None)
    sp.add_argument("--no-verify", action="store_true")
    sp.add_argument("--level", default="standard", choices=["basic", "standard", "strict"])
    sp.add_argument("--constraints", default=None)
    sp.add_argument("--compare-to", default=None)
    sp.add_argument("--wall", action="store_true")
    sp.add_argument("--curvature", action="store_true")
    sp.add_argument("--probe", default=None)
    sp.add_argument("--preview", action="store_true")
    sp.add_argument("--preview-modes", default="quad")
    sp.add_argument("--views", default=None)
    sp.add_argument("--res", type=int, default=512)
    sp.add_argument("--outdir", default=None)

    sp = cmd("perceive", "show text silhouettes and sections through the perception module")
    sp.add_argument("--model-id")
    sp.add_argument("--res", type=int, default=24)
    sp.add_argument("--views", help="comma-separated views")
    sp.add_argument("--sections", help="comma-separated height fractions")

    sp = cmd("verify", "three-state geometry verification gate with receipt")
    sp.add_argument("--model-id", default=None)
    sp.add_argument("--level", default="standard", choices=["basic", "standard", "strict"])
    sp.add_argument("--constraints", default=None)
    sp.add_argument("--reference", default=None)

    sp = cmd("preview", "render zero-Blender native_numpy preview PNGs (or --studio via Blender)")
    sp.add_argument("--model-id", default=None)
    sp.add_argument("--modes", default="quad", help="comma list: quad,zebra,curvature,normal,depth,matcap")
    sp.add_argument("--views", default=None)
    sp.add_argument("--res", type=int, default=512)
    sp.add_argument("--outdir", default=None)
    sp.add_argument("--studio", action="store_true", help="use optional Blender studio plugin")

    for verb, description in (
        ("deliver", "verify and export CAD, mesh, viewer or bundle files"),
        ("bundle", "package exports with a spec, receipt, manifest and checksums"),
        ("viewer", "write an offline interactive 3D viewer.html"),
    ):
        sp = cmd(verb, description)
        sp.add_argument("--model-id")
        sp.add_argument("--outdir")
        sp.add_argument("--name")
        sp.add_argument("--material")
        sp.add_argument("--allow-degraded", action="store_true")
        if verb != "viewer":
            sp.add_argument("--formats", default="glb" if verb == "deliver" else "",
                            help="comma list of glb,3mf,stl,obj,step,dxf,svg_drawing,blend,viewer_html,bundle")
        if verb == "deliver":
            sp.add_argument("--studio-render", action="store_true")

    sp = cmd("models", "list workspace models, show stats or delete a model")
    sp.add_argument("action", nargs="?", choices=["list", "stats", "delete"])
    sp.add_argument("target", nargs="?", help="model ID for delete")
    sp.add_argument("--model-id")
    sp.add_argument("--limit", type=int, help="show the newest N models")
    group = sp.add_mutually_exclusive_group()
    group.add_argument("--stats", action="store_true", help="show disk usage")
    group.add_argument("--delete", metavar="MODEL_ID", help="remove a model and its local output")

    sp = cmd("gc", "collect old models and orphaned workspace output")
    sp.add_argument("--keep-last", type=int, default=20, help="protect the newest N models")
    sp.add_argument("--max-age-days", type=float, help="only collect older models beyond the protected set")
    sp.add_argument("--keep-orphan-out", action="store_true")
    sp.add_argument("--clear-mesh-cache", action="store_true", help="remove unreferenced cached meshes")
    sp.add_argument("--dry-run", action="store_true", help="report planned deletions without writing")

    sp = cmd("module", "manage progressive Lego modules and profiles")
    sp.add_argument("action", nargs="?", default="list",
                    choices=["list", "profile", "enable", "disable", "skill", "call", "doctor"])
    sp.add_argument("target", nargs="?", default=None, help="module or profile name")
    sp.add_argument("--module", dest="mod_name", default=None)
    sp.add_argument("--profile", dest="prof_name", default=None)
    sp.add_argument("--op", default=None)
    sp.add_argument("--args", default=None)
    sp.add_argument("--args-file", default=None)

    sp = cmd("tool", "call one agent tool by name (returns {ok,tool,data,error,ms})")
    sp.add_argument("name")
    sp.add_argument("--args", default=None)
    sp.add_argument("--args-file", default=None)

    sp = cmd("mcp", "run the MCP stdio server")
    sp.add_argument("--profile", dest="mcp_profile", default=None,
                    choices=["core", "mechanical", "sculpt", "studio", "full"])

    sp = cmd("http", "run the HTTP/JSON bridge (loopback by default)")
    sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--port", type=int, default=8765)
    sp.add_argument("--cors-origin", action="append", default=[], help="exact allowed origin, repeatable")
    auth = sp.add_mutually_exclusive_group()
    auth.add_argument("--auth-token", help="require a Bearer token (default ATTA_HTTP_TOKEN)")
    auth.add_argument("--generate-token", action="store_true", help="print a random token to stderr")
    sp.add_argument("--profile", dest="http_profile", default=None,
                    choices=["core", "mechanical", "sculpt", "studio", "full"])

    return p


def _models(args) -> dict:
    from . import state

    if args.action and (args.stats or args.delete is not None):
        raise AttaError("bad_arguments", "choose one models action")
    action = args.action or ("stats" if args.stats else "delete" if args.delete is not None else "list")
    ids = [v for v in (args.target, args.model_id, args.delete) if v is not None]
    if action == "delete":
        if len(ids) != 1 or not ids[0]:
            raise AttaError("bad_arguments", "delete requires one model ID", fix="atta models delete ID")
        result = state.delete_model(ids[0])
        if not result["deleted"]:
            raise AttaError("no_models", "model not found", path="model_id", fix="run atta models")
        return result
    if ids:
        raise AttaError("bad_arguments", "a model ID requires delete")
    if action == "stats":
        return state.workspace_stats()
    if args.limit is not None and args.limit < 1:
        raise AttaError("bad_arguments", "--limit must be positive")
    rows = state.model_summaries(limit=args.limit)
    return {"models": rows, "count": len(rows)}


def _dispatch(args, as_json: bool) -> int:
    if args.version and not args.verb:
        print(f"{VERSION} ({CODENAME})")
        return 0
    if not args.verb:
        build_parser().print_help()
        return 2
    if getattr(args, "home", None):
        os.environ["ATTA_HOME"] = str(Path(args.home).expanduser().resolve())

    init_profile = args.profile or os.environ.get("ATTA_PROFILE")
    if init_profile:
        from .core.registry import REGISTRY

        REGISTRY.apply_profile(init_profile, silent=True)

    if args.verb == "mcp":
        from .agent.mcp import serve

        return serve(profile=args.mcp_profile or init_profile or "core")

    if args.verb == "http":
        from .agent.http import main as http_main

        h_argv = ["--host", str(args.host), "--port", str(args.port)]
        chosen = args.http_profile or init_profile
        if chosen:
            h_argv += ["--profile", str(chosen)]
        for origin in args.cors_origin:
            h_argv.append("--cors-origin=" + origin)
        if args.auth_token is not None:
            h_argv.append("--auth-token=" + args.auth_token)
        if args.generate_token:
            h_argv.append("--generate-token")
        return http_main(h_argv)

    if args.verb == "tool":
        from .agent.tools import call_tool

        tool_args = _read_json_arg(args.args, args.args_file, "tool args") or {}
        result = call_tool(args.name, tool_args)
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return 0 if result.get("ok") else 1

    try:
        from .core import kernel

        if args.verb == "doctor":
            data = kernel.doctor(deep=args.deep)
        elif args.verb == "models":
            data = _models(args)
        elif args.verb == "gc":
            from . import state

            data = state.gc(keep_last=args.keep_last, max_age_days=args.max_age_days,
                            clear_orphan_out=not args.keep_orphan_out,
                            clear_mesh_cache=args.clear_mesh_cache, dry_run=args.dry_run)
        elif args.verb == "model":
            spec = _read_json_arg(args.spec, args.spec_file, "spec")
            if args.recipe:
                if spec is not None or args.model_id:
                    raise AttaError("bad_arguments", "choose one of --recipe, --spec or --model-id")
                spec = {"schema": "atta.spec/v3", "model": {"kind": "recipe", "id": args.recipe}}
            data = kernel.model(
                spec=spec,
                model_id=args.model_id,
                patches=_read_json_arg(args.patches, args.patches_file, "patches"),
                params=_read_json_arg(args.params, args.params_file, "params"),
                op=args.op,
                name=args.name,
                material=args.material,
                finish=_read_json_arg(args.finish, None, "finish"),
                quality=args.quality,
            )
        elif args.verb in ("inspect", "describe"):
            modes = [m.strip() for m in str(args.preview_modes).split(",") if m.strip()]
            views = [v.strip() for v in str(args.views).split(",") if v.strip()] if args.views else None
            data = kernel.inspect(
                model_id=args.model_id,
                verify=args.verb == "inspect" and not args.no_verify,
                level=args.level,
                constraints=_read_json_arg(args.constraints, None, "constraints"),
                compare_to=args.compare_to,
                wall=args.wall,
                curvature=args.curvature,
                probe=_read_json_or_text(args.probe),
                preview=args.preview,
                preview_modes=modes,
                views=views,
                res=args.res,
                outdir=args.outdir,
            )
        elif args.verb == "perceive":
            data = kernel.module(action="call", module="perception", op="perceive", args={
                "model_id": args.model_id, "views": args.views, "res": args.res,
                "sections": args.sections,
            })
            if not as_json:
                pack = data["perception"]
                print(pack["text"])
                for name, view in pack["views"].items():
                    print(f"[{name}]", *view["ascii"], sep="\n")
                for section in pack["sections"]:
                    print(f"[Z = {section['at_mm']} mm]", *section["ascii"], sep="\n")
                return 0
        elif args.verb == "verify":
            res = kernel.inspect(
                model_id=args.model_id,
                verify=True,
                level=args.level,
                constraints=_read_json_arg(args.constraints, None, "constraints"),
                reference=args.reference,
            )
            data = res.get("verify") or res
        elif args.verb == "preview":
            if args.studio:
                from .core.registry import REGISTRY

                views = [v.strip() for v in str(args.views).split(",") if v.strip()] if args.views else None
                data = REGISTRY.call("blender_studio", op="render", args={
                    "model_id": args.model_id,
                    "views": views,
                    "res": args.res,
                    "outdir": args.outdir,
                })
            else:
                modes = [m.strip() for m in str(args.modes).split(",") if m.strip()]
                views = [v.strip() for v in str(args.views).split(",") if v.strip()] if args.views else None
                data = kernel.inspect(
                    model_id=args.model_id,
                    verify=False,
                    preview=True,
                    preview_modes=modes,
                    views=views,
                    res=args.res,
                    outdir=args.outdir,
                )
        elif args.verb in ("deliver", "viewer", "bundle"):
            formats = [f.strip() for f in getattr(args, "formats", "").split(",") if f.strip()]
            if args.verb != "deliver":
                formats.append("viewer_html" if args.verb == "viewer" else "bundle")
            data = kernel.deliver(
                model_id=args.model_id,
                formats=formats,
                outdir=args.outdir,
                name=args.name,
                allow_degraded=args.allow_degraded,
                material=args.material,
                studio_render=getattr(args, "studio_render", False),
            )
            if args.verb != "deliver":
                target = next((f for f in data.get("files", []) if f["format"] == formats[-1]), None)
                if target:
                    data["path"] = target["path"]
                elif data.get("status") == "partial":
                    data["status"] = "failed"
        elif args.verb == "module":
            act = args.action
            mod_name = args.mod_name or (args.target if act in ("enable", "disable", "skill", "call") else None)
            prof_name = args.prof_name or (args.target if act == "profile" else None)
            call_args = _read_json_arg(args.args, args.args_file, "module args")
            data = kernel.module(
                action=act,
                module=mod_name,
                profile=prof_name,
                op=args.op,
                args=call_args,
            )
        else:  # pragma: no cover
            raise AttaError("bad_arguments", f"unknown verb {args.verb!r}", fix="run atta --help")
    except AttaError as exc:
        _print(fail(exc), True)
        return 1
    except Exception as exc:  # noqa: BLE001
        _print(fail({"code": type(exc).__name__, "message": str(exc),
                     "fix": "run atta --json doctor"}), True)
        return 1

    _print(ok(data) if as_json else data, as_json)
    if isinstance(data, dict) and data.get("status") in ("blocked", "failed"):
        return 1
    if isinstance(data, dict) and data.get("verdict") == "fail":
        return 1
    return 0


def main(argv=None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    as_json = "--json" in raw
    raw = [a for a in raw if a != "--json"]
    parser = build_parser()
    args = parser.parse_args(raw)
    return _dispatch(args, as_json)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
