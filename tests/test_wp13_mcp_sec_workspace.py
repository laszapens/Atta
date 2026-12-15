# -*- coding: utf-8 -*-
"""WP13 integration contracts for the local agent, workspace and delivery pipeline."""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta
import hashlib
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
from urllib.parse import quote, urlsplit
import zipfile

import pytest

from atta import state
from atta.agent import mcp, tools
from atta.core import kernel
from atta.errors import AttaError

ROOT = Path(__file__).resolve().parents[1]
SPEC = {
    "schema": "atta.spec/v3", "name": "Test plate",
    "model": {"kind": "graph", "features": [
        {"id": "plate", "op": "box", "args": {"size": [42, 28, 8], "center": [4, 1, 4]}},
    ]},
}


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("ATTA_HOME", str(tmp_path))
    return tmp_path


@pytest.fixture
def mid(home):
    return kernel.model(SPEC)["model_id"]


def _env():
    env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONIOENCODING": "utf-8", "ATTA_PROFILE": "core"}
    env.pop("ATTA_HTTP_TOKEN", None)
    env.pop("ATTA_HTTP_CORS_ORIGINS", None)
    return env


def _req(method, **params):
    return {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}


def _rpc(method, **params):
    return mcp.process_request(_req(method, **params))


def _read(uri):
    return _rpc("resources/read", uri=uri)["result"]["contents"][0]


def test_stdio_progress_and_pipelined_reads(home):
    calls = [
        ("atta_model", {"spec": SPEC}, 0),
        ("atta_inspect", {"verify": True}, "inspect"),
        ("atta_deliver", {"formats": ["glb", "bundle"]}, 2),
        ("atta_module", {"action": "enable", "module": "seeds"}, "load"),
        ("atta_seed", {"op": "stats"}, "lazy"),
    ]
    requests = [
        {**_req("tools/call", name=name, arguments=args, _meta={"progressToken": token}), "id": i}
        for i, (name, args, token) in enumerate(calls)
    ]
    requests += [
        {**_req("tools/call", name="atta_module", arguments={"action": "list"}), "id": 6},
        {**_req("resources/list"), "id": 7},
        {**_req("tools/list"), "id": 8},
    ]
    proc = subprocess.run(
        [sys.executable, "-m", "atta.agent.mcp"], cwd=ROOT, env=_env(), timeout=90,
        input="\n".join(map(json.dumps, requests)) + "\n", capture_output=True, encoding="utf-8",
    )
    assert proc.returncode == 0, proc.stderr
    messages = [json.loads(line) for line in proc.stdout.splitlines()]
    assert all(m["jsonrpc"] == "2.0" for m in messages)
    assert any(m.get("method") == "notifications/tools/list_changed" for m in messages)
    results = {m["id"]: m["result"] for m in messages if "id" in m}
    assert len(results) == len(requests)
    assert any(r["uri"].endswith("/manifest") for r in results[7]["resources"])
    assert "atta_seed" in {t["name"] for t in results[8]["tools"]}
    previous = -1
    for i, (name, _, token) in enumerate(calls):
        assert not results[i]["isError"], results[i]
        end = next(j for j, m in enumerate(messages) if m.get("id") == i)
        updates = [m for m in messages[previous+1:end] if m.get("method") == "notifications/progress"]
        assert len(updates) >= 3
        assert all("id" not in m and m["params"]["progressToken"] == token for m in updates)
        points = [m["params"]["progress"] for m in updates]
        assert points == sorted(set(points))
        assert points[-1] == updates[-1]["params"]["total"]
        assert all(m["params"]["message"] and m["params"]["total"] == points[-1] for m in updates)
        assert name in updates[-1]["params"]["message"]
        previous = end
    assert not any(m.get("method") == "notifications/progress" for m in messages[previous+1:])


def test_progress_is_scoped_to_stdio(home, capsys):
    req = _req("tools/call", name="atta_module", arguments={"action": "list"},
               _meta={"progressToken": "http"})
    assert not mcp.process_request(req)["result"]["isError"]
    assert tools.call_tool("atta_module", {"action": "list"})["ok"]
    assert capsys.readouterr().out == ""
    seen = []
    bad = _req("tools/call", name="atta_model", arguments={}, _meta={"progressToken": "bad"})
    assert mcp.process_request(bad, notify=seen.append)["result"]["isError"]
    assert seen[-1]["params"]["progress"] == seen[-1]["params"]["total"]
    n = len(seen)
    tools.call_tool("atta_module", {"action": "list"})
    assert len(seen) == n


def test_stdio_unicode_and_lazy_discovery(home):
    brief = "机架 · façade \U0001f310"
    request = _req("prompts/get", name="cad_hard_surface", arguments={"brief": brief})
    proc = subprocess.run(
        [sys.executable, "-m", "atta.agent.mcp"], cwd=ROOT, timeout=30,
        env={**_env(), "PYTHONIOENCODING": "ascii"},
        input=(json.dumps(request, ensure_ascii=False) + "\n").encode("utf-8"), capture_output=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert brief in json.loads(proc.stdout)["result"]["messages"][0]["content"]["text"]
    script = """
import sys
from atta.agent import http, mcp
for name in ("resources/list", "prompts/list", "tools/list", "resources/templates/list"):
    assert "result" in mcp.process_request({"jsonrpc": "2.0", "method": name, "id": 1})
for mod in ("numpy", "scipy", "trimesh", "atta.brep", "atta.blender", "atta.core.viewer"):
    assert mod not in sys.modules, mod
"""
    subprocess.run([sys.executable, "-"], input=script, cwd=ROOT, env=_env(),
                   check=True, timeout=30, encoding="utf-8")


def test_core_prompts_and_templates(home):
    schemas = tools.tool_schemas("core")
    assert len(schemas) == 4 and len(json.dumps(schemas)) < 4200
    assert _rpc("initialize")["result"]["capabilities"]["tools"]["listChanged"] is True
    templates = _rpc("resources/templates/list")["result"]["resourceTemplates"]
    assert {r["uriTemplate"] for r in templates} == {
        "atta://skills/{name}", "atta://models/{model_id}/spec", "atta://models/{model_id}/receipt",
        "atta://models/{model_id}/manifest", "atta://models/{model_id}/preview/{filename}",
    }
    prompts = _rpc("prompts/list")["result"]["prompts"]
    assert {p["name"] for p in prompts} == {"universal_asset", "scene_composition", "cad_hard_surface", "organic_sculpt", "se3_assembly", "dfm_review"}
    for prompt in prompts:
        assert all(a["type"] == "string" and "required" in a for a in prompt["arguments"])
        key = prompt["arguments"][0]["name"]
        messages = _rpc("prompts/get", name=prompt["name"], arguments={key: "plate-42"})["result"]["messages"]
        assert messages[0]["role"] == "user" and messages[0]["content"]["type"] == "text"
        text = messages[0]["content"]["text"]
        for term in ("plate-42", "Spec v3", "atta_inspect", "atta_module", "atta_deliver"):
            assert term in text
    assert _rpc("prompts/get", name="unknown")["error"]["code"] == -32602
    assert _rpc("prompts/get", name="dfm_review", arguments={"model_id": 1})["error"]["code"] == -32602


@pytest.mark.parametrize("custom", [False, True])
def test_live_workspace_resources(home, mid, custom):
    base = f"atta://models/{mid}/"
    assert json.loads(_read("atta://models")["text"])[0]["model_id"] == mid
    assert json.loads(_read(base + "spec")["text"]) == state.get(mid)["spec"]
    for name in ("receipt", "manifest", "preview/missing.png"):
        assert _rpc("resources/read", uri=base + name)["error"]["code"] == -32002
    assert not state.output_path(mid).exists()
    target = str(home / "exports") if custom else None
    inspected = kernel.inspect(mid, preview=True, res=128, outdir=target)
    image = Path(inspected["images"][0]["path"])
    delivered = kernel.deliver(mid, formats=["glb"], outdir=target)
    listed = _rpc("resources/list")["result"]["resources"]
    by_uri = {r["uri"]: r["mimeType"] for r in listed}
    for path in (ROOT / "atta" / "skills").glob("*.md"):
        uri = "atta://skills/" + path.stem
        assert by_uri[uri] == "text/markdown"
        assert _read(uri)["text"] == path.read_text(encoding="utf-8")
    for name in ("spec", "receipt", "manifest"):
        assert by_uri[base + name] == "application/json"
    assert json.loads(_read(base + "receipt")["text"])["verdict"] == inspected["verdict"]
    assert json.loads(_read(base + "manifest")["text"]) == delivered["manifest"]
    preview = base + "preview/" + quote(image.name)
    assert by_uri[preview] == "image/png"
    content = _read(preview)
    assert content["mimeType"] == "image/png" and "text" not in content
    assert base64.b64decode(content["blob"], validate=True) == image.read_bytes()
    state.delete_model(mid)
    assert _rpc("resources/read", uri=preview)["error"]["code"] == -32002
    assert json.loads(_read("atta://models")["text"]) == []
    assert image.exists() is custom


def test_resource_rejects_missing_and_nonlocal_paths(home, mid):
    base = f"atta://models/{mid}/"
    for uri in (
        "file:///anything", "atta://skills/../state", "atta://skills/%2e%2e%2fcore",
        "atta://skills/core/extra", "atta://skills/unknown", "atta://models/missing/spec",
        "atta://models/../spec", "atta://models/x%5cy/spec", base + "preview/../x.png",
        base + "preview/a%2Fb.png", base + "preview/%2e%2e%5Cz.png", base + "preview/x.json",
        base + "preview/a.png?other", base + "preview/C:%5Ctest.png", base + "preview/a%00.png",
        base + "preview/%252e%252e%252foutside.png", base + "spec#fragment", None, 7,
    ):
        result = _rpc("resources/read", uri=uri)
        assert result["error"]["code"] in (-32602, -32002), uri
    unrelated = home / "other_manifest.json"
    unrelated.write_text('{"private":true}', encoding="utf-8")
    state.touch(state.get(mid), artifacts={"deliver": str(unrelated)})
    assert _rpc("resources/read", uri=base + "manifest")["error"]["code"] == -32002


@contextmanager
def _bridge(*options, env=None, cli=False):
    entry = ["atta", "http"] if cli else ["atta.agent.http"]
    proc = subprocess.Popen(
        [sys.executable, "-m", *entry, "--port", "0", *options],
        cwd=ROOT, env={**_env(), **(env or {})}, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        encoding="utf-8",
    )
    try:
        url = proc.stdout.readline().strip()
        assert url.startswith("http://127.0.0.1:"), url
        token = None
        if "--generate-token" in options:
            token = proc.stderr.readline().strip().split()[-1]
            assert re.fullmatch(r"[\w-]{43}", token) and token not in url
        server = urlsplit(url)
        client = HTTPConnection(server.hostname, server.port, timeout=15)
        try:
            yield client, token
        finally:
            client.close()
    finally:
        proc.terminate()
        stdout, _ = proc.communicate(timeout=15)
        assert not stdout.strip(), "HTTP must not emit notifications or credentials on stdout"


def _http(client, expected, path="/health", *, headers=None, body=None, method=None):
    client.request(method or ("GET" if body is None else "POST"), path,
                   None if body is None else json.dumps(body), headers or {})
    response = client.getresponse()
    raw = response.read()
    assert response.status == expected, raw[:500]
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["Cache-Control"] == "no-store"
    assert response.headers.get("Access-Control-Allow-Origin") != "*"
    return (json.loads(raw) if raw else None), response.headers


def test_http_default_loopback_policy(home):
    with _bridge() as (client, _):
        for host in ("127.0.0.1", "localhost:8765", "[::1]", "[::1]:1234"):
            data, headers = _http(client, 200, headers={"Host": host})
            assert data["ok"] and "Access-Control-Allow-Origin" not in headers
        for host in ("evil.example.com", "localhost.example", "127.0.0.1:bad", "localhost:65536"):
            data, _ = _http(client, 403, headers={"Host": host})
            assert data["error"]["code"] == "forbidden_host"
        for method in ("OPTIONS", "GET", "POST"):
            data, headers = _http(client, 403, method=method, headers={"Origin": "https://evil.example"})
            assert data["error"]["code"] == "forbidden_origin"
            assert "Access-Control-Allow-Origin" not in headers
        assert len(_http(client, 200, "/tools")[0]) == 4
        assert _http(client, 200, "/call", body={"tool": "atta_module"})[0]["ok"]
        assert _http(client, 200, "/mcp", body=_req("ping"))[0]["result"] == {}


def test_http_duplicate_headers_are_not_accepted(home):
    with _bridge("--cors-origin", "https://allowed.example", "--auth-token", "test-only") as (client, _):
        for header, value, status in (
            ("Host", "localhost", 403),
            ("Origin", "https://allowed.example", 403),
            ("Authorization", "Bearer test-only", 401),
        ):
            client.putrequest("GET", "/tools", skip_host=True)
            client.putheader("Host", "localhost")
            client.putheader("Origin", "https://allowed.example")
            client.putheader("Authorization", "Bearer test-only")
            client.putheader(header, value)
            client.endheaders()
            response = client.getresponse()
            assert response.status == status and json.loads(response.read())["ok"] is False


@pytest.mark.parametrize("source", ["cli", "env", "generated"])
def test_http_cors_and_auth(home, source):
    origin = "https://allowed.example"
    second = "http://localhost:5500"
    token = "local-test-only"
    opts = ["--cors-origin", origin, "--cors-origin", second]
    env = {}
    if source == "env":
        opts = []
        env = {"ATTA_HTTP_CORS_ORIGINS": f"{origin}, {second}", "ATTA_HTTP_TOKEN": token}
    elif source == "cli":
        opts += ["--auth-token", token]
    else:
        opts.append("--generate-token")
    with _bridge(*opts, env=env, cli=source == "cli") as (client, generated):
        token = generated or token
        data, hdr = _http(client, 200)
        assert data["ok"] and token not in json.dumps(data) and token not in str(hdr)
        for allowed in (origin, second):
            _, hdr = _http(client, 200, headers={"Origin": allowed})
            assert hdr["Access-Control-Allow-Origin"] == allowed and hdr["Vary"] == "Origin"
        assert "Access-Control-Allow-Origin" not in _http(client, 200)[1]
        _, hdr = _http(client, 204, "/mcp", method="OPTIONS", headers={
            "Origin": origin, "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Authorization, Content-Type",
        })
        assert hdr["Access-Control-Allow-Origin"] == origin
        assert "Authorization" in hdr["Access-Control-Allow-Headers"]
        assert _http(client, 403, headers={"Origin": origin + ".invalid"})[0]["error"]["code"] == "forbidden_origin"
        rpc = _req("tools/call", name="atta_module", arguments={"action": "list"},
                   _meta={"progressToken": "no-stdio"})
        for path, body in (("/tools", None), ("/manifest?format=mcp", None),
                           ("/call", {"tool": "atta_module"}), ("/mcp", rpc)):
            for invalid in ({}, {"Authorization": "Bearer wrong"}):
                data, hdr = _http(client, 401, path, headers=invalid, body=body)
                assert hdr["WWW-Authenticate"] == "Bearer"
                assert data["error"]["code"] == "unauthorized" and token not in json.dumps(data)
            data, hdr = _http(client, 200, path, headers={
                "Origin": origin, "Authorization": "Bearer " + token,
            }, body=body)
            assert hdr["Access-Control-Allow-Origin"] == origin and token not in json.dumps(data)


def test_workspace_gc_dry_run_age_cache_and_delete(tmp_path):
    home = tmp_path / "workspace"
    assert not state.gc(home, dry_run=True)["deleted_models"]
    assert not home.exists()
    now = datetime.now()
    for mid, days in (("old", 100), ("recent", 2), ("latest", 1)):
        record = {"model_id": mid, "created": (now - timedelta(days=days)).isoformat()}
        if mid == "latest":
            record["cached_mesh_key"] = "live"
        state.put(record, home)
        (state.out_dir(mid, home, "deliver") / "model.stl").write_bytes(b"solid")
    (state.out_dir("orphan", home) / "old.png").write_bytes(b"png")
    cache = state.atta_dir(home) / "cache"
    for key in ("live", "stale"):
        (cache / f"{key}.npz").write_bytes(b"mesh")
    before = state.workspace_stats(home)
    assert (before["models"], before["out_dirs"], before["cache_files"]) == (3, 4, 2)
    assert before["total_bytes"] == sum(p.stat().st_size for p in home.rglob("*") if p.is_file())
    options = dict(keep_last=1, max_age_days=14, clear_mesh_cache=True)
    plan = state.gc(home, dry_run=True, **options)
    assert plan["deleted_models"] == ["old"]
    assert set(plan["deleted_dirs"]) == {"old", "orphan"}
    assert plan["deleted_cache_files"] == ["stale.npz"]
    assert state.workspace_stats(home) == before
    applied = state.gc(home, **options)
    assert applied == {**plan, "dry_run": False}
    after = state.workspace_stats(home)
    assert applied["reclaimed_bytes"] == before["total_bytes"] - after["total_bytes"] > 0
    assert (cache / "live.npz").exists()
    assert state.get("old", home) is None and not state.output_path("old", home).exists()
    assert state.delete_model("recent", home)["deleted"]
    assert state.get("recent", home) is None and not state.output_path("recent", home).exists()
    assert not state.delete_model("unknown", home)["deleted"]
    assert state.get("latest", home)
    assert state.gc(home, keep_last=0)["deleted_models"] == ["latest"]


def test_gc_protects_recent_ties_and_assembly_dependencies(home):
    for mid in ("part", "unrelated", "assembly"):
        state.put({"model_id": mid, "created": "2024-01-02T00:00:00",
                   "spec": {"model": {"parts": [{"model_id": "part"}]}} if mid == "assembly" else {}})
    orphan = state.out_dir("untracked")
    assert state.last()["model_id"] == "assembly"
    assert state.gc(keep_last=1, clear_orphan_out=False)["deleted_models"] == ["unrelated"]
    assert state.get("part") and orphan.exists()
    for args in ({"keep_last": -1}, {"max_age_days": -1}, {"max_age_days": float("nan")}):
        with pytest.raises(ValueError):
            state.gc(**args)


def test_failed_output_cleanup_preserves_registry(home, monkeypatch):
    state.put({"model_id": "busy"})
    folder = state.out_dir("busy")

    def locked(path):
        raise PermissionError("in use")

    with monkeypatch.context() as patch:
        patch.setattr(state.shutil, "rmtree", locked)
        with pytest.raises(PermissionError):
            state.delete_model("busy")
    assert state.get("busy") and folder.is_dir()
    assert state.delete_model("busy")["deleted"]


def test_parallel_deletes_keep_other_models(home):
    ids = [f"part_{n}" for n in range(12)]
    for model_id in ids:
        state.put({"model_id": model_id})
        state.out_dir(model_id)
    with ThreadPoolExecutor(max_workers=4) as executor:
        assert all(row["deleted"] for row in executor.map(state.delete_model, ids[::2]))
    assert set(state.load()["models"]) == set(ids[1::2])
    assert state.workspace_stats()["out_dirs"] == 6


def test_cleanup_rejects_unsafe_paths_and_corrupted_registry(home):
    sentinel = home / "keep"
    sentinel.write_bytes(b"keep")
    for mid in ("", ".", "..", "x/y", "a\\b", "../keep", str(sentinel), "C:other"):
        with pytest.raises(ValueError):
            state.delete_model(mid)
    assert sentinel.read_bytes() == b"keep"
    output = state.out_dir("registered")
    state.models_path().write_text("{", encoding="utf-8")
    with pytest.raises(ValueError):
        state.gc(keep_last=0)
    assert output.is_dir()


def test_symlinked_artifacts_are_not_followed(home, mid):
    folder = state.out_dir(mid, sub="preview")
    target = home / "unrelated.png"
    target.write_bytes(b"\x89PNG\r\n\x1a\nprivate")
    try:
        (folder / "linked.png").symlink_to(target)
    except OSError:
        pytest.skip("symlink creation unavailable on this platform")
    uri = f"atta://models/{mid}/preview/linked.png"
    assert _rpc("resources/read", uri=uri)["error"]["code"] in (-32002, -32602)
    state.delete_model(mid)
    assert target.exists()


@pytest.mark.parametrize("formats,expected", [
    (["glb", "bundle", "viewer_html"], {"Test plate.glb", "viewer.html"}),
    (["bundle"], {"Test plate.glb", "Test plate.stl"}),
    (["bundle", "obj", "3mf", "obj"], {"Test plate.obj", "Test plate.3mf"}),
])
def test_verified_bundle_contents_and_viewer(home, mid, formats, expected):
    out = home / "release"
    out.mkdir()
    (out / "stale.stl").write_bytes(b"stale")
    result = tools.call_tool("atta_deliver", {"model_id": mid, "formats": formats, "outdir": str(out)})
    assert result["ok"], result["error"]
    data = result["data"]
    assert data["status"] == "ok", data["errors"]
    files = {item["format"]: Path(item["path"]) for item in data["files"]}
    assert files["bundle"].name == "Test plate.atta-bundle.zip"
    for item in data["files"]:
        blob = Path(item["path"]).read_bytes()
        assert len(blob) == item["bytes"]
        assert hashlib.sha256(blob).hexdigest() == item["sha256"]
    with zipfile.ZipFile(files["bundle"]) as archive:
        docs = {"spec.json", "manifest.json", "verify_receipt.json"}
        assert archive.testzip() is None
        assert len(archive.namelist()) == len(set(archive.namelist()))
        assert set(archive.namelist()) == expected | docs | {"CHECKSUMS.sha256"}
        sums = {}
        for line in archive.read("CHECKSUMS.sha256").decode("utf-8").splitlines():
            digest, name = line.split("  ", 1)
            assert name not in sums
            sums[name] = digest
        assert set(sums) == set(archive.namelist()) - {"CHECKSUMS.sha256"}
        for name, digest in sums.items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == digest
        assert json.loads(archive.read("spec.json")) == state.get(mid)["spec"]
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["model_id"] == mid
        assert {row["path"] for row in manifest["files"]} == expected
        receipt = json.loads(archive.read(manifest["verify"]["receipt"]))
        assert receipt["verdict"] == "pass" and receipt["model_id"] == mid
        for name in expected:
            assert archive.read(name) == (out / name).read_bytes()
    if "viewer_html" in formats:
        html = files["viewer_html"].read_text(encoding="utf-8")
        assert not re.search(r"<script[^>]+\bsrc\s*=|<link[^>]+\bhref\s*=|https?://", html, re.I)
        for word in ("webgl2", '"2d"', "Shaded", "Wireframe", "Normal", "MatCap",
                     "Clipping plane", 'type="range"', "onpointermove", "wheel", "mm"):
            assert word in html
        payload = json.loads(re.search(r'<script id="atta-model"[^>]*>(.*?)</script>', html, re.S)[1])
        assert payload["model"]["model_id"] == mid and payload["verify"]["verdict"] == "pass"
        assert payload["bbox_mm"]["size"] == pytest.approx([42, 28, 8])
        positions = list(struct.iter_unpack("<fff", base64.b64decode(payload["positions"])))
        faces = list(struct.iter_unpack("<III", base64.b64decode(payload["indices"])))
        assert len(faces) == 12 and max(max(f) for f in faces) < len(positions)
        for i in range(3):
            assert min(p[i] for p in positions) + payload["bbox_mm"]["center"][i] == pytest.approx(
                payload["bbox_mm"]["min"][i])


def test_direct_bundle_generates_mesh_receipt(home, mid):
    from atta.core.export import export_deliverables

    record, mesh, _ = kernel.load_model(mid)
    result = export_deliverables(mesh, ["bundle"], home, spec=record["spec"])
    assert result["ok"], result["errors"]
    assert set(result["files"]) == {"glb", "stl", "bundle"}
    with zipfile.ZipFile(result["files"]["bundle"]["path"]) as archive:
        receipt = json.loads(archive.read("verify_receipt.json"))
        assert receipt["verdict"] == "pass" and receipt["mesh_hash"] == record["mesh_hash"]
        assert json.loads(archive.read("manifest.json"))["verify"]["verdict"] == receipt["verdict"]


def test_viewer_metadata_is_inert_and_bundle_does_not_replace_on_error(home, mid):
    from atta.core.export import export_bundle

    label = '</script><b>markup & quotes " in a name</b>'
    result = kernel.deliver(mid, formats=["viewer_html"], name=label)
    path = Path(result["files"][0]["path"])
    html = path.read_text(encoding="utf-8")
    assert "<b>markup" not in html
    payload = json.loads(re.search(r'<script id="atta-model"[^>]*>(.*?)</script>', html, re.S)[1])
    assert payload["model"]["name"] == label
    bundle = path.parent / "previous.atta-bundle.zip"
    bundle.write_bytes(b"previous delivery")
    path.write_bytes(b"changed after delivery")
    with pytest.raises(AttaError, match="bundle_file_changed"):
        export_bundle(bundle, spec=SPEC, verify_receipt=result["verify"], manifest=result["manifest"])
    assert bundle.read_bytes() == b"previous delivery"


@pytest.mark.parametrize("verdict,allow", [("fail", True), ("degraded", False)])
def test_bundle_and_viewer_respect_verify_gate(home, mid, verdict, allow, monkeypatch):
    monkeypatch.setattr(kernel, "_run_verify", lambda *args, **kwargs: {"verdict": verdict})
    target = home / "blocked"
    result = kernel.deliver(mid, formats=["bundle", "viewer_html"], allow_degraded=allow, outdir=str(target))
    assert result["status"] == "blocked"
    assert not target.exists()


def _cli(*args, code=0):
    proc = subprocess.run([sys.executable, "-m", "atta", *args], cwd=ROOT, env=_env(),
                          timeout=60, encoding="utf-8", capture_output=True)
    assert proc.returncode == code, proc.stderr or proc.stdout[:500]
    response = json.loads(proc.stdout)
    assert response["ok"] == (code == 0)
    return response["data" if code == 0 else "error"]


def test_cli_workspace_and_delivery_json(home, mid):
    assert _cli("--json", "models")["models"][0]["model_id"] == mid
    assert _cli("models", "stats", "--json")["models"] == 1
    assert _cli("models", "--stats", "--json")["models"] == 1
    plan = _cli("gc", "--keep-last", "0", "--dry-run", "--json")
    assert plan["dry_run"] and plan["deleted_models"] == [mid] and state.get(mid)
    assert _cli("--json", "gc", "--keep-last", "-2", code=1)["code"]
    output = home / "out"
    viewer = _cli("--json", "viewer", "--model-id", mid, "--outdir", str(output))
    assert Path(viewer["path"]) == output / "viewer.html" and Path(viewer["path"]).is_file()
    bundle = _cli("--json", "bundle", "--formats", "stl", "--model-id", mid, "--name", "part")
    with zipfile.ZipFile(bundle["path"]) as archive:
        assert "part.stl" in archive.namelist() and "part.glb" not in archive.namelist()
    assert _cli("models", "delete", mid, "--json")["deleted"]
    assert state.get(mid) is None and Path(viewer["path"]).is_file()
    assert _cli("--json", "models", "delete", mid, code=1)["code"] == "no_models"
