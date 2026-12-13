# -*- coding: utf-8 -*-
"""HTTP/JSON bridge for Atta's core tools and modules. Binds to loopback by default.

    python3 -m atta.agent.http --port 8765 [--profile core]

    GET  /health
    GET  /tools[?profile=...]
    GET  /manifest?format=openai|anthropic|mcp|generic[&profile=...]
    POST /call   {"tool": "...", "args": {...}}
                 {"name": "...", "arguments": {...}}
    POST /mcp    one JSON-RPC 2.0 request
"""

from __future__ import annotations

import argparse
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import re
import secrets
import socket
import sys
from urllib.parse import parse_qs, urlsplit

from atta.core.registry import PROFILES, REGISTRY
from atta.version import CODENAME, VERSION

from .manifest import build_manifest
from .mcp import process_request
from .tools import call_tool, tool_schemas

MAX_BODY = 32 * 1024 * 1024
LOOPBACK_HOST = "127.0.0.1"
LOOPBACK_HOSTS = frozenset({LOOPBACK_HOST, "localhost", "[::1]"})
_AUTHORITY = re.compile(r"([a-zA-Z0-9.-]+|\[[0-9a-fA-F:]+\])(?::([0-9]{1,5}))?")


def _valid_host(authority: str, allowed) -> bool:
    match = _AUTHORITY.fullmatch(authority)
    if not match or match[1].lower() not in allowed:
        return False
    return match[2] is None or 1 <= int(match[2]) <= 65535


def _cors_origins(extra=()) -> frozenset[str]:
    configured = re.split(r"[,\s]+", os.environ.get("ATTA_HTTP_CORS_ORIGINS", ""))
    return frozenset(o for o in [*configured, *extra] if o and "*" not in o)


def _error(code: str, message: str, *, path: str | None = None,
           fix: str | None = None) -> dict:
    return {"code": code, "message": message, "path": path, "fix": fix}


class Handler(BaseHTTPRequestHandler):
    server_version = "atta-agent/" + VERSION
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # noqa: A003
        print("[atta.http] " + (fmt % args), file=sys.stderr, flush=True)

    def end_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        if getattr(self, "_cors_origin", None):
            self.send_header("Access-Control-Allow-Origin", self._cors_origin)
            self.send_header("Vary", "Origin")
        super().end_headers()

    def _reject(self, status: int, code: str, message: str) -> bool:
        # An unread POST body must never become another request on this socket.
        self.close_connection = True
        self._send(status, {"ok": False, "error": _error(code, message)})
        return False

    def handle_expect_100(self):
        # Defer the invitation to send a body until all headers have passed.
        self._expect_continue = True
        return True

    def parse_request(self):
        self._cors_origin = None
        self._expect_continue = False
        if not super().parse_request():
            return False
        hosts = self.headers.get_all("Host", [])
        allowed = getattr(self.server, "allowed_hosts", LOOPBACK_HOSTS)
        if len(hosts) != 1 or not _valid_host(hosts[0], allowed):
            return self._reject(403, "forbidden_host", "Host is not allowed")

        origins = self.headers.get_all("Origin", [])
        if origins:
            allowed = getattr(self.server, "cors_origins", None)
            if allowed is None:
                allowed = _cors_origins()
            if len(origins) != 1 or origins[0] not in allowed:
                return self._reject(403, "forbidden_origin", "Origin is not allowed")
            self._cors_origin = origins[0]

        if not self.path.startswith("/"):
            return self._reject(400, "bad_request", "expected a local request path")
        self.url = urlsplit(self.path)
        token = getattr(self.server, "auth_token", os.environ.get("ATTA_HTTP_TOKEN"))
        # Browser preflight has no credentials. The subsequent request is checked.
        if token and self.command != "OPTIONS" and self.url.path != "/health":
            headers = self.headers.get_all("Authorization", [])
            scheme, _, supplied = headers[0].partition(" ") if len(headers) == 1 else ("", "", "")
            if scheme.lower() != "bearer" or not hmac.compare_digest(
                supplied.encode("utf-8"), token.encode("utf-8")
            ):
                return self._reject(401, "unauthorized", "A valid Bearer token is required")
        lengths = self.headers.get_all("Content-Length", [])
        if "Transfer-Encoding" in self.headers or len(lengths) > 1:
            return self._reject(400, "bad_request", "expected a single Content-Length")
        length = lengths[0] if lengths else "0"
        if not re.fullmatch(r"[0-9]{1,10}", length):
            return self._reject(400, "bad_request", "bad Content-Length")
        self.body_size = int(length)
        if self.body_size > MAX_BODY:
            return self._reject(413, "bad_request", "body too large")
        if self.command != "POST" and self.body_size:
            return self._reject(400, "bad_request", "unexpected request body")
        if self._expect_continue:
            return super().handle_expect_100()
        return True

    def _send(self, status: int, payload, *, content_type: str =
              "application/json; charset=utf-8") -> None:
        body = b"" if payload is None else json.dumps(
            payload, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(int(status))
        if status == 401:
            self.send_header("WWW-Authenticate", "Bearer")
        if self.close_connection:
            self.send_header("Connection", "close")
        if body:
            self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body:
            self.wfile.write(body)

    def _read_json(self):
        if not self.body_size:
            raise ValueError("empty body")
        data = self.rfile.read(self.body_size)
        return json.loads(data.decode("utf-8"))

    def do_OPTIONS(self):  # noqa: N802
        self.send_response(204)
        self.send_header("Allow", "GET, POST, OPTIONS")
        if self._cors_origin:
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):  # noqa: N802
        url = self.url
        qs = parse_qs(url.query)
        profile_q = (qs.get("profile") or [None])[0]

        if url.path == "/health":
            self._send(200, {
                "ok": True,
                "name": "atta",
                "version": VERSION,
                "codename": CODENAME,
                "profile": REGISTRY.active_profile(),
                "enabled_modules": REGISTRY.enabled_modules(),
                "tools": len(tool_schemas()),
            })
            return

        if url.path == "/tools":
            try:
                self._send(200, tool_schemas(profile=profile_q))
            except Exception as exc:  # noqa: BLE001
                self._send(400, {"ok": False, "error": _error("bad_profile", str(exc), path="profile")})
            return

        if url.path == "/manifest":
            fmt = (qs.get("format") or ["generic"])[0]
            try:
                self._send(200, build_manifest(fmt, profile=profile_q))
            except Exception as exc:  # noqa: BLE001
                self._send(400, {
                    "ok": False,
                    "error": _error("bad_format", str(exc), path="format",
                                    fix="openai|anthropic|mcp|generic"),
                })
            return

        self._send(404, {
            "ok": False,
            "error": _error("not_found", f"not found: {url.path}", path="path",
                            fix="GET /health /tools /manifest"),
        })

    def do_POST(self):  # noqa: N802
        url = self.url
        try:
            body = self._read_json()
        except Exception as exc:  # noqa: BLE001
            self.close_connection = True
            self._send(400, {
                "ok": False,
                "error": _error("bad_request", f"bad JSON body: {exc}", path="body",
                                fix="send {tool,args} or {name,arguments}"),
            })
            return
        if not isinstance(body, dict):
            self._send(400, {
                "ok": False,
                "error": _error("bad_request", "body must be a JSON object", path="body",
                                fix='send {"tool":"atta_module","args":{"action":"doctor"}}'),
            })
            return

        if url.path == "/call":
            tool = body.get("tool") or body.get("name")
            args = body.get("args")
            if args is None:
                args = body.get("arguments")
            if not isinstance(tool, str) or not tool:
                self._send(400, {
                    "ok": False,
                    "tool": None,
                    "data": None,
                    "error": _error("bad_request", "tool/name required", path="tool"),
                    "ms": 0.0,
                })
                return
            if args is None:
                args = {}
            if not isinstance(args, dict):
                self._send(400, {
                    "ok": False,
                    "tool": tool,
                    "data": None,
                    "error": _error("bad_arguments", "args/arguments must be an object", path="args"),
                    "ms": 0.0,
                })
                return
            self._send(200, call_tool(tool, args))
            return

        if url.path == "/mcp":
            try:
                response = process_request(body)
            except Exception as exc:  # noqa: BLE001
                self._send(200, {
                    "jsonrpc": "2.0",
                    "id": body.get("id"),
                    "error": {"code": -32603, "message": f"internal error: {type(exc).__name__}"},
                })
                return
            if response is None:
                self._send(202, None)
            else:
                self._send(200, response)
            return

        self._send(404, {
            "ok": False,
            "error": _error("not_found", f"not found: {url.path}", path="path",
                            fix="POST /call or POST /mcp"),
        })


class _IPv6Server(ThreadingHTTPServer):
    address_family = socket.AF_INET6


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Atta HTTP/JSON agent bridge")
    parser.add_argument("--host", default=LOOPBACK_HOST,
                        help="explicit bind host (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765,
                        help="0 picks a free port and prints the real address")
    parser.add_argument("--cors-origin", action="append", default=[],
                        help="allow this exact browser origin (repeatable)")
    auth = parser.add_mutually_exclusive_group()
    auth.add_argument("--auth-token", help="require a Bearer token (default ATTA_HTTP_TOKEN)")
    auth.add_argument("--generate-token", action="store_true", help="print a random token to stderr")
    parser.add_argument(
        "--profile",
        default=None,
        choices=sorted(PROFILES),
        help="initial module profile (default: ATTA_PROFILE or 'core')",
    )
    args = parser.parse_args(argv)

    host = args.host.lower()
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    ipv6 = ":" in host
    authority = f"[{host}]" if ipv6 else host
    if not _valid_host(authority, {authority}):
        parser.error("invalid bind host")
    if any(not o or "*" in o or any(c.isspace() for c in o) for o in args.cors_origin):
        parser.error("--cors-origin requires an exact origin")
    token = args.auth_token if args.auth_token is not None else os.environ.get("ATTA_HTTP_TOKEN")
    if args.generate_token:
        token = secrets.token_urlsafe(32)
    if args.auth_token == "" or (token and (not token.isascii() or not token.isprintable()
                                            or " " in token)):
        parser.error("expected a nonempty ASCII token without whitespace")

    chosen = args.profile or os.environ.get("ATTA_PROFILE") or "core"
    REGISTRY.apply_profile(chosen, silent=True)

    cls = _IPv6Server if ipv6 else ThreadingHTTPServer
    server = cls((host, int(args.port)), Handler)
    server.allowed_hosts = LOOPBACK_HOSTS | {authority}
    server.cors_origins = _cors_origins(args.cors_origin)
    server.auth_token = token
    if args.generate_token:
        print(f"[atta.http] Bearer token: {token}", file=sys.stderr, flush=True)
    print(f"http://{authority}:{server.server_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
