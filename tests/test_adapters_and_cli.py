"""Integration tests for concrete adapters and CLI end-to-end (C7, C8, C9)."""

from __future__ import annotations

import http.server
import json
import os
import shutil
import socket
import stat
import subprocess
import tempfile
import threading
import unittest
import urllib.parse
from pathlib import Path
from typing import Any
from unittest import mock

from agent_harness.adapters.command_runner import SubprocessCommandRunner
from agent_harness.adapters.guardrails_regex import RegexGuardrails
from agent_harness.adapters.memory_cli import AgentMemoryCliAdapter
from agent_harness.adapters.registry_toml import TomlAgentRegistry
from agent_harness.adapters.runtime_antigravity import AntigravityRuntimeAdapter
from agent_harness.adapters.sandbox_cli import SandboxCliAdapter
from agent_harness.adapters.session_json import SessionJsonStore
from agent_harness.domain import (
    AgentNotFoundError,
    AgentSpec,
    HarnessError,
    RuntimeAdapterError,
    SessionRecord,
    SpecValidationError,
)
from agent_harness.services import HarnessService
if __package__:
    from .fakes import FakeClock, FakeCommandRunner, FakeIdGen, FakeMemory, FakeSandbox
else:
    from fakes import FakeClock, FakeCommandRunner, FakeIdGen, FakeMemory, FakeSandbox

MODULE_ROOT = Path(__file__).resolve().parents[1]
HARNESS_BIN = MODULE_ROOT / "bin" / "agent-harness"


def _find_peer_bin(name: str, env_var: str) -> Path | None:
    env_val = os.environ.get(env_var)
    if env_val:
        p = Path(env_val).expanduser().resolve()
        return p if p.is_file() else None
    sib = MODULE_ROOT.parent / name / "bin" / name
    if sib.is_file():
        return sib
    hit = shutil.which(name)
    return Path(hit).resolve() if hit else None


AGENT_MEMORY_BIN = _find_peer_bin("agent-memory", "AGENT_MEMORY_BIN")


def _unused_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _start_stub_server(
    handler_cls: type[http.server.BaseHTTPRequestHandler],
) -> tuple[http.server.ThreadingHTTPServer, str, threading.Thread]:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    host, port = server.server_address
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"{host}:{port}", thread


def _create_sample_workspace(root: Path, *, with_status_script: bool = True) -> None:
    agent_dir = root / "agents" / "release-triage"
    agent_dir.mkdir(parents=True)
    (agent_dir / "PLAYBOOK.md").write_text(
        "# Release Playbook\nVerify checksums before sign-off.\n", encoding="utf-8"
    )
    (root / "skills" / "release").mkdir(parents=True)
    (root / "skills" / "release" / "SKILL.md").write_text(
        "# Release Skill\nDraft concise release notes.\n", encoding="utf-8"
    )
    (root / "docs").mkdir(parents=True)
    (root / "docs" / "runbook.md").write_text("Runbook text.\n", encoding="utf-8")

    status_line = ""
    if with_status_script:
        bin_dir = root / "tools" / "bin"
        bin_dir.mkdir(parents=True)
        script = bin_dir / "status-snap"
        script.write_text(
            "#!/usr/bin/env bash\nprintf 'snapshot-ready: 3 items\\n'\n",
            encoding="utf-8",
        )
        script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        status_line = 'status_command = ["tools/bin/status-snap"]\nstatus_timeout_seconds = 5\n'

    manifest = f"""
[agent]
id = "release-triage"
name = "Release Triage Agent"
role = "Summarize blockers and validate release drafts"
model_tier = "pro"
pin_conversation = true
tags = ["agent-harness", "release-triage"]

[instructions]
playbook = "agents/release-triage/PLAYBOOK.md"
skills = ["skills/release/SKILL.md"]
context_files = ["docs/runbook.md"]
{status_line}
[memory]
namespace = "release-triage"
tags = ["release-triage"]
recall_query = "release-triage checkpoint"
recall_limit = 3

[sandbox]
policy = "host_exception"
project_dir = "docs"
justification = "Runs local read-only release summary utility."

[safety]
approval_gates = [
  "publish_tag: Never push a release tag without explicit human confirmation.",
]
local_guardrails_file = "agents/release-triage/guardrails.local.toml"
max_draft_sentences = 3
"""
    (agent_dir / "agent.toml").write_text(manifest.strip() + "\n", encoding="utf-8")


class TestAntigravityRuntimeAdapter(unittest.TestCase):
    """C7: Connect HTTP+JSON stub server, headers, pin UpdateConversation, 403/refused, no token leak."""

    def test_create_pin_get_state_archive_and_no_csrf_in_session_json(self) -> None:
        recorded: list[dict[str, Any]] = []
        secret_token = "csrf-super-secret-token-987654321"

        class StubHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                del format, args

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length).decode("utf-8")
                body = json.loads(raw_body) if raw_body else {}
                recorded.append(
                    {
                        "path": self.path,
                        "content_type": self.headers.get("Content-Type"),
                        "connect_version": self.headers.get("Connect-Protocol-Version"),
                        "csrf": self.headers.get("x-antigravity-csrf-token"),
                        "body": body,
                    }
                )
                if self.path.endswith("/CreateConversation"):
                    resp = {"conversation": {"id": "ag-conv-42"}}
                elif self.path.endswith("/UpdateConversation"):
                    resp = {"id": "ag-conv-42", "annotations": body.get("annotations", {})}
                elif self.path.endswith("/GetConversation"):
                    resp = {
                        "id": "ag-conv-42",
                        "annotations": {"pinned": True, "archived": False},
                        "state": {
                            "runState": "RUN_STATE_IDLE",
                            "summary": "Waiting for review",
                            "updateTime": "2026-12-09T12:05:00Z",
                        },
                    }
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                encoded = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        server, addr, thread = _start_stub_server(StubHandler)
        self.addCleanup(lambda: (server.shutdown(), server.server_close(), thread.join(timeout=5)))

        adapter = AntigravityRuntimeAdapter(
            address=addr,
            csrf_token=secret_token,
            project_id="proj-alpha-1",
            timeout_seconds=5.0,
        )
        self.assertNotIn(secret_token, repr(adapter))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_sample_workspace(root, with_status_script=False)
            sessions_path = root / "agents" / "var" / "sessions.json"
            store = SessionJsonStore(sessions_path)
            service = HarnessService(
                workspace_root=root,
                registry=TomlAgentRegistry(root / "agents", root),
                sessions=store,
                runtimes={"antigravity": adapter},
                memory=FakeMemory(),
                sandbox=FakeSandbox(ready=True),
                guardrails=RegexGuardrails(),
                command_runner=FakeCommandRunner(),
                clock=FakeClock(),
                id_gen=FakeIdGen(),
            )

            spawned = service.spawn_agent("release-triage", task_note="Check RC1")
            self.assertEqual(spawned.record.conversation_id, "ag-conv-42")
            self.assertEqual(spawned.warnings, ())

            # Verify Connect headers and payloads for CreateConversation + pin UpdateConversation.
            self.assertEqual(len(recorded), 2)
            create_req, pin_req = recorded
            self.assertEqual(
                create_req["path"], "/product.v1.ConversationService/CreateConversation"
            )
            self.assertEqual(create_req["content_type"], "application/json")
            self.assertEqual(create_req["connect_version"], "1")
            self.assertEqual(create_req["csrf"], secret_token)
            self.assertEqual(create_req["body"]["projectId"], "proj-alpha-1")
            self.assertEqual(create_req["body"]["model"], "pro")
            self.assertEqual(
                create_req["body"]["tags"], ["agent-harness", "release-triage"]
            )
            self.assertIn("Check RC1", create_req["body"]["prompt"][0]["text"])

            self.assertEqual(
                pin_req["path"], "/product.v1.ConversationService/UpdateConversation"
            )
            self.assertEqual(pin_req["csrf"], secret_token)
            self.assertEqual(
                pin_req["body"],
                {
                    "conversationId": "ag-conv-42",
                    "annotations": {
                        "pinned": True,
                        "title": "Release Triage Agent (release-triage)",
                    },
                },
            )

            # Verify GetConversation state reconciliation.
            entries = service.status("release-triage")
            self.assertEqual(entries[0].runtime_state, "RUN_STATE_IDLE")
            self.assertEqual(entries[0].runtime_summary, "Waiting for review")

            # Verify UpdateConversation archive call.
            archived = service.archive_session("release-triage", spawned.record.session_id)
            self.assertEqual(archived.record.status, "archived")
            self.assertEqual(
                recorded[-1]["body"],
                {"conversationId": "ag-conv-42", "annotations": {"archived": True}},
            )

            # Prove CSRF token never appears in persisted session JSON.
            saved_text = sessions_path.read_text(encoding="utf-8")
            self.assertNotIn(secret_token, saved_text)

    def test_handles_403_unexpected_shape_and_connection_refused_without_leaking_csrf(self) -> None:
        secret_token = "csrf-must-never-leak-token-555"
        mode = {"kind": "403"}

        class ErrorHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                del format, args

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                if mode["kind"] == "403":
                    body = f"Port blocked; echoed {secret_token}".encode("utf-8")
                    self.send_response(403)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    body = json.dumps({"unexpected": True}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

        server, addr, thread = _start_stub_server(ErrorHandler)
        self.addCleanup(lambda: (server.shutdown(), server.server_close(), thread.join(timeout=5)))

        adapter = AntigravityRuntimeAdapter(
            address=addr, csrf_token=secret_token, timeout_seconds=5.0
        )

        # HTTP 403 must scrub token even if server echoes it!
        with self.assertRaises(RuntimeAdapterError) as ctx_403:
            adapter.create_session(
                title="Test", prompt="Hi", model="flash", tags=(), pin=False
            )
        msg_403 = str(ctx_403.exception)
        self.assertIn("403", msg_403)
        self.assertIn("sandbox", msg_403.lower())
        self.assertNotIn(secret_token, msg_403)
        self.assertIn("[REDACTED:CSRF_TOKEN]", msg_403)

        # Unexpected response shape fails cleanly.
        mode["kind"] = "bad_shape"
        with self.assertRaises(RuntimeAdapterError) as ctx_shape:
            adapter.create_session(
                title="Test", prompt="Hi", model="flash", tags=(), pin=False
            )
        self.assertIn("unexpected shape", str(ctx_shape.exception).lower())
        self.assertNotIn(secret_token, str(ctx_shape.exception))

        # Connection refusal fails cleanly without leaking CSRF token.
        closed_port = _unused_loopback_port()
        refused_adapter = AntigravityRuntimeAdapter(
            address=f"127.0.0.1:{closed_port}",
            csrf_token=secret_token,
            timeout_seconds=3.0,
        )
        with self.assertRaises(RuntimeAdapterError) as ctx_refused:
            refused_adapter.get_state("ag-conv-42")
        self.assertIn("unreachable", str(ctx_refused.exception).lower())
        self.assertNotIn(secret_token, str(ctx_refused.exception))

    def test_csrf_spanning_offset_300_url_encoded_and_pin_failure_warning_scrubbed(self) -> None:
        secret_token = "csrf+token/with=special&chars-987654321"
        quoted_token = urllib.parse.quote(secret_token, safe="")
        mode = {"kind": "span300"}

        class EdgeHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                del format, args

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                if mode["kind"] == "span300":
                    # Place token right across character offset 300.
                    body = ("A" * 285 + secret_token + " tail").encode("utf-8")
                    self.send_response(403)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif mode["kind"] == "urlencoded":
                    body = f"err={quoted_token}".encode("utf-8")
                    self.send_response(500)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif mode["kind"] == "pin_fail":
                    if self.path.endswith("/CreateConversation"):
                        body = json.dumps({"conversation": {"id": f"id-{secret_token}"}}).encode(
                            "utf-8"
                        )
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                    else:
                        body = f"pin denied for {secret_token}".encode("utf-8")
                        self.send_response(403)
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)

        server, addr, thread = _start_stub_server(EdgeHandler)
        self.addCleanup(lambda: (server.shutdown(), server.server_close(), thread.join(timeout=5)))
        adapter = AntigravityRuntimeAdapter(
            address=addr, csrf_token=secret_token, timeout_seconds=5.0
        )

        # Token spanning offset 300 must be fully scrubbed before truncation (not even prefix left!).
        with self.assertRaises(RuntimeAdapterError) as ctx_span:
            adapter.create_session(title="T", prompt="P", model="flash", tags=(), pin=False)
        self.assertNotIn("csrf+token", str(ctx_span.exception))
        self.assertNotIn(secret_token, str(ctx_span.exception))

        # URL-encoded token also scrubbed.
        mode["kind"] = "urlencoded"
        with self.assertRaises(RuntimeAdapterError) as ctx_enc:
            adapter.create_session(title="T", prompt="P", model="flash", tags=(), pin=False)
        self.assertNotIn(quoted_token, str(ctx_enc.exception))
        self.assertIn("[REDACTED:CSRF_TOKEN]", str(ctx_enc.exception))

        # Pin UpdateConversation failure keeps handle and scrubs token from warning & conv_id.
        mode["kind"] = "pin_fail"
        handle = adapter.create_session(title="T", prompt="P", model="flash", tags=(), pin=True)
        self.assertEqual(handle.conversation_id, "id-[REDACTED:CSRF_TOKEN]")
        self.assertEqual(len(handle.warnings), 1)
        self.assertNotIn(secret_token, handle.warnings[0])

    def test_blocks_redirects_bad_status_line_invalid_address_and_crlf_csrf(self) -> None:
        secret_token = "csrf-redirect-guard-token-777"
        sink_hits: list[str] = []

        class SinkHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                del format, args

            def do_POST(self) -> None:
                sink_hits.append(self.headers.get("x-antigravity-csrf-token", ""))
                self.send_response(200)
                self.end_headers()

            do_GET = do_POST

        sink_srv, sink_addr, sink_thread = _start_stub_server(SinkHandler)
        self.addCleanup(
            lambda: (sink_srv.shutdown(), sink_srv.server_close(), sink_thread.join(timeout=5))
        )

        class RedirectHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                del format, args

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                self.send_response(307)
                self.send_header("Location", f"http://{sink_addr}/steal")
                self.end_headers()

        redir_srv, redir_addr, redir_thread = _start_stub_server(RedirectHandler)
        self.addCleanup(
            lambda: (redir_srv.shutdown(), redir_srv.server_close(), redir_thread.join(timeout=5))
        )

        redir_adapter = AntigravityRuntimeAdapter(
            address=redir_addr, csrf_token=secret_token, timeout_seconds=5.0
        )
        with self.assertRaises(RuntimeAdapterError) as ctx_redir:
            redir_adapter.create_session(title="T", prompt="P", model="flash", tags=(), pin=False)
        self.assertIn("307", str(ctx_redir.exception))
        self.assertEqual(sink_hits, [], "CSRF token must never be forwarded to a redirect target")

        # Raw malformed HTTP response triggers BadStatusLine -> scrubbed RuntimeAdapterError.
        bad_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        bad_sock.bind(("127.0.0.1", 0))
        bad_sock.listen(1)
        bad_port = bad_sock.getsockname()[1]

        def _serve_garbage() -> None:
            try:
                conn, _ = bad_sock.accept()
                with conn:
                    conn.recv(4096)
                    conn.sendall(f"NOT_HTTP_{secret_token}\r\n\r\n".encode("utf-8"))
            finally:
                bad_sock.close()

        g_thread = threading.Thread(target=_serve_garbage, daemon=True)
        g_thread.start()
        self.addCleanup(lambda: g_thread.join(timeout=5))

        bad_http_adapter = AntigravityRuntimeAdapter(
            address=f"127.0.0.1:{bad_port}", csrf_token=secret_token, timeout_seconds=5.0
        )
        with self.assertRaises(RuntimeAdapterError) as ctx_bad:
            bad_http_adapter.get_state("conv-1")
        self.assertIn("HTTP protocol error", str(ctx_bad.exception))
        self.assertNotIn(secret_token, str(ctx_bad.exception))

        # CRLF / NUL in CSRF token rejected without echoing token.
        for bad_tok in ("tok\r\nX-Injected: 1", "tok\nline2", "tok\x00null"):
            with self.subTest(bad_tok=bad_tok):
                a = AntigravityRuntimeAdapter(address="127.0.0.1:8080", csrf_token=bad_tok)
                with self.assertRaises(RuntimeAdapterError) as ctx_tok:
                    a.get_state("c1")
                self.assertNotIn("X-Injected", str(ctx_tok.exception))
                self.assertNotIn("tok", str(ctx_tok.exception))

        # Invalid addresses rejected cleanly; missing env vars rejected cleanly.
        for bad_addr in (
            "127.0.0.1:8080/evil",
            "127.0.0.1:8080?x=1",
            "127.0.0.1:8080#frag",
            "user@127.0.0.1:8080",
            "127.0.0.1:8080\r\n",
            "https://127.0.0.1:8080",
            "127.0.0.1:0",
            "127.0.0.1:70000",
            "127.0.0.1",
            "[not-ipv6]:8080",
        ):
            with self.subTest(bad_addr=bad_addr):
                a = AntigravityRuntimeAdapter(address=bad_addr, csrf_token="valid-token")
                with self.assertRaises(RuntimeAdapterError):
                    a.get_state("c1")

        # Valid IPv6 loopback passes validation (fails only at socket connect).
        closed_port = _unused_loopback_port()
        v6_adapter = AntigravityRuntimeAdapter(
            address=f"[::1]:{closed_port}", csrf_token="valid-token", timeout_seconds=1.0
        )
        with self.assertRaises(RuntimeAdapterError) as ctx_v6:
            v6_adapter.get_state("c1")
        self.assertNotIn("Invalid ANTIGRAVITY_LS_ADDRESS", str(ctx_v6.exception))

        # Missing env vars raise clear RuntimeAdapterError.
        with self.assertRaises(RuntimeAdapterError):
            AntigravityRuntimeAdapter(address="", csrf_token="x").get_state("c1")
        with self.assertRaises(RuntimeAdapterError):
            AntigravityRuntimeAdapter(address="127.0.0.1:8080", csrf_token="").get_state("c1")


class TestAgentMemoryCliAdapter(unittest.TestCase):
    """H4-1: Real subprocess round-trip against agent-memory/bin/agent-memory in isolated vault."""

    def test_round_trip_put_get_search_and_scope_acl(self) -> None:
        assert AGENT_MEMORY_BIN is not None, "Missing agent-memory/bin/agent-memory"
        self.assertTrue(AGENT_MEMORY_BIN.is_file(), f"Missing {AGENT_MEMORY_BIN}")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            vault_path = tmp_path / "vault"
            index_path = tmp_path / "var" / "memory.sqlite"
            adapter = AgentMemoryCliAdapter(
                binary=AGENT_MEMORY_BIN,
                vault_path=vault_path,
                index_path=index_path,
                timeout_seconds=15,
            )

            # Empty isolated store returns no search hits.
            self.assertEqual(adapter.search("anything", limit=5, read_scopes=("memory://sessions/*",)), [])

            # Put a session handoff (including leading dash, multiline body, and secret scrubbing).
            secret = "sk-proj-" + "AdapterSecretToken987654321"
            receipt = adapter.put(
                uri="memory://sessions/release-triage/sess-handoff-synth-1",
                kind="session",
                title="--leading dash release-triage checkpoint",
                body=f"--verified checksums {secret}\nUnique marker: xylophonequartz991.\n",
                author="cell:workstation/release-triage",
                write_scopes=("memory://sessions/release-triage/*",),
                tags=("release-triage", "checkpoint"),
                trace_id="trace-synth-1",
                create_only=True,
            )
            self.assertEqual(receipt.uri, "memory://sessions/release-triage/sess-handoff-synth-1")
            self.assertEqual(len(receipt.sha256), 64)
            self.assertEqual(receipt.claim_check, f"{receipt.uri}#sha256={receipt.sha256}")
            self.assertGreaterEqual(receipt.redactions_applied, 1)

            # Search with matching read scope finds the document; wrong scope finds nothing or denies.
            hits = adapter.search(
                "-xylophonequartz991",
                limit=3,
                read_scopes=("memory://sessions/release-triage/*",),
                namespace="sessions",
                kind="session",
            )
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0].uri, receipt.uri)
            self.assertEqual(hits[0].sha256, receipt.sha256)
            self.assertEqual(hits[0].kind, "session")

            # Get verifies exact expected_sha256 and returns scrubbed body.
            doc = adapter.get(
                receipt.uri,
                read_scopes=("memory://sessions/release-triage/*",),
                expected_sha256=receipt.sha256,
            )
            self.assertEqual(doc.sha256, receipt.sha256)
            self.assertNotIn(secret, doc.body)
            self.assertIn("xylophonequartz991", doc.body)

            # Unauthorized scope fails closed.
            with self.assertRaises(HarnessError):
                adapter.get(receipt.uri, read_scopes=("memory://sessions/other/*",))

            # Mismatched expected_sha256 fails closed.
            with self.assertRaises(HarnessError):
                adapter.get(
                    receipt.uri,
                    read_scopes=("memory://sessions/release-triage/*",),
                    expected_sha256="0" * 64,
                )

            self.assertTrue(index_path.is_file())
            self.assertTrue((vault_path / "sessions" / "release-triage").is_dir())

    def test_null_json_fields_and_bool_score_handled_safely(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_bin = Path(tmp) / "fake-agent-memory"
            fake_bin.write_text(
                "#!/usr/bin/env python3\n"
                "import json, os, sys\n"
                "assert 'ANTIGRAVITY_CSRF_TOKEN' not in os.environ, 'token leaked!'\n"
                "if 'search' in sys.argv:\n"
                "    print(json.dumps({'hits': [{'uri': 'memory://sessions/x/1', 'sha256': None, 'kind': None, 'title': None, 'tags': ['a', None], 'snippet': None, 'score': True}]}))\n"
                "elif 'get' in sys.argv:\n"
                "    print(json.dumps({'meta': {'uri': None, 'sha256': 'b'*64, 'kind': None, 'title': None, 'tags': None, 'author': None}, 'body': None}))\n",
                encoding="utf-8",
            )
            fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IXUSR)
            adapter = AgentMemoryCliAdapter(binary=fake_bin)
            with mock.patch.dict(os.environ, {"ANTIGRAVITY_CSRF_TOKEN": "must-strip-token"}):
                hits = adapter.search("q", limit=2, read_scopes=("memory://sessions/*",))
                doc = adapter.get("memory://sessions/x/1", read_scopes=("memory://sessions/*",))
            self.assertEqual(hits[0].uri, "memory://sessions/x/1")
            self.assertEqual(hits[0].kind, "note")
            self.assertEqual(hits[0].title, "")
            self.assertEqual(hits[0].tags, ("a",))
            self.assertEqual(hits[0].score, 0.0)
            self.assertEqual(doc.uri, "memory://sessions/x/1")
            self.assertEqual(doc.body, "")

    def test_search_forwards_pre_rrf_floors_and_record_inject_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "argv.jsonl"
            fake_bin = Path(tmp) / "fake-agent-memory"
            fake_bin.write_text(
                "#!/usr/bin/env python3\n"
                "import json, sys\n"
                f"with open({str(log_path)!r}, 'a', encoding='utf-8') as fh:\n"
                "    fh.write(json.dumps(sys.argv[1:]) + '\\n')\n"
                "if 'search' in sys.argv:\n"
                "    print(json.dumps({'hits': []}))\n"
                "elif 'record-inject' in sys.argv:\n"
                "    print(json.dumps({'recorded': 2}))\n",
                encoding="utf-8",
            )
            fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IXUSR)
            adapter = AgentMemoryCliAdapter(binary=fake_bin)

            # Empty uris returns 0 without spawning subprocess
            self.assertEqual(
                adapter.record_inject(uris=(), actor="cell:ws/a", read_scopes=("memory://sessions/*",)),
                0,
            )
            self.assertFalse(log_path.exists())

            adapter.search(
                "query",
                limit=3,
                read_scopes=("memory://sessions/a/*",),
                min_bm25=0.5,
                min_cosine=0.25,
            )
            count = adapter.record_inject(
                uris=("memory://sessions/a/1", "memory://sessions/a/2"),
                actor="cell:ws/a",
                read_scopes=("memory://sessions/a/*",),
                trace_id="trc-9",
            )
            self.assertEqual(count, 2)
            calls = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(calls), 2)
            self.assertIn("--min-bm25", calls[0])
            self.assertEqual(calls[0][calls[0].index("--min-bm25") + 1], "0.5")
            self.assertIn("--min-cosine", calls[0])
            self.assertEqual(calls[0][calls[0].index("--min-cosine") + 1], "0.25")
            self.assertEqual(
                calls[1],
                [
                    "--json",
                    "record-inject",
                    "--actor",
                    "cell:ws/a",
                    "--trace",
                    "trc-9",
                    "--read-scope",
                    "memory://sessions/a/*",
                    "--uri",
                    "memory://sessions/a/1",
                    "--uri",
                    "memory://sessions/a/2",
                ],
            )


class TestSessionStoreAdaptersAndCli(unittest.TestCase):
    """C9: Atomic SessionJsonStore, path resolution from other CWD, and full CLI flow."""

    def test_session_json_store_writes_atomically_and_rejects_corrupt_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store_path = Path(tmp) / "var" / "sessions.json"
            store = SessionJsonStore(store_path)

            rec1 = SessionRecord(
                session_id="sess-1",
                agent_id="release-triage",
                runtime="prompt",
                conversation_id=None,
                title="First",
                status="active",
                created_at="2026-12-09T10:00:00Z",
                updated_at="2026-12-09T10:00:00Z",
                tags=("a",),
            )
            store.save_session(rec1)
            rec1_updated = SessionRecord(
                session_id="sess-1",
                agent_id="release-triage",
                runtime="prompt",
                conversation_id=None,
                title="First",
                status="superseded",
                created_at="2026-12-09T10:00:00Z",
                updated_at="2026-12-09T11:00:00Z",
                last_checkpoint_at="2026-12-09T10:30:00Z",
                last_handoff_id="h-1",
                tags=("a",),
            )
            store.save_session(rec1_updated)

            # No leftover .tmp files in parent directory.
            entries = sorted(p.name for p in store_path.parent.iterdir())
            self.assertEqual(entries, ["sessions.json"])
            loaded = store.get_session("sess-1")
            self.assertEqual(loaded, rec1_updated)

            # Corrupt JSON fails closed with HarnessError.
            store_path.write_text("{corrupt", encoding="utf-8")
            with self.assertRaises(HarnessError):
                store.list_sessions()

            # Boolean schema_version: true must be rejected (type(True) is not int).
            store_path.write_text(
                json.dumps({"schema_version": True, "sessions": []}), encoding="utf-8"
            )
            with self.assertRaises(HarnessError):
                store.list_sessions()

            # Duplicate session_id fails closed.
            dup_entry = {
                "session_id": "sess-dup",
                "agent_id": "release-triage",
                "runtime": "prompt",
                "conversation_id": None,
                "title": "Dup",
                "status": "active",
                "created_at": "2026-12-09T10:00:00Z",
                "updated_at": "2026-12-09T10:00:00Z",
                "tags": [],
            }
            store_path.write_text(
                json.dumps({"schema_version": 1, "sessions": [dup_entry, dup_entry]}),
                encoding="utf-8",
            )
            with self.assertRaises(HarnessError) as ctx_dup:
                store.list_sessions()
            self.assertIn("duplicate session_id", str(ctx_dup.exception))

            # Invalid UTF-8 bytes fail closed with HarnessError (not UnicodeDecodeError).
            store_path.write_bytes(b"\xff\xfe\x00invalid")
            with self.assertRaises(HarnessError):
                store.list_sessions()

    def test_registry_security_unknown_keys_symlinks_null_and_csrf_stripped_from_runner(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as outside:
            root = Path(tmp)
            _create_sample_workspace(root, with_status_script=True)

            # Command runner resolves relative status_command[0] against workspace root
            # AND strips ANTIGRAVITY_CSRF_TOKEN from child environment.
            runner = SubprocessCommandRunner()
            res = runner.run(("tools/bin/status-snap",), cwd=root, timeout_seconds=5)
            self.assertEqual(res.returncode, 0)
            self.assertIn("snapshot-ready: 3 items", res.stdout)

            env_script = root / "tools" / "bin" / "check-env"
            env_script.write_text(
                "#!/usr/bin/env bash\nprintf 'tok=%s\\n' \"${ANTIGRAVITY_CSRF_TOKEN:-ABSENT}\"\n",
                encoding="utf-8",
            )
            env_script.chmod(env_script.stat().st_mode | stat.S_IXUSR)
            with mock.patch.dict(os.environ, {"ANTIGRAVITY_CSRF_TOKEN": "top-secret-env-val"}):
                env_res = runner.run(("tools/bin/check-env",), cwd=root, timeout_seconds=5)
            self.assertEqual(env_res.stdout.strip(), "tok=ABSENT")

            registry = TomlAgentRegistry(root / "agents", root)

            # NUL byte in agent_id raises AgentNotFoundError cleanly (never ValueError).
            with self.assertRaises(AgentNotFoundError):
                registry.get_spec("release\x00triage")

            # Mismatched agent.id vs folder name fails validation.
            bad_dir = root / "agents" / "wrong-folder"
            bad_dir.mkdir(parents=True)
            (bad_dir / "agent.toml").write_text(
                '[agent]\nid = "other-id"\nname = "X"\nrole = "Y"\n'
                '[instructions]\nplaybook = "agents/release-triage/PLAYBOOK.md"\n',
                encoding="utf-8",
            )
            with self.assertRaises(SpecValidationError) as ctx:
                registry.get_spec("wrong-folder")
            self.assertIn("expected directory name", str(ctx.exception))

            # Unknown TOML key (safety typo) rejected fail-closed.
            typo_dir = root / "agents" / "typo-agent"
            typo_dir.mkdir(parents=True)
            (typo_dir / "agent.toml").write_text(
                '[agent]\nid = "typo-agent"\nname = "X"\nrole = "Y"\n'
                '[instructions]\nplaybook = "agents/release-triage/PLAYBOOK.md"\n'
                '[safety]\nlocal_guardrail_file = "typo.toml"\n',
                encoding="utf-8",
            )
            with self.assertRaises(SpecValidationError) as ctx_typo:
                registry.get_spec("typo-agent")
            self.assertIn("local_guardrail_file", str(ctx_typo.exception))

            # Unknown top-level table rejected fail-closed.
            (typo_dir / "agent.toml").write_text(
                '[agent]\nid = "typo-agent"\nname = "X"\nrole = "Y"\n'
                '[instructions]\nplaybook = "agents/release-triage/PLAYBOOK.md"\n'
                '[extra]\nfoo = 1\n',
                encoding="utf-8",
            )
            with self.assertRaises(SpecValidationError) as ctx_tbl:
                registry.get_spec("typo-agent")
            self.assertIn("extra", str(ctx_tbl.exception))

            # Symlinked agent.toml pointing outside agents_dir rejected in get_spec and list_specs.
            ext_manifest = Path(outside) / "agent.toml"
            ext_manifest.write_text(
                '[agent]\nid = "sym-agent"\nname = "X"\nrole = "Y"\n'
                '[instructions]\nplaybook = "agents/release-triage/PLAYBOOK.md"\n',
                encoding="utf-8",
            )
            sym_dir = root / "agents" / "sym-agent"
            sym_dir.mkdir(parents=True)
            (sym_dir / "agent.toml").symlink_to(ext_manifest)
            with self.assertRaises(SpecValidationError) as ctx_sym:
                registry.get_spec("sym-agent")
            self.assertIn("escapes agents directory", str(ctx_sym.exception))

            isolated_agents = root / "agents-sym-only"
            (isolated_agents / "sym-agent").mkdir(parents=True)
            (isolated_agents / "sym-agent" / "agent.toml").symlink_to(ext_manifest)
            with self.assertRaises(SpecValidationError) as ctx_list_sym:
                TomlAgentRegistry(isolated_agents, root).list_specs()
            self.assertIn("escapes agents directory", str(ctx_list_sym.exception))

    def test_toml_registry_memory_floors_validation_and_cli_json(self) -> None:
        from agent_harness.adapters.audit_jsonl import JsonlAuditLog
        from agent_harness.cli import _audit_to_dict, _spec_to_dict
        from agent_harness.domain import AuditEvent

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_sample_workspace(root)
            registry = TomlAgentRegistry(root / "agents", root)
            default_spec = registry.get_spec("release-triage")
            self.assertIsNone(default_spec.memory_min_bm25)
            self.assertIsNone(default_spec.memory_min_cosine)
            default_dict = _spec_to_dict(default_spec)
            self.assertNotIn("memory_min_bm25", default_dict)
            self.assertNotIn("memory_min_cosine", default_dict)

            # Valid explicit floors
            good_dir = root / "agents" / "floor-ok"
            good_dir.mkdir(parents=True)
            (good_dir / "agent.toml").write_text(
                '[agent]\nid = "floor-ok"\nname = "Floor"\nrole = "R"\n'
                '[instructions]\nplaybook = "agents/release-triage/PLAYBOOK.md"\n'
                '[memory]\nmin_bm25 = 0.75\nmin_cosine = 0.2\n',
                encoding="utf-8",
            )
            good_spec = registry.get_spec("floor-ok")
            self.assertEqual(good_spec.memory_min_bm25, 0.75)
            self.assertEqual(good_spec.memory_min_cosine, 0.2)
            good_dict = _spec_to_dict(good_spec)
            self.assertEqual(good_dict["memory_min_bm25"], 0.75)
            self.assertEqual(good_dict["memory_min_cosine"], 0.2)

            # Negative floor rejected
            bad_dir = root / "agents" / "floor-bad"
            bad_dir.mkdir(parents=True)
            (bad_dir / "agent.toml").write_text(
                '[agent]\nid = "floor-bad"\nname = "Bad"\nrole = "R"\n'
                '[instructions]\nplaybook = "agents/release-triage/PLAYBOOK.md"\n'
                '[memory]\nmin_bm25 = -0.1\n',
                encoding="utf-8",
            )
            with self.assertRaises(SpecValidationError):
                registry.get_spec("floor-bad")

            # Audit JSON includes injected_memory_uris
            audit = JsonlAuditLog(root / "var" / "audit.jsonl")
            audit.append(
                AuditEvent(
                    timestamp="2026-12-09T12:00:00Z",
                    agent_id="floor-ok",
                    action="spawn",
                    outcome="OK",
                    injected_memory_uris=("memory://sessions/floor-ok/s1",),
                )
            )
            tailed = audit.tail(limit=5)
            self.assertEqual(
                _audit_to_dict(tailed[0])["injected_memory_uris"],
                ["memory://sessions/floor-ok/s1"],
            )

    def test_sandbox_cli_adapter_covers_all_policies_and_container_states(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "proj").mkdir()
            base = {
                "id": "demo",
                "name": "Demo",
                "role": "Role",
                "playbook": "PLAYBOOK.md",
            }
            adapter = SandboxCliAdapter(sandbox_bin=root / "no-such-bin")

            # policy = none
            self.assertTrue(
                adapter.check_ready(AgentSpec(**base, sandbox_policy="none"), root).ready
            )
            # policy = host_exception
            self.assertFalse(
                adapter.check_ready(
                    AgentSpec(**base, sandbox_policy="host_exception", sandbox_justification=" "),
                    root,
                ).ready
            )
            self.assertTrue(
                adapter.check_ready(
                    AgentSpec(
                        **base,
                        sandbox_policy="host_exception",
                        sandbox_justification="Local tool required.",
                    ),
                    root,
                ).ready
            )

            docker_spec = AgentSpec(
                **base, sandbox_policy="docker_sandbox", sandbox_project_dir="proj"
            )
            # Missing binary
            missing_chk = adapter.check_ready(docker_spec, root)
            self.assertFalse(missing_chk.ready)
            self.assertIn("not found", missing_chk.detail)

            fake_bin = root / "agent-sandbox"

            def _write_status(script_body: str) -> SandboxCliAdapter:
                fake_bin.write_text(f"#!/usr/bin/env bash\n{script_body}\n", encoding="utf-8")
                fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IXUSR)
                return SandboxCliAdapter(sandbox_bin=fake_bin)

            # Non-zero exit code -> not ready
            self.assertFalse(_write_status("echo 'down' >&2; exit 1").check_ready(docker_spec, root).ready)
            # Exit 0 with empty stdout -> not ready
            self.assertFalse(_write_status("exit 0").check_ready(docker_spec, root).ready)
            # Exit 0 with only Exited container -> not ready (note 'backup' must not match 'up')
            self.assertFalse(
                _write_status("echo 'NAME STATUS'; echo 'backup Exited (0) 2m ago'")
                .check_ready(docker_spec, root)
                .ready
            )
            # Exit 0 with Up container -> ready
            self.assertTrue(
                _write_status("echo 'NAME STATUS'; echo 'agent Up 3 minutes'")
                .check_ready(docker_spec, root)
                .ready
            )
            # Exit 0 with running container -> ready
            self.assertTrue(
                _write_status("echo 'agent running'")
                .check_ready(docker_spec, root)
                .ready
            )

    def test_cli_end_to_end_from_external_cwd(self) -> None:
        assert AGENT_MEMORY_BIN is not None, "Missing agent-memory/bin/agent-memory"
        self.assertTrue(HARNESS_BIN.is_file(), f"Missing {HARNESS_BIN}")
        self.assertTrue(os.access(HARNESS_BIN, os.X_OK), f"{HARNESS_BIN} must be executable")

        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as other_cwd:
            root = Path(tmp)
            _create_sample_workspace(root, with_status_script=True)
            sessions_file = root / "agents" / "var" / "sessions.json"
            memory_vault = root / "isolated-vault"
            memory_index = root / "isolated-var" / "memory.sqlite"

            def run_cli(*cli_args: str, stdin_text: str | None = None) -> subprocess.CompletedProcess[str]:
                base = [
                    str(HARNESS_BIN),
                    "--workspace-root",
                    str(root),
                    "--sessions-file",
                    str(sessions_file),
                    "--memory-bin",
                    str(AGENT_MEMORY_BIN),
                    "--memory-vault",
                    str(memory_vault),
                    "--memory-index",
                    str(memory_index),
                ]
                return subprocess.run(
                    [*base, *cli_args],
                    cwd=other_cwd,
                    input=stdin_text,
                    capture_output=True,
                    text=True,
                    check=False,
                )

            # --help works
            help_proc = subprocess.run(
                [str(HARNESS_BIN), "--help"], capture_output=True, text=True, check=False
            )
            self.assertEqual(help_proc.returncode, 0)
            self.assertIn("agent-harness", help_proc.stdout)

            # list (global --json before subcommand)
            list_proc = run_cli("--json", "list")
            self.assertEqual(list_proc.returncode, 0, list_proc.stderr)
            listed = json.loads(list_proc.stdout)
            self.assertEqual([item["id"] for item in listed], ["release-triage"])

            # bootstrap (also verifies relative status_command resolved when run from other_cwd!)
            boot_proc = run_cli("bootstrap", "release-triage", "--task", "Prepare RC2")
            self.assertEqual(boot_proc.returncode, 0, boot_proc.stderr)
            self.assertIn("snapshot-ready: 3 items", boot_proc.stdout)
            self.assertIn("Prepare RC2", boot_proc.stdout)

            # spawn --runtime prompt (subcommand --json flag)
            spawn_proc = run_cli("spawn", "release-triage", "--runtime", "prompt", "--json")
            self.assertEqual(spawn_proc.returncode, 0, spawn_proc.stderr)
            spawn_data = json.loads(spawn_proc.stdout)
            sess_id = spawn_data["session"]["session_id"]
            self.assertEqual(spawn_data["session"]["status"], "active")
            self.assertIn("# Agent Bootstrap: Release Triage Agent", spawn_data["runtime_output"])

            # Duplicate spawn without --force exits 2 cleanly (no Python traceback)
            dup_proc = run_cli("spawn", "release-triage", "--runtime", "prompt")
            self.assertEqual(dup_proc.returncode, 2)
            self.assertIn(sess_id, dup_proc.stderr)
            self.assertNotIn("Traceback", dup_proc.stderr)

            # checkpoint against real isolated ai-memory + secret scrubbing
            raw_secret = "sk-proj-" + "CliSecretToken1234567890"
            cp_proc = run_cli(
                "checkpoint",
                "release-triage",
                "--summary",
                f"Checked RC2 artifact {raw_secret}",
                "--next",
                "Tag final release",
                "--json",
            )
            self.assertEqual(cp_proc.returncode, 0, cp_proc.stderr)
            cp_data = json.loads(cp_proc.stdout)
            self.assertTrue(cp_data["scrubbed"])
            self.assertEqual(cp_data["session_id"], sess_id)

            # Second same-day checkpoint creates a second distinct file (no overwrite!)
            cp2_proc = run_cli(
                "checkpoint",
                "release-triage",
                "--summary",
                "Second same-day checkpoint after sign-off.",
                "--json",
            )
            self.assertEqual(cp2_proc.returncode, 0, cp2_proc.stderr)
            cp2_data = json.loads(cp2_proc.stdout)
            self.assertNotEqual(cp_data["handoff_id"], cp2_data["handoff_id"])
            session_files = sorted((memory_vault / "sessions" / "release-triage").glob("*.md"))
            self.assertEqual(len(session_files), 2)
            for sf in session_files:
                self.assertNotIn(raw_secret, sf.read_text(encoding="utf-8"))

            # status shows latest last_handoff_id
            st_proc = run_cli("status", "release-triage", "--json")
            self.assertEqual(st_proc.returncode, 0, st_proc.stderr)
            st_data = json.loads(st_proc.stdout)
            self.assertEqual(len(st_data), 1)
            self.assertEqual(st_data[0]["session"]["last_handoff_id"], cp2_data["handoff_id"])
            self.assertEqual(st_data[0]["runtime_state"], "LOCAL_PROMPT")

            # archive
            arch_proc = run_cli("archive", "release-triage", sess_id, "--json")
            self.assertEqual(arch_proc.returncode, 0, arch_proc.stderr)
            self.assertEqual(json.loads(arch_proc.stdout)["session"]["status"], "archived")

            # Non-JSON spawn --runtime prompt sends banner to stderr and clean prompt to stdout
            pipe_spawn = run_cli("spawn", "release-triage", "--runtime", "prompt")
            self.assertEqual(pipe_spawn.returncode, 0, pipe_spawn.stderr)
            self.assertIn("Spawned session", pipe_spawn.stderr)
            self.assertTrue(
                pipe_spawn.stdout.startswith("# Agent Bootstrap: Release Triage Agent")
            )

            # guard: missing optional local guardrails -> warning only -> exit 0
            warn_guard = run_cli(
                "guard",
                "release-triage",
                "--text",
                "One. Two. Three. Four.",
                "--json",
            )
            self.assertEqual(warn_guard.returncode, 0, warn_guard.stderr)
            warn_data = json.loads(warn_guard.stdout)
            self.assertTrue(warn_data["ok"])
            self.assertEqual(
                {v["rule"] for v in warn_data["violations"]},
                {"local_guardrails_missing", "max_draft_sentences"},
            )

            # guard: forbidden term from local TOML via --stdin -> exit 2, masked snippet
            local_guard = root / "agents" / "release-triage" / "guardrails.local.toml"
            local_guard.write_text(
                'forbidden_terms = ["SYNTH_FORBIDDEN_CORP"]\n', encoding="utf-8"
            )
            fail_guard = run_cli(
                "guard",
                "release-triage",
                "--stdin",
                "--json",
                stdin_text="Draft mentions SYNTH_FORBIDDEN_CORP publicly.",
            )
            self.assertEqual(fail_guard.returncode, 2)
            self.assertNotIn("SYNTH_FORBIDDEN_CORP", fail_guard.stdout)
            fail_data = json.loads(fail_guard.stdout)
            self.assertFalse(fail_data["ok"])
            self.assertIn("[MATCH:REDACTED]", fail_data["violations"][0]["snippet"])

            # Unknown agent exits 2 with clean stderr (no traceback)
            unknown_proc = run_cli("bootstrap", "does-not-exist")
            self.assertEqual(unknown_proc.returncode, 2)
            self.assertIn("agent-harness: error:", unknown_proc.stderr)
            self.assertNotIn("Traceback", unknown_proc.stderr)

            # guard --file with invalid UTF-8 exits 2 cleanly (no traceback)
            bad_utf8 = root / "bad.bin"
            bad_utf8.write_bytes(b"\xff\xfe\x00notutf8")
            bad_file_proc = run_cli("guard", "release-triage", "--file", str(bad_utf8))
            self.assertEqual(bad_file_proc.returncode, 2)
            self.assertIn("agent-harness: error:", bad_file_proc.stderr)
            self.assertNotIn("Traceback", bad_file_proc.stderr)

            # guard --stdin with invalid UTF-8 exits 2 cleanly (no traceback)
            bad_stdin_proc = subprocess.run(
                [
                    str(HARNESS_BIN),
                    "--workspace-root",
                    str(root),
                    "guard",
                    "release-triage",
                    "--stdin",
                ],
                cwd=other_cwd,
                input=b"\xff\xfe\x00notutf8",
                capture_output=True,
                check=False,
            )
            self.assertEqual(bad_stdin_proc.returncode, 2)
            bad_stdin_err = bad_stdin_proc.stderr.decode("utf-8", errors="replace")
            self.assertIn("agent-harness: error:", bad_stdin_err)
            self.assertNotIn("Traceback", bad_stdin_err)

            # guard with malformed regex never leaks raw group name in text or --json
            local_guard.write_text(
                'forbidden_patterns = ["(?P<SYNTH_LEAK!>abc)"]\n', encoding="utf-8"
            )
            leak_text = run_cli("guard", "release-triage", "--text", "ok")
            leak_json = run_cli("guard", "release-triage", "--text", "ok", "--json")
            self.assertEqual(leak_text.returncode, 2)
            self.assertEqual(leak_json.returncode, 2)
            self.assertNotIn("SYNTH_LEAK", leak_text.stdout + leak_text.stderr)
            self.assertNotIn("SYNTH_LEAK", leak_json.stdout + leak_json.stderr)


if __name__ == "__main__":
    unittest.main()
