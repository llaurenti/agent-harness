"""TDD claim-to-test suite (H4-4 through H4-9) for agent-harness v0.4."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from agent_harness.adapters.audit_jsonl import JsonlAuditLog
from agent_harness.adapters.guardrails_regex import RegexGuardrails
from agent_harness.adapters.human_driver import HumanDriverAdapter
from agent_harness.adapters.kill_switch_file import FileKillSwitchStore
from agent_harness.adapters.registry_toml import TomlAgentRegistry
from agent_harness.adapters.session_json import SessionJsonStore
from agent_harness.domain import (
    AgentSpec,
    BusEnvelopeView,
    CommandResult,
    SessionRecord,
    SpecValidationError,
    StaleFenceOrClaimError,
    WorkspaceLeaseError,
)
from agent_harness.services import HarnessService

if __package__:
    from .fakes import (
        FakeBus,
        FakeClock,
        FakeCommandRunner,
        FakeHumanNotifier,
        FakeIdGen,
        FakeMemory,
        FakeRegistry,
        FakeRuntime,
        FakeSandbox,
        FakeSessionStore,
    )
else:
    from fakes import (
        FakeBus,
        FakeClock,
        FakeCommandRunner,
        FakeHumanNotifier,
        FakeIdGen,
        FakeMemory,
        FakeRegistry,
        FakeRuntime,
        FakeSandbox,
        FakeSessionStore,
    )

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


BUS_BIN = _find_peer_bin("agent-bus", "AGENT_BUS_BIN")
MEMORY_BIN = _find_peer_bin("agent-memory", "AGENT_MEMORY_BIN")


class _RecordingBus(FakeBus):
    """Records ttl_hops & max_cost_usd forwarded to publish()."""

    def __init__(self) -> None:
        super().__init__()
        self.publish_kwargs: list[dict[str, object]] = []

    def publish(self, **kwargs):  # type: ignore[override]
        self.publish_kwargs.append(dict(kwargs))
        return super().publish(**kwargs)


class _NtfyCaptureHandler(BaseHTTPRequestHandler):
    requests_log: list[dict[str, str]] = []
    lock = threading.Lock()

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode("utf-8", errors="replace")
        with self.lock:
            self.requests_log.append(
                {
                    "path": self.path,
                    "title": str(self.headers.get("X-Title", "")),
                    "idempotency_key": str(self.headers.get("X-Idempotency-Key", "")),
                    "body": body,
                }
            )
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"id":"ok"}')

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        del format, args


def _init_git_repo(repo_dir: Path) -> None:
    subprocess.run(["git", "init", "-q", str(repo_dir)], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "config", "user.name", "Harness Test"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "config", "user.email", "test@example.com"], check=True)
    (repo_dir / "README.md").write_text("# Demo\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo_dir), "add", "README.md"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "commit", "-q", "-m", "init"], check=True)


def _write_manifest(root: Path, agent_id: str, extra_toml: str) -> None:
    agent_dir = root / "agents" / agent_id
    agent_dir.mkdir(parents=True, exist_ok=True)
    (agent_dir / "PLAYBOOK.md").write_text(f"# {agent_id}\nVerify steps.\n", encoding="utf-8")
    content = (
        f'[agent]\nid = "{agent_id}"\nname = "Agent {agent_id}"\nrole = "Mesh worker"\n\n'
        f'[instructions]\nplaybook = "agents/{agent_id}/PLAYBOOK.md"\n\n'
        f"{extra_toml.strip()}\n"
    )
    (agent_dir / "agent.toml").write_text(content, encoding="utf-8")


class TestBusMeshV04(unittest.TestCase):
    """H4-4 through H4-9 invariant tests for agent-harness v0.4."""

    def test_h4_4_memory_and_loop_manifest_extensions_and_remind_in_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_manifest(
                root,
                "coder",
                """
[memory]
read_scopes = ["memory://sessions/coder/*", "memory://shared/*"]
write_scopes = ["memory://sessions/coder/*"]
rag_enabled = false

[loop]
tick_command = ["./check.sh"]
signal_mode = "exit_code"
on_signal = "dispatch"
dispatch_to = "role:coder"
dispatch_ttl_hops = 3
dispatch_max_cost_usd = 1.25
notify_to = "role:human.approver"
""",
            )
            _write_manifest(root, "defaults", "")
            reg = TomlAgentRegistry(root / "agents", root)
            coder = reg.get_spec("coder")
            self.assertEqual(coder.memory_read_scopes, ("memory://sessions/coder/*", "memory://shared/*"))
            self.assertEqual(coder.memory_write_scopes, ("memory://sessions/coder/*",))
            self.assertFalse(coder.memory_rag_enabled)
            self.assertEqual(coder.loop_dispatch_ttl_hops, 3)
            self.assertAlmostEqual(coder.loop_dispatch_max_cost_usd or 0.0, 1.25)
            self.assertEqual(coder.loop_notify_to, "role:human.approver")

            defs = reg.get_spec("defaults")
            self.assertEqual(
                defs.effective_memory_read_scopes(),
                ("memory://sessions/defaults/*", "memory://defaults/*"),
            )
            self.assertEqual(defs.effective_memory_write_scopes(), ("memory://sessions/defaults/*",))
            self.assertEqual(defs.loop_notify_to, "role:human.approver")

            # Legacy remind_in rejected explicitly.
            _write_manifest(root, "legacy", '[loop]\ntick_command = ["./x"]\nremind_in = "5m"')
            with self.assertRaises(SpecValidationError) as ctx:
                reg.get_spec("legacy")
            self.assertIn("remind_in", str(ctx.exception))

            # Invalid scope, ttl_hops, max_cost, and notify_to rejected.
            bad_cases = [
                '[memory]\nread_scopes = ["sessions/*"]',
                '[memory]\nwrite_scopes = ["memory://sessions/../secret"]',
                '[loop]\ndispatch_ttl_hops = 0',
                '[loop]\ndispatch_ttl_hops = true',
                '[loop]\ndispatch_max_cost_usd = -0.1',
                '[loop]\nnotify_to = "invalid-target"',
            ]
            for idx, snippet in enumerate(bad_cases):
                _write_manifest(root, f"bad-{idx}", snippet)
                with self.assertRaises(SpecValidationError, msg=snippet):
                    reg.get_spec(f"bad-{idx}")

    def test_h4_5_dispatch_ttl_cost_forwarding_and_bus_or_human_tick_alerts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "PB.md").write_text("# PB\n", encoding="utf-8")
            dispatch_spec = AgentSpec(
                id="dispatcher",
                name="Dispatcher",
                role="Dispatches work",
                playbook="PB.md",
                loop_tick_command=("check",),
                loop_signal_mode="exit_code",
                loop_on_signal="dispatch",
                loop_dispatch_to="role:executor",
                loop_dispatch_ttl_hops=2,
                loop_dispatch_max_cost_usd=0.75,
            )
            notify_topic_spec = AgentSpec(
                id="watcher",
                name="Watcher",
                role="Alerts topic",
                playbook="PB.md",
                loop_tick_command=("check",),
                loop_signal_mode="exit_code",
                loop_on_signal="notify",
                loop_notify_to="topic:alerts",
            )
            bus = _RecordingBus()
            secret = "sk-proj-" + "TickLeakGuard000111222"
            runner = FakeCommandRunner(CommandResult(("check",), 10, f"leak {secret}", ""))
            svc = HarnessService(
                workspace_root=root,
                registry=FakeRegistry([dispatch_spec, notify_topic_spec]),
                sessions=FakeSessionStore(),
                runtimes={"prompt": FakeRuntime("prompt", emit_conversation_id=False)},
                memory=FakeMemory(),
                sandbox=FakeSandbox(ready=True),
                guardrails=RegexGuardrails(),
                command_runner=runner,
                clock=FakeClock(),
                id_gen=FakeIdGen(),
                kill_switch=FileKillSwitchStore(root / "var"),
                audit_log=JsonlAuditLog(root / "var" / "audit.jsonl"),
                bus=bus,
            )
            res_disp = svc.tick("dispatcher")
            self.assertEqual(res_disp.outcome, "SIGNAL")
            self.assertEqual(bus.publish_kwargs[0]["ttl_hops"], 2)
            self.assertAlmostEqual(float(bus.publish_kwargs[0]["max_cost_usd"]), 0.75)

            res_topic = svc.tick("watcher")
            self.assertEqual(res_topic.outcome, "SIGNAL")
            self.assertEqual(bus.publish_kwargs[1]["kind"], "event")
            self.assertEqual(bus.publish_kwargs[1]["to"], "topic:alerts")
            self.assertNotIn(secret, str(bus.publish_kwargs[1]["summary"]))

            # Fallback when bus is None routes to HumanNotifierPort with deterministic key.
            notifier = FakeHumanNotifier()
            svc_nobus = HarnessService(
                workspace_root=root,
                registry=FakeRegistry([notify_topic_spec]),
                sessions=FakeSessionStore(),
                runtimes={"prompt": FakeRuntime("prompt", emit_conversation_id=False)},
                memory=FakeMemory(),
                sandbox=FakeSandbox(ready=True),
                guardrails=RegexGuardrails(),
                command_runner=runner,
                clock=FakeClock(),
                id_gen=FakeIdGen(),
                human_notifier=notifier,
            )
            res_fb = svc_nobus.tick("watcher")
            self.assertTrue(res_fb.notified)
            self.assertTrue(res_fb.reminder_id.startswith("tick:watcher:signal:"))
            self.assertEqual(len(notifier.records), 1)
            self.assertNotIn(secret, notifier.records[0].body)

    def test_h4_6_human_deliver_outbox_ntfy_idempotency_and_url_validation(self) -> None:
        _NtfyCaptureHandler.requests_log = []
        server = ThreadingHTTPServer(("127.0.0.1", 0), _NtfyCaptureHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                bus = FakeBus()
                e1 = bus.publish(from_actor="cell:ws/a", to="role:human.approver", kind="approval_req", summary="Approve PR 1")
                e2 = bus.publish(from_actor="cell:ws/b", to="role:human.approver", kind="approval_req", summary="Approve PR 2")
                adapter = HumanDriverAdapter(
                    outbox_path=root / "var" / "human-outbox.jsonl",
                    clock=FakeClock(),
                    backend="ntfy",
                    ntfy_url=f"http://127.0.0.1:{port}/alerts",
                )
                svc = HarnessService(
                    workspace_root=root,
                    registry=FakeRegistry([]),
                    sessions=FakeSessionStore(),
                    runtimes={"prompt": FakeRuntime("prompt", emit_conversation_id=False)},
                    memory=FakeMemory(),
                    sandbox=FakeSandbox(ready=True),
                    guardrails=RegexGuardrails(),
                    command_runner=FakeCommandRunner(),
                    clock=FakeClock(),
                    id_gen=FakeIdGen(),
                    bus=bus,
                    human_notifier=adapter,
                )

                first = svc.human_deliver()
                self.assertEqual([r.idempotency_key for r in first], [e1.id, e2.id])
                self.assertTrue(all(not r.duplicate for r in first))
                self.assertEqual(len(_NtfyCaptureHandler.requests_log), 2)
                # Envelopes remain ready on bus (no premature ack).
                self.assertEqual(len(svc.human_inbox()), 2)

                # Crash-recovery replay does not double-deliver to HTTP endpoint.
                second = svc.human_deliver()
                self.assertTrue(all(r.duplicate for r in second))
                self.assertEqual(len(_NtfyCaptureHandler.requests_log), 2)
                lines = (root / "var" / "human-outbox.jsonl").read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(lines), 2)

                for bad_url in ("file:///etc/passwd", "ftp://example.com/a", "http://", ""):
                    with self.assertRaises(SpecValidationError):
                        HumanDriverAdapter(
                            outbox_path=root / "bad.jsonl",
                            clock=FakeClock(),
                            backend="ntfy",
                            ntfy_url=bad_url,
                        )
        finally:
            server.shutdown()
            server.server_close()

    def test_h4_7_human_decide_out_of_order_claim_scrubbed_ack_and_conflict(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bus = FakeBus()
            bus.queue.append(
                BusEnvelopeView(
                    id="env-001",
                    seq_id=1,
                    trace_id="trc-1",
                    parent_id=None,
                    from_actor="cell:ws/planner",
                    to="role:human.approver",
                    kind="approval_req",
                    ttl_hops=4,
                    payload_summary="First approval",
                )
            )
            bus.queue.append(
                BusEnvelopeView(
                    id="env-002",
                    seq_id=2,
                    trace_id="trc-1",
                    parent_id=None,
                    from_actor="cell:ws/coder",
                    to="role:human.approver",
                    kind="approval_req",
                    ttl_hops=4,
                    payload_summary="Second approval",
                )
            )
            audit = JsonlAuditLog(root / "var" / "audit.jsonl")
            svc = HarnessService(
                workspace_root=root,
                registry=FakeRegistry([]),
                sessions=FakeSessionStore(),
                runtimes={"prompt": FakeRuntime("prompt", emit_conversation_id=False)},
                memory=FakeMemory(),
                sandbox=FakeSandbox(ready=True),
                guardrails=RegexGuardrails(),
                command_runner=FakeCommandRunner(),
                clock=FakeClock(),
                id_gen=FakeIdGen(),
                audit_log=audit,
                bus=bus,
            )
            secret = "sk-proj-" + "HumanNoteSecret123456"
            dec = svc.human_decide(
                "env-002",
                actor="human:operator",
                decision="approved",
                note=f"Go ahead {secret}",
            )
            self.assertEqual(dec.envelope_id, "env-002")
            self.assertEqual(dec.to, "cell:ws/coder")
            self.assertNotIn(secret, dec.note)
            self.assertEqual(bus.acked, [("env-002", "human:operator")])
            # First envelope remains ready untouched in inbox.
            inbox = svc.human_inbox()
            self.assertEqual([e.id for e in inbox], ["env-001"])

            # FakeBus.ack pops from queue; mark as acked in published/queue check raises SpecValidationError or StaleFenceOrClaimError.
            bus.queue.append(
                BusEnvelopeView(
                    id="env-002",
                    seq_id=2,
                    trace_id="trc-1",
                    parent_id=None,
                    from_actor="cell:ws/coder",
                    to="role:human.approver",
                    kind="approval_req",
                    ttl_hops=4,
                    payload_summary="Second approval",
                    status="acked",
                )
            )
            with self.assertRaises(StaleFenceOrClaimError):
                svc.human_decide("env-002", actor="human:operator", decision="rejected", note="late")

            with self.assertRaises(SpecValidationError):
                svc.human_decide("env-001", actor="cell:ws/bot", decision="approved", note="bad actor")

    def test_h4_8_prune_worktree_removes_git_worktree_and_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _init_git_repo(root)
            _write_manifest(root, "worker", "")
            var_dir = root / "agents" / "var"
            wt_dir = var_dir / "worktrees" / "worker-s1"
            wt_dir.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["git", "-C", str(root), "worktree", "add", "-q", "-b", "mesh/worker-s1", str(wt_dir)],
                check=True,
            )
            sessions = SessionJsonStore(var_dir / "sessions.json")
            rec = SessionRecord(
                session_id="s-active-lease",
                agent_id="worker",
                runtime="prompt",
                conversation_id=None,
                title="Worker",
                status="active",
                created_at="2026-12-10T00:00:00Z",
                updated_at="2026-12-10T00:00:00Z",
                worktree_path=str(wt_dir),
                worktree_branch="mesh/worker-s1",
                lease_id="lse-1",
            )
            sessions.save_session(rec)

            from agent_harness.adapters.command_runner import SubprocessCommandRunner

            svc = HarnessService(
                workspace_root=root,
                registry=TomlAgentRegistry(root / "agents", root),
                sessions=sessions,
                runtimes={"prompt": FakeRuntime("prompt", emit_conversation_id=False)},
                memory=FakeMemory(),
                sandbox=FakeSandbox(ready=True),
                guardrails=RegexGuardrails(),
                command_runner=SubprocessCommandRunner(),
                clock=FakeClock(),
                id_gen=FakeIdGen(),
                audit_log=JsonlAuditLog(var_dir / "audit.jsonl"),
                var_dir=var_dir,
            )

            # Active lease must block pruning.
            with self.assertRaises(WorkspaceLeaseError):
                svc.prune_worktree("worker")

            # Escaping path outside var/worktrees must fail closed.
            sessions.save_session(
                SessionRecord(
                    session_id="s-escape",
                    agent_id="worker",
                    runtime="prompt",
                    conversation_id=None,
                    title="Worker",
                    status="superseded",
                    created_at="2026-12-10T00:00:00Z",
                    updated_at="2026-12-10T00:00:00Z",
                    worktree_path=str(root),
                )
            )
            with self.assertRaises(WorkspaceLeaseError):
                svc.prune_worktree("worker", session_id="s-escape")

            # After clearing lease, prune succeeds and deletes mesh/* branch.
            sessions.save_session(
                SessionRecord(
                    session_id="s-active-lease",
                    agent_id="worker",
                    runtime="prompt",
                    conversation_id=None,
                    title="Worker",
                    status="superseded",
                    created_at="2026-12-10T00:00:00Z",
                    updated_at="2026-12-10T00:00:00Z",
                    worktree_path=str(wt_dir),
                    worktree_branch="mesh/worker-s1",
                )
            )
            pruned = svc.prune_worktree("worker", session_id="s-active-lease", delete_branch=True)
            self.assertTrue(pruned.branch_deleted)
            self.assertFalse(wt_dir.exists())
            branches = subprocess.run(["git", "-C", str(root), "branch", "--list", "mesh/worker-s1"], capture_output=True, text=True, check=True)
            self.assertEqual(branches.stdout.strip(), "")

    def test_h4_9_three_binary_mesh_human_loop_and_memory_e2e(self) -> None:
        assert BUS_BIN is not None, "Missing agent-bus/bin/agent-bus"
        assert MEMORY_BIN is not None, "Missing agent-memory/bin/agent-memory"
        _NtfyCaptureHandler.requests_log = []
        server = ThreadingHTTPServer(("127.0.0.1", 0), _NtfyCaptureHandler)
        port = server.server_address[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                _init_git_repo(root)
                script = root / "trigger.sh"
                script.write_text("#!/usr/bin/env bash\necho '[{\"alert\":\"deploy-ready\"}]'\n", encoding="utf-8")
                script.chmod(script.stat().st_mode | stat.S_IXUSR)
                _write_manifest(
                    root,
                    "release-bot",
                    """
[memory]
read_scopes = ["memory://sessions/release-bot/*", "memory://shared/*"]
write_scopes = ["memory://sessions/release-bot/*"]

[bus]
node_id = "workstation"
capabilities = ["release-bot"]
emits_allowed = ["role:human.approver"]
claim_lease_seconds = 120

[resources]
workspace_strategy = "git_worktree"
fenced_resource = "tree:demo"
lease_mode = "WRITE"
lease_ttl_seconds = 300

[loop]
tick_command = ["./trigger.sh"]
signal_mode = "nonempty_json"
on_signal = "notify"
notify_to = "role:human.approver"
""",
                )
                bus_db = root / "agents" / "var" / "bus.sqlite"
                vault = root / "vault"
                idx = root / "agents" / "var" / "mem.sqlite"
                sessions = root / "agents" / "var" / "sessions.json"
                base = [
                    str(HARNESS_BIN),
                    "--workspace-root",
                    str(root),
                    "--sessions-file",
                    str(sessions),
                    "--bus-bin",
                    str(BUS_BIN),
                    "--bus-db",
                    str(bus_db),
                    "--memory-bin",
                    str(MEMORY_BIN),
                    "--memory-vault",
                    str(vault),
                    "--memory-index",
                    str(idx),
                ]

                def cli(*args: str) -> dict:
                    proc = subprocess.run([*base, "--json", *args], capture_output=True, text=True, check=False)
                    self.assertEqual(proc.returncode, 0, f"{args}: {proc.stderr}\n{proc.stdout}")
                    return json.loads(proc.stdout)

                spawned = cli("spawn", "release-bot", "--runtime", "prompt")
                cp = cli("checkpoint", "release-bot", "--summary", "Prepared release notes e2eepsilon42", "--next", "Await approval")
                self.assertTrue(cp["handoff_id"].startswith("memory://sessions/release-bot/"))

                # Bootstrap recalls checkpoint URI from agent-memory vault; full body contains marker.
                cp_uri = cp["handoff_id"].split("#")[0]
                boot = subprocess.run([*base, "bootstrap", "release-bot", "--task", "Verify release"], capture_output=True, text=True, check=True)
                self.assertIn("## Latest Session Handoffs (agent-memory)", boot.stdout)
                self.assertIn(cp_uri, boot.stdout)
                got_cp = subprocess.run(
                    [str(MEMORY_BIN), "--vault", str(vault), "--index", str(idx), "--json", "get", "--read-scope", "memory://sessions/release-bot/*", "--", cp_uri],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertIn("e2eepsilon42", json.loads(got_cp.stdout)["body"])
                cli("archive", "release-bot", spawned["session"]["session_id"])

                # Tick -> SIGNAL published to role:human.approver; deliver via ntfy twice (idempotent); decide!
                tick = cli("tick", "release-bot")
                self.assertEqual(tick["outcome"], "SIGNAL")
                env_id = tick["reminder_id"]
                self.assertEqual(len(cli("human", "inbox")["envelopes"]), 1)

                deliv1 = cli("human", "deliver", "--backend", "ntfy", "--ntfy-url", f"http://127.0.0.1:{port}/ops")
                self.assertFalse(deliv1["deliveries"][0]["duplicate"])
                deliv2 = cli("human", "deliver", "--backend", "ntfy", "--ntfy-url", f"http://127.0.0.1:{port}/ops")
                self.assertTrue(deliv2["deliveries"][0]["duplicate"])
                self.assertEqual(len(_NtfyCaptureHandler.requests_log), 1)

                dec = cli("human", "decide", env_id, "--actor", "human:lead", "--decision", "approved", "--note", "Ship it")
                self.assertEqual(dec["decision"], "approved")
                self.assertEqual(cli("human", "inbox")["envelopes"], [])

                # Claim emitted ack/task via bus with worktree, emit completion, then prune-worktree.
                claimed = cli("claim", "release-bot", "--runtime", "prompt")
                self.assertEqual(claimed["claimed"]["envelope"]["id"], dec["ack_envelope_id"])
                wt_path = Path(claimed["claimed"]["session"]["worktree_path"])
                self.assertTrue(wt_path.is_dir())
                cli("emit", "release-bot", "--to", "role:human.approver", "--kind", "result", "--summary", "Shipped cleanly")
                pruned = cli("prune-worktree", "release-bot", "--delete-branch")
                self.assertTrue(pruned["branch_deleted"])
                self.assertFalse(wt_path.exists())
        finally:
            server.shutdown()
            server.server_close()

    def test_emit_forwards_duration_and_thinking_telemetry_to_audit_and_bus(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_manifest(
                root,
                "telemetry-bot",
                """
[sandbox]
policy = "none"

[bus]
capabilities = ["telemetry.bot"]
subscribes = ["role:telemetry.bot"]
emits_allowed = ["role:human.approver"]
""",
            )
            bus_db = root / "agents" / "var" / "bus.sqlite"
            audit_file = root / "agents" / "var" / "audit.jsonl"
            base = [
                str(HARNESS_BIN), "--workspace-root", str(root),
                "--sessions-file", str(root / "agents" / "var" / "sessions.json"),
                "--audit-file", str(audit_file),
                "--bus-bin", str(BUS_BIN), "--bus-db", str(bus_db),
            ]
            secret = "sk-ant-" + "1234567890abcdefghijklmnop"
            proc = subprocess.run(
                [
                    *base, "--json", "emit", "telemetry-bot",
                    "--to", "role:human.approver", "--kind", "result",
                    "--summary", "All checks ok",
                    "--model", "gemini-4-neon-medium",
                    "--tokens-in", "1100", "--tokens-out", "250",
                    "--duration-ms", "6789", "--thinking-tokens", "432",
                    "--cache-read-tokens", "900",
                    "--thinking-summary", f"3 steps leaked {secret}",
                    "--thinking-uri", "file://var/artifacts/t-thinking.json#sha256=deadbeef",
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            bus_list = subprocess.run(
                [str(BUS_BIN), "--db", str(bus_db), "--json", "list"],
                capture_output=True, text=True, check=True,
            )
            tel = json.loads(bus_list.stdout)["envelopes"][-1]["telemetry"]
            self.assertEqual(tel["duration_ms"], 6789)
            self.assertEqual(tel["tokens_thinking"], 432)
            self.assertEqual(tel["tokens_cache_read"], 900)
            self.assertNotIn(secret, tel["thinking_summary"])
            self.assertEqual(tel["thinking_uri"], "file://var/artifacts/t-thinking.json#sha256=deadbeef")

            audit_rows = [json.loads(ln) for ln in audit_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(audit_rows[-1]["duration_ms"], 6789)
            self.assertEqual(audit_rows[-1]["tokens_thinking"], 432)
            self.assertEqual(audit_rows[-1]["tokens_cache_read"], 900)
            self.assertNotIn(secret, audit_rows[-1]["thinking_summary"])
            self.assertEqual(audit_rows[-1]["thinking_uri"], "file://var/artifacts/t-thinking.json#sha256=deadbeef")


if __name__ == "__main__":
    unittest.main()
