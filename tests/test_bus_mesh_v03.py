"""TDD tests for Milestone 2 (M2-M8): v0.3 bus lifecycle, fencing, worktrees, and budget guard."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from agent_harness.adapters.audit_jsonl import JsonlAuditLog
from agent_harness.adapters.guardrails_regex import RegexGuardrails
from agent_harness.adapters.kill_switch_file import FileKillSwitchStore
from agent_harness.adapters.registry_toml import TomlAgentRegistry
from agent_harness.domain import (
    AgentSpec,
    BudgetCircuitOpenError,
    BusEnvelopeView,
    BusLeaseGrant,
    CommandResult,
    GuardrailBlockedError,
    RoutingPermissionError,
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


def _make_v03_service(
    tmp: Path,
    *,
    specs: list[AgentSpec],
    bus: FakeBus | None = None,
    cmd_result: CommandResult | None = None,
) -> tuple[HarnessService, FakeBus, FakeSessionStore, JsonlAuditLog, FakeClock]:
    chosen_bus = bus or FakeBus()
    sessions = FakeSessionStore()
    audit = JsonlAuditLog(tmp / "var" / "audit.jsonl")
    clock = FakeClock()
    svc = HarnessService(
        workspace_root=tmp,
        registry=FakeRegistry(specs),
        sessions=sessions,
        runtimes={"prompt": FakeRuntime("prompt", emit_conversation_id=False)},
        memory=FakeMemory(),
        sandbox=FakeSandbox(ready=True),
        guardrails=RegexGuardrails(),
        command_runner=FakeCommandRunner(result=cmd_result),
        clock=clock,
        id_gen=FakeIdGen(),
        default_runtime="prompt",
        kill_switch=FileKillSwitchStore(tmp / "var"),
        audit_log=audit,
        bus=chosen_bus,
        var_dir=tmp / "var",
    )
    return svc, chosen_bus, sessions, audit, clock


class TestBusMeshV03(unittest.TestCase):
    # M2: TOML manifest parsing & validation for [bus], [resources], [budget], loop.dispatch_to
    def test_m2_v03_toml_manifest_parsing_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            agent_dir = root / "agents" / "exec-ts"
            agent_dir.mkdir(parents=True)
            (agent_dir / "PLAYBOOK.md").write_text("# Executor\n", encoding="utf-8")
            (agent_dir / "agent.toml").write_text(
                """
[agent]
id = "exec-ts"
name = "TS Executor"
role = "Execute TypeScript tasks inside fenced worktrees"

[instructions]
playbook = "agents/exec-ts/PLAYBOOK.md"

[bus]
node_id = "workstation"
capabilities = ["executor", "executor.ts"]
subscribes = ["role:executor.ts", "topic:repo.tests.*"]
emits_allowed = ["role:human.approver", "topic:task.*"]
claim_lease_seconds = 180
discovery_ttl_seconds = 600

[resources]
workspace_strategy = "git_worktree"
fenced_resource = "tree:demo"
lease_mode = "WRITE"
lease_ttl_seconds = 900
required_pools = ["pool:sandbox:2"]

[budget]
max_runs_per_day = 5
max_cost_usd_per_day = 2.5

[loop]
tick_command = ["check-health"]
on_signal = "dispatch"
dispatch_to = "role:executor.ts"
""".strip()
                + "\n",
                encoding="utf-8",
            )
            reg = TomlAgentRegistry(agents_dir=root / "agents", workspace_root=root)
            spec = reg.get_spec("exec-ts")
            self.assertEqual(spec.bus_capabilities, ("executor", "executor.ts"))
            self.assertEqual(spec.workspace_strategy, "git_worktree")
            self.assertEqual(spec.required_pools, ("pool:sandbox:2",))
            self.assertEqual(spec.budget_max_runs_per_day, 5)
            self.assertEqual(spec.budget_max_cost_usd_per_day, 2.5)
            self.assertEqual(spec.loop_on_signal, "dispatch")
            self.assertEqual(spec.loop_dispatch_to, "role:executor.ts")

            # Invalid: dispatch without dispatch_to, or git_worktree with READ
            (agent_dir / "agent.toml").write_text(
                """
[agent]
id = "exec-ts"
name = "Bad"
role = "Bad"
[instructions]
playbook = "agents/exec-ts/PLAYBOOK.md"
[resources]
workspace_strategy = "git_worktree"
lease_mode = "READ"
[loop]
on_signal = "dispatch"
""".strip()
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(SpecValidationError) as ctx:
                reg.get_spec("exec-ts")
            self.assertIn("dispatch_to", str(ctx.exception))
            self.assertIn("git_worktree", str(ctx.exception))

    # M3: Rolling 24h [budget] circuit-breaker
    def test_m3_rolling_24h_budget_circuit_breaker(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / "p.md").write_text("# P\n", encoding="utf-8")
            spec = AgentSpec(
                id="capped",
                name="Capped",
                role="Test",
                playbook="p.md",
                budget_max_runs_per_day=1,
                budget_max_cost_usd_per_day=0.50,
            )
            svc, _, _, audit, clock = _make_v03_service(tmp, specs=[spec])

            # 1st spawn succeeds
            svc.spawn_agent("capped", runtime_name="prompt")
            # 2nd spawn within 24h trips max_runs_per_day fail-closed
            with self.assertRaises(BudgetCircuitOpenError):
                svc.spawn_agent("capped", runtime_name="prompt", force=True)
            self.assertTrue(
                any(ev.outcome == "BUDGET_EXCEEDED" for ev in audit.tail(agent_id="capped", limit=10))
            )

            # Advance 25 hours -> rolling window resets and spawn succeeds again
            clock.advance(minutes=25 * 60)
            res = svc.spawn_agent("capped", runtime_name="prompt", force=True)
            self.assertEqual(res.record.status, "active")

    # M4: claim_work in_place + pool acquisition & rollback on conflict
    def test_m4_claim_in_place_acquires_and_rolls_back_on_conflict(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / "p.md").write_text("# P\n", encoding="utf-8")
            spec = AgentSpec(
                id="worker",
                name="Worker",
                role="Run",
                playbook="p.md",
                workspace_strategy="in_place",
                fenced_resource="tree:app",
                required_pools=("pool:gpu:1",),
            )
            bus = FakeBus()
            env1 = BusEnvelopeView(
                id="env-001",
                seq_id=1,
                trace_id="trc-1",
                parent_id=None,
                from_actor="cell:workstation/planner",
                to="role:worker",
                kind="task",
                ttl_hops=5,
                payload_summary="Do work",
                claim_expires_at="2026-12-09T12:05:00Z",
            )
            bus.queue.append(env1)
            # Simulate workspace WRITE lease blocked -> pool slot must be released & envelope nacked!
            bus.lease_outcomes_by_resource["tree:app"] = BusLeaseGrant(
                acquired=False,
                lease_id=None,
                resource="tree:app",
                holder="cell:workstation/worker",
                mode="WRITE",
                reason="blocked_by_active_lease",
                blocking_holders=("cell:workstation/other",),
            )
            svc, bus, sessions, _, _ = _make_v03_service(tmp, specs=[spec], bus=bus)

            with self.assertRaises(WorkspaceLeaseError):
                svc.claim_work("worker")

            self.assertEqual(len(bus.released), 1)  # pool:gpu slot released on rollback
            self.assertEqual(len(bus.nacked), 1)
            self.assertEqual(bus.nacked[0][0], "env-001")
            self.assertTrue(bus.nacked[0][2])  # requeue=True
            self.assertEqual(sessions.list_sessions(), [])

            # Now unblock tree:app -> claim succeeds and binds fencing state onto SessionRecord
            bus.lease_outcomes_by_resource.pop("tree:app")
            bus.queue.append(env1)
            claimed = svc.claim_work("worker")
            assert claimed is not None
            self.assertEqual(claimed.session.claimed_envelope_id, "env-001")
            self.assertEqual(claimed.session.fencing_resource, "tree:app")
            self.assertEqual(claimed.session.fencing_epoch, 1)
            self.assertEqual(len(claimed.session.pool_lease_ids), 1)

    # M5: Cursor's Fenced-Turn Invariant (heartbeat_turn & emit_on_bus auto-nack on stale fence/claim)
    def test_m5_fenced_turn_heartbeat_and_stale_auto_nack(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / "p.md").write_text("# P\n", encoding="utf-8")
            spec = AgentSpec(
                id="worker",
                name="Worker",
                role="Run",
                playbook="p.md",
                workspace_strategy="in_place",
                fenced_resource="tree:app",
                required_pools=("pool:gpu:1",),
            )
            bus = FakeBus()
            bus.queue.append(
                BusEnvelopeView(
                    id="env-100",
                    seq_id=1,
                    trace_id="trc-1",
                    parent_id=None,
                    from_actor="cell:workstation/planner",
                    to="role:worker",
                    kind="task",
                    ttl_hops=5,
                    payload_summary="Edit code",
                    claim_expires_at="2026-12-09T12:05:00Z",
                )
            )
            svc, bus, sessions, _, _ = _make_v03_service(tmp, specs=[spec], bus=bus)
            claimed = svc.claim_work("worker")
            assert claimed is not None

            # Healthy turn-check extends claim + lease
            hb = svc.heartbeat_turn("worker")
            self.assertEqual(hb.claim_expires_at, "2026-12-09T12:30:00Z")
            self.assertEqual(hb.lease_expires_at, "2026-12-09T12:45:00Z")
            self.assertEqual(hb.fencing_epoch, 1)

            # Simulate stale WRITE lease on emit -> MUST auto-nack (NEVER ack) and clear session!
            bus.publish_error = StaleFenceOrClaimError("Stale fencing epoch 1; current is 2")
            with self.assertRaises(StaleFenceOrClaimError):
                svc.emit_on_bus(
                    "worker",
                    to="role:human.approver",
                    kind="approval_req",
                    summary="Done",
                )
            self.assertEqual(bus.acked, [])
            self.assertEqual(len(bus.nacked), 1)
            self.assertEqual(bus.nacked[0][0], "env-100")
            refreshed = sessions.get_session(claimed.session.session_id)
            assert refreshed is not None
            self.assertIsNone(refreshed.claimed_envelope_id)
            self.assertIsNone(refreshed.fencing_epoch)

    # M6: emit_on_bus enforces emits_allowed & guardrails, attaches fence, acks & logs cost
    def test_m6_emit_enforces_routing_guardrails_fencing_and_cost_audit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / "p.md").write_text("# P\n", encoding="utf-8")
            spec = AgentSpec(
                id="worker",
                name="Worker",
                role="Run",
                playbook="p.md",
                bus_emits_allowed=("role:human.approver", "topic:task.*"),
                workspace_strategy="in_place",
                fenced_resource="tree:app",
            )
            bus = FakeBus()
            bus.queue.append(
                BusEnvelopeView(
                    id="env-200",
                    seq_id=1,
                    trace_id="trc-1",
                    parent_id=None,
                    from_actor="cell:workstation/planner",
                    to="role:worker",
                    kind="task",
                    ttl_hops=5,
                    payload_summary="Work",
                    claim_expires_at="2026-12-09T12:05:00Z",
                )
            )
            svc, bus, _, audit, _ = _make_v03_service(tmp, specs=[spec], bus=bus)
            svc.claim_work("worker")

            # Blocked destination
            with self.assertRaises(RoutingPermissionError):
                svc.emit_on_bus("worker", to="role:unauthorized", kind="result", summary="nope")

            # Blocked secret by guardrails before hitting bus
            with self.assertRaises(GuardrailBlockedError):
                svc.emit_on_bus(
                    "worker",
                    to="role:human.approver",
                    kind="approval_req",
                    summary="Leaking sk-ant-1234567890abcdefghijklmnop",
                )
            self.assertEqual(bus.published, [])

            # Clean emit succeeds, attaches fencing_epoch=1 + parent_id=env-200, acks & releases
            em = svc.emit_on_bus(
                "worker",
                to="role:human.approver",
                kind="approval_req",
                summary="Tests green",
                cost_usd=0.04,
                tokens_in=1000,
                tokens_out=200,
                model="sonnet",
            )
            self.assertEqual(em.acked_envelope_id, "env-200")
            self.assertTrue(em.released_leases)
            self.assertEqual(bus.published[0].fencing_epoch, 1)
            self.assertEqual(bus.published[0].parent_id, "env-200")
            last_ev = audit.tail(agent_id="worker", limit=1)[0]
            self.assertEqual(last_ev.action, "emit")
            self.assertAlmostEqual(last_ev.cost_usd, 0.04, places=6)

    # M7: tick with loop.on_signal = "dispatch" publishes signal envelope onto BusPort
    def test_m7_tick_dispatch_publishes_signal_to_bus(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / "p.md").write_text("# P\n", encoding="utf-8")
            spec = AgentSpec(
                id="watcher",
                name="Watcher",
                role="Watch",
                playbook="p.md",
                loop_tick_command=("check",),
                loop_signal_mode="nonempty_json",
                loop_on_signal="dispatch",
                loop_dispatch_to="role:executor.ts",
            )
            svc, bus, _, _, _ = _make_v03_service(
                tmp,
                specs=[spec],
                cmd_result=CommandResult(("check",), 0, json.dumps([{"id": "sig-1"}]), ""),
            )
            res = svc.tick("watcher")
            self.assertEqual(res.outcome, "SIGNAL")
            self.assertTrue(res.notified)
            self.assertEqual(len(bus.published), 1)
            self.assertEqual(bus.published[0].to, "role:executor.ts")

    # M8: Real multi-binary E2E (bin/agent-harness <-> bin/agent-bus + real git worktree)
    def test_m8_real_multi_binary_git_worktree_e2e(self) -> None:
        if BUS_BIN is None:
            self.skipTest("agent-bus binary not installed; set AGENT_BUS_BIN or clone sibling agent-bus repo")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Initialize a real git repository for git_worktree isolation proof
            subprocess.run(["git", "init"], cwd=root, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "mesh@example.com"], cwd=root, check=True)
            subprocess.run(["git", "config", "user.name", "Mesh Test"], cwd=root, check=True)
            (root / "README.md").write_text("# Demo Repo\n", encoding="utf-8")

            agent_dir = root / "agents" / "executor-wt"
            agent_dir.mkdir(parents=True)
            (agent_dir / "PLAYBOOK.md").write_text("# Worktree Executor\n", encoding="utf-8")
            (agent_dir / "agent.toml").write_text(
                """
[agent]
id = "executor-wt"
name = "Worktree Executor"
role = "Build in isolated git worktree"

[instructions]
playbook = "agents/executor-wt/PLAYBOOK.md"

[bus]
node_id = "workstation"
capabilities = ["executor.wt"]
emits_allowed = ["role:human.approver"]
claim_lease_seconds = 300

[resources]
workspace_strategy = "git_worktree"
fenced_resource = "tree:demo"
lease_mode = "WRITE"
lease_ttl_seconds = 600
required_pools = ["pool:sandbox:1"]

[budget]
max_runs_per_day = 3
max_cost_usd_per_day = 1.0
""".strip()
                + "\n",
                encoding="utf-8",
            )
            subprocess.run(["git", "add", "."], cwd=root, check=True)
            subprocess.run(["git", "commit", "-m", "init"], cwd=root, check=True, capture_output=True)

            bus_db = root / "bus.sqlite"
            t0 = "2026-12-09T18:00:00Z"
            t1 = "2026-12-09T18:01:00Z"

            # 1. Publish a task onto real agent-bus
            pub = subprocess.run(
                [
                    str(BUS_BIN), "--db", str(bus_db), "--now", t0,
                    "publish",
                    "--from", "cell:workstation/cursor-planner",
                    "--to", "role:executor.wt",
                    "--kind", "task",
                    "--summary", "Add feature file in isolated worktree",
                    "--ttl-hops", "4",
                    "--json",
                ],
                capture_output=True, text=True, check=True,
            )
            task_env = json.loads(pub.stdout)["envelope"]
            trace_id = task_env["trace_id"]

            harness_base = [
                str(HARNESS_BIN),
                "--workspace-root", str(root),
                # Hermetic: a missing ai-memory binary must degrade to warnings, never fail.
                "--memory-bin", str(root / "nonexistent-ai-memory"),
                "--bus-bin", str(BUS_BIN),
                "--bus-db", str(bus_db),
            ]

            # 2. Claim task with --spawn --runtime prompt -> creates real git worktree & leases
            r_claim = subprocess.run(
                [*harness_base, "--now", t0, "claim", "executor-wt", "--spawn", "--runtime", "prompt", "--json"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_claim.returncode, 0, msg=r_claim.stderr)
            claimed_data = json.loads(r_claim.stdout)["claimed"]
            wt_path = Path(claimed_data["session"]["worktree_path"])
            wt_branch = claimed_data["session"]["worktree_branch"]
            self.assertTrue(wt_path.is_dir())
            self.assertEqual(claimed_data["session"]["fencing_epoch"], 1)
            self.assertEqual(len(claimed_data["session"]["pool_lease_ids"]), 1)

            # 3. Turn-check extends claim + lease cleanly
            r_tc = subprocess.run(
                [*harness_base, "--now", t1, "turn-check", "executor-wt", "--json"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_tc.returncode, 0, msg=r_tc.stderr)
            self.assertEqual(json.loads(r_tc.stdout)["fencing_epoch"], 1)

            # 4. Commit inside isolated worktree -> primary repo tree remains untouched!
            (wt_path / "feature.txt").write_text("shipped safely\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(wt_path), "add", "feature.txt"], check=True)
            subprocess.run(["git", "-C", str(wt_path), "commit", "-m", "feat: worktree change"], check=True, capture_output=True)
            self.assertFalse((root / "feature.txt").exists())

            # 5. Emit fenced approval_req -> acks task, releases all leases, logs $0.02
            r_emit = subprocess.run(
                [
                    *harness_base, "--now", t1,
                    "emit", "executor-wt",
                    "--to", "role:human.approver",
                    "--kind", "approval_req",
                    "--summary", f"Worktree branch {wt_branch} committed and verified",
                    "--cost-usd", "0.02",
                    "--tokens-in", "1500",
                    "--tokens-out", "300",
                    "--json",
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_emit.returncode, 0, msg=r_emit.stderr)
            emit_data = json.loads(r_emit.stdout)
            self.assertEqual(emit_data["acked_envelope_id"], task_env["id"])
            self.assertTrue(emit_data["released_leases"])

            # 6. Verify real SQLite WAL bus DAG & zero lingering leases + audit spend
            r_trace = subprocess.run(
                [str(BUS_BIN), "--db", str(bus_db), "--now", t1, "trace", trace_id, "--json"],
                capture_output=True, text=True, check=True,
            )
            dag = json.loads(r_trace.stdout)
            self.assertEqual(len(dag["envelopes"]), 2)
            self.assertEqual(dag["envelopes"][0]["status"], "acked")
            self.assertEqual(dag["envelopes"][1]["fencing_epoch"], 1)
            self.assertAlmostEqual(dag["total_cost_usd"], 0.02, places=6)

            r_leases = subprocess.run(
                [str(BUS_BIN), "--db", str(bus_db), "--now", t1, "lease", "list", "--json"],
                capture_output=True, text=True, check=True,
            )
            self.assertEqual(json.loads(r_leases.stdout)["leases"], [])

            r_audit = subprocess.run(
                [*harness_base, "audit", "executor-wt", "--summary", "--json"],
                capture_output=True, text=True, check=True,
            )
            self.assertAlmostEqual(json.loads(r_audit.stdout)["total_cost_usd"], 0.02, places=6)

    # Executable docs: the README example manifest must satisfy the strict registry.
    def test_readme_example_manifest_validates_strictly(self) -> None:
        readme = (MODULE_ROOT / "README.md").read_text(encoding="utf-8")
        blocks = [b for b in re.findall(r"```toml\n(.*?)```", readme, re.DOTALL) if "[agent]" in b]
        self.assertEqual(len(blocks), 1, "expected exactly one example agent manifest in README.md")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for rel in (
                "agents/release-triage/PLAYBOOK.md",
                "skills/release-notes/SKILL.md",
                "docs/architecture.md",
            ):
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                (root / rel).write_text("# placeholder\n", encoding="utf-8")
            (root / "services" / "api").mkdir(parents=True)
            (root / "agents" / "release-triage" / "agent.toml").write_text(blocks[0], encoding="utf-8")
            spec = TomlAgentRegistry(root / "agents", root).get_spec("release-triage")
        self.assertEqual(spec.id, "release-triage")
        self.assertEqual(spec.loop_on_signal, "dispatch")
        self.assertEqual(spec.workspace_strategy, "git_worktree")
        self.assertEqual(spec.budget_max_runs_per_day, 20)
        self.assertEqual(spec.budget_max_cost_usd_per_day, 5.0)


if __name__ == "__main__":
    unittest.main()
