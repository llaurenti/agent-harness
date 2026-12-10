"""TDD tests for two-level kill switch, append-only audit log, and deterministic 0-token tick."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

from agent_harness.adapters.audit_jsonl import JsonlAuditLog
from agent_harness.adapters.guardrails_regex import RegexGuardrails
from agent_harness.adapters.kill_switch_file import FileKillSwitchStore
from agent_harness.domain import (
    AgentSpec,
    CommandResult,
    KillSwitchError,
    SpecValidationError,
)
from agent_harness.services import HarnessService

if __package__:
    from .fakes import (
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


AI_MEMORY_BIN = _find_peer_bin("ai-memory", "AI_MEMORY_BIN")


class _RemindCapableMemory(FakeMemory):
    def __init__(self) -> None:
        super().__init__()
        self.reminders_sent: list[dict[str, object]] = []

    def remind(
        self,
        *,
        message_id: str,
        title: str,
        body: str,
        deliver_in: str,
        tags: tuple[str, ...],
        source_agent: str,
    ) -> str:
        self.reminders_sent.append(
            {
                "message_id": message_id,
                "title": title,
                "body": body,
                "deliver_in": deliver_in,
                "tags": tags,
                "source_agent": source_agent,
            }
        )
        return message_id


class TestKillSwitchAuditAndTick(unittest.TestCase):
    def _make_service(
        self,
        tmp: Path,
        *,
        specs: list[AgentSpec],
        cmd_result: CommandResult | None = None,
    ) -> tuple[HarnessService, _RemindCapableMemory, FakeCommandRunner, FileKillSwitchStore, JsonlAuditLog]:
        memory = _RemindCapableMemory()
        runner = FakeCommandRunner(result=cmd_result)
        ks = FileKillSwitchStore(tmp / "var")
        audit = JsonlAuditLog(tmp / "var" / "audit.jsonl")
        svc = HarnessService(
            workspace_root=tmp,
            registry=FakeRegistry(specs),
            sessions=FakeSessionStore(),
            runtimes={"prompt": FakeRuntime("prompt", emit_conversation_id=False)},
            memory=memory,
            sandbox=FakeSandbox(ready=True),
            guardrails=RegexGuardrails(),
            command_runner=runner,
            clock=FakeClock(),
            id_gen=FakeIdGen(),
            default_runtime="prompt",
            kill_switch=ks,
            audit_log=audit,
        )
        return svc, memory, runner, ks, audit

    def _base_spec(
        self,
        tmp: Path,
        agent_id: str,
        *,
        signal_mode: str = "exit_code",
        tick_cmd: tuple[str, ...] = ("check-tool",),
    ) -> AgentSpec:
        pb = tmp / f"{agent_id}.md"
        pb.write_text("# Playbook\n", encoding="utf-8")
        return AgentSpec(
            id=agent_id,
            name=f"Agent {agent_id}",
            role="Loop test agent",
            playbook=pb.name,
            loop_tick_command=tick_cmd,
            loop_signal_mode=signal_mode,  # type: ignore[arg-type]
        )

    def test_two_level_kill_switch_blocks_spawn_and_tick_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            spec_a = self._base_spec(tmp, "alpha")
            spec_b = self._base_spec(tmp, "beta")
            svc, memory, runner, ks, audit = self._make_service(
                tmp,
                specs=[spec_a, spec_b],
                cmd_result=CommandResult(("check-tool",), 0, "", ""),
            )

            # Per-agent pause blocks alpha only; beta continues normally.
            svc.pause("alpha", reason="Prompt regression")
            with self.assertRaises(KillSwitchError) as ctx:
                svc.spawn_agent("alpha", runtime_name="prompt")
            self.assertEqual(ctx.exception.scope, "agent")
            self.assertIn("Prompt regression", str(ctx.exception))

            tick_a = svc.tick("alpha")
            self.assertEqual(tick_a.outcome, "PAUSED")
            self.assertEqual(runner.calls, [])  # tick_command NEVER executed when paused

            tick_b = svc.tick("beta")
            self.assertEqual(tick_b.outcome, "NOOP")
            self.assertEqual(len(runner.calls), 1)
            self.assertEqual(memory.reminders_sent, [])

            # Resume alpha -> works again.
            self.assertTrue(svc.resume("alpha"))
            self.assertFalse(svc.resume("alpha"))
            self.assertEqual(svc.tick("alpha").outcome, "NOOP")

            # Global kill switch (even plain text / non-JSON) fails closed for ALL agents.
            ks.global_path.write_text("EMERGENCY STOP", encoding="utf-8")
            state = ks.check("beta")
            self.assertTrue(state.paused)
            self.assertEqual(state.scope, "global")
            self.assertIn("EMERGENCY STOP", state.reason)
            self.assertEqual(svc.tick("beta").outcome, "PAUSED")

            # Audit log captured pause, blocked spawn, ticks, and resume.
            events = audit.tail(limit=20)
            self.assertTrue(any(e.action == "spawn" and e.outcome == "PAUSED" for e in events))
            self.assertTrue(any(e.action == "tick" and e.outcome == "PAUSED" for e in events))

    def test_tick_anti_silent_failure_and_secret_scrubbing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            spec_json = self._base_spec(tmp, "json-loop", signal_mode="nonempty_json")
            spec_exit = self._base_spec(tmp, "exit-loop", signal_mode="exit_code")

            # 1. nonempty_json with [] -> NOOP, 0 notifications
            svc, mem, _, _, _ = self._make_service(
                tmp,
                specs=[spec_json],
                cmd_result=CommandResult(("check-tool",), 0, "[]\n", ""),
            )
            res = svc.tick("json-loop")
            self.assertEqual(res.outcome, "NOOP")
            self.assertFalse(res.notified)
            self.assertEqual(mem.reminders_sent, [])

            # 2. nonempty_json with item containing secret -> SIGNAL, scrubbed everywhere!
            secret = "sk-proj-SECRETLOOPTOKEN1234567890"
            svc2, mem2, _, _, audit2 = self._make_service(
                tmp,
                specs=[spec_json],
                cmd_result=CommandResult(
                    ("check-tool",),
                    0,
                    json.dumps([{"id": "item-1", "raw": secret}]),
                    "",
                ),
            )
            res2 = svc2.tick("json-loop")
            self.assertEqual(res2.outcome, "SIGNAL")
            self.assertTrue(res2.notified)
            self.assertEqual(res2.reminder_id, "tick-json-loop-signal")
            self.assertEqual(len(mem2.reminders_sent), 1)
            self.assertNotIn(secret, str(mem2.reminders_sent[0]["body"]))
            self.assertNotIn(secret, audit2.path.read_text(encoding="utf-8"))

            # 3. nonempty_json with garbage stdout -> ERROR (never silent NOOP!)
            svc3, mem3, _, _, _ = self._make_service(
                tmp,
                specs=[spec_json],
                cmd_result=CommandResult(("check-tool",), 0, "not-json", ""),
            )
            res3 = svc3.tick("json-loop")
            self.assertEqual(res3.outcome, "ERROR")
            self.assertTrue(res3.notified)
            self.assertEqual(res3.reminder_id, "tick-json-loop-error")
            self.assertEqual(len(mem3.reminders_sent), 1)

            # 4. exit_code mode: 10 -> SIGNAL, 1 -> ERROR, timeout -> ERROR
            svc4, mem4, _, _, _ = self._make_service(
                tmp,
                specs=[spec_exit],
                cmd_result=CommandResult(("check-tool",), 10, "5xx spike detected", ""),
            )
            res4 = svc4.tick("exit-loop")
            self.assertEqual(res4.outcome, "SIGNAL")
            self.assertTrue(res4.notified)

            svc5, mem5, _, _, _ = self._make_service(
                tmp,
                specs=[spec_exit],
                cmd_result=CommandResult(("check-tool",), None, "", "", timed_out=True),
            )
            res5 = svc5.tick("exit-loop")
            self.assertEqual(res5.outcome, "ERROR")
            self.assertTrue(res5.notified)

    def test_tick_without_loop_command_raises_validation_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            spec = self._base_spec(tmp, "no-loop", tick_cmd=())
            svc, _, _, _, _ = self._make_service(tmp, specs=[spec])
            with self.assertRaises(SpecValidationError):
                svc.tick("no-loop")

    def test_cli_pause_resume_tick_and_audit_end_to_end_workspace_agnostic(self) -> None:
        if AI_MEMORY_BIN is None:
            self.skipTest("ai-memory binary not installed; set AI_MEMORY_BIN or clone sibling ai-memory repo")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            agent_dir = root / "agents" / "watchdog-demo"
            agent_dir.mkdir(parents=True)
            (agent_dir / "PLAYBOOK.md").write_text("# Watchdog\n", encoding="utf-8")
            script = root / "check.sh"
            script.write_text(
                "#!/usr/bin/env bash\n"
                "if [ -f \"$PWD/trigger\" ]; then printf '[{\"alert\": \"5xx\"}]\\n'; else printf '[]\\n'; fi\n",
                encoding="utf-8",
            )
            script.chmod(script.stat().st_mode | stat.S_IXUSR)
            (agent_dir / "agent.toml").write_text(
                """
[agent]
id = "watchdog-demo"
name = "Watchdog Demo"
role = "Check service health"

[instructions]
playbook = "agents/watchdog-demo/PLAYBOOK.md"

[loop]
tick_command = ["./check.sh"]
timeout_seconds = 5
signal_mode = "nonempty_json"
signal_exit_codes = [10]
on_signal = "notify"
remind_in = "0m"
""".strip()
                + "\n",
                encoding="utf-8",
            )

            mem_dir = root / "mem"
            mem_db = root / "mem.sqlite"
            base = [
                str(HARNESS_BIN),
                "--workspace-root",
                str(root),
                "--memory-bin",
                str(AI_MEMORY_BIN),
                "--memory-dir",
                str(mem_dir),
                "--memory-db",
                str(mem_db),
            ]

            # NOOP tick
            r1 = subprocess.run([*base, "tick", "watchdog-demo", "--json"], text=True, capture_output=True)
            self.assertEqual(r1.returncode, 0, r1.stderr)
            self.assertEqual(json.loads(r1.stdout)["outcome"], "NOOP")

            # SIGNAL tick -> creates 1 idempotent reminder in isolated ai-memory
            (root / "trigger").write_text("1", encoding="utf-8")
            r2 = subprocess.run([*base, "tick", "watchdog-demo", "--json"], text=True, capture_output=True)
            self.assertEqual(r2.returncode, 0, r2.stderr)
            d2 = json.loads(r2.stdout)
            self.assertEqual(d2["outcome"], "SIGNAL")
            self.assertTrue(d2["notified"])
            self.assertEqual(d2["reminder_id"], "tick-watchdog-demo-signal")
            self.assertTrue((mem_dir / "reminders" / "tick-watchdog-demo-signal.md").exists())

            # Pause agent -> spawn exits 2, tick returns PAUSED
            r3 = subprocess.run(
                [*base, "pause", "watchdog-demo", "--reason", "Maintenance"],
                text=True,
                capture_output=True,
            )
            self.assertEqual(r3.returncode, 0, r3.stderr)
            r4 = subprocess.run(
                [*base, "spawn", "watchdog-demo", "--runtime", "prompt"],
                text=True,
                capture_output=True,
            )
            self.assertEqual(r4.returncode, 2)
            r5 = subprocess.run([*base, "tick", "watchdog-demo", "--json"], text=True, capture_output=True)
            self.assertEqual(r5.returncode, 0)
            self.assertEqual(json.loads(r5.stdout)["outcome"], "PAUSED")

            # Resume & audit tail + summary
            r6 = subprocess.run([*base, "resume", "watchdog-demo"], text=True, capture_output=True)
            self.assertEqual(r6.returncode, 0, r6.stderr)
            r7 = subprocess.run([*base, "audit", "watchdog-demo", "--json"], text=True, capture_output=True)
            self.assertEqual(r7.returncode, 0, r7.stderr)
            audit_rows = json.loads(r7.stdout)
            self.assertGreaterEqual(len(audit_rows), 5)

            r8 = subprocess.run(
                [*base, "audit", "watchdog-demo", "--summary", "--json"],
                text=True,
                capture_output=True,
            )
            self.assertEqual(r8.returncode, 0, r8.stderr)
            summary = json.loads(r8.stdout)
            self.assertEqual(summary["agent_id"], "watchdog-demo")
            self.assertGreaterEqual(summary["events"], 5)
            self.assertEqual(summary["total_cost_usd"], 0.0)

    def test_tick_parses_structured_signals_errors_and_cost_telemetry(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            spec = self._base_spec(tmp, "discovery", signal_mode="nonempty_json")
            payload = {
                "signals": [{"id": "job-1", "title": "Senior SWE"}],
                "errors": [],
                "metrics": {
                    "model": "jd-triage-3b:latest",
                    "tokens_in": 1200,
                    "tokens_out": 150,
                    "cost_usd": 0.00125,
                },
            }
            svc, mem, _, _, audit = self._make_service(
                tmp,
                specs=[spec],
                cmd_result=CommandResult(("check-tool",), 0, json.dumps(payload), ""),
            )
            res = svc.tick("discovery")
            self.assertEqual(res.outcome, "SIGNAL")
            self.assertTrue(res.notified)
            self.assertEqual(res.tokens_in, 1200)
            self.assertEqual(res.tokens_out, 150)
            self.assertAlmostEqual(res.cost_usd, 0.00125, places=6)
            self.assertEqual(res.model, "jd-triage-3b:latest")

            ev = audit.tail(agent_id="discovery", limit=1)[0]
            self.assertAlmostEqual(ev.cost_usd, 0.00125, places=6)
            self.assertEqual(ev.tokens_in, 1200)
            self.assertEqual(ev.model, "jd-triage-3b:latest")

            # Structured errors even on exit 0 must fail closed as ERROR
            err_payload = {"signals": [], "errors": ["zero_raw_drift: source 'remoteok' returned 0"]}
            svc2, _, _, _, _ = self._make_service(
                tmp,
                specs=[spec],
                cmd_result=CommandResult(("check-tool",), 0, json.dumps(err_payload), ""),
            )
            res2 = svc2.tick("discovery")
            self.assertEqual(res2.outcome, "ERROR")
            self.assertTrue(res2.notified)


if __name__ == "__main__":
    unittest.main()
