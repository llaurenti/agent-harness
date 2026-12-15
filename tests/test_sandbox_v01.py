"""Tests for SandboxPort v0.1 contract, container_sandbox policy, and SandboxCliAdapter."""

from __future__ import annotations

import contextlib
import io
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from agent_harness import cli
from agent_harness.adapters.registry_toml import TomlAgentRegistry
from agent_harness.adapters.sandbox_cli import SandboxCliAdapter
from agent_harness.adapters.session_json import SessionJsonStore
from agent_harness.domain import (
    AgentSpec,
    CommandResult,
    HarnessError,
    SessionRecord,
    SpecValidationError,
)
from agent_harness.services import HarnessService

if __package__:
    from .fakes import (
        FakeBus,
        FakeClock,
        FakeCommandRunner,
        FakeGuardrails,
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
        FakeGuardrails,
        FakeIdGen,
        FakeMemory,
        FakeRegistry,
        FakeRuntime,
        FakeSandbox,
        FakeSessionStore,
    )


def _make_fake_bin(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


class TestSandboxV01DomainAndRegistry(unittest.TestCase):
    """Domain validation & TOML registry loading for SandboxPort v0.1 fields."""

    def _base_workspace(self, tmp: str) -> Path:
        root = Path(tmp)
        (root / "PLAYBOOK.md").write_text("# Playbook\n", encoding="utf-8")
        (root / "proj").mkdir()
        (root / "policies").mkdir()
        (root / "policies" / "sandbox.toml").write_text("net = 'none'\n", encoding="utf-8")
        return root

    def test_container_sandbox_and_docker_sandbox_alias_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._base_workspace(tmp)
            for policy in ("container_sandbox", "docker_sandbox"):
                spec = AgentSpec(
                    id="demo",
                    name="Demo",
                    role="Role",
                    playbook="PLAYBOOK.md",
                    sandbox_policy=policy,
                    sandbox_project_dir="proj",
                    sandbox_policy_file="policies/sandbox.toml",
                    sandbox_net="none",
                )
                spec.validate(root)

                missing_dir = AgentSpec(
                    id="demo",
                    name="Demo",
                    role="Role",
                    playbook="PLAYBOOK.md",
                    sandbox_policy=policy,
                    sandbox_project_dir="",
                )
                with self.assertRaises(SpecValidationError) as ctx:
                    missing_dir.validate(root)
                self.assertIn("sandbox.project_dir", str(ctx.exception))

    def test_policy_file_inside_project_dir_rejected_and_outside_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._base_workspace(tmp)
            (root / "proj" / "policy.toml").write_text("net = 'none'\n", encoding="utf-8")

            outside = AgentSpec(
                id="demo",
                name="Demo",
                role="Role",
                playbook="PLAYBOOK.md",
                sandbox_policy="container_sandbox",
                sandbox_project_dir="proj",
                sandbox_policy_file="policies/sandbox.toml",
            )
            outside.validate(root)

            inside = AgentSpec(
                id="demo",
                name="Demo",
                role="Role",
                playbook="PLAYBOOK.md",
                sandbox_policy="container_sandbox",
                sandbox_project_dir="proj",
                sandbox_policy_file="proj/policy.toml",
            )
            with self.assertRaises(SpecValidationError) as ctx:
                inside.validate(root)
            self.assertIn("sandbox.policy_file", str(ctx.exception))

            escaping = AgentSpec(
                id="demo",
                name="Demo",
                role="Role",
                playbook="PLAYBOOK.md",
                sandbox_policy="container_sandbox",
                sandbox_project_dir="proj",
                sandbox_policy_file="../outside.toml",
            )
            with self.assertRaises(SpecValidationError) as ctx_esc:
                escaping.validate(root)
            self.assertIn("sandbox.policy_file", str(ctx_esc.exception))

    def test_sandbox_net_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._base_workspace(tmp)
            for net_val in ("", "none", "allowlist"):
                AgentSpec(
                    id="demo",
                    name="Demo",
                    role="Role",
                    playbook="PLAYBOOK.md",
                    sandbox_policy="container_sandbox",
                    sandbox_project_dir="proj",
                    sandbox_net=net_val,
                ).validate(root)

            bad = AgentSpec(
                id="demo",
                name="Demo",
                role="Role",
                playbook="PLAYBOOK.md",
                sandbox_policy="container_sandbox",
                sandbox_project_dir="proj",
                sandbox_net="open",
            )
            with self.assertRaises(SpecValidationError) as ctx:
                bad.validate(root)
            self.assertIn("sandbox.net", str(ctx.exception))

    def test_registry_toml_parses_policy_file_and_net(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._base_workspace(tmp)
            agent_dir = root / "agents" / "runner"
            agent_dir.mkdir(parents=True)
            (agent_dir / "agent.toml").write_text(
                """
[agent]
id = "runner"
name = "Runner"
role = "Sandboxed executor"

[instructions]
playbook = "PLAYBOOK.md"

[sandbox]
policy = "container_sandbox"
project_dir = "proj"
policy_file = "policies/sandbox.toml"
net = "allowlist"
""".strip()
                + "\n",
                encoding="utf-8",
            )
            reg = TomlAgentRegistry(root / "agents", root)
            spec = reg.get_spec("runner")
            self.assertEqual(spec.sandbox_policy, "container_sandbox")
            self.assertEqual(spec.sandbox_project_dir, "proj")
            self.assertEqual(spec.sandbox_policy_file, "policies/sandbox.toml")
            self.assertEqual(spec.sandbox_net, "allowlist")


class TestSandboxCliAdapterV01(unittest.TestCase):
    """SandboxCliAdapter check_ready JSON attestation, lifecycle flags, and target_dir containment."""

    def _setup(self, tmp: str) -> tuple[Path, Path, AgentSpec]:
        root = Path(tmp) / "ws"
        root.mkdir()
        (root / "PLAYBOOK.md").write_text("# Playbook\n", encoding="utf-8")
        (root / "proj").mkdir()
        (root / "policies").mkdir()
        (root / "policies" / "sandbox.toml").write_text("net = 'none'\n", encoding="utf-8")
        fake_bin = _make_fake_bin(root / "bin" / "agent-sandbox")
        spec = AgentSpec(
            id="demo",
            name="Demo",
            role="Role",
            playbook="PLAYBOOK.md",
            sandbox_policy="container_sandbox",
            sandbox_project_dir="proj",
            sandbox_policy_file="policies/sandbox.toml",
            sandbox_net="none",
        )
        return root, fake_bin, spec

    def test_check_ready_json_attestation_gate_and_plain_text_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root, fake_bin, spec = self._setup(tmp)

            # 1. JSON running=True + verify_attestation_valid=True -> ready
            ok_runner = FakeCommandRunner(
                CommandResult(
                    argv=(),
                    returncode=0,
                    stdout=json.dumps({"running": True, "verify_attestation_valid": True}),
                    stderr="",
                )
            )
            adapter = SandboxCliAdapter(sandbox_bin=fake_bin, runner=ok_runner)
            chk = adapter.check_ready(spec, root)
            self.assertTrue(chk.ready)
            self.assertEqual(chk.policy, "container_sandbox")
            expected_argv = (
                str(fake_bin),
                "status",
                "-C",
                str((root / "proj").resolve()),
                "--policy",
                str((root / "policies" / "sandbox.toml").resolve()),
                "--net",
                "none",
                "--json",
            )
            self.assertEqual(ok_runner.calls[0][0], expected_argv)

            # 2. JSON running=True + verify_attestation_valid=False -> fail closed
            unverified_runner = FakeCommandRunner(
                CommandResult(
                    argv=(),
                    returncode=0,
                    stdout=json.dumps(
                        {
                            "running": True,
                            "verify_attestation_valid": False,
                            "verify_attestation_detail": "policy digest mismatch",
                        }
                    ),
                    stderr="",
                )
            )
            chk_unverified = SandboxCliAdapter(
                sandbox_bin=fake_bin, runner=unverified_runner
            ).check_ready(spec, root)
            self.assertFalse(chk_unverified.ready)
            self.assertIn("Run agent-sandbox verify", chk_unverified.detail)
            self.assertIn("policy digest mismatch", chk_unverified.detail)

            # 3. JSON running=False -> fail closed
            stopped_runner = FakeCommandRunner(
                CommandResult(
                    argv=(),
                    returncode=0,
                    stdout=json.dumps({"running": False, "verify_attestation_valid": True}),
                    stderr="",
                )
            )
            chk_stopped = SandboxCliAdapter(
                sandbox_bin=fake_bin, runner=stopped_runner
            ).check_ready(spec, root)
            self.assertFalse(chk_stopped.ready)

            # 4. Plain-text fallback
            plain_up = FakeCommandRunner(
                CommandResult(argv=(), returncode=0, stdout="NAME STATUS\nagent Up 2m\n", stderr="")
            )
            self.assertTrue(
                SandboxCliAdapter(sandbox_bin=fake_bin, runner=plain_up)
                .check_ready(spec, root)
                .ready
            )
            plain_exited = FakeCommandRunner(
                CommandResult(
                    argv=(), returncode=0, stdout="NAME STATUS\nbackup Exited (0)\n", stderr=""
                )
            )
            self.assertFalse(
                SandboxCliAdapter(sandbox_bin=fake_bin, runner=plain_exited)
                .check_ready(spec, root)
                .ready
            )

    def test_ensure_up_verify_down_and_exec_command_flags_and_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root, fake_bin, spec = self._setup(tmp)
            proj_resolved = str((root / "proj").resolve())
            policy_resolved = str((root / "policies" / "sandbox.toml").resolve())

            runner = FakeCommandRunner(
                CommandResult(argv=(), returncode=0, stdout='{"ok": true, "verified": true}', stderr="")
            )
            adapter = SandboxCliAdapter(sandbox_bin=fake_bin, runner=runner)

            self.assertTrue(adapter.ensure_up(spec, root).ready)
            self.assertEqual(
                runner.calls[-1][0],
                (
                    str(fake_bin),
                    "up",
                    "-C",
                    proj_resolved,
                    "--policy",
                    policy_resolved,
                    "--net",
                    "none",
                    "--json",
                ),
            )

            self.assertTrue(adapter.verify(spec, root).ready)
            self.assertEqual(
                runner.calls[-1][0],
                (
                    str(fake_bin),
                    "verify",
                    "-C",
                    proj_resolved,
                    "--policy",
                    policy_resolved,
                    "--net",
                    "none",
                    "--json",
                ),
            )

            self.assertTrue(adapter.down(spec, root).ready)
            self.assertEqual(
                runner.calls[-1][0],
                (str(fake_bin), "down", "-C", proj_resolved, "--json"),
            )

            exec_res = adapter.exec_command(
                spec, root, ("python3", "-m", "unittest"), timeout_seconds=45
            )
            self.assertEqual(exec_res.returncode, 0)
            self.assertEqual(
                runner.calls[-1][0],
                (
                    str(fake_bin),
                    "exec",
                    "-C",
                    proj_resolved,
                    "--timeout",
                    "45",
                    "--",
                    "python3",
                    "-m",
                    "unittest",
                ),
            )
            self.assertEqual(runner.calls[-1][2], 45)

            # Fail closed on JSON verified=false / ok=false
            fail_verify = SandboxCliAdapter(
                sandbox_bin=fake_bin,
                runner=FakeCommandRunner(
                    CommandResult(
                        argv=(),
                        returncode=0,
                        stdout='{"verified": false, "detail": "cap check failed"}',
                        stderr="",
                    )
                ),
            )
            vchk = fail_verify.verify(spec, root)
            self.assertFalse(vchk.ready)
            self.assertIn("cap check failed", vchk.detail)

            # Fail closed on empty argv or non-container policy for exec_command
            empty_exec = adapter.exec_command(spec, root, ())
            self.assertIsNone(empty_exec.returncode)
            self.assertIsNotNone(empty_exec.error)

            none_spec = AgentSpec(
                id="demo",
                name="Demo",
                role="Role",
                playbook="PLAYBOOK.md",
                sandbox_policy="none",
            )
            none_exec = adapter.exec_command(none_spec, root, ("echo", "hi"))
            self.assertIsNone(none_exec.returncode)
            self.assertIsNotNone(none_exec.error)

    def test_target_dir_containment_workspace_worktrees_and_escape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root, fake_bin, spec = self._setup(tmp)
            var_dir = Path(tmp) / "external-var"
            wt_dir = var_dir / "worktrees" / "dev-executor" / "env_123"
            wt_dir.mkdir(parents=True)
            escape_dir = Path(tmp) / "outside"
            escape_dir.mkdir()
            ws_subdir = root / "subproj"
            ws_subdir.mkdir()

            ok_runner = FakeCommandRunner(
                CommandResult(
                    argv=(),
                    returncode=0,
                    stdout=json.dumps({"running": True, "verify_attestation_valid": True}),
                    stderr="",
                )
            )
            adapter = SandboxCliAdapter(sandbox_bin=fake_bin, runner=ok_runner, var_dir=var_dir)

            # Inside workspace_root -> allowed
            self.assertTrue(adapter.check_ready(spec, root, target_dir=ws_subdir).ready)
            self.assertIn(str(ws_subdir.resolve()), ok_runner.calls[-1][0])

            # Inside var_dir/worktrees -> allowed
            self.assertTrue(adapter.check_ready(spec, root, target_dir=wt_dir).ready)
            self.assertIn(str(wt_dir.resolve()), ok_runner.calls[-1][0])

            # Outside both -> fail closed without invoking runner
            calls_before = len(ok_runner.calls)
            escaped = adapter.check_ready(spec, root, target_dir=escape_dir)
            self.assertFalse(escaped.ready)
            self.assertIn("escapes", escaped.detail)
            self.assertEqual(len(ok_runner.calls), calls_before)

            escaped_exec = adapter.exec_command(spec, root, ("ls",), target_dir=escape_dir)
            self.assertIsNone(escaped_exec.returncode)
            self.assertIsNotNone(escaped_exec.error)
            self.assertEqual(len(ok_runner.calls), calls_before)

            # Without var_dir, worktree outside workspace is rejected
            no_var_adapter = SandboxCliAdapter(sandbox_bin=fake_bin, runner=ok_runner)
            self.assertFalse(no_var_adapter.check_ready(spec, root, target_dir=wt_dir).ready)

    def test_binary_resolution_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root, _, spec = self._setup(tmp)
            ws_direct = _make_fake_bin(root / "agent-sandbox" / "bin" / "agent-sandbox")
            env_bin = _make_fake_bin(Path(tmp) / "env-bin" / "agent-sandbox")

            runner = FakeCommandRunner(
                CommandResult(
                    argv=(),
                    returncode=0,
                    stdout=json.dumps({"running": True, "verify_attestation_valid": True}),
                    stderr="",
                )
            )
            # AGENT_SANDBOX_BIN overrides workspace_root/agent-sandbox/bin/agent-sandbox
            with mock.patch.dict(os.environ, {"AGENT_SANDBOX_BIN": str(env_bin)}):
                adapter = SandboxCliAdapter(runner=runner)
                self.assertTrue(adapter.check_ready(spec, root).ready)
                self.assertEqual(runner.calls[-1][0][0], str(env_bin.resolve()))

            # Without AGENT_SANDBOX_BIN, workspace_root/agent-sandbox/bin/agent-sandbox is used
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("AGENT_SANDBOX_BIN", None)
                adapter = SandboxCliAdapter(runner=runner)
                self.assertTrue(adapter.check_ready(spec, root).ready)
                self.assertEqual(runner.calls[-1][0][0], str(ws_direct))


def _make_recording_sandbox_bin(path: Path, log_path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    script = f"""#!{sys.executable}
import json, sys
from pathlib import Path

argv = sys.argv[1:]
with Path({str(log_path)!r}).open("a", encoding="utf-8") as fh:
    fh.write(json.dumps(argv) + "\\n")

cmd = argv[0] if argv else ""
if cmd == "status":
    print(json.dumps({{"running": True, "verify_attestation_valid": True}}))
elif cmd in ("up", "verify", "down"):
    print(json.dumps({{"ok": True, "verified": True}}))
elif cmd == "exec":
    sep = argv.index("--") if "--" in argv else len(argv)
    inner = argv[sep + 1:]
    if inner and inner[0] == "echo":
        print(" ".join(inner[1:]))
    else:
        print(" ".join(inner))
sys.exit(0)
"""
    path.write_text(script, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


class TestSandboxCliSubcommands(unittest.TestCase):
    """CLI integration tests for `agent-harness sandbox {up,status,verify,down,exec}`."""

    def _setup_workspace(self, tmp: str) -> tuple[Path, Path, Path]:
        root = Path(tmp) / "ws"
        root.mkdir()
        (root / "PLAYBOOK.md").write_text("# Playbook\n", encoding="utf-8")
        (root / "proj").mkdir()
        (root / "policies").mkdir()
        (root / "policies" / "sandbox.toml").write_text("net = 'none'\n", encoding="utf-8")
        agent_dir = root / "agents" / "runner"
        agent_dir.mkdir(parents=True)
        (agent_dir / "agent.toml").write_text(
            """
[agent]
id = "runner"
name = "Runner"
role = "Sandboxed executor"

[instructions]
playbook = "PLAYBOOK.md"

[sandbox]
policy = "container_sandbox"
project_dir = "proj"
policy_file = "policies/sandbox.toml"
net = "none"
""".strip()
            + "\n",
            encoding="utf-8",
        )
        log_path = Path(tmp) / "sandbox_calls.jsonl"
        fake_bin = _make_recording_sandbox_bin(Path(tmp) / "bin" / "agent-sandbox", log_path)
        return root, fake_bin, log_path

    def _run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        out = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cli.main(argv)
        return rc, out.getvalue(), err.getvalue()

    def test_sandbox_lifecycle_and_exec_cli_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root, fake_bin, log_path = self._setup_workspace(tmp)
            proj_resolved = str((root / "proj").resolve())
            base = ["--workspace-root", str(root), "--sandbox-bin", str(fake_bin)]

            # list --json includes sandbox_policy_file and sandbox_net
            rc_list, out_list, _ = self._run_cli([*base, "list", "--json"])
            self.assertEqual(rc_list, 0)
            specs_json = json.loads(out_list)
            self.assertEqual(specs_json[0]["sandbox_policy_file"], "policies/sandbox.toml")
            self.assertEqual(specs_json[0]["sandbox_net"], "none")

            for subcmd in ("up", "status", "verify", "down"):
                rc, out, _ = self._run_cli([*base, "sandbox", subcmd, "runner", "--json"])
                self.assertEqual(rc, 0, msg=f"{subcmd} failed: {out}")
                payload = json.loads(out)
                self.assertTrue(payload["ready"])
                self.assertEqual(payload["policy"], "container_sandbox")
                self.assertIsNone(payload["target_dir"])

            rc_exec, out_exec, _ = self._run_cli(
                [*base, "sandbox", "exec", "runner", "--", "echo", "hi"]
            )
            self.assertEqual(rc_exec, 0)
            self.assertEqual(out_exec.strip(), "hi")

            rc_exec_json, out_exec_json, _ = self._run_cli(
                [*base, "sandbox", "exec", "runner", "--json", "--timeout", "42", "--", "echo", "hi"]
            )
            self.assertEqual(rc_exec_json, 0)
            exec_payload = json.loads(out_exec_json)
            self.assertEqual(exec_payload["returncode"], 0)
            self.assertEqual(exec_payload["stdout"].strip(), "hi")
            self.assertEqual(exec_payload["argv"][-3:], ["--", "echo", "hi"])

            # Empty exec command fails cleanly with exit code 2
            rc_empty, _, err_empty = self._run_cli([*base, "sandbox", "exec", "runner", "--"])
            self.assertEqual(rc_empty, 2)
            self.assertIn("sandbox exec requires a command after --", err_empty)

            calls = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(calls), 6)
            for idx, expected_sub in enumerate(("up", "status", "verify", "down")):
                self.assertEqual(calls[idx][0], expected_sub)
                self.assertEqual(calls[idx][1:3], ["-C", proj_resolved])
            self.assertEqual(calls[4][:3], ["exec", "-C", proj_resolved])
            self.assertEqual(calls[4][-3:], ["--", "echo", "hi"])
            self.assertIn("42", calls[5])

    def test_sandbox_cli_targets_session_worktree_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root, fake_bin, log_path = self._setup_workspace(tmp)
            var_dir = root / "agents" / "var"
            wt_active = var_dir / "worktrees" / "runner" / "env_active"
            wt_other = var_dir / "worktrees" / "runner" / "env_other"
            wt_active.mkdir(parents=True)
            wt_other.mkdir(parents=True)

            store = SessionJsonStore(path=var_dir / "sessions.json")
            store.save_sessions(
                [
                    SessionRecord(
                        session_id="sess-old",
                        agent_id="runner",
                        runtime="prompt",
                        conversation_id=None,
                        title="old",
                        status="archived",
                        created_at="2026-12-09T10:00:00Z",
                        updated_at="2026-12-09T10:00:00Z",
                        worktree_path=str(wt_other),
                    ),
                    SessionRecord(
                        session_id="sess-active",
                        agent_id="runner",
                        runtime="prompt",
                        conversation_id=None,
                        title="active",
                        status="active",
                        created_at="2026-12-09T11:00:00Z",
                        updated_at="2026-12-09T11:00:00Z",
                        worktree_path=str(wt_active),
                    ),
                ]
            )
            base = ["--workspace-root", str(root), "--sandbox-bin", str(fake_bin)]

            # Default selects active session's worktree_path
            rc, out, _ = self._run_cli([*base, "sandbox", "status", "runner", "--json"])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(out)["target_dir"], str(wt_active))

            # Explicit --session targets that session's worktree_path
            rc2, out2, _ = self._run_cli(
                [*base, "sandbox", "exec", "runner", "--session", "sess-old", "--", "echo", "wt"]
            )
            self.assertEqual(rc2, 0)
            self.assertEqual(out2.strip(), "wt")

            # Unknown --session returns exit code 2
            rc3, _, err3 = self._run_cli(
                [*base, "sandbox", "status", "runner", "--session", "sess-missing"]
            )
            self.assertEqual(rc3, 2)
            self.assertIn("sess-missing", err3)

            calls = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(calls[0][:3], ["status", "-C", str(wt_active.resolve())])
            self.assertEqual(calls[1][:3], ["exec", "-C", str(wt_other.resolve())])


class _FailingDownSandbox(FakeSandbox):
    def down(
        self,
        spec: AgentSpec,
        workspace_root: Path,
        *,
        target_dir: Path | None = None,
    ):
        self.down_calls.append((spec.id, target_dir))
        raise HarnessError("simulated container teardown failure")


class TestSandboxWorktreeTeardown(unittest.TestCase):
    """Best-effort sandbox.down() teardown before worktree removal in prune_worktree and fail_claim."""

    def _build(
        self,
        root: Path,
        *,
        policy: str = "container_sandbox",
        sandbox: FakeSandbox | None = None,
    ) -> tuple[HarnessService, FakeSessionStore, FakeSandbox, FakeCommandRunner, Path]:
        (root / "PLAYBOOK.md").write_text("# Playbook\n", encoding="utf-8")
        (root / "proj").mkdir(exist_ok=True)
        var_dir = root / "agents" / "var"
        var_dir.mkdir(parents=True, exist_ok=True)
        spec = AgentSpec(
            id="runner",
            name="Runner",
            role="Sandboxed executor",
            playbook="PLAYBOOK.md",
            sandbox_policy=policy,
            sandbox_project_dir="proj" if policy in {"container_sandbox", "docker_sandbox"} else "",
            sandbox_justification="local host test" if policy == "host_exception" else "",
            workspace_strategy="git_worktree",
            bus_node_id="workstation/runner",
        )
        sessions = FakeSessionStore()
        sb = sandbox or FakeSandbox()
        runner = FakeCommandRunner()
        svc = HarnessService(
            workspace_root=root,
            registry=FakeRegistry([spec]),
            sessions=sessions,
            runtimes={"prompt": FakeRuntime("prompt")},
            memory=FakeMemory(),
            sandbox=sb,
            guardrails=FakeGuardrails(),
            command_runner=runner,
            clock=FakeClock(),
            id_gen=FakeIdGen(),
            default_runtime="prompt",
            bus=FakeBus(),
            var_dir=var_dir,
        )
        return svc, sessions, sb, runner, var_dir

    def test_prune_worktree_calls_sandbox_down_and_tolerates_harness_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ws"
            root.mkdir()
            for sb_instance in (FakeSandbox(), _FailingDownSandbox()):
                svc, sessions, sb, runner, var_dir = self._build(
                    root, policy="container_sandbox", sandbox=sb_instance
                )
                wt_path = var_dir / "worktrees" / "runner" / "env_1"
                wt_path.mkdir(parents=True, exist_ok=True)
                sessions.save_session(
                    SessionRecord(
                        session_id="sess-1",
                        agent_id="runner",
                        runtime="prompt",
                        conversation_id=None,
                        title="t",
                        status="active",
                        created_at="2026-12-09T12:00:00Z",
                        updated_at="2026-12-09T12:00:00Z",
                        worktree_path=str(wt_path),
                    )
                )
                res = svc.prune_worktree("runner", session_id="sess-1")
                self.assertEqual(res.worktree_path, str(wt_path.resolve()))
                self.assertEqual(sb.down_calls, [("runner", wt_path.resolve())])
                self.assertTrue(
                    any("worktree" in call[0] and "remove" in call[0] for call in runner.calls)
                )

            # Non-container policy does not call sandbox.down()
            svc_host, sessions_host, sb_host, _, var_dir = self._build(
                root, policy="host_exception"
            )
            wt_host = var_dir / "worktrees" / "runner" / "env_host"
            wt_host.mkdir(parents=True, exist_ok=True)
            sessions_host.save_session(
                SessionRecord(
                    session_id="sess-h",
                    agent_id="runner",
                    runtime="prompt",
                    conversation_id=None,
                    title="t",
                    status="active",
                    created_at="2026-12-09T12:00:00Z",
                    updated_at="2026-12-09T12:00:00Z",
                    worktree_path=str(wt_host),
                )
            )
            svc_host.prune_worktree("runner", session_id="sess-h")
            self.assertEqual(sb_host.down_calls, [])

    def test_fail_claim_remove_worktree_calls_sandbox_down_and_tolerates_harness_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ws"
            root.mkdir()
            for sb_instance in (FakeSandbox(), _FailingDownSandbox()):
                svc, sessions, sb, runner, var_dir = self._build(
                    root, policy="docker_sandbox", sandbox=sb_instance
                )
                wt_path = var_dir / "worktrees" / "runner" / "env_fail"
                wt_path.mkdir(parents=True, exist_ok=True)
                sessions.save_session(
                    SessionRecord(
                        session_id="sess-f",
                        agent_id="runner",
                        runtime="prompt",
                        conversation_id=None,
                        title="t",
                        status="active",
                        created_at="2026-12-09T12:00:00Z",
                        updated_at="2026-12-09T12:00:00Z",
                        claimed_envelope_id="env-123",
                        worktree_path=str(wt_path),
                    )
                )
                cleared = svc.fail_claim(
                    "runner",
                    reason="test fail",
                    remove_worktree=True,
                    session_id="sess-f",
                )
                self.assertIsNone(cleared.worktree_path)
                self.assertEqual(sb.down_calls, [("runner", wt_path)])
                self.assertTrue(
                    any("worktree" in call[0] and "remove" in call[0] for call in runner.calls)
                )


if __name__ == "__main__":
    unittest.main()
