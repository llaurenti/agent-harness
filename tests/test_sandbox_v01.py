"""Tests for SandboxPort v0.1 contract, container_sandbox policy, and SandboxCliAdapter."""

from __future__ import annotations

import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from agent_harness.adapters.registry_toml import TomlAgentRegistry
from agent_harness.adapters.sandbox_cli import SandboxCliAdapter
from agent_harness.domain import AgentSpec, CommandResult, SpecValidationError

if __package__:
    from .fakes import FakeCommandRunner
else:
    from fakes import FakeCommandRunner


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


if __name__ == "__main__":
    unittest.main()
