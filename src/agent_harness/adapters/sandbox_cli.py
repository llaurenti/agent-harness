"""Sandbox policy, readiness check, and lifecycle adapter for agent-sandbox."""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

from agent_harness.adapters.command_runner import SubprocessCommandRunner
from agent_harness.domain import (
    AgentSpec,
    CommandResult,
    SandboxCheck,
    SpecValidationError,
    resolve_workspace_path,
)
from agent_harness.ports import CommandRunnerPort

_RUNNING_CONTAINER_RE = re.compile(r"(?i)\b(?:up|running)\b")
_CONTAINER_POLICIES: frozenset[str] = frozenset({"docker_sandbox", "container_sandbox"})


def _parse_json_dict(raw: str) -> dict[str, Any] | None:
    text = raw.strip()
    if not text:
        return None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _cmd_failure_reason(res: CommandResult) -> str:
    return (
        res.error
        or " ".join(res.stderr.strip().splitlines())
        or f"exit code {res.returncode}"
    )


class SandboxCliAdapter:
    """Checks sandbox policy compliance and drives agent-sandbox container lifecycle."""

    def __init__(
        self,
        *,
        sandbox_bin: Path | None = None,
        runner: CommandRunnerPort | None = None,
        timeout_seconds: int = 10,
        var_dir: Path | None = None,
    ) -> None:
        self._sandbox_bin = sandbox_bin
        self._runner: CommandRunnerPort = runner or SubprocessCommandRunner()
        self._timeout_seconds = timeout_seconds
        self._var_dir = var_dir

    def _resolve_binary(self, workspace_root: Path) -> Path:
        if self._sandbox_bin is not None:
            return self._sandbox_bin
        env_bin = os.environ.get("AGENT_SANDBOX_BIN")
        if env_bin:
            return Path(env_bin).expanduser().resolve()
        ws_direct = workspace_root / "agent-sandbox" / "bin" / "agent-sandbox"
        if ws_direct.is_file():
            return ws_direct
        sib_cand = (
            Path(__file__).resolve().parents[3].parent
            / "agent-sandbox"
            / "bin"
            / "agent-sandbox"
        )
        if sib_cand.is_file():
            return sib_cand
        ws_mod = workspace_root / "modules" / "agent-sandbox" / "bin" / "agent-sandbox"
        if ws_mod.is_file():
            return ws_mod
        path_hit = shutil.which("agent-sandbox")
        if path_hit:
            return Path(path_hit).resolve()
        return ws_direct

    def _resolve_effective_dir(
        self,
        spec: AgentSpec,
        workspace_root: Path,
        target_dir: Path | None,
    ) -> tuple[Path | None, str, str | None]:
        if target_dir is not None:
            raw_str = os.fspath(target_dir)
            if isinstance(raw_str, str) and "\x00" in raw_str:
                return None, str(target_dir), "Sandbox target_dir contains NUL byte."
            try:
                resolved = target_dir.resolve(strict=False)
                ws_real = workspace_root.resolve(strict=False)
                allowed = resolved.is_relative_to(ws_real)
                if not allowed and self._var_dir is not None:
                    wt_root = (self._var_dir / "worktrees").resolve(strict=False)
                    allowed = resolved.is_relative_to(wt_root)
            except (OSError, ValueError, RuntimeError) as exc:
                return None, str(target_dir), f"Invalid sandbox target_dir {target_dir!r}: {exc}"
            if not allowed:
                return (
                    None,
                    str(target_dir),
                    f"Sandbox target_dir escapes workspace and worktrees: {target_dir}",
                )
            if not resolved.is_dir():
                return (
                    None,
                    str(target_dir),
                    f"Sandbox target directory does not exist: {target_dir}",
                )
            return resolved, str(target_dir), None

        if not spec.sandbox_project_dir.strip():
            return (
                None,
                "",
                f"{spec.sandbox_policy} requires a non-empty sandbox.project_dir.",
            )
        try:
            project_dir = resolve_workspace_path(workspace_root, spec.sandbox_project_dir)
        except SpecValidationError as exc:
            return None, spec.sandbox_project_dir, str(exc)
        if not project_dir.is_dir():
            return (
                None,
                spec.sandbox_project_dir,
                f"Sandbox project directory does not exist: {spec.sandbox_project_dir}",
            )
        return project_dir, spec.sandbox_project_dir, None

    def _policy_net_flags(
        self,
        spec: AgentSpec,
        workspace_root: Path,
        effective_dir: Path,
    ) -> tuple[tuple[str, ...], str | None]:
        flags: list[str] = []
        if spec.sandbox_policy_file:
            try:
                resolved_pf = resolve_workspace_path(workspace_root, spec.sandbox_policy_file)
            except SpecValidationError as exc:
                return (), f"sandbox.policy_file: {exc}"
            if resolved_pf.is_relative_to(effective_dir):
                return (
                    (),
                    f"sandbox.policy_file must not be inside sandbox target directory: {spec.sandbox_policy_file!r}.",
                )
            if spec.sandbox_project_dir:
                try:
                    proj_dir = resolve_workspace_path(workspace_root, spec.sandbox_project_dir)
                except SpecValidationError as exc:
                    return (), f"sandbox.project_dir: {exc}"
                if resolved_pf.is_relative_to(proj_dir):
                    return (
                        (),
                        f"sandbox.policy_file must not be inside sandbox.project_dir: {spec.sandbox_policy_file!r}.",
                    )
            flags.extend(["--policy", str(resolved_pf)])
        if spec.sandbox_net:
            if spec.sandbox_net not in {"none", "allowlist"}:
                return (), f"Invalid sandbox.net: {spec.sandbox_net!r}."
            flags.extend(["--net", spec.sandbox_net])
        return tuple(flags), None

    def _check_non_container_policy(self, spec: AgentSpec) -> SandboxCheck | None:
        if spec.sandbox_policy == "none":
            return SandboxCheck(
                ready=True,
                policy="none",
                detail="No sandbox required by policy.",
            )
        if spec.sandbox_policy == "host_exception":
            if not spec.sandbox_justification.strip():
                return SandboxCheck(
                    ready=False,
                    policy="host_exception",
                    detail="host_exception requires a non-empty justification.",
                )
            return SandboxCheck(
                ready=True,
                policy="host_exception",
                detail=f"Host exception declared: {spec.sandbox_justification.strip()}",
            )
        if spec.sandbox_policy not in _CONTAINER_POLICIES:
            return SandboxCheck(
                ready=False,
                policy=spec.sandbox_policy,
                detail=f"Unsupported sandbox policy: {spec.sandbox_policy!r}.",
            )
        return None

    def _prepare_container_call(
        self,
        spec: AgentSpec,
        workspace_root: Path,
        target_dir: Path | None,
        *,
        include_policy_net: bool,
    ) -> tuple[Path | None, Path | None, str, tuple[str, ...], str | None]:
        eff_dir, label, dir_err = self._resolve_effective_dir(spec, workspace_root, target_dir)
        if dir_err or eff_dir is None:
            return None, None, label, (), dir_err or "Failed to resolve sandbox directory."

        extra_flags: tuple[str, ...] = ()
        if include_policy_net:
            extra_flags, flag_err = self._policy_net_flags(spec, workspace_root, eff_dir)
            if flag_err:
                return None, None, label, (), flag_err

        bin_path = self._resolve_binary(workspace_root)
        if not bin_path.is_file() or not os.access(bin_path, os.X_OK):
            return (
                None,
                None,
                label,
                (),
                f"agent-sandbox binary not found or not executable: {bin_path}",
            )
        return bin_path, eff_dir, label, extra_flags, None

    def check_ready(
        self,
        spec: AgentSpec,
        workspace_root: Path,
        *,
        target_dir: Path | None = None,
    ) -> SandboxCheck:
        non_container = self._check_non_container_policy(spec)
        if non_container is not None:
            return non_container

        bin_path, eff_dir, label, extra_flags, err = self._prepare_container_call(
            spec, workspace_root, target_dir, include_policy_net=True
        )
        if err or bin_path is None or eff_dir is None:
            return SandboxCheck(ready=False, policy=spec.sandbox_policy, detail=err or "Sandbox check failed.")

        cmd = (str(bin_path), "status", "-C", str(eff_dir), *extra_flags, "--json")
        res = self._runner.run(cmd, workspace_root, self._timeout_seconds)
        if res.timed_out or res.error or res.returncode != 0:
            return SandboxCheck(
                ready=False,
                policy=spec.sandbox_policy,
                detail=(
                    f"{spec.sandbox_policy} is not running or unavailable for "
                    f"{label}: {_cmd_failure_reason(res)}"
                ),
            )

        parsed = _parse_json_dict(res.stdout)
        if parsed is not None and "running" in parsed:
            running = bool(parsed.get("running"))
            attest_valid = bool(parsed.get("verify_attestation_valid"))
            if running and attest_valid:
                return SandboxCheck(
                    ready=True,
                    policy=spec.sandbox_policy,
                    detail=f"{spec.sandbox_policy} ready for {label}.",
                )
            if running and not attest_valid:
                attest_detail = str(parsed.get("verify_attestation_detail") or "").strip()
                suffix = f" ({attest_detail})" if attest_detail else ""
                return SandboxCheck(
                    ready=False,
                    policy=spec.sandbox_policy,
                    detail=(
                        f"{spec.sandbox_policy} container is running but attestation is invalid "
                        f"for {label}. Run agent-sandbox verify{suffix}."
                    ),
                )
            return SandboxCheck(
                ready=False,
                policy=spec.sandbox_policy,
                detail=f"{spec.sandbox_policy} has no running container for {label}.",
            )

        status_out = res.stdout.strip()
        if not status_out or not _RUNNING_CONTAINER_RE.search(status_out):
            return SandboxCheck(
                ready=False,
                policy=spec.sandbox_policy,
                detail=f"{spec.sandbox_policy} has no running container for {label}.",
            )
        return SandboxCheck(
            ready=True,
            policy=spec.sandbox_policy,
            detail=f"{spec.sandbox_policy} ready for {label}.",
        )

    def _run_lifecycle(
        self,
        subcommand: str,
        spec: AgentSpec,
        workspace_root: Path,
        *,
        target_dir: Path | None,
        include_policy_net: bool,
    ) -> SandboxCheck:
        non_container = self._check_non_container_policy(spec)
        if non_container is not None:
            return non_container

        bin_path, eff_dir, label, extra_flags, err = self._prepare_container_call(
            spec, workspace_root, target_dir, include_policy_net=include_policy_net
        )
        if err or bin_path is None or eff_dir is None:
            return SandboxCheck(
                ready=False,
                policy=spec.sandbox_policy,
                detail=err or f"Sandbox {subcommand} failed.",
            )

        cmd = (str(bin_path), subcommand, "-C", str(eff_dir), *extra_flags, "--json")
        res = self._runner.run(cmd, workspace_root, self._timeout_seconds)
        if res.timed_out or res.error or res.returncode != 0:
            return SandboxCheck(
                ready=False,
                policy=spec.sandbox_policy,
                detail=f"{spec.sandbox_policy} {subcommand} failed for {label}: {_cmd_failure_reason(res)}",
            )

        parsed = _parse_json_dict(res.stdout)
        if parsed is not None:
            if parsed.get("ok") is False or (subcommand == "verify" and parsed.get("verified") is False):
                detail_msg = str(
                    parsed.get("detail") or parsed.get("error") or f"{subcommand} reported failure"
                ).strip()
                return SandboxCheck(
                    ready=False,
                    policy=spec.sandbox_policy,
                    detail=f"{spec.sandbox_policy} {subcommand} failed for {label}: {detail_msg}",
                )
        return SandboxCheck(
            ready=True,
            policy=spec.sandbox_policy,
            detail=f"{spec.sandbox_policy} {subcommand} succeeded for {label}.",
        )

    def ensure_up(
        self,
        spec: AgentSpec,
        workspace_root: Path,
        *,
        target_dir: Path | None = None,
    ) -> SandboxCheck:
        return self._run_lifecycle(
            "up", spec, workspace_root, target_dir=target_dir, include_policy_net=True
        )

    def verify(
        self,
        spec: AgentSpec,
        workspace_root: Path,
        *,
        target_dir: Path | None = None,
    ) -> SandboxCheck:
        return self._run_lifecycle(
            "verify", spec, workspace_root, target_dir=target_dir, include_policy_net=True
        )

    def down(
        self,
        spec: AgentSpec,
        workspace_root: Path,
        *,
        target_dir: Path | None = None,
    ) -> SandboxCheck:
        return self._run_lifecycle(
            "down", spec, workspace_root, target_dir=target_dir, include_policy_net=False
        )

    def exec_command(
        self,
        spec: AgentSpec,
        workspace_root: Path,
        argv: tuple[str, ...],
        *,
        target_dir: Path | None = None,
        timeout_seconds: int = 300,
    ) -> CommandResult:
        if not argv:
            return CommandResult(
                argv=argv,
                returncode=None,
                stdout="",
                stderr="",
                error="exec_command requires a non-empty argv.",
            )
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, int) or timeout_seconds < 1:
            return CommandResult(
                argv=argv,
                returncode=None,
                stdout="",
                stderr="",
                error="exec_command timeout_seconds must be an integer >= 1.",
            )
        if spec.sandbox_policy not in _CONTAINER_POLICIES:
            return CommandResult(
                argv=argv,
                returncode=None,
                stdout="",
                stderr="",
                error=f"exec_command requires container_sandbox or docker_sandbox policy, got {spec.sandbox_policy!r}.",
            )
        bin_path, eff_dir, _, _, err = self._prepare_container_call(
            spec, workspace_root, target_dir, include_policy_net=False
        )
        if err or bin_path is None or eff_dir is None:
            return CommandResult(
                argv=argv,
                returncode=None,
                stdout="",
                stderr="",
                error=err or "Sandbox exec_command preparation failed.",
            )
        cmd = (
            str(bin_path),
            "exec",
            "-C",
            str(eff_dir),
            "--timeout",
            str(timeout_seconds),
            "--",
            *argv,
        )
        return self._runner.run(cmd, workspace_root, timeout_seconds)
