"""Sandbox policy and readiness check adapter for agent-sandbox."""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

from agent_harness.adapters.command_runner import SubprocessCommandRunner
from agent_harness.domain import (
    AgentSpec,
    SandboxCheck,
    SpecValidationError,
    resolve_workspace_path,
)
from agent_harness.ports import CommandRunnerPort

_RUNNING_CONTAINER_RE = re.compile(r"(?i)\b(?:up|running)\b")


class SandboxCliAdapter:
    """Checks sandbox policy compliance and docker sandbox readiness."""

    def __init__(
        self,
        *,
        sandbox_bin: Path | None = None,
        runner: CommandRunnerPort | None = None,
        timeout_seconds: int = 10,
    ) -> None:
        self._sandbox_bin = sandbox_bin
        self._runner: CommandRunnerPort = runner or SubprocessCommandRunner()
        self._timeout_seconds = timeout_seconds

    def check_ready(self, spec: AgentSpec, workspace_root: Path) -> SandboxCheck:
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

        if spec.sandbox_policy == "docker_sandbox":
            if not spec.sandbox_project_dir.strip():
                return SandboxCheck(
                    ready=False,
                    policy="docker_sandbox",
                    detail="docker_sandbox requires a non-empty sandbox.project_dir.",
                )
            try:
                project_dir = resolve_workspace_path(
                    workspace_root, spec.sandbox_project_dir
                )
            except SpecValidationError as exc:
                return SandboxCheck(
                    ready=False,
                    policy="docker_sandbox",
                    detail=str(exc),
                )
            if not project_dir.is_dir():
                return SandboxCheck(
                    ready=False,
                    policy="docker_sandbox",
                    detail=f"Sandbox project directory does not exist: {spec.sandbox_project_dir}",
                )

            if self._sandbox_bin is not None:
                bin_path = self._sandbox_bin
            else:
                env_bin = os.environ.get("AGENT_SANDBOX_BIN")
                ws_cand = workspace_root / "modules" / "agent-sandbox" / "bin" / "agent-sandbox"
                sib_cand = (
                    Path(__file__).resolve().parents[3].parent
                    / "agent-sandbox"
                    / "bin"
                    / "agent-sandbox"
                )
                path_hit = shutil.which("agent-sandbox")
                if env_bin:
                    bin_path = Path(env_bin).expanduser().resolve()
                elif ws_cand.is_file():
                    bin_path = ws_cand
                elif sib_cand.is_file():
                    bin_path = sib_cand
                elif path_hit:
                    bin_path = Path(path_hit).resolve()
                else:
                    bin_path = ws_cand
            if not bin_path.is_file() or not os.access(bin_path, os.X_OK):
                return SandboxCheck(
                    ready=False,
                    policy="docker_sandbox",
                    detail=f"agent-sandbox binary not found or not executable: {bin_path}",
                )

            res = self._runner.run(
                (str(bin_path), "status", "-C", str(project_dir)),
                workspace_root,
                self._timeout_seconds,
            )
            if res.timed_out or res.error or res.returncode != 0:
                reason = (
                    res.error
                    or " ".join(res.stderr.strip().splitlines())
                    or f"exit code {res.returncode}"
                )
                return SandboxCheck(
                    ready=False,
                    policy="docker_sandbox",
                    detail=(
                        f"docker_sandbox is not running or unavailable for "
                        f"{spec.sandbox_project_dir}: {reason}"
                    ),
                )
            status_out = res.stdout.strip()
            if not status_out or not _RUNNING_CONTAINER_RE.search(status_out):
                return SandboxCheck(
                    ready=False,
                    policy="docker_sandbox",
                    detail=(
                        f"docker_sandbox has no running container for "
                        f"{spec.sandbox_project_dir}."
                    ),
                )
            return SandboxCheck(
                ready=True,
                policy="docker_sandbox",
                detail=f"docker_sandbox ready for {spec.sandbox_project_dir}.",
            )

        return SandboxCheck(
            ready=False,
            policy=spec.sandbox_policy,
            detail=f"Unsupported sandbox policy: {spec.sandbox_policy!r}.",
        )
