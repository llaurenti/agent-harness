"""Safe shell=False subprocess command runner implementing CommandRunnerPort."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from agent_harness.domain import CommandResult


def _coerce_text(raw: str | bytes | None) -> str:
    if raw is None:
        return ""
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace")
    return raw


class SubprocessCommandRunner:
    """Executes argv tuples with shell=False and explicit timeout."""

    def run(
        self,
        argv: tuple[str, ...],
        cwd: Path,
        timeout_seconds: int,
    ) -> CommandResult:
        if not argv:
            return CommandResult(
                argv=argv,
                returncode=None,
                stdout="",
                stderr="",
                error="Empty command argv.",
            )

        if any("\x00" in part for part in argv):
            return CommandResult(
                argv=argv,
                returncode=None,
                stdout="",
                stderr="",
                error="Command argv contains NUL byte.",
            )

        executable = argv[0]
        if "/" in executable and not Path(executable).is_absolute():
            executable = os.path.abspath(cwd / executable)
        exec_argv = [executable, *argv[1:]]
        child_env = {
            k: v for k, v in os.environ.items() if k != "ANTIGRAVITY_CSRF_TOKEN"
        }

        try:
            proc = subprocess.run(
                exec_argv,
                cwd=str(cwd),
                env=child_env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_seconds,
                shell=False,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            return CommandResult(
                argv=argv,
                returncode=None,
                stdout=_coerce_text(exc.stdout),
                stderr=_coerce_text(exc.stderr),
                timed_out=True,
                error=f"Command timed out after {timeout_seconds}s",
            )
        except FileNotFoundError:
            return CommandResult(
                argv=argv,
                returncode=None,
                stdout="",
                stderr="",
                error=f"Executable not found: {argv[0]}",
            )
        except PermissionError as exc:
            return CommandResult(
                argv=argv,
                returncode=None,
                stdout="",
                stderr="",
                error=f"Permission denied: {exc}",
            )
        except (OSError, ValueError) as exc:
            return CommandResult(
                argv=argv,
                returncode=None,
                stdout="",
                stderr="",
                error=f"OS error: {exc}",
            )

        return CommandResult(
            argv=argv,
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )
