"""CLI subparser registration and dispatch for `agent-harness sandbox` commands."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from agent_harness.domain import (
    AgentSpec,
    CommandResult,
    SandboxCheck,
    SessionNotFoundError,
    SpecValidationError,
)
from agent_harness.ports import AgentRegistryPort, SandboxPort, SessionStorePort


def _add_common_sandbox_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("agent_id", help="Target agent identifier.")
    parser.add_argument(
        "--session",
        dest="session_id",
        default=None,
        help="Optional session ID whose worktree_path is targeted.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        dest="sub_as_json",
        help="Emit structured JSON output.",
    )


def add_sandbox_subparsers(sub: argparse._SubParsersAction[Any]) -> None:
    """Register `sandbox` subcommand tree (up, status, exec, verify, down)."""
    p_sb = sub.add_parser(
        "sandbox",
        help="Manage and inspect container sandboxes for registered agents.",
    )
    sb_sub = p_sb.add_subparsers(dest="sandbox_cmd", required=True)

    p_up = sb_sub.add_parser("up", help="Start or ensure the agent sandbox is running.")
    _add_common_sandbox_args(p_up)

    p_status = sb_sub.add_parser("status", help="Check sandbox readiness and attestation.")
    _add_common_sandbox_args(p_status)

    p_exec = sb_sub.add_parser("exec", help="Execute a command inside the agent sandbox.")
    _add_common_sandbox_args(p_exec)
    p_exec.add_argument(
        "--timeout",
        type=int,
        default=300,
        help="Command timeout in seconds (default: 300).",
    )
    p_exec.add_argument(
        "exec_argv",
        nargs=argparse.REMAINDER,
        help="Command to execute inside sandbox (pass after --).",
    )

    p_verify = sb_sub.add_parser("verify", help="Verify sandbox security invariants and attestation.")
    _add_common_sandbox_args(p_verify)

    p_down = sb_sub.add_parser("down", help="Stop and tear down the agent sandbox.")
    _add_common_sandbox_args(p_down)


def _resolve_target_dir(
    spec: AgentSpec,
    session_id: str | None,
    sessions: SessionStorePort,
) -> Path | None:
    if session_id is not None:
        rec = sessions.get_session(session_id)
        if rec is None or rec.agent_id != spec.id:
            raise SessionNotFoundError(
                f"Session {session_id!r} not found for agent {spec.id!r}."
            )
        return Path(rec.worktree_path) if rec.worktree_path else None

    with_wt = [r for r in sessions.list_sessions(agent_id=spec.id) if r.worktree_path]
    if not with_wt:
        return None
    active_wt = [r for r in with_wt if r.status == "active"]
    chosen = active_wt[-1] if active_wt else with_wt[-1]
    return Path(chosen.worktree_path) if chosen.worktree_path else None


def _emit_check(check: SandboxCheck, *, target_dir: Path | None, as_json: bool) -> int:
    if as_json:
        print(
            json.dumps(
                {
                    "ready": check.ready,
                    "policy": check.policy,
                    "detail": check.detail,
                    "target_dir": str(target_dir) if target_dir is not None else None,
                },
                indent=2,
            )
        )
    else:
        word = "READY" if check.ready else "NOT READY"
        target_note = f" target={target_dir}" if target_dir is not None else ""
        print(f"[{word}] policy={check.policy}{target_note}: {check.detail}")
    return 0 if check.ready else 2


def _emit_exec(res: CommandResult, *, target_dir: Path | None, as_json: bool) -> int:
    if as_json:
        print(
            json.dumps(
                {
                    "argv": list(res.argv),
                    "returncode": res.returncode,
                    "stdout": res.stdout,
                    "stderr": res.stderr,
                    "timed_out": res.timed_out,
                    "error": res.error,
                    "target_dir": str(target_dir) if target_dir is not None else None,
                },
                indent=2,
            )
        )
    else:
        if res.stdout:
            sys.stdout.write(res.stdout)
        if res.stderr:
            sys.stderr.write(res.stderr)
        if res.error:
            print(f"agent-harness: sandbox exec error: {res.error}", file=sys.stderr)
    return res.returncode if res.returncode is not None else 2


def _parse_exec_tail(
    args: argparse.Namespace,
    *,
    as_json: bool,
) -> tuple[str | None, int, bool, list[str]]:
    session_id: str | None = args.session_id
    timeout: int = args.timeout
    raw = list(args.exec_argv or [])
    if "--" in raw:
        sep = raw.index("--")
        pre, cmd_argv = raw[:sep], raw[sep + 1 :]
        if pre:
            opt = argparse.ArgumentParser(add_help=False, exit_on_error=False)
            opt.add_argument("--session", dest="session_id", default=None)
            opt.add_argument("--timeout", type=int, default=None)
            opt.add_argument("--json", dest="sub_as_json", action="store_true", default=False)
            try:
                parsed = opt.parse_args(pre)
            except (argparse.ArgumentError, SystemExit) as exc:
                raise SpecValidationError(
                    f"Invalid sandbox exec option(s): {' '.join(pre)}"
                ) from exc
            if parsed.session_id is not None:
                session_id = parsed.session_id
            if parsed.timeout is not None:
                timeout = parsed.timeout
            if parsed.sub_as_json:
                as_json = True
    else:
        cmd_argv = raw
    return session_id, timeout, as_json, cmd_argv


def dispatch_sandbox_command(
    args: argparse.Namespace,
    *,
    registry: AgentRegistryPort,
    sessions: SessionStorePort,
    sandbox: SandboxPort,
    workspace_root: Path,
    as_json: bool,
) -> int:
    """Dispatch `sandbox {up,status,exec,verify,down}` to SandboxPort."""
    spec = registry.get_spec(args.agent_id)
    subcmd = args.sandbox_cmd

    if subcmd == "exec":
        session_id, timeout, as_json, cmd_argv = _parse_exec_tail(args, as_json=as_json)
        target_dir = _resolve_target_dir(spec, session_id, sessions)
        if not cmd_argv:
            raise SpecValidationError("sandbox exec requires a command after --")
        res = sandbox.exec_command(
            spec,
            workspace_root,
            tuple(cmd_argv),
            target_dir=target_dir,
            timeout_seconds=timeout,
        )
        return _emit_exec(res, target_dir=target_dir, as_json=as_json)

    target_dir = _resolve_target_dir(spec, args.session_id, sessions)
    if subcmd == "up":
        check = sandbox.ensure_up(spec, workspace_root, target_dir=target_dir)
        return _emit_check(check, target_dir=target_dir, as_json=as_json)
    if subcmd == "status":
        check = sandbox.check_ready(spec, workspace_root, target_dir=target_dir)
        return _emit_check(check, target_dir=target_dir, as_json=as_json)
    if subcmd == "verify":
        check = sandbox.verify(spec, workspace_root, target_dir=target_dir)
        return _emit_check(check, target_dir=target_dir, as_json=as_json)
    if subcmd == "down":
        check = sandbox.down(spec, workspace_root, target_dir=target_dir)
        return _emit_check(check, target_dir=target_dir, as_json=as_json)
    raise SpecValidationError(f"Unknown sandbox subcommand: {subcmd!r}")
