"""CLI entrypoint wiring concrete adapters to HarnessService."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from agent_harness.adapters.audit_jsonl import JsonlAuditLog
from agent_harness.adapters.bus_cli import AgentBusCliAdapter
from agent_harness.adapters.command_runner import SubprocessCommandRunner
from agent_harness.adapters.guardrails_regex import RegexGuardrails
from agent_harness.adapters.human_driver import HumanDriverAdapter
from agent_harness.adapters.kill_switch_file import FileKillSwitchStore
from agent_harness.adapters.memory_cli import AgentMemoryCliAdapter
from agent_harness.adapters.registry_toml import TomlAgentRegistry
from agent_harness.adapters.runtime_antigravity import AntigravityRuntimeAdapter
from agent_harness.adapters.runtime_prompt import PromptRuntimeAdapter
from agent_harness.adapters.sandbox_cli import SandboxCliAdapter
from agent_harness.adapters.sandbox_cli_commands import (
    add_sandbox_subparsers,
    dispatch_sandbox_command,
)
from agent_harness.adapters.session_json import SessionJsonStore
from agent_harness.domain import (
    AgentSpec,
    AuditEvent,
    BusEnvelopeView,
    GuardrailReport,
    HarnessError,
    PauseState,
    SessionRecord,
    TickResult,
    format_utc_iso,
    utc_now,
)
from agent_harness.services import HarnessService


class _SystemClock:
    def __init__(self, override: datetime | None = None) -> None:
        self._override = override

    def now(self) -> datetime:
        return self._override if self._override is not None else utc_now()


def _parse_iso_override(raw: str | None) -> datetime | None:
    if not raw:
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    from datetime import timezone as _tz

    dt = datetime.fromisoformat(text)
    return dt.replace(tzinfo=_tz.utc) if dt.tzinfo is None else dt.astimezone(_tz.utc)


class _UuidIdGen:
    def new_id(self, prefix: str) -> str:
        return f"{prefix}-{uuid.uuid4().hex[:12]}"


def _module_root() -> Path:
    # src/agent_harness/cli.py -> parents[2] == agent-harness repo root
    return Path(__file__).resolve().parents[2]


def _default_workspace_root() -> Path:
    env_root = os.environ.get("AGENT_HARNESS_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    cwd = Path.cwd().resolve()
    for candidate in (cwd, *cwd.parents):
        if (candidate / "agents").is_dir():
            return candidate
    for candidate in (cwd, *cwd.parents):
        if (candidate / ".git").exists():
            return candidate
    return cwd


def _resolve_peer_binary(
    explicit: Path | None,
    *,
    env_var: str,
    workspace_root: Path,
    tool_name: str,
) -> Path:
    if explicit is not None:
        return explicit.expanduser().resolve()
    env_val = os.environ.get(env_var)
    if env_val:
        return Path(env_val).expanduser().resolve()
    ws_candidate = workspace_root / "modules" / tool_name / "bin" / tool_name
    if ws_candidate.is_file():
        return ws_candidate
    sibling_candidate = _module_root().parent / tool_name / "bin" / tool_name
    if sibling_candidate.is_file():
        return sibling_candidate
    on_path = shutil.which(tool_name)
    if on_path:
        return Path(on_path).resolve()
    return ws_candidate


def _spec_to_dict(spec: AgentSpec) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": spec.id,
        "name": spec.name,
        "role": spec.role,
        "model_tier": spec.model_tier,
        "pin_conversation": spec.pin_conversation,
        "tags": list(spec.tags),
        "playbook": spec.playbook,
        "skills": list(spec.skills),
        "context_files": list(spec.context_files),
        "status_command": list(spec.status_command),
        "status_timeout_seconds": spec.status_timeout_seconds,
        "memory_namespace": spec.memory_namespace,
        "memory_tags": list(spec.memory_tags),
        "memory_recall_query": spec.memory_recall_query,
        "memory_recall_limit": spec.memory_recall_limit,
        "memory_read_scopes": list(spec.memory_read_scopes),
        "memory_write_scopes": list(spec.memory_write_scopes),
        "memory_rag_enabled": spec.memory_rag_enabled,
        "sandbox_policy": spec.sandbox_policy,
        "sandbox_project_dir": spec.sandbox_project_dir,
        "sandbox_policy_file": spec.sandbox_policy_file,
        "sandbox_net": spec.sandbox_net,
        "sandbox_justification": spec.sandbox_justification,
        "approval_gates": list(spec.approval_gates),
        "guardrails_file": spec.guardrails_file,
        "local_guardrails_file": spec.local_guardrails_file,
        "max_draft_sentences": spec.max_draft_sentences,
        "loop_tick_command": list(spec.loop_tick_command),
        "loop_timeout_seconds": spec.loop_timeout_seconds,
        "loop_signal_mode": spec.loop_signal_mode,
        "loop_signal_exit_codes": list(spec.loop_signal_exit_codes),
        "loop_on_signal": spec.loop_on_signal,
        "loop_notify_to": spec.loop_notify_to,
        "loop_dispatch_to": spec.loop_dispatch_to,
        "loop_dispatch_ttl_hops": spec.loop_dispatch_ttl_hops,
        "loop_dispatch_max_cost_usd": spec.loop_dispatch_max_cost_usd,
        "bus_node_id": spec.bus_node_id,
        "bus_capabilities": list(spec.bus_capabilities),
        "bus_subscribes": list(spec.bus_subscribes),
        "bus_emits_allowed": list(spec.bus_emits_allowed),
        "bus_claim_lease_seconds": spec.bus_claim_lease_seconds,
        "bus_discovery_ttl_seconds": spec.bus_discovery_ttl_seconds,
        "workspace_strategy": spec.workspace_strategy,
        "fenced_resource": spec.fenced_resource,
        "lease_mode": spec.lease_mode,
        "lease_ttl_seconds": spec.lease_ttl_seconds,
        "required_pools": list(spec.required_pools),
        "budget_max_runs_per_day": spec.budget_max_runs_per_day,
        "budget_max_cost_usd_per_day": spec.budget_max_cost_usd_per_day,
        "manifest_path": spec.manifest_path,
    }
    if spec.memory_min_bm25 is not None:
        data["memory_min_bm25"] = spec.memory_min_bm25
    if spec.memory_min_cosine is not None:
        data["memory_min_cosine"] = spec.memory_min_cosine
    return data


def _pause_to_dict(state: PauseState) -> dict[str, Any]:
    return {
        "paused": state.paused,
        "scope": state.scope,
        "agent_id": state.agent_id,
        "reason": state.reason,
        "paused_at": state.paused_at,
    }


def _audit_to_dict(ev: AuditEvent) -> dict[str, Any]:
    return {
        "schema_version": ev.schema_version,
        "timestamp": ev.timestamp,
        "agent_id": ev.agent_id,
        "action": ev.action,
        "outcome": ev.outcome,
        "duration_ms": ev.duration_ms,
        "detail": ev.detail,
        "payload_sha256": ev.payload_sha256,
        "notified": ev.notified,
        "reminder_id": ev.reminder_id,
        "cost_usd": ev.cost_usd,
        "tokens_in": ev.tokens_in,
        "tokens_out": ev.tokens_out,
        "model": ev.model,
        "injected_memory_uris": list(ev.injected_memory_uris),
    }


def _tick_to_dict(res: TickResult) -> dict[str, Any]:
    return {
        "agent_id": res.agent_id,
        "outcome": res.outcome,
        "timestamp": res.timestamp,
        "duration_ms": res.duration_ms,
        "summary": res.summary,
        "exit_code": res.exit_code,
        "payload_sha256": res.payload_sha256,
        "notified": res.notified,
        "reminder_id": res.reminder_id,
        "cost_usd": res.cost_usd,
        "tokens_in": res.tokens_in,
        "tokens_out": res.tokens_out,
        "model": res.model,
        "audit_recorded": res.audit_recorded,
        "pause_state": _pause_to_dict(res.pause_state) if res.pause_state else None,
    }


def _session_to_dict(rec: SessionRecord) -> dict[str, Any]:
    return {
        "session_id": rec.session_id,
        "agent_id": rec.agent_id,
        "runtime": rec.runtime,
        "conversation_id": rec.conversation_id,
        "title": rec.title,
        "status": rec.status,
        "created_at": rec.created_at,
        "updated_at": rec.updated_at,
        "last_checkpoint_at": rec.last_checkpoint_at,
        "last_handoff_id": rec.last_handoff_id,
        "tags": list(rec.tags),
        "claimed_envelope_id": rec.claimed_envelope_id,
        "trace_id": rec.trace_id,
        "claim_expires_at": rec.claim_expires_at,
        "fencing_resource": rec.fencing_resource,
        "fencing_epoch": rec.fencing_epoch,
        "lease_id": rec.lease_id,
        "lease_mode": rec.lease_mode,
        "lease_expires_at": rec.lease_expires_at,
        "pool_lease_ids": list(rec.pool_lease_ids),
        "worktree_path": rec.worktree_path,
        "worktree_branch": rec.worktree_branch,
    }


def _envelope_to_dict(env: BusEnvelopeView) -> dict[str, Any]:
    return {
        "id": env.id,
        "seq_id": env.seq_id,
        "trace_id": env.trace_id,
        "parent_id": env.parent_id,
        "from_actor": env.from_actor,
        "to": env.to,
        "kind": env.kind,
        "ttl_hops": env.ttl_hops,
        "payload_summary": env.payload_summary,
        "context_uris": [{"uri": u, "sha256": s} for u, s in env.context_uris],
        "status": env.status,
        "attempt_count": env.attempt_count,
        "max_attempts": env.max_attempts,
        "claim_expires_at": env.claim_expires_at,
        "fencing_resource": env.fencing_resource,
        "fencing_epoch": env.fencing_epoch,
    }


def _report_to_dict(report: GuardrailReport) -> dict[str, Any]:
    return {
        "ok": report.ok,
        "sentence_count": report.sentence_count,
        "violations": [
            {
                "severity": v.severity,
                "rule": v.rule,
                "message": v.message,
                "line": v.line,
                "snippet": v.snippet,
            }
            for v in report.violations
        ],
    }


def _add_subcommand_json_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        dest="sub_as_json",
        help="Emit structured JSON output.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-harness",
        description=(
            "Declarative agent manifests, deterministic bootstrap compilation, "
            "durable session bindings, and text guardrails."
        ),
    )
    parser.add_argument(
        "--workspace-root",
        type=Path,
        default=None,
        help="Workspace root used to resolve relative manifest paths (default: AGENT_HARNESS_ROOT or repo root).",
    )
    parser.add_argument(
        "--agents-dir",
        type=Path,
        default=None,
        help="Directory containing <agent-id>/agent.toml manifests (default: <workspace-root>/agents).",
    )
    parser.add_argument(
        "--sessions-file",
        type=Path,
        default=None,
        help="Path to durable sessions JSON file (default: <var-dir>/sessions.json).",
    )
    parser.add_argument(
        "--var-dir",
        type=Path,
        default=None,
        help="Directory for runtime state (sessions, kill switches, audit log; default: <agents-dir>/var).",
    )
    parser.add_argument(
        "--audit-file",
        type=Path,
        default=None,
        help="Path to append-only audit.jsonl (default: <var-dir>/audit.jsonl).",
    )
    parser.add_argument("--memory-bin", type=Path, default=None, help="Path to agent-memory executable (default: AGENT_MEMORY_BIN, sibling agent-memory/bin/agent-memory, or PATH).")
    parser.add_argument("--memory-vault", type=Path, default=None, help="Optional passthrough to agent-memory --vault.")
    parser.add_argument("--memory-index", type=Path, default=None, help="Optional passthrough to agent-memory --index.")
    parser.add_argument(
        "--bus-bin",
        type=Path,
        default=None,
        help="Path to agent-bus executable (default: AGENT_BUS_BIN, sibling agent-bus/bin/agent-bus, or PATH).",
    )
    parser.add_argument(
        "--bus-db",
        type=Path,
        default=None,
        help="Optional passthrough to agent-bus --db.",
    )
    parser.add_argument("--sandbox-bin", type=Path, default=None, help="Path to agent-sandbox executable (default: AGENT_SANDBOX_BIN, sibling agent-sandbox/bin/agent-sandbox, or PATH).")
    parser.add_argument(
        "--now",
        default=None,
        help="Optional UTC ISO-8601 clock override for deterministic runs.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        dest="as_json",
        help="Emit structured JSON output.",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    # list
    p_list = sub.add_parser("list", help="List registered agents.")
    _add_subcommand_json_flag(p_list)

    # bootstrap
    p_boot = sub.add_parser("bootstrap", help="Compile deterministic bootstrap prompt.")
    p_boot.add_argument("agent_id", help="Target agent identifier.")
    boot_task = p_boot.add_mutually_exclusive_group()
    boot_task.add_argument("--task", default=None, help="Initial task note text.")
    boot_task.add_argument("--task-file", type=Path, default=None, help="Read initial task note from file.")
    _add_subcommand_json_flag(p_boot)

    # spawn
    p_spawn = sub.add_parser("spawn", help="Spawn a new managed session for an agent.")
    p_spawn.add_argument("agent_id", help="Target agent identifier.")
    p_spawn.add_argument(
        "--runtime",
        choices=("antigravity", "prompt"),
        default=None,
        help="Runtime adapter to use (default: antigravity).",
    )
    p_spawn.add_argument("--model", default=None, help="Override model tier or ID.")
    p_spawn.add_argument("--title", default=None, help="Override session/conversation title.")
    spawn_task = p_spawn.add_mutually_exclusive_group()
    spawn_task.add_argument("--task", default=None, help="Initial task note text.")
    spawn_task.add_argument("--task-file", type=Path, default=None, help="Read initial task note from file.")
    p_spawn.add_argument(
        "--force",
        action="store_true",
        help="Supersede any existing active session for this agent.",
    )
    p_spawn.add_argument(
        "--no-pin",
        action="store_true",
        help="Do not pin the created conversation even if enabled in agent.toml.",
    )
    _add_subcommand_json_flag(p_spawn)

    # status
    p_status = sub.add_parser("status", help="Show stored sessions reconciled with live runtime state.")
    p_status.add_argument("agent_id", nargs="?", default=None, help="Optional agent filter.")
    _add_subcommand_json_flag(p_status)

    # archive
    p_arch = sub.add_parser("archive", help="Archive a stored session.")
    p_arch.add_argument("agent_id", help="Target agent identifier.")
    p_arch.add_argument("session_id", help="Session ID to archive.")
    _add_subcommand_json_flag(p_arch)

    # checkpoint
    p_cp = sub.add_parser("checkpoint", help="Write a secret-scrubbed session handoff to memory.")
    p_cp.add_argument("agent_id", help="Target agent identifier.")
    p_cp.add_argument("--summary", required=True, help="Handoff summary text.")
    p_cp.add_argument(
        "--next",
        dest="next_actions",
        action="append",
        nargs="+",
        default=[],
        help="Next action item(s); repeatable or space-separated.",
    )
    p_cp.add_argument("--session-id", default=None, help="Specific session ID to annotate.")
    _add_subcommand_json_flag(p_cp)

    # guard
    p_guard = sub.add_parser("guard", help="Run secret, forbidden-term, and sentence guardrails.")
    p_guard.add_argument("agent_id", help="Target agent identifier.")
    src_group = p_guard.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--file", type=Path, default=None, help="Read text from file.")
    src_group.add_argument("--text", default=None, help="Inline text to inspect.")
    src_group.add_argument("--stdin", action="store_true", help="Read text from stdin.")
    _add_subcommand_json_flag(p_guard)

    # pause
    p_pause = sub.add_parser(
        "pause", help="Activate fail-closed global (omit agent_id) or per-agent kill switch."
    )
    p_pause.add_argument(
        "agent_id",
        nargs="?",
        default=None,
        help="Agent ID to pause (omit to pause the entire workspace globally).",
    )
    p_pause.add_argument("--reason", default="", help="Reason recorded in the kill switch file.")
    _add_subcommand_json_flag(p_pause)

    # resume
    p_resume = sub.add_parser(
        "resume", help="Clear global (omit agent_id) or per-agent kill switch."
    )
    p_resume.add_argument(
        "agent_id",
        nargs="?",
        default=None,
        help="Agent ID to resume (omit to clear the global kill switch).",
    )
    _add_subcommand_json_flag(p_resume)

    # tick
    p_tick = sub.add_parser(
        "tick", help="Run a deterministic 0-token loop check with kill-switch, audit, and alerts."
    )
    p_tick.add_argument("agent_id", help="Target agent identifier.")
    _add_subcommand_json_flag(p_tick)

    # audit
    p_audit = sub.add_parser("audit", help="Show recent append-only harness audit events.")
    p_audit.add_argument("agent_id", nargs="?", default=None, help="Optional agent filter.")
    p_audit.add_argument("--limit", type=int, default=20, help="Max recent events (default: 20).")
    p_audit.add_argument(
        "--summary",
        action="store_true",
        help="Show aggregate run count, outcomes, tokens, and USD spend.",
    )
    _add_subcommand_json_flag(p_audit)

    # claim
    p_claim = sub.add_parser("claim", help="Claim a task envelope from agent-bus and acquire workspace/pool leases.")
    p_claim.add_argument("agent_id", help="Target agent identifier.")
    p_claim.add_argument("--spawn", action="store_true", help="Spawn a runtime session with the claimed envelope.")
    p_claim.add_argument("--runtime", choices=("antigravity", "prompt"), default=None, help="Runtime when --spawn is set.")
    p_claim.add_argument("--force", action="store_true", help="Supersede any existing active session.")
    _add_subcommand_json_flag(p_claim)

    # turn-check
    p_tc = sub.add_parser("turn-check", help="Heartbeat discovery, claim lease, and workspace/pool leases before a tool turn.")
    p_tc.add_argument("agent_id", help="Target agent identifier.")
    p_tc.add_argument("--session-id", default=None, help="Optional explicit session ID.")
    _add_subcommand_json_flag(p_tc)

    # emit
    p_emit = sub.add_parser("emit", help="Guardrail-check and emit a fenced causal envelope onto agent-bus.")
    p_emit.add_argument("agent_id", help="Target agent identifier.")
    p_emit.add_argument("--to", required=True, help="Destination address (cell:*, role:*, topic:*).")
    p_emit.add_argument("--kind", required=True, help="Envelope kind.")
    p_emit.add_argument("--summary", required=True, help="Short Claim-Check summary.")
    p_emit.add_argument("--uri", dest="uris", action="append", default=[], help="Context URI (optionally URI#sha256=HEX).")
    p_emit.add_argument("--cost-usd", type=float, default=0.0, help="Cost in USD for audit & trace telemetry.")
    p_emit.add_argument("--tokens-in", type=int, default=0, help="Input tokens.")
    p_emit.add_argument("--tokens-out", type=int, default=0, help="Output tokens.")
    p_emit.add_argument("--duration-ms", type=int, default=0, help="Turn wall duration in ms.")
    p_emit.add_argument("--thinking-tokens", type=int, default=0, help="Thinking tokens.")
    p_emit.add_argument("--cache-read-tokens", type=int, default=0, help="Cache-read tokens.")
    p_emit.add_argument("--thinking-summary", default="", help="Scrubbed thinking summary (<= 500 chars).")
    p_emit.add_argument("--thinking-uri", default="", help="URI to thinking trace artifact.")
    p_emit.add_argument("--model", default="", help="Model name.")
    p_emit.add_argument("--tool", dest="tools", action="append", default=[], help="Tool call name (repeatable).")
    p_emit.add_argument("--no-ack", action="store_true", help="Keep claimed envelope and leases active after emit.")
    p_emit.add_argument("--session-id", default=None, help="Optional explicit session ID.")
    _add_subcommand_json_flag(p_emit)

    p_fc = sub.add_parser("fail-claim", help="Explicitly nack an active claim and release workspace/pool leases.")
    p_fc.add_argument("agent_id", help="Target agent identifier.")
    p_fc.add_argument("--reason", default="", help="Failure reason.")
    p_fc.add_argument("--no-requeue", action="store_true", help="Send claimed envelope straight to dead_letter.")
    p_fc.add_argument("--remove-worktree", action="store_true", help="Remove isolated git worktree directory.")
    p_fc.add_argument("--session-id", default=None, help="Optional explicit session ID.")
    _add_subcommand_json_flag(p_fc)

    p_pw = sub.add_parser("prune-worktree", help="Safely remove an emitted git worktree after claim/lease release.")
    p_pw.add_argument("agent_id", help="Target agent identifier.")
    p_pw.add_argument("--session", dest="session_id", default=None, help="Optional explicit session ID.")
    p_pw.add_argument("--delete-branch", action="store_true", help="Delete the associated mesh/* branch.")
    _add_subcommand_json_flag(p_pw)

    p_human = sub.add_parser("human", help="Human-in-the-loop inbox, idempotent delivery, and approval decisions.")
    human_sub = p_human.add_subparsers(dest="human_cmd", required=True)
    p_hi = human_sub.add_parser("inbox", help="List ready approval/notification envelopes.")
    p_hi.add_argument("--role", default="human.approver", help="Target role capability (default: human.approver).")
    p_hi.add_argument("--limit", type=int, default=50, help="Max envelopes (default: 50).")
    _add_subcommand_json_flag(p_hi)

    p_hd = human_sub.add_parser("deliver", help="Idempotently deliver pending human inbox alerts.")
    p_hd.add_argument("--role", default="human.approver", help="Target role capability (default: human.approver).")
    p_hd.add_argument("--backend", choices=("outbox", "ntfy"), default="outbox", help="Delivery backend.")
    p_hd.add_argument("--ntfy-url", default="", help="ntfy topic URL when --backend ntfy.")
    p_hd.add_argument("--limit", type=int, default=50, help="Max envelopes (default: 50).")
    _add_subcommand_json_flag(p_hd)

    p_hdec = human_sub.add_parser("decide", help="Claim target envelope, publish approval_ack, and ack original.")
    p_hdec.add_argument("envelope_id", help="Target envelope ID.")
    p_hdec.add_argument("--actor", required=True, help="Human actor ID (human:<id>).")
    p_hdec.add_argument("--decision", required=True, choices=("approved", "rejected"), help="Approval decision.")
    p_hdec.add_argument("--note", required=True, help="Decision rationale.")
    p_hdec.add_argument("--to", default=None, help="Optional reply destination override.")
    p_hdec.add_argument("--role", default="human.approver", help="Fallback role capability.")
    _add_subcommand_json_flag(p_hdec)

    add_sandbox_subparsers(sub)

    return parser


def _resolve_paths(args: argparse.Namespace) -> tuple[Path, Path, Path, Path, Path]:
    ws = args.workspace_root.expanduser().resolve() if args.workspace_root is not None else _default_workspace_root()
    agents_dir = args.agents_dir.expanduser().resolve() if args.agents_dir is not None else ws / "agents"
    var_dir = args.var_dir.expanduser().resolve() if args.var_dir is not None else agents_dir / "var"
    sessions_file = args.sessions_file.expanduser().resolve() if args.sessions_file is not None else var_dir / "sessions.json"
    audit_file = args.audit_file.expanduser().resolve() if args.audit_file is not None else var_dir / "audit.jsonl"
    return ws, agents_dir, var_dir, sessions_file, audit_file


def _build_service(
    args: argparse.Namespace,
) -> tuple[HarnessService, Path, _SystemClock, tuple[TomlAgentRegistry, SessionJsonStore, SandboxCliAdapter, Path]]:
    workspace_root, agents_dir, var_dir, sessions_file, audit_file = _resolve_paths(args)
    memory_bin = _resolve_peer_binary(args.memory_bin, env_var="AGENT_MEMORY_BIN", workspace_root=workspace_root, tool_name="agent-memory")
    memory_vault = args.memory_vault.expanduser().resolve() if args.memory_vault is not None else None
    memory_index = args.memory_index.expanduser().resolve() if args.memory_index is not None else None
    bus_bin = _resolve_peer_binary(args.bus_bin, env_var="AGENT_BUS_BIN", workspace_root=workspace_root, tool_name="agent-bus")
    bus_db = args.bus_db.expanduser().resolve() if args.bus_db is not None else None
    sandbox_bin = _resolve_peer_binary(args.sandbox_bin, env_var="AGENT_SANDBOX_BIN", workspace_root=workspace_root, tool_name="agent-sandbox")
    clock = _SystemClock(_parse_iso_override(args.now))
    now_cb = (lambda: format_utc_iso(clock.now())) if args.now else None

    runner = SubprocessCommandRunner()
    registry = TomlAgentRegistry(agents_dir=agents_dir, workspace_root=workspace_root)
    sessions = SessionJsonStore(path=sessions_file)
    sandbox = SandboxCliAdapter(sandbox_bin=sandbox_bin, runner=runner, var_dir=var_dir)
    svc = HarnessService(
        workspace_root=workspace_root,
        registry=registry,
        sessions=sessions,
        runtimes={"antigravity": AntigravityRuntimeAdapter(), "prompt": PromptRuntimeAdapter()},
        memory=AgentMemoryCliAdapter(binary=memory_bin, vault_path=memory_vault, index_path=memory_index),
        sandbox=sandbox,
        guardrails=RegexGuardrails(),
        command_runner=runner,
        clock=clock,
        id_gen=_UuidIdGen(),
        default_runtime="antigravity",
        kill_switch=FileKillSwitchStore(var_dir=var_dir),
        audit_log=JsonlAuditLog(path=audit_file),
        bus=AgentBusCliAdapter(binary=bus_bin, db_path=bus_db, now_provider=now_cb, runner=runner, workspace_root=workspace_root),
        human_notifier=HumanDriverAdapter(outbox_path=var_dir / "human-outbox.jsonl", clock=clock),
        var_dir=var_dir,
    )
    return svc, var_dir, clock, (registry, sessions, sandbox, workspace_root)


def _read_task_note(task: str | None, task_file: Path | None) -> str | None:
    if task_file is not None:
        return task_file.read_text(encoding="utf-8")
    return task


def _emit_warnings(warnings: tuple[str, ...]) -> None:
    for warning in warnings:
        print(f"agent-harness: warning: {warning}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    as_json = bool(args.as_json or getattr(args, "sub_as_json", False))

    try:
        service, var_dir, clock, sb_ctx = _build_service(args)

        if args.command == "list":
            specs = service.list_agents()
            if as_json:
                print(json.dumps([_spec_to_dict(s) for s in specs], indent=2))
                return 0
            if not specs:
                print("No registered agents found.")
                return 0
            for spec in specs:
                print(
                    f"- {spec.id}: {spec.name} "
                    f"[model={spec.model_tier}, sandbox={spec.sandbox_policy}]"
                )
                print(f"  {spec.role}")
            return 0

        if args.command == "bootstrap":
            task_note = _read_task_note(args.task, args.task_file)
            compiled = service.compile_bootstrap(args.agent_id, task_note=task_note)
            if as_json:
                print(
                    json.dumps(
                        {
                            "agent_id": compiled.agent_id,
                            "compiled_at": compiled.compiled_at,
                            "prompt": compiled.prompt,
                            "warnings": list(compiled.warnings),
                        },
                        indent=2,
                    )
                )
                return 0
            _emit_warnings(compiled.warnings)
            sys.stdout.write(compiled.prompt)
            return 0

        if args.command == "spawn":
            task_note = _read_task_note(args.task, args.task_file)
            pin_override = False if args.no_pin else None
            result = service.spawn_agent(
                args.agent_id,
                runtime_name=args.runtime,
                model=args.model,
                title=args.title,
                task_note=task_note,
                force=args.force,
                pin=pin_override,
            )
            if as_json:
                print(
                    json.dumps(
                        {
                            "session": _session_to_dict(result.record),
                            "compiled_at": result.bootstrap.compiled_at,
                            "warnings": list(result.warnings),
                            "runtime_output": result.runtime_output,
                        },
                        indent=2,
                    )
                )
                return 0
            _emit_warnings(result.warnings)
            rec = result.record
            banner = (
                f"Spawned session {rec.session_id} "
                f"(agent={rec.agent_id}, runtime={rec.runtime}, "
                f"status={rec.status}, conversation_id={rec.conversation_id or 'none'})"
            )
            if result.runtime_output:
                print(banner, file=sys.stderr)
                sys.stdout.write(result.runtime_output)
            else:
                print(banner)
            return 0

        if args.command == "status":
            entries = service.status(agent_id=args.agent_id)
            if as_json:
                print(
                    json.dumps(
                        [
                            {
                                "session": _session_to_dict(e.record),
                                "runtime_state": e.runtime_state,
                                "runtime_summary": e.runtime_summary,
                                "runtime_archived": e.runtime_archived,
                                "runtime_pinned": e.runtime_pinned,
                                "warning": e.warning,
                            }
                            for e in entries
                        ],
                        indent=2,
                    )
                )
                return 0
            if not entries:
                print("No sessions recorded.")
                return 0
            for entry in entries:
                rec = entry.record
                cp = rec.last_handoff_id or "none"
                flags: list[str] = []
                if entry.runtime_pinned:
                    flags.append("pinned")
                if entry.runtime_archived:
                    flags.append("remote_archived")
                flag_note = f" flags={','.join(flags)}" if flags else ""
                print(
                    f"- {rec.session_id} [{rec.status}] agent={rec.agent_id} "
                    f"runtime={rec.runtime} conv={rec.conversation_id or 'none'} "
                    f"live={entry.runtime_state}{flag_note} last_handoff={cp}"
                )
                if entry.runtime_summary:
                    print(f"  summary: {entry.runtime_summary}")
            return 0

        if args.command == "archive":
            result = service.archive_session(args.agent_id, args.session_id)
            if as_json:
                print(
                    json.dumps(
                        {
                            "session": _session_to_dict(result.record),
                            "warnings": list(result.warnings),
                        },
                        indent=2,
                    )
                )
                return 0
            _emit_warnings(result.warnings)
            print(
                f"Archived session {result.record.session_id} "
                f"(agent={result.record.agent_id}, status={result.record.status})"
            )
            return 0

        if args.command == "checkpoint":
            next_items = [item for group in args.next_actions for item in group]
            result = service.checkpoint(args.agent_id, summary=args.summary, next_actions=next_items, session_id=args.session_id)
            if as_json:
                print(json.dumps({"agent_id": result.agent_id, "handoff_id": result.handoff_id, "checkpoint_at": result.checkpoint_at, "session_id": result.session_id, "scrubbed": result.scrubbed}, indent=2))
                return 0
            scrub_note = " (secrets scrubbed)" if result.scrubbed else ""
            sess_note = f", session={result.session_id}" if result.session_id else ""
            print(f"Saved checkpoint {result.handoff_id} (agent={result.agent_id}{sess_note}){scrub_note}")
            return 0

        if args.command == "guard":
            if args.file is not None:
                text = args.file.read_text(encoding="utf-8")
            elif args.stdin:
                stdin_buf = getattr(sys.stdin, "buffer", None)
                if stdin_buf is not None:
                    text = stdin_buf.read().decode("utf-8", errors="strict")
                else:
                    text = sys.stdin.read()
            else:
                text = args.text
            report = service.check_guardrails(args.agent_id, text)
            if as_json:
                print(json.dumps(_report_to_dict(report), indent=2))
            else:
                status_word = "PASS" if report.ok else "FAIL"
                print(
                    f"{status_word} (sentences={report.sentence_count}, "
                    f"violations={len(report.violations)})"
                )
                for v in report.violations:
                    loc = f" line {v.line}" if v.line is not None else ""
                    print(f"- [{v.severity.upper()}] {v.rule}{loc}: {v.message}")
                    if v.snippet:
                        print(f"    snippet: {v.snippet}")
            return 0 if report.ok else 2

        if args.command == "pause":
            state = service.pause(args.agent_id, reason=args.reason)
            if as_json:
                print(json.dumps(_pause_to_dict(state), indent=2))
                return 0
            target = "global workspace" if state.scope == "global" else f"agent={state.agent_id}"
            print(f"PAUSED {target} (reason={state.reason}, paused_at={state.paused_at})")
            return 0

        if args.command == "resume":
            cleared = service.resume(args.agent_id)
            if as_json:
                print(
                    json.dumps(
                        {
                            "scope": "global" if args.agent_id is None else "agent",
                            "agent_id": args.agent_id,
                            "cleared": cleared,
                        },
                        indent=2,
                    )
                )
                return 0
            target = "global workspace" if args.agent_id is None else f"agent={args.agent_id}"
            print(f"RESUMED {target} (cleared={cleared})")
            return 0

        if args.command == "tick":
            result = service.tick(args.agent_id)
            if as_json:
                print(json.dumps(_tick_to_dict(result), indent=2))
            else:
                notif = f" notified={result.reminder_id}" if result.notified else ""
                print(
                    f"[{result.outcome}] {result.agent_id} ({result.duration_ms}ms){notif}: "
                    f"{result.summary}"
                )
            return 1 if result.outcome == "ERROR" else 0

        if args.command == "audit":
            events = service.audit_tail(agent_id=args.agent_id, limit=args.limit)
            if args.summary:
                by_outcome: dict[str, int] = {}
                total_cost = 0.0
                total_in = 0
                total_out = 0
                total_ms = 0
                for ev in events:
                    by_outcome[ev.outcome] = by_outcome.get(ev.outcome, 0) + 1
                    total_cost += ev.cost_usd
                    total_in += ev.tokens_in
                    total_out += ev.tokens_out
                    total_ms += ev.duration_ms
                avg_ms = round(total_ms / len(events), 1) if events else 0.0
                summary_obj = {
                    "agent_id": args.agent_id or "all",
                    "events": len(events),
                    "outcomes": by_outcome,
                    "total_cost_usd": round(total_cost, 6),
                    "total_tokens_in": total_in,
                    "total_tokens_out": total_out,
                    "avg_duration_ms": avg_ms,
                }
                if as_json:
                    print(json.dumps(summary_obj, indent=2))
                else:
                    print(
                        f"Audit summary ({summary_obj['agent_id']}): {len(events)} event(s) | "
                        f"outcomes={by_outcome} | cost=${summary_obj['total_cost_usd']:.6f} | "
                        f"tokens={total_in}in/{total_out}out | avg={avg_ms}ms"
                    )
                return 0
            if as_json:
                print(json.dumps([_audit_to_dict(e) for e in events], indent=2))
                return 0
            if not events:
                print("No audit events recorded.")
                return 0
            for ev in events:
                notif = f" reminder={ev.reminder_id}" if ev.notified else ""
                cost_str = f" ${ev.cost_usd:.5f}" if ev.cost_usd > 0 else ""
                tok_str = (
                    f" tok={ev.tokens_in}/{ev.tokens_out}"
                    if (ev.tokens_in or ev.tokens_out)
                    else ""
                )
                print(
                    f"- {ev.timestamp} [{ev.outcome}] {ev.agent_id} {ev.action} "
                    f"({ev.duration_ms}ms{cost_str}{tok_str}){notif}: {ev.detail}"
                )
            return 0

        if args.command == "claim":
            claim_res = service.claim_work(
                args.agent_id,
                runtime_name=args.runtime,
                spawn_session=args.spawn,
                force=args.force,
            )
            if claim_res is None:
                if as_json:
                    print(json.dumps({"claimed": None}, indent=2))
                else:
                    print("No matching envelopes to claim.")
                return 0
            if as_json:
                print(
                    json.dumps(
                        {
                            "claimed": {
                                "agent_id": claim_res.agent_id,
                                "actor_id": claim_res.actor_id,
                                "session": _session_to_dict(claim_res.session),
                                "envelope": _envelope_to_dict(claim_res.envelope),
                                "spawned": claim_res.spawned,
                                "runtime_output": claim_res.runtime_output,
                                "warnings": list(claim_res.warnings),
                            }
                        },
                        indent=2,
                    )
                )
                return 0
            _emit_warnings(claim_res.warnings)
            print(
                f"Claimed {claim_res.envelope.id} for {claim_res.actor_id} "
                f"(session={claim_res.session.session_id}, lease={claim_res.session.lease_id or 'none'}, "
                f"epoch={claim_res.session.fencing_epoch}, worktree={claim_res.session.worktree_path or 'none'})"
            )
            return 0

        if args.command == "turn-check":
            hb = service.heartbeat_turn(args.agent_id, session_id=args.session_id)
            if as_json:
                print(json.dumps({"agent_id": hb.agent_id, "session_id": hb.session_id, "actor_id": hb.actor_id, "discovery_expires_at": hb.discovery_expires_at, "claim_expires_at": hb.claim_expires_at, "lease_expires_at": hb.lease_expires_at, "fencing_epoch": hb.fencing_epoch}, indent=2))
                return 0
            print(f"Turn OK {hb.actor_id} (session={hb.session_id}, claim_exp={hb.claim_expires_at or 'none'}, lease_exp={hb.lease_expires_at or 'none'}, epoch={hb.fencing_epoch})")
            return 0

        if args.command == "emit":
            parsed_uris: list[tuple[str, str]] = []
            for raw_u in args.uris:
                if "#sha256=" in raw_u:
                    u, _, d = raw_u.partition("#sha256=")
                    parsed_uris.append((u, d))
                else:
                    parsed_uris.append((raw_u, ""))
            em = service.emit_on_bus(args.agent_id, to=args.to, kind=args.kind, summary=args.summary, context_uris=parsed_uris, cost_usd=args.cost_usd, tokens_in=args.tokens_in, tokens_out=args.tokens_out, model=args.model, tool_calls=args.tools, complete_claim=not args.no_ack, session_id=args.session_id, duration_ms=args.duration_ms, tokens_thinking=args.thinking_tokens, tokens_cache_read=args.cache_read_tokens, thinking_summary=args.thinking_summary, thinking_uri=args.thinking_uri)
            if as_json:
                print(json.dumps({"agent_id": em.agent_id, "session_id": em.session_id, "actor_id": em.actor_id, "envelope": _envelope_to_dict(em.envelope), "acked_envelope_id": em.acked_envelope_id, "released_leases": em.released_leases}, indent=2))
                return 0
            print(f"Emitted {em.envelope.id} -> {em.envelope.to} (acked={em.acked_envelope_id or 'none'}, released_leases={em.released_leases})")
            return 0

        if args.command == "fail-claim":
            rec = service.fail_claim(args.agent_id, reason=args.reason, requeue=not args.no_requeue, remove_worktree=args.remove_worktree, session_id=args.session_id)
            if as_json:
                print(json.dumps({"session": _session_to_dict(rec)}, indent=2))
                return 0
            print(f"Failed claim and released leases for {rec.agent_id} (session={rec.session_id})")
            return 0

        if args.command == "prune-worktree":
            pruned = service.prune_worktree(args.agent_id, session_id=args.session_id, delete_branch=args.delete_branch)
            if as_json:
                print(json.dumps({"agent_id": pruned.agent_id, "session_id": pruned.session_id, "worktree_path": pruned.worktree_path, "worktree_branch": pruned.worktree_branch, "branch_deleted": pruned.branch_deleted}, indent=2))
                return 0
            print(f"Pruned worktree {pruned.worktree_path} (session={pruned.session_id}, branch_deleted={pruned.branch_deleted})")
            return 0

        if args.command == "human":
            if args.human_cmd == "inbox":
                envs = service.human_inbox(role=args.role, limit=args.limit)
                if as_json:
                    print(json.dumps({"envelopes": [_envelope_to_dict(e) for e in envs]}, indent=2))
                    return 0
                if not envs:
                    print("Human inbox is empty.")
                    return 0
                for e in envs:
                    print(f"- {e.id} [{e.kind}] from={e.from_actor} to={e.to}: {e.payload_summary}")
                return 0
            if args.human_cmd == "deliver":
                notifier = HumanDriverAdapter(outbox_path=var_dir / "human-outbox.jsonl", clock=clock, backend=args.backend, ntfy_url=args.ntfy_url)
                recs = service.human_deliver(role=args.role, limit=args.limit, notifier=notifier)
                if as_json:
                    print(json.dumps({"deliveries": [{"idempotency_key": r.idempotency_key, "title": r.title, "backend": r.backend, "delivered_at": r.delivered_at, "duplicate": r.duplicate} for r in recs]}, indent=2))
                    return 0
                for r in recs:
                    dup_tag = " (duplicate skipped)" if r.duplicate else ""
                    print(f"- [{r.backend}] {r.idempotency_key}{dup_tag}: {r.title}")
                return 0
            if args.human_cmd == "decide":
                dec = service.human_decide(args.envelope_id, actor=args.actor, decision=args.decision, note=args.note, to=args.to, role=args.role)
                if as_json:
                    print(json.dumps({"envelope_id": dec.envelope_id, "ack_envelope_id": dec.ack_envelope_id, "actor_id": dec.actor_id, "decision": dec.decision, "to": dec.to, "note": dec.note}, indent=2))
                    return 0
                print(f"Recorded {dec.decision} for {dec.envelope_id} -> {dec.ack_envelope_id} ({dec.to})")
                return 0

        if args.command == "sandbox":
            registry, sessions, sandbox, workspace_root = sb_ctx
            return dispatch_sandbox_command(
                args, registry=registry, sessions=sessions, sandbox=sandbox,
                workspace_root=workspace_root, as_json=as_json,
            )

        parser.error(f"Unhandled command: {args.command}")
        return 2
    except (HarnessError, OSError, UnicodeDecodeError) as exc:
        print(f"agent-harness: error: {exc}", file=sys.stderr)
        return 2
