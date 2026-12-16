"""Thin deterministic application service implementing all agent-harness use cases."""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import timedelta, timezone
from pathlib import Path
from typing import Literal

from agent_harness.domain import (
    BUS_TOKEN_RE,
    ActiveSessionExistsError,
    AgentSpec,
    ArchiveResult,
    AuditEvent,
    BudgetCircuitOpenError,
    BusEnvelopeView,
    CheckpointResult,
    ClaimWorkResult,
    CompiledBootstrap,
    EmitResult,
    GuardrailBlockedError,
    GuardrailReport,
    HarnessError,
    HumanDecisionResult,
    HumanDeliveryRecord,
    KillSwitchError,
    PauseState,
    PruneWorktreeResult,
    RoutingPermissionError,
    RuntimeAdapterError,
    SandboxPolicyError,
    SessionNotFoundError,
    SessionRecord,
    SessionStatusEntry,
    SpawnResult,
    SpecValidationError,
    StaleFenceOrClaimError,
    TickOutcome,
    TickResult,
    TurnHeartbeatResult,
    WorkspaceLeaseError,
    format_utc_iso,
    parse_pool_spec,
    resolve_workspace_path,
)
from agent_harness.memory_telemetry import collect_injected_uris, record_injected_best_effort
from agent_harness.ports import (
    AgentRegistryPort,
    AuditLogPort,
    BusPort,
    ClockPort,
    CommandRunnerPort,
    GuardrailPort,
    HumanNotifierPort,
    IdGenPort,
    KillSwitchPort,
    MemoryPort,
    RuntimePort,
    SandboxPort,
    SessionStorePort,
)


_SAFE_NOTE_ID_RE = re.compile(r"[^a-z0-9_-]+")


def _short_reason(message: str, *, max_len: int = 120) -> str:
    single = " ".join(message.strip().splitlines())
    if len(single) <= max_len:
        return single
    return single[: max_len - 3].rstrip() + "..."


def _dedupe_tags(items: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    result: list[str] = []
    for raw in items:
        tag = raw.strip()
        if tag and tag not in seen:
            seen.add(tag)
            result.append(tag)
    return tuple(result)


class HarnessService:
    """Core use cases coordinating agent registry, sessions, runtimes, memory, and guardrails."""

    def __init__(
        self,
        *,
        workspace_root: Path,
        registry: AgentRegistryPort,
        sessions: SessionStorePort,
        runtimes: Mapping[str, RuntimePort],
        memory: MemoryPort,
        sandbox: SandboxPort,
        guardrails: GuardrailPort,
        command_runner: CommandRunnerPort,
        clock: ClockPort,
        id_gen: IdGenPort,
        default_runtime: str = "antigravity",
        kill_switch: KillSwitchPort | None = None,
        audit_log: AuditLogPort | None = None,
        bus: BusPort | None = None,
        human_notifier: HumanNotifierPort | None = None,
        var_dir: Path | None = None,
    ) -> None:
        self._workspace_root = workspace_root
        self._registry = registry
        self._sessions = sessions
        self._runtimes = dict(runtimes)
        self._memory = memory
        self._sandbox = sandbox
        self._guardrails = guardrails
        self._command_runner = command_runner
        self._clock = clock
        self._id_gen = id_gen
        self._default_runtime = default_runtime
        self._kill_switch = kill_switch
        self._audit_log = audit_log
        self._bus = bus
        self._human_notifier = human_notifier
        self._var_dir = var_dir or (workspace_root / "agents" / "var")

    @staticmethod
    def _actor_id(spec: AgentSpec) -> str:
        return f"cell:{spec.bus_node_id}/{spec.id}"

    @staticmethod
    def _dest_allowed(to: str, allowed: tuple[str, ...]) -> bool:
        if not allowed:
            return True
        for pattern in allowed:
            if pattern.endswith("*"):
                if to.startswith(pattern[:-1]):
                    return True
            elif to == pattern:
                return True
        return False

    def _require_bus(self) -> BusPort:
        if self._bus is None:
            raise HarnessError("BusPort is not configured on HarnessService.")
        return self._bus

    def _enforce_budget(self, spec: AgentSpec, *, action: str) -> None:
        if (
            spec.budget_max_runs_per_day is None
            and spec.budget_max_cost_usd_per_day is None
        ):
            return
        if self._audit_log is None:
            return
        now = self._clock.now()
        now_iso = format_utc_iso(now)
        cutoff_iso = format_utc_iso(now - timedelta(hours=24))
        events = [
            ev
            for ev in self._audit_log.tail(agent_id=spec.id, limit=10000)
            if ev.timestamp >= cutoff_iso
        ]
        runs_24h = sum(
            1
            for ev in events
            if ev.action in {"spawn", "claim", "dispatch"} and ev.outcome in {"OK", "SIGNAL"}
        )
        cost_24h = sum(ev.cost_usd for ev in events)

        if (
            spec.budget_max_runs_per_day is not None
            and runs_24h >= spec.budget_max_runs_per_day
        ):
            msg = (
                f"Budget circuit open for {spec.id!r}: {runs_24h} runs in last 24h "
                f"(cap={spec.budget_max_runs_per_day})."
            )
            self._record_audit(
                AuditEvent(
                    timestamp=now_iso,
                    agent_id=spec.id,
                    action=action,
                    outcome="BUDGET_EXCEEDED",
                    detail=msg,
                )
            )
            raise BudgetCircuitOpenError(msg)

        if (
            spec.budget_max_cost_usd_per_day is not None
            and cost_24h >= spec.budget_max_cost_usd_per_day - 1e-9
        ):
            msg = (
                f"Budget circuit open for {spec.id!r}: ${cost_24h:.6f} spent in last 24h "
                f"(cap=${spec.budget_max_cost_usd_per_day:.6f})."
            )
            self._record_audit(
                AuditEvent(
                    timestamp=now_iso,
                    agent_id=spec.id,
                    action=action,
                    outcome="BUDGET_EXCEEDED",
                    detail=msg,
                )
            )
            raise BudgetCircuitOpenError(msg)

    @staticmethod
    def _clear_claim_fields(record: SessionRecord, *, now_iso: str) -> SessionRecord:
        return replace(
            record,
            updated_at=now_iso,
            claimed_envelope_id=None,
            trace_id=None,
            claim_expires_at=None,
            fencing_resource=None,
            fencing_epoch=None,
            lease_id=None,
            lease_mode=None,
            lease_expires_at=None,
            pool_lease_ids=(),
        )

    def _release_session_leases_best_effort(
        self,
        *,
        bus: BusPort,
        actor_id: str,
        lease_id: str | None,
        pool_lease_ids: Sequence[str],
    ) -> None:
        if lease_id:
            try:
                bus.release_lease(lease_id=lease_id, holder=actor_id)
            except HarnessError:
                pass
        for pid in pool_lease_ids:
            try:
                bus.release_lease(lease_id=pid, holder=actor_id)
            except HarnessError:
                pass

    def _resolve_target_session(
        self,
        agent_id: str,
        *,
        session_id: str | None = None,
    ) -> SessionRecord:
        if session_id is not None:
            rec = self._sessions.get_session(session_id)
            if rec is None or rec.agent_id != agent_id:
                raise SessionNotFoundError(
                    f"Session {session_id!r} not found for agent {agent_id!r}."
                )
            return rec
        active = [
            rec
            for rec in self._sessions.list_sessions(agent_id=agent_id)
            if rec.status == "active"
        ]
        if not active:
            raise SessionNotFoundError(f"No active session found for agent {agent_id!r}.")
        return active[-1]

    def _record_audit(self, event: AuditEvent) -> bool:
        if self._audit_log is None:
            return False
        self._audit_log.append(event)
        return True

    def _check_kill_switch(self, agent_id: str | None = None) -> PauseState:
        if self._kill_switch is None:
            return PauseState(paused=False, scope="none")
        return self._kill_switch.check(agent_id)

    def _require_unpaused(self, agent_id: str, *, action: str | None = None) -> None:
        ps = self._check_kill_switch(agent_id)
        if not ps.paused:
            return
        if action:
            self._record_audit(
                AuditEvent(
                    timestamp=format_utc_iso(self._clock.now()),
                    agent_id=agent_id,
                    action=action,
                    outcome="PAUSED",
                    detail=f"Blocked by {ps.scope} kill switch: {ps.reason}".strip(": "),
                )
            )
        raise KillSwitchError(
            scope="global" if ps.scope == "global" else "agent",
            agent_id=ps.agent_id,
            reason=ps.reason,
            paused_at=ps.paused_at,
        )

    def list_agents(self) -> list[AgentSpec]:
        """Return all valid registered agent manifests."""
        return self._registry.list_specs()

    def compile_bootstrap(
        self,
        agent_id: str,
        task_note: str | None = None,
    ) -> CompiledBootstrap:
        """Compile a deterministic bootstrap prompt in fixed section order.

        Memory and status_command failures degrade gracefully to warning blocks.
        """
        spec = self._registry.get_spec(agent_id)
        compiled_at = format_utc_iso(self._clock.now())
        warnings: list[str] = []
        sections: list[str] = []

        # 1. Header + metadata
        meta_lines = [
            f"# Agent Bootstrap: {spec.name} ({spec.id})",
            "",
            f"- **Role:** {spec.role}",
            f"- **Model tier:** {spec.model_tier}",
            f"- **Sandbox policy:** {spec.sandbox_policy}",
        ]
        if spec.sandbox_project_dir:
            meta_lines.append(f"- **Sandbox project dir:** {spec.sandbox_project_dir}")
        if spec.sandbox_justification:
            meta_lines.append(f"- **Sandbox justification:** {spec.sandbox_justification}")
        if spec.tags:
            meta_lines.append(f"- **Tags:** {', '.join(spec.tags)}")
        sections.append("\n".join(meta_lines))

        # 2. Hard Approval Gates (always present)
        gate_lines = ["## Hard Approval Gates", ""]
        if spec.approval_gates:
            gate_lines.extend(f"- {gate}" for gate in spec.approval_gates)
        else:
            gate_lines.append("None declared.")
        sections.append("\n".join(gate_lines))

        # 3. Playbook
        playbook_path = resolve_workspace_path(self._workspace_root, spec.playbook)
        try:
            playbook_text = playbook_path.read_text(encoding="utf-8").rstrip()
        except (OSError, UnicodeDecodeError) as exc:
            raise SpecValidationError(
                f"Failed to read playbook {spec.playbook!r}: {exc}"
            ) from exc
        sections.append(f"## Playbook\n\n{playbook_text}" if playbook_text else "## Playbook\n\n(empty)")

        # 4. Mounted Skills
        skill_lines = ["## Mounted Skills", ""]
        if spec.skills:
            for raw_skill in spec.skills:
                resolved_skill = resolve_workspace_path(self._workspace_root, raw_skill)
                skill_lines.append(f"- `{raw_skill}` (`{resolved_skill}`)")
        else:
            skill_lines.append("None.")
        sections.append("\n".join(skill_lines))

        # 5. Canonical Context Files
        ctx_lines = ["## Canonical Context Files", ""]
        if spec.context_files:
            for raw_ctx in spec.context_files:
                resolved_ctx = resolve_workspace_path(self._workspace_root, raw_ctx)
                marker = "EXISTS" if resolved_ctx.exists() else "MISSING"
                ctx_lines.append(f"- [{marker}] `{raw_ctx}` (`{resolved_ctx}`)")
        else:
            ctx_lines.append("None.")
        sections.append("\n".join(ctx_lines))

        # 6. Latest Session Handoffs (agent-memory)
        handoff_lines = ["## Latest Session Handoffs (agent-memory)", ""]
        recall_query = spec.memory_recall_query.strip() or spec.memory_namespace.strip() or spec.id
        injected_uris: tuple[str, ...] = ()
        if spec.memory_recall_limit == 0:
            handoff_lines.append("None.")
        else:
            try:
                hits = self._memory.search(
                    recall_query, limit=spec.memory_recall_limit, read_scopes=spec.effective_memory_read_scopes(),
                    kind="session", min_bm25=spec.memory_min_bm25, min_cosine=spec.memory_min_cosine,
                )
            except (HarnessError, OSError, ValueError, RuntimeError) as exc:
                msg = f"Failed to recall session handoffs from memory: {exc}"
                warnings.append(msg)
                handoff_lines.append(f"> WARNING: {msg}")
            else:
                injected_uris = tuple(h.uri for h in hits if h.uri)
                if not hits:
                    handoff_lines.append("None.")
                else:
                    for hit in hits:
                        sha_part = f" (sha256={hit.sha256[:12]})" if hit.sha256 else ""
                        handoff_lines.append(f"- [{hit.uri}]{sha_part} {hit.title}")
                        snippet_clean = " ".join(hit.snippet.strip().splitlines())
                        if snippet_clean:
                            handoff_lines.append(f"  - {snippet_clean}")
        sections.append("\n".join(handoff_lines))

        # 7. Live Workspace Status Snapshot
        status_lines = ["## Live Workspace Status Snapshot", "", f"- **Compiled at:** {compiled_at}", ""]
        if not spec.status_command:
            status_lines.append("Not configured.")
        else:
            cmd_label = " ".join(spec.status_command)
            try:
                result = self._command_runner.run(
                    spec.status_command,
                    self._workspace_root,
                    spec.status_timeout_seconds,
                )
            except Exception as exc:  # noqa: BLE001 — degrade status snapshot cleanly
                msg = (
                    f"status_command raised unexpected error ({type(exc).__name__}: {exc}): "
                    f"{cmd_label}"
                )
                warnings.append(msg)
                status_lines.append(f"> WARNING: {msg}")
            else:
                if result.timed_out:
                    msg = (
                        f"status_command timed out after {spec.status_timeout_seconds}s: "
                        f"{cmd_label}"
                    )
                    warnings.append(msg)
                    status_lines.append(f"> WARNING: {msg}")
                elif result.error:
                    msg = f"status_command failed ({result.error}): {cmd_label}"
                    warnings.append(msg)
                    status_lines.append(f"> WARNING: {msg}")
                elif result.returncode != 0:
                    stderr_note = _short_reason(result.stderr, max_len=240)
                    detail = f" ({stderr_note})" if stderr_note else ""
                    msg = (
                        f"status_command exited with code {result.returncode}: "
                        f"{cmd_label}{detail}"
                    )
                    warnings.append(msg)
                    status_lines.append(f"> WARNING: {msg}")
                else:
                    stdout_text = result.stdout.rstrip()
                    if stdout_text:
                        status_lines.append("```text")
                        status_lines.append(stdout_text)
                        status_lines.append("```")
                    else:
                        status_lines.append("(no output)")
        sections.append("\n".join(status_lines))

        # 9. Initial Task (only if given)
        if task_note is not None and task_note.strip():
            sections.append(f"## Initial Task\n\n{task_note.strip()}")

        prompt = "\n\n".join(sections) + "\n"
        return CompiledBootstrap(agent_id=spec.id, compiled_at=compiled_at, prompt=prompt, warnings=tuple(warnings), injected_memory_uris=injected_uris)

    def spawn_agent(
        self,
        agent_id: str,
        *,
        runtime_name: str | None = None,
        model: str | None = None,
        title: str | None = None,
        task_note: str | None = None,
        force: bool = False,
        pin: bool | None = None,
        trace_id: str = "",
    ) -> SpawnResult:
        """Spawn a new managed session, enforcing kill switch, sandbox readiness, and <= 1 active session."""
        spec = self._registry.get_spec(agent_id)
        self._require_unpaused(spec.id, action="spawn")
        self._enforce_budget(spec, action="spawn")
        chosen_runtime = runtime_name or self._default_runtime
        runtime = self._runtimes.get(chosen_runtime)
        if runtime is None:
            available = ", ".join(sorted(self._runtimes)) or "none"
            raise RuntimeAdapterError(f"Unknown runtime {chosen_runtime!r}. Available: {available}.")

        sandbox_check = self._sandbox.check_ready(spec, self._workspace_root)
        if spec.sandbox_policy != "none" and not sandbox_check.ready:
            raise SandboxPolicyError(f"Sandbox policy {spec.sandbox_policy!r} check failed for agent {spec.id!r}: {sandbox_check.detail}")

        existing_active = [rec for rec in self._sessions.list_sessions(agent_id=spec.id) if rec.status == "active"]
        if existing_active and not force:
            first = existing_active[0]
            raise ActiveSessionExistsError(agent_id=spec.id, session_id=first.session_id, conversation_id=first.conversation_id)

        bootstrap = self.compile_bootstrap(spec.id, task_note=task_note)
        effective_title = title.strip() if title and title.strip() else f"{spec.name} ({spec.id})"
        effective_model = model.strip() if model and model.strip() else spec.model_tier
        effective_pin = spec.pin_conversation if pin is None else pin

        handle = runtime.create_session(title=effective_title, prompt=bootstrap.prompt, model=effective_model, tags=spec.tags, pin=effective_pin)
        now_iso = format_utc_iso(self._clock.now())
        record = SessionRecord(
            session_id=self._id_gen.new_id(f"sess-{spec.id}"),
            agent_id=spec.id,
            runtime=runtime.name,
            conversation_id=handle.conversation_id,
            title=handle.title or effective_title,
            status="active",
            created_at=now_iso,
            updated_at=now_iso,
            tags=spec.tags,
        )
        self._sessions.save_sessions([*(replace(prior, status="superseded", updated_at=now_iso) for prior in existing_active), record])
        combined_warnings = bootstrap.warnings + handle.warnings
        record_injected_best_effort(self._memory, spec=spec, uris=bootstrap.injected_memory_uris, trace_id=trace_id)
        self._record_audit(AuditEvent(timestamp=now_iso, agent_id=spec.id, action="spawn", outcome="OK", detail=f"session={record.session_id} runtime={runtime.name}", injected_memory_uris=bootstrap.injected_memory_uris))
        return SpawnResult(record=record, bootstrap=bootstrap, runtime_output=handle.output, warnings=combined_warnings)

    def status(self, agent_id: str | None = None) -> list[SessionStatusEntry]:
        """Return stored sessions reconciled with live runtime state where available."""
        records = self._sessions.list_sessions(agent_id=agent_id)
        entries: list[SessionStatusEntry] = []
        for record in records:
            if not record.conversation_id:
                label = "LOCAL_PROMPT" if record.runtime == "prompt" else "LOCAL_ONLY"
                entries.append(SessionStatusEntry(record=record, runtime_state=label))
                continue
            runtime = self._runtimes.get(record.runtime)
            if runtime is None:
                entries.append(
                    SessionStatusEntry(
                        record=record,
                        runtime_state=f"UNKNOWN_RUNTIME ({record.runtime})",
                    )
                )
                continue
            try:
                live = runtime.get_state(record.conversation_id)
            except (HarnessError, OSError) as exc:
                entries.append(
                    SessionStatusEntry(
                        record=record,
                        runtime_state=f"UNREACHABLE ({_short_reason(str(exc))})",
                        warning=str(exc),
                    )
                )
            else:
                entries.append(
                    SessionStatusEntry(
                        record=record,
                        runtime_state=live.status,
                        runtime_summary=live.summary,
                        runtime_archived=live.archived,
                        runtime_pinned=live.pinned,
                    )
                )
        return entries

    def archive_session(self, agent_id: str, session_id: str) -> ArchiveResult:
        """Mark a stored session as archived and best-effort archive on its runtime."""
        record = self._sessions.get_session(session_id)
        if record is None or record.agent_id != agent_id:
            raise SessionNotFoundError(
                f"Session {session_id!r} not found for agent {agent_id!r}."
            )
        warnings: list[str] = []
        if record.conversation_id:
            runtime = self._runtimes.get(record.runtime)
            if runtime is None:
                warnings.append(
                    f"Remote archive skipped for conversation {record.conversation_id}: "
                    f"unknown runtime {record.runtime!r}."
                )
            else:
                try:
                    runtime.archive_session(record.conversation_id)
                except (HarnessError, OSError) as exc:
                    warnings.append(
                        f"Remote archive failed for conversation {record.conversation_id}: {exc}"
                    )
        now_iso = format_utc_iso(self._clock.now())
        if self._bus is not None and (
            record.claimed_envelope_id or record.lease_id or record.pool_lease_ids
        ):
            try:
                spec = self._registry.get_spec(agent_id)
                actor_id = self._actor_id(spec)
            except HarnessError:
                actor_id = f"cell:workstation/{agent_id}"
            if record.claimed_envelope_id:
                try:
                    self._bus.nack(
                        envelope_id=record.claimed_envelope_id,
                        actor_id=actor_id,
                        requeue=True,
                        reason="session_archived",
                    )
                except HarnessError as exc:
                    warnings.append(f"Failed to nack claimed envelope on archive: {exc}")
            self._release_session_leases_best_effort(
                bus=self._bus,
                actor_id=actor_id,
                lease_id=record.lease_id,
                pool_lease_ids=record.pool_lease_ids,
            )
        updated = replace(
            self._clear_claim_fields(record, now_iso=now_iso),
            status="archived",
            updated_at=now_iso,
        )
        self._sessions.save_session(updated)
        return ArchiveResult(record=updated, warnings=tuple(warnings))

    def checkpoint(
        self,
        agent_id: str,
        *,
        summary: str,
        next_actions: Sequence[str] = (),
        session_id: str | None = None,
    ) -> CheckpointResult:
        """Write a secret-scrubbed session handoff note and update session metadata."""
        spec = self._registry.get_spec(agent_id)
        if not isinstance(summary, str) or not summary.strip():
            raise SpecValidationError("Checkpoint summary must be non-empty.")

        target: SessionRecord | None = None
        if session_id is not None:
            target = self._sessions.get_session(session_id)
            if target is None or target.agent_id != spec.id:
                raise SessionNotFoundError(
                    f"Session {session_id!r} not found for agent {spec.id!r}."
                )
        else:
            active = [
                rec
                for rec in self._sessions.list_sessions(agent_id=spec.id)
                if rec.status == "active"
            ]
            if active:
                target = active[-1]

        raw_now = self._clock.now()
        aware_now = (
            raw_now.replace(tzinfo=timezone.utc)
            if raw_now.tzinfo is None
            else raw_now.astimezone(timezone.utc)
        )
        now_iso = format_utc_iso(aware_now)
        stamp_compact = aware_now.strftime("%Y-%m-%dt%H%M%Sz")
        raw_note_id = self._id_gen.new_id(f"{stamp_compact}-{spec.id}-ckpt")
        note_id = _SAFE_NOTE_ID_RE.sub("-", raw_note_id.lower()).strip("-")[:64].rstrip("-")
        if not note_id:
            note_id = "ckpt"
        target_uri = f"memory://sessions/{spec.id}/{note_id}"

        cleaned_actions = [item.strip() for item in next_actions if item.strip()]
        action_lines = "\n".join(f"- {action}" for action in cleaned_actions) if cleaned_actions else "- None."
        raw_title = f"{spec.id} checkpoint {now_iso}"
        raw_body = (
            f"- **Agent:** {spec.id}\n"
            f"- **Session ID:** {target.session_id if target else 'none'}\n"
            f"- **Conversation ID:** {target.conversation_id if (target and target.conversation_id) else 'none'}\n"
            f"- **Timestamp (UTC):** {now_iso}\n\n"
            f"## Summary\n\n{summary.strip()}\n\n"
            f"## Next Actions\n\n{action_lines}\n"
        )
        scrubbed_title = self._guardrails.scrub_secrets(raw_title)
        scrubbed_body = self._guardrails.scrub_secrets(raw_body)
        scrubbed = (scrubbed_title != raw_title) or (scrubbed_body != raw_body)

        tags = _dedupe_tags([spec.memory_namespace or spec.id, "checkpoint", *spec.memory_tags, *spec.tags])
        receipt = self._memory.put(
            uri=target_uri,
            kind="session",
            title=scrubbed_title,
            body=scrubbed_body,
            author=self._actor_id(spec),
            write_scopes=spec.effective_memory_write_scopes(),
            tags=tags,
            trace_id=(target.trace_id or "") if target else "",
            envelope_id=(target.claimed_envelope_id or "") if target else "",
        )
        handoff_id = receipt.claim_check

        if target is not None:
            updated = replace(target, updated_at=now_iso, last_checkpoint_at=now_iso, last_handoff_id=handoff_id)
            self._sessions.save_session(updated)

        return CheckpointResult(
            agent_id=spec.id,
            handoff_id=handoff_id,
            checkpoint_at=now_iso,
            session_id=target.session_id if target else None,
            scrubbed=scrubbed,
        )

    def check_guardrails(self, agent_id: str, text: str) -> GuardrailReport:
        """Scan text using the agent's secret, forbidden-term, and sentence guardrails."""
        spec = self._registry.get_spec(agent_id)
        return self._guardrails.check_text(text, spec, self._workspace_root)

    def kill_switch_status(self, agent_id: str | None = None) -> PauseState:
        """Return active global or per-agent kill-switch state."""
        if agent_id is not None:
            self._registry.get_spec(agent_id)
        return self._check_kill_switch(agent_id)

    def pause(self, agent_id: str | None = None, *, reason: str = "") -> PauseState:
        """Activate a fail-closed global (agent_id=None) or per-agent kill switch."""
        if self._kill_switch is None:
            raise HarnessError("KillSwitchPort is not configured.")
        if agent_id is not None:
            self._registry.get_spec(agent_id)
        now_iso = format_utc_iso(self._clock.now())
        state = self._kill_switch.pause(
            agent_id=agent_id,
            reason=reason.strip() or "Paused by operator",
            paused_at=now_iso,
        )
        self._record_audit(
            AuditEvent(
                timestamp=now_iso,
                agent_id=agent_id or "global",
                action="pause",
                outcome="PAUSED",
                detail=f"scope={state.scope} reason={state.reason}",
            )
        )
        return state

    def resume(self, agent_id: str | None = None) -> bool:
        """Clear a global (agent_id=None) or per-agent kill switch."""
        if self._kill_switch is None:
            raise HarnessError("KillSwitchPort is not configured.")
        if agent_id is not None:
            self._registry.get_spec(agent_id)
        removed = self._kill_switch.resume(agent_id=agent_id)
        now_iso = format_utc_iso(self._clock.now())
        self._record_audit(
            AuditEvent(
                timestamp=now_iso,
                agent_id=agent_id or "global",
                action="resume",
                outcome="RESUMED" if removed else "NOOP",
                detail=f"scope={'global' if agent_id is None else 'agent'} cleared={removed}",
            )
        )
        return removed

    def audit_tail(self, agent_id: str | None = None, *, limit: int = 20) -> list[AuditEvent]:
        """Return recent audit events (optionally filtered by agent_id)."""
        if self._audit_log is None:
            return []
        return self._audit_log.tail(agent_id=agent_id, limit=limit)

    def tick(self, agent_id: str) -> TickResult:
        """Run a single deterministic 0-token loop check with kill-switch, audit, and alert."""
        spec = self._registry.get_spec(agent_id)
        if not spec.loop_tick_command:
            raise SpecValidationError(
                f"Agent {spec.id!r} has no [loop].tick_command configured."
            )

        now_iso = format_utc_iso(self._clock.now())
        pause_state = self._check_kill_switch(spec.id)
        if pause_state.paused:
            summary = f"Tick skipped: {pause_state.scope} kill switch active ({pause_state.reason})."
            recorded = self._record_audit(
                AuditEvent(
                    timestamp=now_iso,
                    agent_id=spec.id,
                    action="tick",
                    outcome="PAUSED",
                    duration_ms=0,
                    detail=summary,
                )
            )
            return TickResult(
                agent_id=spec.id,
                outcome="PAUSED",
                timestamp=now_iso,
                duration_ms=0,
                summary=summary,
                audit_recorded=recorded,
                pause_state=pause_state,
            )

        if spec.loop_on_signal == "dispatch":
            self._enforce_budget(spec, action="dispatch")

        t0 = time.monotonic()
        try:
            cmd_res = self._command_runner.run(
                spec.loop_tick_command,
                self._workspace_root,
                spec.loop_timeout_seconds,
            )
        except Exception as exc:  # noqa: BLE001 — fail closed as ERROR
            duration_ms = int((time.monotonic() - t0) * 1000)
            scrubbed_err = self._guardrails.scrub_secrets(f"{type(exc).__name__}: {exc}")
            summary = f"tick_command crashed: {_short_reason(scrubbed_err, max_len=200)}"
            payload_sha = hashlib.sha256(scrubbed_err.encode("utf-8")).hexdigest()[:16]
            reminder_id, notified = self._notify_tick_outcome(
                spec=spec,
                outcome="ERROR",
                summary=summary,
                detail_body=scrubbed_err,
                timestamp=now_iso,
            )
            recorded = self._record_audit(
                AuditEvent(
                    timestamp=now_iso,
                    agent_id=spec.id,
                    action="tick",
                    outcome="ERROR",
                    duration_ms=duration_ms,
                    detail=summary,
                    payload_sha256=payload_sha,
                    notified=notified,
                    reminder_id=reminder_id,
                )
            )
            return TickResult(
                agent_id=spec.id,
                outcome="ERROR",
                timestamp=now_iso,
                duration_ms=duration_ms,
                summary=summary,
                exit_code=None,
                payload_sha256=payload_sha,
                notified=notified,
                reminder_id=reminder_id,
                audit_recorded=recorded,
            )

        duration_ms = int((time.monotonic() - t0) * 1000)
        scrubbed_stdout = self._guardrails.scrub_secrets(cmd_res.stdout or "")
        scrubbed_stderr = self._guardrails.scrub_secrets(cmd_res.stderr or "")
        combined_payload = f"{scrubbed_stdout}\n{scrubbed_stderr}".strip()
        payload_sha = hashlib.sha256(combined_payload.encode("utf-8")).hexdigest()[:16]

        outcome: TickOutcome
        summary: str
        cost_usd = 0.0
        tokens_in = 0
        tokens_out = 0
        model_used = ""

        # Best-effort parse optional telemetry metrics from JSON stdout (even on non-zero exit)
        parsed_json: object | None = None
        json_err_msg = ""
        if scrubbed_stdout.strip():
            try:
                parsed_json = json.loads(scrubbed_stdout)
            except json.JSONDecodeError as exc:
                json_err_msg = exc.msg
        if isinstance(parsed_json, dict):
            metrics = parsed_json.get("metrics")
            src_m = metrics if isinstance(metrics, dict) else parsed_json
            if isinstance(src_m.get("cost_usd"), (int, float)) and not isinstance(src_m.get("cost_usd"), bool):
                cost_usd = float(src_m["cost_usd"])
            if isinstance(src_m.get("tokens_in"), int) and not isinstance(src_m.get("tokens_in"), bool):
                tokens_in = int(src_m["tokens_in"])
            if isinstance(src_m.get("tokens_out"), int) and not isinstance(src_m.get("tokens_out"), bool):
                tokens_out = int(src_m["tokens_out"])
            if isinstance(src_m.get("model"), str):
                model_used = src_m["model"].strip()

        if cmd_res.timed_out:
            outcome = "ERROR"
            summary = f"tick_command timed out after {spec.loop_timeout_seconds}s"
        elif cmd_res.error:
            outcome = "ERROR"
            summary = f"tick_command failed: {_short_reason(self._guardrails.scrub_secrets(cmd_res.error), max_len=180)}"
        elif cmd_res.returncode is not None and cmd_res.returncode in spec.loop_signal_exit_codes:
            outcome = "SIGNAL"
            preview = _short_reason(scrubbed_stdout or scrubbed_stderr, max_len=180)
            summary = f"Actionable signal (exit {cmd_res.returncode}): {preview or 'check output'}"
        elif cmd_res.returncode != 0:
            outcome = "ERROR"
            if isinstance(parsed_json, dict) and isinstance(parsed_json.get("errors"), list) and parsed_json["errors"]:
                preview = _short_reason("; ".join(str(e) for e in parsed_json["errors"]), max_len=180)
            else:
                preview = _short_reason(scrubbed_stderr or scrubbed_stdout, max_len=180)
            summary = f"tick_command exited with code {cmd_res.returncode}: {preview or 'no output'}"
        elif spec.loop_signal_mode == "nonempty_json":
            if parsed_json is None:
                outcome = "ERROR"
                summary = f"tick_command returned invalid JSON (fail-closed): {json_err_msg or 'empty stdout'}"
            elif isinstance(parsed_json, dict) and ("signals" in parsed_json or "errors" in parsed_json):
                errs = parsed_json.get("errors")
                sigs = parsed_json.get("signals")
                if isinstance(errs, list) and len(errs) > 0:
                    outcome = "ERROR"
                    summary = f"Structured loop reported {len(errs)} error(s): {_short_reason('; '.join(str(e) for e in errs), max_len=180)}"
                elif isinstance(sigs, list):
                    if len(sigs) > 0:
                        outcome = "SIGNAL"
                        summary = f"Actionable signal ({len(sigs)} item(s))"
                    else:
                        outcome = "NOOP"
                        summary = "Healthy / no actionable items (0 signals)"
                else:
                    outcome = "ERROR"
                    summary = "tick_command returned malformed structured JSON ('signals' must be a list)"
            elif isinstance(parsed_json, (list, dict)):
                if len(parsed_json) > 0:
                    outcome = "SIGNAL"
                    summary = f"Actionable signal ({len(parsed_json)} item(s) in JSON output)"
                else:
                    outcome = "NOOP"
                    summary = "Healthy / no actionable items (empty JSON)"
            else:
                outcome = "ERROR"
                summary = (
                    f"tick_command returned unexpected JSON type {type(parsed_json).__name__} "
                    f"(expected list or object)"
                )
        else:
            outcome = "NOOP"
            summary = "Healthy / no actionable signal (exit 0)"

        reminder_id = ""
        notified = False
        if outcome in {"SIGNAL", "ERROR"}:
            if outcome == "SIGNAL" and spec.loop_on_signal == "dispatch" and self._bus is not None:
                actor_id = self._actor_id(spec)
                dispatched = self._bus.publish(
                    from_actor=actor_id,
                    to=spec.loop_dispatch_to,
                    kind="task",
                    summary=f"{summary}: {combined_payload[:800]}".strip(": "),
                    driver="tick",
                    model=model_used,
                    tokens_in=tokens_in,
                    tokens_out=tokens_out,
                    cost_usd=cost_usd,
                    ttl_hops=spec.loop_dispatch_ttl_hops,
                    max_cost_usd=spec.loop_dispatch_max_cost_usd or 0.0,
                )
                reminder_id = dispatched.id
                notified = True
                self._record_audit(
                    AuditEvent(
                        timestamp=now_iso,
                        agent_id=spec.id,
                        action="dispatch",
                        outcome="OK",
                        detail=f"Dispatched {dispatched.id} -> {spec.loop_dispatch_to}",
                        cost_usd=cost_usd,
                        tokens_in=tokens_in,
                        tokens_out=tokens_out,
                        model=model_used,
                    )
                )
            else:
                reminder_id, notified = self._notify_tick_outcome(
                    spec=spec,
                    outcome=outcome,
                    summary=summary,
                    detail_body=combined_payload[:1600] or summary,
                    timestamp=now_iso,
                )

        recorded = self._record_audit(
            AuditEvent(
                timestamp=now_iso,
                agent_id=spec.id,
                action="tick",
                outcome=outcome,
                duration_ms=duration_ms,
                detail=summary,
                payload_sha256=payload_sha,
                notified=notified,
                reminder_id=reminder_id,
                cost_usd=cost_usd,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                model=model_used,
            )
        )
        return TickResult(
            agent_id=spec.id,
            outcome=outcome,
            timestamp=now_iso,
            duration_ms=duration_ms,
            summary=summary,
            exit_code=cmd_res.returncode,
            payload_sha256=payload_sha,
            notified=notified,
            reminder_id=reminder_id,
            cost_usd=cost_usd,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            model=model_used,
            audit_recorded=recorded,
        )

    def _notify_tick_outcome(
        self,
        *,
        spec: AgentSpec,
        outcome: Literal["SIGNAL", "ERROR"],
        summary: str,
        detail_body: str,
        timestamp: str,
    ) -> tuple[str, bool]:
        title = f"[{outcome}] {spec.id} loop check"
        if self._bus is not None:
            kind = "event" if spec.loop_notify_to.startswith("topic:") else "approval_req"
            msg = self._guardrails.scrub_secrets(f"{title}: {summary} | {detail_body}")[:1800]
            try:
                env = self._bus.publish(
                    from_actor=self._actor_id(spec),
                    to=spec.loop_notify_to,
                    kind=kind,
                    summary=msg,
                    driver="tick",
                )
                return env.id, True
            except (HarnessError, OSError, ValueError, RuntimeError):
                return "", False
        if self._human_notifier is not None:
            digest = hashlib.sha256(detail_body.encode("utf-8")).hexdigest()[:12]
            idem_key = f"tick:{spec.id}:{outcome.lower()}:{digest}"
            body = f"Agent: {spec.id}\nOutcome: {outcome}\nTimestamp: {timestamp}\nSummary: {summary}\n\n{detail_body}"
            try:
                rec = self._human_notifier.deliver(
                    idempotency_key=idem_key,
                    title=title,
                    body=self._guardrails.scrub_secrets(body),
                    metadata=(("agent_id", spec.id), ("outcome", outcome)),
                )
                return rec.idempotency_key, True
            except (HarnessError, OSError, ValueError, RuntimeError):
                return idem_key, False
        return "", False

    # ---- v0.3 Fenced Bus Lifecycle (claim -> turn-check -> emit / fail-claim) ----

    def claim_work(
        self,
        agent_id: str,
        *,
        runtime_name: str | None = None,
        spawn_session: bool = False,
        force: bool = False,
    ) -> ClaimWorkResult | None:
        """Claim a task envelope from agent-bus and atomically acquire workspace/pool leases."""
        spec = self._registry.get_spec(agent_id)
        bus = self._require_bus()
        self._require_unpaused(spec.id)
        self._enforce_budget(spec, action="claim")

        sandbox_check = self._sandbox.check_ready(spec, self._workspace_root)
        if spec.sandbox_policy != "none" and not sandbox_check.ready:
            raise SandboxPolicyError(f"Sandbox policy {spec.sandbox_policy!r} check failed for agent {spec.id!r}: {sandbox_check.detail}")

        existing_active = [rec for rec in self._sessions.list_sessions(agent_id=spec.id) if rec.status == "active"]
        if existing_active and existing_active[-1].claimed_envelope_id and not force:
            first = existing_active[-1]
            raise ActiveSessionExistsError(agent_id=spec.id, session_id=first.session_id, conversation_id=first.conversation_id)

        actor_id = self._actor_id(spec)
        capabilities = spec.bus_capabilities or (spec.id,)
        chosen_driver = runtime_name or (self._default_runtime if spawn_session else "bus")
        bus.register_cell(cell_id=actor_id, driver=chosen_driver, capabilities=capabilities, ttl_seconds=spec.bus_discovery_ttl_seconds)
        env = bus.claim(actor_id=actor_id, capabilities=capabilities, lease_seconds=spec.bus_claim_lease_seconds)
        if env is None:
            return None

        now_iso = format_utc_iso(self._clock.now())
        acquired_pool_ids: list[str] = []
        ws_lease_id: str | None = None
        ws_resource: str | None = None
        ws_epoch: int | None = None
        ws_mode: str | None = None
        ws_expires: str | None = None
        wt_path_str: str | None = None
        wt_branch: str | None = None

        try:
            # 1. Acquire required pool SLOT leases
            for raw_pool in spec.required_pools:
                pool_res, pool_cap = parse_pool_spec(raw_pool)
                slot_grant = bus.acquire_lease(
                    resource=pool_res,
                    holder=actor_id,
                    mode="SLOT",
                    capacity=pool_cap,
                    ttl_seconds=spec.lease_ttl_seconds,
                    enqueue_on_block=False,
                )
                if not slot_grant.acquired or not slot_grant.lease_id:
                    raise WorkspaceLeaseError(
                        f"Failed to acquire SLOT pool {pool_res!r} (cap={pool_cap}): {slot_grant.reason}"
                    )
                acquired_pool_ids.append(slot_grant.lease_id)

            # 2. Acquire workspace lease (in_place or git_worktree)
            if spec.workspace_strategy == "in_place" or (
                spec.workspace_strategy == "none" and spec.fenced_resource
            ):
                default_name = (
                    Path(spec.sandbox_project_dir).name
                    if spec.sandbox_project_dir
                    else spec.id
                )
                ws_resource = spec.fenced_resource or f"tree:{default_name}"
                ws_grant = bus.acquire_lease(
                    resource=ws_resource,
                    holder=actor_id,
                    mode=spec.lease_mode,
                    capacity=1,
                    ttl_seconds=spec.lease_ttl_seconds,
                    enqueue_on_block=True,
                )
                if not ws_grant.acquired or not ws_grant.lease_id:
                    raise WorkspaceLeaseError(
                        f"Workspace {spec.lease_mode} lease denied on {ws_resource!r}: "
                        f"{ws_grant.reason} (blockers={','.join(ws_grant.blocking_holders) or 'none'})"
                    )
                ws_lease_id = ws_grant.lease_id
                ws_epoch = ws_grant.fencing_epoch
                ws_mode = ws_grant.mode
                ws_expires = ws_grant.expires_at

            elif spec.workspace_strategy == "git_worktree":
                base_repo = (
                    resolve_workspace_path(self._workspace_root, spec.sandbox_project_dir)
                    if spec.sandbox_project_dir
                    else self._workspace_root
                )
                base_res = spec.fenced_resource or f"tree:{base_repo.name}"
                ws_resource = f"{base_res}/wt-{env.id}"
                ws_grant = bus.acquire_lease(
                    resource=ws_resource,
                    holder=actor_id,
                    mode="WRITE",
                    capacity=1,
                    ttl_seconds=spec.lease_ttl_seconds,
                    enqueue_on_block=False,
                )
                if not ws_grant.acquired or not ws_grant.lease_id:
                    raise WorkspaceLeaseError(
                        f"Worktree WRITE lease denied on {ws_resource!r}: {ws_grant.reason}"
                    )
                ws_lease_id = ws_grant.lease_id
                ws_epoch = ws_grant.fencing_epoch
                ws_mode = ws_grant.mode
                ws_expires = ws_grant.expires_at

                wt_dir = self._var_dir / "worktrees" / spec.id / env.id
                wt_dir.parent.mkdir(parents=True, exist_ok=True)
                wt_branch = f"mesh/{spec.id}/{env.id}"
                git_res = self._command_runner.run(
                    ("git", "-C", str(base_repo), "worktree", "add", "-B", wt_branch, str(wt_dir), "HEAD"),
                    self._workspace_root,
                    30,
                )
                if git_res.timed_out or git_res.error or git_res.returncode != 0:
                    detail = git_res.error or git_res.stderr.strip() or f"exit {git_res.returncode}"
                    raise WorkspaceLeaseError(f"git worktree add failed for {wt_branch!r}: {detail}")
                wt_path_str = str(wt_dir)

        except HarnessError as exc:
            self._release_session_leases_best_effort(
                bus=bus,
                actor_id=actor_id,
                lease_id=ws_lease_id,
                pool_lease_ids=acquired_pool_ids,
            )
            try:
                bus.nack(
                    envelope_id=env.id,
                    actor_id=actor_id,
                    requeue=True,
                    reason=_short_reason(str(exc), max_len=180),
                )
            except HarnessError:
                pass
            self._record_audit(
                AuditEvent(
                    timestamp=now_iso,
                    agent_id=spec.id,
                    action="claim",
                    outcome="ERROR",
                    detail=f"Rolled back claim {env.id}: {_short_reason(str(exc), max_len=180)}",
                )
            )
            raise

        # 3. Bind claim & fencing metadata onto SessionRecord (optionally spawning a runtime)
        runtime_output = ""
        warnings: tuple[str, ...] = ()
        spawned = False
        spawn_uris: tuple[str, ...] = ()
        if spawn_session:
            task_lines = [
                f"- **Envelope ID:** `{env.id}` (`trace_id={env.trace_id}`, `ttl_hops={env.ttl_hops}`)",
                f"- **From:** `{env.from_actor}` -> `{env.to}` (`kind={env.kind}`)",
                f"- **Summary:** {env.payload_summary}",
            ]
            if env.context_uris:
                task_lines.append(
                    "- **Context URIs:** "
                    + ", ".join(f"`{u}`" for u, _ in env.context_uris)
                )
            if ws_resource:
                task_lines.append(
                    f"- **Workspace Lease:** `{ws_mode}` on `{ws_resource}` (`fencing_epoch={ws_epoch}`, `expires={ws_expires}`)"
                )
            if wt_path_str:
                task_lines.append(f"- **Isolated Git Worktree:** `{wt_path_str}` (branch `{wt_branch}`)")
            task_lines.append(
                f"- **Turn Invariant:** Run `agent-harness turn-check {spec.id}` before long turns, "
                f"and finish via `agent-harness emit {spec.id} ...`."
            )
            spawn_res = self.spawn_agent(
                spec.id, runtime_name=runtime_name, task_note="\n".join(task_lines),
                force=force or bool(existing_active), trace_id=env.trace_id,
            )
            base_record = spawn_res.record
            runtime_output = spawn_res.runtime_output
            warnings = spawn_res.warnings
            spawn_uris = spawn_res.bootstrap.injected_memory_uris
            spawned = True
        elif existing_active:
            base_record = existing_active[-1]
        else:
            base_record = SessionRecord(
                session_id=self._id_gen.new_id(f"sess-{spec.id}"),
                agent_id=spec.id,
                runtime="bus",
                conversation_id=None,
                title=f"{spec.name} ({spec.id})",
                status="active",
                created_at=now_iso,
                updated_at=now_iso,
                tags=spec.tags,
            )

        bound = replace(
            base_record,
            updated_at=now_iso,
            claimed_envelope_id=env.id,
            trace_id=env.trace_id,
            claim_expires_at=env.claim_expires_at,
            fencing_resource=ws_resource,
            fencing_epoch=ws_epoch,
            lease_id=ws_lease_id,
            lease_mode=ws_mode,
            lease_expires_at=ws_expires,
            pool_lease_ids=tuple(acquired_pool_ids),
            worktree_path=wt_path_str,
            worktree_branch=wt_branch,
        )
        self._sessions.save_session(bound)
        all_uris = collect_injected_uris(spawn_uris, env.context_uris)
        extra_uris = tuple(u for u in all_uris if u not in spawn_uris)
        record_injected_best_effort(self._memory, spec=spec, uris=extra_uris, trace_id=env.trace_id)
        self._record_audit(AuditEvent(timestamp=now_iso, agent_id=spec.id, action="claim", outcome="OK", detail=f"env={env.id} trace={env.trace_id} lease={ws_lease_id or 'none'} epoch={ws_epoch}", injected_memory_uris=all_uris))
        return ClaimWorkResult(
            agent_id=spec.id,
            actor_id=actor_id,
            session=bound,
            envelope=env,
            spawned=spawned,
            runtime_output=runtime_output,
            warnings=warnings,
        )

    def heartbeat_turn(
        self,
        agent_id: str,
        *,
        session_id: str | None = None,
    ) -> TurnHeartbeatResult:
        """Heartbeat discovery, consumer claim lease, and workspace/pool leases before a tool turn.

        Fail-closed invariant: if the claim or WRITE fencing epoch is stale/expired,
        automatically nack (never ack), release leases, clear session bindings, and raise.
        """
        spec = self._registry.get_spec(agent_id)
        bus = self._require_bus()
        self._require_unpaused(spec.id)
        session = self._resolve_target_session(spec.id, session_id=session_id)
        actor_id = self._actor_id(spec)
        now_iso = format_utc_iso(self._clock.now())

        capabilities = spec.bus_capabilities or (spec.id,)
        disc_exp = bus.register_cell(cell_id=actor_id, driver=session.runtime, capabilities=capabilities, ttl_seconds=spec.bus_discovery_ttl_seconds)

        new_claim_exp = session.claim_expires_at
        new_lease_exp = session.lease_expires_at
        try:
            if session.claimed_envelope_id:
                ext = bus.extend_claim(envelope_id=session.claimed_envelope_id, actor_id=actor_id, lease_seconds=spec.bus_claim_lease_seconds)
                new_claim_exp = ext.claim_expires_at

            if session.lease_id:
                renewed = bus.renew_lease(lease_id=session.lease_id, holder=actor_id, ttl_seconds=spec.lease_ttl_seconds)
                if session.lease_mode == "WRITE" and session.fencing_epoch is not None and renewed.fencing_epoch != session.fencing_epoch:
                    raise StaleFenceOrClaimError(f"Fencing epoch drifted on {session.fencing_resource!r}: session holds {session.fencing_epoch}, bus reports {renewed.fencing_epoch}.")
                new_lease_exp = renewed.expires_at

            for pid in session.pool_lease_ids:
                bus.renew_lease(lease_id=pid, holder=actor_id, ttl_seconds=spec.lease_ttl_seconds)
        except StaleFenceOrClaimError as exc:
            if session.claimed_envelope_id:
                try:
                    bus.nack(envelope_id=session.claimed_envelope_id, actor_id=actor_id, requeue=True, reason="stale_fence_or_claim_on_turn_check")
                except HarnessError:
                    pass
            self._release_session_leases_best_effort(bus=bus, actor_id=actor_id, lease_id=session.lease_id, pool_lease_ids=session.pool_lease_ids)
            self._sessions.save_session(self._clear_claim_fields(session, now_iso=now_iso))
            self._record_audit(AuditEvent(timestamp=now_iso, agent_id=spec.id, action="turn_check", outcome="ERROR", detail=f"Stale fence/claim nacked & cleared: {_short_reason(str(exc), max_len=180)}"))
            raise

        updated = replace(session, updated_at=now_iso, claim_expires_at=new_claim_exp, lease_expires_at=new_lease_exp)
        self._sessions.save_session(updated)
        return TurnHeartbeatResult(
            agent_id=spec.id,
            session_id=updated.session_id,
            actor_id=actor_id,
            discovery_expires_at=disc_exp,
            claim_expires_at=new_claim_exp,
            lease_expires_at=new_lease_exp,
            fencing_epoch=updated.fencing_epoch,
        )

    def emit_on_bus(
        self,
        agent_id: str,
        *,
        to: str,
        kind: str,
        summary: str,
        context_uris: Sequence[tuple[str, str]] = (),
        cost_usd: float = 0.0,
        tokens_in: int = 0,
        tokens_out: int = 0,
        model: str = "",
        tool_calls: Sequence[str] = (),
        complete_claim: bool = True,
        session_id: str | None = None,
        duration_ms: int = 0,
        tokens_thinking: int = 0,
        tokens_cache_read: int = 0,
        thinking_summary: str = "",
        thinking_uri: str = "",
    ) -> EmitResult:
        """Guardrail-check and emit a fenced causal envelope; nack & stop if fence is stale."""
        spec = self._registry.get_spec(agent_id)
        bus = self._require_bus()
        self._require_unpaused(spec.id)

        if not self._dest_allowed(to, spec.bus_emits_allowed):
            raise RoutingPermissionError(f"Agent {spec.id!r} is not permitted to emit to {to!r}; allowed={list(spec.bus_emits_allowed)}.")

        report = self.check_guardrails(spec.id, summary)
        if not report.ok:
            reasons = "; ".join(f"{v.rule}: {v.message}" for v in report.violations if v.severity == "error")
            raise GuardrailBlockedError(f"Outbound bus emission blocked by guardrails for {spec.id!r}: {reasons}")

        now_iso = format_utc_iso(self._clock.now())
        actor_id = self._actor_id(spec)
        session: SessionRecord | None = None
        try:
            session = self._resolve_target_session(spec.id, session_id=session_id)
        except SessionNotFoundError:
            if session_id is not None:
                raise

        requires_write_fence = (
            spec.workspace_strategy in {"in_place", "git_worktree"}
            and spec.lease_mode == "WRITE"
        )
        fencing_resource = ""
        fencing_epoch: int | None = None
        parent_id: str | None = None
        if session is not None:
            parent_id = session.claimed_envelope_id
            if session.lease_mode == "WRITE" and session.fencing_resource and session.fencing_epoch is not None:
                fencing_resource = session.fencing_resource
                fencing_epoch = session.fencing_epoch

        if requires_write_fence and (not fencing_resource or fencing_epoch is None):
            raise StaleFenceOrClaimError(
                f"Agent {spec.id!r} requires an active WRITE fencing epoch "
                f"(workspace_strategy={spec.workspace_strategy!r}) before emitting."
            )

        scrubbed_thinking = self._guardrails.scrub_secrets(thinking_summary).strip()[:500] if thinking_summary else ""
        try:
            emitted = bus.publish(
                from_actor=actor_id, to=to, kind=kind, summary=summary,
                parent_id=parent_id, context_uris=tuple(context_uris),
                fencing_resource=fencing_resource, fencing_epoch=fencing_epoch,
                driver=session.runtime if session else "bus", model=model,
                tokens_in=tokens_in, tokens_out=tokens_out, cost_usd=cost_usd,
                tool_calls=tuple(tool_calls), duration_ms=duration_ms,
                tokens_thinking=tokens_thinking, tokens_cache_read=tokens_cache_read,
                thinking_summary=scrubbed_thinking, thinking_uri=thinking_uri,
            )
        except StaleFenceOrClaimError as exc:
            if session is not None:
                if session.claimed_envelope_id:
                    try:
                        bus.nack(envelope_id=session.claimed_envelope_id, actor_id=actor_id, requeue=True, reason="stale_fencing_epoch_on_emit")
                    except HarnessError:
                        pass
                self._release_session_leases_best_effort(bus=bus, actor_id=actor_id, lease_id=session.lease_id, pool_lease_ids=session.pool_lease_ids)
                self._sessions.save_session(self._clear_claim_fields(session, now_iso=now_iso))
            self._record_audit(AuditEvent(timestamp=now_iso, agent_id=spec.id, action="emit", outcome="ERROR", detail=f"Stale fence on emit (auto-nacked): {_short_reason(str(exc), max_len=180)}"))
            raise

        acked_id: str | None = None
        released = False
        if session is not None and complete_claim:
            if session.claimed_envelope_id:
                bus.ack(envelope_id=session.claimed_envelope_id, actor_id=actor_id)
                acked_id = session.claimed_envelope_id
            if session.lease_id or session.pool_lease_ids:
                self._release_session_leases_best_effort(bus=bus, actor_id=actor_id, lease_id=session.lease_id, pool_lease_ids=session.pool_lease_ids)
                released = True
            self._sessions.save_session(self._clear_claim_fields(session, now_iso=now_iso))

        self._record_audit(AuditEvent(timestamp=now_iso, agent_id=spec.id, action="emit", outcome="OK", duration_ms=duration_ms, detail=f"emitted={emitted.id} to={to} acked={acked_id or 'none'}", cost_usd=cost_usd, tokens_in=tokens_in, tokens_out=tokens_out, model=model, tokens_thinking=tokens_thinking, tokens_cache_read=tokens_cache_read, thinking_summary=scrubbed_thinking, thinking_uri=thinking_uri))
        return EmitResult(
            agent_id=spec.id,
            session_id=session.session_id if session else "",
            actor_id=actor_id,
            envelope=emitted,
            acked_envelope_id=acked_id,
            released_leases=released,
        )

    def _teardown_sandbox_best_effort(self, spec: AgentSpec, wt_path: Path) -> None:
        if spec.sandbox_policy not in {"docker_sandbox", "container_sandbox"}:
            return
        try:
            self._sandbox.down(spec, self._workspace_root, target_dir=wt_path)
        except (HarnessError, OSError):  # allow-silent-except: best-effort container teardown before worktree removal
            return

    def fail_claim(
        self,
        agent_id: str,
        *,
        reason: str = "",
        requeue: bool = True,
        remove_worktree: bool = False,
        session_id: str | None = None,
    ) -> SessionRecord:
        """Explicitly nack an active claim, release leases, and optionally prune temp worktree."""
        spec = self._registry.get_spec(agent_id)
        bus = self._require_bus()
        session = self._resolve_target_session(spec.id, session_id=session_id)
        actor_id = self._actor_id(spec)
        now_iso = format_utc_iso(self._clock.now())

        if session.claimed_envelope_id:
            bus.nack(
                envelope_id=session.claimed_envelope_id,
                actor_id=actor_id,
                requeue=requeue,
                reason=reason or "explicit_fail_claim",
            )
        self._release_session_leases_best_effort(
            bus=bus,
            actor_id=actor_id,
            lease_id=session.lease_id,
            pool_lease_ids=session.pool_lease_ids,
        )
        if remove_worktree and session.worktree_path:
            self._teardown_sandbox_best_effort(spec, Path(session.worktree_path))
            base_repo = (
                resolve_workspace_path(self._workspace_root, spec.sandbox_project_dir)
                if spec.sandbox_project_dir
                else self._workspace_root
            )
            self._command_runner.run(
                ("git", "-C", str(base_repo), "worktree", "remove", "--force", session.worktree_path),
                self._workspace_root,
                30,
            )
        cleared = self._clear_claim_fields(session, now_iso=now_iso)
        if remove_worktree:
            cleared = replace(cleared, worktree_path=None)
        self._sessions.save_session(cleared)
        self._record_audit(
            AuditEvent(
                timestamp=now_iso,
                agent_id=spec.id,
                action="fail_claim",
                outcome="NACKED",
                detail=f"env={session.claimed_envelope_id or 'none'} reason={reason or 'explicit_fail_claim'}",
            )
        )
        return cleared

    # ---- v0.4 Human Driver (HITL + 2.C Idempotency) & Post-Merge Worktree Pruning ----

    def human_inbox(self, *, role: str = "human.approver", limit: int = 50) -> list[BusEnvelopeView]:
        """List ready bus envelopes addressed to role:<role>."""
        clean_role = role.strip()
        if not BUS_TOKEN_RE.fullmatch(clean_role):
            raise SpecValidationError(f"Invalid human role capability: {role!r}.")
        if isinstance(limit, bool) or limit < 1:
            raise SpecValidationError("limit must be >= 1.")
        return self._require_bus().list_envelopes(status="ready", to=f"role:{clean_role}", limit=limit)

    def human_deliver(
        self,
        *,
        role: str = "human.approver",
        limit: int = 50,
        notifier: HumanNotifierPort | None = None,
    ) -> list[HumanDeliveryRecord]:
        """Deliver ready human inbox envelopes idempotently without prematurely acking."""
        target = notifier or self._human_notifier
        if target is None:
            raise HarnessError("HumanNotifierPort is not configured.")
        envelopes = self.human_inbox(role=role, limit=limit)
        records: list[HumanDeliveryRecord] = []
        for env in envelopes:
            rec = target.deliver(
                idempotency_key=env.id,
                title=f"[{env.kind}] {env.from_actor} -> {env.to}",
                body=env.payload_summary,
                metadata=(("envelope_id", env.id), ("trace_id", env.trace_id), ("from_actor", env.from_actor)),
            )
            records.append(rec)
        return records

    def human_decide(
        self,
        envelope_id: str,
        *,
        actor: str,
        decision: Literal["approved", "rejected"],
        note: str,
        to: str | None = None,
        role: str = "human.approver",
    ) -> HumanDecisionResult:
        """Claim exact target envelope, publish scrubbed approval_ack, and ack original."""
        clean_actor = actor.strip()
        if not clean_actor.startswith("human:") or not BUS_TOKEN_RE.fullmatch(clean_actor[len("human:") :]):
            raise SpecValidationError(f"Invalid human actor ID {actor!r}: expected 'human:<id>'.")
        if decision not in {"approved", "rejected"}:
            raise SpecValidationError(f"Decision must be 'approved' or 'rejected', got {decision!r}.")
        clean_env_id = envelope_id.strip()
        if not clean_env_id:
            raise SpecValidationError("envelope_id must be non-empty.")

        bus = self._require_bus()
        matches = [e for e in bus.list_envelopes(status=None, limit=500) if e.id == clean_env_id]
        if not matches:
            raise SpecValidationError(f"Envelope {clean_env_id!r} not found on bus.")
        target = matches[0]
        if target.status == "ready":
            cap = target.to[len("role:") :] if target.to.startswith("role:") else role.strip()
            claimed = bus.claim(actor_id=clean_actor, capabilities=(cap,), lease_seconds=300, envelope_id=clean_env_id)
            if claimed is None or claimed.id != clean_env_id:
                raise StaleFenceOrClaimError(f"Could not claim target envelope {clean_env_id!r}.")
        elif target.status == "leased":
            if target.claimed_by and target.claimed_by != clean_actor:
                raise StaleFenceOrClaimError(f"Envelope {clean_env_id!r} is leased by {target.claimed_by!r}.")
        else:
            raise StaleFenceOrClaimError(f"Envelope {clean_env_id!r} has status {target.status!r}; cannot decide.")

        clean_note = self._guardrails.scrub_secrets(note.strip() or decision)
        dest = (to or target.from_actor).strip()
        tag = "APPROVED" if decision == "approved" else "REJECTED"
        ack_env = bus.publish(
            from_actor=clean_actor,
            to=dest,
            kind="approval_ack",
            summary=f"[{tag}] {clean_note}",
            parent_id=clean_env_id,
            driver="human",
        )
        bus.ack(envelope_id=clean_env_id, actor_id=clean_actor)
        self._record_audit(
            AuditEvent(
                timestamp=format_utc_iso(self._clock.now()),
                agent_id=clean_actor,
                action="human_decide",
                outcome="OK",
                detail=f"env={clean_env_id} decision={decision} ack={ack_env.id} to={dest}",
            )
        )
        return HumanDecisionResult(
            envelope_id=clean_env_id,
            ack_envelope_id=ack_env.id,
            actor_id=clean_actor,
            decision=decision,
            to=dest,
            note=clean_note,
        )

    def prune_worktree(
        self,
        agent_id: str,
        *,
        session_id: str | None = None,
        delete_branch: bool = False,
    ) -> PruneWorktreeResult:
        """Safely remove an emitted worktree after claim/lease release."""
        spec = self._registry.get_spec(agent_id)
        target: SessionRecord | None = None
        if session_id is not None:
            rec = self._sessions.get_session(session_id)
            if rec is None or rec.agent_id != spec.id:
                raise SessionNotFoundError(f"Session {session_id!r} not found for agent {spec.id!r}.")
            target = rec
        else:
            with_wt = [r for r in self._sessions.list_sessions(agent_id=spec.id) if r.worktree_path]
            if not with_wt:
                raise SessionNotFoundError(f"No session with worktree found for agent {spec.id!r}.")
            target = with_wt[-1]

        if not target.worktree_path:
            raise WorkspaceLeaseError(f"Session {target.session_id!r} has no worktree_path to prune.")
        if target.claimed_envelope_id or target.lease_id or target.pool_lease_ids:
            raise WorkspaceLeaseError(
                f"Cannot prune worktree for {target.session_id!r}: active claim or lease still held."
            )

        wt_root = (self._var_dir / "worktrees").resolve(strict=False)
        wt_path = Path(target.worktree_path).resolve(strict=False)
        if not wt_path.is_relative_to(wt_root):
            raise WorkspaceLeaseError(f"Refusing to prune path outside worktrees dir: {target.worktree_path!r}")

        base_repo = resolve_workspace_path(self._workspace_root, spec.sandbox_project_dir) if spec.sandbox_project_dir else self._workspace_root
        self._teardown_sandbox_best_effort(spec, wt_path)
        if wt_path.exists():
            res = self._command_runner.run(("git", "-C", str(base_repo), "worktree", "remove", "--force", str(wt_path)), self._workspace_root, 30)
            if res.timed_out or res.error or res.returncode != 0:
                detail = res.error or res.stderr.strip() or f"exit {res.returncode}"
                raise WorkspaceLeaseError(f"git worktree remove failed for {wt_path}: {detail}")
        else:
            self._command_runner.run(("git", "-C", str(base_repo), "worktree", "prune"), self._workspace_root, 30)

        branch_deleted = False
        if delete_branch and target.worktree_branch and target.worktree_branch.startswith("mesh/"):
            br_res = self._command_runner.run(("git", "-C", str(base_repo), "branch", "-D", target.worktree_branch), self._workspace_root, 30)
            if not br_res.timed_out and not br_res.error and br_res.returncode == 0:
                branch_deleted = True

        now_iso = format_utc_iso(self._clock.now())
        updated = replace(
            target,
            updated_at=now_iso,
            worktree_path=None,
            worktree_branch=None if branch_deleted else target.worktree_branch,
        )
        self._sessions.save_session(updated)
        self._record_audit(
            AuditEvent(
                timestamp=now_iso,
                agent_id=spec.id,
                action="prune_worktree",
                outcome="WORKTREE_PRUNED",
                detail=f"session={target.session_id} path={wt_path} branch_deleted={branch_deleted}",
            )
        )
        return PruneWorktreeResult(
            agent_id=spec.id,
            session_id=target.session_id,
            worktree_path=str(wt_path),
            worktree_branch=target.worktree_branch,
            branch_deleted=branch_deleted,
        )
