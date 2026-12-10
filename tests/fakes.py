"""Deterministic in-memory fakes implementing all agent-harness ports."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from agent_harness.adapters.guardrails_regex import RegexGuardrails
from agent_harness.domain import (
    AgentNotFoundError,
    AgentSpec,
    BusEnvelopeView,
    BusLeaseGrant,
    CommandResult,
    DueReminder,
    GuardrailReport,
    MemoryHit,
    RuntimeAdapterError,
    RuntimeHandle,
    RuntimeState,
    SandboxCheck,
    SessionRecord,
    StaleFenceOrClaimError,
)


class FakeClock:
    def __init__(self, initial: datetime | None = None) -> None:
        self._now = initial or datetime(2026, 12, 9, 12, 0, 0, tzinfo=timezone.utc)

    def now(self) -> datetime:
        return self._now

    def advance(self, *, seconds: int = 0, minutes: int = 0) -> datetime:
        self._now = self._now + timedelta(seconds=seconds, minutes=minutes)
        return self._now


class FakeIdGen:
    def __init__(self) -> None:
        self._counters: dict[str, int] = {}

    def new_id(self, prefix: str) -> str:
        nxt = self._counters.get(prefix, 0) + 1
        self._counters[prefix] = nxt
        return f"{prefix}-{nxt:03d}"


class FakeRegistry:
    def __init__(self, specs: list[AgentSpec] | None = None) -> None:
        self._specs: dict[str, AgentSpec] = {s.id: s for s in (specs or [])}

    def add(self, spec: AgentSpec) -> None:
        self._specs[spec.id] = spec

    def list_specs(self) -> list[AgentSpec]:
        return [self._specs[k] for k in sorted(self._specs)]

    def get_spec(self, agent_id: str) -> AgentSpec:
        spec = self._specs.get(agent_id)
        if spec is None:
            raise AgentNotFoundError(f"Agent {agent_id!r} not found.")
        return spec


class FakeSessionStore:
    def __init__(self, initial: list[SessionRecord] | None = None) -> None:
        self._records: list[SessionRecord] = list(initial or [])
        self.write_calls: int = 0

    def list_sessions(self, agent_id: str | None = None) -> list[SessionRecord]:
        if agent_id is None:
            return list(self._records)
        return [r for r in self._records if r.agent_id == agent_id]

    def get_session(self, session_id: str) -> SessionRecord | None:
        for rec in self._records:
            if rec.session_id == session_id:
                return rec
        return None

    def save_session(self, record: SessionRecord) -> None:
        self.save_sessions((record,))

    def save_sessions(self, records: Sequence[SessionRecord]) -> None:
        self.write_calls += 1
        for record in records:
            replaced = False
            for idx, existing in enumerate(self._records):
                if existing.session_id == record.session_id:
                    self._records[idx] = record
                    replaced = True
                    break
            if not replaced:
                self._records.append(record)


@dataclass
class RecordedCreateCall:
    title: str
    prompt: str
    model: str | None
    tags: tuple[str, ...]
    pin: bool


class FakeRuntime:
    def __init__(
        self,
        name: str = "antigravity",
        *,
        create_error: Exception | None = None,
        state_error: Exception | None = None,
        archive_error: Exception | None = None,
        emit_conversation_id: bool = True,
    ) -> None:
        self.name = name
        self.create_error = create_error
        self.state_error = state_error
        self.archive_error = archive_error
        self.emit_conversation_id = emit_conversation_id
        self.created: list[RecordedCreateCall] = []
        self.archived_ids: list[str] = []
        self.states: dict[str, RuntimeState] = {}
        self._seq = 0

    def create_session(
        self,
        *,
        title: str,
        prompt: str,
        model: str | None,
        tags: tuple[str, ...],
        pin: bool,
    ) -> RuntimeHandle:
        self.created.append(
            RecordedCreateCall(
                title=title,
                prompt=prompt,
                model=model,
                tags=tags,
                pin=pin,
            )
        )
        if self.create_error is not None:
            raise self.create_error
        conv_id: str | None = None
        if self.emit_conversation_id:
            self._seq += 1
            conv_id = f"conv-{self._seq:03d}"
            self.states[conv_id] = RuntimeState(
                status="RUN_STATE_RUNNING",
                summary=f"Active: {title}",
                pinned=pin,
            )
        return RuntimeHandle(
            conversation_id=conv_id,
            runtime=self.name,
            title=title,
            output=prompt if not self.emit_conversation_id else "",
        )

    def get_state(self, conversation_id: str) -> RuntimeState:
        if self.state_error is not None:
            raise self.state_error
        state = self.states.get(conversation_id)
        if state is None:
            raise RuntimeAdapterError(f"Unknown conversation {conversation_id!r}")
        return state

    def archive_session(self, conversation_id: str) -> None:
        if self.archive_error is not None:
            raise self.archive_error
        self.archived_ids.append(conversation_id)
        if conversation_id in self.states:
            prev = self.states[conversation_id]
            self.states[conversation_id] = RuntimeState(
                status="RUN_STATE_IDLE",
                summary=prev.summary,
                archived=True,
                pinned=prev.pinned,
            )


@dataclass
class SavedSessionNote:
    note_id: str
    title: str
    body: str
    tags: tuple[str, ...]
    source_agent: str


class FakeMemory:
    def __init__(
        self,
        *,
        reminders: list[DueReminder] | None = None,
        hits: list[MemoryHit] | None = None,
        due_error: Exception | None = None,
        recall_error: Exception | None = None,
    ) -> None:
        self.reminders = list(reminders or [])
        self.hits = list(hits or [])
        self.due_error = due_error
        self.recall_error = recall_error
        self.recall_calls: list[tuple[str, int]] = []
        self.saved_notes: list[SavedSessionNote] = []

    def due(self) -> list[DueReminder]:
        if self.due_error is not None:
            raise self.due_error
        return list(self.reminders)

    def recall_sessions(self, query: str, limit: int) -> list[MemoryHit]:
        self.recall_calls.append((query, limit))
        if self.recall_error is not None:
            raise self.recall_error
        return list(self.hits[:limit])

    def remember_session(
        self,
        *,
        title: str,
        body: str,
        tags: tuple[str, ...],
        source_agent: str,
        note_id: str | None = None,
    ) -> str:
        resolved_id = note_id or f"handoff-{len(self.saved_notes) + 1:03d}"
        self.saved_notes.append(
            SavedSessionNote(
                note_id=resolved_id,
                title=title,
                body=body,
                tags=tags,
                source_agent=source_agent,
            )
        )
        return resolved_id


class FakeSandbox:
    def __init__(self, *, ready: bool = True, detail: str = "ready") -> None:
        self.ready = ready
        self.detail = detail
        self.checked_agents: list[str] = []

    def check_ready(self, spec: AgentSpec, workspace_root: Path) -> SandboxCheck:
        del workspace_root
        self.checked_agents.append(spec.id)
        return SandboxCheck(ready=self.ready, policy=spec.sandbox_policy, detail=self.detail)


class FakeCommandRunner:
    def __init__(
        self,
        result: CommandResult | None = None,
        *,
        error_to_raise: Exception | None = None,
    ) -> None:
        self.result = result or CommandResult(
            argv=(),
            returncode=0,
            stdout="",
            stderr="",
        )
        self.error_to_raise = error_to_raise
        self.calls: list[tuple[tuple[str, ...], Path, int]] = []

    def run(
        self,
        argv: tuple[str, ...],
        cwd: Path,
        timeout_seconds: int,
    ) -> CommandResult:
        self.calls.append((argv, cwd, timeout_seconds))
        if self.error_to_raise is not None:
            raise self.error_to_raise
        return CommandResult(
            argv=argv,
            returncode=self.result.returncode,
            stdout=self.result.stdout,
            stderr=self.result.stderr,
            timed_out=self.result.timed_out,
            error=self.result.error,
        )


@dataclass
class FakeGuardrails:
    delegate: RegexGuardrails = field(default_factory=RegexGuardrails)

    def check_text(
        self,
        text: str,
        spec: AgentSpec,
        workspace_root: Path,
    ) -> GuardrailReport:
        return self.delegate.check_text(text, spec, workspace_root)

    def scrub_secrets(self, text: str) -> str:
        return self.delegate.scrub_secrets(text)


class FakeBus:
    """In-memory deterministic test double implementing BusPort."""

    def __init__(self) -> None:
        self.registered: list[tuple[str, str, tuple[str, ...], int]] = []
        self.queue: list[BusEnvelopeView] = []
        self.published: list[BusEnvelopeView] = []
        self.acked: list[tuple[str, str]] = []
        self.nacked: list[tuple[str, str, bool, str]] = []
        self.released: list[tuple[str, str]] = []
        self.active_leases: dict[str, BusLeaseGrant] = {}
        self.lease_outcomes_by_resource: dict[str, BusLeaseGrant] = {}
        self.extend_claim_error: Exception | None = None
        self.renew_lease_error: Exception | None = None
        self.publish_error: Exception | None = None
        self._seq = 0
        self._lease_seq = 0
        self._epoch_by_resource: dict[str, int] = {}

    def register_cell(
        self,
        *,
        cell_id: str,
        driver: str,
        capabilities: tuple[str, ...],
        ttl_seconds: int,
    ) -> str:
        self.registered.append((cell_id, driver, capabilities, ttl_seconds))
        return "2026-12-09T13:00:00Z"

    def heartbeat_cell(self, *, cell_id: str, ttl_seconds: int) -> str:
        return "2026-12-09T13:05:00Z"

    def claim(
        self,
        *,
        actor_id: str,
        capabilities: tuple[str, ...],
        lease_seconds: int,
    ) -> BusEnvelopeView | None:
        del actor_id, capabilities, lease_seconds
        if not self.queue:
            return None
        return self.queue.pop(0)

    def extend_claim(
        self,
        *,
        envelope_id: str,
        actor_id: str,
        lease_seconds: int,
    ) -> BusEnvelopeView:
        del actor_id, lease_seconds
        if self.extend_claim_error is not None:
            raise self.extend_claim_error
        return BusEnvelopeView(
            id=envelope_id,
            seq_id=1,
            trace_id="trc-1",
            parent_id=None,
            from_actor="cell:workstation/planner",
            to="role:executor",
            kind="task",
            ttl_hops=5,
            payload_summary="extended",
            status="leased",
            claim_expires_at="2026-12-09T12:30:00Z",
        )

    def ack(self, *, envelope_id: str, actor_id: str) -> BusEnvelopeView:
        self.acked.append((envelope_id, actor_id))
        return BusEnvelopeView(
            id=envelope_id,
            seq_id=1,
            trace_id="trc-1",
            parent_id=None,
            from_actor="cell:workstation/planner",
            to="role:executor",
            kind="task",
            ttl_hops=5,
            payload_summary="acked",
            status="acked",
        )

    def nack(
        self,
        *,
        envelope_id: str,
        actor_id: str,
        requeue: bool = True,
        reason: str = "",
    ) -> BusEnvelopeView:
        self.nacked.append((envelope_id, actor_id, requeue, reason))
        return BusEnvelopeView(
            id=envelope_id,
            seq_id=1,
            trace_id="trc-1",
            parent_id=None,
            from_actor="cell:workstation/planner",
            to="role:executor",
            kind="task",
            ttl_hops=5,
            payload_summary="nacked",
            status="ready" if requeue else "dead_letter",
        )

    def publish(
        self,
        *,
        from_actor: str,
        to: str,
        kind: str,
        summary: str,
        parent_id: str | None = None,
        context_uris: tuple[tuple[str, str], ...] = (),
        fencing_resource: str = "",
        fencing_epoch: int | None = None,
        driver: str = "",
        model: str = "",
        tokens_in: int = 0,
        tokens_out: int = 0,
        cost_usd: float = 0.0,
        tool_calls: tuple[str, ...] = (),
    ) -> BusEnvelopeView:
        del driver, model, tokens_in, tokens_out, cost_usd, tool_calls
        if self.publish_error is not None:
            raise self.publish_error
        self._seq += 1
        env = BusEnvelopeView(
            id=f"env-pub-{self._seq:03d}",
            seq_id=self._seq,
            trace_id="trc-1",
            parent_id=parent_id,
            from_actor=from_actor,
            to=to,
            kind=kind,
            ttl_hops=4,
            payload_summary=summary,
            context_uris=context_uris,
            fencing_resource=fencing_resource,
            fencing_epoch=fencing_epoch,
        )
        self.published.append(env)
        return env

    def acquire_lease(
        self,
        *,
        resource: str,
        holder: str,
        mode: str,
        capacity: int = 1,
        ttl_seconds: int = 300,
        enqueue_on_block: bool = True,
    ) -> BusLeaseGrant:
        del ttl_seconds, enqueue_on_block
        if resource in self.lease_outcomes_by_resource:
            return self.lease_outcomes_by_resource[resource]
        self._lease_seq += 1
        lid = f"lse-{self._lease_seq:03d}"
        epoch = self._epoch_by_resource.get(resource, 0)
        if mode == "WRITE":
            epoch += 1
            self._epoch_by_resource[resource] = epoch
        grant = BusLeaseGrant(
            acquired=True,
            lease_id=lid,
            resource=resource,
            holder=holder,
            mode=mode,
            capacity=capacity,
            fencing_epoch=epoch,
            expires_at="2026-12-09T12:15:00Z",
            reason="acquired",
        )
        self.active_leases[lid] = grant
        return grant

    def renew_lease(
        self,
        *,
        lease_id: str,
        holder: str,
        ttl_seconds: int = 300,
    ) -> BusLeaseGrant:
        del holder, ttl_seconds
        if self.renew_lease_error is not None:
            raise self.renew_lease_error
        existing = self.active_leases.get(lease_id)
        if existing is None:
            raise StaleFenceOrClaimError(f"Lease {lease_id!r} expired.")
        updated = BusLeaseGrant(
            acquired=True,
            lease_id=existing.lease_id,
            resource=existing.resource,
            holder=existing.holder,
            mode=existing.mode,
            capacity=existing.capacity,
            fencing_epoch=existing.fencing_epoch,
            expires_at="2026-12-09T12:45:00Z",
            reason="renewed",
        )
        self.active_leases[lease_id] = updated
        return updated

    def release_lease(self, *, lease_id: str, holder: str) -> bool:
        self.released.append((lease_id, holder))
        return self.active_leases.pop(lease_id, None) is not None
