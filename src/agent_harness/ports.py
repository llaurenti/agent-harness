"""Port interfaces (typing.Protocol) separating core services from adapters."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Protocol

from agent_harness.domain import (
    AgentSpec,
    AuditEvent,
    BusEnvelopeView,
    BusLeaseGrant,
    CommandResult,
    GuardrailReport,
    HumanDeliveryRecord,
    MemoryDocument,
    MemoryHit,
    MemoryPutReceipt,
    PauseState,
    RuntimeHandle,
    RuntimeState,
    SandboxCheck,
    SessionRecord,
)


class AgentRegistryPort(Protocol):
    """Loads and validates declarative AgentSpec manifests."""

    def list_specs(self) -> list[AgentSpec]: ...

    def get_spec(self, agent_id: str) -> AgentSpec: ...


class SessionStorePort(Protocol):
    """Persists durable SessionRecord bindings."""

    def list_sessions(self, agent_id: str | None = None) -> list[SessionRecord]: ...

    def get_session(self, session_id: str) -> SessionRecord | None: ...

    def save_session(self, record: SessionRecord) -> None: ...

    def save_sessions(self, records: Sequence[SessionRecord]) -> None: ...


class RuntimePort(Protocol):
    """Creates, inspects, and archives agent conversations/sessions."""

    name: str

    def create_session(
        self,
        *,
        title: str,
        prompt: str,
        model: str | None,
        tags: tuple[str, ...],
        pin: bool,
    ) -> RuntimeHandle: ...

    def get_state(self, conversation_id: str) -> RuntimeState: ...

    def archive_session(self, conversation_id: str) -> None: ...


class MemoryPort(Protocol):
    """Interfaces with pure Data-Plane agent-memory (no reminders or scheduler)."""

    def search(
        self,
        query: str,
        *,
        limit: int,
        read_scopes: tuple[str, ...],
        namespace: str | None = None,
        kind: str | None = None,
        tags: tuple[str, ...] = (),
        min_bm25: float | None = None,
        min_cosine: float | None = None,
    ) -> list[MemoryHit]: ...

    def record_inject(
        self,
        *,
        uris: Sequence[str],
        actor: str,
        read_scopes: tuple[str, ...],
        trace_id: str = "",
    ) -> int: ...

    def put(
        self,
        *,
        uri: str,
        kind: str,
        title: str,
        body: str,
        author: str,
        write_scopes: tuple[str, ...],
        tags: tuple[str, ...] = (),
        trace_id: str = "",
        envelope_id: str = "",
        source_uris: tuple[str, ...] = (),
        create_only: bool = False,
    ) -> MemoryPutReceipt: ...

    def get(
        self,
        uri: str,
        *,
        read_scopes: tuple[str, ...],
        expected_sha256: str | None = None,
    ) -> MemoryDocument: ...


class HumanNotifierPort(Protocol):
    """Crash-safe idempotent human alert delivery port (backlog 2.C)."""

    def deliver(
        self,
        *,
        idempotency_key: str,
        title: str,
        body: str,
        metadata: tuple[tuple[str, str], ...] = (),
    ) -> HumanDeliveryRecord: ...

    def list_deliveries(self, *, limit: int = 50) -> list[HumanDeliveryRecord]: ...


class KillSwitchPort(Protocol):
    """Fail-closed global and per-agent kill switch."""

    def check(self, agent_id: str | None = None) -> PauseState: ...

    def pause(self, *, agent_id: str | None, reason: str, paused_at: str) -> PauseState: ...

    def resume(self, *, agent_id: str | None) -> bool: ...


class AuditLogPort(Protocol):
    """Append-only structured audit trail for harness actions and ticks."""

    def append(self, event: AuditEvent) -> None: ...

    def tail(self, *, agent_id: str | None = None, limit: int = 20) -> list[AuditEvent]: ...


class SandboxPort(Protocol):
    """Manages and verifies sandbox policy readiness and container lifecycle."""

    def check_ready(
        self,
        spec: AgentSpec,
        workspace_root: Path,
        *,
        target_dir: Path | None = None,
    ) -> SandboxCheck: ...

    def ensure_up(
        self,
        spec: AgentSpec,
        workspace_root: Path,
        *,
        target_dir: Path | None = None,
    ) -> SandboxCheck: ...

    def exec_command(
        self,
        spec: AgentSpec,
        workspace_root: Path,
        argv: tuple[str, ...],
        *,
        target_dir: Path | None = None,
        timeout_seconds: int = 300,
    ) -> CommandResult: ...

    def verify(
        self,
        spec: AgentSpec,
        workspace_root: Path,
        *,
        target_dir: Path | None = None,
    ) -> SandboxCheck: ...

    def down(
        self,
        spec: AgentSpec,
        workspace_root: Path,
        *,
        target_dir: Path | None = None,
    ) -> SandboxCheck: ...


class GuardrailPort(Protocol):
    """Scans outbound text for secrets/forbidden terms and scrubs secrets."""

    def check_text(self, text: str, spec: AgentSpec, workspace_root: Path) -> GuardrailReport: ...

    def scrub_secrets(self, text: str) -> str: ...


class CommandRunnerPort(Protocol):
    """Executes shell=False argv commands with explicit timeout."""

    def run(self, argv: tuple[str, ...], cwd: Path, timeout_seconds: int) -> CommandResult: ...


class ClockPort(Protocol):
    """Provides the current timezone-aware UTC time."""

    def now(self) -> datetime: ...


class IdGenPort(Protocol):
    """Generates unique prefixed identifiers."""

    def new_id(self, prefix: str) -> str: ...


class BusPort(Protocol):
    """Interfaces with agent-bus for discovery, fenced leases, and causal envelopes."""

    def register_cell(self, *, cell_id: str, driver: str, capabilities: tuple[str, ...], ttl_seconds: int) -> str: ...

    def heartbeat_cell(self, *, cell_id: str, ttl_seconds: int) -> str: ...

    def claim(
        self,
        *,
        actor_id: str,
        capabilities: tuple[str, ...],
        lease_seconds: int,
        envelope_id: str | None = None,
    ) -> BusEnvelopeView | None: ...

    def extend_claim(self, *, envelope_id: str, actor_id: str, lease_seconds: int) -> BusEnvelopeView: ...

    def ack(self, *, envelope_id: str, actor_id: str) -> BusEnvelopeView: ...

    def nack(self, *, envelope_id: str, actor_id: str, requeue: bool = True, reason: str = "") -> BusEnvelopeView: ...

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
        ttl_hops: int | None = None,
        max_cost_usd: float = 0.0,
        duration_ms: int = 0,
        tokens_thinking: int = 0,
        tokens_cache_read: int = 0,
        thinking_summary: str = "",
        thinking_uri: str = "",
    ) -> BusEnvelopeView: ...

    def list_envelopes(
        self,
        *,
        status: str | None = None,
        to: str | None = None,
        limit: int = 50,
    ) -> list[BusEnvelopeView]: ...

    def acquire_lease(
        self,
        *,
        resource: str,
        holder: str,
        mode: str,
        capacity: int = 1,
        ttl_seconds: int = 300,
        enqueue_on_block: bool = True,
    ) -> BusLeaseGrant: ...

    def renew_lease(self, *, lease_id: str, holder: str, ttl_seconds: int = 300) -> BusLeaseGrant: ...

    def release_lease(self, *, lease_id: str, holder: str) -> bool: ...
