"""Pure domain models, typed errors, and manifest validation invariants."""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

SandboxPolicy = Literal["none", "host_exception", "docker_sandbox", "container_sandbox"]
SessionStatus = Literal["active", "archived", "superseded"]
RuntimeKind = Literal["antigravity", "prompt"]
ViolationSeverity = Literal["error", "warning"]
LoopSignalMode = Literal["exit_code", "nonempty_json"]
LoopOnSignal = Literal["notify", "dispatch"]
TickOutcome = Literal["NOOP", "SIGNAL", "ERROR", "PAUSED"]
KillSwitchScope = Literal["none", "global", "agent"]
WorkspaceStrategy = Literal["none", "in_place", "git_worktree"]
ResourceLeaseMode = Literal["READ", "WRITE"]

VALID_SANDBOX_POLICIES: frozenset[str] = frozenset({"none", "host_exception", "docker_sandbox", "container_sandbox"})
VALID_SESSION_STATUSES: frozenset[str] = frozenset({"active", "archived", "superseded"})
VALID_LOOP_SIGNAL_MODES: frozenset[str] = frozenset({"exit_code", "nonempty_json"})
VALID_LOOP_ON_SIGNAL: frozenset[str] = frozenset({"notify", "dispatch"})
VALID_WORKSPACE_STRATEGIES: frozenset[str] = frozenset({"none", "in_place", "git_worktree"})
VALID_RESOURCE_LEASE_MODES: frozenset[str] = frozenset({"READ", "WRITE"})
AGENT_ID_RE: re.Pattern[str] = re.compile(r"\A[a-z0-9][a-z0-9_-]{0,63}\Z")
_MEMORY_SEGMENT_RE: re.Pattern[str] = re.compile(r"\A[a-z0-9][a-z0-9._-]{0,63}\Z")
BUS_TOKEN_RE: re.Pattern[str] = re.compile(r"\A[a-z0-9][a-z0-9._-]{0,63}\Z")
BUS_DEST_PATTERN_RE: re.Pattern[str] = re.compile(
    r"\A(?:cell:[a-z0-9][a-z0-9._-]{0,63}/[a-z0-9][a-z0-9._-]{0,63}(?:\*)?|"
    r"(?:role|topic):[a-z0-9][a-z0-9._-]{0,94}(?:\*)?)\Z"
)
RESOURCE_ID_RE: re.Pattern[str] = re.compile(r"\A[a-z0-9][a-z0-9._:/-]{0,191}\Z")


def validate_memory_scope(raw: str) -> str:
    """Validate an agent-memory scope pattern (memory://*, memory://<prefix>/*, or exact URI)."""
    if not isinstance(raw, str) or not raw or len(raw) > 256:
        raise SpecValidationError(f"Invalid memory scope {raw!r}: must be 1..256 chars.")
    if any(ch.isspace() or ch in {"\x00", "\\", "%", "#", "?"} for ch in raw):
        raise SpecValidationError(f"Invalid memory scope {raw!r}: forbidden character.")
    if raw == "memory://*":
        return raw
    if not raw.startswith("memory://"):
        raise SpecValidationError(f"Invalid memory scope {raw!r}: must start with 'memory://'.")
    rest = raw[len("memory://") :]
    if rest.endswith("/*"):
        segs = rest[:-2].split("/")
        if not rest[:-2] or any(s in {"", ".", ".."} or s.lower().endswith(".md") or not _MEMORY_SEGMENT_RE.fullmatch(s) for s in segs):
            raise SpecValidationError(f"Invalid memory scope prefix {raw!r}.")
        return raw
    segs = rest.split("/")
    if len(segs) < 2 or any(s in {"", ".", ".."} or s.lower().endswith(".md") or not _MEMORY_SEGMENT_RE.fullmatch(s) for s in segs):
        raise SpecValidationError(f"Invalid canonical memory URI scope {raw!r}.")
    return raw


def parse_pool_spec(raw: str) -> tuple[str, int]:
    """Parse '<resource>' or '<resource>:<capacity>' into (resource, capacity)."""
    if not isinstance(raw, str) or not raw.strip():
        raise SpecValidationError("Pool spec must be a non-empty string.")
    text = raw.strip()
    resource = text
    capacity = 1
    if ":" in text:
        head, _, tail = text.rpartition(":")
        if tail.isdigit() and head:
            resource = head
            capacity = int(tail)
    if not RESOURCE_ID_RE.fullmatch(resource):
        raise SpecValidationError(f"Invalid pool resource identifier: {raw!r}.")
    if capacity < 1:
        raise SpecValidationError(f"Pool capacity must be >= 1 in {raw!r}.")
    return resource, capacity


def utc_now() -> datetime:
    """Return the current timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


def format_utc_iso(dt: datetime) -> str:
    """Format a datetime as a UTC RFC 3339 / ISO-8601 string ending in 'Z'."""
    aware = dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    return aware.isoformat().replace("+00:00", "Z")


def resolve_workspace_path(workspace_root: Path, raw: str) -> Path:
    """Resolve a configured path against workspace_root and enforce containment.

    Both relative and absolute paths (after resolving symlinks) must stay inside
    workspace_root. Intra-workspace symlinks are permitted; symlinks targeting
    locations outside workspace_root are rejected.
    """
    if not isinstance(raw, str):
        raise SpecValidationError(f"Path must be a string, got {type(raw).__name__}.")
    if "\x00" in raw:
        raise SpecValidationError(f"Path contains NUL byte: {raw!r}")
    root_str = os.fspath(workspace_root)
    if isinstance(root_str, str) and "\x00" in root_str:
        raise SpecValidationError("workspace_root contains NUL byte.")
    try:
        root_real = workspace_root.resolve(strict=False)
        raw_path = Path(raw)
        candidate = raw_path if raw_path.is_absolute() else (workspace_root / raw_path)
        resolved = candidate.resolve(strict=False)
    except (OSError, ValueError, RuntimeError) as exc:
        raise SpecValidationError(f"Invalid path {raw!r}: {exc}") from exc
    if not resolved.is_relative_to(root_real):
        raise SpecValidationError(f"Path escapes workspace root: {raw!r}")
    return resolved


class HarnessError(Exception):
    """Base error for all agent-harness domain failures."""


class SpecValidationError(HarnessError):
    """Raised when an AgentSpec or input fails validation."""


class AgentNotFoundError(HarnessError):
    """Raised when a requested agent manifest cannot be found."""


class ActiveSessionExistsError(HarnessError):
    """Raised when spawning an agent that already has an active session without force."""

    def __init__(self, *, agent_id: str, session_id: str, conversation_id: str | None) -> None:
        self.agent_id = agent_id
        self.session_id = session_id
        self.conversation_id = conversation_id
        conv_desc = conversation_id or "none"
        super().__init__(
            f"Agent {agent_id!r} already has an active session "
            f"(session_id={session_id}, conversation_id={conv_desc}). "
            f"Archive it first or pass --force to supersede it."
        )


class SessionNotFoundError(HarnessError):
    """Raised when a target SessionRecord does not exist for the agent."""


class SandboxPolicyError(HarnessError):
    """Raised when the configured sandbox policy prevents spawning."""


class RuntimeAdapterError(HarnessError):
    """Raised when a runtime adapter fails to communicate or handle a request."""


class KillSwitchError(HarnessError):
    """Raised fail-closed when a global or per-agent kill switch is active."""

    def __init__(self, *, scope: Literal["global", "agent"], agent_id: str | None, reason: str, paused_at: str) -> None:
        self.scope = scope
        self.agent_id = agent_id
        self.reason = reason
        self.paused_at = paused_at
        target = "global workspace" if scope == "global" else f"agent {agent_id!r}"
        why = f": {reason}" if reason else ""
        when = f" (paused_at={paused_at})" if paused_at else ""
        super().__init__(f"Kill switch active for {target}{why}{when}.")


class BudgetCircuitOpenError(HarnessError):
    """Raised fail-closed when rolling 24h run or USD budget ceiling is exceeded."""


class RoutingPermissionError(HarnessError):
    """Raised fail-closed when an outbound bus emission violates [bus].emits_allowed."""


class WorkspaceLeaseError(HarnessError):
    """Raised fail-closed when workspace/pool lease or git worktree acquisition fails."""


class StaleFenceOrClaimError(HarnessError):
    """Raised fail-closed when a WRITE fencing epoch or consumer claim lease is stale/expired."""


class GuardrailBlockedError(HarnessError):
    """Raised fail-closed when outbound emission fails secret or forbidden-term guardrails."""


def _is_int_min(val: object, minimum: int) -> bool:
    return not isinstance(val, bool) and isinstance(val, int) and val >= minimum


@dataclass(frozen=True)
class AgentSpec:
    """Declarative specification for a managed agent loaded from agent.toml."""

    id: str
    name: str
    role: str
    playbook: str
    model_tier: str = "flash"
    pin_conversation: bool = False
    tags: tuple[str, ...] = ()
    skills: tuple[str, ...] = ()
    context_files: tuple[str, ...] = ()
    status_command: tuple[str, ...] = ()
    status_timeout_seconds: int = 10
    memory_namespace: str = ""
    memory_tags: tuple[str, ...] = ()
    memory_recall_query: str = ""
    memory_recall_limit: int = 3
    memory_read_scopes: tuple[str, ...] = ()
    memory_write_scopes: tuple[str, ...] = ()
    memory_rag_enabled: bool = False
    memory_min_bm25: float | None = None
    memory_min_cosine: float | None = None
    sandbox_policy: SandboxPolicy = "none"
    sandbox_project_dir: str = ""
    sandbox_justification: str = ""
    sandbox_policy_file: str = ""
    sandbox_net: str = ""
    approval_gates: tuple[str, ...] = ()
    guardrails_file: str | None = None
    local_guardrails_file: str | None = None
    max_draft_sentences: int | None = None
    loop_tick_command: tuple[str, ...] = ()
    loop_timeout_seconds: int = 30
    loop_signal_mode: LoopSignalMode = "exit_code"
    loop_signal_exit_codes: tuple[int, ...] = (10,)
    loop_on_signal: LoopOnSignal = "notify"
    loop_notify_to: str = "role:human.approver"
    manifest_path: str = ""
    loop_dispatch_to: str = ""
    loop_dispatch_ttl_hops: int | None = None
    loop_dispatch_max_cost_usd: float | None = None
    bus_node_id: str = "workstation"
    bus_capabilities: tuple[str, ...] = ()
    bus_subscribes: tuple[str, ...] = ()
    bus_emits_allowed: tuple[str, ...] = ()
    bus_claim_lease_seconds: int = 300
    bus_discovery_ttl_seconds: int = 600
    workspace_strategy: WorkspaceStrategy = "none"
    fenced_resource: str = ""
    lease_mode: ResourceLeaseMode = "WRITE"
    lease_ttl_seconds: int = 900
    required_pools: tuple[str, ...] = ()
    budget_max_runs_per_day: int | None = None
    budget_max_cost_usd_per_day: float | None = None

    def effective_memory_read_scopes(self) -> tuple[str, ...]:
        """Return explicit memory_read_scopes or deterministic session/namespace defaults."""
        if self.memory_read_scopes:
            return self.memory_read_scopes
        scopes = [f"memory://sessions/{self.id}/*"]
        ns = self.memory_namespace.strip().lower()
        if ns and ns != "sessions" and not ns.endswith(".md") and _MEMORY_SEGMENT_RE.fullmatch(ns):
            extra = f"memory://{ns}/*"
            if extra not in scopes:
                scopes.append(extra)
        return tuple(scopes)

    def effective_memory_write_scopes(self) -> tuple[str, ...]:
        """Return explicit memory_write_scopes or deterministic session write default."""
        return self.memory_write_scopes or (f"memory://sessions/{self.id}/*",)

    def validate(self, workspace_root: Path) -> None:
        """Validate all manifest invariants against workspace_root."""
        errors: list[str] = []

        if not isinstance(self.id, str) or not AGENT_ID_RE.fullmatch(self.id):
            errors.append(f"agent.id {self.id!r} must match {AGENT_ID_RE.pattern!r}.")
        for fname, fval in (("agent.name", self.name), ("agent.role", self.role), ("agent.model_tier", self.model_tier)):
            if not isinstance(fval, str) or not fval.strip():
                errors.append(f"{fname} must be a non-empty string.")

        self._validate_required_file(field_name="instructions.playbook", raw_path=self.playbook, workspace_root=workspace_root, errors=errors)
        for idx, skill in enumerate(self.skills):
            self._validate_required_file(field_name=f"instructions.skills[{idx}]", raw_path=skill, workspace_root=workspace_root, errors=errors)

        for idx, ctx in enumerate(self.context_files):
            if not isinstance(ctx, str) or not ctx.strip():
                errors.append(f"instructions.context_files[{idx}] must be a non-empty string.")
                continue
            try:
                resolve_workspace_path(workspace_root, ctx)
            except SpecValidationError as exc:
                errors.append(f"instructions.context_files[{idx}]: {exc}")

        if not isinstance(self.status_command, tuple):
            errors.append("instructions.status_command must be a tuple of non-empty strings.")
        elif self.status_command:
            for idx, part in enumerate(self.status_command):
                if not isinstance(part, str) or not part.strip():
                    errors.append(f"instructions.status_command[{idx}] must be a non-empty string.")
                elif "\x00" in part:
                    errors.append(f"instructions.status_command[{idx}] contains NUL byte.")
            first = self.status_command[0]
            if isinstance(first, str) and "\x00" not in first and "/" in first:
                try:
                    resolve_workspace_path(workspace_root, first)
                except SpecValidationError as exc:
                    errors.append(f"instructions.status_command[0]: {exc}")

        if not _is_int_min(self.status_timeout_seconds, 1):
            errors.append("instructions.status_timeout_seconds must be a positive integer.")

        if not _is_int_min(self.memory_recall_limit, 0):
            errors.append("memory.recall_limit must be an integer >= 0.")
        for field_label, scopes in (("memory.read_scopes", self.memory_read_scopes), ("memory.write_scopes", self.memory_write_scopes)):
            for idx, pat in enumerate(scopes):
                try:
                    validate_memory_scope(pat)
                except SpecValidationError as exc:
                    errors.append(f"{field_label}[{idx}]: {exc}")
        if not isinstance(self.memory_rag_enabled, bool):
            errors.append("memory.rag_enabled must be a boolean.")
        for fname, fval in (("memory.min_bm25", self.memory_min_bm25), ("memory.min_cosine", self.memory_min_cosine)):
            if fval is not None and (isinstance(fval, bool) or not isinstance(fval, (int, float)) or not math.isfinite(fval) or fval < 0.0):
                errors.append(f"{fname} must be a non-negative finite number.")

        if self.sandbox_policy not in VALID_SANDBOX_POLICIES:
            errors.append(f"sandbox.policy {self.sandbox_policy!r} must be one of {sorted(VALID_SANDBOX_POLICIES)}.")
        elif self.sandbox_policy == "host_exception" and (not isinstance(self.sandbox_justification, str) or not self.sandbox_justification.strip()):
            errors.append("sandbox.justification is required when sandbox.policy is 'host_exception'.")
        elif self.sandbox_policy in {"docker_sandbox", "container_sandbox"} and (not isinstance(self.sandbox_project_dir, str) or not self.sandbox_project_dir.strip()):
            errors.append(f"sandbox.project_dir is required when sandbox.policy is {self.sandbox_policy!r}.")

        resolved_proj: Path | None = None
        if self.sandbox_project_dir:
            try:
                resolved_proj = resolve_workspace_path(workspace_root, self.sandbox_project_dir)
            except SpecValidationError as exc:
                errors.append(f"sandbox.project_dir: {exc}")
        if not isinstance(self.sandbox_net, str) or self.sandbox_net not in {"", "none", "allowlist"}:
            errors.append(f"sandbox.net {self.sandbox_net!r} must be one of ['', 'allowlist', 'none'].")
        if self.sandbox_policy_file:
            try:
                resolved_pf = resolve_workspace_path(workspace_root, self.sandbox_policy_file)
                if resolved_proj is not None and resolved_pf.is_relative_to(resolved_proj):
                    errors.append(f"sandbox.policy_file must not be inside sandbox.project_dir: {self.sandbox_policy_file!r}.")
            except SpecValidationError as exc:
                errors.append(f"sandbox.policy_file: {exc}")

        if self.guardrails_file is not None:
            self._validate_required_file(field_name="safety.guardrails_file", raw_path=self.guardrails_file, workspace_root=workspace_root, errors=errors)
        if self.local_guardrails_file is not None:
            if not isinstance(self.local_guardrails_file, str) or not self.local_guardrails_file.strip():
                errors.append("safety.local_guardrails_file must be a non-empty string when set.")
            else:
                try:
                    resolve_workspace_path(workspace_root, self.local_guardrails_file)
                except SpecValidationError as exc:
                    errors.append(f"safety.local_guardrails_file: {exc}")

        if self.max_draft_sentences is not None and not _is_int_min(self.max_draft_sentences, 1):
            errors.append("safety.max_draft_sentences must be an integer >= 1.")

        if not isinstance(self.loop_tick_command, tuple):
            errors.append("loop.tick_command must be a tuple of non-empty strings.")
        elif self.loop_tick_command:
            for idx, part in enumerate(self.loop_tick_command):
                if not isinstance(part, str) or not part.strip():
                    errors.append(f"loop.tick_command[{idx}] must be a non-empty string.")
                elif "\x00" in part:
                    errors.append(f"loop.tick_command[{idx}] contains NUL byte.")
            first = self.loop_tick_command[0]
            if isinstance(first, str) and "\x00" not in first and "/" in first:
                try:
                    resolve_workspace_path(workspace_root, first)
                except SpecValidationError as exc:
                    errors.append(f"loop.tick_command[0]: {exc}")

        if not _is_int_min(self.loop_timeout_seconds, 1):
            errors.append("loop.timeout_seconds must be a positive integer.")
        if self.loop_signal_mode not in VALID_LOOP_SIGNAL_MODES:
            errors.append(f"loop.signal_mode {self.loop_signal_mode!r} must be one of {sorted(VALID_LOOP_SIGNAL_MODES)}.")
        if not isinstance(self.loop_signal_exit_codes, tuple):
            errors.append("loop.signal_exit_codes must be a tuple of integers (1..255).")
        else:
            for idx, code in enumerate(self.loop_signal_exit_codes):
                if isinstance(code, bool) or not isinstance(code, int) or not (1 <= code <= 255):
                    errors.append(f"loop.signal_exit_codes[{idx}] must be an integer between 1 and 255.")
        if self.loop_on_signal not in VALID_LOOP_ON_SIGNAL:
            errors.append(f"loop.on_signal {self.loop_on_signal!r} must be one of {sorted(VALID_LOOP_ON_SIGNAL)}.")
        if not isinstance(self.loop_notify_to, str) or "*" in self.loop_notify_to or not BUS_DEST_PATTERN_RE.fullmatch(self.loop_notify_to.strip()):
            errors.append("loop.notify_to must be an exact bus destination (cell:*, role:*, or topic:* without '*').")
        if self.loop_dispatch_ttl_hops is not None and (isinstance(self.loop_dispatch_ttl_hops, bool) or not isinstance(self.loop_dispatch_ttl_hops, int) or not (1 <= self.loop_dispatch_ttl_hops <= 32)):
            errors.append("loop.dispatch_ttl_hops must be an integer in 1..32.")
        if self.loop_dispatch_max_cost_usd is not None and (isinstance(self.loop_dispatch_max_cost_usd, bool) or not isinstance(self.loop_dispatch_max_cost_usd, (int, float)) or self.loop_dispatch_max_cost_usd < 0.0):
            errors.append("loop.dispatch_max_cost_usd must be a number >= 0.0.")
        if self.loop_on_signal == "dispatch":
            if not isinstance(self.loop_dispatch_to, str) or not BUS_DEST_PATTERN_RE.fullmatch(self.loop_dispatch_to.strip()):
                errors.append("loop.dispatch_to must be a valid bus destination (cell:*, role:*, or topic:*) when loop.on_signal is 'dispatch'.")
        elif self.loop_dispatch_to and (not isinstance(self.loop_dispatch_to, str) or not BUS_DEST_PATTERN_RE.fullmatch(self.loop_dispatch_to.strip())):
            errors.append("loop.dispatch_to must be a valid bus destination when set.")

        if not isinstance(self.bus_node_id, str) or not BUS_TOKEN_RE.fullmatch(self.bus_node_id.strip()):
            errors.append(f"bus.node_id {self.bus_node_id!r} must match {BUS_TOKEN_RE.pattern!r}.")
        for idx, cap in enumerate(self.bus_capabilities):
            if not isinstance(cap, str) or not BUS_TOKEN_RE.fullmatch(cap.strip()):
                errors.append(f"bus.capabilities[{idx}] {cap!r} is invalid.")
        for idx, sub in enumerate(self.bus_subscribes):
            if not isinstance(sub, str) or not BUS_DEST_PATTERN_RE.fullmatch(sub.strip()):
                errors.append(f"bus.subscribes[{idx}] {sub!r} is invalid.")
        for idx, dst in enumerate(self.bus_emits_allowed):
            if not isinstance(dst, str) or not BUS_DEST_PATTERN_RE.fullmatch(dst.strip()):
                errors.append(f"bus.emits_allowed[{idx}] {dst!r} is invalid.")
        if not _is_int_min(self.bus_claim_lease_seconds, 1):
            errors.append("bus.claim_lease_seconds must be a positive integer.")
        if not _is_int_min(self.bus_discovery_ttl_seconds, 1):
            errors.append("bus.discovery_ttl_seconds must be a positive integer.")

        if self.workspace_strategy not in VALID_WORKSPACE_STRATEGIES:
            errors.append(f"resources.workspace_strategy {self.workspace_strategy!r} must be one of {sorted(VALID_WORKSPACE_STRATEGIES)}.")
        if self.lease_mode not in VALID_RESOURCE_LEASE_MODES:
            errors.append(f"resources.lease_mode {self.lease_mode!r} must be one of {sorted(VALID_RESOURCE_LEASE_MODES)}.")
        elif self.workspace_strategy == "git_worktree" and self.lease_mode != "WRITE":
            errors.append("resources.workspace_strategy='git_worktree' requires lease_mode='WRITE'.")
        if self.fenced_resource and (not isinstance(self.fenced_resource, str) or not RESOURCE_ID_RE.fullmatch(self.fenced_resource.strip())):
            errors.append(f"resources.fenced_resource {self.fenced_resource!r} is invalid.")
        if not _is_int_min(self.lease_ttl_seconds, 1):
            errors.append("resources.lease_ttl_seconds must be a positive integer.")
        for idx, pool in enumerate(self.required_pools):
            try:
                parse_pool_spec(pool)
            except SpecValidationError as exc:
                errors.append(f"resources.required_pools[{idx}]: {exc}")

        if self.budget_max_runs_per_day is not None and not _is_int_min(self.budget_max_runs_per_day, 1):
            errors.append("budget.max_runs_per_day must be an integer >= 1.")
        if self.budget_max_cost_usd_per_day is not None and (isinstance(self.budget_max_cost_usd_per_day, bool) or not isinstance(self.budget_max_cost_usd_per_day, (int, float)) or self.budget_max_cost_usd_per_day <= 0.0):
            errors.append("budget.max_cost_usd_per_day must be a number > 0.")

        if errors:
            label = self.id or self.manifest_path or "<unknown>"
            joined = "; ".join(errors)
            raise SpecValidationError(f"Invalid AgentSpec ({label}): {joined}")

    @staticmethod
    def _validate_required_file(
        *,
        field_name: str,
        raw_path: str,
        workspace_root: Path,
        errors: list[str],
    ) -> None:
        if not isinstance(raw_path, str) or not raw_path.strip():
            errors.append(f"{field_name} must be a non-empty string.")
            return
        try:
            resolved = resolve_workspace_path(workspace_root, raw_path)
        except SpecValidationError as exc:
            errors.append(f"{field_name}: {exc}")
            return
        if not resolved.exists():
            errors.append(f"{field_name} does not exist: {raw_path} (resolved: {resolved}).")
        elif not resolved.is_file():
            errors.append(f"{field_name} is not a file: {raw_path} (resolved: {resolved}).")


@dataclass(frozen=True)
class SessionRecord:
    """Durable binding between a managed agent and a runtime conversation/session."""

    session_id: str
    agent_id: str
    runtime: str
    conversation_id: str | None
    title: str
    status: SessionStatus
    created_at: str
    updated_at: str
    last_checkpoint_at: str | None = None
    last_handoff_id: str | None = None
    tags: tuple[str, ...] = ()
    claimed_envelope_id: str | None = None
    trace_id: str | None = None
    claim_expires_at: str | None = None
    fencing_resource: str | None = None
    fencing_epoch: int | None = None
    lease_id: str | None = None
    lease_mode: str | None = None
    lease_expires_at: str | None = None
    pool_lease_ids: tuple[str, ...] = ()
    worktree_path: str | None = None
    worktree_branch: str | None = None


@dataclass(frozen=True)
class CompiledBootstrap:
    """Deterministic bootstrap prompt compiled for an agent."""

    agent_id: str
    compiled_at: str
    prompt: str
    warnings: tuple[str, ...] = ()
    injected_memory_uris: tuple[str, ...] = ()


@dataclass(frozen=True)
class GuardrailViolation:
    """A single guardrail finding with redacted snippet."""

    severity: ViolationSeverity
    rule: str
    message: str
    line: int | None = None
    snippet: str = ""


@dataclass(frozen=True)
class GuardrailReport:
    """Aggregated result of scanning text against guardrail rules."""

    ok: bool
    violations: tuple[GuardrailViolation, ...]
    sentence_count: int


@dataclass(frozen=True)
class RuntimeHandle:
    """Result returned by RuntimePort.create_session."""

    conversation_id: str | None
    runtime: str
    title: str
    output: str = ""
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class RuntimeState:
    """Reconciled live state returned by RuntimePort.get_state."""

    status: str
    summary: str = ""
    archived: bool = False
    pinned: bool = False
    updated_at: str | None = None


@dataclass(frozen=True)
class MemoryHit:
    """Scoped search hit returned by MemoryPort.search."""

    uri: str
    sha256: str
    kind: str
    title: str
    tags: tuple[str, ...]
    snippet: str
    score: float = 0.0


@dataclass(frozen=True)
class MemoryPutReceipt:
    """Receipt returned by MemoryPort.put."""

    uri: str
    sha256: str
    claim_check: str
    created: bool = True
    redactions_applied: int = 0


@dataclass(frozen=True)
class MemoryDocument:
    """Document returned by MemoryPort.get."""

    uri: str
    sha256: str
    kind: str
    title: str
    body: str
    tags: tuple[str, ...] = ()
    author: str = ""


@dataclass(frozen=True)
class SandboxCheck:
    """Result returned by SandboxPort.check_ready."""

    ready: bool
    policy: SandboxPolicy
    detail: str = ""


@dataclass(frozen=True)
class CommandResult:
    """Result returned by CommandRunnerPort.run."""

    argv: tuple[str, ...]
    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool = False
    error: str | None = None


@dataclass(frozen=True)
class SessionStatusEntry:
    """Stored SessionRecord paired with its reconciled live runtime state."""

    record: SessionRecord
    runtime_state: str
    runtime_summary: str = ""
    runtime_archived: bool | None = None
    runtime_pinned: bool | None = None
    warning: str | None = None


@dataclass(frozen=True)
class SpawnResult:
    """Outcome of HarnessService.spawn_agent."""

    record: SessionRecord
    bootstrap: CompiledBootstrap
    runtime_output: str = ""
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class ArchiveResult:
    """Outcome of HarnessService.archive_session."""

    record: SessionRecord
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class CheckpointResult:
    """Outcome of HarnessService.checkpoint."""

    agent_id: str
    handoff_id: str
    checkpoint_at: str
    session_id: str | None
    scrubbed: bool


@dataclass(frozen=True)
class PauseState:
    """Current kill-switch state for the global workspace or a single agent."""

    paused: bool
    scope: KillSwitchScope = "none"
    agent_id: str | None = None
    reason: str = ""
    paused_at: str = ""


@dataclass(frozen=True)
class AuditEvent:
    """Single append-only JSONL audit event recorded by the harness."""

    timestamp: str
    agent_id: str
    action: str
    outcome: str
    duration_ms: int = 0
    detail: str = ""
    payload_sha256: str = ""
    notified: bool = False
    reminder_id: str = ""
    cost_usd: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    model: str = ""
    tokens_thinking: int = 0
    tokens_cache_read: int = 0
    thinking_summary: str = ""
    thinking_uri: str = ""
    injected_memory_uris: tuple[str, ...] = ()
    schema_version: int = 1


@dataclass(frozen=True)
class TickResult:
    """Outcome of a single deterministic HarnessService.tick execution."""

    agent_id: str
    outcome: TickOutcome
    timestamp: str
    duration_ms: int
    summary: str
    exit_code: int | None = None
    payload_sha256: str = ""
    notified: bool = False
    reminder_id: str = ""
    cost_usd: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    model: str = ""
    audit_recorded: bool = True
    pause_state: PauseState | None = None


@dataclass(frozen=True)
class BusEnvelopeView:
    """Harness-side projection of an agent-bus Envelope."""

    id: str
    seq_id: int
    trace_id: str
    parent_id: str | None
    from_actor: str
    to: str
    kind: str
    ttl_hops: int
    payload_summary: str
    context_uris: tuple[tuple[str, str], ...] = ()
    status: str = "ready"
    attempt_count: int = 0
    max_attempts: int = 3
    claim_expires_at: str | None = None
    fencing_resource: str = ""
    fencing_epoch: int | None = None
    claimed_by: str | None = None


@dataclass(frozen=True)
class BusLeaseGrant:
    """Harness-side projection of an agent-bus Lease acquire/renew outcome."""

    acquired: bool
    lease_id: str | None
    resource: str
    holder: str
    mode: str
    capacity: int = 1
    fencing_epoch: int | None = None
    expires_at: str | None = None
    reason: str = ""
    blocking_holders: tuple[str, ...] = ()


@dataclass(frozen=True)
class ClaimWorkResult:
    """Outcome of HarnessService.claim_work."""

    agent_id: str
    actor_id: str
    session: SessionRecord
    envelope: BusEnvelopeView
    spawned: bool = False
    runtime_output: str = ""
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class TurnHeartbeatResult:
    """Outcome of HarnessService.heartbeat_turn."""

    agent_id: str
    session_id: str
    actor_id: str
    discovery_expires_at: str
    claim_expires_at: str | None = None
    lease_expires_at: str | None = None
    fencing_epoch: int | None = None


@dataclass(frozen=True)
class EmitResult:
    """Outcome of HarnessService.emit_on_bus."""

    agent_id: str
    session_id: str
    actor_id: str
    envelope: BusEnvelopeView
    acked_envelope_id: str | None
    released_leases: bool


@dataclass(frozen=True)
class HumanDeliveryRecord:
    """Write-ahead idempotent human notification delivery record (2.C)."""

    idempotency_key: str
    title: str
    body: str
    backend: str
    delivered_at: str
    duplicate: bool = False
    metadata: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class HumanDecisionResult:
    """Outcome of HarnessService.human_decide."""

    envelope_id: str
    ack_envelope_id: str
    actor_id: str
    decision: Literal["approved", "rejected"]
    to: str
    note: str


@dataclass(frozen=True)
class PruneWorktreeResult:
    """Outcome of HarnessService.prune_worktree."""

    agent_id: str
    session_id: str
    worktree_path: str
    worktree_branch: str | None
    branch_deleted: bool
