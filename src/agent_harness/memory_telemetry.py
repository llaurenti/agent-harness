"""Best-effort memory injection telemetry helpers."""

from __future__ import annotations

from collections.abc import Sequence

from agent_harness.domain import AgentSpec, HarnessError
from agent_harness.ports import MemoryPort

_MEMORY_SCHEME = "memory://"


def collect_injected_uris(
    bootstrap_uris: Sequence[str],
    context_uris: Sequence[str | tuple[str, str]],
) -> tuple[str, ...]:
    """Return deduplicated memory:// URIs from bootstrap and context, preserving order."""
    seen: set[str] = set()
    collected: list[str] = []

    def _add(raw: object) -> None:
        if isinstance(raw, str) and raw.startswith(_MEMORY_SCHEME) and raw not in seen:
            seen.add(raw)
            collected.append(raw)

    for uri in bootstrap_uris:
        _add(uri)
    for item in context_uris:
        if isinstance(item, tuple):
            if item:
                _add(item[0])
        else:
            _add(item)
    return tuple(collected)


def record_injected_best_effort(
    memory: MemoryPort,
    *,
    spec: AgentSpec,
    uris: Sequence[str],
    trace_id: str = "",
) -> None:
    """Record injected memory:// URIs via MemoryPort without failing the caller."""
    filtered = collect_injected_uris(uris, ())
    if not filtered:
        return
    try:
        memory.record_inject(
            uris=filtered,
            actor=f"cell:{spec.bus_node_id}/{spec.id}",
            read_scopes=spec.effective_memory_read_scopes(),
            trace_id=trace_id,
        )
    except (HarnessError, OSError, ValueError, RuntimeError):
        return
