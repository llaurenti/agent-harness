"""Append-only JSONL audit log implementing AuditLogPort."""

from __future__ import annotations

import json
import os
from pathlib import Path

from agent_harness.domain import AuditEvent, HarnessError


class JsonlAuditLog:
    """Persists AuditEvent records as append-only JSONL lines."""

    def __init__(self, path: Path) -> None:
        self._path = path

    @property
    def path(self) -> Path:
        return self._path

    def append(self, event: AuditEvent) -> None:
        payload = {
            "schema_version": event.schema_version,
            "timestamp": event.timestamp,
            "agent_id": event.agent_id,
            "action": event.action,
            "outcome": event.outcome,
            "duration_ms": event.duration_ms,
            "detail": event.detail,
            "payload_sha256": event.payload_sha256,
            "notified": event.notified,
            "reminder_id": event.reminder_id,
            "cost_usd": event.cost_usd,
            "tokens_in": event.tokens_in,
            "tokens_out": event.tokens_out,
            "model": event.model,
            "tokens_thinking": event.tokens_thinking,
            "tokens_cache_read": event.tokens_cache_read,
            "thinking_summary": event.thinking_summary,
            "thinking_uri": event.thinking_uri,
            "injected_memory_uris": list(event.injected_memory_uris),
        }
        line = json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n"
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            needs_leading_nl = False
            if self._path.exists() and self._path.stat().st_size > 0:
                with self._path.open("rb") as rfh:
                    rfh.seek(-1, os.SEEK_END)
                    needs_leading_nl = rfh.read(1) != b"\n"
            created = not self._path.exists()
            with self._path.open("a", encoding="utf-8") as fh:
                if needs_leading_nl:
                    fh.write("\n")
                fh.write(line)
                fh.flush()
                os.fsync(fh.fileno())
            if created:
                try:
                    os.chmod(self._path, 0o600)
                except OSError:
                    pass
        except OSError as exc:
            raise HarnessError(f"Failed to append audit event to {self._path}: {exc}") from exc

    def tail(
        self,
        *,
        agent_id: str | None = None,
        limit: int = 20,
    ) -> list[AuditEvent]:
        if limit <= 0 or not self._path.exists():
            return []
        try:
            raw_lines = self._path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError) as exc:
            raise HarnessError(f"Failed to read audit log {self._path}: {exc}") from exc

        events: list[AuditEvent] = []
        for idx, raw in enumerate(raw_lines, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                data = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise HarnessError(
                    f"Corrupt audit log {self._path} line {idx}: {exc.msg}"
                ) from exc
            if not isinstance(data, dict):
                raise HarnessError(
                    f"Corrupt audit log {self._path} line {idx}: expected JSON object."
                )
            raw_uris = data.get("injected_memory_uris")
            injected_uris = (
                tuple(str(u) for u in raw_uris if u is not None)
                if isinstance(raw_uris, list)
                else ()
            )
            ev = AuditEvent(
                schema_version=int(data.get("schema_version", 1)),
                timestamp=str(data.get("timestamp", "")),
                agent_id=str(data.get("agent_id", "")),
                action=str(data.get("action", "")),
                outcome=str(data.get("outcome", "")),
                duration_ms=int(data.get("duration_ms", 0)),
                detail=str(data.get("detail", "")),
                payload_sha256=str(data.get("payload_sha256", "")),
                notified=bool(data.get("notified", False)),
                reminder_id=str(data.get("reminder_id", "")),
                cost_usd=float(data.get("cost_usd", 0.0) or 0.0),
                tokens_in=int(data.get("tokens_in", 0) or 0),
                tokens_out=int(data.get("tokens_out", 0) or 0),
                model=str(data.get("model", "") or ""),
                tokens_thinking=int(data.get("tokens_thinking", 0) or 0),
                tokens_cache_read=int(data.get("tokens_cache_read", 0) or 0),
                thinking_summary=str(data.get("thinking_summary", "") or ""),
                thinking_uri=str(data.get("thinking_uri", "") or ""),
                injected_memory_uris=injected_uris,
            )
            if agent_id is None or ev.agent_id == agent_id:
                events.append(ev)
        return events[-limit:]
