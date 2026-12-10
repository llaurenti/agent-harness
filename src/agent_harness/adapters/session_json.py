"""Atomic JSON persistence implementing SessionStorePort."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

from agent_harness.domain import (
    VALID_SESSION_STATUSES,
    HarnessError,
    SessionRecord,
    SessionStatus,
)

_SCHEMA_VERSION = 1


def _record_to_dict(record: SessionRecord) -> dict[str, Any]:
    data: dict[str, Any] = {
        "session_id": record.session_id,
        "agent_id": record.agent_id,
        "runtime": record.runtime,
        "conversation_id": record.conversation_id,
        "title": record.title,
        "status": record.status,
        "created_at": record.created_at,
        "updated_at": record.updated_at,
        "last_checkpoint_at": record.last_checkpoint_at,
        "last_handoff_id": record.last_handoff_id,
        "tags": list(record.tags),
        "claimed_envelope_id": record.claimed_envelope_id,
        "trace_id": record.trace_id,
        "claim_expires_at": record.claim_expires_at,
        "fencing_resource": record.fencing_resource,
        "fencing_epoch": record.fencing_epoch,
        "lease_id": record.lease_id,
        "lease_mode": record.lease_mode,
        "lease_expires_at": record.lease_expires_at,
        "pool_lease_ids": list(record.pool_lease_ids),
        "worktree_path": record.worktree_path,
        "worktree_branch": record.worktree_branch,
    }
    return data


def _dict_to_record(raw: Any, *, path: Path, index: int) -> SessionRecord:
    if not isinstance(raw, dict):
        raise HarnessError(f"Corrupt session store {path}: entry #{index} is not an object.")
    required = ("session_id", "agent_id", "runtime", "title", "status", "created_at", "updated_at")
    for key in required:
        if not isinstance(raw.get(key), str) or not raw[key]:
            raise HarnessError(
                f"Corrupt session store {path}: entry #{index} missing valid string {key!r}."
            )
    status = raw["status"]
    if status not in VALID_SESSION_STATUSES:
        raise HarnessError(
            f"Corrupt session store {path}: entry #{index} has invalid status {status!r}."
        )
    conv_id = raw.get("conversation_id")
    if conv_id is not None and not isinstance(conv_id, str):
        raise HarnessError(
            f"Corrupt session store {path}: entry #{index} has invalid conversation_id."
        )
    last_cp = raw.get("last_checkpoint_at")
    if last_cp is not None and not isinstance(last_cp, str):
        raise HarnessError(
            f"Corrupt session store {path}: entry #{index} has invalid last_checkpoint_at."
        )
    last_handoff = raw.get("last_handoff_id")
    if last_handoff is not None and not isinstance(last_handoff, str):
        raise HarnessError(
            f"Corrupt session store {path}: entry #{index} has invalid last_handoff_id."
        )
    tags_raw = raw.get("tags", [])
    if not isinstance(tags_raw, list) or not all(isinstance(t, str) for t in tags_raw):
        raise HarnessError(
            f"Corrupt session store {path}: entry #{index} has invalid tags list."
        )
    opt_strs: dict[str, str | None] = {}
    for key in (
        "claimed_envelope_id",
        "trace_id",
        "claim_expires_at",
        "fencing_resource",
        "lease_id",
        "lease_mode",
        "lease_expires_at",
        "worktree_path",
        "worktree_branch",
    ):
        val = raw.get(key)
        if val is not None and not isinstance(val, str):
            raise HarnessError(
                f"Corrupt session store {path}: entry #{index} has invalid {key}."
            )
        opt_strs[key] = val

    fencing_epoch = raw.get("fencing_epoch")
    if fencing_epoch is not None and type(fencing_epoch) is not int:
        raise HarnessError(
            f"Corrupt session store {path}: entry #{index} has invalid fencing_epoch."
        )
    pool_leases_raw = raw.get("pool_lease_ids", [])
    if not isinstance(pool_leases_raw, list) or not all(isinstance(p, str) for p in pool_leases_raw):
        raise HarnessError(
            f"Corrupt session store {path}: entry #{index} has invalid pool_lease_ids list."
        )
    return SessionRecord(
        session_id=raw["session_id"],
        agent_id=raw["agent_id"],
        runtime=raw["runtime"],
        conversation_id=conv_id,
        title=raw["title"],
        status=cast(SessionStatus, status),
        created_at=raw["created_at"],
        updated_at=raw["updated_at"],
        last_checkpoint_at=last_cp,
        last_handoff_id=last_handoff,
        tags=tuple(tags_raw),
        claimed_envelope_id=opt_strs["claimed_envelope_id"],
        trace_id=opt_strs["trace_id"],
        claim_expires_at=opt_strs["claim_expires_at"],
        fencing_resource=opt_strs["fencing_resource"],
        fencing_epoch=fencing_epoch,
        lease_id=opt_strs["lease_id"],
        lease_mode=opt_strs["lease_mode"],
        lease_expires_at=opt_strs["lease_expires_at"],
        pool_lease_ids=tuple(pool_leases_raw),
        worktree_path=opt_strs["worktree_path"],
        worktree_branch=opt_strs["worktree_branch"],
    )


class SessionJsonStore:
    """Stores SessionRecord objects in a single JSON file updated via temp file + os.replace."""

    def __init__(self, path: Path) -> None:
        self._path = path

    @property
    def path(self) -> Path:
        return self._path

    def list_sessions(self, agent_id: str | None = None) -> list[SessionRecord]:
        records = self._load_all()
        if agent_id is None:
            return records
        return [rec for rec in records if rec.agent_id == agent_id]

    def get_session(self, session_id: str) -> SessionRecord | None:
        for rec in self._load_all():
            if rec.session_id == session_id:
                return rec
        return None

    def save_session(self, record: SessionRecord) -> None:
        self.save_sessions((record,))

    def save_sessions(self, records: Sequence[SessionRecord]) -> None:
        seen_incoming: set[str] = set()
        for incoming in records:
            if incoming.session_id in seen_incoming:
                raise HarnessError(
                    f"Duplicate session_id in save_sessions batch: {incoming.session_id!r}."
                )
            seen_incoming.add(incoming.session_id)

        merged = self._load_all()
        index_by_id = {existing.session_id: idx for idx, existing in enumerate(merged)}
        for incoming in records:
            existing_idx = index_by_id.get(incoming.session_id)
            if existing_idx is not None:
                merged[existing_idx] = incoming
            else:
                index_by_id[incoming.session_id] = len(merged)
                merged.append(incoming)
        self._write_atomic(merged)

    def _load_all(self) -> list[SessionRecord]:
        if not self._path.exists():
            return []
        try:
            raw_text = self._path.read_text(encoding="utf-8")
            payload = json.loads(raw_text)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HarnessError(f"Corrupt session store {self._path}: {exc}") from exc

        if not isinstance(payload, dict):
            raise HarnessError(
                f"Corrupt session store {self._path}: expected object with schema_version={_SCHEMA_VERSION}."
            )
        schema_version = payload.get("schema_version")
        if type(schema_version) is not int or schema_version != _SCHEMA_VERSION:
            raise HarnessError(
                f"Corrupt session store {self._path}: expected integer schema_version={_SCHEMA_VERSION}."
            )
        sessions_raw = payload.get("sessions")
        if not isinstance(sessions_raw, list):
            raise HarnessError(
                f"Corrupt session store {self._path}: 'sessions' must be a JSON list."
            )
        records: list[SessionRecord] = []
        seen_ids: set[str] = set()
        for idx, item in enumerate(sessions_raw):
            rec = _dict_to_record(item, path=self._path, index=idx)
            if rec.session_id in seen_ids:
                raise HarnessError(
                    f"Corrupt session store {self._path}: duplicate session_id {rec.session_id!r}."
                )
            seen_ids.add(rec.session_id)
            records.append(rec)
        return records

    def _write_atomic(self, records: list[SessionRecord]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": _SCHEMA_VERSION,
            "sessions": [_record_to_dict(rec) for rec in records],
        }
        serialized = json.dumps(payload, indent=2, sort_keys=False) + "\n"
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self._path.parent,
                prefix=f".{self._path.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp:
                tmp_path = tmp.name
                tmp.write(serialized)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp_path, self._path)
            tmp_path = None
        except OSError as exc:
            raise HarnessError(
                f"Failed to save session store {self._path}: {exc}"
            ) from exc
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
