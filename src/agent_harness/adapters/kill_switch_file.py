"""File-backed two-level (global + per-agent) kill switch implementing KillSwitchPort."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from agent_harness.domain import AGENT_ID_RE, HarnessError, PauseState, SpecValidationError


class FileKillSwitchStore:
    """Stores fail-closed kill-switch state under <var_dir>/KILL_SWITCH and <var_dir>/paused/<id>.json."""

    def __init__(self, var_dir: Path) -> None:
        self._var_dir = var_dir

    @property
    def var_dir(self) -> Path:
        return self._var_dir

    @property
    def global_path(self) -> Path:
        return self._var_dir / "KILL_SWITCH"

    def agent_path(self, agent_id: str) -> Path:
        if not isinstance(agent_id, str) or not AGENT_ID_RE.fullmatch(agent_id):
            raise SpecValidationError(f"Invalid agent_id for kill switch: {agent_id!r}.")
        return self._var_dir / "paused" / f"{agent_id}.json"

    @staticmethod
    def _read_pause_file(path: Path, *, scope: str, agent_id: str | None) -> PauseState:
        """Fail closed: any existing kill-switch file means paused, even if plain text or corrupt."""
        reason = ""
        paused_at = ""
        try:
            raw = path.read_text(encoding="utf-8").strip()
            if raw:
                try:
                    data = json.loads(raw)
                except json.JSONDecodeError:
                    reason = raw[:240]
                else:
                    if isinstance(data, dict):
                        reason = str(data.get("reason") or "")
                        paused_at = str(data.get("paused_at") or "")
                    else:
                        reason = raw[:240]
        except OSError as exc:
            reason = f"kill switch file present (unreadable: {exc})"
        return PauseState(
            paused=True,
            scope="global" if scope == "global" else "agent",
            agent_id=None if scope == "global" else agent_id,
            reason=reason,
            paused_at=paused_at,
        )

    @staticmethod
    def _atomic_write_json(path: Path, payload: dict[str, object]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(payload, indent=2) + "\n"
        fd, tmp_name = tempfile.mkstemp(
            dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(encoded)
                fh.flush()
                os.fsync(fh.fileno())
            os.chmod(tmp_name, 0o600)
            os.replace(tmp_name, path)
        except OSError as exc:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise HarnessError(f"Failed to write kill switch file {path}: {exc}") from exc

    def check(self, agent_id: str | None = None) -> PauseState:
        if self.global_path.exists():
            return self._read_pause_file(self.global_path, scope="global", agent_id=None)
        if agent_id is not None:
            path = self.agent_path(agent_id)
            if path.exists():
                return self._read_pause_file(path, scope="agent", agent_id=agent_id)
        return PauseState(paused=False, scope="none")

    def pause(
        self,
        *,
        agent_id: str | None,
        reason: str,
        paused_at: str,
    ) -> PauseState:
        clean_reason = reason.strip()
        if agent_id is None:
            payload: dict[str, object] = {
                "schema_version": 1,
                "scope": "global",
                "reason": clean_reason,
                "paused_at": paused_at,
            }
            self._atomic_write_json(self.global_path, payload)
            return PauseState(
                paused=True,
                scope="global",
                agent_id=None,
                reason=clean_reason,
                paused_at=paused_at,
            )
        path = self.agent_path(agent_id)
        payload = {
            "schema_version": 1,
            "scope": "agent",
            "agent_id": agent_id,
            "reason": clean_reason,
            "paused_at": paused_at,
        }
        self._atomic_write_json(path, payload)
        return PauseState(
            paused=True,
            scope="agent",
            agent_id=agent_id,
            reason=clean_reason,
            paused_at=paused_at,
        )

    def resume(self, *, agent_id: str | None) -> bool:
        path = self.global_path if agent_id is None else self.agent_path(agent_id)
        if not path.exists():
            return False
        try:
            path.unlink()
        except OSError as exc:
            raise HarnessError(f"Failed to remove kill switch file {path}: {exc}") from exc
        return True
