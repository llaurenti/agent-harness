"""Human notification adapter with write-ahead crash-recovery idempotency (backlog 2.C)."""

from __future__ import annotations

import fcntl
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Literal

from agent_harness.domain import (
    HarnessError,
    HumanDeliveryRecord,
    SpecValidationError,
    format_utc_iso,
)
from agent_harness.ports import ClockPort

HumanBackend = Literal["outbox", "ntfy"]


def _validate_http_url(raw_url: str) -> str:
    parsed = urllib.parse.urlparse(raw_url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise SpecValidationError(
            f"Invalid ntfy URL {raw_url!r}: expected http:// or https:// URL with host."
        )
    return raw_url.strip()


def _row_to_record(row: dict, *, duplicate: bool = False) -> HumanDeliveryRecord:
    raw_meta = row.get("metadata") or []
    meta = tuple(
        (str(pair[0]), str(pair[1]))
        for pair in raw_meta
        if isinstance(pair, (list, tuple)) and len(pair) == 2
    )
    return HumanDeliveryRecord(
        idempotency_key=str(row.get("idempotency_key") or ""),
        title=str(row.get("title") or ""),
        body=str(row.get("body") or ""),
        backend=str(row.get("backend") or "outbox"),
        delivered_at=str(row.get("delivered_at") or ""),
        duplicate=duplicate,
        metadata=meta,
    )


class HumanDriverAdapter:
    """Implements HumanNotifierPort with outbox JSONL write-ahead deduplication + optional ntfy."""

    def __init__(
        self,
        *,
        outbox_path: Path,
        clock: ClockPort,
        backend: HumanBackend = "outbox",
        ntfy_url: str = "",
        timeout_seconds: int = 10,
    ) -> None:
        if backend not in {"outbox", "ntfy"}:
            raise SpecValidationError(f"Unsupported human delivery backend: {backend!r}.")
        self._outbox_path = outbox_path
        self._clock = clock
        self._backend: HumanBackend = backend
        self._ntfy_url = _validate_http_url(ntfy_url) if backend == "ntfy" else ""
        self._timeout = timeout_seconds

    @contextmanager
    def _outbox_lock(self) -> Iterator[None]:
        self._outbox_path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self._outbox_path.with_suffix(".lock")
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    def _read_existing(self) -> list[dict]:
        if not self._outbox_path.is_file():
            return []
        rows: list[dict] = []
        for idx, line in enumerate(self._outbox_path.read_text(encoding="utf-8").splitlines(), 1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise HarnessError(
                    f"Corrupt human outbox {self._outbox_path} at line {idx}: {exc.msg}"
                ) from exc
            if isinstance(obj, dict):
                rows.append(obj)
        return rows

    def deliver(
        self,
        *,
        idempotency_key: str,
        title: str,
        body: str,
        metadata: tuple[tuple[str, str], ...] = (),
    ) -> HumanDeliveryRecord:
        clean_key = idempotency_key.strip()
        clean_title = title.strip()
        if not clean_key:
            raise SpecValidationError("idempotency_key must be non-empty.")
        if not clean_title:
            raise SpecValidationError("Notification title must be non-empty.")

        with self._outbox_lock():
            existing = self._read_existing()
            for row in existing:
                if row.get("idempotency_key") == clean_key:
                    return _row_to_record(row, duplicate=True)

            delivered_at = format_utc_iso(self._clock.now())
            payload = {
                "schema_version": 1,
                "idempotency_key": clean_key,
                "title": clean_title,
                "body": body,
                "backend": self._backend,
                "delivered_at": delivered_at,
                "metadata": [[k, v] for k, v in metadata],
            }
            encoded = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
            fd = os.open(self._outbox_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(encoded)
                    fh.flush()
                    os.fsync(fh.fileno())
            except OSError as exc:
                raise HarnessError(f"Failed writing human outbox {self._outbox_path}: {exc}") from exc

            if self._backend == "ntfy":
                self._post_ntfy(idempotency_key=clean_key, title=clean_title, body=body)

            return _row_to_record(payload, duplicate=False)

    def _post_ntfy(self, *, idempotency_key: str, title: str, body: str) -> None:
        safe_title = " ".join(title.splitlines())[:200]
        req = urllib.request.Request(
            self._ntfy_url,
            data=body.encode("utf-8"),
            headers={
                "Title": safe_title,
                "X-Idempotency-Key": idempotency_key,
                "Content-Type": "text/plain; charset=utf-8",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                status = getattr(resp, "status", 200)
                if status < 200 or status >= 300:
                    raise HarnessError(f"ntfy endpoint returned HTTP {status}.")
        except urllib.error.HTTPError as exc:
            code = exc.code
            exc.close()
            raise HarnessError(f"ntfy delivery failed with HTTP {code}.") from exc
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            raise HarnessError(f"ntfy delivery failed: {exc}") from exc

    def list_deliveries(self, *, limit: int = 50) -> list[HumanDeliveryRecord]:
        if limit <= 0:
            return []
        with self._outbox_lock():
            rows = self._read_existing()
        return [_row_to_record(r, duplicate=False) for r in rows[-limit:]]
