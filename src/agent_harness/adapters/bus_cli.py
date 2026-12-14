"""Subprocess CLI adapter implementing BusPort over the agent-bus CLI."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from agent_harness.adapters.command_runner import SubprocessCommandRunner
from agent_harness.domain import (
    BusEnvelopeView,
    BusLeaseGrant,
    HarnessError,
    StaleFenceOrClaimError,
)
from agent_harness.ports import CommandRunnerPort

_STALE_MARKERS = (
    "stale fencing epoch",
    "no active write lease",
    "not actively leased",
    "already expired",
    "active lease",
    "fencing epoch",
)


def _dict_to_envelope(raw: dict[str, Any]) -> BusEnvelopeView:
    uris: list[tuple[str, str]] = []
    for item in raw.get("context_uris") or []:
        if isinstance(item, dict) and item.get("uri"):
            uris.append((str(item["uri"]), str(item.get("sha256") or "")))
    epoch_raw = raw.get("fencing_epoch")
    epoch = int(epoch_raw) if isinstance(epoch_raw, int) and not isinstance(epoch_raw, bool) else None
    return BusEnvelopeView(
        id=str(raw.get("id") or ""),
        seq_id=int(raw.get("seq_id") or 0),
        trace_id=str(raw.get("trace_id") or ""),
        parent_id=str(raw["parent_id"]) if raw.get("parent_id") is not None else None,
        from_actor=str(raw.get("from_actor") or ""),
        to=str(raw.get("to") or ""),
        kind=str(raw.get("kind") or ""),
        ttl_hops=int(raw.get("ttl_hops") or 0),
        payload_summary=str(raw.get("payload_summary") or ""),
        context_uris=tuple(uris),
        status=str(raw.get("status") or "ready"),
        attempt_count=int(raw.get("attempt_count") or 0),
        max_attempts=int(raw.get("max_attempts") or 3),
        claim_expires_at=str(raw["claim_expires_at"]) if raw.get("claim_expires_at") is not None else None,
        fencing_resource=str(raw.get("fencing_resource") or ""),
        fencing_epoch=epoch,
        claimed_by=str(raw["claimed_by"]) if raw.get("claimed_by") is not None else None,
    )


def _dict_to_lease_grant(raw: dict[str, Any], *, acquired_override: bool | None = None) -> BusLeaseGrant:
    lease = raw.get("lease") if isinstance(raw.get("lease"), dict) else None
    acquired = bool(raw.get("acquired", lease is not None)) if acquired_override is None else acquired_override
    if lease is not None:
        epoch_raw = lease.get("fencing_epoch")
        epoch = int(epoch_raw) if isinstance(epoch_raw, int) and not isinstance(epoch_raw, bool) else None
        return BusLeaseGrant(
            acquired=acquired,
            lease_id=str(lease.get("lease_id") or ""),
            resource=str(lease.get("resource") or ""),
            holder=str(lease.get("holder") or ""),
            mode=str(lease.get("mode") or ""),
            capacity=int(lease.get("capacity") or 1),
            fencing_epoch=epoch,
            expires_at=str(lease.get("expires_at") or ""),
            reason=str(raw.get("reason") or ("acquired" if acquired else "")),
            blocking_holders=tuple(str(x) for x in (raw.get("blocking_holders") or [])),
        )
    return BusLeaseGrant(
        acquired=False,
        lease_id=None,
        resource="",
        holder="",
        mode="",
        reason=str(raw.get("reason") or "denied"),
        blocking_holders=tuple(str(x) for x in (raw.get("blocking_holders") or [])),
    )


class AgentBusCliAdapter:
    """Shells out to `agent-bus` CLI with `shell=False` and `--json`."""

    def __init__(
        self,
        *,
        binary: Path,
        db_path: Path | None = None,
        now_provider: Callable[[], str] | None = None,
        runner: CommandRunnerPort | None = None,
        workspace_root: Path | None = None,
        timeout_seconds: int = 15,
    ) -> None:
        self._binary = binary
        self._db_path = db_path
        self._now_provider = now_provider
        self._runner: CommandRunnerPort = runner or SubprocessCommandRunner()
        self._workspace_root = workspace_root or binary.resolve().parent
        self._timeout_seconds = timeout_seconds

    def _base_argv(self) -> list[str]:
        argv = [str(self._binary)]
        if self._db_path is not None:
            argv.extend(["--db", str(self._db_path)])
        if self._now_provider is not None:
            argv.extend(["--now", self._now_provider()])
        return argv

    def _run_json(
        self,
        sub_argv: list[str],
        *,
        allow_exit_2_json: bool = False,
    ) -> dict[str, Any]:
        argv = tuple([*self._base_argv(), *sub_argv, "--json"])
        res = self._runner.run(argv, self._workspace_root, self._timeout_seconds)
        if res.timed_out:
            raise HarnessError(f"agent-bus timed out after {self._timeout_seconds}s: {' '.join(sub_argv)}")
        if res.error:
            raise HarnessError(f"agent-bus execution failed: {res.error}")
        if res.returncode != 0:
            if allow_exit_2_json and res.returncode == 2 and res.stdout.strip():
                try:
                    parsed = json.loads(res.stdout)
                except json.JSONDecodeError:
                    pass
                else:
                    if isinstance(parsed, dict):
                        return parsed
            err_text = (res.stderr or res.stdout or f"exit {res.returncode}").strip()
            low = err_text.lower()
            if any(marker in low for marker in _STALE_MARKERS):
                raise StaleFenceOrClaimError(f"agent-bus rejected stale fence or claim: {err_text}")
            raise HarnessError(f"agent-bus failed (exit {res.returncode}): {err_text}")
        try:
            data = json.loads(res.stdout)
        except json.JSONDecodeError as exc:
            raise HarnessError(f"agent-bus returned invalid JSON: {exc.msg}") from exc
        if not isinstance(data, dict):
            raise HarnessError("agent-bus returned non-object JSON payload.")
        return data

    def register_cell(
        self,
        *,
        cell_id: str,
        driver: str,
        capabilities: tuple[str, ...],
        ttl_seconds: int,
    ) -> str:
        args = ["register", "--cell", cell_id, "--driver", driver, "--ttl", str(ttl_seconds)]
        for cap in capabilities:
            args.extend(["--role", cap])
        data = self._run_json(args)
        cell = data.get("cell")
        if not isinstance(cell, dict):
            raise HarnessError("agent-bus register response missing 'cell'.")
        return str(cell.get("expires_at") or "")

    def heartbeat_cell(
        self,
        *,
        cell_id: str,
        ttl_seconds: int,
    ) -> str:
        data = self._run_json(["heartbeat", "--cell", cell_id, "--ttl", str(ttl_seconds)])
        cell = data.get("cell")
        if not isinstance(cell, dict):
            raise HarnessError("agent-bus heartbeat response missing 'cell'.")
        return str(cell.get("expires_at") or "")

    def claim(
        self,
        *,
        actor_id: str,
        capabilities: tuple[str, ...],
        lease_seconds: int,
        envelope_id: str | None = None,
    ) -> BusEnvelopeView | None:
        args = ["claim", "--actor", actor_id, "--lease-seconds", str(lease_seconds)]
        for cap in capabilities:
            args.extend(["--role", cap])
        if envelope_id:
            args.extend(["--id", envelope_id])
        data = self._run_json(args)
        raw_env = data.get("envelope")
        if raw_env is None:
            return None
        if not isinstance(raw_env, dict):
            raise HarnessError("agent-bus claim response has invalid 'envelope'.")
        return _dict_to_envelope(raw_env)

    def extend_claim(
        self,
        *,
        envelope_id: str,
        actor_id: str,
        lease_seconds: int,
    ) -> BusEnvelopeView:
        data = self._run_json(
            ["claim-renew", envelope_id, "--actor", actor_id, "--lease-seconds", str(lease_seconds)]
        )
        raw_env = data.get("envelope")
        if not isinstance(raw_env, dict):
            raise HarnessError("agent-bus claim-renew response missing 'envelope'.")
        return _dict_to_envelope(raw_env)

    def ack(
        self,
        *,
        envelope_id: str,
        actor_id: str,
    ) -> BusEnvelopeView:
        data = self._run_json(["ack", envelope_id, "--actor", actor_id])
        raw_env = data.get("envelope")
        if not isinstance(raw_env, dict):
            raise HarnessError("agent-bus ack response missing 'envelope'.")
        return _dict_to_envelope(raw_env)

    def nack(
        self,
        *,
        envelope_id: str,
        actor_id: str,
        requeue: bool = True,
        reason: str = "",
    ) -> BusEnvelopeView:
        args = ["nack", envelope_id, "--actor", actor_id]
        if not requeue:
            args.append("--no-requeue")
        if reason:
            args.extend(["--reason", reason])
        data = self._run_json(args)
        raw_env = data.get("envelope")
        if not isinstance(raw_env, dict):
            raise HarnessError("agent-bus nack response missing 'envelope'.")
        return _dict_to_envelope(raw_env)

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
    ) -> BusEnvelopeView:
        args = [
            "publish",
            "--from",
            from_actor,
            "--to",
            to,
            "--kind",
            kind,
            "--summary",
            summary,
        ]
        if parent_id:
            args.extend(["--parent", parent_id])
        if ttl_hops is not None:
            args.extend(["--ttl-hops", str(ttl_hops)])
        if max_cost_usd > 0.0:
            args.extend(["--max-cost", f"{max_cost_usd:.6f}"])
        for uri, sha in context_uris:
            args.extend(["--uri", f"{uri}#sha256={sha}" if sha else uri])
        if fencing_resource and fencing_epoch is not None:
            args.extend(["--fencing-resource", fencing_resource, "--fencing-epoch", str(fencing_epoch)])
        if driver:
            args.extend(["--driver", driver])
        if model:
            args.extend(["--model", model])
        if tokens_in:
            args.extend(["--tokens-in", str(tokens_in)])
        if tokens_out:
            args.extend(["--tokens-out", str(tokens_out)])
        if cost_usd:
            args.extend(["--cost-usd", f"{cost_usd:.6f}"])
        if duration_ms:
            args.extend(["--duration-ms", str(duration_ms)])
        if tokens_thinking:
            args.extend(["--thinking-tokens", str(tokens_thinking)])
        if tokens_cache_read:
            args.extend(["--cache-read-tokens", str(tokens_cache_read)])
        if thinking_summary:
            args.extend(["--thinking-summary", thinking_summary])
        if thinking_uri:
            args.extend(["--thinking-uri", thinking_uri])
        for tc in tool_calls:
            args.extend(["--tool", tc])
        data = self._run_json(args)
        raw_env = data.get("envelope")
        if not isinstance(raw_env, dict):
            raise HarnessError("agent-bus publish response missing 'envelope'.")
        return _dict_to_envelope(raw_env)

    def list_envelopes(
        self,
        *,
        status: str | None = None,
        to: str | None = None,
        limit: int = 50,
    ) -> list[BusEnvelopeView]:
        args = ["list", "--limit", str(limit)]
        if status:
            args.extend(["--status", status])
        if to:
            args.extend(["--to", to])
        data = self._run_json(args)
        raw_list = data.get("envelopes")
        if not isinstance(raw_list, list):
            raise HarnessError("agent-bus list response missing 'envelopes' list.")
        return [_dict_to_envelope(item) for item in raw_list if isinstance(item, dict)]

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
        args = [
            "lease",
            "acquire",
            "--resource",
            resource,
            "--holder",
            holder,
            "--mode",
            mode,
            "--capacity",
            str(capacity),
            "--ttl",
            str(ttl_seconds),
        ]
        if not enqueue_on_block:
            args.append("--no-queue")
        data = self._run_json(args, allow_exit_2_json=True)
        grant = _dict_to_lease_grant(data)
        if not grant.resource:
            return BusLeaseGrant(
                acquired=grant.acquired,
                lease_id=grant.lease_id,
                resource=resource,
                holder=holder,
                mode=mode,
                capacity=capacity,
                fencing_epoch=grant.fencing_epoch,
                expires_at=grant.expires_at,
                reason=grant.reason,
                blocking_holders=grant.blocking_holders,
            )
        return grant

    def renew_lease(
        self,
        *,
        lease_id: str,
        holder: str,
        ttl_seconds: int = 300,
    ) -> BusLeaseGrant:
        data = self._run_json(
            ["lease", "renew", lease_id, "--holder", holder, "--ttl", str(ttl_seconds)]
        )
        return _dict_to_lease_grant(data, acquired_override=True)

    def release_lease(
        self,
        *,
        lease_id: str,
        holder: str,
    ) -> bool:
        data = self._run_json(["lease", "release", lease_id, "--holder", holder])
        return bool(data.get("released", False))
