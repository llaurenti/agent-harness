"""TOML manifest registry implementing AgentRegistryPort."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any, cast

from agent_harness.domain import (
    AGENT_ID_RE,
    AgentNotFoundError,
    AgentSpec,
    LoopOnSignal,
    LoopSignalMode,
    ResourceLeaseMode,
    SandboxPolicy,
    SpecValidationError,
    WorkspaceStrategy,
)


_ALLOWED_TOP_TABLES: frozenset[str] = frozenset(
    {"agent", "instructions", "memory", "sandbox", "safety", "loop", "bus", "resources", "budget"}
)
_ALLOWED_TABLE_KEYS: dict[str, frozenset[str]] = {
    "agent": frozenset({"id", "name", "role", "model_tier", "pin_conversation", "tags"}),
    "instructions": frozenset(
        {"playbook", "skills", "context_files", "status_command", "status_timeout_seconds"}
    ),
    "memory": frozenset({"namespace", "tags", "recall_query", "recall_limit"}),
    "sandbox": frozenset({"policy", "project_dir", "justification"}),
    "safety": frozenset(
        {"approval_gates", "guardrails_file", "local_guardrails_file", "max_draft_sentences"}
    ),
    "loop": frozenset(
        {
            "tick_command",
            "timeout_seconds",
            "signal_mode",
            "signal_exit_codes",
            "on_signal",
            "remind_in",
            "dispatch_to",
        }
    ),
    "bus": frozenset(
        {
            "node_id",
            "capabilities",
            "subscribes",
            "emits_allowed",
            "claim_lease_seconds",
            "discovery_ttl_seconds",
        }
    ),
    "resources": frozenset(
        {
            "workspace_strategy",
            "fenced_resource",
            "lease_mode",
            "lease_ttl_seconds",
            "required_pools",
        }
    ),
    "budget": frozenset({"max_runs_per_day", "max_cost_usd_per_day"}),
}


def _reject_unknown_keys(
    table: dict[str, Any],
    *,
    allowed: frozenset[str],
    scope: str,
    path: Path,
) -> None:
    unknown = sorted(set(table.keys()) - allowed)
    if unknown:
        raise SpecValidationError(
            f"Unknown key(s) in {scope} of {path}: {', '.join(unknown)}."
        )


def _expect_table(data: dict[str, Any], key: str, *, required: bool, path: Path) -> dict[str, Any]:
    raw = data.get(key)
    if raw is None:
        if required:
            raise SpecValidationError(f"Missing required [{key}] table in {path}.")
        return {}
    if not isinstance(raw, dict):
        raise SpecValidationError(f"[{key}] must be a TOML table in {path}.")
    return raw


def _expect_str(
    table: dict[str, Any],
    key: str,
    *,
    section: str,
    path: Path,
    default: str | None = None,
    required: bool = False,
) -> str:
    raw = table.get(key)
    if raw is None:
        if required:
            raise SpecValidationError(f"Missing required field {section}.{key} in {path}.")
        return default if default is not None else ""
    if not isinstance(raw, str):
        raise SpecValidationError(f"Field {section}.{key} must be a string in {path}.")
    return raw


def _expect_optional_str(
    table: dict[str, Any],
    key: str,
    *,
    section: str,
    path: Path,
) -> str | None:
    raw = table.get(key)
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise SpecValidationError(f"Field {section}.{key} must be a string in {path}.")
    return raw


def _expect_bool(
    table: dict[str, Any],
    key: str,
    *,
    section: str,
    path: Path,
    default: bool = False,
) -> bool:
    raw = table.get(key)
    if raw is None:
        return default
    if not isinstance(raw, bool):
        raise SpecValidationError(f"Field {section}.{key} must be a boolean in {path}.")
    return raw


def _expect_int(
    table: dict[str, Any],
    key: str,
    *,
    section: str,
    path: Path,
    default: int,
) -> int:
    raw = table.get(key)
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise SpecValidationError(f"Field {section}.{key} must be an integer in {path}.")
    return raw


def _expect_optional_int(
    table: dict[str, Any],
    key: str,
    *,
    section: str,
    path: Path,
) -> int | None:
    raw = table.get(key)
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise SpecValidationError(f"Field {section}.{key} must be an integer in {path}.")
    return raw


def _expect_optional_float(
    table: dict[str, Any],
    key: str,
    *,
    section: str,
    path: Path,
) -> float | None:
    raw = table.get(key)
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise SpecValidationError(f"Field {section}.{key} must be a number in {path}.")
    return float(raw)


def _expect_str_list(
    table: dict[str, Any],
    key: str,
    *,
    section: str,
    path: Path,
) -> tuple[str, ...]:
    raw = table.get(key)
    if raw is None:
        return ()
    if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw):
        raise SpecValidationError(
            f"Field {section}.{key} must be a list of strings in {path}."
        )
    return tuple(raw)


def _expect_int_list(
    table: dict[str, Any],
    key: str,
    *,
    section: str,
    path: Path,
    default: tuple[int, ...],
) -> tuple[int, ...]:
    raw = table.get(key)
    if raw is None:
        return default
    if not isinstance(raw, list) or not all(
        isinstance(item, int) and not isinstance(item, bool) for item in raw
    ):
        raise SpecValidationError(
            f"Field {section}.{key} must be a list of integers in {path}."
        )
    return tuple(raw)


class TomlAgentRegistry:
    """Loads agents/<id>/agent.toml manifests and validates them against workspace_root."""

    def __init__(self, agents_dir: Path, workspace_root: Path) -> None:
        self._agents_dir = agents_dir
        self._workspace_root = workspace_root

    def _ensure_within_agents_dir(self, manifest: Path, *, label: str) -> Path:
        try:
            agents_root = self._agents_dir.resolve(strict=False)
            resolved = manifest.resolve(strict=False)
        except (OSError, ValueError, RuntimeError) as exc:
            raise SpecValidationError(f"Invalid manifest path for {label!r}: {exc}") from exc
        if not resolved.is_relative_to(agents_root):
            raise SpecValidationError(
                f"Manifest path for {label!r} escapes agents directory: {manifest}"
            )
        return resolved

    def list_specs(self) -> list[AgentSpec]:
        if not self._agents_dir.exists():
            return []
        if not self._agents_dir.is_dir():
            raise SpecValidationError(
                f"Agents directory is not a directory: {self._agents_dir}."
            )
        specs: list[AgentSpec] = []
        for entry in sorted(self._agents_dir.iterdir(), key=lambda p: p.name):
            if entry.name in {"var", ".var"}:
                continue
            if not entry.is_dir():
                continue
            manifest = entry / "agent.toml"
            if not manifest.exists() and not manifest.is_symlink():
                continue
            resolved = self._ensure_within_agents_dir(manifest, label=entry.name)
            if not resolved.is_file():
                raise SpecValidationError(f"Manifest is not a file: {manifest}")
            specs.append(self._load_manifest(resolved, expected_dir_name=entry.name))
        return specs

    def get_spec(self, agent_id: str) -> AgentSpec:
        if (
            not isinstance(agent_id, str)
            or not agent_id
            or "\x00" in agent_id
            or "/" in agent_id
            or "\\" in agent_id
            or agent_id in {".", ".."}
        ):
            raise AgentNotFoundError(f"Agent not found: {agent_id!r}.")
        manifest = self._agents_dir / agent_id / "agent.toml"
        resolved = self._ensure_within_agents_dir(manifest, label=agent_id)
        if not resolved.exists():
            raise AgentNotFoundError(
                f"Agent {agent_id!r} not found (missing {manifest})."
            )
        if not resolved.is_file():
            raise SpecValidationError(f"Manifest is not a file: {manifest}")
        return self._load_manifest(resolved, expected_dir_name=agent_id)

    def _load_manifest(self, path: Path, *, expected_dir_name: str) -> AgentSpec:
        try:
            with path.open("rb") as fh:
                raw_data = tomllib.load(fh)
        except (tomllib.TOMLDecodeError, OSError, UnicodeDecodeError) as exc:
            raise SpecValidationError(f"Failed to parse manifest {path}: {exc}") from exc

        _reject_unknown_keys(
            raw_data,
            allowed=_ALLOWED_TOP_TABLES,
            scope="top-level manifest",
            path=path,
        )

        agent_tbl = _expect_table(raw_data, "agent", required=True, path=path)
        inst_tbl = _expect_table(raw_data, "instructions", required=True, path=path)
        mem_tbl = _expect_table(raw_data, "memory", required=False, path=path)
        sbx_tbl = _expect_table(raw_data, "sandbox", required=False, path=path)
        safe_tbl = _expect_table(raw_data, "safety", required=False, path=path)
        loop_tbl = _expect_table(raw_data, "loop", required=False, path=path)
        bus_tbl = _expect_table(raw_data, "bus", required=False, path=path)
        res_tbl = _expect_table(raw_data, "resources", required=False, path=path)
        bud_tbl = _expect_table(raw_data, "budget", required=False, path=path)

        for section_name, tbl in (
            ("agent", agent_tbl),
            ("instructions", inst_tbl),
            ("memory", mem_tbl),
            ("sandbox", sbx_tbl),
            ("safety", safe_tbl),
            ("loop", loop_tbl),
            ("bus", bus_tbl),
            ("resources", res_tbl),
            ("budget", bud_tbl),
        ):
            _reject_unknown_keys(
                tbl,
                allowed=_ALLOWED_TABLE_KEYS[section_name],
                scope=f"[{section_name}]",
                path=path,
            )

        agent_id = _expect_str(agent_tbl, "id", section="agent", path=path, required=True)
        policy_raw = _expect_str(
            sbx_tbl, "policy", section="sandbox", path=path, default="none"
        )

        spec = AgentSpec(
            id=agent_id,
            name=_expect_str(agent_tbl, "name", section="agent", path=path, required=True),
            role=_expect_str(agent_tbl, "role", section="agent", path=path, required=True),
            playbook=_expect_str(
                inst_tbl, "playbook", section="instructions", path=path, required=True
            ),
            model_tier=_expect_str(
                agent_tbl, "model_tier", section="agent", path=path, default="flash"
            ),
            pin_conversation=_expect_bool(
                agent_tbl, "pin_conversation", section="agent", path=path, default=False
            ),
            tags=_expect_str_list(agent_tbl, "tags", section="agent", path=path),
            skills=_expect_str_list(inst_tbl, "skills", section="instructions", path=path),
            context_files=_expect_str_list(
                inst_tbl, "context_files", section="instructions", path=path
            ),
            status_command=_expect_str_list(
                inst_tbl, "status_command", section="instructions", path=path
            ),
            status_timeout_seconds=_expect_int(
                inst_tbl,
                "status_timeout_seconds",
                section="instructions",
                path=path,
                default=10,
            ),
            memory_namespace=_expect_str(
                mem_tbl, "namespace", section="memory", path=path, default=agent_id
            ),
            memory_tags=_expect_str_list(mem_tbl, "tags", section="memory", path=path),
            memory_recall_query=_expect_str(
                mem_tbl, "recall_query", section="memory", path=path, default=""
            ),
            memory_recall_limit=_expect_int(
                mem_tbl, "recall_limit", section="memory", path=path, default=3
            ),
            sandbox_policy=cast(SandboxPolicy, policy_raw),
            sandbox_project_dir=_expect_str(
                sbx_tbl, "project_dir", section="sandbox", path=path, default=""
            ),
            sandbox_justification=_expect_str(
                sbx_tbl, "justification", section="sandbox", path=path, default=""
            ),
            approval_gates=_expect_str_list(
                safe_tbl, "approval_gates", section="safety", path=path
            ),
            guardrails_file=_expect_optional_str(
                safe_tbl, "guardrails_file", section="safety", path=path
            ),
            local_guardrails_file=_expect_optional_str(
                safe_tbl, "local_guardrails_file", section="safety", path=path
            ),
            max_draft_sentences=_expect_optional_int(
                safe_tbl, "max_draft_sentences", section="safety", path=path
            ),
            loop_tick_command=_expect_str_list(
                loop_tbl, "tick_command", section="loop", path=path
            ),
            loop_timeout_seconds=_expect_int(
                loop_tbl, "timeout_seconds", section="loop", path=path, default=30
            ),
            loop_signal_mode=cast(
                LoopSignalMode,
                _expect_str(
                    loop_tbl, "signal_mode", section="loop", path=path, default="exit_code"
                ),
            ),
            loop_signal_exit_codes=_expect_int_list(
                loop_tbl, "signal_exit_codes", section="loop", path=path, default=(10,)
            ),
            loop_on_signal=cast(
                LoopOnSignal,
                _expect_str(
                    loop_tbl, "on_signal", section="loop", path=path, default="notify"
                ),
            ),
            loop_remind_in=_expect_str(
                loop_tbl, "remind_in", section="loop", path=path, default="0m"
            ),
            manifest_path=str(path),
            loop_dispatch_to=_expect_str(
                loop_tbl, "dispatch_to", section="loop", path=path, default=""
            ),
            bus_node_id=_expect_str(
                bus_tbl, "node_id", section="bus", path=path, default="workstation"
            ),
            bus_capabilities=_expect_str_list(
                bus_tbl, "capabilities", section="bus", path=path
            ),
            bus_subscribes=_expect_str_list(
                bus_tbl, "subscribes", section="bus", path=path
            ),
            bus_emits_allowed=_expect_str_list(
                bus_tbl, "emits_allowed", section="bus", path=path
            ),
            bus_claim_lease_seconds=_expect_int(
                bus_tbl, "claim_lease_seconds", section="bus", path=path, default=300
            ),
            bus_discovery_ttl_seconds=_expect_int(
                bus_tbl, "discovery_ttl_seconds", section="bus", path=path, default=600
            ),
            workspace_strategy=cast(
                WorkspaceStrategy,
                _expect_str(
                    res_tbl, "workspace_strategy", section="resources", path=path, default="none"
                ),
            ),
            fenced_resource=_expect_str(
                res_tbl, "fenced_resource", section="resources", path=path, default=""
            ),
            lease_mode=cast(
                ResourceLeaseMode,
                _expect_str(
                    res_tbl, "lease_mode", section="resources", path=path, default="WRITE"
                ),
            ),
            lease_ttl_seconds=_expect_int(
                res_tbl, "lease_ttl_seconds", section="resources", path=path, default=900
            ),
            required_pools=_expect_str_list(
                res_tbl, "required_pools", section="resources", path=path
            ),
            budget_max_runs_per_day=_expect_optional_int(
                bud_tbl, "max_runs_per_day", section="budget", path=path
            ),
            budget_max_cost_usd_per_day=_expect_optional_float(
                bud_tbl, "max_cost_usd_per_day", section="budget", path=path
            ),
        )
        spec.validate(self._workspace_root)
        if AGENT_ID_RE.fullmatch(spec.id) and spec.id != expected_dir_name:
            raise SpecValidationError(
                f"Manifest {path} declares agent.id={spec.id!r}, "
                f"expected directory name {expected_dir_name!r}."
            )
        return spec
