"""Unit tests for HarnessService use cases (C2, C3, C4, C5)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from typing import cast

from agent_harness.domain import (
    ActiveSessionExistsError,
    AgentSpec,
    CommandResult,
    HarnessError,
    MemoryHit,
    RuntimeAdapterError,
    SandboxPolicy,
    SandboxPolicyError,
    SessionNotFoundError,
    SessionRecord,
    SpecValidationError,
)
from agent_harness.services import HarnessService
if __package__:
    from .fakes import (
        FakeClock,
        FakeCommandRunner,
        FakeGuardrails,
        FakeIdGen,
        FakeMemory,
        FakeRegistry,
        FakeRuntime,
        FakeSandbox,
        FakeSessionStore,
    )
else:
    from fakes import (
        FakeClock,
        FakeCommandRunner,
        FakeGuardrails,
        FakeIdGen,
        FakeMemory,
        FakeRegistry,
        FakeRuntime,
        FakeSandbox,
        FakeSessionStore,
    )


def _setup_workspace(tmp: str) -> Path:
    root = Path(tmp)
    (root / "agents" / "docs-auditor").mkdir(parents=True)
    (root / "agents" / "docs-auditor" / "PLAYBOOK.md").write_text(
        "Step 1: Verify headings.\nStep 2: Report broken links.\n",
        encoding="utf-8",
    )
    (root / "skills" / "audit").mkdir(parents=True)
    (root / "skills" / "audit" / "SKILL.md").write_text("# Audit Skill\n", encoding="utf-8")
    (root / "docs").mkdir(parents=True)
    (root / "docs" / "existing.md").write_text("Exists\n", encoding="utf-8")
    return root


def _make_spec(**overrides: object) -> AgentSpec:
    defaults: dict[str, object] = {
        "id": "docs-auditor",
        "name": "Docs Auditor Agent",
        "role": "Audit repository markdown structure and links",
        "model_tier": "pro",
        "pin_conversation": True,
        "tags": ("agent-harness", "docs-auditor"),
        "playbook": "agents/docs-auditor/PLAYBOOK.md",
        "skills": ("skills/audit/SKILL.md",),
        "context_files": ("docs/existing.md", "docs/missing.md"),
        "status_command": ("bin/docs-status", "--brief"),
        "status_timeout_seconds": 5,
        "memory_namespace": "docs-auditor",
        "memory_tags": ("docs-audit",),
        "memory_recall_query": "docs-auditor checkpoint",
        "memory_recall_limit": 2,
        "sandbox_policy": "host_exception",
        "sandbox_justification": "Read-only local docs validation.",
        "approval_gates": (
            "publish_docs: Never publish external documentation without human confirmation.",
        ),
    }
    defaults.update(overrides)
    return AgentSpec(**defaults)  # type: ignore[arg-type]


def _build_service(
    root: Path,
    *,
    spec: AgentSpec | None = None,
    runtime: FakeRuntime | None = None,
    prompt_runtime: FakeRuntime | None = None,
    memory: FakeMemory | None = None,
    sandbox: FakeSandbox | None = None,
    runner: FakeCommandRunner | None = None,
    sessions: FakeSessionStore | None = None,
    clock: FakeClock | None = None,
) -> tuple[
    HarnessService,
    FakeSessionStore,
    FakeRuntime,
    FakeMemory,
    FakeCommandRunner,
    FakeClock,
]:
    chosen_spec = spec or _make_spec()
    chosen_sessions = sessions or FakeSessionStore()
    chosen_runtime = runtime or FakeRuntime("antigravity")
    chosen_prompt = prompt_runtime or FakeRuntime("prompt", emit_conversation_id=False)
    chosen_memory = memory or FakeMemory()
    chosen_sandbox = sandbox or FakeSandbox(ready=True)
    chosen_runner = runner or FakeCommandRunner(
        CommandResult(argv=(), returncode=0, stdout="docs-ok: 12 files\n", stderr="")
    )
    chosen_clock = clock or FakeClock()

    service = HarnessService(
        workspace_root=root,
        registry=FakeRegistry([chosen_spec]),
        sessions=chosen_sessions,
        runtimes={"antigravity": chosen_runtime, "prompt": chosen_prompt},
        memory=chosen_memory,
        sandbox=chosen_sandbox,
        guardrails=FakeGuardrails(),
        command_runner=chosen_runner,
        clock=chosen_clock,
        id_gen=FakeIdGen(),
    )
    return service, chosen_sessions, chosen_runtime, chosen_memory, chosen_runner, chosen_clock


class TestSandboxEnforcement(unittest.TestCase):
    """C2: docker_sandbox refuses spawn when SandboxPort reports not ready."""

    def test_docker_sandbox_refuses_spawn_when_not_ready(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _setup_workspace(tmp)
            spec = _make_spec(
                sandbox_policy="docker_sandbox",
                sandbox_project_dir="services/docs",
                sandbox_justification="",
            )
            sandbox = FakeSandbox(ready=False, detail="Docker daemon unavailable")
            service, sessions, runtime, _, _, _ = _build_service(
                root, spec=spec, sandbox=sandbox
            )

            with self.assertRaises(SandboxPolicyError) as ctx:
                service.spawn_agent("docs-auditor")

            self.assertIn("Docker daemon unavailable", str(ctx.exception))
            self.assertEqual(runtime.created, [])
            self.assertEqual(sessions.list_sessions(), [])

    def test_unknown_sandbox_policy_fails_closed_when_not_ready(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _setup_workspace(tmp)
            spec = _make_spec(sandbox_policy=cast(SandboxPolicy, "future_isolation"))
            sandbox = FakeSandbox(ready=False, detail="Unsupported policy")
            service, _, runtime, _, _, _ = _build_service(
                root, spec=spec, sandbox=sandbox
            )
            with self.assertRaises(SandboxPolicyError):
                service.spawn_agent("docs-auditor")
            self.assertEqual(runtime.created, [])


class TestSessionLifecycleInvariants(unittest.TestCase):
    """C3: Prevent duplicate active sessions unless --force supersedes prior active."""

    def test_spawn_blocks_duplicate_active_session_without_force(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _setup_workspace(tmp)
            service, sessions, runtime, _, _, _ = _build_service(root)

            first = service.spawn_agent("docs-auditor")
            self.assertEqual(first.record.status, "active")
            self.assertEqual(first.record.conversation_id, "conv-001")
            self.assertTrue(runtime.created[0].pin)

            with self.assertRaises(ActiveSessionExistsError) as ctx:
                service.spawn_agent("docs-auditor")

            msg = str(ctx.exception)
            self.assertIn(first.record.session_id, msg)
            self.assertIn("conv-001", msg)
            self.assertEqual(len(sessions.list_sessions("docs-auditor")), 1)
            self.assertEqual(len(runtime.created), 1)

    def test_spawn_with_force_supersedes_prior_active_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _setup_workspace(tmp)
            service, sessions, _, _, _, clock = _build_service(root)

            first = service.spawn_agent("docs-auditor")
            writes_before = sessions.write_calls
            clock.advance(minutes=5)
            second = service.spawn_agent("docs-auditor", force=True, pin=False)

            # Supersede + new active session must happen in a single atomic batch save.
            self.assertEqual(sessions.write_calls, writes_before + 1)
            all_recs = sessions.list_sessions("docs-auditor")
            self.assertEqual(len(all_recs), 2)
            active = [r for r in all_recs if r.status == "active"]
            superseded = [r for r in all_recs if r.status == "superseded"]
            self.assertEqual([r.session_id for r in active], [second.record.session_id])
            self.assertEqual([r.session_id for r in superseded], [first.record.session_id])

    def test_force_spawn_preserves_prior_active_if_runtime_creation_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _setup_workspace(tmp)
            service, sessions, runtime, _, _, _ = _build_service(root)

            first = service.spawn_agent("docs-auditor")
            runtime.create_error = RuntimeAdapterError("HTTP 403 blocked")

            with self.assertRaises(RuntimeAdapterError):
                service.spawn_agent("docs-auditor", force=True)

            stored = sessions.get_session(first.record.session_id)
            assert stored is not None
            self.assertEqual(stored.status, "active")

    def test_status_degrades_to_unreachable_and_archive_handles_runtime_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _setup_workspace(tmp)
            service, sessions, runtime, _, _, _ = _build_service(root)

            spawned = service.spawn_agent("docs-auditor")
            runtime.state_error = RuntimeAdapterError("connection refused")

            entries = service.status("docs-auditor")
            self.assertEqual(len(entries), 1)
            self.assertTrue(entries[0].runtime_state.startswith("UNREACHABLE ("))
            self.assertIn("connection refused", entries[0].runtime_state)

            runtime.archive_error = RuntimeAdapterError("connection refused")
            archived = service.archive_session("docs-auditor", spawned.record.session_id)
            self.assertEqual(archived.record.status, "archived")
            self.assertEqual(len(archived.warnings), 1)
            stored = sessions.get_session(spawned.record.session_id)
            assert stored is not None
            self.assertEqual(stored.status, "archived")

            with self.assertRaises(SessionNotFoundError):
                service.archive_session("docs-auditor", "sess-missing")

    def test_status_multi_agent_local_only_unknown_runtime_and_live_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _setup_workspace(tmp)
            preloaded = [
                SessionRecord(
                    session_id="sess-local",
                    agent_id="other-agent",
                    runtime="custom",
                    conversation_id=None,
                    title="Local",
                    status="active",
                    created_at="2026-12-09T10:00:00Z",
                    updated_at="2026-12-09T10:00:00Z",
                ),
                SessionRecord(
                    session_id="sess-unknown-rt",
                    agent_id="docs-auditor",
                    runtime="legacy_rt",
                    conversation_id="legacy-99",
                    title="Legacy",
                    status="active",
                    created_at="2026-12-09T10:01:00Z",
                    updated_at="2026-12-09T10:01:00Z",
                ),
            ]
            store = FakeSessionStore(preloaded)
            service, _, _, _, _, _ = _build_service(root, sessions=store)
            spawned = service.spawn_agent("docs-auditor", force=True)

            all_entries = service.status()
            by_id = {e.record.session_id: e for e in all_entries}
            self.assertEqual(by_id["sess-local"].runtime_state, "LOCAL_ONLY")
            self.assertIsNone(by_id["sess-local"].runtime_pinned)
            self.assertEqual(
                by_id["sess-unknown-rt"].runtime_state, "UNKNOWN_RUNTIME (legacy_rt)"
            )
            live_entry = by_id[spawned.record.session_id]
            self.assertEqual(live_entry.runtime_state, "RUN_STATE_RUNNING")
            self.assertTrue(live_entry.runtime_pinned)
            self.assertFalse(live_entry.runtime_archived)

            # Cross-agent archive rejected.
            with self.assertRaises(SessionNotFoundError):
                service.archive_session("docs-auditor", "sess-local")

            # Archiving a session whose runtime is not wired emits a visible warning.
            arch = service.archive_session("docs-auditor", "sess-unknown-rt")
            self.assertEqual(arch.record.status, "archived")
            self.assertEqual(len(arch.warnings), 1)
            self.assertIn("unknown runtime 'legacy_rt'", arch.warnings[0])


class TestBootstrapCompilation(unittest.TestCase):
    """C4: Deterministic section order + graceful degradation on memory/status failure."""

    def test_compile_bootstrap_is_deterministic_and_includes_all_sections_in_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _setup_workspace(tmp)
            memory = FakeMemory(
                hits=[
                    MemoryHit(
                        uri="memory://sessions/docs-auditor/h-1",
                        sha256="a" * 64,
                        kind="session",
                        title="docs-auditor checkpoint (2026-12-08)",
                        tags=("docs-auditor",),
                        snippet="Verified 10 of 12 guides.",
                    )
                ],
            )
            service, _, _, _, _, _ = _build_service(root, memory=memory)

            first = service.compile_bootstrap("docs-auditor", task_note="Audit README links.")
            second = service.compile_bootstrap("docs-auditor", task_note="Audit README links.")
            self.assertEqual(first, second)
            self.assertEqual(first.warnings, ())

            expected_headings = [
                "# Agent Bootstrap: Docs Auditor Agent (docs-auditor)",
                "## Hard Approval Gates",
                "## Playbook",
                "## Mounted Skills",
                "## Canonical Context Files",
                "## Latest Session Handoffs (agent-memory)",
                "## Live Workspace Status Snapshot",
                "## Initial Task",
            ]
            positions = [first.prompt.index(h) for h in expected_headings]
            self.assertEqual(positions, sorted(positions))
            self.assertIn("publish_docs:", first.prompt)
            self.assertIn("Step 1: Verify headings.", first.prompt)
            self.assertIn("skills/audit/SKILL.md", first.prompt)
            self.assertIn("[EXISTS] `docs/existing.md`", first.prompt)
            self.assertIn("[MISSING] `docs/missing.md`", first.prompt)
            self.assertNotIn("## Due Reminders", first.prompt)
            self.assertIn("memory://sessions/docs-auditor/h-1", first.prompt)
            self.assertIn("Verified 10 of 12 guides.", first.prompt)
            self.assertIn("docs-ok: 12 files", first.prompt)
            self.assertIn("Audit README links.", first.prompt)

    def test_compile_bootstrap_degrades_gracefully_on_memory_and_status_failures(self) -> None:
        scenarios = [
            (
                "nonzero_exit",
                CommandResult(argv=(), returncode=1, stdout="", stderr="boom stderr"),
                "exited with code 1",
            ),
            (
                "timeout",
                CommandResult(
                    argv=(), returncode=None, stdout="", stderr="", timed_out=True, error="timeout"
                ),
                "timed out after 5s",
            ),
            (
                "missing_bin",
                CommandResult(
                    argv=(),
                    returncode=None,
                    stdout="",
                    stderr="",
                    error="Executable not found: bin/docs-status",
                ),
                "Executable not found",
            ),
        ]
        for label, cmd_result, expected_fragment in scenarios:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                root = _setup_workspace(tmp)
                memory = FakeMemory(
                    search_error=HarnessError("fts index unavailable"),
                )
                service, _, _, _, _, _ = _build_service(
                    root,
                    memory=memory,
                    runner=FakeCommandRunner(cmd_result),
                )
                compiled = service.compile_bootstrap("docs-auditor")
                self.assertEqual(len(compiled.warnings), 2)
                self.assertIn("WARNING:", compiled.prompt)
                self.assertIn("fts index unavailable", compiled.prompt)
                self.assertIn(expected_fragment, compiled.prompt)
                self.assertNotIn("## Initial Task", compiled.prompt)

    def test_compile_bootstrap_catches_runner_exception_and_invalid_utf8_playbook(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _setup_workspace(tmp)
            service, _, _, _, _, _ = _build_service(
                root,
                runner=FakeCommandRunner(error_to_raise=RuntimeError("unexpected crash")),
            )
            compiled = service.compile_bootstrap("docs-auditor")
            self.assertEqual(len(compiled.warnings), 1)
            self.assertIn("unexpected crash", compiled.warnings[0])
            self.assertIn("> WARNING:", compiled.prompt)

            # Invalid UTF-8 playbook raises SpecValidationError (never uncaught UnicodeDecodeError).
            (root / "agents" / "docs-auditor" / "PLAYBOOK.md").write_bytes(b"\xff\xfe\x00bad")
            with self.assertRaises(SpecValidationError):
                service.compile_bootstrap("docs-auditor")

    def test_md4_compile_bootstrap_cache_prefix_is_stable_across_timestamps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _setup_workspace(tmp)
            service, _, _, _, _, clock = _build_service(root)

            first = service.compile_bootstrap("docs-auditor", task_note="Audit README links.")
            clock.advance(minutes=45)
            second = service.compile_bootstrap("docs-auditor", task_note="Audit README links.")

            marker = "## Live Workspace Status Snapshot"
            head1, sep1, tail1 = first.prompt.partition(marker)
            head2, sep2, tail2 = second.prompt.partition(marker)

            self.assertEqual(sep1, marker)
            self.assertEqual(sep2, marker)
            self.assertEqual(head1.encode("utf-8"), head2.encode("utf-8"))
            self.assertNotIn("Compiled at:", head1)
            self.assertIn(f"- **Compiled at:** {first.compiled_at}", tail1)
            self.assertIn(f"- **Compiled at:** {second.compiled_at}", tail2)
            self.assertNotEqual(tail1, tail2)


class TestCheckpoint(unittest.TestCase):
    """C5: checkpoint scrubs secrets via MemoryPort and updates active SessionRecord."""

    def test_checkpoint_scrubs_secrets_and_updates_active_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _setup_workspace(tmp)
            service, sessions, _, memory, _, clock = _build_service(root)

            spawned = service.spawn_agent("docs-auditor")
            clock.advance(minutes=10)
            raw_secret = "sk-proj-" + "CheckpointSecret1234567890"
            raw_gh = "ghp_" + "CheckpointGhToken1234567890"

            res = service.checkpoint(
                "docs-auditor",
                summary=f"Completed link scan; ignored leaked {raw_secret}.",
                next_actions=(f"Rotate {raw_gh}", "Re-run validation"),
            )

            self.assertTrue(res.scrubbed)
            self.assertEqual(
                res.handoff_id,
                f"memory://sessions/docs-auditor/2026-12-09t121000z-docs-auditor-ckpt-001#sha256={1:064x}",
            )
            self.assertEqual(res.session_id, spawned.record.session_id)

            self.assertEqual(len(memory.saved_notes), 1)
            saved_note = memory.saved_notes[0]
            self.assertEqual(
                saved_note.uri,
                "memory://sessions/docs-auditor/2026-12-09t121000z-docs-auditor-ckpt-001",
            )
            self.assertEqual(saved_note.title, "docs-auditor checkpoint 2026-12-09T12:10:00Z")
            self.assertNotIn(raw_secret, saved_note.body)
            self.assertNotIn(raw_gh, saved_note.body)
            self.assertIn("[REDACTED:API_KEY]", saved_note.body)
            self.assertIn("[REDACTED:GITHUB_TOKEN]", saved_note.body)
            self.assertIn("- Re-run validation", saved_note.body)
            self.assertEqual(saved_note.author, "cell:workstation/docs-auditor")

            updated = sessions.get_session(spawned.record.session_id)
            assert updated is not None
            self.assertEqual(updated.last_handoff_id, res.handoff_id)
            self.assertEqual(updated.last_checkpoint_at, res.checkpoint_at)

    def test_checkpoint_without_active_session_explicit_session_id_and_cross_agent_rejection(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _setup_workspace(tmp)
            foreign = SessionRecord(
                session_id="sess-foreign",
                agent_id="other-agent",
                runtime="prompt",
                conversation_id=None,
                title="Foreign",
                status="active",
                created_at="2026-12-09T11:00:00Z",
                updated_at="2026-12-09T11:00:00Z",
            )
            archived_own = SessionRecord(
                session_id="sess-archived-own",
                agent_id="docs-auditor",
                runtime="prompt",
                conversation_id=None,
                title="Old",
                status="archived",
                created_at="2026-12-09T11:05:00Z",
                updated_at="2026-12-09T11:06:00Z",
            )
            store = FakeSessionStore([foreign, archived_own])
            service, _, _, memory, _, _ = _build_service(root, sessions=store)

            # Without an active session for docs-auditor, checkpoint succeeds with session_id=None.
            no_active = service.checkpoint("docs-auditor", summary="Standalone check.")
            self.assertIsNone(no_active.session_id)

            # Same-second second checkpoint gets a distinct deterministic note_id.
            explicit = service.checkpoint(
                "docs-auditor",
                summary="Retroactive note on archived session.",
                session_id="sess-archived-own",
            )
            self.assertEqual(explicit.session_id, "sess-archived-own")
            self.assertNotEqual(no_active.handoff_id, explicit.handoff_id)
            self.assertEqual(len(memory.saved_notes), 2)
            updated_arch = store.get_session("sess-archived-own")
            assert updated_arch is not None
            self.assertEqual(updated_arch.last_handoff_id, explicit.handoff_id)

            # Cross-agent session_id rejected without writing memory note.
            with self.assertRaises(SessionNotFoundError):
                service.checkpoint(
                    "docs-auditor",
                    summary="Should fail.",
                    session_id="sess-foreign",
                )
            self.assertEqual(len(memory.saved_notes), 2)

    def test_checkpoint_rejects_empty_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _setup_workspace(tmp)
            service, _, _, memory, _, _ = _build_service(root)
            with self.assertRaises(SpecValidationError):
                service.checkpoint("docs-auditor", summary="   ")
            self.assertEqual(memory.saved_notes, [])


class TestInjectionTelemetryAndPreRrfFloors(unittest.TestCase):
    """Slice 2C-2A: pre-RRF floor forwarding, injection telemetry, and audit persistence."""

    def test_compile_bootstrap_forwards_floors_and_captures_injected_uris(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _setup_workspace(tmp)
            spec = _make_spec(memory_min_bm25=1.25, memory_min_cosine=0.35)
            hits = [
                MemoryHit(
                    uri="memory://sessions/docs-auditor/h1",
                    sha256="a" * 64,
                    kind="session",
                    title="Handoff 1",
                    tags=("docs-auditor",),
                    snippet="summary 1",
                ),
                MemoryHit(
                    uri="memory://sessions/docs-auditor/h2",
                    sha256="b" * 64,
                    kind="session",
                    title="Handoff 2",
                    tags=("docs-auditor",),
                    snippet="summary 2",
                ),
            ]
            memory = FakeMemory(hits=hits)
            service, _, _, _, _, _ = _build_service(root, spec=spec, memory=memory)

            compiled = service.compile_bootstrap("docs-auditor")
            self.assertEqual(memory.search_floors, [(1.25, 0.35)])
            self.assertEqual(
                compiled.injected_memory_uris,
                ("memory://sessions/docs-auditor/h1", "memory://sessions/docs-auditor/h2"),
            )

    def test_spawn_and_claim_persist_injected_uris_and_record_inject_best_effort(self) -> None:
        from agent_harness.adapters.audit_jsonl import JsonlAuditLog
        from agent_harness.domain import BusEnvelopeView
        try:
            from .fakes import FakeBus
        except ImportError:
            from fakes import FakeBus  # type: ignore[no-redef]

        with tempfile.TemporaryDirectory() as tmp:
            root = _setup_workspace(tmp)
            audit_path = root / "var" / "audit.jsonl"
            audit = JsonlAuditLog(audit_path)
            # Write a legacy audit line without injected_memory_uris
            audit_path.parent.mkdir(parents=True, exist_ok=True)
            audit_path.write_text(
                '{"schema_version":1,"timestamp":"2026-12-09T10:00:00Z","agent_id":"docs-auditor","action":"tick","outcome":"NOOP"}\n',
                encoding="utf-8",
            )
            legacy_events = audit.tail(limit=5)
            self.assertEqual(len(legacy_events), 1)
            self.assertEqual(legacy_events[0].injected_memory_uris, ())

            hits = [
                MemoryHit(
                    uri="memory://sessions/docs-auditor/h1",
                    sha256="a" * 64,
                    kind="session",
                    title="Handoff 1",
                    tags=(),
                    snippet="snip",
                )
            ]
            spec = _make_spec(bus_capabilities=("docs-auditor",))
            memory = FakeMemory(hits=hits)
            bus = FakeBus()
            bus.queue.append(
                BusEnvelopeView(
                    id="env-1",
                    seq_id=1,
                    trace_id="trc-123",
                    parent_id=None,
                    from_actor="human:op",
                    to="role:docs-auditor",
                    kind="task",
                    ttl_hops=4,
                    payload_summary="Audit docs",
                    context_uris=(
                        ("memory://sessions/docs-auditor/h1", "a" * 64),
                        ("memory://shared/context-1", "c" * 64),
                        ("https://example.com/ignored", "d" * 64),
                    ),
                )
            )
            service = HarnessService(
                workspace_root=root,
                registry=FakeRegistry([spec]),
                sessions=FakeSessionStore(),
                runtimes={"antigravity": FakeRuntime("antigravity"), "prompt": FakeRuntime("prompt", emit_conversation_id=False)},
                memory=memory,
                sandbox=FakeSandbox(ready=True),
                guardrails=FakeGuardrails(),
                command_runner=FakeCommandRunner(CommandResult(argv=(), returncode=0, stdout="ok\n", stderr="")),
                clock=FakeClock(),
                id_gen=FakeIdGen(),
                audit_log=audit,
                bus=bus,
            )

            res = service.claim_work("docs-auditor", spawn_session=True)
            self.assertIsNotNone(res)
            # First call from spawn_agent (bootstrap URI), second from claim_work (remaining context memory:// URI)
            self.assertEqual(len(memory.inject_calls), 2)
            self.assertEqual(memory.inject_calls[0][0], ("memory://sessions/docs-auditor/h1",))
            self.assertEqual(memory.inject_calls[0][1], "cell:workstation/docs-auditor")
            self.assertEqual(memory.inject_calls[0][3], "trc-123")
            self.assertEqual(memory.inject_calls[1][0], ("memory://shared/context-1",))
            self.assertEqual(memory.inject_calls[1][3], "trc-123")

            events = audit.tail(limit=10)
            spawn_ev = [e for e in events if e.action == "spawn"][-1]
            claim_ev = [e for e in events if e.action == "claim"][-1]
            self.assertEqual(spawn_ev.injected_memory_uris, ("memory://sessions/docs-auditor/h1",))
            self.assertEqual(
                claim_ev.injected_memory_uris,
                ("memory://sessions/docs-auditor/h1", "memory://shared/context-1"),
            )

            # Best-effort: inject_error must not fail spawn_agent
            memory.inject_error = HarnessError("memory backend unavailable")
            spawn_res = service.spawn_agent("docs-auditor", force=True, trace_id="trc-err")
            self.assertEqual(spawn_res.bootstrap.injected_memory_uris, ("memory://sessions/docs-auditor/h1",))


if __name__ == "__main__":
    unittest.main()
