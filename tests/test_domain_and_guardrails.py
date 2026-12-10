"""Unit tests for domain invariants (C1) and regex/TOML guardrails (C6)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import cast

from agent_harness.adapters.guardrails_regex import (
    RegexGuardrails,
    count_sentences,
    scrub_secrets,
)
from agent_harness.domain import AgentSpec, SandboxPolicy, SpecValidationError


def _make_workspace(tmp: str) -> Path:
    root = Path(tmp)
    (root / "agents" / "release-triage").mkdir(parents=True)
    (root / "agents" / "release-triage" / "PLAYBOOK.md").write_text(
        "# Playbook\nFollow the checklist.\n", encoding="utf-8"
    )
    (root / "skills" / "notes").mkdir(parents=True)
    (root / "skills" / "notes" / "SKILL.md").write_text(
        "# Skill\nSummarize items.\n", encoding="utf-8"
    )
    return root


def _valid_spec(**overrides: object) -> AgentSpec:
    defaults: dict[str, object] = {
        "id": "release-triage",
        "name": "Release Triage Agent",
        "role": "Summarize blockers and changelog entries",
        "playbook": "agents/release-triage/PLAYBOOK.md",
        "skills": ("skills/notes/SKILL.md",),
        "sandbox_policy": "none",
    }
    defaults.update(overrides)
    return AgentSpec(**defaults)  # type: ignore[arg-type]


class TestAgentSpecValidation(unittest.TestCase):
    """C1: Invalid AgentSpec fails validation cleanly with specific errors."""

    def test_valid_spec_passes_with_missing_optional_context_and_local_guardrails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_workspace(tmp)
            spec = _valid_spec(
                context_files=("docs/not-yet-created.md",),
                local_guardrails_file="agents/release-triage/guardrails.local.toml",
                status_command=("bin/status-check", "--short"),
                max_draft_sentences=4,
            )
            spec.validate(root)

    def test_rejects_invalid_agent_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_workspace(tmp)
            for bad_id in (
                "",
                "UpperCase",
                "-leading-dash",
                "has space",
                "a" * 65,
                "../escape",
                "valid-id\n",
                "valid\x00id",
            ):
                spec = _valid_spec(id=bad_id)
                with self.subTest(bad_id=bad_id):
                    with self.assertRaises(SpecValidationError) as ctx:
                        spec.validate(root)
                    self.assertIn("agent.id", str(ctx.exception))

    def test_rejects_missing_playbook_and_missing_skill(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_workspace(tmp)
            spec = _valid_spec(
                playbook="agents/release-triage/NO_SUCH_PLAYBOOK.md",
                skills=("skills/notes/SKILL.md", "skills/missing/SKILL.md"),
            )
            with self.assertRaises(SpecValidationError) as ctx:
                spec.validate(root)
            msg = str(ctx.exception)
            self.assertIn("instructions.playbook", msg)
            self.assertIn("instructions.skills[1]", msg)

    def test_rejects_host_exception_without_justification(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_workspace(tmp)
            spec = _valid_spec(sandbox_policy="host_exception", sandbox_justification="   ")
            with self.assertRaises(SpecValidationError) as ctx:
                spec.validate(root)
            self.assertIn("sandbox.justification", str(ctx.exception))

    def test_rejects_docker_sandbox_without_project_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_workspace(tmp)
            spec = _valid_spec(sandbox_policy="docker_sandbox", sandbox_project_dir="")
            with self.assertRaises(SpecValidationError) as ctx:
                spec.validate(root)
            self.assertIn("sandbox.project_dir", str(ctx.exception))

    def test_rejects_unknown_sandbox_policy_and_missing_guardrails_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_workspace(tmp)
            spec = _valid_spec(
                sandbox_policy=cast(SandboxPolicy, "magic_vm"),
                guardrails_file="agents/release-triage/missing-guardrails.toml",
            )
            with self.assertRaises(SpecValidationError) as ctx:
                spec.validate(root)
            msg = str(ctx.exception)
            self.assertIn("sandbox.policy", msg)
            self.assertIn("safety.guardrails_file", msg)

    def test_rejects_blank_status_command_element_and_path_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_workspace(tmp)
            spec = _valid_spec(
                status_command=("python3", "   "),
                context_files=("../../outside.md",),
            )
            with self.assertRaises(SpecValidationError) as ctx:
                spec.validate(root)
            msg = str(ctx.exception)
            self.assertIn("status_command[1]", msg)
            self.assertIn("escapes workspace root", msg)

    def test_rejects_empty_name_role_and_invalid_numeric_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_workspace(tmp)
            spec = _valid_spec(
                name="  ",
                role="",
                status_timeout_seconds=0,
                memory_recall_limit=-1,
                max_draft_sentences=0,
            )
            with self.assertRaises(SpecValidationError) as ctx:
                spec.validate(root)
            msg = str(ctx.exception)
            self.assertIn("agent.name", msg)
            self.assertIn("agent.role", msg)
            self.assertIn("status_timeout_seconds", msg)
            self.assertIn("recall_limit", msg)
            self.assertIn("max_draft_sentences", msg)

    def test_rejects_absolute_path_and_symlink_escaping_workspace_but_allows_intra_symlink(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as outside:
            root = _make_workspace(tmp)
            outside_file = Path(outside) / "secret.md"
            outside_file.write_text("outside\n", encoding="utf-8")

            # Absolute path outside workspace must fail.
            abs_spec = _valid_spec(playbook=str(outside_file))
            with self.assertRaises(SpecValidationError) as ctx_abs:
                abs_spec.validate(root)
            self.assertIn("escapes workspace root", str(ctx_abs.exception))

            # Symlink pointing outside workspace must fail.
            escape_link = root / "agents" / "release-triage" / "escape.md"
            escape_link.symlink_to(outside_file)
            sym_spec = _valid_spec(playbook="agents/release-triage/escape.md")
            with self.assertRaises(SpecValidationError) as ctx_sym:
                sym_spec.validate(root)
            self.assertIn("escapes workspace root", str(ctx_sym.exception))

            # Intra-workspace symlink is allowed.
            shared = root / "docs" / "shared-playbook.md"
            shared.parent.mkdir(parents=True, exist_ok=True)
            shared.write_text("# Shared\n", encoding="utf-8")
            intra_link = root / "agents" / "release-triage" / "intra.md"
            intra_link.symlink_to(Path("../../docs/shared-playbook.md"))
            _valid_spec(playbook="agents/release-triage/intra.md").validate(root)

            # Absolute path inside workspace is also allowed.
            _valid_spec(playbook=str(shared)).validate(root)

    def test_rejects_null_bytes_and_non_int_numeric_types(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_workspace(tmp)
            spec = _valid_spec(
                playbook="agents/release-triage/PLAYBOOK.md\x00.txt",
                status_command=("python3", "-c", "print(1)\x00"),
                status_timeout_seconds=cast(int, 1.5),
                memory_recall_limit=cast(int, True),
                max_draft_sentences=cast(int, "4"),
            )
            with self.assertRaises(SpecValidationError) as ctx:
                spec.validate(root)
            msg = str(ctx.exception)
            self.assertIn("NUL byte", msg)
            self.assertIn("status_command[2]", msg)
            self.assertIn("status_timeout_seconds", msg)
            self.assertIn("recall_limit", msg)
            self.assertIn("max_draft_sentences", msg)

    def test_rejects_absolute_outside_status_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_workspace(tmp)
            spec = _valid_spec(status_command=("/bin/echo", "hi"))
            with self.assertRaises(SpecValidationError) as ctx:
                spec.validate(root)
            self.assertIn("status_command[0]", str(ctx.exception))
            self.assertIn("escapes workspace root", str(ctx.exception))


class TestRegexGuardrails(unittest.TestCase):
    """C6: Secret scanner, word-boundary forbidden terms, redacted snippets, warnings."""

    def setUp(self) -> None:
        self.guardrails = RegexGuardrails()

    def test_blocks_all_secret_families_without_echoing_raw_values(self) -> None:
        # Constructed with synthetic fragments for scanner verification.
        secrets = {
            "secret_private_key": (
                "-----BEGIN SYNTHETIC PRIVATE KEY-----\n"
                "MIIBSYNTHETICKEYDATA1234567890\n"
                "-----END SYNTHETIC PRIVATE KEY-----"
            ),
            "secret_api_key": "sk-proj-" + "SyntheticKey1234567890",
            "secret_github_token": "ghp_" + "SyntheticToken1234567890abcd",
            "secret_github_pat": "github_pat_" + "SyntheticPat_1234567890abcdef",
            "secret_aws_key": "AKIA" + "SYNTHETIC1234567",
            "secret_slack_token": "xoxb-" + "1234567890-synthetic",
            "secret_bearer_token": "Bearer " + "synth.bearer.token.9876543210",
            "secret_env_assignment": "SERVICE_PASSWORD=SynthPassValue998877",
        }
        raw_sensitive_tokens = [
            "MIIBSYNTHETICKEYDATA1234567890",
            secrets["secret_api_key"],
            secrets["secret_github_token"],
            secrets["secret_github_pat"],
            secrets["secret_aws_key"],
            secrets["secret_slack_token"],
            "synth.bearer.token.9876543210",
            "SynthPassValue998877",
        ]
        body = "\n".join(f"Sample line for {k}: {v} end." for k, v in secrets.items())

        with tempfile.TemporaryDirectory() as tmp:
            root = _make_workspace(tmp)
            report = self.guardrails.check_text(body, _valid_spec(), root)

        self.assertFalse(report.ok)
        found_rules = {v.rule for v in report.violations if v.severity == "error"}
        self.assertTrue(set(secrets.keys()).issubset(found_rules), found_rules)
        for violation in report.violations:
            self.assertIn("[MATCH:REDACTED]", violation.snippet)
            for raw_token in raw_sensitive_tokens:
                self.assertNotIn(raw_token, violation.snippet)
                self.assertNotIn(raw_token, violation.message)

    def test_masks_neighboring_secrets_and_forbidden_terms_on_same_line(self) -> None:
        raw_term = "SYNTH_FORBIDDEN_CORP"
        raw_key = "sk-ant-" + "AbCdEfGhIjKlMnOpQrStUv"
        text = f"Note about {raw_term} with {raw_key} attached."

        with tempfile.TemporaryDirectory() as tmp:
            root = _make_workspace(tmp)
            local_file = root / "agents" / "release-triage" / "guardrails.local.toml"
            local_file.write_text(
                'forbidden_terms = ["SYNTH_FORBIDDEN_CORP"]\n', encoding="utf-8"
            )
            spec = _valid_spec(
                local_guardrails_file="agents/release-triage/guardrails.local.toml"
            )
            report = self.guardrails.check_text(text, spec, root)

        self.assertFalse(report.ok)
        self.assertEqual(len(report.violations), 2)
        for violation in report.violations:
            self.assertEqual(violation.line, 1)
            self.assertNotIn(raw_term, violation.snippet)
            self.assertNotIn(raw_key, violation.snippet)
            self.assertNotIn(raw_term, violation.message)
            self.assertNotIn(raw_key, violation.message)
            self.assertEqual(violation.snippet.count("[MATCH:REDACTED]"), 2)

    def test_word_boundary_matching_and_forbidden_regex_patterns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_workspace(tmp)
            local_file = root / "agents" / "release-triage" / "guardrails.local.toml"
            local_file.write_text(
                'forbidden_terms = ["SYNTH_FORBIDDEN_CORP", "Project Cobalt"]\n'
                'forbidden_patterns = ["\\\\bSYNTH-[0-9]{4}\\\\b"]\n',
                encoding="utf-8",
            )
            spec = _valid_spec(
                local_guardrails_file="agents/release-triage/guardrails.local.toml"
            )

            # Substring super-words must NOT trigger word-boundary forbidden_terms.
            clean_text = (
                "Discussed PRESYNTH_FORBIDDEN_CORP, SYNTH_FORBIDDEN_CORP2, "
                "and Project Cobaltium metrics."
            )
            clean_report = self.guardrails.check_text(clean_text, spec, root)
            self.assertTrue(clean_report.ok, clean_report.violations)
            self.assertEqual(clean_report.violations, ())

            # Exact word-boundary matches (case-insensitive, with punctuation) MUST fail.
            dirty_text = (
                "Line one mentions (synth_forbidden_corp) work.\n"
                "Line two cites project cobalt and ticket synth-4042."
            )
            dirty_report = self.guardrails.check_text(dirty_text, spec, root)
            self.assertFalse(dirty_report.ok)
            rules_and_lines = [(v.rule, v.line) for v in dirty_report.violations]
            self.assertEqual(
                rules_and_lines,
                [
                    ("forbidden_term", 1),
                    ("forbidden_term", 2),
                    ("forbidden_pattern", 2),
                ],
            )
            for v in dirty_report.violations:
                self.assertNotIn("synth_forbidden_corp", v.snippet.lower())
                self.assertNotIn("project cobalt", v.snippet.lower())
                self.assertNotIn("synth-4042", v.snippet.lower())
                self.assertNotIn("synth_forbidden_corp", v.message.lower())

    def test_missing_local_guardrails_warns_without_failing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_workspace(tmp)
            spec = _valid_spec(
                local_guardrails_file="agents/release-triage/guardrails.local.toml"
            )
            report = self.guardrails.check_text("Clean single sentence.", spec, root)

        self.assertTrue(report.ok)
        self.assertEqual(len(report.violations), 1)
        self.assertEqual(report.violations[0].severity, "warning")
        self.assertEqual(report.violations[0].rule, "local_guardrails_missing")

    def test_malformed_local_guardrails_and_missing_base_guardrails_are_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_workspace(tmp)
            bad_local = root / "agents" / "release-triage" / "guardrails.local.toml"
            bad_local.write_text("forbidden_terms = [unclosed\n", encoding="utf-8")
            spec = _valid_spec(
                guardrails_file="agents/release-triage/missing-base.toml",
                local_guardrails_file="agents/release-triage/guardrails.local.toml",
            )
            report = self.guardrails.check_text("Clean text.", spec, root)

        self.assertFalse(report.ok)
        config_errors = [
            v for v in report.violations if v.severity == "error" and v.rule == "guardrails_config"
        ]
        self.assertEqual(len(config_errors), 2)

    def test_sentence_counter_ignores_urls_decimals_and_abbreviations_and_warns_only(self) -> None:
        draft = (
            "Dr. Lee improved accuracy to 0.880 (e.g. U.S. evals, i.e. 3.12.3 vs. baseline) "
            "after earning a B.Sc. degree. "
            "See https://example.org/reports/v1.2/summary.html for logs, Mr. Chen and Ms. Patel, etc."
        )
        self.assertEqual(count_sentences(draft), 2)
        self.assertEqual(count_sentences(""), 0)
        self.assertEqual(count_sentences("Single line without period"), 1)
        self.assertEqual(count_sentences("See https://example.org/a. Next one!"), 2)

        long_draft = "One. Two. Three. Four. Five."
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_workspace(tmp)
            spec = _valid_spec(max_draft_sentences=4)
            report = self.guardrails.check_text(long_draft, spec, root)

        self.assertTrue(report.ok)
        self.assertEqual(report.sentence_count, 5)
        self.assertEqual(len(report.violations), 1)
        self.assertEqual(report.violations[0].severity, "warning")
        self.assertEqual(report.violations[0].rule, "max_draft_sentences")

    def test_scrub_secrets_is_idempotent_and_ignores_exact_redacted_placeholder(self) -> None:
        raw = "API_KEY=VerySecretValue12345 and sk-proj-AbCdEfGhIjKlMnOpQrSt"
        once = scrub_secrets(raw)
        twice = scrub_secrets(once)
        self.assertEqual(once, twice)
        self.assertNotIn("VerySecretValue12345", once)
        self.assertNotIn("AbCdEfGhIjKlMnOpQrSt", once)

        with tempfile.TemporaryDirectory() as tmp:
            root = _make_workspace(tmp)
            report = self.guardrails.check_text(once, _valid_spec(), root)
        self.assertTrue(report.ok, report.violations)

        # Prefix spoofing of [REDACTED] must still be caught!
        spoofed = "API_KEY=[REDACTED]RealSecret99999"
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_workspace(tmp)
            spoof_report = self.guardrails.check_text(spoofed, _valid_spec(), root)
        self.assertFalse(spoof_report.ok)

    def test_pkcs8_and_truncated_pem_blocked_and_scrubbed(self) -> None:
        pkcs8 = (
            "Before\n"
            "-----BEGIN PRIVATE KEY-----\n"
            "MIIEPKCS8SYNTHETICBODY123456\n"
            "-----END PRIVATE KEY-----\n"
            "After\n"
        )
        truncated = (
            "Header line\n"
            "-----BEGIN PRIVATE KEY-----\n"
            "MIIETRUNCATEDBODY11111111\n"
            "MIIETRUNCATEDBODY22222222\n\n"
            "Safe trailing paragraph.\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_workspace(tmp)
            for label, payload, leaked in (
                ("pkcs8", pkcs8, "MIIEPKCS8SYNTHETICBODY123456"),
                ("truncated", truncated, "MIIETRUNCATEDBODY11111111"),
            ):
                with self.subTest(label=label):
                    report = self.guardrails.check_text(payload, _valid_spec(), root)
                    self.assertFalse(report.ok)
                    self.assertEqual(report.violations[0].rule, "secret_private_key")
                    self.assertNotIn(leaked, report.violations[0].snippet)
                    self.assertIn("[MATCH:REDACTED]", report.violations[0].snippet)

                    scrubbed = scrub_secrets(payload)
                    self.assertNotIn(leaked, scrubbed)
                    self.assertIn("[REDACTED:PRIVATE_KEY]", scrubbed)
                    self.assertTrue(
                        self.guardrails.check_text(scrubbed, _valid_spec(), root).ok
                    )
            self.assertIn("Safe trailing paragraph.", scrub_secrets(truncated))

    def test_base64_bearer_trailing_dash_api_key_and_quoted_env_idempotency(self) -> None:
        b64_bearer = "Bearer " + "AbCdEf012345+6789/xyz~=="
        dash_key = "sk-proj-" + "SyntheticDashKey1234-"
        quoted_env = 'API_KEY="VerySecret12345", then retry.'
        multiword_env = "SERVICE_SECRET='my multi word synthetic secret', ok."
        period_env = "TOKEN=UnquotedSecret12345. Next sentence."
        combined = f"{b64_bearer}\n{dash_key}\n{quoted_env}\n{multiword_env}\n{period_env}\n"

        with tempfile.TemporaryDirectory() as tmp:
            root = _make_workspace(tmp)
            first_report = self.guardrails.check_text(combined, _valid_spec(), root)
            self.assertFalse(first_report.ok)
            for secret in (
                "AbCdEf012345+6789/xyz~==",
                dash_key,
                "VerySecret12345",
                "my multi word synthetic secret",
                "UnquotedSecret12345",
            ):
                for v in first_report.violations:
                    self.assertNotIn(secret, v.snippet)

            once = scrub_secrets(combined)
            twice = scrub_secrets(once)
            self.assertEqual(once, twice)
            self.assertIn('API_KEY="[REDACTED]", then retry.', once)
            self.assertIn("SERVICE_SECRET='[REDACTED]', ok.", once)
            self.assertIn("TOKEN=[REDACTED]. Next sentence.", once)
            self.assertNotIn("AbCdEf012345+6789/xyz~==", once)
            self.assertNotIn("SyntheticDashKey1234-", once)

            clean_after = self.guardrails.check_text(once, _valid_spec(), root)
            self.assertTrue(clean_after.ok, clean_after.violations)

            # Quoted spoofed placeholder still fails.
            spoof_quoted = 'API_KEY="[REDACTED]RealSecret999", retry.'
            self.assertFalse(
                self.guardrails.check_text(spoof_quoted, _valid_spec(), root).ok
            )

    def test_malformed_regex_and_duplicate_toml_do_not_leak_raw_identifiers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_workspace(tmp)
            bad_regex_file = root / "agents" / "release-triage" / "guardrails.local.toml"
            bad_regex_file.write_text(
                'forbidden_patterns = ["(?P<SYNTH_LEAK!>abc)"]\n', encoding="utf-8"
            )
            spec = _valid_spec(
                local_guardrails_file="agents/release-triage/guardrails.local.toml"
            )
            re_report = self.guardrails.check_text("Clean text.", spec, root)
            self.assertFalse(re_report.ok)
            self.assertEqual(re_report.violations[0].rule, "guardrails_config")
            self.assertNotIn("SYNTH_LEAK", re_report.violations[0].message)
            self.assertIn("index 1", re_report.violations[0].message)

            # Duplicate TOML table with sensitive identifier must not echo identifier.
            bad_regex_file.write_text(
                "[SYNTH_TABLE_SECRET]\na = 1\n[SYNTH_TABLE_SECRET]\nb = 2\n",
                encoding="utf-8",
            )
            dup_report = self.guardrails.check_text("Clean text.", spec, root)
            self.assertFalse(dup_report.ok)
            self.assertNotIn("SYNTH_TABLE_SECRET", dup_report.violations[0].message)
            self.assertIn("line", dup_report.violations[0].message)

            # Unknown key in guardrails TOML fails closed without echoing key name.
            bad_regex_file.write_text(
                'SYNTH_UNKNOWN_KEY = ["x"]\n', encoding="utf-8"
            )
            unk_report = self.guardrails.check_text("Clean text.", spec, root)
            self.assertFalse(unk_report.ok)
            self.assertNotIn("SYNTH_UNKNOWN_KEY", unk_report.violations[0].message)


if __name__ == "__main__":
    unittest.main()
