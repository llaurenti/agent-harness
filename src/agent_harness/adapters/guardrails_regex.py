"""Regex-based secret scanner, TOML forbidden-term checker, and sentence counter."""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

from agent_harness.domain import (
    AgentSpec,
    GuardrailReport,
    GuardrailViolation,
    SpecValidationError,
    resolve_workspace_path,
)

_MATCH_MASK = "[MATCH:REDACTED]"
_ALREADY_REDACTED_RE = re.compile(r"\A\[(?:MATCH:)?REDACTED(?::[A-Z0-9_]+)?\]\Z")
_TOML_LOC_RE = re.compile(r"\(at line (\d+), column (\d+)\)")
_ALLOWED_GUARDRAILS_KEYS: frozenset[str] = frozenset(
    {"forbidden_terms", "forbidden_patterns", "max_sentences"}
)


@dataclass(frozen=True)
class _SecretRule:
    rule_id: str
    pattern: re.Pattern[str]
    scrub_replacement: str
    is_env_assignment: bool = False


_SECRET_RULES: tuple[_SecretRule, ...] = (
    # Complete or truncated/unclosed PEM private keys (including PKCS#8 "BEGIN PRIVATE KEY")
    _SecretRule(
        rule_id="secret_private_key",
        pattern=re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"
            r"(?:.*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
            r"|(?:[^\r\n]*\r?\n(?!\s*(?:\r?\n|$)))*[^\r\n]*)",
            re.DOTALL,
        ),
        scrub_replacement="[REDACTED:PRIVATE_KEY]",
    ),
    # OpenRouter / OpenAI / Anthropic style keys (including keys ending in '-')
    _SecretRule(
        rule_id="secret_api_key",
        pattern=re.compile(
            r"(?<![A-Za-z0-9_\-])sk-(?:or-v1-|ant-|proj-)?[A-Za-z0-9_\-]{16,}(?![A-Za-z0-9_\-])"
        ),
        scrub_replacement="[REDACTED:API_KEY]",
    ),
    # GitHub tokens
    _SecretRule(
        rule_id="secret_github_token",
        pattern=re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
        scrub_replacement="[REDACTED:GITHUB_TOKEN]",
    ),
    _SecretRule(
        rule_id="secret_github_pat",
        pattern=re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
        scrub_replacement="[REDACTED:GITHUB_TOKEN]",
    ),
    # AWS access keys
    _SecretRule(
        rule_id="secret_aws_key",
        pattern=re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
        scrub_replacement="[REDACTED:AWS_KEY]",
    ),
    # Slack tokens (including tokens ending in '-')
    _SecretRule(
        rule_id="secret_slack_token",
        pattern=re.compile(
            r"(?<![A-Za-z0-9_\-])xox[baprs]-[A-Za-z0-9\-]{10,}(?![A-Za-z0-9_\-])"
        ),
        scrub_replacement="[REDACTED:SLACK_TOKEN]",
    ),
    # Bearer tokens (RFC 6750 b64token charset)
    _SecretRule(
        rule_id="secret_bearer_token",
        pattern=re.compile(
            r"(?i)\bBearer\s+[A-Za-z0-9._\-~+/=]{16,}(?![A-Za-z0-9._\-~+/=])"
        ),
        scrub_replacement="Bearer [REDACTED:TOKEN]",
    ),
    # Env-style secret assignments: double-quoted, single-quoted, or unquoted
    _SecretRule(
        rule_id="secret_env_assignment",
        pattern=re.compile(
            r'(?i)\b([A-Z0-9_]*(?:API_KEY|SECRET|TOKEN|PASSWORD|PASSWD))\s*([=:])\s*'
            r'(?:"([^"\r\n]{8,})"|\'([^\'\r\n]{8,})\'|([^\s"\',;)]{8,}))'
        ),
        scrub_replacement="[REDACTED]",
        is_env_assignment=True,
    ),
)

_URL_RE = re.compile(r"(?i)\b(?:https?://|www\.)[^\s<>()]+")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_DECIMAL_RE = re.compile(r"\b\d+(?:\.\d+)+\b")
_MULTI_DOT_ABBR_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_])"
    r"(?:e\.g\.|i\.e\.|u\.s\.a\.|u\.s\.|u\.k\.|b\.sc\.|m\.sc\.|ph\.d\.|a\.m\.|p\.m\.|b\.a\.|m\.a\.|m\.b\.a\.)"
    r"(?![A-Za-z0-9])"
)
_SINGLE_DOT_ABBR_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_])"
    r"(?:dr|mr|mrs|ms|prof|sr|jr|st|vs|etc|approx|fig|no|inc|ltd|corp|co|est|dept|"
    r"jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\."
    r"(?![A-Za-z0-9])"
)
_SENTENCE_SPLIT_RE = re.compile(r"""[.!?]+["')\]]*(?=\s|$)""")
_HAS_ALNUM_RE = re.compile(r"[A-Za-z0-9]")


def _extract_env_value_span(match: re.Match[str]) -> tuple[int, int, str] | None:
    """Return (start, end, value) for the sensitive value inside an env assignment."""
    if match.group(3) is not None:
        return (match.start(3), match.end(3), match.group(3))
    if match.group(4) is not None:
        return (match.start(4), match.end(4), match.group(4))
    raw = match.group(5)
    if raw is None:
        return None
    stripped = raw.rstrip(".!?")
    while stripped.endswith("]") and stripped.count("]") > stripped.count("["):
        stripped = stripped[:-1].rstrip(".!?")
    while stripped.endswith("}") and stripped.count("}") > stripped.count("{"):
        stripped = stripped[:-1].rstrip(".!?")
    if len(stripped) < 8:
        return None
    return (match.start(5), match.start(5) + len(stripped), stripped)


def scrub_secrets(text: str) -> str:
    """Replace known secret families with redaction placeholders (idempotent)."""
    result = text
    for rule in _SECRET_RULES:
        if rule.is_env_assignment:

            def _replace_env(match: re.Match[str]) -> str:
                span = _extract_env_value_span(match)
                if span is None:
                    return match.group(0)
                v_start, v_end, val = span
                if _ALREADY_REDACTED_RE.fullmatch(val):
                    return match.group(0)
                rel_start = v_start - match.start()
                rel_end = v_end - match.start()
                raw_match = match.group(0)
                return f"{raw_match[:rel_start]}[REDACTED]{raw_match[rel_end:]}"

            result = rule.pattern.sub(_replace_env, result)
        else:
            result = rule.pattern.sub(rule.scrub_replacement, result)
    return result


def _replace_url(match: re.Match[str]) -> str:
    raw = match.group(0)
    stripped = raw.rstrip(".,;:!?)'\"")
    trailing = raw[len(stripped):]
    return f"URLTOKEN{trailing}"


def count_sentences(text: str) -> int:
    """Count sentences without mis-splitting URLs, decimals, or common abbreviations."""
    if not text or not text.strip():
        return 0
    cleaned = _URL_RE.sub(_replace_url, text.strip())
    cleaned = _EMAIL_RE.sub("EMAILTOKEN", cleaned)
    cleaned = _DECIMAL_RE.sub("NUMTOKEN", cleaned)
    cleaned = _MULTI_DOT_ABBR_RE.sub(lambda m: m.group(0).replace(".", ""), cleaned)
    cleaned = _SINGLE_DOT_ABBR_RE.sub(lambda m: m.group(0).replace(".", ""), cleaned)
    fragments = _SENTENCE_SPLIT_RE.split(cleaned)
    return sum(1 for frag in fragments if _HAS_ALNUM_RE.search(frag))


@dataclass(frozen=True)
class _RawFinding:
    rule: str
    message: str
    start: int
    end: int
    mask_start: int
    mask_end: int


@dataclass(frozen=True)
class _LoadedGuardrailRules:
    term_patterns: tuple[tuple[str, int, re.Pattern[str]], ...]
    regex_patterns: tuple[tuple[str, int, re.Pattern[str]], ...]
    max_sentences: int | None
    violations: tuple[GuardrailViolation, ...]


def _format_toml_error(filename: str, exc: tomllib.TOMLDecodeError) -> str:
    """Format a TOML parse error without echoing raw keys, table names, or values."""
    loc_match = _TOML_LOC_RE.search(str(exc))
    if loc_match:
        return (
            f"Malformed guardrails TOML in {filename} "
            f"(line {loc_match.group(1)}, column {loc_match.group(2)})."
        )
    return f"Malformed guardrails TOML in {filename}."


def _load_guardrails_toml(
    raw_path: str,
    *,
    workspace_root: Path,
    required: bool,
) -> _LoadedGuardrailRules:
    try:
        path = resolve_workspace_path(workspace_root, raw_path)
    except SpecValidationError as exc:
        return _LoadedGuardrailRules(
            term_patterns=(),
            regex_patterns=(),
            max_sentences=None,
            violations=(
                GuardrailViolation(
                    severity="error",
                    rule="guardrails_config",
                    message=str(exc),
                ),
            ),
        )

    if not path.exists():
        if required:
            return _LoadedGuardrailRules(
                term_patterns=(),
                regex_patterns=(),
                max_sentences=None,
                violations=(
                    GuardrailViolation(
                        severity="error",
                        rule="guardrails_config",
                        message=f"Required guardrails file not found: {raw_path}",
                    ),
                ),
            )
        return _LoadedGuardrailRules(
            term_patterns=(),
            regex_patterns=(),
            max_sentences=None,
            violations=(
                GuardrailViolation(
                    severity="warning",
                    rule="local_guardrails_missing",
                    message=(
                        f"Optional local guardrails file not found: {raw_path} "
                        f"(custom forbidden-term checks skipped)."
                    ),
                ),
            ),
        )

    try:
        with path.open("rb") as fh:
            data = tomllib.load(fh)
    except tomllib.TOMLDecodeError as exc:
        return _LoadedGuardrailRules(
            term_patterns=(),
            regex_patterns=(),
            max_sentences=None,
            violations=(
                GuardrailViolation(
                    severity="error",
                    rule="guardrails_config",
                    message=_format_toml_error(path.name, exc),
                ),
            ),
        )
    except (OSError, UnicodeDecodeError) as exc:
        return _LoadedGuardrailRules(
            term_patterns=(),
            regex_patterns=(),
            max_sentences=None,
            violations=(
                GuardrailViolation(
                    severity="error",
                    rule="guardrails_config",
                    message=f"Could not read guardrails file {path.name} ({type(exc).__name__}).",
                ),
            ),
        )

    violations: list[GuardrailViolation] = []
    term_patterns: list[tuple[str, int, re.Pattern[str]]] = []
    regex_patterns: list[tuple[str, int, re.Pattern[str]]] = []
    max_sentences: int | None = None

    unknown_keys = set(data.keys()) - _ALLOWED_GUARDRAILS_KEYS
    if unknown_keys:
        violations.append(
            GuardrailViolation(
                severity="error",
                rule="guardrails_config",
                message=(
                    f"Found {len(unknown_keys)} unknown key(s) in {path.name}; "
                    f"allowed keys: forbidden_patterns, forbidden_terms, max_sentences."
                ),
            )
        )

    raw_terms = data.get("forbidden_terms", [])
    if not isinstance(raw_terms, list) or not all(isinstance(t, str) for t in raw_terms):
        violations.append(
            GuardrailViolation(
                severity="error",
                rule="guardrails_config",
                message=f"Field 'forbidden_terms' in {path.name} must be a list of strings.",
            )
        )
    else:
        for idx, term in enumerate(raw_terms, start=1):
            stripped = term.strip()
            if not stripped:
                violations.append(
                    GuardrailViolation(
                        severity="error",
                        rule="guardrails_config",
                        message=f"Empty entry in 'forbidden_terms' (index {idx}) in {path.name}.",
                    )
                )
                continue
            compiled = re.compile(
                rf"(?<![A-Za-z0-9_]){re.escape(stripped)}(?![A-Za-z0-9_])",
                re.IGNORECASE,
            )
            term_patterns.append((path.name, idx, compiled))

    raw_patterns = data.get("forbidden_patterns", [])
    if not isinstance(raw_patterns, list) or not all(isinstance(p, str) for p in raw_patterns):
        violations.append(
            GuardrailViolation(
                severity="error",
                rule="guardrails_config",
                message=f"Field 'forbidden_patterns' in {path.name} must be a list of strings.",
            )
        )
    else:
        for idx, pattern_str in enumerate(raw_patterns, start=1):
            if not pattern_str.strip():
                violations.append(
                    GuardrailViolation(
                        severity="error",
                        rule="guardrails_config",
                        message=f"Empty entry in 'forbidden_patterns' (index {idx}) in {path.name}.",
                    )
                )
                continue
            try:
                compiled = re.compile(pattern_str, re.IGNORECASE)
            except re.error as exc:
                # Never include str(exc)/exc.msg since re.error echoes raw pattern fragments/group names.
                loc = f", col {exc.colno}" if exc.colno is not None else ""
                violations.append(
                    GuardrailViolation(
                        severity="error",
                        rule="guardrails_config",
                        message=(
                            f"Invalid regex in 'forbidden_patterns' "
                            f"(index {idx}{loc}) in {path.name}."
                        ),
                    )
                )
            else:
                regex_patterns.append((path.name, idx, compiled))

    if "max_sentences" in data:
        raw_max = data["max_sentences"]
        if isinstance(raw_max, bool) or not isinstance(raw_max, int) or raw_max < 1:
            violations.append(
                GuardrailViolation(
                    severity="error",
                    rule="guardrails_config",
                    message=f"Field 'max_sentences' in {path.name} must be an integer >= 1.",
                )
            )
        else:
            max_sentences = raw_max

    return _LoadedGuardrailRules(
        term_patterns=tuple(term_patterns),
        regex_patterns=tuple(regex_patterns),
        max_sentences=max_sentences,
        violations=tuple(violations),
    )


def _merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged: list[tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _build_redacted_snippet(
    text: str,
    mask_start: int,
    mask_end: int,
    sensitive_intervals: list[tuple[int, int]],
    *,
    context_chars: int = 36,
) -> str:
    line_start = text.rfind("\n", 0, mask_start) + 1
    line_end = text.find("\n", mask_end)
    if line_end == -1:
        line_end = len(text)

    win_start = max(line_start, mask_start - context_chars)
    win_end = min(line_end, mask_end + context_chars)

    # Expand window so it never cuts halfway through a neighboring sensitive span.
    for iv_start, iv_end in sensitive_intervals:
        if iv_start < win_start < iv_end:
            win_start = iv_start
        if iv_start < win_end < iv_end:
            win_end = iv_end

    parts: list[str] = []
    cursor = win_start
    for iv_start, iv_end in sensitive_intervals:
        if iv_end <= win_start:
            continue
        if iv_start >= win_end:
            break
        if iv_start > cursor:
            parts.append(text[cursor:iv_start])
        parts.append(_MATCH_MASK)
        cursor = max(cursor, iv_end)
    if cursor < win_end:
        parts.append(text[cursor:win_end])

    body = "".join(parts).replace("\r\n", " ").replace("\n", " ").strip()
    prefix = "..." if win_start > line_start else ""
    suffix = "..." if win_end < line_end else ""
    return f"{prefix}{body}{suffix}"


class RegexGuardrails:
    """Implements GuardrailPort with regex secret detection and TOML forbidden terms."""

    def scrub_secrets(self, text: str) -> str:
        return scrub_secrets(text)

    def check_text(
        self,
        text: str,
        spec: AgentSpec,
        workspace_root: Path,
    ) -> GuardrailReport:
        violations: list[GuardrailViolation] = []
        term_patterns: list[tuple[str, int, re.Pattern[str]]] = []
        regex_patterns: list[tuple[str, int, re.Pattern[str]]] = []
        max_sentences = spec.max_draft_sentences

        if spec.guardrails_file is not None:
            loaded = _load_guardrails_toml(
                spec.guardrails_file,
                workspace_root=workspace_root,
                required=True,
            )
            violations.extend(loaded.violations)
            term_patterns.extend(loaded.term_patterns)
            regex_patterns.extend(loaded.regex_patterns)
            if loaded.max_sentences is not None:
                max_sentences = loaded.max_sentences

        if spec.local_guardrails_file is not None:
            loaded_local = _load_guardrails_toml(
                spec.local_guardrails_file,
                workspace_root=workspace_root,
                required=False,
            )
            violations.extend(loaded_local.violations)
            term_patterns.extend(loaded_local.term_patterns)
            regex_patterns.extend(loaded_local.regex_patterns)
            if loaded_local.max_sentences is not None:
                max_sentences = loaded_local.max_sentences

        raw_findings: list[_RawFinding] = []

        for rule in _SECRET_RULES:
            for match in rule.pattern.finditer(text):
                if rule.is_env_assignment:
                    span = _extract_env_value_span(match)
                    if span is None:
                        continue
                    m_start, m_end, val = span
                    if _ALREADY_REDACTED_RE.fullmatch(val):
                        continue
                else:
                    m_start, m_end = match.start(), match.end()
                raw_findings.append(
                    _RawFinding(
                        rule=rule.rule_id,
                        message=f"Detected potential secret matching rule '{rule.rule_id}'.",
                        start=match.start(),
                        end=match.end(),
                        mask_start=m_start,
                        mask_end=m_end,
                    )
                )

        for source_name, idx, compiled in term_patterns:
            for match in compiled.finditer(text):
                raw_findings.append(
                    _RawFinding(
                        rule="forbidden_term",
                        message=(
                            f"Matched forbidden term rule #{idx} from {source_name}."
                        ),
                        start=match.start(),
                        end=match.end(),
                        mask_start=match.start(),
                        mask_end=match.end(),
                    )
                )

        for source_name, idx, compiled in regex_patterns:
            for match in compiled.finditer(text):
                if match.start() == match.end():
                    continue
                raw_findings.append(
                    _RawFinding(
                        rule="forbidden_pattern",
                        message=(
                            f"Matched forbidden regex pattern #{idx} from {source_name}."
                        ),
                        start=match.start(),
                        end=match.end(),
                        mask_start=match.start(),
                        mask_end=match.end(),
                    )
                )

        raw_findings.sort(key=lambda f: (f.start, f.end, f.rule))
        sensitive_intervals = _merge_intervals(
            [(f.mask_start, f.mask_end) for f in raw_findings]
        )

        for finding in raw_findings:
            line_no = text.count("\n", 0, finding.start) + 1
            snippet = _build_redacted_snippet(
                text,
                finding.mask_start,
                finding.mask_end,
                sensitive_intervals,
            )
            violations.append(
                GuardrailViolation(
                    severity="error",
                    rule=finding.rule,
                    message=finding.message,
                    line=line_no,
                    snippet=snippet,
                )
            )

        sentence_count = count_sentences(text)
        if max_sentences is not None and sentence_count > max_sentences:
            violations.append(
                GuardrailViolation(
                    severity="warning",
                    rule="max_draft_sentences",
                    message=(
                        f"Text contains {sentence_count} sentences, exceeding "
                        f"advisory limit of {max_sentences}."
                    ),
                )
            )

        ok = not any(v.severity == "error" for v in violations)
        return GuardrailReport(
            ok=ok,
            violations=tuple(violations),
            sentence_count=sentence_count,
        )
