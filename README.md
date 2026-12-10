# `agent-harness`

A reusable, zero-dependency (Python 3.12+ standard library only) personal agent harness built with Ports & Adapters (Hexagonal) architecture.

## Responsibilities

- **Declarative manifests (`agents/<id>/agent.toml`):** Validate agent metadata, playbook/skill/context paths relative to the workspace root, sandbox policies, approval gates, optional status snapshot commands, and guardrail files.
- **Deterministic bootstrap compilation:** Assemble a repeatable Markdown bootstrap prompt combining hard approval gates, playbook instructions, mounted skills, canonical context file status, due reminders, recalled session handoffs, live workspace status snapshots, and an optional initial task note.
- **Durable session bindings (`sessions.json`):** Atomically track active, superseded, and archived sessions (`temp file + os.replace`), enforcing at most one `active` session per agent unless `--force` supersedes prior sessions.
- **Swappable runtime adapters:**
  - `antigravity`: Connect HTTP+JSON client for `product.v1.ConversationService` (`CreateConversation`, `GetConversation`, `UpdateConversation`) with CSRF token scrubbing.
  - `prompt`: Offline stdout runtime adapter suitable for any LLM CLI.
- **Secret & forbidden-term guardrails:** Detect common credential patterns and TOML-configured case-insensitive forbidden terms/regexes without echoing raw sensitive matches (`[MATCH:REDACTED]`), plus advisory sentence counting that ignores URLs, decimal numbers, and common abbreviations.
- **Memory & sandbox seams:** Subprocess adapters for `ai-memory` (`due`, `recall`, `remember --kind session`, `remind`) and `agent-sandbox` policy readiness checks.
- **Fail-closed two-level kill switch (`pause` / `resume`):** Global (`<var-dir>/KILL_SWITCH`) and per-agent (`<var-dir>/paused/<agent-id>.json`) emergency stop checked before `spawn`, `tick`, `claim`, and external-action CLIs.
- **Deterministic 0-token loop (`tick`) + append-only audit log (`audit.jsonl`):** Anti-silent-failure contract (`exit_code` or `nonempty_json`; invalid JSON / non-zero exit / timeout triggers `ERROR` alert), secret scrubbing before persistence, and idempotent `ai-memory` notifications (`on_signal = "notify"`) or `agent-bus` task dispatch (`on_signal = "dispatch"` with `dispatch_to`, `dispatch_kind`, `dispatch_ttl_hops`, `dispatch_max_cost_usd`) only on `SIGNAL` or `ERROR` (zero spam on `NOOP`).
- **v0.3 Harness Mesh peer cell integration (`[bus]`):** Register and participate as a peer cell (`cell_id`, `role`, `driver`) over [`agent-bus`](https://github.com/llaurenti/agent-bus) via `claim`, `turn-check`, `emit`, and `fail-claim`.
- **Fenced workspace isolation (`[resources]`):** Acquire Kleppmann monotonic `fencing_epoch` `WRITE` leases across `isolation = "none" | "in_place" | "git_worktree"` modes (`locks`, `lease_ttl_seconds`, `worktree_root`) with heartbeat lease renewal during `turn-check`.
- **Rolling 24-hour USD budget circuit breaker (`[budget]`):** Enforce `max_daily_usd` and `max_turn_usd` spend caps from the append-only audit log and automatically trigger `on_exceed = "pause_agent"` before runaway loops accumulate cost.

## Layout

```text
agent-harness/
├── pyproject.toml
├── README.md
├── bin/agent-harness
├── src/agent_harness/
│   ├── __init__.py
│   ├── __main__.py
│   ├── domain.py
│   ├── ports.py
│   ├── services.py
│   ├── cli.py
│   └── adapters/
│       ├── audit_jsonl.py
│       ├── bus_cli.py
│       ├── command_runner.py
│       ├── guardrails_regex.py
│       ├── kill_switch_file.py
│       ├── memory_cli.py
│       ├── registry_toml.py
│       ├── runtime_antigravity.py
│       ├── runtime_prompt.py
│       ├── sandbox_cli.py
│       └── session_json.py
└── tests/
    ├── fakes.py
    ├── test_adapters_and_cli.py
    ├── test_bus_mesh_v03.py
    ├── test_domain_and_guardrails.py
    ├── test_kill_switch_and_tick.py
    ├── test_sanitization.py
    └── test_services.py
```

## Example Manifest (`agents/release-triage/agent.toml`)

All relative paths resolve against `--workspace-root` (default: `AGENT_HARNESS_ROOT` or the repository root).

```toml
[agent]
id = "release-triage"
name = "Release Triage Agent"
role = "Summarize release blockers, draft changelog updates, and track sign-offs"
model_tier = "pro"
pin_conversation = true
tags = ["agent-harness", "release-triage"]

[instructions]
playbook = "agents/release-triage/PLAYBOOK.md"
skills = ["skills/release-notes/SKILL.md"]
context_files = ["docs/architecture.md"]
status_command = ["bin/release-status", "--summary"]
status_timeout_seconds = 10

[memory]
namespace = "release-triage"
tags = ["release-triage"]
recall_query = "release-triage checkpoint"
recall_limit = 3

[sandbox]
policy = "host_exception" # "none" | "host_exception" | "docker_sandbox"
project_dir = "services/api"
justification = "Requires read-only local repository inspection utility."

[safety]
approval_gates = [
  "publish_release: Never publish a tag or release announcement without explicit human confirmation.",
]
# guardrails_file = "agents/release-triage/guardrails.toml"
local_guardrails_file = "agents/release-triage/guardrails.local.toml"
max_draft_sentences = 4

[loop]
detector_command = ["bin/release-status", "--pending-json"]
detector_mode = "nonempty_json" # "exit_code" | "nonempty_json"
on_signal = "dispatch"          # "notify" | "dispatch"
dispatch_to = "role:release.executor"
dispatch_kind = "task"
dispatch_ttl_hops = 4
dispatch_max_cost_usd = 0.50

[bus]
cell_id = "cell:workstation/release-triage"
role = "release.executor"
driver = "agent-harness"

[resources]
isolation = "git_worktree"      # "none" | "in_place" | "git_worktree"
locks = ["tree:demo-repo"]
lease_ttl_seconds = 900
worktree_root = ".worktrees"

[budget]
max_daily_usd = 5.00
max_turn_usd = 0.75
on_exceed = "pause_agent"
```

### Guardrails TOML Schema

```toml
forbidden_terms = ["EXAMPLE_INTERNAL_CODENAME"]
forbidden_patterns = ["\\bPROJ-[0-9]{4}\\b"]
# max_sentences = 4
```

## CLI Usage

Global options (before subcommand; `--json` is also accepted on subcommands):

- `--workspace-root PATH`
- `--agents-dir PATH` (default: `<workspace-root>/agents`)
- `--sessions-file PATH` (default: `<agents-dir>/var/sessions.json`)
- `--memory-bin PATH` (default: `AGENT_HARNESS_MEMORY_BIN`, `<workspace-root>/modules/ai-memory/bin/ai-memory`, sibling `../ai-memory/bin/ai-memory`, or `ai-memory` on `PATH`)
- `--memory-dir PATH` (passed through to `ai-memory --memory-dir`)
- `--memory-db PATH` (passed through to `ai-memory --db-path`)
- `--bus-bin PATH` (default: `AGENT_HARNESS_BUS_BIN`, `<workspace-root>/modules/agent-bus/bin/agent-bus`, sibling `../agent-bus/bin/agent-bus`, or `agent-bus` on `PATH`)
- `--json`

Subcommands:

```bash
bin/agent-harness list
bin/agent-harness bootstrap release-triage --task "Review open blockers"
bin/agent-harness spawn release-triage --runtime prompt
bin/agent-harness spawn release-triage --runtime antigravity --force --no-pin
bin/agent-harness status [release-triage]
bin/agent-harness archive release-triage <session-id>
bin/agent-harness checkpoint release-triage --summary "Triaged 4 items" --next "Verify fix"
bin/agent-harness guard release-triage --file draft.txt
bin/agent-harness tick release-triage --json
bin/agent-harness pause [release-triage] --reason "Investigating regression"
bin/agent-harness resume [release-triage]
bin/agent-harness audit [release-triage] --limit 20
bin/agent-harness claim release-triage [--spawn] [--runtime prompt|antigravity]
bin/agent-harness turn-check release-triage
bin/agent-harness emit release-triage --to role:human.approver --kind approval_req --summary "Ready"
bin/agent-harness fail-claim release-triage --reason "Aborted"
```

Exit codes:

- `0`: Success (`guard` returns `0` when clean or warnings-only).
- `2`: Domain error, invalid arguments, or `guard` violation with `severity == "error"`.

### Antigravity Runtime Environment Variables

- `ANTIGRAVITY_LS_ADDRESS` (`host:port`)
- `ANTIGRAVITY_CSRF_TOKEN` (sent via `x-antigravity-csrf-token`; never logged, echoed in errors, or persisted)
- `ANTIGRAVITY_PROJECT_ID` (optional; forwarded as `projectId` on `CreateConversation`)

## Running Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## Ecosystem

- [`agent-bus`](https://github.com/llaurenti/agent-bus) — Zero-dependency decentralized message bus, service discovery, fenced `READ | WRITE | SLOT` resource leases, Causal Audit DAG, and stdio MCP server.
- [`slm-eval-lab`](https://github.com/llaurenti/slm-eval-lab) — Calibrated 230-case evaluation harness and local SLM cascade benchmarks.

## License

Licensed under the GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`). See [LICENSE](LICENSE).
