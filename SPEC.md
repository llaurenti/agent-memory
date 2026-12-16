# `agent-memory` v0.2 — Empirically-Gated Dreaming & Evaluation Specification

- **Date:** 2026-12-14
- **Status:** Agreed Specification (Stage 2C — Queued after Stage 2B; bootstrap cache-prefix fix pulled forward to Stage 2B Slice 4)
- **Target Pillars & Scripts:** `agent-memory/` (v0.2), `agent-harness/` (bootstrap stability + injection logging), `agents/` (`memory-curator`, `memory-verifier`), umbrella `scripts/memory_health.py` & `scripts/memory_benchmark.py`
- **Parent Governance & Specs:** [CONSTITUTION.md](../CONSTITUTION.md), [HANDOFF.md](../HANDOFF.md), [docs/README.md](README.md), [03-agent-memory-v0.1-spec.md](03-agent-memory-v0.1-spec.md), [04-agent-harness-v0.4-spec.md](04-agent-harness-v0.4-spec.md), [backlog.md](backlog.md) (`2.B`), [03-agent-memory-dreaming-plan.md](03-agent-memory-dreaming-plan.md) (superseded seed)

> **Epistemic labels (Constitution Art. I §1):** Existing codebase behavior cites repo-relative paths and line numbers *(verified)*. Planned v0.2 contracts derived from existing invariants are marked *(inferred)*. Empirical performance targets subject to Layer 3 measurement are marked *(assumed)*.

---

## 1. Purpose & Scope

Close backlog item **2.B** by turning offline memory consolidation ("dreaming") and progressive disclosure (`INDEX.md`) from a faith-based feature into an **empirically gated optimization** backed by three deterministic/falsifiable layers — **zero LLM-as-judge vibes** (Constitution Art. II §3):

1. **Layer 1 — 0-Token Anti-Pollution & Cache Gates:** Deterministic checks inside `agent-memory`, `agent-harness`, and `memory-verifier` that block duplicate bloat, stale `code_refs`, low-score distractor injection, and silent prompt-cache busting *before* dreamed notes merge or enter prompts.
2. **Layer 2 — 0-LLM Golden Retrieval Benchmark:** Deterministic IR regression suite (`agent-memory/tests/test_retrieval_benchmark.py`) running inside `python3 scripts/check_invariants.py --strict-sync` with **0 skips**, testing Recall@3 byte efficiency, zero v1+v2 contradiction returns, and zero false-positive injections on unrelated queries.
3. **Layer 3 — Hybrid Usage Telemetry & Two-Stage Counterfactual Replay:** Standalone + mesh usage telemetry (`var/usage.jsonl` + `audit.jsonl` + `var/bus.sqlite` joined by 0-token `scripts/memory_health.py`) plus a two-stage multi-trial counterfactual benchmark (`scripts/memory_benchmark.py`) scored purely by `dev-verifier` verdicts and `agent-bus trace --json` (`attempt_count`, `tokens_in`, `tokens_out`, `tokens_thinking`, `tokens_cache_read`, `duration_ms`).

### Bounded-Context Seam

| Component | Layer | Responsibility | Hard Invariant |
|---|---|---|---|
| **`agent-memory` v0.2** | Data & Knowledge Plane (stdlib-only) | Markdown + YAML frontmatter (`pinned`, `status`, `supersedes`, `superseded_by`, `code_refs`), pre-RRF relevance floors, `status = active` filtering, capped per-namespace `INDEX.md`, append-only `var/usage.jsonl` projected into disposable `index.sqlite` on `reindex`, `stats`, Layer 2 IR suite. | **Zero LLM calls** on write, read, search, or `reindex`; `index.sqlite` remains 100% disposable. |
| **`agent-harness`** | Cell Lifecycle & Prompt Assembly | Cache-stable `compile_bootstrap()` prefix (volatile fields at tail), `AuditEvent.injected_memory_uris` logging on `spawn`/`claim`, optional `memory` recall forwarding `min_bm25`/`min_cosine`. | Zero prompt-cache prefix mutation across clock ticks (`MD-I4`). |
| **`memory-curator`** | Ordinary `RoleSpec` Cell (`agent-harness`) | Offline dreaming consolidation in an isolated `git_worktree` of the **vault repo** (separate from code repos): consolidates closed bus traces & artifacts, writes `code_refs`, supersedes outdated notes, flags conflicts with `pinned`/`human` notes under `conflicts/`. | Zero direct merge rights; never edits `pinned: true`, `author: human:*`, or `INDEX.md`. |
| **`memory-verifier`** | 0-Token Verifier Cell | Independently validates `memory-curator` worktree diffs against all Layer 1 anti-pollution gates before `role:human.approver` review (Constitution Art. II §3). | Fail-closed on protected edits, deleted active notes, broken `code_refs`, `duplicate_unmerged` (`>= 0.80`), secret leaks, batch cap breach, or `INDEX.md` diffs. |
| **`scripts/memory_health.py` & `scripts/memory_benchmark.py`** | Umbrella Evaluation & Telemetry Tools | `memory_health.py` (0 tokens) joins `agent-memory stats --json` + `audit.jsonl` + `bus.sqlite` for dead-weight & bounce correlation; `memory_benchmark.py` runs the opt-in two-stage multi-trial counterfactual gate. | Automated `tick` dreaming stays **disabled** until `memory_benchmark.py` passes the promotion gate. |

### Explicit Non-Goals & v0.3 Deferrals (Constitution Art. V)
- **Relative-date regex lint** (*"yesterday"*, *"last session"*) — deferred to `agent-memory-v0.3` until real dreamed batches show temporal ambiguity cannot be solved cleanly by `memory-curator` prompt rules alone (avoids brittle regex false positives on legitimate prose).
- **External-context taint gating (`tainted: bool`)** — deferred to `agent-memory-v0.3` until sandboxed cells actually gain untrusted web-search or external MCP tools (avoiding premature bus/harness schema plumbing while Stage 1.5/2B dev cells have zero external network access).
- **Automated `tick` dreaming before passing Layer 3:** Automated periodic dreaming remains off until Stage A + Stage B of `scripts/memory_benchmark.py` pass empirically.

---

## 2. Locked Invariants

### MD-I1. Pure 0-LLM Data Plane & Disposable `index.sqlite`
- `agent-memory` performs **zero LLM calls** on `put`, `get`, `search`, `list`, `verify`, `stats`, or `reindex` *(verified v0.1 baseline: `agent-memory/src/agent_memory/services.py:259-452`)*.
- `index.sqlite` remains **100% disposable**: deleting `index.sqlite` and running `agent-memory reindex` rebuilds all document metadata, FTS5 tables, optional vectors, per-namespace `INDEX.md`, and `usage_stats` projections deterministically from the Markdown vault plus `var/usage.jsonl`.

### MD-I2. Provenance, Immutability & `code_refs` Contract
- **No silent overwrites of human authority:** `memory-curator` MUST NEVER edit, supersede, or delete any document with `pinned: true` or `author: human:*`. Contradictions are written as separate proposal notes under `conflicts/<slug>.md` citing both the protected URI and contradicting `trace_id` / `source_uris`.
- **Immutable supersede over deletion:** Active notes are never deleted by `memory-curator`. Replacing outdated cell-authored knowledge creates a new note with `supersedes: [memory://...]` and updates the superseded note's frontmatter to `status: superseded` and `superseded_by: memory://<replacement>`.
- **Mandatory provenance:** Every note created or modified by `memory-curator` MUST carry non-empty `trace_id` and `source_uris` referencing valid `memory://` Claim-Check URIs or closed bus trace IDs.
- **Structured `code_refs`:** Notes referencing repository files, modules, or CLI binaries declare a flat list `code_refs: ["agent-harness/src/agent_harness/services.py", ...]` using repo-relative paths.

### MD-I3. Capped `INDEX.md` & Pre-RRF Relevance Score Floor
- **Per-namespace `INDEX.md` (`reindex`):** `agent-memory reindex` deterministically regenerates `<namespace>/INDEX.md` (sorted lexicographically by slug, including **only** `status: active` notes), preserving per-namespace `read_scopes` ACL boundaries.
  - **Hard cap:** Each `<namespace>/INDEX.md` is capped at **`<= 150` lines AND `<= 8,192` bytes** (whichever hits first). When more active notes exist, `INDEX.md` emits a deterministic tail overflow notice (`<!-- OVERFLOW: N more active notes; use agent-memory search -->`) rather than silently truncating without signal.
  - **Anti-merge-conflict invariant:** `memory-curator` MUST NOT hand-edit or commit `INDEX.md` diffs in its worktree; `INDEX.md` is regenerated post-merge by `agent-memory reindex`.
- **Superseded filtering with intact Claim-Checks:**
  - `INDEX.md` and default `search` / `list` return `status: active` notes only (`--include-superseded` opts in for audits).
  - Direct `get memory://<uri>` resolves **both** `active` and `superseded` notes so historical bus envelopes and SHA-256 Claim-Checks never break.
- **Pre-RRF relevance score floor (fixes rank-only RRF trap):**
  - Currently `agent-memory` fuses BM25 + vectors via `rrf_fuse()` (`k=60`), where even a weak rank-1 hit receives `1/61 ≈ 0.0164` *(verified: `agent-memory/src/agent_memory/domain/rrf.py:38-73`)*.
  - `SearchIndexPort.search_bm25` already returns positive `-bm25(...)` magnitudes (`sqlite_index.py:291`), and `search_vectors` returns raw cosine dot scores *(verified: `sqlite_index.py:291, 298-308`)*.
  - `agent-memory search` MUST filter candidates by `min_bm25` (default configurable; `> 0.0` when enabled) and `min_cosine` **before** calling `rrf_fuse()`. When zero candidates pass the floor (and zero pass on fallback), `search` returns `hits = []` rather than injecting low-score distractors.

### MD-I4. Byte-Exact Prompt-Cache Prefix Stability (`agent-harness` — Pulled Forward to Stage 2B Slice 4)
- Currently `compile_bootstrap()` emits `- **Compiled at:** {compiled_at}` on line 4 of the generated prompt *(verified: `agent-harness/src/agent_harness/services.py:324`)*, mutating the prefix on every turn and busting downstream prompt caches (`tokens_cache_read`).
- `compile_bootstrap()` MUST place all static sections first in deterministic order:
  1. Static role header (`# Agent Bootstrap: <name> (<id>)`, `Role`, `Model tier`, `Sandbox policy`, `Sandbox project dir`, `Sandbox justification`, `Tags`)
  2. `## Hard Approval Gates`
  3. `## Playbook`
  4. `## Mounted Skills`
  5. `## Canonical Context Files`
  6. `## Latest Session Handoffs (agent-memory)` (bounded/deterministic)
- Volatile per-turn metadata (`## Live Workspace Status Snapshot`, `Compiled at`, `Active Task`, lease/worktree bindings) MUST appear **only at the tail** of the compiled prompt.
- **Verification:** Calling `compile_bootstrap()` twice with identical specs/vault and two different `ClockPort` timestamps MUST produce byte-for-byte identical prefixes up to the volatile tail boundary (`MD-4`).

### MD-I5. Calibrated 0-Token `memory-verifier` Anti-Pollution Gates
`memory-verifier` fails closed on a `memory-curator` vault worktree diff if ANY of the following hold:
1. Any file with `pinned: true` or `author: human:*` in base `HEAD` was modified, superseded, or deleted.
2. Any `status: active` note was deleted instead of transitioned to `status: superseded` with a valid `superseded_by` target.
3. Any added/modified note lacks valid v0.2 flat YAML frontmatter or omits non-empty `trace_id` or `source_uris`.
4. Changed note count exceeds `max_notes_per_batch` (default `5`), or any `INDEX.md` file was touched in the worktree diff.
5. `agent-memory` secret scan (`SanitizerPort.has_secrets`) reports `> 0` findings on any changed file.
6. **Repo ground-truth liveness (`code_refs`):** Any entry in `code_refs` on a newly added or modified note does not exist in the target code repo `HEAD` (fail-closed `broken_code_ref`). Unquoted backticked `src/`/`scripts/`/`docs/`/`agents/` paths in body prose outside `code_refs` (and outside fenced code blocks) emit **advisory warnings** in the `approval_req` summary rather than failing closed; existing active notes whose `code_refs` vanished in `HEAD` are surfaced as **staleness candidates** for future superseding.
7. **Corpus-independent duplicate gate:** For each newly added note (whose existing near-matches are NOT listed in `supersedes:`), query FTS5 for the top-5 active candidates in the same scope and compute corpus-independent normalized token TF-cosine (`cosine_dot` over L2-normalized term-frequency vectors using `agent_memory.domain.rrf`):
   - **Fail closed (`duplicate_unmerged`)** when TF-cosine `>= 0.80`.
   - **Advisory warning** surfaced in `approval_req` summary when TF-cosine is in `0.65..0.79` for human review.
8. `agent-memory reindex --check` fails, or `.curator/watermark.json` failed to advance monotonically when new inputs were processed.

### MD-I6. Hybrid Standalone + Mesh Usage Telemetry (`var/usage.jsonl` + `scripts/memory_health.py`)
- **Inside `agent-memory` (works standalone without harness/bus):**
  - Append lightweight JSONL events (`ts`, `op`: `"get" | "inject" | "cite"`, `uri`, `actor`, `trace_id`) to `<vault_parent>/var/usage.jsonl` (gitignored; never inside the Git-tracked Markdown vault, never mutating Markdown files on read).
  - `agent-memory get` records an `"op": "get"` event automatically (unless `--no-track`).
  - Additive CLI/MCP helpers `agent-memory record-inject` and `agent-memory record-cite` record injections and citations for standalone or harness callers.
  - `agent-memory reindex` projects `var/usage.jsonl` into a `usage_stats(uri, inject_count, fetch_count, cite_count, last_used_at)` table inside disposable `index.sqlite`; `agent-memory stats --json` exposes per-URI counts cleanly.
- **Across the Mesh (`agent-harness` + `scripts/memory_health.py`):**
  - `AuditEvent` gains `injected_memory_uris: tuple[str, ...] = ()` (persisted in `audit.jsonl` on `spawn`/`claim`), and `agent-harness` records those URIs via `MemoryPort.record_inject` when wired.
  - 0-token `scripts/memory_health.py` joins `agent-memory stats --json` + `agents/var/audit.jsonl` + `var/bus.sqlite` on demand to flag:
    - **Dead-weight notes:** `inject_count >= 10` and `fetch_count + cite_count == 0` → recommend demotion from `INDEX.md` or `status: superseded`.
    - **Bounce-correlated notes:** URIs injected significantly more often on `dev-verifier` `FAILED` / `attempt_count > 1` traces than baseline → flag for human audit as suspected stale/harmful context.

### MD-I7. Layer 2 — 0-LLM Golden Retrieval Benchmark (`check_invariants.py`)
- Lives in `agent-memory/tests/test_retrieval_benchmark.py` and runs on every `python3 scripts/check_invariants.py --strict-sync` with **0 LLM calls, 0 network, and 0 skips**.
- Uses a frozen fixture vault modeled on real Harness Mesh sharp edges (`agy --sandbox` out-of-worktree `read_file`, `human decide` → `dev-verifier` queue collision, line-ratchet preservation, `test_sanitization.py` secret handling, Podman `--internal` proxy IP) plus un-consolidated raw handoffs:
  1. **Positive recall & byte efficiency:** Target notes rank in top-3 (`Recall@3 == 1.0`) with strictly fewer injected bytes than equivalent raw artifacts.
  2. **Zero-contradiction supersede:** Seed Fact v1 (`T1`, `status: superseded`) + Fact v2 (`T2`, `status: active`, `supersedes: [v1]`); default `search` returns **only v2** (never both side-by-side), while direct `get` resolves v1 with intact SHA-256.
  3. **Negative / distractor precision:** Unrelated queries return **0 hits** above the pre-RRF relevance floor (`min_bm25` / `min_cosine`).

### MD-I8. Layer 3 — Mandatory Two-Stage Multi-Trial Counterfactual Gate (`scripts/memory_benchmark.py`)
- Opt-in evaluation harness (never inside `check_invariants.py`) executing frozen historical tasks from our repositories on identical fresh worktrees using `mesh_runner.py` + `dev_verifier.py` + `agent-bus trace --json`:
  - **Stage A (variance-measured fast fail):** `5` surgical tasks (`3` past-bounce tasks + `2` regime-change tasks where an old convention was replaced, e.g., `docker_sandbox` → rootless Podman) × **2 arms (`Arm 0: Cold`, `Arm 2: Dreamed`) × 2–3 trials** (`20–30` runs total).
  - **Stage B (only if Stage A passes):** Run **`Arm 1: Raw`** (un-consolidated session handoffs/artifacts) on the same `5` tasks × `2–3` trials to verify dreaming outperforms raw retention.
  - **Mandatory promotion bar (before enabling automated `tick` dreaming):** Over multi-trial means, `Arm 2 (Dreamed)` MUST:
    - achieve **0 regressions** on the regime-change tasks, AND
    - either beat `Arm 0` (and `>= Arm 1` in Stage B) on first-attempt `dev-verifier` pass rate, OR at equal pass rate reduce net `total_tokens_in + total_tokens_out` OR `total_duration_ms` by **`>= 10%`**.
  - **Constitution Art. V Kill Criterion:** If `Arm 2` fails Stage A or Stage B, automated `tick` dreaming remains **disabled**; operators must shrink startup injection budgets, raise `min_bm25`/`min_cosine`, or prune/supersede offending notes before re-running.

---

## 3. Public Interfaces

### 3.1 Extended YAML Frontmatter (`agent-memory` v0.2)

Strictly within the flat-scalar/list YAML subset of [03-agent-memory-v0.1-spec.md](03-agent-memory-v0.1-spec.md#L50-L88) (`status`, `pinned`, `supersedes`, `superseded_by`, and `code_refs` are flat keys):

```yaml
---
schema_version: 1
uri: memory://notes/sandbox-worktree-read-rule
kind: note
title: "Sandbox executors must read SPEC.md inside cwd worktree"
tags:
  - sandbox
  - worktree
author: cell:workstation/memory-curator
created_at: 2026-12-14T18:00:00Z
updated_at: 2026-12-14T18:00:00Z
trace_id: trc_ba255149e449
envelope_id: env_0c61691023b8
source_uris:
  - memory://artifacts/env_0c61691023b8
pinned: false
status: active
supersedes: []
code_refs:
  - agents/dev-executor-sandbox/PLAYBOOK.md
  - scripts/mesh_runner.py
---
```

*(When `status: superseded`, add flat `superseded_by: memory://notes/<replacement>`; omit when `active`.)*

### 3.2 `agent-memory` v0.2 CLI & Port Extensions (`agent-memory/`)

All changes are additive and backward-compatible with v0.1 (`line_ratchet = {}`, `allowed_skips = {}`, every `src/` module `<= 500` lines):
- `agent-memory search ... [--min-bm25 FLOAT] [--min-cosine FLOAT] [--include-superseded]`
- `agent-memory list ... [--include-superseded]`
- `agent-memory get ... [--no-track]`
- `agent-memory reindex [--check] [--index-cap-lines 150] [--index-cap-bytes 8192]` (`--check` validates frontmatter, `code_refs` syntax, and indexability without mutating disk; normal `reindex` writes `<ns>/INDEX.md` + projects `var/usage.jsonl`)
- `agent-memory record-inject --actor <actor> [--trace <trace_id>] --uri <memory://...> [--uri ...] [--json]`
- `agent-memory record-cite --actor <actor> [--trace <trace_id>] --uri <memory://...> [--uri ...] [--json]`
- `agent-memory stats [--read-scope ...] [--limit N] [--json]`
- Matching additive MCP tools (`memory_stats`) and optional parameters (`min_bm25`, `min_cosine`, `include_superseded`) on `memory_search` / `memory_list`.

### 3.3 `agent-harness` Extensions (`agent-harness/`)

- **Stage 2B Slice 4 (pulled forward):** Reorder `compile_bootstrap()` (`services.py`) so `- **Compiled at:**` and `## Live Workspace Status Snapshot` appear at the tail after all static + memory sections.
- **Stage 2C:**
  - `AuditEvent`: add `injected_memory_uris: tuple[str, ...] = ()` (`domain.py` + `adapters/audit_jsonl.py`).
  - `MemoryPort` / `AgentMemoryCliAdapter`: forward optional `min_bm25` / `min_cosine` on `search()` and best-effort `record_inject()` on `spawn`/`claim`.
  - Respect all existing `[tool.invariants.line_ratchet]` caps in `agent-harness/pyproject.toml`.

### 3.4 Umbrella Scripts & Dev Cells

- `agents/memory-curator/{agent.toml,PLAYBOOK.md}` (`workspace_strategy = "git_worktree"` over vault repo, `WRITE` lease, `emits_allowed = ["role:mesh.memory.verifier", "role:human.approver"]`).
- `agents/memory-verifier/{agent.toml,PLAYBOOK.md}` (`0-token` deterministic verifier script `scripts/memory_verifier.py`).
- `scripts/memory_health.py [--bus-db var/bus.sqlite] [--audit-file agents/var/audit.jsonl] [--memory-bin ...] [--min-injects 10] [--json]`
- `scripts/memory_benchmark.py --manifest <frozen-tasks.json> --stage A|B [--trials 2] [--json]`

---

## 4. Steelmanning Key Design Trade-Offs (Constitution Art. I §4)

1. **Lean Layer 1 now + defer relative-date lint & taint plumbing to v0.3 vs. shipping all 6 gates immediately:**
   - *Competing option:* Ship regex relative-date linting and `tainted: bool` bus/harness fields in v0.2.
   - *Why lean v0.2 wins:* Our current cells have zero untrusted web/external MCP access, so adding `tainted` schema plumbing across `agent-bus` and `agent-harness` today is speculative bloat, and naive temporal regexes risk false-positive verifier bounces. We keep the structural zero-false-positive gates now and add taint gating when external web/MCP tools are attached *(Constitution Art. V)*.
2. **Hybrid `var/usage.jsonl` in `agent-memory` + `memory_health.py` join vs. purely external `audit.jsonl`+`bus.sqlite`:**
   - *Competing option:* Store zero usage files in `agent-memory` and rely only on `audit.jsonl` + `bus.sqlite`.
   - *Why hybrid wins:* Purely external logs miss direct `memory_get` fetches (especially for standalone `agent-memory mcp` users) and cannot prove a note was actually read. Keeping an append-only, gitignored `var/usage.jsonl` projected into disposable `index.sqlite` on `reindex` preserves Git vault cleanliness and index disposability while closing both standalone fetch tracking and mesh-wide bounce correlation.
3. **Calibrated TF-cosine (`>= 0.80` fail / `0.65..0.79` warn) + `code_refs` fail-closed / body-path warn vs. strict `0.65` & raw body-path hard fail:**
   - *Competing option:* Fail closed at TF-cosine `>= 0.65` and fail closed on every backticked path in body text.
   - *Why calibrated thresholds win:* Domain vocabulary overlap between distinct notes in the same pillar easily reaches `0.65`, and historical/retirement notes legitimately mention deleted paths (*"retired `modules/`"*). Hard-failing on `code_refs` and `>= 0.80` duplicates while surfacing `0.65..0.79` and unreferenced body paths as `approval_req` warnings catches pollution without causing retry loops.
4. **Two-stage multi-trial counterfactual benchmark (`Stage A` 2-arm × 2–3 trials → `Stage B` 3-arm) vs. single-trial 12-task 3-arm:**
   - *Competing option:* Run 10–12 tasks across all 3 arms once (`30–36` turns).
   - *Why two-stage multi-trial wins:* Single-trial LLM runs swing `±25%` on thinking tokens and duration, making a `10%` bar noisy, and running `Arm 1 Raw` upfront wastes ~33% of quota if `Dreamed` doesn't even beat `Cold`. Testing `5` surgical tasks × `2` arms × `2–3` trials first measures variance cleanly and fails fast.
5. **Pre-RRF relevance floor (`min_bm25` / `min_cosine`) vs. post-RRF score cutoff:**
   - *Competing option:* Filter final `rrf_fuse()` scores after fusion.
   - *Why pre-RRF wins:* Rank-only RRF (`1/(60+rank)`) gives unrelated rank-1 noise the exact same score (`0.0164`) as a great rank-1 hit. Filtering raw BM25 and raw cosine before RRF prevents garbage from ever entering fusion.
6. **Pulling the 5-line `compile_bootstrap()` cache fix into Stage 2B Slice 4 vs. waiting for Stage 2C:**
   - *Competing option:* Keep `compile_bootstrap()` untouched until Stage 2C.
   - *Why pulling forward wins:* Every live mesh turn already reads `1.2M–2.2M` `tokens_cache_read`; leaving `- **Compiled at:**` on line 4 busts prefix caching on every single Stage 2B/2C turn for zero benefit.

---

## 5. Claim-to-Test Verification Matrix

Claims `MD-1..MD-12` run with **0 LLM calls, 0 network, and 0 skips** inside `python3 scripts/check_invariants.py --strict-sync`. `B1` is the opt-in Layer 3 counterfactual promotion gate.

| ID | Invariant / Claim | Verification Assertion | Target Module |
|---|---|---|---|
| MD-1 | **Status lifecycle & Claim-Check preservation (MD-I2, MD-I3)** | Default `search` and `list` exclude `status: superseded` notes (`--include-superseded` includes them); direct `get` resolves both `active` and `superseded` URIs with verified SHA-256. | `agent-memory/tests/test_dreaming_v02.py` |
| MD-2 | **Capped deterministic `INDEX.md` & ACLs (MD-I3)** | `reindex` generates `<ns>/INDEX.md` sorted by slug with `status: active` notes only, capped at `<= 150` lines / `<= 8,192` bytes with explicit overflow marker; `read_scopes` ACL blocks reading forbidden namespaces' `INDEX.md`. | `agent-memory/tests/test_dreaming_v02.py` |
| MD-3 | **Pre-RRF relevance floor (MD-I3)** | Unrelated queries whose raw BM25/cosine scores fall below `min_bm25` / `min_cosine` return `0` hits (rather than rank-1 RRF `1/61` distractors), both in BM25-only and hybrid mode. | `agent-memory/tests/test_dreaming_v02.py` |
| MD-4 | **Byte-exact bootstrap prefix stability (MD-I4, Stage 2B Slice 4)** | Calling `compile_bootstrap()` twice with two injected `ClockPort` timestamps yields byte-for-byte identical static prefixes up to the volatile tail marker. | `agent-harness/tests/test_services.py` |
| MD-5 | **Curator protection & provenance checks (MD-I2, MD-I5)** | `memory-verifier` fails closed on edits/deletions to `pinned: true` or `author: human:*`, deletions of active notes, missing `trace_id`/`source_uris`, `INDEX.md` edits in diff, `> max_notes_per_batch`, or secret-scrub hits; passes `conflicts/<slug>.md` leaving protected notes untouched. | `tests/test_memory_dreaming_verifier.py` |
| MD-6 | **`code_refs` liveness & body-path warnings (MD-I5)** | `memory-verifier` fails closed (`broken_code_ref`) when a dreamed note's `code_refs` entry is absent in `HEAD`, emits advisory warnings (not failures) for unreferenced backticked paths in prose, and reports existing active notes whose `code_refs` vanished as staleness candidates. | `tests/test_memory_dreaming_verifier.py` |
| MD-7 | **Calibrated TF-cosine duplicate gate (MD-I5)** | `memory-verifier` fails closed (`duplicate_unmerged`) when a new non-superseding note scores TF-cosine `>= 0.80` against an existing active note, emits an advisory warning at `0.65..0.79`, and allows explicit `supersedes: [uri]`. | `tests/test_memory_dreaming_verifier.py` |
| MD-8 | **Monotonic watermark & 0-diff idempotency (MD-I5)** | Re-running `memory-verifier` checks confirms `.curator/watermark.json` advances monotonically and unchanged inputs yield a 0-diff no-op. | `tests/test_memory_dreaming_verifier.py` |
| MD-9 | **Disposable `var/usage.jsonl` projection & `stats` (MD-I1, MD-I6)** | `get`, `record-inject`, and `record-cite` append to `var/usage.jsonl` without touching Markdown or Git status; deleting `index.sqlite` and running `reindex` reconstructs `stats --json` counts identically. | `agent-memory/tests/test_dreaming_v02.py` |
| MD-10 | **0-token `memory_health.py` dead-weight & bounce join (MD-I6)** | Over synthetic `usage.jsonl` + `audit.jsonl` + `bus.sqlite`, `scripts/memory_health.py --json` flags URIs with `inject_count >= 10` & `fetch_count + cite_count == 0` as dead-weight candidates and flags URIs disproportionately present on `FAILED` traces. | `tests/test_memory_health_and_benchmark.py` |
| MD-11 | **Layer 2 0-LLM golden retrieval benchmark (MD-I7)** | `agent-memory/tests/test_retrieval_benchmark.py` achieves `Recall@3 == 1.0` on frozen Harness Mesh sharp-edge queries with fewer bytes than raw artifacts, `0` v1+v2 contradiction returns, and `0` false positives on unrelated distractors. | `agent-memory/tests/test_retrieval_benchmark.py` |
| MD-12 | **Governance gate clean (Constitution Art. II & III)** | `python3 scripts/check_invariants.py --strict-sync` passes with 0 errors, 0 warnings, **0 skips**, `agent-memory` `line_ratchet = {}`, and zero ratchet increases in `agent-harness`. | `scripts/check_invariants.py` |
| B1 | **Layer 3 two-stage counterfactual gate (MD-I8, opt-in)** | `scripts/memory_benchmark.py` runs Stage A (5 tasks × Cold/Dreamed × 2–3 trials) and Stage B (adding Raw) scored by `dev-verifier` + `agent-bus trace --json`; automated `tick` dreaming unlocks only on passing the `>= 10%` or pass-rate bar with `0` regime-change regressions. | `scripts/memory_benchmark.py` (manual gate) |

---

## 6. Implementation Slices & Tracked Limitations

### Implementation Slices
- **Stage 2B Slice 4 (pulled forward):** `compile_bootstrap()` cache-stable static prefix (`MD-I4` / `MD-4`) bundled with `agent-harness` `SandboxPort` wiring.
- **Stage 2C-1 (`agent-memory` v0.2):** `status`/`supersedes`/`code_refs` indexing, capped `INDEX.md`, pre-RRF relevance floor, `var/usage.jsonl` + `stats` + `reindex --check`, and Layer 2 golden suite (`MD-1..3`, `MD-9`, `MD-11`).
- **Stage 2C-2 (Dreaming cells + `agent-harness` telemetry):** `AuditEvent.injected_memory_uris` + `record_inject`, `agents/memory-curator` + `agents/memory-verifier` + `scripts/memory_verifier.py` (`MD-5..8`).
- **Stage 2C-3 (Empirical evaluation & promotion decision):** `scripts/memory_health.py` (`MD-10`) + `scripts/memory_benchmark.py` (`B1` Stage A & Stage B replay) deciding whether automated `tick` dreaming earns promotion or hits the Art. V kill criterion.

### Tracked Limitations (Constitution Art. VI §3)
- **Deferred relative-date lint & taint gating:** Deferred to `agent-memory-v0.3`; safe while dev cells lack external untrusted web/MCP tools, mandatory to revisit before attaching web-browsing or external MCP servers to cells feeding `memory-curator`.
- **Single-model variance in Layer 3 replays:** Mitigated by `2–3` multi-trial averaging in Stage A/B and explicit kill criteria when gains are within noise.
