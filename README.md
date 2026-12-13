# `agent-memory` v0.1

Zero-dependency (Python 3.12+ standard library only), Git-backed **Data & Knowledge Plane** for Harness Mesh.

## Highlights

- **Pure Data Plane:** No reminders, no `due` queues, no notifiers, no background schedulers, and zero LLM calls.
- **Canonical Markdown + YAML Frontmatter Vault:** Obsidian-friendly UTF-8 LF Markdown files with deterministic YAML frontmatter, atomic temp-file writes (`O_EXCL` + `fsync` + `os.link` / `os.replace`), per-vault `flock`, and `lstat`/`O_NOFOLLOW` symlink rejection.
- **Idempotent Secret-Scrub Gate:** Scrubs PEM keys, API keys, GitHub/AWS/Slack/Bearer tokens, and env assignments before SHA-256 hashing, disk persistence, FTS5 indexing, or embedding.
- **Disposable SQLite FTS5 + Optional Loopback RRF Index:** Works 100% offline with BM25; optionally blends OpenAI-compatible loopback embeddings (`127.0.0.1`, `::1`, `localhost`, no proxies, no 3xx redirects) using Reciprocal Rank Fusion (`k=60`) and degrades cleanly offline.
- **Default-Deny Scope ACLs:** Explicit `--read-scope` and `--write-scope` flags (`memory://*`, `memory://<prefix>/*`, or exact URI). On the local CLI, scope flags and `--author` are advisory/caller-supplied; on `agent-memory mcp`, both `AccessScope` and `--actor` are runner-pinned at process startup.

## Canonical Document Format (`schema_version: 1`)

```yaml
---
schema_version: 1
uri: memory://notes/spec-123
kind: note
title: "Retry backoff design"
tags:
  - architecture
  - http
author: cell:workstation/dev-planner
created_at: 2026-12-13T20:00:00Z
updated_at: 2026-12-13T20:00:00Z
trace_id: trc_01jxyz000001
envelope_id: env_01jxyz9a2b3c
source_uris:
  - memory://sessions/2026-12-13-kickoff
---

Markdown body...
```

## Quickstart

```bash
# Write a document (returns Claim-Check URI#sha256=HEX)
./bin/agent-memory put \
  --write-scope "memory://notes/*" \
  --uri memory://notes/spec-123 \
  --kind note \
  --title "Retry backoff design" \
  --author human:operator \
  --tag architecture --tag http \
  --body "Use exponential backoff with jitter." \
  --json

# Search (offline BM25, or hybrid RRF with --embed-url + --embed-model)
./bin/agent-memory search --read-scope "memory://notes/*" "exponential backoff" --json

# Read & verify Claim-Check digest
./bin/agent-memory get --read-scope "memory://notes/*" memory://notes/spec-123 --json
./bin/agent-memory verify --read-scope "memory://notes/*" memory://notes/spec-123 --sha256 <64-hex> --json

# Rebuild disposable SQLite index from Markdown vault
./bin/agent-memory reindex --read-scope "memory://*" --write-scope "memory://*" --json

# Runner-pinned stdio MCP server
./bin/agent-memory mcp \
  --actor cell:workstation/dev-planner \
  --read-scope "memory://notes/*" \
  --write-scope "memory://notes/*"
```

## Verification

```bash
python3 scripts/check_invariants.py
```
