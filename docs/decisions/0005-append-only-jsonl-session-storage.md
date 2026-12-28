# 0005. Append-only JSONL session storage with atomic workspace index

- **Status:** Accepted
- **Date:** 2026-12-28 (retroactive)

## Context

`the-harness` needs crash-safe, zero-dependency local persistence keyed by canonical workspace path so conversations survive terminal exits and future compaction/resume features never lose raw history. Rewriting a single JSON file on every turn risks corruption on crash and scales poorly; SQLite adds schema migrations and opaque binary files that are harder to inspect or debug.

## Possible Approaches

- **Full-file JSON rewrite on each event** — Simplest serialization, but risks corruption on crash and scales poorly as transcripts grow (rejected).
- **SQLite database** — Built-in indexing and transactions, but adds schema migrations and opaque binary files that are harder to inspect or debug (rejected).
- **Append-only JSONL transcripts with atomic `index.json`** — Zero-dependency, human-readable, crash-resilient appends with rebuildable summaries and preserved pre-compaction history (chosen).

## Decision

Store each session as an append-only JSONL transcript under `~/.local/share/the-harness/sessions/<sha256(canonical_workspace_root)>/<session_id>.jsonl`, paired with an atomically written `index.json` summary per workspace (`src/the_harness/session/storage.py`).

Split responsibilities across focused modules:
- `session/transcript.py` — JSONL append and replay (tolerating/handling partial state cleanly).
- `session/delta.py` — incremental delta computation, usage records, and compaction view replacement records.
- `session/index.py` — `SessionSummary` derivation, recency sorting, and atomic index read/write (rebuildable from transcripts).

## Consequences

- Transcripts are human-readable, crash-resilient on append, and avoid database migration overhead.
- `record_compaction()` appends a compaction view replacement while preserving the complete uncompacted raw transcript (`load_raw_messages()`).
- If `index.json` is missing or stale, `SessionStore` rebuilds it from the workspace JSONL files.

## References

- `src/the_harness/session/storage.py`
- `src/the_harness/session/delta.py`
- `src/the_harness/session/index.py`
- `src/the_harness/session/transcript.py`
