# QueryMind architecture notes

Design notes for contributors. For setup and usage see the [README](../README.md).

## Request flow

1. `POST /query` runs the **intent classifier** (`classifier.py`). With a `tenant_id`, the server adds a *vocabulary* (table and column names, business-definition names) to the classifier's system prompt so it can ask about terms that do not exist in the database.
2. For a `query` route the UI calls `POST /tenants/{id}/answer/stream` once per (sub-)question. The server then:
   1. builds schema context (`tenant_workspace.build_context`): Chroma search filtered by `tenant_id`, foreign-key expansion, matching business definitions, date coverage, approved examples; questions about every table get the whole schema (up to 60 tables);
   2. generates SQL (`sql_generation.py`) and validates it: AST guardrail, referenced tables must be in the retrieved schema, `EXPLAIN QUERY PLAN`;
   3. executes it (`execution.py`) on a read-only connection; on a validation or execution error the exact message is sent back to the generator, at most 3 times;
   4. presents the result (`presentation.py`): LLM summary, deterministic chart, "how it was computed" outline derived from the SQL AST, caveat notes;
   5. stores a trace (stage timings, attempts, models) in the catalog database.

## Storage

Everything lives under `QUERYMIND_DATA_DIRECTORY` (default `.querymind/`):

| Item | Where |
| --- | --- |
| Uploaded databases | `databases/<tenant_id>/<uuid>.sqlite` (one file per workspace) |
| Catalog, rules, approved queries, chats, traces, profiles | `tenant_catalog.sqlite3` (see `product_store.py`) |
| Schema vector index | Chroma, collection `querymind_tenant_schema_v1`, filtered by `tenant_id` metadata |

A **tenant is a database workspace**, not a row-level filter. Replacing a database keeps the tenant ID, overwrites the file and invalidates the index; the UI re-indexes immediately.

## Guardrail (`guardrail.py`)

A statement is accepted only if it parses to exactly one `SELECT` (or set operation) with no write/DDL/admin node, no comments and no CTEs. `LIMIT` is clamped to 1000 unless the query is an ungrouped aggregate. `PRAGMA` statements are rejected, but read-only table-valued pragma functions inside a `SELECT` (and `sqlite_master`) are allowed so structure questions work.

## Charts (`presentation.build_chart`)

Chosen from the result shape, never by the LLM: one row → KPI; two numeric columns and no category → scatter; dates → line; share-of-total questions with few categories → pie; otherwise (grouped) bars. Identifier columns are not plotted as measures, but are used as labels when nothing else can name the categories. An explicit request ("as a pie chart") wins when the data allows it.

## Models

Three roles (classifier, SQL, summary) each read their own `OPENROUTER_*_MODEL`. All calls go through `openrouter.post_with_retry` (retries 429/502/503/504 with backoff). Prompts live next to their code (`SYSTEM_PROMPT` in `classifier.py` and `sql_generation.py`, `SUMMARY_SYSTEM_PROMPT` in `presentation.py`). Reasoning models spend completion tokens on thinking, so `max_tokens` is deliberately generous.

## Adding a database connector

1. Add a `ConnectorSpec` in `db_adapters.py` (key, sqlglot dialect, connection kind, required settings).
2. Implement a read-only executor with the same `execute(path_or_dsn, sql) -> ExecutionResult` contract as `SQLiteExecutor` and return it from `build_executor`.
3. Provide a schema reader returning `TableMetadata` and `ForeignKeyMapping` (see `SQLiteSchemaSource`) and make the validator's `EXPLAIN` step dialect-aware.

The classifier, retrieval, guardrail (via the dialect), repair loop, charts and UI are database-independent.

## Testing strategy

- `tests/` is offline: fake models/indexes, temporary SQLite files, a Node syntax check of the UI script.
- `tests/live/` calls the real models and is opt-in (`QUERYMIND_LIVE=1`). It holds regression sets for classifier routing (including held-out phrasings, follow-ups, vocabulary mismatches) and SQL accuracy against gold queries, plus fault-injected repair tests. Re-run it after any prompt or model change.
