# QueryMind

Ask questions about a database in plain English. QueryMind routes the question, writes **read-only** SQL, runs it in a sandbox, repairs it when it fails, and answers with a short summary, a chart and the SQL it used.

![QueryMind answering a question with a chart, the SQL and a trace](docs/images/answer.png)

> **Demo build.** There is no user authentication: a tenant ID only selects which database to query. Production deployments should sit behind the client's own authentication and authorisation. See [Security notes](#security-notes).

## Contents

- [How it works](#how-it-works)
- [Features](#features)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [Using the demo UI](#using-the-demo-ui)
- [API reference](#api-reference)
- [Project layout](#project-layout)
- [Testing](#testing)
- [Security notes](#security-notes)
- [Design decisions and limits](#design-decisions-and-limits)

## How it works

```
 question ──► 1. Gateway / intent classifier ──► chat | refusal | clarification | query (+ sub-questions)
                       │ query
                       ▼
              2. Schema retrieval  (Chroma + MiniLM, filtered by tenant_id, FK expansion)
                       ▼
              3. SQL generation    (LLM, JSON mode, few-shot + business definitions + data coverage)
                       ▼
              4. AST guardrail     (sqlglot: SELECT-only, no comments/CTEs, LIMIT 1000)
                       ▼
              5. Execution engine  (read-only SQLite, timeout, up to 3 auto-repair retries)
                       ▼
              6. Presentation      (LLM summary + deterministic chart + "how it was computed")
```

1. **Gateway.** A classifier routes every message: small talk, a refusal for write requests, one clarifying question for undefined terms ("best customers"), or a data query. Compound questions are split into up to three sub-questions answered in parallel. When a workspace is connected, the classifier also sees the database's table and column names, so a term that does not exist (for example "rent" in a music store) is clarified instead of silently mapped to something else.
2. **Schema retrieval.** The schema is indexed per workspace. Each question retrieves relevant tables, expands through foreign keys, and attaches matching business definitions and the date range of the data. Questions about "every table" get the whole schema.
3. **SQL generation.** One `SELECT` is drafted from the schema context, approved queries and built-in examples. The previous question and SQL are passed along so follow-ups can refine them.
4. **Guardrail.** The SQL is parsed into an AST with [sqlglot](https://github.com/tobymao/sqlglot). Anything that is not a single read-only query is rejected, and `LIMIT 1000` is enforced.
5. **Execution.** The query runs on a read-only connection with a timeout. If validation or execution fails, the exact error is fed back to the generator for a fix, at most three times.
6. **Presentation.** A summariser writes the answer from the returned rows. The chart type is chosen deterministically from the result shape and the question, so plotted numbers always equal the database rows.

## Features

| Area | What you get |
| --- | --- |
| Safety | AST guardrail, read-only connections (`mode=ro`, `PRAGMA query_only`), query timeout, row cap, refusal route for write requests |
| Accuracy | Auto-repair loop (max 3), business definitions with exact SQL, approved queries as examples, date-coverage hints, join fan-out guidance, vocabulary check for terms that do not exist |
| Answers | Summary, KPI/bar/grouped-bar/line/pie/scatter chart (honours "as a pie chart"), plain-English "how this was computed", row-cap and tie notes, CSV export, per-question trace |
| Chat | Follow-up refinement, parallel sub-questions, staged progress (streamed), saved chats per database, shareable `?c=<id>` links |
| Workspaces | Upload a database, get a tenant ID, replace or delete it, database overview with suggested questions and warnings |
| Connectors | Pluggable registry: SQLite runs today; PostgreSQL, MySQL, SQL Server and Snowflake are registered with their dialect and required settings |

## Quick start

Requires Python 3.11 to 3.14 and an [OpenRouter](https://openrouter.ai) API key.

```bash
git clone <your-repo-url> querymind && cd querymind
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"

cp .env.example .env              # then put your OPENROUTER_API_KEY in .env
uvicorn querymind_gateway.main:app --reload --env-file .env
```

Open <http://127.0.0.1:8000>, click **Manage workspace**, upload a SQLite file (`sakila_master.db` and `chinook.db` are included as public sample databases), and ask a question. Interactive API docs are at <http://127.0.0.1:8000/docs>.

The first indexing run downloads a small local embedding model (MiniLM) for Chroma. TLS verification uses the operating-system trust store; on managed networks make sure your organisation's root certificate is installed there. Verification is never disabled.

## Configuration

All settings are environment variables (see [`.env.example`](.env.example)).

| Variable | Default | Purpose |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | required | Key used for all model calls |
| `OPENROUTER_MODEL` | `deepseek/deepseek-v4.1-flash-1017` | Intent classifier |
| `OPENROUTER_SQL_MODEL` | `deepseek/deepseek-v4.1-flash-1017` | SQL generation and repair |
| `OPENROUTER_SUMMARY_MODEL` | `deepseek/deepseek-v4.1-flash-1017` | Result summaries |
| `QUERYMIND_DATA_DIRECTORY` | `.querymind` | Uploaded databases, catalog, chats, traces |
| `CHROMA_PERSIST_DIRECTORY` | `<data dir>/chroma` | Schema vector index |
| `QUERYMIND_DB_CONNECTOR` | `sqlite` | Active connector (see `GET /connectors`) |
| `SQL_EXAMPLES_PATH` | built-in examples | JSON array of `{name, question, sql}` few-shot examples |
| `BUSINESS_RULES_PATH` | none | Optional shared JSON array of business definitions |

The default model was chosen by benchmark: 12/12 on a SQL set that includes join fan-out cases (where `upstage/solar-mini-4-5` scored 11/12) at about $0.02 / $0.20 per million input/output tokens. Any OpenRouter model that supports JSON output works; reasoning models need the generous `max_tokens` already configured. Pricing and availability change, so check the [model catalog](https://openrouter.ai/models).

## Using the demo UI

- **Upload.** *Manage workspace → Upload database*. Choose **Create a new tenant ID** or **Replace the database of an existing tenant ID** (so dormant copies do not pile up). The tenant ID is filled in for you; changing it starts a new chat.
- **Overview.** After indexing you see table and row counts, the date range of the data, warnings (empty tables, no foreign keys) and starter questions generated from your schema.
- **Ask.** Type a question or click a suggestion. Each answer shows the summary, a chart, how it was computed, the SQL, the data (with CSV export) and a trace of stage timings and repair attempts.
- **Teach it.** *Business definitions* store exact SQL for terms such as "active customer" (import/export as JSON). Use **Save as approved query** on a correct answer to make it an example for similar questions.
- **Chats.** Conversations are saved per database. *Copy link* shares `/?c=<conversation id>`.

## API reference

Full schemas are in the interactive docs at `/docs`. Summary:

| Method and path | Purpose |
| --- | --- |
| `POST /query` | Classify a message. Body: `query`, `context` (up to 12 turns), optional `tenant_id` for the vocabulary check. Returns `chat`, `refusal`, `clarification` or `query` (with `sub_questions`) |
| `POST /databases/upload` | Upload a SQLite file (multipart `file`, optional `tenant_id` to replace). Returns the tenant ID |
| `POST /tenants/{id}/schema/refresh` | Build or rebuild the schema index and database profile |
| `GET /tenants/{id}/profile` | Overview: tables, rows, date coverage, warnings, suggested questions |
| `POST /tenants/{id}/answer` | Full pipeline: generate, execute with repair, summarise, chart, trace |
| `POST /tenants/{id}/answer/stream` | Same, streamed as newline-delimited JSON progress events |
| `POST /tenants/{id}/sql/generate` | Draft and validate SQL without running it |
| `POST /tenants/{id}/sql/execute` | Generate and run SQL with auto-repair |
| `POST /tenants/{id}/schema/context` | Inspect the retrieved schema context |
| `GET /tenants`, `DELETE /tenants/{id}` | List and delete workspaces (removes file, index, chats, rules, traces) |
| `/tenants/{id}/rules` (+ `/import`, `/export`) | Business definitions |
| `/tenants/{id}/approved-queries` | Approved question/SQL examples |
| `/tenants/{id}/conversations`, `/conversations/{id}` | Saved chats |
| `GET /traces/{id}` | Per-answer trace |
| `GET /connectors`, `GET /health` | Connector registry, liveness |

Example:

```bash
# 1. upload and index
TENANT=$(curl -s -F file=@sakila_master.db http://127.0.0.1:8000/databases/upload | python -c "import sys,json;print(json.load(sys.stdin)['tenant_id'])")
curl -s -X POST http://127.0.0.1:8000/tenants/$TENANT/schema/refresh

# 2. ask
curl -s http://127.0.0.1:8000/tenants/$TENANT/answer \
  -H 'Content-Type: application/json' \
  -d '{"query":"Show total payment amount per month as a line chart"}'
```

The answer contains `answer`, `sql`, `chart` (a Recharts-shaped payload: `type`, `xKey`, `series`, `data`), `result`, `method`, `notes` and `trace`.

Failures return HTTP 422 with a `code` (`no_matching_tables` or `query_failed`), a friendly `message`, suggested questions and, for failed queries, every attempt with its error.

## Project layout

```
querymind_gateway/
  main.py              FastAPI app and all endpoints
  classifier.py        Intent router (chat / refusal / clarification / query)
  schemas.py           Request/response models for the gateway
  schema_context.py    Schema discovery, business rules, retrieval models
  tenant_workspace.py  Workspaces: upload catalog, Chroma index, context building
  profile.py           Database overview, date coverage, suggested questions
  sql_generation.py    SQL prompt, generator, validator, repair prompt
  guardrail.py         sqlglot AST guardrail
  execution.py         Read-only executor and the repair loop
  presentation.py      Summariser, chart builder, "how computed" outline
  product_store.py     Per-tenant rules, approved queries, chats, traces
  db_adapters.py       Connector registry
  openrouter.py        HTTP helper with retry/backoff
  chroma_embedding.py  Local MiniLM embedding function
  static/index.html    Single-file demo UI
  data/                Built-in few-shot examples
tests/                 Offline unit/API tests
tests/live/            Opt-in regression tests against the real models
docs/ARCHITECTURE.md   Design notes
```

## Testing

```bash
pytest                                   # offline: fast, free, no network
QUERYMIND_LIVE=1 pytest tests/live -v    # real models: classifier routing + SQL accuracy
```

The offline suite uses temporary SQLite databases, fake vector indexes and fake models; it never calls OpenRouter. The live suite (needs `OPENROUTER_API_KEY` and the sample databases) checks routing, ambiguity handling, vocabulary mismatches, SQL results against gold queries, structure questions and the repair loop via fault injection. Run it after changing any prompt or model.

## Security notes

- Generated SQL is **never trusted**: it must parse to a single `SELECT`, pass the guardrail, reference only retrieved tables, pass `EXPLAIN`, and run on a read-only connection with a timeout.
- Uploads are limited to 100 MiB and checked for the SQLite header and schema. They are stored under the data directory, outside the source tree.
- The summary step sends up to 50 result rows, and SQL generation sends schema metadata, to the configured model provider. Use a provider and data policy that suit your data, or disable the summary for sensitive datasets.
- Tenant IDs are identifiers, not credentials. Anyone who has an ID can query and delete that workspace. Add real authentication and server-side authorisation before exposing this beyond a demo.
- Keep `.env` out of version control (it is in `.gitignore`). Rotate any key that has been printed or committed.

## Design decisions and limits

- A **tenant is a per-database workspace**, not a row-level filter: the tenant ID scopes the stored file and the Chroma index (`tenant_id` metadata filter); generated SQL does not add a `tenant_id` predicate.
- **No CTEs or comments** in generated SQL and a hard `LIMIT 1000` (ungrouped aggregates excepted) keep the guardrail simple and auditable.
- **Charts are deterministic**, never produced by the LLM, so they cannot misreport the data.
- The classifier is an LLM and therefore **non-deterministic**; the live tests exist to catch drift.
- Only **SQLite** has an executor. Other connectors are registered but need a read-only executor implementation in `db_adapters.py`.
- Relative dates ("this year") resolve against today's date; historical sample data may return no rows, and the answer explains the data's actual date range.
- Starter questions come from schema heuristics, not an LLM, and can be awkward on unusual schemas.

## Contact
### Ayush Sinha
- Email: ayush.sinha786@gmail.com
- Linkedin: https://www.linkedin.com/in/ayush-sinha-207717105/
  
