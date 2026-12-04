"""FastAPI application: the HTTP surface of QueryMind.

A question flows through these stages (each lives in its own module):

    /query            classifier.py       route: chat | refusal | clarification | query
    /tenants/{id}/answer
        retrieve schema   tenant_workspace.py   (Chroma, filtered by tenant_id)
        generate SQL      sql_generation.py     (LLM, one read-only SELECT)
        guardrail         guardrail.py          (sqlglot AST: SELECT-only, LIMIT 1000)
        execute + repair  execution.py          (read-only connection, <= 3 repair retries)
        summarize + chart presentation.py       (LLM summary, deterministic chart)

The "tenant" is a per-database workspace created at upload time. Everything
here is a thin HTTP layer over those modules; shared error mapping and the
per-question trace are built in create_app().
"""

import asyncio
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from querymind_gateway.db_adapters import (
    ConnectorNotAvailable,
    active_connector,
    build_executor,
    list_connectors,
)
from querymind_gateway.guardrail import GuardrailViolation, SQLGuardrail
from querymind_gateway.product_store import ProductStore, StoreError, StoreNotFound

from querymind_gateway.execution import (
    ExecutionError,
    ExecuteResponse,
    ExecutionFailed,
    SQLiteExecutor,
    execute_with_repair,
)
from querymind_gateway.presentation import (
    AnswerResponse,
    OpenRouterSummarizer,
    Summarizer,
    present,
)
from querymind_gateway.classifier import (
    ClassifierConfigurationError,
    ClassifierError,
    IntentClassifier,
    OpenRouterClassifier,
)
from querymind_gateway.schemas import (
    ChatResponse,
    ClarificationResponse,
    GatewayResponse,
    QueryRequest,
    QueryResponse,
    RefusalResponse,
)
from querymind_gateway.schema_context import (
    BusinessRule,
    SchemaContextRequest,
    SchemaContextResponse,
    SchemaIndexNotReady,
)
from querymind_gateway.sql_generation import (
    OpenRouterSQLGenerator,
    NoRelevantSchemaError,
    SQLGenerationConfigurationError,
    SQLGenerationError,
    SQLGenerationRequest,
    SQLGenerationResponse,
    SQLGenerator,
)
from querymind_gateway.tenant_workspace import (
    TenantDatabaseRecord,
    TenantDatabaseUploadResponse,
    TenantSchemaContextService,
    TenantSchemaRefreshResponse,
    TenantWorkspaceConfigurationError,
    TenantWorkspaceDataError,
    TenantWorkspaceNotFound,
)


NO_MATCH_MESSAGE = (
    "I couldn't find any tables in this database that match your question, so "
    "there is nothing to query. Check that the data you're asking about exists "
    "in the uploaded database, or rephrase using terms from its tables."
)
QUERY_FAILED_MESSAGE = (
    "I couldn't build a working query for that question after several attempts. "
    "Try rephrasing it, or ask about different columns or tables."
)


class RulesImport(BaseModel):
    """Request body for bulk-importing business definitions (merge, or replace all)."""
    model_config = ConfigDict(extra="forbid")

    rules: list[BusinessRule] = Field(max_length=200)
    replace: bool = False


class ApprovedQuery(BaseModel):
    """A verified question/SQL pair saved as a few-shot example for a workspace."""
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=1000)
    sql: str = Field(min_length=1, max_length=8000)


class StoredMessage(BaseModel):
    """One chat message persisted to a saved conversation (payload is UI-defined JSON)."""
    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    payload: dict[str, Any]


def create_app(
    classifier: IntentClassifier | None = None,
    sql_generator: SQLGenerator | None = None,
    tenant_context_service: TenantSchemaContextService | None = None,
    summarizer: Summarizer | None = None,
) -> FastAPI:
    """Build the FastAPI app.

    All collaborators are injectable so tests can run offline with fakes; when
    omitted, real OpenRouter-backed implementations are created. The tenant
    service is created lazily so the app can start before storage is configured.
    """
    app = FastAPI(title="QueryMind Query Gateway", version="0.1.0")
    app.state.classifier = classifier or OpenRouterClassifier()
    app.state.tenant_context_service = tenant_context_service
    app.state.sql_generator = sql_generator or OpenRouterSQLGenerator()
    try:
        app.state.sql_executor = build_executor()
        app.state.connector_error = ""
    except ConnectorNotAvailable as exc:
        app.state.sql_executor = None
        app.state.connector_error = str(exc)
    app.state.summarizer = summarizer or OpenRouterSummarizer()

    def get_tenant_context_service() -> TenantSchemaContextService:
        """Lazily create the tenant workspace service (local catalog + Chroma index)."""
        if app.state.tenant_context_service is None:
            app.state.tenant_context_service = (
                TenantSchemaContextService.from_environment()
            )
        return app.state.tenant_context_service

    @app.get("/", include_in_schema=False)
    async def demo_ui() -> FileResponse:
        """Serve the single-page demo UI."""
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    @app.get("/health")
    async def health() -> dict[str, str]:
        """Liveness probe. Returns {"status": "ok"}."""
        return {"status": "ok"}

    @app.post("/databases/upload", response_model=TenantDatabaseUploadResponse)
    async def upload_database(
        file: UploadFile = File(...),
        tenant_id: str | None = Form(default=None),
    ) -> TenantDatabaseUploadResponse:
        """Upload a SQLite database and create (or replace) a workspace.

        Without `tenant_id` a new workspace UUID is generated and returned. With an
        existing `tenant_id` the stored database is replaced, which invalidates its
        index. Call `/tenants/{id}/schema/refresh` afterwards to (re)index.
        Errors: 400 invalid file or id, 404 unknown tenant_id, 503 storage unavailable.
        """
        try:
            return await run_in_threadpool(
                lambda: get_tenant_context_service().upload_database(
                    file.file, file.filename or "", tenant_id
                )
            )
        except TenantWorkspaceConfigurationError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except TenantWorkspaceNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except TenantWorkspaceDataError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            await file.close()

    @app.post(
        "/tenants/{tenant_id}/schema/refresh",
        response_model=TenantSchemaRefreshResponse,
    )
    def refresh_schema(tenant_id: str) -> TenantSchemaRefreshResponse:
        """(Re)index a workspace: schema, foreign keys, business definitions and profile.

        Required after every upload or replacement and after business definitions change.
        """
        try:
            return get_tenant_context_service().refresh(tenant_id)
        except TenantWorkspaceConfigurationError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except TenantWorkspaceNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except TenantWorkspaceDataError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/tenants/{tenant_id}/schema/context")
    def build_schema_context(
        tenant_id: str, request: SchemaContextRequest
    ) -> SchemaContextResponse:
        """Return the schema context retrieved for a question (debug/inspection endpoint).

        409 if the workspace has not been indexed yet.
        """
        try:
            return get_tenant_context_service().build_context(
                tenant_id, request.question, request.top_k
            )
        except TenantWorkspaceConfigurationError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except TenantWorkspaceNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except SchemaIndexNotReady as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except TenantWorkspaceDataError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post(
        "/tenants/{tenant_id}/sql/generate",
        response_model=SQLGenerationResponse,
    )
    async def generate_sql(
        tenant_id: str, request: SQLGenerationRequest
    ) -> SQLGenerationResponse:
        """Draft one validated, read-only SQL statement for a question without executing it.

        422 `no_matching_tables` when nothing in the database matches the question;
        409 if not indexed; 502 on model failure.
        """
        def load_workspace_context(
        ) -> tuple[TenantDatabaseRecord, SchemaContextResponse]:
            """Load the workspace record and retrieve the schema context for the question."""
            service = get_tenant_context_service()
            record = service.catalog.get_database(tenant_id)
            schema = service.build_context(
                tenant_id, request.query, request.top_k
            )
            return record, schema

        try:
            record, schema = await run_in_threadpool(load_workspace_context)
        except TenantWorkspaceConfigurationError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except TenantWorkspaceNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except SchemaIndexNotReady as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except TenantWorkspaceDataError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        try:
            return await app.state.sql_generator.generate(
                request, schema, record.storage_path
            )
        except SQLGenerationConfigurationError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except NoRelevantSchemaError as exc:
            raise HTTPException(
                status_code=422,
                detail={"code": "no_matching_tables", "message": NO_MATCH_MESSAGE},
            ) from exc
        except SQLGenerationError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    # ---- shared helpers ------------------------------------------------
    def _http(exc: Exception) -> HTTPException:
        """Map workspace/storage exceptions to the matching HTTP error (503, 404, 409, else 400)."""
        if isinstance(exc, TenantWorkspaceConfigurationError):
            return HTTPException(status_code=503, detail=str(exc))
        if isinstance(exc, TenantWorkspaceNotFound):
            return HTTPException(status_code=404, detail=str(exc))
        if isinstance(exc, SchemaIndexNotReady):
            return HTTPException(status_code=409, detail=str(exc))
        return HTTPException(status_code=400, detail=str(exc))

    _WORKSPACE_ERRORS = (
        TenantWorkspaceConfigurationError,
        TenantWorkspaceNotFound,
        TenantWorkspaceDataError,
        SchemaIndexNotReady,
    )

    def _tenant(tenant_id: str) -> TenantDatabaseRecord:
        """Resolve a tenant id to its catalog record, or raise the mapped HTTP error."""
        try:
            return get_tenant_context_service().catalog.get_database(tenant_id)
        except _WORKSPACE_ERRORS as exc:
            raise _http(exc) from exc

    def _store() -> ProductStore:
        """Per-tenant product store (rules, approved queries, chats, traces, profiles)."""
        return get_tenant_context_service().store

    def _suggestions(tenant_id: str) -> dict:
        """Starter questions and table names from the profile, attached to failure responses."""
        try:
            profile = _store().get_profile(tenant_id) or {}
        except Exception:  # suggestions are optional
            return {}
        return {
            "suggested_questions": profile.get("suggested_questions", [])[:4],
            "tables": [t["name"] for t in profile.get("tables", [])][:12],
        }

    async def _load_context(
        tenant_id: str, request: SQLGenerationRequest
    ) -> tuple[TenantDatabaseRecord, SchemaContextResponse]:
        """Retrieve the schema context in a worker thread (embedding and SQLite are blocking)."""
        def load() -> tuple[TenantDatabaseRecord, SchemaContextResponse]:
            """Blocking part of _load_context: catalog lookup plus vector retrieval."""
            service = get_tenant_context_service()
            record = service.catalog.get_database(tenant_id)
            return record, service.build_context(tenant_id, request.query, request.top_k)

        try:
            return await run_in_threadpool(load)
        except _WORKSPACE_ERRORS as exc:
            raise _http(exc) from exc

    async def _execute(
        record: TenantDatabaseRecord,
        schema: SchemaContextResponse,
        request: SQLGenerationRequest,
    ) -> ExecuteResponse:
        """Generate SQL and run it with the bounded repair loop; translate failures to HTTP errors.

        422 `no_matching_tables` / `query_failed` carry a friendly message plus
        suggestions (and the failed attempts); 503 if the connector is unavailable.
        """
        if app.state.sql_executor is None:
            raise HTTPException(status_code=503, detail=app.state.connector_error)
        try:
            return await execute_with_repair(
                app.state.sql_generator,
                app.state.sql_executor,
                request,
                schema,
                record.storage_path,
            )
        except SQLGenerationConfigurationError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except NoRelevantSchemaError as exc:
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "no_matching_tables",
                    "message": NO_MATCH_MESSAGE,
                    **_suggestions(getattr(record, "tenant_id", "")),
                },
            ) from exc
        except SQLGenerationError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        except ExecutionFailed as exc:
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "query_failed",
                    "message": QUERY_FAILED_MESSAGE,
                    "attempts": [a.model_dump() for a in exc.attempts],
                    **_suggestions(getattr(record, "tenant_id", "")),
                },
            ) from exc

    @app.post(
        "/tenants/{tenant_id}/sql/execute",
        response_model=ExecuteResponse,
    )
    async def execute_sql(
        tenant_id: str, request: SQLGenerationRequest
    ) -> ExecuteResponse:
        """Generate SQL for a question and execute it (read-only), returning the rows.

        Failed or invalid SQL is fed back to the generator for up to 3 repair retries.
        """
        record, schema = await _load_context(tenant_id, request)
        return await _execute(record, schema, request)

    async def _answer(
        tenant_id: str,
        request: SQLGenerationRequest,
        on_stage: Callable[[str], Awaitable[None]] | None = None,
    ) -> AnswerResponse:
        """Full pipeline with a per-stage trace (stored and returned)."""
        trace: dict = {
            "id": str(uuid.uuid4()),
            "question": request.query,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "connector": active_connector().key,
            "models": {
                "sql": getattr(getattr(app.state.sql_generator, "model", None), "model", None),
                "summary": getattr(app.state.summarizer, "model", None),
            },
            "stages": [],
        }
        started = time.perf_counter()

        async def stage(name: str, label: str) -> float:
            """Announce a stage to the progress callback and return its start time."""
            if on_stage:
                await on_stage(name)
            return time.perf_counter()

        def close(name: str, since: float, **info: object) -> None:
            """Record a finished stage (name, duration and extra info) in the trace."""
            trace["stages"].append(
                {"name": name, "ms": round((time.perf_counter() - since) * 1000), **info}
            )

        def finish(error: str | None = None) -> None:
            """Finalize the trace (total time, optional error) and persist it; never raises."""
            trace["total_ms"] = round((time.perf_counter() - started) * 1000)
            if error:
                trace["error"] = error
            try:
                _store().save_trace(tenant_id, trace)
            except Exception:  # tracing must never break an answer
                pass

        try:
            t = await stage("retrieving", "Finding relevant tables")
            record, schema = await _load_context(tenant_id, request)
            trace["tenant_id"] = tenant_id
            close("retrieve_schema", t, tables=[tbl.name for tbl in schema.tables])
            t = await stage("generating", "Writing and running SQL")
            try:
                executed = await _execute(record, schema, request)
            except HTTPException as exc:
                attempts = exc.detail.get("attempts") if isinstance(exc.detail, dict) else None
                close("generate_and_execute", t, attempts=attempts or [])
                if isinstance(exc.detail, dict):
                    exc.detail["trace_id"] = trace["id"]
                raise
            close(
                "generate_and_execute", t,
                retries=executed.retries_used,
                attempts=[a.model_dump() for a in executed.attempts],
            )
            trace["sql"] = executed.sql
            t = await stage("summarizing", "Writing the answer")
            answer = await present(
                app.state.summarizer, request.query, executed, schema.data_coverage
            )
            close("summarize", t, error=answer.answer_error)
            trace["rows"] = executed.result.row_count
            trace["chart"] = answer.chart.type if answer.chart else None
            finish()
            answer.trace_id = trace["id"]
            answer.trace = trace
            return answer
        except HTTPException as exc:
            finish(error=str(exc.detail.get("message") if isinstance(exc.detail, dict) else exc.detail))
            raise

    @app.post(
        "/tenants/{tenant_id}/answer",
        response_model=AnswerResponse,
    )
    async def answer_question(
        tenant_id: str, request: SQLGenerationRequest
    ) -> AnswerResponse:
        """Full pipeline: generate SQL, execute with repair, then summarize."""
        return await _answer(tenant_id, request)

    @app.post("/tenants/{tenant_id}/answer/stream")
    async def answer_stream(
        tenant_id: str, request: SQLGenerationRequest
    ) -> StreamingResponse:
        """Same as /answer but streams newline-delimited JSON progress events:
        {"stage": "retrieving|generating|summarizing"}, then {"stage": "done",
        "answer": ...} or {"stage": "error", "status": ..., "detail": ...}."""

        async def events():
            """Yield NDJSON events produced by the pipeline task; cancel it if the client disconnects."""
            queue: asyncio.Queue = asyncio.Queue()

            async def on_stage(name: str) -> None:
                """Queue a progress event for the stream."""
                await queue.put({"stage": name})

            async def run() -> None:
                """Run the pipeline and queue its final event (done or error), then the end-of-stream marker."""
                try:
                    answer = await _answer(tenant_id, request, on_stage)
                    await queue.put({"stage": "done", "answer": answer.model_dump(mode="json")})
                except HTTPException as exc:
                    await queue.put(
                        {"stage": "error", "status": exc.status_code, "detail": exc.detail}
                    )
                except Exception:
                    await queue.put(
                        {"stage": "error", "status": 500, "detail": "Unexpected server error"}
                    )
                finally:
                    await queue.put(None)

            task = asyncio.create_task(run())
            try:
                while (item := await queue.get()) is not None:
                    yield json.dumps(item, default=str) + "\n"
            finally:
                task.cancel()

        return StreamingResponse(events(), media_type="application/x-ndjson")

    # ---- workspaces, profile, connectors ---------------------------------
    @app.get("/connectors")
    async def connectors() -> dict:
        """List supported database connectors, their dialects and which one is active."""
        return {"active": active_connector().key, "connectors": list_connectors()}

    @app.get("/tenants")
    def list_tenants() -> list[dict]:
        """List all uploaded databases (workspaces). Storage paths are not exposed."""
        try:
            records = get_tenant_context_service().catalog.list_databases()
        except _WORKSPACE_ERRORS as exc:
            raise _http(exc) from exc
        return [r.model_dump(exclude={"storage_path"}) for r in records]

    @app.delete("/tenants/{tenant_id}")
    def delete_tenant(tenant_id: str) -> dict[str, str]:
        """Delete a workspace: database file, index, definitions, chats, traces and profile."""
        try:
            get_tenant_context_service().delete_tenant(tenant_id)
        except _WORKSPACE_ERRORS as exc:
            raise _http(exc) from exc
        return {"status": "deleted", "tenant_id": tenant_id}

    @app.get("/tenants/{tenant_id}/profile")
    def tenant_profile(tenant_id: str) -> dict:
        """Database overview: table/row counts, date coverage, warnings and starter questions.

        Built on demand for workspaces indexed before profiles existed. 404 if not indexed.
        """
        record = _tenant(tenant_id)
        profile = get_tenant_context_service().get_profile(record.tenant_id)
        if profile is None:
            raise HTTPException(status_code=404, detail="No profile yet; index the workspace first")
        return {"tenant_id": record.tenant_id, "filename": record.filename, **profile}

    # ---- business definitions --------------------------------------------
    def _reindex(tenant_id: str) -> None:
        """Re-index a workspace so rule changes are retrievable immediately."""
        try:
            get_tenant_context_service().refresh(tenant_id)
        except _WORKSPACE_ERRORS as exc:
            raise _http(exc) from exc

    @app.get("/tenants/{tenant_id}/rules")
    def list_rules(tenant_id: str) -> list[BusinessRule]:
        """List the workspace's business definitions."""
        return _store().list_rules(_tenant(tenant_id).tenant_id)

    @app.post("/tenants/{tenant_id}/rules")
    def save_rule(tenant_id: str, rule: BusinessRule) -> list[BusinessRule]:
        """Create or update a business definition (upsert by name) and re-index.

        400 if it references a table that does not exist in the database.
        """
        record = _tenant(tenant_id)
        try:
            rule = get_tenant_context_service().validate_rule(record.tenant_id, rule)
        except _WORKSPACE_ERRORS as exc:
            raise _http(exc) from exc
        _store().save_rule(record.tenant_id, rule)
        _reindex(record.tenant_id)
        return _store().list_rules(record.tenant_id)

    @app.delete("/tenants/{tenant_id}/rules/{name}")
    def delete_rule(tenant_id: str, name: str) -> list[BusinessRule]:
        """Delete a business definition by name and re-index. 404 if it does not exist."""
        record = _tenant(tenant_id)
        if not _store().delete_rule(record.tenant_id, name):
            raise HTTPException(status_code=404, detail="Business definition not found")
        _reindex(record.tenant_id)
        return _store().list_rules(record.tenant_id)

    @app.get("/tenants/{tenant_id}/rules/export")
    def export_rules(tenant_id: str) -> list[BusinessRule]:
        """Export the workspace's business definitions as a JSON array (re-importable)."""
        return _store().list_rules(_tenant(tenant_id).tenant_id)

    @app.post("/tenants/{tenant_id}/rules/import")
    def import_rules(tenant_id: str, body: RulesImport) -> list[BusinessRule]:
        """Import business definitions; `replace=true` overwrites all existing ones. Validated before saving."""
        record = _tenant(tenant_id)
        service = get_tenant_context_service()
        checked: list[BusinessRule] = []
        for rule in body.rules:
            try:
                checked.append(service.validate_rule(record.tenant_id, rule))
            except _WORKSPACE_ERRORS as exc:
                raise _http(exc) from exc
        if body.replace:
            _store().replace_rules(record.tenant_id, checked)
        else:
            for rule in checked:
                _store().save_rule(record.tenant_id, rule)
        _reindex(record.tenant_id)
        return _store().list_rules(record.tenant_id)

    # ---- approved queries -------------------------------------------------
    @app.get("/tenants/{tenant_id}/approved-queries")
    def list_approved(tenant_id: str) -> list[dict]:
        """List approved queries (verified question/SQL pairs used as examples), newest first."""
        return _store().list_approved(_tenant(tenant_id).tenant_id)

    @app.post("/tenants/{tenant_id}/approved-queries")
    async def add_approved(tenant_id: str, body: ApprovedQuery) -> dict:
        """Save a verified question/SQL pair.

        The SQL must pass the read-only guardrail and actually run on the database (400 otherwise).
        """
        record = _tenant(tenant_id)
        try:
            guarded = SQLGuardrail().check(body.sql)
        except GuardrailViolation as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if app.state.sql_executor is None:
            raise HTTPException(status_code=503, detail=app.state.connector_error)
        try:
            await asyncio.to_thread(app.state.sql_executor.execute, record.storage_path, guarded)
        except ExecutionError as exc:
            raise HTTPException(
                status_code=400, detail=f"This query does not run on the database: {exc}"
            ) from exc
        try:
            return _store().add_approved(record.tenant_id, body.question.strip(), guarded)
        except StoreError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/tenants/{tenant_id}/approved-queries/{approved_id}")
    def delete_approved(tenant_id: str, approved_id: int) -> dict[str, str]:
        """Remove an approved query. 404 if it does not exist."""
        if not _store().delete_approved(_tenant(tenant_id).tenant_id, approved_id):
            raise HTTPException(status_code=404, detail="Approved query not found")
        return {"status": "deleted"}

    # ---- conversations and traces ------------------------------------------
    @app.post("/tenants/{tenant_id}/conversations")
    def create_conversation(tenant_id: str) -> dict:
        """Start a saved conversation for a workspace and return its id."""
        return _store().create_conversation(_tenant(tenant_id).tenant_id)

    @app.get("/tenants/{tenant_id}/conversations")
    def list_conversations(tenant_id: str) -> list[dict]:
        """List a workspace's saved conversations, most recently active first."""
        return _store().list_conversations(_tenant(tenant_id).tenant_id)

    @app.get("/conversations/{conversation_id}")
    def get_conversation(conversation_id: str) -> dict:
        """Fetch a conversation with all its messages (used by share links). 404 if unknown."""
        try:
            return _store().get_conversation(conversation_id)
        except StoreNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/conversations/{conversation_id}/messages")
    def add_message(conversation_id: str, body: StoredMessage) -> dict[str, str]:
        """Append a message to a conversation. 404 if unknown, 400 if it is full or too large."""
        try:
            _store().add_message(conversation_id, body.role, body.payload)
        except StoreNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except StoreError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"status": "saved"}

    @app.delete("/conversations/{conversation_id}")
    def delete_conversation(conversation_id: str) -> dict[str, str]:
        """Delete a conversation and its messages."""
        if not _store().delete_conversation(conversation_id):
            raise HTTPException(status_code=404, detail="Conversation not found")
        return {"status": "deleted"}

    @app.get("/traces/{trace_id}")
    def get_trace(trace_id: str) -> dict:
        """Fetch the stored execution trace of an answer (stage timings, SQL attempts, models)."""
        try:
            return _store().get_trace(trace_id)
        except StoreNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/query", response_model=GatewayResponse)
    async def route_query(request: QueryRequest) -> GatewayResponse:
        """Classify a raw user message into one of four routes.

        `chat`, `refusal`, `clarification` (one question back) or `query` (a standalone
        actionable question, optionally split into `sub_questions`). Pass `tenant_id`
        so the classifier can check that the question's terms exist in that database.
        503 if the model is not configured, 502 on classifier failure.
        """
        vocabulary = None
        if request.tenant_id:
            try:
                vocabulary = await run_in_threadpool(
                    get_tenant_context_service().vocabulary, request.tenant_id
                )
            except Exception:  # the vocabulary check is an optional safeguard
                vocabulary = None
        request = request.model_copy(update={"vocabulary": vocabulary})
        try:
            decision = await app.state.classifier.classify(request)
        except ClassifierConfigurationError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ClassifierError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        if decision.route == "chat":
            if decision.response is None:
                raise HTTPException(
                    status_code=502, detail="Classifier omitted chat response"
                )
            return ChatResponse(response=decision.response)
        if decision.route == "refusal":
            if decision.response is None:
                raise HTTPException(
                    status_code=502, detail="Classifier omitted refusal message"
                )
            return RefusalResponse(response=decision.response)
        if decision.route == "clarification":
            if decision.clarification_question is None:
                raise HTTPException(
                    status_code=502,
                    detail="Classifier omitted clarification question",
                )
            return ClarificationResponse(
                clarification_question=decision.clarification_question
            )
        if decision.actionable_query is None:
            raise HTTPException(
                status_code=502, detail="Classifier omitted actionable query"
            )
        return QueryResponse(
            actionable_query=decision.actionable_query,
            sub_questions=decision.sub_questions or [],
            skipped_sub_questions=decision.skipped_sub_questions or [],
        )

    return app


app = create_app()
