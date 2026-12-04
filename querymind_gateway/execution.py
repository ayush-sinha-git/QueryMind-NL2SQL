"""Sandboxed execution plus a bounded auto-repair loop."""

import asyncio
import sqlite3
import time
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel

from querymind_gateway.guardrail import MAX_ROWS
from querymind_gateway.schema_context import SchemaContextResponse
from querymind_gateway.sql_generation import (
    SQLGenerationConfigurationError,
    SQLValidationError,
    SQLGenerationError,
    SQLGenerationRequest,
    SQLGenerationResponse,
)

MAX_REPAIR_RETRIES = 3
QUERY_TIMEOUT_SECONDS = 10.0


class ExecutionError(Exception):
    """A database failure, carrying the exact exception type and message."""

    def __init__(self, exception_type: str, message: str) -> None:
        super().__init__(f"{exception_type}: {message}")
        self.exception_type = exception_type
        self.message = message


class ExecutionResult(BaseModel):
    """Rows returned by a query, capped at MAX_ROWS; `truncated` is set when more existed."""

    columns: list[str]
    rows: list[list[Any]]
    row_count: int
    truncated: bool = False


class ExecutionAttempt(BaseModel):
    """One SQL attempt and its error (None on success), kept for the UI and the trace."""

    sql: str
    error: str | None = None


class ExecuteResponse(BaseModel):
    """Final successful SQL and rows, how many repairs were needed, and every attempt."""

    database_id: str
    sql: str
    result: ExecutionResult
    retries_used: int
    attempts: list[ExecutionAttempt]


class ExecutionFailed(Exception):
    """Raised when the query still fails after all repair retries."""

    def __init__(self, attempts: list[ExecutionAttempt]) -> None:
        super().__init__(attempts[-1].error or "execution failed")
        self.attempts = attempts


class RepairingSQLGenerator(Protocol):
    """Generator interface the repair loop needs: generate() and repair()."""

    async def generate(
        self, request: SQLGenerationRequest, schema: SchemaContextResponse,
        database_path: str | Path,
    ) -> SQLGenerationResponse: ...

    async def repair(
        self, request: SQLGenerationRequest, schema: SchemaContextResponse,
        database_path: str | Path, failed_sql: str, error: str,
    ) -> SQLGenerationResponse: ...


def _json_safe(value: Any) -> Any:
    """Make values JSON-serializable: bytes become hex, floats lose binary noise."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).hex()
    if isinstance(value, float):
        return round(value, 6)  # hide binary float noise like 216.54000000000002
    return value


class SQLiteExecutor:
    """Runs SQL on a read-only connection with a progress-handler timeout."""

    def __init__(
        self, max_rows: int = MAX_ROWS, timeout: float = QUERY_TIMEOUT_SECONDS
    ) -> None:
        self.max_rows = max_rows
        self.timeout = timeout

    def execute(self, database_path: str | Path, sql: str) -> ExecutionResult:
        """Run one statement; raises ExecutionError carrying the exact exception type and message."""
        path = Path(database_path).expanduser().resolve()
        if not path.is_file():
            raise ExecutionError("FileNotFoundError", "database file no longer exists")
        connection = None
        try:
            connection = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
            connection.execute("PRAGMA query_only = ON")
            deadline = time.monotonic() + self.timeout
            # Returning non-zero aborts the running statement.
            connection.set_progress_handler(
                lambda: int(time.monotonic() > deadline), 10_000
            )
            cursor = connection.execute(sql)
            columns = [d[0] for d in cursor.description or []]
            fetched = cursor.fetchmany(self.max_rows + 1)
        except sqlite3.Error as exc:
            raise ExecutionError(type(exc).__name__, str(exc)) from exc
        finally:
            if connection is not None:
                connection.close()
        truncated = len(fetched) > self.max_rows
        rows = [[_json_safe(v) for v in row] for row in fetched[: self.max_rows]]
        return ExecutionResult(
            columns=columns, rows=rows, row_count=len(rows), truncated=truncated
        )


async def execute_with_repair(
    generator: RepairingSQLGenerator,
    executor: SQLiteExecutor,
    request: SQLGenerationRequest,
    schema: SchemaContextResponse,
    database_path: str | Path,
    max_retries: int = MAX_REPAIR_RETRIES,
) -> ExecuteResponse:
    """Generate, run, and on failure feed the error back — at most max_retries times.

    Both failure kinds are repaired the same way: SQL rejected at generation time
    (guardrail, unknown table/column) and SQL that fails when executed.
    """
    max_retries = min(max_retries, MAX_REPAIR_RETRIES)
    attempts: list[ExecutionAttempt] = []
    retries = 0
    draft: SQLGenerationResponse | None = None
    failed_sql = ""
    error = ""
    try:
        draft = await generator.generate(request, schema, database_path)
    except SQLValidationError as exc:
        failed_sql, error = exc.sql, str(exc)
        attempts.append(ExecutionAttempt(sql=failed_sql, error=error))

    while True:
        if draft is not None:
            try:
                result = await asyncio.to_thread(
                    executor.execute, database_path, draft.sql
                )
            except ExecutionError as exc:
                failed_sql, error = draft.sql, str(exc)
                attempts.append(ExecutionAttempt(sql=failed_sql, error=error))
            else:
                attempts.append(ExecutionAttempt(sql=draft.sql))
                return ExecuteResponse(
                    database_id=draft.database_id,
                    sql=draft.sql,
                    result=result,
                    retries_used=retries,
                    attempts=attempts,
                )
        repaired: SQLGenerationResponse | None = None
        while repaired is None:
            if retries >= max_retries:
                raise ExecutionFailed(attempts)
            retries += 1
            try:
                repaired = await generator.repair(
                    request, schema, database_path, failed_sql, error
                )
            except SQLGenerationConfigurationError:
                raise
            except SQLGenerationError as exc:
                # An unusable repair still uses a retry. If it produced SQL, the
                # next attempt is asked to fix that SQL and its error instead.
                rejected = getattr(exc, "sql", "")
                if rejected:
                    failed_sql, error = rejected, str(exc)
                attempts.append(ExecutionAttempt(sql=failed_sql, error=str(exc)))
        draft = repaired
