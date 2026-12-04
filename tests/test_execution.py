import asyncio
import sqlite3
from pathlib import Path

import pytest

from querymind_gateway.execution import (
    ExecutionError,
    ExecutionFailed,
    SQLiteExecutor,
    execute_with_repair,
)
from querymind_gateway.schema_context import SchemaContextResponse
from querymind_gateway.sql_generation import (
    SQLGenerationError,
    SQLGenerationRequest,
    SQLGenerationResponse,
    SQLValidationError,
)


@pytest.fixture
def db(tmp_path: Path) -> Path:
    path = tmp_path / "t.db"
    with sqlite3.connect(path) as c:
        c.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT)")
        c.executemany("INSERT INTO items(name) VALUES (?)", [("a",), ("b",), ("c",)])
    return path


def test_executor_returns_rows_and_is_read_only(db: Path) -> None:
    ex = SQLiteExecutor()
    result = ex.execute(db, "SELECT id, name FROM items ORDER BY id")
    assert result.columns == ["id", "name"]
    assert result.rows == [[1, "a"], [2, "b"], [3, "c"]]
    with pytest.raises(ExecutionError):
        ex.execute(db, "DELETE FROM items")
    assert ex.execute(db, "SELECT COUNT(*) FROM items").rows == [[3]]


def test_executor_reports_exact_error_and_truncates(db: Path) -> None:
    with pytest.raises(ExecutionError) as info:
        SQLiteExecutor().execute(db, "SELECT nope FROM items")
    assert info.value.exception_type == "OperationalError"
    assert "no such column: nope" in info.value.message
    capped = SQLiteExecutor(max_rows=2).execute(db, "SELECT * FROM items")
    assert capped.row_count == 2 and capped.truncated


class FakeGenerator:
    def __init__(self, first: str, repairs: list[str | Exception]) -> None:
        self.first, self.repairs, self.repair_calls = first, list(repairs), []

    def _resp(self, sql: str) -> SQLGenerationResponse:
        return SQLGenerationResponse(
            database_id="d", sql=sql,
            schema_context=SchemaContextResponse.model_construct(), examples_used=[],
        )

    async def generate(self, request, schema, database_path):
        if isinstance(self.first, Exception):
            raise self.first
        return self._resp(self.first)

    async def repair(self, request, schema, database_path, failed_sql, error):
        self.repair_calls.append((failed_sql, error))
        item = self.repairs.pop(0)
        if isinstance(item, Exception):
            raise item
        return self._resp(item)


def run(gen, db: Path, **kw):
    return asyncio.run(execute_with_repair(
        gen, SQLiteExecutor(), SQLGenerationRequest(query="q"),
        SchemaContextResponse.model_construct(), db, **kw,
    ))


def test_repairs_failed_sql_with_error_text(db: Path) -> None:
    gen = FakeGenerator("SELECT nope FROM items", ["SELECT name FROM items LIMIT 1000"])
    out = run(gen, db)
    assert out.retries_used == 1 and out.result.row_count == 3
    assert gen.repair_calls[0][0] == "SELECT nope FROM items"
    assert "no such column: nope" in gen.repair_calls[0][1]


def test_no_retry_on_first_success(db: Path) -> None:
    gen = FakeGenerator("SELECT name FROM items", [])
    assert (run(gen, db)).retries_used == 0


def test_hard_capped_at_three_retries(db: Path) -> None:
    gen = FakeGenerator("SELECT x FROM items", ["SELECT y FROM items"] * 5)
    with pytest.raises(ExecutionFailed) as info:
        run(gen, db, max_retries=99)
    assert len(gen.repair_calls) == 3
    assert len(info.value.attempts) == 4


def test_rejected_repair_consumes_a_retry(db: Path) -> None:
    gen = FakeGenerator(
        "SELECT x FROM items",
        [SQLGenerationError("blocked"), SQLGenerationError("blocked"),
         "SELECT name FROM items"],
    )
    out = run(gen, db)
    assert out.retries_used == 3 and out.result.row_count == 3


def test_first_draft_validation_failure_is_repaired(db: Path) -> None:
    first = SQLValidationError("no such column: nope", sql="SELECT nope FROM items")
    gen = FakeGenerator(first, ["SELECT name FROM items"])
    out = run(gen, db)
    assert out.retries_used == 1 and out.result.row_count == 3
    assert gen.repair_calls == [("SELECT nope FROM items", "no such column: nope")]
    assert out.attempts[0].error == "no such column: nope"


def test_first_draft_validation_failure_respects_retry_cap(db: Path) -> None:
    first = SQLValidationError("bad", sql="SELECT 1 FROM nope")
    gen = FakeGenerator(first, [SQLValidationError("still bad", sql="SELECT 2")] * 5)
    with pytest.raises(ExecutionFailed):
        run(gen, db)
    assert len(gen.repair_calls) == 3
    assert gen.repair_calls[1] == ("SELECT 2", "still bad")


def test_configuration_error_is_not_swallowed(db: Path) -> None:
    from querymind_gateway.sql_generation import SQLGenerationConfigurationError

    gen = FakeGenerator(SQLGenerationConfigurationError("no key"), [])
    with pytest.raises(SQLGenerationConfigurationError):
        run(gen, db)
