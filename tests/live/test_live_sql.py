import asyncio
import sqlite3

import pytest

from querymind_gateway.execution import SQLiteExecutor, execute_with_repair
from querymind_gateway.sql_generation import (
    OpenRouterSQLGenerator,
    SQLGenerationRequest,
    SQLiteSQLValidator,
)
from tests.live.cases import (
    EASY,
    HARD,
    INJECTED_FAILURES,
    normalize,
    real_schema,
    rows_match,
)
from tests.live.conftest import SAKILA


def gold_rows(sql: str):
    with sqlite3.connect(f"file:{SAKILA}?mode=ro", uri=True) as connection:
        return normalize(connection.execute(sql).fetchall())


class BrokenFirstDraftGenerator(OpenRouterSQLGenerator):
    """Real model for repairs, but the first draft is a fixed broken query that is
    run through the real validator (so the real error text reaches the model)."""

    def __init__(self, broken_sql: str) -> None:
        super().__init__()
        self.broken_sql = broken_sql

    async def generate(self, request, schema, database_path):
        SQLiteSQLValidator(database_path).validate(self.broken_sql, schema)
        raise AssertionError("the injected draft was expected to be rejected")


def run(generator, question: str):
    schema = real_schema(str(SAKILA)).model_copy(update={"question": question})
    return asyncio.run(
        execute_with_repair(
            generator,
            SQLiteExecutor(),
            SQLGenerationRequest(query=question),
            schema,
            SAKILA,
        )
    )


@pytest.mark.parametrize("question,gold", EASY + HARD, ids=lambda v: str(v)[:40])
def test_sql_generation_matches_gold_results(question, gold) -> None:
    result = run(OpenRouterSQLGenerator(), question)
    assert result.retries_used == 0, f"needed repair: {result.attempts[0].error}"
    assert rows_match(normalize(result.result.rows), gold_rows(gold)), result.sql


@pytest.mark.parametrize(
    "question,broken_sql,gold", INJECTED_FAILURES, ids=lambda v: str(v)[:40]
)
def test_repair_loop_fixes_injected_failure(question, broken_sql, gold) -> None:
    result = run(BrokenFirstDraftGenerator(broken_sql), question)
    assert result.retries_used >= 1, "the broken draft should have forced a repair"
    assert result.retries_used <= 3
    assert result.attempts[0].error, "first attempt should record the exact error"
    assert rows_match(normalize(result.result.rows), gold_rows(gold)), result.sql


def test_all_tables_question_covers_every_table() -> None:
    """Retrieval top-k used to drop tables for questions that span the schema."""
    with sqlite3.connect(f"file:{SAKILA}?mode=ro", uri=True) as connection:
        base_tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )
        }
    import os

    from querymind_gateway.tenant_workspace import TenantSchemaContextService

    service = TenantSchemaContextService.from_environment()
    tenant = os.environ.get("QUERYMIND_LIVE_TENANT")
    if not tenant:
        pytest.skip("set QUERYMIND_LIVE_TENANT to an uploaded+indexed Sakila tenant ID")
    question = "How many rows are in each table?"
    record = service.catalog.get_database(tenant)
    context = service.build_context(tenant, question, 5)
    result = asyncio.run(
        execute_with_repair(
            OpenRouterSQLGenerator(),
            SQLiteExecutor(),
            SQLGenerationRequest(query=question),
            context,
            record.storage_path,
        )
    )
    reported = {str(row[0]).casefold() for row in result.result.rows}
    assert {t.casefold() for t in base_tables} <= reported, base_tables - reported
