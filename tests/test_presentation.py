import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

from querymind_gateway.execution import ExecutionResult
from querymind_gateway.main import create_app
from querymind_gateway.presentation import EMPTY_ANSWER, PresentationError, build_chart
from querymind_gateway.sql_generation import FewShotExampleSource, OpenRouterSQLGenerator
from tests.test_sql_generation import (
    FakeSQLModel,
    create_database,
    create_service,
    upload_database,
)


def result(columns, rows, truncated=False):
    return ExecutionResult(
        columns=columns, rows=rows, row_count=len(rows), truncated=truncated
    )


def test_bar_chart_for_category_and_number() -> None:
    chart = build_chart(result(["name", "total"], [["Sports", 5314.214], ["Sci-Fi", 4756.98]]))
    assert chart.type == "bar" and chart.xKey == "label"
    assert chart.series[0].dataKey == "total"
    assert chart.data == [{"label": "Sports", "total": 5314.21}, {"label": "Sci-Fi", "total": 4756.98}]


def test_line_chart_for_date_like_labels() -> None:
    chart = build_chart(result(["month", "n"], [["2005-05", 1], ["2005-06", 2], ["2005-07", 3]]))
    assert chart.type == "line"


def test_multiple_label_columns_are_combined() -> None:
    chart = build_chart(result(["first", "last", "total"], [["KARL", "SEAL", 2.0], ["ELEANOR", "HUNT", 1.0]]))
    assert chart.data[0]["label"] == "KARL SEAL"


def test_no_chart_for_single_value_or_numeric_only_or_too_many_points() -> None:
    assert build_chart(result(["name"], [["a"], ["b"]])) is None  # nothing numeric
    assert build_chart(result(["name", "n"], [[f"x{i}", i] for i in range(51)])) is None


def test_label_key_collision_is_avoided() -> None:
    chart = build_chart(result(["name", "label"], [["a", 1], ["b", 2]]))
    assert chart.xKey != "label" and chart.series[0].dataKey == "label"


class FakeSummarizer:
    def __init__(self, answer="Two orders.", fail=False):
        self.answer, self.fail, self.calls = answer, fail, []

    async def summarize(self, question, sql, result):
        self.calls.append((question, sql, result.row_count))
        if self.fail:
            raise PresentationError("boom")
        return self.answer


def make_client(tmp_path: Path, sql: str, summarizer):
    db = tmp_path / "live.sqlite"
    create_database(db)
    with sqlite3.connect(db) as c:
        c.execute("INSERT INTO customers VALUES (1, 'Ann')")
        c.execute("INSERT INTO orders VALUES (1, 1, 10.5, '2025-01-01')")
        c.execute("INSERT INTO orders VALUES (2, 1, 20.0, '2025-02-01')")
    service = create_service(tmp_path)
    tenant_id = upload_database(service, db)
    service.refresh(tenant_id)
    generator = OpenRouterSQLGenerator(model=FakeSQLModel(sql), examples=FewShotExampleSource())
    app = create_app(sql_generator=generator, tenant_context_service=service, summarizer=summarizer)
    return TestClient(app), tenant_id


def test_answer_endpoint_returns_summary_sql_and_chart(tmp_path: Path) -> None:
    summarizer = FakeSummarizer()
    client, tenant = make_client(
        tmp_path, "SELECT created_at, total FROM orders ORDER BY id", summarizer
    )
    body = client.post(f"/tenants/{tenant}/answer", json={"query": "Show orders"}).json()
    assert body["answer"] == "Two orders."
    assert body["sql"].startswith("SELECT created_at, total FROM orders")
    assert body["chart"]["type"] == "line"
    assert body["result"]["row_count"] == 2
    assert summarizer.calls[0][0] == "Show orders"


def test_empty_result_skips_llm(tmp_path: Path) -> None:
    summarizer = FakeSummarizer()
    client, tenant = make_client(
        tmp_path, "SELECT id, total FROM orders WHERE total > 1000", summarizer
    )
    body = client.post(f"/tenants/{tenant}/answer", json={"query": "Big orders"}).json()
    assert body["answer"].startswith(EMPTY_ANSWER) and body["chart"] is None
    assert "2025-01-01 to 2025-02-01" in body["answer"]  # data coverage explains the empty result
    assert summarizer.calls == []


def test_summarizer_failure_still_returns_data(tmp_path: Path) -> None:
    client, tenant = make_client(
        tmp_path, "SELECT id, total FROM orders", FakeSummarizer(fail=True)
    )
    response = client.post(f"/tenants/{tenant}/answer", json={"query": "Orders"})
    body = response.json()
    assert response.status_code == 200
    assert body["answer"] is None and body["answer_error"] == "boom"
    assert body["result"]["row_count"] == 2


def test_id_columns_are_not_plotted_as_series() -> None:
    chart = build_chart(
        result(["customer_id", "name", "total"], [[1, "Ann", 5.0], [2, "Bob", 3.0]])
    )
    assert [s.dataKey for s in chart.series] == ["total"]
    assert build_chart(result(["name", "customer_id"], [["a", 1], ["b", 2]])) is None


def test_truncated_summary_gives_clear_error(monkeypatch) -> None:
    import asyncio

    import httpx
    import pytest

    from querymind_gateway import presentation

    async def fake_post(client, url, *, headers, json):
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": "length", "message": {"content": '{"answer": "cut'}}]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(presentation, "post_with_retry", fake_post)
    summarizer = presentation.OpenRouterSummarizer(api_key="k")
    with pytest.raises(PresentationError, match="cut off"):
        asyncio.run(summarizer.summarize("q", "SELECT 1", result(["a"], [[1]])))


def test_no_matching_tables_returns_friendly_422_code(tmp_path: Path) -> None:
    from querymind_gateway.schema_context import SchemaContextResponse, SchemaRetrievalMetadata

    class EmptyContextService:
        class catalog:
            @staticmethod
            def get_database(tenant_id):
                class Record:
                    storage_path = "x.db"
                return Record()

        @staticmethod
        def build_context(tenant_id, question, top_k):
            return SchemaContextResponse(
                question=question, tables=[], relationships=[], business_rules=[],
                retrieval=SchemaRetrievalMetadata(
                    matched_tables=[], related_tables=[], matched_business_rules=[]
                ),
                tenant_id="t", database_id="d",
            )

    generator = OpenRouterSQLGenerator(model=FakeSQLModel("SELECT 1"))
    client = TestClient(
        create_app(sql_generator=generator, tenant_context_service=EmptyContextService(), summarizer=FakeSummarizer())
    )
    for path in ("answer", "sql/execute"):
        response = client.post("/tenants/abc/" + path, json={"query": "monthly sales by region"})
        assert response.status_code == 422
        assert response.json()["detail"]["code"] == "no_matching_tables"
        assert "couldn't find any tables" in response.json()["detail"]["message"]


def test_exhausted_repairs_return_query_failed_code(tmp_path: Path) -> None:
    client, tenant = make_client(
        tmp_path, "SELECT nope FROM orders", FakeSummarizer()
    )
    response = client.post(f"/tenants/{tenant}/answer", json={"query": "Orders"})
    detail = response.json()["detail"]
    assert response.status_code == 422 and detail["code"] == "query_failed"
    assert len(detail["attempts"]) >= 2
