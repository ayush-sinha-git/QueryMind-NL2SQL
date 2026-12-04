import json
import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

from querymind_gateway.db_adapters import ConnectorNotAvailable, CONNECTORS, build_executor
from querymind_gateway.execution import ExecutionResult
from querymind_gateway.main import create_app
from querymind_gateway.presentation import build_chart, explain_sql, result_notes
from querymind_gateway.profile import build_profile
from querymind_gateway.schema_context import SQLiteSchemaSource
from querymind_gateway.sql_generation import FewShotExampleSource, OpenRouterSQLGenerator
from tests.test_presentation import FakeSummarizer
from tests.test_sql_generation import (
    FakeSQLModel,
    create_database,
    create_service,
    upload_database,
)


def result(columns, rows, truncated=False):
    return ExecutionResult(columns=columns, rows=rows, row_count=len(rows), truncated=truncated)


def make(tmp_path: Path, sql="SELECT id, total FROM orders", summarizer=None):
    db = tmp_path / "shop.sqlite"
    create_database(db)
    with sqlite3.connect(db) as c:
        c.execute("INSERT INTO customers VALUES (1, 'Ann')")
        c.execute("INSERT INTO orders VALUES (1, 1, 10.5, '2025-01-01')")
        c.execute("INSERT INTO orders VALUES (2, 1, 20.0, '2025-02-01')")
    service = create_service(tmp_path)
    tenant = upload_database(service, db)
    service.refresh(tenant)
    model = FakeSQLModel(sql)
    generator = OpenRouterSQLGenerator(model=model, examples=FewShotExampleSource())
    app = create_app(sql_generator=generator, tenant_context_service=service,
                     summarizer=summarizer or FakeSummarizer())
    return TestClient(app), tenant, model, service


# ---- charts -------------------------------------------------------------
def test_single_row_becomes_kpi() -> None:
    chart = build_chart(result(["n"], [[3]]))
    assert chart.type == "kpi" and chart.data[0]["n"] == 3
    named = build_chart(result(["name", "total"], [["Jon", 33927.04]]))
    assert named.type == "kpi" and named.data[0]["label"] == "Jon"


def test_two_numeric_columns_become_scatter() -> None:
    chart = build_chart(result(["length", "rate"], [[90, 2.99], [120, 4.99], [60, 0.99]]))
    assert chart.type == "scatter" and chart.xKey == "length"


def test_share_question_with_few_categories_becomes_pie() -> None:
    rows = [["PG", 10], ["R", 5], ["G", 3]]
    assert build_chart(result(["rating", "n"], rows), "What share of films has each rating?").type == "pie"
    assert build_chart(result(["rating", "n"], rows), "Films per rating").type == "bar"


def test_multiple_measures_make_grouped_bars_with_reason() -> None:
    chart = build_chart(result(["store", "a", "b"], [["x", 1, 2], ["y", 3, 4]]))
    assert chart.type == "bar" and len(chart.series) == 2 and "grouped" in chart.reason


# ---- how it was computed / notes --------------------------------------------
def test_explain_sql_outlines_the_query() -> None:
    steps = explain_sql(
        "SELECT c.name, SUM(o.total) AS t FROM orders o JOIN customers c ON c.id = o.customer_id "
        "WHERE o.total > 5 GROUP BY c.name ORDER BY t DESC LIMIT 3"
    )
    text = " ".join(steps)
    assert "Reads from: orders, customers" in text and "Links 2 tables" in text
    assert "SUM(o.total)" in text and "Groups results by c.name" in text
    assert "highest first" in text and "at most 3 rows" in text


def test_notes_flag_row_cap_and_ties() -> None:
    notes = result_notes("SELECT a FROM t ORDER BY a LIMIT 5", result(["a"], [[1]], truncated=True))
    assert any("capped" in n for n in notes) and any("tied" in n for n in notes)


# ---- profile ----------------------------------------------------------------
def test_profile_has_overview_coverage_suggestions_and_warnings(tmp_path: Path) -> None:
    client, tenant, _, service = make(tmp_path)
    body = client.get(f"/tenants/{tenant}/profile").json()
    assert body["table_count"] == 2 and body["total_rows"] == 3
    assert {"table": "orders", "column": "created_at", "min": "2025-01-01", "max": "2025-02-01"} in body["date_coverage"]
    assert body["suggested_questions"] and all(q.endswith(("?", ".")) for q in body["suggested_questions"])
    assert any("total" in q for q in body["suggested_questions"])


def test_profile_warns_about_empty_tables_and_missing_foreign_keys(tmp_path: Path) -> None:
    db = tmp_path / "bare.sqlite"
    with sqlite3.connect(db) as c:
        c.execute("CREATE TABLE a (id INTEGER PRIMARY KEY, name TEXT)")
        c.execute("CREATE TABLE b (id INTEGER PRIMARY KEY)")
    tables, rels = SQLiteSchemaSource(db).fetch()
    warnings = " ".join(build_profile(db, tables, rels)["warnings"])
    assert "empty table" in warnings and "No foreign keys" in warnings


def test_prompt_carries_data_coverage(tmp_path: Path) -> None:
    client, tenant, model, _ = make(tmp_path)
    client.post(f"/tenants/{tenant}/answer", json={"query": "Show orders by total"})
    assert "orders.created_at: 2025-01-01 to 2025-02-01" in model.prompt


# ---- follow-up refinement -----------------------------------------------------
def test_previous_query_is_sent_for_refinement(tmp_path: Path) -> None:
    client, tenant, model, _ = make(tmp_path)
    client.post(
        f"/tenants/{tenant}/answer",
        json={"query": "only the big orders", "previous_question": "Show orders",
              "previous_sql": "SELECT id, total FROM orders"},
    )
    payload = json.loads(model.prompt)
    assert payload["previous_sql"] == "SELECT id, total FROM orders"
    assert payload["previous_question"] == "Show orders"


# ---- business definitions -------------------------------------------------------
RULE = {"name": "big_order", "description": "An order over 15", "sql_expression": "total > 15",
        "tables": ["orders"], "synonyms": ["large order"]}


def test_rules_crud_import_export_and_prompt_use(tmp_path: Path) -> None:
    client, tenant, model, _ = make(tmp_path)
    assert client.post(f"/tenants/{tenant}/rules", json=RULE).status_code == 200
    assert client.get(f"/tenants/{tenant}/rules").json()[0]["name"] == "big_order"
    client.post(f"/tenants/{tenant}/answer", json={"query": "Show every large order big_order"})
    assert "total > 15" in model.prompt  # workspace rule reaches the SQL prompt
    exported = client.get(f"/tenants/{tenant}/rules/export").json()
    assert exported == [client.get(f"/tenants/{tenant}/rules").json()[0]]
    assert client.delete(f"/tenants/{tenant}/rules/big_order").json() == []
    imported = client.post(f"/tenants/{tenant}/rules/import", json={"rules": exported, "replace": True})
    assert [r["name"] for r in imported.json()] == ["big_order"]


def test_rule_with_unknown_table_is_rejected(tmp_path: Path) -> None:
    client, tenant, _, _ = make(tmp_path)
    bad = {**RULE, "tables": ["nope"]}
    assert client.post(f"/tenants/{tenant}/rules", json=bad).status_code == 400
    assert client.post(f"/tenants/{tenant}/rules/import", json={"rules": [bad]}).status_code == 400
    assert client.delete(f"/tenants/{tenant}/rules/missing").status_code == 404


# ---- approved queries ------------------------------------------------------------
def test_approved_queries_are_validated_and_used_as_examples(tmp_path: Path) -> None:
    client, tenant, model, _ = make(tmp_path)
    ok = client.post(f"/tenants/{tenant}/approved-queries",
                     json={"question": "Show every order total", "sql": "SELECT id, total FROM orders"})
    assert ok.status_code == 200
    assert client.post(f"/tenants/{tenant}/approved-queries",
                       json={"question": "x", "sql": "DELETE FROM orders"}).status_code == 400
    assert client.post(f"/tenants/{tenant}/approved-queries",
                       json={"question": "x", "sql": "SELECT nope FROM orders"}).status_code == 400
    client.post(f"/tenants/{tenant}/answer", json={"query": "Show orders total"})
    examples = json.loads(model.prompt)["few_shot_examples"]
    assert any(e["question"] == "Show every order total" for e in examples)
    listed = client.get(f"/tenants/{tenant}/approved-queries").json()
    assert client.delete(f"/tenants/{tenant}/approved-queries/{listed[0]['id']}").status_code == 200
    assert client.get(f"/tenants/{tenant}/approved-queries").json() == []


# ---- conversations ----------------------------------------------------------------
def test_conversations_persist_messages_and_titles(tmp_path: Path) -> None:
    client, tenant, _, _ = make(tmp_path)
    cid = client.post(f"/tenants/{tenant}/conversations").json()["id"]
    client.post(f"/conversations/{cid}/messages", json={"role": "user", "payload": {"text": "Show orders"}})
    client.post(f"/conversations/{cid}/messages",
                json={"role": "assistant", "payload": {"kind": "answer", "answer": "Two."}})
    convo = client.get(f"/conversations/{cid}").json()
    assert convo["title"] == "Show orders" and [m["role"] for m in convo["messages"]] == ["user", "assistant"]
    assert client.get(f"/tenants/{tenant}/conversations").json()[0]["id"] == cid
    assert client.delete(f"/conversations/{cid}").status_code == 200
    assert client.get(f"/conversations/{cid}").status_code == 404
    assert client.post("/conversations/nope/messages",
                       json={"role": "user", "payload": {}}).status_code == 404


# ---- traces & streaming ---------------------------------------------------------------
def test_answer_includes_a_stored_trace(tmp_path: Path) -> None:
    client, tenant, _, _ = make(tmp_path)
    body = client.post(f"/tenants/{tenant}/answer", json={"query": "Show orders"}).json()
    trace = body["trace"]
    assert [s["name"] for s in trace["stages"]] == ["retrieve_schema", "generate_and_execute", "summarize"]
    assert trace["sql"].startswith("SELECT") and trace["rows"] == 2 and trace["total_ms"] >= 0
    assert client.get(f"/traces/{body['trace_id']}").json()["id"] == body["trace_id"]


def test_failed_answers_are_traced_and_suggest_next_steps(tmp_path: Path) -> None:
    client, tenant, _, _ = make(tmp_path, sql="SELECT nope FROM orders")
    response = client.post(f"/tenants/{tenant}/answer", json={"query": "Show orders"})
    detail = response.json()["detail"]
    assert response.status_code == 422 and detail["code"] == "query_failed"
    assert detail["suggested_questions"] and "orders" in detail["tables"] and detail["attempts"]
    trace = client.get(f"/traces/{detail['trace_id']}").json()
    assert trace["error"]


def test_stream_emits_stages_then_answer(tmp_path: Path) -> None:
    client, tenant, _, _ = make(tmp_path)
    response = client.post(f"/tenants/{tenant}/answer/stream", json={"query": "Show orders"})
    events = [json.loads(line) for line in response.text.splitlines() if line]
    assert [e["stage"] for e in events] == ["retrieving", "generating", "summarizing", "done"]
    assert events[-1]["answer"]["result"]["row_count"] == 2


def test_stream_reports_errors_as_events(tmp_path: Path) -> None:
    client, tenant, _, _ = make(tmp_path, sql="SELECT nope FROM orders")
    response = client.post(f"/tenants/{tenant}/answer/stream", json={"query": "Show orders"})
    last = [json.loads(line) for line in response.text.splitlines() if line][-1]
    assert last["stage"] == "error" and last["detail"]["code"] == "query_failed"


# ---- workspaces ---------------------------------------------------------------------------
def test_list_and_delete_workspace_removes_everything(tmp_path: Path) -> None:
    client, tenant, _, service = make(tmp_path)
    client.post(f"/tenants/{tenant}/rules", json=RULE)
    cid = client.post(f"/tenants/{tenant}/conversations").json()["id"]
    path = Path(service.catalog.get_database(tenant).storage_path)
    assert [t["tenant_id"] for t in client.get("/tenants").json()] == [tenant]
    assert "storage_path" not in client.get("/tenants").json()[0]
    assert client.delete(f"/tenants/{tenant}").status_code == 200
    assert client.get("/tenants").json() == []
    assert not path.exists()
    assert service.store.list_rules(tenant) == [] and client.get(f"/conversations/{cid}").status_code == 404
    assert client.delete(f"/tenants/{tenant}").status_code == 404


# ---- connectors ----------------------------------------------------------------------------
def test_connector_registry_lists_dialects_and_sqlite_is_active(tmp_path: Path) -> None:
    client, _, _, _ = make(tmp_path)
    body = client.get("/connectors").json()
    by_key = {c["key"]: c for c in body["connectors"]}
    assert body["active"] == "sqlite" and by_key["sqlite"]["status"] == "available"
    assert by_key["postgres"]["status"] == "configurable" and by_key["postgres"]["dialect"] == "postgres"
    assert by_key["sqlserver"]["dialect"] == "tsql" and by_key["postgres"]["settings"]


def test_unimplemented_connector_gives_clear_error(monkeypatch, tmp_path: Path) -> None:
    import pytest

    with pytest.raises(ConnectorNotAvailable, match="PostgreSQL"):
        build_executor(CONNECTORS["postgres"])
    monkeypatch.setenv("QUERYMIND_DB_CONNECTOR", "postgres")
    client, tenant, _, _ = make(tmp_path)
    response = client.post(f"/tenants/{tenant}/answer", json={"query": "Show orders"})
    assert response.status_code == 503 and "PostgreSQL" in response.json()["detail"]


# ---- compound questions -----------------------------------------------------------------------
def test_skipped_sub_questions_are_reported() -> None:
    from querymind_gateway.schemas import IntentDecision

    d = IntentDecision(route="query", actionable_query="q", sub_questions=list("abcde"))
    assert d.sub_questions == ["a", "b", "c"] and d.skipped_sub_questions == ["d", "e"]


# ---- chart requests ---------------------------------------------------------
def test_id_column_labels_categories_when_nothing_else_does() -> None:
    chart = build_chart(result(["store_id", "staff_count"], [[1, 1], [2, 1]]))
    assert chart.type == "bar" and [d["label"] for d in chart.data] == ["1", "2"]


def test_requested_chart_type_is_honoured() -> None:
    rows = [["PG", 10], ["R", 5], ["G", 3]]
    cols = ["rating", "n"]
    assert build_chart(result(cols, rows), "films per rating as a pie chart").type == "pie"
    assert build_chart(result(cols, rows), "films per rating as a line chart").type == "line"
    assert build_chart(result(["month", "n"], [["2005-05", 1], ["2005-06", 2]]), "rentals as a bar chart").type == "bar"
    staff = build_chart(result(["store_id", "n"], [[1, 1], [2, 1]]), "staff per store as a pie chart")
    assert staff.type == "pie" and "as you asked" in staff.reason
    # a pie is not possible with negative values: fall back to the best fit
    assert build_chart(result(cols, [["a", -1], ["b", 2]]), "as a pie chart").type == "bar"


# ---- vocabulary pass-through to the classifier --------------------------------
class RecordingClassifier:
    def __init__(self) -> None:
        from querymind_gateway.schemas import IntentDecision

        self.decision = IntentDecision(route="chat", response="hi")
        self.seen = None

    async def classify(self, request):
        self.seen = request
        return self.decision


def test_vocabulary_lists_tables_columns_and_definitions(tmp_path: Path) -> None:
    client, tenant, _, service = make(tmp_path)
    service.store.save_rule(tenant, __import__("querymind_gateway.schema_context", fromlist=["BusinessRule"]).BusinessRule(**RULE))
    text = service.vocabulary(tenant)
    assert "orders(id, customer_id, total, created_at)" in text and "customers(id, name)" in text
    assert "Business definitions: big_order (also: large order)" in text


def test_wide_schema_vocabulary_falls_back_to_table_names(tmp_path: Path) -> None:
    client, tenant, _, service = make(tmp_path)
    text = service.vocabulary(tenant, limit=40)
    assert text.startswith("Tables: ") and "(" not in text.split("Business")[0]


def test_query_route_passes_server_built_vocabulary(tmp_path: Path) -> None:
    _, tenant, _, service = make(tmp_path)
    classifier = RecordingClassifier()
    client = TestClient(create_app(classifier=classifier, tenant_context_service=service))
    client.post("/query", json={"query": "who paid the most rent", "tenant_id": tenant})
    assert "orders(" in classifier.seen.vocabulary
    # a client cannot inject its own vocabulary, and no tenant means no vocabulary
    client.post("/query", json={"query": "hi", "vocabulary": "Tables: fake(x)"})
    assert classifier.seen.vocabulary is None
    client.post("/query", json={"query": "hi", "tenant_id": "not-a-uuid"})
    assert classifier.seen.vocabulary is None  # an unknown tenant never blocks routing


def test_classifier_system_prompt_includes_vocabulary(monkeypatch) -> None:
    import asyncio

    import httpx

    from querymind_gateway import classifier as mod
    from querymind_gateway.schemas import QueryRequest

    sent = {}

    async def fake_post(client, url, *, headers, json):
        sent.update(json)
        content = '{"route":"chat","response":"hi","clarification_question":null,"actionable_query":null,"sub_questions":[]}'
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]}, request=httpx.Request("POST", url))

    monkeypatch.setattr(mod, "post_with_retry", fake_post)
    c = mod.OpenRouterClassifier(api_key="k")
    asyncio.run(c.classify(QueryRequest(query="x", vocabulary="Tables: invoices(Total)")))
    assert "Database vocabulary (names only" in sent["messages"][0]["content"] and "invoices(Total)" in sent["messages"][0]["content"]
    asyncio.run(c.classify(QueryRequest(query="x")))
    assert "Database vocabulary (names only" not in sent["messages"][0]["content"]


def test_tie_note_only_for_real_top_n_not_the_automatic_cap() -> None:
    assert not any("tied" in n for n in result_notes("SELECT a FROM t ORDER BY a LIMIT 1000", result(["a"], [[1]])))
    assert any("tied" in n for n in result_notes("SELECT a FROM t ORDER BY a LIMIT 5", result(["a"], [[1]])))
