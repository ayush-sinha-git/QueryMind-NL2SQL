from fastapi.testclient import TestClient

from querymind_gateway.classifier import (
    ClassifierConfigurationError,
    IntentClassifier,
)
from querymind_gateway.main import create_app
from querymind_gateway.schemas import IntentDecision, QueryRequest


class FakeClassifier:
    def __init__(self, decision: IntentDecision) -> None:
        self.decision = decision
        self.last_request: QueryRequest | None = None

    async def classify(self, request: QueryRequest) -> IntentDecision:
        self.last_request = request
        return self.decision


def test_routes_greeting_to_standard_chat_response() -> None:
    classifier = FakeClassifier(IntentDecision(route="chat", response="Hi! How can I help?"))
    client = TestClient(create_app(classifier))

    response = client.post("/query", json={"query": "Hello"})

    assert response.status_code == 200
    assert response.json() == {
        "route": "chat",
        "response": "Hi! How can I help?",
    }


def test_returns_clarification_and_passes_conversation_context() -> None:
    classifier = FakeClassifier(
        IntentDecision(
            route="clarification",
            clarification_question="Which month should I use?",
        )
    )
    client = TestClient(create_app(classifier))

    response = client.post(
        "/query",
        json={
            "query": "Show me sales",
            "context": [
                {"role": "user", "content": "I want a report."},
                {
                    "role": "assistant",
                    "content": "What would you like the report to show?",
                },
            ],
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "route": "clarification",
        "clarification_question": "Which month should I use?",
    }
    assert classifier.last_request is not None
    assert len(classifier.last_request.context) == 2


def test_returns_clean_actionable_query() -> None:
    classifier = FakeClassifier(
        IntentDecision(
            route="query",
            actionable_query="List total sales by region for the previous calendar month.",
        )
    )
    client = TestClient(create_app(classifier))

    response = client.post("/query", json={"query": "Sales by region last month"})

    assert response.status_code == 200
    assert response.json() == {
        "route": "query",
        "actionable_query": "List total sales by region for the previous calendar month.",
        "sub_questions": [],
        "skipped_sub_questions": [],
    }


def test_rejects_blank_query() -> None:
    client = TestClient(create_app(FakeClassifier(IntentDecision(
        route="chat", response="Hi!"
    ))))

    response = client.post("/query", json={"query": "   "})

    assert response.status_code == 422


def test_missing_api_key_is_reported_as_service_unavailable() -> None:
    classifier = _UnconfiguredClassifier()
    client = TestClient(create_app(classifier))

    response = client.post("/query", json={"query": "Show sales"})

    assert response.status_code == 503
    assert response.json()["detail"] == "OPENROUTER_API_KEY is required to classify requests"


def test_demo_ui_is_served_at_root() -> None:
    client = TestClient(create_app(FakeClassifier(
        IntentDecision(route="chat", response="Hi!")
    )))

    response = client.get("/")

    assert response.status_code == 200
    assert "QueryMind" in response.text
    assert "query-form" in response.text
    assert "upload-database" in response.text
    assert "workspace-id" in response.text


class _UnconfiguredClassifier:
    async def classify(self, request: QueryRequest) -> IntentDecision:
        raise ClassifierConfigurationError(
            "OPENROUTER_API_KEY is required to classify requests"
        )


def test_routes_write_request_to_refusal() -> None:
    classifier = FakeClassifier(
        IntentDecision(route="refusal", response="I'm read-only, so I can't delete data.")
    )
    client = TestClient(create_app(classifier=classifier))
    response = client.post("/query", json={"query": "Delete all customers"})
    assert response.status_code == 200
    assert response.json() == {
        "route": "refusal",
        "response": "I'm read-only, so I can't delete data.",
    }


def test_refusal_requires_message() -> None:
    import pytest

    with pytest.raises(ValueError):
        IntentDecision(route="refusal")


def test_demo_ui_is_served_and_wired_to_answer_endpoint() -> None:
    client = TestClient(create_app(classifier=FakeClassifier(IntentDecision(route="chat", response="Hi"))))
    page = client.get("/")
    assert page.status_code == 200
    html = page.text
    for marker in ("/answer", "renderChart", "addAnswerMessage", "SQL used", "refusal"):
        assert marker in html, marker


def test_demo_ui_javascript_has_valid_syntax(tmp_path) -> None:
    import re
    import shutil
    import subprocess

    import pytest

    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    page = TestClient(
        create_app(classifier=FakeClassifier(IntentDecision(route="chat", response="Hi")))
    ).get("/")
    script = re.search(r"<script>(.*)</script>", page.text, re.S).group(1)
    path = tmp_path / "ui.js"
    path.write_text(script)
    check = subprocess.run([node, "--check", str(path)], capture_output=True, text=True)
    assert check.returncode == 0, check.stderr


def test_demo_ui_has_upload_panel_and_tenant_field_without_draft_sql() -> None:
    client = TestClient(create_app(classifier=FakeClassifier(IntentDecision(route="chat", response="Hi"))))
    html = client.get("/").text
    # removed: the standalone SQL drafting panel and the old schema explorer controls
    for removed in ("Draft SQL from a data question", "sql-panel", "generate-sql", "build-context", "refresh-schema"):
        assert removed not in html, removed
    # added: upload-and-get-tenant-id panel, tenant field in the composer, new chat on change
    assert "Upload your database" in html
    assert 'id="tenant-card"' in html and 'id="copy-tenant"' in html
    composer = html[html.index('id="query-form"'):]
    assert 'id="workspace-id"' in composer.split("</form>")[0]
    assert "syncTenant" in html and 'addEventListener("change", syncTenant)' in html


def test_demo_ui_offers_new_or_replace_upload_modes() -> None:
    client = TestClient(create_app(classifier=FakeClassifier(IntentDecision(route="chat", response="Hi"))))
    html = client.get("/").text
    assert "Create a new tenant ID" in html
    assert "Replace the database of an existing tenant ID" in html
    assert 'id="replace-tenant-id"' in html
    assert 'formData.append("tenant_id", replaceId)' in html


def test_sub_questions_are_passed_through_and_normalized() -> None:
    decision = IntentDecision(
        route="query",
        actionable_query="Who paid the most, and which staff received the most?",
        sub_questions=[" Who paid the most? ", "Which staff received the most?", "  "],
    )
    assert decision.sub_questions == ["Who paid the most?", "Which staff received the most?"]
    client = TestClient(create_app(classifier=FakeClassifier(decision)))
    body = client.post("/query", json={"query": "x"}).json()
    assert body["sub_questions"] == decision.sub_questions


def test_single_or_non_query_sub_questions_are_dropped() -> None:
    one = IntentDecision(route="query", actionable_query="q", sub_questions=["only one"])
    chat = IntentDecision(route="chat", response="hi", sub_questions=["a", "b"])
    assert one.sub_questions == [] and chat.sub_questions == []
    many = IntentDecision(route="query", actionable_query="q", sub_questions=list("abcde"))
    assert many.sub_questions == ["a", "b", "c"]


def test_demo_ui_answers_each_sub_question_separately() -> None:
    client = TestClient(create_app(classifier=FakeClassifier(IntentDecision(route="chat", response="Hi"))))
    html = client.get("/").text
    assert "result.sub_questions" in html and "answer-heading" in html


def test_demo_ui_has_product_features() -> None:
    client = TestClient(create_app(classifier=FakeClassifier(IntentDecision(route="chat", response="Hi"))))
    html = client.get("/").text
    for marker in (
        "/answer/stream",  # staged progress
        "Export CSV", "csvOf",  # export
        "Save as approved query", "approved-queries",
        "Business definitions", "/rules/import",
        "How this was computed", "How QueryMind got here",  # method + trace
        "skipped_sub_questions", "Promise.all",  # parallel sub-questions
        "previous_question",  # follow-up refinement
        "connector-select", "/connectors",
        "Workspaces", "upload-progress",
        "Enterprise deployments use the client",  # auth disclaimer
        "pieChart", "kpi",  # chart types
    ):
        assert marker in html, marker
    assert "/conversations/" in html and "?c=" in html or 'searchParams.set("c"' in html
