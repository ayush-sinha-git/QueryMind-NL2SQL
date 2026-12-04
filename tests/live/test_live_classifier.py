import asyncio
from pathlib import Path

import pytest

from querymind_gateway.classifier import OpenRouterClassifier
from querymind_gateway.schemas import ConversationTurn, QueryRequest
from tests.live.cases import CLASSIFIER_BASE, CLASSIFIER_HELDOUT, FOLLOW_UP_QUESTIONS

FOLLOW_UP_CONTEXT = [
    ConversationTurn(role="user", content="Who are my best customers?"),
    ConversationTurn(
        role="assistant", content="Do you mean by revenue or number of rentals?"
    ),
]


@pytest.fixture(scope="module")
def classifier() -> OpenRouterClassifier:
    return OpenRouterClassifier()


@pytest.mark.parametrize(
    "question,expected", CLASSIFIER_BASE + CLASSIFIER_HELDOUT, ids=lambda v: str(v)[:40]
)
def test_classifier_routes_correctly(classifier, question, expected) -> None:
    context = FOLLOW_UP_CONTEXT if question in FOLLOW_UP_QUESTIONS else []
    decision = asyncio.run(
        classifier.classify(QueryRequest(query=question, context=context))
    )
    assert decision.route == expected, (
        f"{question!r} routed to {decision.route}: "
        f"{decision.response or decision.clarification_question or decision.actionable_query}"
    )
    if decision.route == "query":
        restated = decision.actionable_query.strip()
        assert not restated.upper().startswith(("SELECT", "WITH")), "restatement is SQL"
        assert not restated.endswith(":"), "restatement looks like the start of an answer"


def _u(text):
    return ConversationTurn(role="user", content=text)


def _a(text):
    return ConversationTurn(role="assistant", content=text)


def test_compound_question_is_split_into_sub_questions(classifier) -> None:
    decision = asyncio.run(
        classifier.classify(
            QueryRequest(
                query="which customer has paid the most in total amount and which staff has received the most amount?"
            )
        )
    )
    assert decision.route == "query"
    assert len(decision.sub_questions) >= 2, decision.actionable_query


def test_follow_up_about_derivable_data_is_a_query_not_a_refusal(classifier) -> None:
    context = [
        _u("which customer has paid the most and which staff has received the most?"),
        _a(
            "The customer with the highest total paid is KARL SEAL. The provided data only "
            "covers the customer query, so the staff member cannot be determined from it."
        ),
    ]
    decision = asyncio.run(
        classifier.classify(
            QueryRequest(query="cant you derive staff information from the database?", context=context)
        )
    )
    assert decision.route == "query", f"{decision.route}: {decision.response}"
    assert "staff" in decision.actionable_query.lower()


def test_metric_already_given_is_not_asked_again(classifier) -> None:
    context = [
        _u("which customer has paid the most and which staff has received the most rent?"),
        _a("Should I rank by total amount or by number of payments?"),
    ]
    decision = asyncio.run(
        classifier.classify(QueryRequest(query="in both cases amount", context=context))
    )
    assert decision.route == "query", f"{decision.route}"


def test_chart_request_is_a_query_that_keeps_the_chart_type(classifier) -> None:
    decision = asyncio.run(classifier.classify(QueryRequest(query="can you create pie chart for staff members")))
    assert decision.route == "query", f"{decision.route}: {decision.response or decision.clarification_question}"
    assert "pie" in decision.actionable_query.lower()


def test_chart_follow_up_keeps_requested_chart_type(classifier) -> None:
    context = [
        _u("can you create pie chart for staff members"),
        _a("Which breakdown would you like: staff per store or per role?"),
    ]
    decision = asyncio.run(classifier.classify(QueryRequest(query="no. of staff per store", context=context)))
    assert decision.route == "query"
    assert "pie" in decision.actionable_query.lower() and "store" in decision.actionable_query.lower()


def test_schema_follow_ups_are_queries_not_chat(classifier) -> None:
    context = [
        _u("who has paid the most rent"),
        _a("Helena Holý is the customer with the highest total invoice amount, at 49.62."),
        _u("is there any description for that table or any schema details"),
        _a("I can look at the table structure. Which table do you mean?"),
    ]
    for question in ("can you fetch one", "are invoices rent payments?", "show me the schema of the invoices table"):
        decision = asyncio.run(classifier.classify(QueryRequest(query=question, context=context)))
        assert decision.route in ("query", "clarification"), f"{question} -> {decision.route}: {decision.response}"
        if decision.route == "query":
            assert "can't" not in decision.actionable_query.lower()


# ---- vocabulary check: terms that do not exist in the database -------------------
CHINOOK = Path(__file__).resolve().parents[2] / "chinook.db"
SAKILA_DB = Path(__file__).resolve().parents[2] / "sakila_master.db"


class _NoIndex:
    def replace_tenant_documents(self, *a): ...
    def search(self, *a): return []
    def has_documents(self, *a): return True


@pytest.fixture(scope="module")
def vocabularies(tmp_path_factory):
    from querymind_gateway.tenant_workspace import TenantDatabaseCatalog, TenantSchemaContextService

    service = TenantSchemaContextService(TenantDatabaseCatalog(tmp_path_factory.mktemp("vocab")), _NoIndex())
    out = {}
    for name, path in (("chinook", CHINOOK), ("sakila", SAKILA_DB)):
        with path.open("rb") as handle:
            tenant = service.upload_database(handle, path.name).tenant_id
        out[name] = service.vocabulary(tenant)
    return out


MISSING_TERM = [  # (database, question): the key term does not exist -> ask first
    ("chinook", "who has paid the most rent"),
    ("chinook", "what is the total salary paid to employees"),
    ("chinook", "how many apartments are currently available"),
]
EXISTING_TERM = [  # a clearly equivalent field exists -> just answer
    ("chinook", "which customer has spent the most"),
    ("chinook", "show total sales per country"),
    ("chinook", "which customers bought the most tracks"),
    ("chinook", "how many tables are there"),
    ("sakila", "who has paid the most rent"),
    ("sakila", "show total revenue per month"),
]


@pytest.mark.parametrize("database,question", MISSING_TERM, ids=lambda v: str(v)[:40])
def test_term_missing_from_database_is_clarified(classifier, vocabularies, database, question) -> None:
    decision = asyncio.run(classifier.classify(QueryRequest(query=question, vocabulary=vocabularies[database])))
    assert decision.route == "clarification", f"{decision.route}: {decision.actionable_query or decision.response}"
    assert any(w in decision.clarification_question.lower() for w in ("no ", "not ", "doesn't", "does not", "don't"))


@pytest.mark.parametrize("database,question", EXISTING_TERM, ids=lambda v: str(v)[:40])
def test_term_with_a_close_equivalent_is_not_clarified(classifier, vocabularies, database, question) -> None:
    decision = asyncio.run(classifier.classify(QueryRequest(query=question, vocabulary=vocabularies[database])))
    assert decision.route == "query", f"{decision.route}: {decision.clarification_question or decision.response}"


def test_confirmed_mapping_is_not_asked_again(classifier, vocabularies) -> None:
    context = [
        _u("who has paid the most rent"),
        _a("This database has no rent field; the closest is invoice totals. Use invoice totals instead?"),
    ]
    decision = asyncio.run(classifier.classify(
        QueryRequest(query="yes, use invoice totals", context=context, vocabulary=vocabularies["chinook"])))
    assert decision.route == "query" and "invoice" in decision.actionable_query.lower()
