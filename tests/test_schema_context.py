import json
import re
import sqlite3
from pathlib import Path

from querymind_gateway.schema_context import (
    BusinessRuleSource,
    IndexDocument,
    SchemaContextBuilder,
    SchemaContextRequest,
    SQLiteSchemaSource,
    VectorSearchHit,
)


class FakeVectorIndex:
    def __init__(self) -> None:
        self.documents: list[IndexDocument] = []

    def replace_documents(self, documents: list[IndexDocument]) -> None:
        self.documents = documents

    def search(self, query: str, kind: str, limit: int) -> list[VectorSearchHit]:
        terms = set(re.findall(r"[a-z0-9_]+", query.casefold()))
        ranked = []
        for document in self.documents:
            if document.metadata["kind"] != kind:
                continue
            document_terms = set(
                re.findall(r"[a-z0-9_]+", document.text.casefold())
            )
            score = len(terms & document_terms)
            if score:
                ranked.append((score, VectorSearchHit(document.metadata)))
        ranked.sort(key=lambda result: result[0], reverse=True)
        return [hit for _, hit in ranked[:limit]]


def create_database(path: Path) -> None:
    with sqlite3.connect(path) as connection:
        connection.executescript(
            """
            CREATE TABLE customers (
                id INTEGER PRIMARY KEY,
                email TEXT NOT NULL,
                last_active_at TEXT
            );
            CREATE TABLE orders (
                id INTEGER PRIMARY KEY,
                customer_id INTEGER NOT NULL,
                total REAL NOT NULL,
                FOREIGN KEY (customer_id) REFERENCES customers(id)
            );
            """
        )


def test_sqlite_source_fetches_columns_types_and_foreign_keys(tmp_path: Path) -> None:
    database_path = tmp_path / "live.sqlite"
    create_database(database_path)

    tables, relationships = SQLiteSchemaSource(database_path).fetch()

    customers = next(table for table in tables if table.name == "customers")
    email = next(column for column in customers.columns if column.name == "email")
    assert email.data_type == "TEXT"
    assert email.nullable is False
    assert any(column.name == "id" and column.primary_key for column in customers.columns)
    assert relationships[0].model_dump() == {
        "from_table": "orders",
        "from_column": "customer_id",
        "to_table": "customers",
        "to_column": "id",
    }


def test_context_builder_retrieves_business_rule_and_related_tables(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "live.sqlite"
    create_database(database_path)
    rules_path = tmp_path / "business_rules.json"
    rules_path.write_text(
        json.dumps(
            [
                {
                    "name": "churned_customer",
                    "description": "A customer is churned after 90 days without activity.",
                    "sql_expression": "last_active_at < date('now', '-90 days')",
                    "tables": ["customers"],
                    "synonyms": ["inactive customer", "churned"],
                }
            ]
        ),
        encoding="utf-8",
    )
    builder = SchemaContextBuilder(
        SQLiteSchemaSource(database_path),
        BusinessRuleSource(rules_path),
        FakeVectorIndex(),
    )
    builder.refresh()

    context = builder.build_context(
        SchemaContextRequest(question="show churned customers")
    )

    assert [table.name for table in context.tables] == ["customers", "orders"]
    assert context.relationships[0].from_column == "customer_id"
    assert context.business_rules[0].sql_expression == (
        "last_active_at < date('now', '-90 days')"
    )
    assert context.retrieval.matched_business_rules == ["churned_customer"]


import pytest

from querymind_gateway.schema_context import wants_all_tables


@pytest.mark.parametrize(
    "question",
    [
        "How many rows are in each table?",
        "Show the row count of every table",
        "List columns for all tables",
        "How many records per table?",
        "count rows in all the tables",
        "Summarize the entire database",
        "database-wide row counts",
    ],
)
def test_wants_all_tables_detects_whole_schema_questions(question: str) -> None:
    assert wants_all_tables(question)


@pytest.mark.parametrize(
    "question",
    [
        "How many customers are there?",
        "Show total payments per customer",
        "How many tables are there?",
        "Which customers rented the most films?",
        "List the rental table columns",
    ],
)
def test_wants_all_tables_ignores_ordinary_questions(question: str) -> None:
    assert not wants_all_tables(question)
