import pytest
import json
import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

from querymind_gateway.main import create_app
from querymind_gateway.schema_context import (
    BusinessRuleSource,
    IndexDocument,
    SchemaIndexNotReady,
    VectorSearchHit,
)
from querymind_gateway.sql_generation import (
    FewShotExampleSource,
    OpenRouterSQLGenerator,
    SQLGenerationError,
    SQLiteSQLValidator,
)
from querymind_gateway.tenant_workspace import (
    TenantDatabaseCatalog,
    TenantSchemaContextService,
)


class FakeTenantVectorIndex:
    def __init__(self) -> None:
        self.documents: dict[str, list[IndexDocument]] = {}

    def replace_tenant_documents(
        self, tenant_id: str, documents: list[IndexDocument]
    ) -> None:
        self.documents[tenant_id] = documents

    def search(
        self, tenant_id: str, query: str, kind: str, limit: int
    ) -> list[VectorSearchHit]:
        terms = set(query.casefold().split())
        ranked = []
        for document in self.documents.get(tenant_id, []):
            if document.metadata["kind"] != kind:
                continue
            score = sum(term in document.text.casefold() for term in terms)
            if score:
                ranked.append(
                    (
                        score,
                        VectorSearchHit(
                            {**document.metadata, "tenant_id": tenant_id}
                        ),
                    )
                )
        ranked.sort(key=lambda hit: hit[0], reverse=True)
        return [hit for _, hit in ranked[:limit]]

    def has_documents(self, tenant_id: str) -> bool:
        return bool(self.documents.get(tenant_id))


class FakeSQLModel:
    def __init__(self, sql: str) -> None:
        self.sql = sql
        self.prompt = ""

    async def generate(self, prompt: str) -> str:
        self.prompt = prompt
        return self.sql


def create_database(path: Path, table_name: str = "orders") -> None:
    with sqlite3.connect(path) as connection:
        if table_name == "orders":
            connection.executescript(
                """
                CREATE TABLE customers (
                    id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL
                );
                CREATE TABLE orders (
                    id INTEGER PRIMARY KEY,
                    customer_id INTEGER NOT NULL REFERENCES customers(id),
                    total REAL NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
        else:
            connection.execute(
                f"CREATE TABLE {table_name} (id INTEGER PRIMARY KEY, title TEXT)"
            )


def create_service(tmp_path: Path) -> TenantSchemaContextService:
    return TenantSchemaContextService(
        TenantDatabaseCatalog(tmp_path / "workspace"),
        FakeTenantVectorIndex(),
    )


def upload_database(service: TenantSchemaContextService, path: Path) -> str:
    with path.open("rb") as database_file:
        result = service.upload_database(database_file, path.name)
    return result.tenant_id


def test_generates_sql_for_workspace_database_without_row_tenant_filter(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "live.sqlite"
    create_database(database_path)
    service = create_service(tmp_path)
    tenant_id = upload_database(service, database_path)
    service.refresh(tenant_id)
    model = FakeSQLModel(
        "SELECT o.id, o.total FROM orders AS o "
        "ORDER BY o.created_at DESC LIMIT 10"
    )
    generator = OpenRouterSQLGenerator(model=model, examples=FewShotExampleSource())
    client = TestClient(
        create_app(sql_generator=generator, tenant_context_service=service)
    )

    response = client.post(
        f"/tenants/{tenant_id}/sql/generate",
        json={"query": "Show recent orders"},
    )

    assert response.status_code == 200
    result = response.json()
    assert result["dialect"] == "sqlite"
    assert result["database_id"] == tenant_id
    assert result["sql"] == model.sql
    assert result["parameters"] == {}
    assert "tenant_id" not in model.prompt
    assert "recent_rentals" not in result["examples_used"]


def test_sql_validation_rejects_tables_outside_selected_database(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "live.sqlite"
    create_database(database_path)
    service = create_service(tmp_path)
    tenant_id = upload_database(service, database_path)
    service.refresh(tenant_id)
    schema = service.build_context(tenant_id, "orders", 5)

    try:
        SQLiteSQLValidator(database_path).validate(
            "SELECT id FROM events", schema
        )
    except SQLGenerationError as exc:
        assert "outside the retrieved schema" in str(exc)
    else:
        raise AssertionError("query against an unknown table should be rejected")


def test_workspace_upload_and_index_are_isolated_between_databases(
    tmp_path: Path,
) -> None:
    orders_db = tmp_path / "orders.sqlite"
    events_db = tmp_path / "events.sqlite"
    create_database(orders_db, "orders")
    create_database(events_db, "events")
    service = create_service(tmp_path)
    orders_tenant = upload_database(service, orders_db)
    events_tenant = upload_database(service, events_db)

    service.refresh(orders_tenant)
    service.refresh(events_tenant)
    orders_context = service.build_context(orders_tenant, "orders", 5)
    events_context = service.build_context(events_tenant, "events", 5)

    assert orders_tenant != events_tenant
    assert {table.name for table in orders_context.tables} == {"orders", "customers"}
    assert {table.name for table in events_context.tables} == {"events"}
    assert all(table.database_id == orders_tenant for table in orders_context.tables)


def test_workspace_context_retrieves_exact_business_rule(tmp_path: Path) -> None:
    database_path = tmp_path / "live.sqlite"
    create_database(database_path)
    rules_path = tmp_path / "business_rules.json"
    rules_path.write_text(
        json.dumps(
            [
                {
                    "name": "customer_churn",
                    "description": "A customer is churned after 90 inactive days.",
                    "sql_expression": "last_active_at < date('now', '-90 days')",
                    "tables": ["customers"],
                    "synonyms": ["churned"],
                }
            ]
        ),
        encoding="utf-8",
    )
    service = TenantSchemaContextService(
        TenantDatabaseCatalog(tmp_path / "workspace"),
        FakeTenantVectorIndex(),
        BusinessRuleSource(rules_path),
    )
    tenant_id = upload_database(service, database_path)

    service.refresh(tenant_id)
    context = service.build_context(tenant_id, "churned customers", 5)

    assert [rule.name for rule in context.business_rules] == ["customer_churn"]
    assert context.business_rules[0].sql_expression == (
        "last_active_at < date('now', '-90 days')"
    )


def test_reupload_invalidates_index_until_refresh_and_preserves_workspace(
    tmp_path: Path,
) -> None:
    first_db = tmp_path / "first.sqlite"
    second_db = tmp_path / "second.sqlite"
    create_database(first_db, "orders")
    create_database(second_db, "events")
    service = create_service(tmp_path)
    tenant_id = upload_database(service, first_db)
    service.refresh(tenant_id)

    with second_db.open("rb") as database_file:
        replacement = service.upload_database(database_file, second_db.name, tenant_id)

    assert replacement.tenant_id == tenant_id
    try:
        service.build_context(tenant_id, "events", 5)
    except SchemaIndexNotReady as exc:
        assert "refresh this tenant's schema index" in str(exc)
    else:
        raise AssertionError("re-upload must invalidate the previous schema index")

    service.refresh(tenant_id)
    context = service.build_context(tenant_id, "events", 5)
    assert [table.name for table in context.tables] == ["events"]


def test_upload_endpoint_generates_and_returns_workspace_id(tmp_path: Path) -> None:
    database_path = tmp_path / "upload.sqlite"
    create_database(database_path)
    service = create_service(tmp_path)
    client = TestClient(create_app(tenant_context_service=service))

    response = client.post(
        "/databases/upload",
        files={
            "file": (
                database_path.name,
                database_path.read_bytes(),
                "application/octet-stream",
            )
        },
    )

    assert response.status_code == 200
    assert response.json()["tenant_id"]
    assert response.json()["indexed"] is False


def test_upload_endpoint_rejects_non_sqlite_file(tmp_path: Path) -> None:
    client = TestClient(create_app(tenant_context_service=create_service(tmp_path)))

    response = client.post(
        "/databases/upload",
        files={"file": ("notes.txt", b"not a database", "text/plain")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "The uploaded file is not a SQLite database"


def test_prompt_includes_current_date() -> None:
    import json
    from datetime import date

    from querymind_gateway.schema_context import SchemaContextResponse, SchemaRetrievalMetadata
    from querymind_gateway.sql_generation import SQLGenerationRequest

    generator = OpenRouterSQLGenerator(model=FakeSQLModel("SELECT 1"))
    schema = SchemaContextResponse(
        question="q", tables=[], relationships=[], business_rules=[],
        retrieval=SchemaRetrievalMetadata(
            matched_tables=[], related_tables=[], matched_business_rules=[]
        ),
    )
    prompt = generator._build_prompt(SQLGenerationRequest(query="q"), schema, [])
    assert json.loads(prompt)["current_date"] == date.today().isoformat()


def test_empty_schema_context_fails_fast_without_calling_model(tmp_path: Path) -> None:
    import asyncio

    import pytest

    from querymind_gateway.schema_context import SchemaContextResponse, SchemaRetrievalMetadata
    from querymind_gateway.sql_generation import NoRelevantSchemaError, SQLGenerationRequest

    model = FakeSQLModel("SELECT 1")
    generator = OpenRouterSQLGenerator(model=model)
    empty = SchemaContextResponse(
        question="q", tables=[], relationships=[], business_rules=[],
        retrieval=SchemaRetrievalMetadata(
            matched_tables=[], related_tables=[], matched_business_rules=[]
        ),
        tenant_id="t", database_id="d",
    )
    with pytest.raises(NoRelevantSchemaError):
        asyncio.run(generator.generate(SQLGenerationRequest(query="q"), empty, tmp_path / "x.db"))
    assert model.prompt == ""


def test_validator_allows_sqlite_master_but_rejects_other_unknown_tables(tmp_path: Path) -> None:
    from querymind_gateway.schema_context import SQLiteSchemaSource

    database_path = tmp_path / "live.sqlite"
    create_database(database_path)
    tables, fks = SQLiteSchemaSource(database_path).fetch()
    from querymind_gateway.schema_context import SchemaContextResponse, SchemaRetrievalMetadata

    schema = SchemaContextResponse(
        question="q", tables=tables, relationships=fks, business_rules=[],
        retrieval=SchemaRetrievalMetadata(
            matched_tables=[], related_tables=[], matched_business_rules=[]
        ),
    )
    validator = SQLiteSQLValidator(database_path)

    ok = validator.validate("SELECT COUNT(*) FROM sqlite_master WHERE type = 'table'", schema)
    assert "sqlite_master" in ok
    with pytest.raises(SQLGenerationError):
        validator.validate("SELECT * FROM secrets", schema)
    with pytest.raises(SQLGenerationError):
        validator.validate("DELETE FROM sqlite_master", schema)


def test_validator_allows_structure_functions_only(tmp_path: Path) -> None:
    from querymind_gateway.schema_context import (
        SchemaContextResponse,
        SchemaRetrievalMetadata,
        SQLiteSchemaSource,
    )

    database_path = tmp_path / "live.sqlite"
    create_database(database_path)
    tables, fks = SQLiteSchemaSource(database_path).fetch()
    schema = SchemaContextResponse(
        question="q", tables=tables, relationships=fks, business_rules=[],
        retrieval=SchemaRetrievalMetadata(
            matched_tables=[], related_tables=[], matched_business_rules=[]
        ),
    )
    validator = SQLiteSQLValidator(database_path)

    validator.validate("SELECT name FROM pragma_table_info('orders')", schema)
    validator.validate(
        "SELECT m.name, p.name FROM sqlite_master AS m "
        "JOIN pragma_table_info(m.name) AS p WHERE m.type = 'table'",
        schema,
    )
    validator.validate("SELECT * FROM pragma_foreign_key_list('orders')", schema)
    with pytest.raises(SQLGenerationError, match="outside the retrieved schema"):
        validator.validate("SELECT * FROM json_each('[1]')", schema)


class OneTableVectorIndex(FakeTenantVectorIndex):
    """Retrieval that only ever surfaces a single table, like a narrow top-k."""

    def search(self, tenant_id, query, kind, limit):
        hits = []
        for document in self.documents.get(tenant_id, []):
            if document.metadata["kind"] == kind == "table" and document.metadata["table_name"] == "orders":
                hits.append(VectorSearchHit({**document.metadata, "tenant_id": tenant_id}, distance=0.1))
        return hits[:limit]


def test_all_table_questions_get_the_whole_schema(tmp_path: Path) -> None:
    database_path = tmp_path / "live.sqlite"
    create_database(database_path)
    with sqlite3.connect(database_path) as connection:  # unrelated, no foreign key
        connection.execute("CREATE TABLE audit_log (id INTEGER PRIMARY KEY, note TEXT)")
    service = TenantSchemaContextService(
        TenantDatabaseCatalog(tmp_path / "workspace"), OneTableVectorIndex()
    )
    tenant_id = upload_database(service, database_path)
    service.refresh(tenant_id)

    narrow = service.build_context(tenant_id, "total of recent orders", 5)
    broad = service.build_context(tenant_id, "How many rows are in each table?", 5)

    assert {t.name for t in narrow.tables} == {"orders", "customers"}  # match + FK neighbour
    assert {t.name for t in broad.tables} == {"orders", "customers", "audit_log"}
    assert broad.retrieval.matched_tables == ["orders"]
    assert "audit_log" in broad.retrieval.related_tables
