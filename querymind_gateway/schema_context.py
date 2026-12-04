"""Schema discovery and retrieval-based context building.

Pipeline role: turns a database into the small slice of schema the SQL model
sees for one question.
  1. SQLiteSchemaSource reads tables, columns and foreign keys (read-only).
  2. Tables, relationships and business rules become short text documents that
     are embedded (local MiniLM) into a Chroma collection.
  3. For a question, the nearest documents are retrieved per kind, filtered by a
     cosine-distance cutoff, then expanded along foreign keys so the model gets
     join paths, not isolated tables. Questions that span every table get the whole
     schema instead (wants_all_tables).
Only metadata is indexed; row values never enter the vector store. The
multi-tenant variant used by the API lives in tenant_workspace.py and reuses these
models; SchemaContextBuilder is the single-database original.
"""

import json
import re
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class SchemaContextError(Exception):
    """Base error for schema discovery and retrieval failures."""


class SchemaConfigurationError(SchemaContextError):
    """Raised when required schema configuration is missing."""


class SchemaDataError(SchemaContextError):
    """Raised when the SQLite schema or business-rule registry is invalid."""


class SchemaIndexNotReady(SchemaContextError):
    """Raised when context is requested before indexing."""


# Retrieval hits farther than this cosine distance are ignored. A deliberately
# plain cutoff: if nothing is close enough the question gets no tables and the
# API answers "no matching tables" instead of guessing.
MAX_COSINE_DISTANCE = 0.75
# Databases up to this many tables get their whole schema in context when the
# question is about all of them ("rows in each table"); larger ones keep top-k.
MAX_ALL_TABLES = 60

_ALL_TABLES_PATTERNS = [
    re.compile(r"\b(?:each|every|all|per)\s+(?:single\s+|of\s+)?(?:the\s+|my\s+|our\s+)?(?:\w+\s+)?tables?\b", re.I),
    re.compile(r"\b(?:whole|entire|full)\s+(?:database|schema|db)\b", re.I),
    re.compile(r"\b(?:database|schema|db)[- ]wide\b", re.I),
    re.compile(r"\bacross\s+(?:the\s+|all\s+)?(?:database|schema|tables)\b", re.I),
]


def wants_all_tables(question: str) -> bool:
    """True when the question is about every table rather than a relevant few
    (e.g. "how many rows are in each table?", "columns of all tables")."""
    return any(pattern.search(question) for pattern in _ALL_TABLES_PATTERNS)


class SchemaContextRequest(BaseModel):
    """Request for schema context: the question and how many hits to fetch per kind."""
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=8000)
    top_k: int = Field(default=5, ge=1, le=10)

    @model_validator(mode="after")
    def question_must_not_be_blank(self) -> "SchemaContextRequest":
        if not self.question.strip():
            raise ValueError("question must not be blank")
        return self


class ColumnMetadata(BaseModel):
    """One column as reported by PRAGMA table_info."""
    name: str
    data_type: str
    nullable: bool
    primary_key: bool
    default_value: str | None


class TableMetadata(BaseModel):
    """A table and its columns. database_id/name are filled in per workspace for prompts."""
    name: str
    columns: list[ColumnMetadata]
    database_id: str | None = None
    database_name: str | None = None


class ForeignKeyMapping(BaseModel):
    """A declared foreign key; to_column is None when it targets the primary key implicitly."""
    from_table: str
    from_column: str
    to_table: str
    to_column: str | None


class BusinessRule(BaseModel):
    """An approved business definition.

    sql_expression is the exact SQL the model must reuse; tables lists the tables it
    needs (pulled into context whenever the rule matches); synonyms improve retrieval.
    """
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, max_length=2000)
    sql_expression: str = Field(min_length=1, max_length=8000)
    tables: list[str] = Field(default_factory=list)
    synonyms: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def require_nonblank_fields(self) -> "BusinessRule":
        for field_name in ("name", "description", "sql_expression"):
            if not getattr(self, field_name).strip():
                raise ValueError(f"{field_name} must not be blank")
        if any(not table.strip() for table in self.tables):
            raise ValueError("tables cannot contain blank names")
        if any(not synonym.strip() for synonym in self.synonyms):
            raise ValueError("synonyms cannot contain blank values")
        return self


class SchemaRetrievalMetadata(BaseModel):
    """Why each table was included: matched by similarity, or pulled in as a related table."""
    matched_tables: list[str]
    related_tables: list[str]
    matched_business_rules: list[str]


class SchemaContextResponse(BaseModel):
    """The schema slice handed to the SQL generator for one question."""
    question: str
    tables: list[TableMetadata]
    relationships: list[ForeignKeyMapping]
    business_rules: list[BusinessRule]
    retrieval: SchemaRetrievalMetadata
    tenant_id: str | None = None
    database_id: str | None = None
    # Date ranges present in the data and workspace-approved example queries,
    # attached by the tenant service for the SQL prompt (not part of retrieval).
    data_coverage: list[str] = Field(default_factory=list)
    approved_examples: list[dict[str, str]] = Field(default_factory=list)


class SchemaRefreshResponse(BaseModel):
    """Counts returned after (re)indexing a database."""
    table_count: int
    relationship_count: int
    business_rule_count: int
    indexed_document_count: int


@dataclass(frozen=True)
class IndexDocument:
    """A text document to embed, with metadata used for filtering (kind, table/rule names)."""
    id: str
    text: str
    metadata: dict[str, str]


@dataclass(frozen=True)
class VectorSearchHit:
    """A retrieved document's metadata and its cosine distance (lower is closer)."""
    metadata: dict[str, Any]
    distance: float = 0.0


class VectorIndex(Protocol):
    """What SchemaContextBuilder needs from a vector store; tests substitute a fake."""
    def replace_documents(self, documents: list[IndexDocument]) -> None: ...

    def search(self, query: str, kind: str, limit: int) -> list[VectorSearchHit]: ...


class SQLiteSchemaSource:
    """Reads schema metadata from a SQLite file using a read-only (mode=ro) connection."""
    def __init__(self, database_path: str | Path) -> None:
        self.database_path = Path(database_path).expanduser()

    def fetch(self) -> tuple[list[TableMetadata], list[ForeignKeyMapping]]:
        """Return (tables, foreign keys), excluding sqlite_* internal tables.

        Raises SchemaDataError if the file is missing or cannot be inspected.
        """
        path = self.database_path.resolve()
        if not path.is_file():
            raise SchemaDataError(f"SQLite database file does not exist: {path}")

        try:
            with sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True) as connection:
                table_names = connection.execute(
                    """
                    SELECT name
                    FROM sqlite_master
                    WHERE type = 'table' AND name NOT LIKE 'sqlite_%'
                    ORDER BY name
                    """
                ).fetchall()
                tables = [
                    self._fetch_table(connection, row[0]) for row in table_names
                ]
                relationships = [
                    mapping
                    for table_name in (table.name for table in tables)
                    for mapping in self._fetch_foreign_keys(connection, table_name)
                ]
        except sqlite3.Error as exc:
            raise SchemaDataError("Could not inspect the configured SQLite database") from exc

        return tables, relationships

    @staticmethod
    def _quote_identifier(identifier: str) -> str:
        return '"' + identifier.replace('"', '""') + '"'

    def _fetch_table(
        self, connection: sqlite3.Connection, table_name: str
    ) -> TableMetadata:
        quoted_name = self._quote_identifier(table_name)
        rows = connection.execute(f"PRAGMA table_info({quoted_name})").fetchall()
        columns = [
            ColumnMetadata(
                name=row[1],
                data_type=row[2] or "UNKNOWN",
                nullable=not bool(row[3]),
                default_value=None if row[4] is None else str(row[4]),
                primary_key=bool(row[5]),
            )
            for row in rows
        ]
        return TableMetadata(name=table_name, columns=columns)

    def _fetch_foreign_keys(
        self, connection: sqlite3.Connection, table_name: str
    ) -> list[ForeignKeyMapping]:
        quoted_name = self._quote_identifier(table_name)
        rows = connection.execute(f"PRAGMA foreign_key_list({quoted_name})").fetchall()
        return [
            ForeignKeyMapping(
                from_table=table_name,
                from_column=row[3],
                to_table=row[2],
                to_column=row[4] or None,
            )
            for row in rows
        ]


class BusinessRuleSource:
    """Loads the shared business-rule registry (a JSON array) from BUSINESS_RULES_PATH, if set."""
    def __init__(self, registry_path: str | Path | None) -> None:
        self.registry_path = (
            Path(registry_path).expanduser() if registry_path is not None else None
        )

    def fetch(self) -> list[BusinessRule]:
        """Parse and validate the registry; [] when no path is configured.

        Raises SchemaDataError for unreadable/invalid JSON or duplicate rule names.
        """
        if self.registry_path is None:
            return []
        path = self.registry_path.resolve()
        try:
            raw_rules = json.loads(path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise SchemaDataError(f"Could not read business-rule registry: {path}") from exc
        except json.JSONDecodeError as exc:
            raise SchemaDataError(
                f"Business-rule registry is not valid JSON: {path}"
            ) from exc
        if not isinstance(raw_rules, list):
            raise SchemaDataError("Business-rule registry must contain a JSON array")
        try:
            rules = [BusinessRule.model_validate(rule) for rule in raw_rules]
        except ValidationError as exc:
            raise SchemaDataError("Business-rule registry contains an invalid rule") from exc

        names = [rule.name.casefold() for rule in rules]
        if len(names) != len(set(names)):
            raise SchemaDataError("Business-rule names must be unique")
        return rules


class ChromaVectorIndex:
    """Single-collection Chroma index (cosine space) for one database."""
    def __init__(self, persist_directory: str | Path) -> None:
        import chromadb

        from querymind_gateway.chroma_embedding import QueryMindEmbeddingFunction

        self.client = chromadb.PersistentClient(path=str(Path(persist_directory)))
        self.embedding_function = QueryMindEmbeddingFunction()
        self.collection = self.client.get_or_create_collection(
            name="querymind_schema_v1",
            embedding_function=self.embedding_function,
            metadata={"hnsw:space": "cosine"},
        )

    def replace_documents(self, documents: list[IndexDocument]) -> None:
        """Replace the whole collection. Documents are embedded first so a failure leaves the old index intact."""
        batches = [
            (
                documents[start : start + 500],
                self.embedding_function(
                    [document.text for document in documents[start : start + 500]]
                ),
            )
            for start in range(0, len(documents), 500)
        ]
        existing_ids = self.collection.get(include=["metadatas"])["ids"]
        for start in range(0, len(existing_ids), 500):
            self.collection.delete(ids=existing_ids[start : start + 500])

        for batch, embeddings in batches:
            self.collection.upsert(
                ids=[document.id for document in batch],
                documents=[document.text for document in batch],
                metadatas=[document.metadata for document in batch],
                embeddings=embeddings,
            )

    def search(self, query: str, kind: str, limit: int) -> list[VectorSearchHit]:
        """Nearest documents of one kind (table, relationship, business_rule), closest first."""
        where = {"kind": kind}
        count = len(self.collection.get(where=where, include=["metadatas"])["ids"])
        if count == 0:
            return []

        results = self.collection.query(
            query_texts=[query],
            n_results=min(limit, count),
            where=where,
            include=["metadatas", "distances"],
        )
        metadatas = results["metadatas"][0] or []
        distances = results["distances"][0] or []
        return [
            VectorSearchHit(metadata=metadata, distance=distance)
            for metadata, distance in zip(metadatas, distances, strict=True)
        ]


class SchemaContextBuilder:
    """Builds schema context for a single configured database.

    refresh() reads and indexes the schema; build_context() retrieves for a question.
    """
    def __init__(
        self,
        schema_source: SQLiteSchemaSource,
        rule_source: BusinessRuleSource,
        vector_index: VectorIndex,
    ) -> None:
        self.schema_source = schema_source
        self.rule_source = rule_source
        self.vector_index = vector_index
        self._tables: list[TableMetadata] = []
        self._relationships: list[ForeignKeyMapping] = []
        self._rules: list[BusinessRule] = []
        self._ready = False

    @classmethod
    def from_environment(cls) -> "SchemaContextBuilder":
        """Construct from SQLITE_DATABASE_PATH, CHROMA_PERSIST_DIRECTORY and BUSINESS_RULES_PATH."""
        database_path = os.getenv("SQLITE_DATABASE_PATH")
        if not database_path:
            raise SchemaConfigurationError(
                "SQLITE_DATABASE_PATH must point to an existing SQLite database file"
            )
        vector_path = os.getenv("CHROMA_PERSIST_DIRECTORY", ".chroma")
        registry_path = os.getenv("BUSINESS_RULES_PATH")
        return cls(
            schema_source=SQLiteSchemaSource(database_path),
            rule_source=BusinessRuleSource(registry_path),
            vector_index=ChromaVectorIndex(vector_path),
        )

    def refresh(self) -> SchemaRefreshResponse:
        """Re-read the schema and rules and rebuild the vector index. Call after the database changes."""
        tables, relationships = self.schema_source.fetch()
        rules = self._canonicalize_rules(self.rule_source.fetch(), tables)
        documents = self._build_documents(tables, relationships, rules)
        self.vector_index.replace_documents(documents)
        self._tables = tables
        self._relationships = relationships
        self._rules = rules
        self._ready = bool(documents)
        return SchemaRefreshResponse(
            table_count=len(tables),
            relationship_count=len(relationships),
            business_rule_count=len(rules),
            indexed_document_count=len(documents),
        )

    def build_context(self, request: SchemaContextRequest) -> SchemaContextResponse:
        """Select the tables, relationships and rules relevant to the question.

        Raises SchemaIndexNotReady before refresh(). Selection is: similarity matches,
        plus tables named by matched business rules, plus foreign-key neighbours.
        """
        if not self._ready:
            raise SchemaIndexNotReady("Refresh the schema index before building context")

        table_hits = self._relevant_hits(
            self.vector_index.search(request.question, "table", request.top_k)
        )
        relationship_hits = self._relevant_hits(
            self.vector_index.search(request.question, "relationship", request.top_k)
        )
        rule_hits = self._relevant_hits(
            self.vector_index.search(request.question, "business_rule", request.top_k)
        )

        table_names = {table.name.casefold(): table.name for table in self._tables}
        matched_tables = {
            table_names[name.casefold()]
            for hit in table_hits
            if (name := hit.metadata.get("table_name")) in table_names
        }
        rule_table_names = set()
        selected_tables = set(matched_tables)
        known_rule_names = {rule.name for rule in self._rules}
        matched_rules = {
            rule_name
            for hit in rule_hits
            if (rule_name := hit.metadata.get("rule_name")) in known_rule_names
        }
        for rule in self._rules:
            if rule.name in matched_rules:
                rule_table_names.update(rule.tables)
        selected_tables.update(rule_table_names)

        related_tables = set()
        for hit in relationship_hits:
            for key in ("from_table", "to_table"):
                name = hit.metadata.get(key)
                if name and name.casefold() in table_names:
                    canonical_name = table_names[name.casefold()]
                    if (
                        canonical_name not in matched_tables
                        and canonical_name not in rule_table_names
                    ):
                        related_tables.add(canonical_name)
                    selected_tables.add(canonical_name)

        for relationship in self._relationships:
            if (
                relationship.from_table in selected_tables
                or relationship.to_table in selected_tables
            ):
                if relationship.from_table not in selected_tables:
                    related_tables.add(relationship.from_table)
                if relationship.to_table not in selected_tables:
                    related_tables.add(relationship.to_table)
                selected_tables.add(relationship.from_table)
                selected_tables.add(relationship.to_table)

        return SchemaContextResponse(
            question=request.question,
            tables=[
                table for table in self._tables if table.name in selected_tables
            ],
            relationships=[
                relationship
                for relationship in self._relationships
                if relationship.from_table in selected_tables
                and relationship.to_table in selected_tables
            ],
            business_rules=[
                rule for rule in self._rules if rule.name in matched_rules
            ],
            retrieval=SchemaRetrievalMetadata(
                matched_tables=sorted(matched_tables),
                related_tables=sorted(related_tables),
                matched_business_rules=sorted(matched_rules),
            ),
        )

    @staticmethod
    def _relevant_hits(hits: list[VectorSearchHit]) -> list[VectorSearchHit]:
        """Drop hits beyond MAX_COSINE_DISTANCE."""
        return [hit for hit in hits if hit.distance <= MAX_COSINE_DISTANCE]

    def _canonicalize_rules(
        self, rules: list[BusinessRule], tables: list[TableMetadata]
    ) -> list[BusinessRule]:
        table_names = {table.name.casefold(): table.name for table in tables}
        canonical_rules = []
        for rule in rules:
            missing_tables = [
                table for table in rule.tables if table.casefold() not in table_names
            ]
            if missing_tables:
                raise SchemaDataError(
                    f"Business rule '{rule.name}' references unknown table(s): "
                    + ", ".join(missing_tables)
                )
            canonical_rules.append(
                rule.model_copy(
                    update={"tables": [table_names[name.casefold()] for name in rule.tables]}
                )
            )
        return canonical_rules

    def _build_documents(
        self,
        tables: list[TableMetadata],
        relationships: list[ForeignKeyMapping],
        rules: list[BusinessRule],
    ) -> list[IndexDocument]:
        documents = []
        for table in tables:
            columns = ", ".join(
                f"{column.name} ({column.data_type})" for column in table.columns
            )
            documents.append(
                IndexDocument(
                    id=f"table:{table.name}",
                    text=f"SQLite table {table.name}. Columns: {columns}.",
                    metadata={"kind": "table", "table_name": table.name},
                )
            )
        for index, relationship in enumerate(relationships):
            documents.append(
                IndexDocument(
                    id=f"relationship:{index}:{relationship.from_table}:{relationship.from_column}",
                    text=(
                        f"Foreign key relationship from "
                        f"{relationship.from_table}.{relationship.from_column} to "
                        f"{relationship.to_table}.{relationship.to_column or 'primary key'}."
                    ),
                    metadata={
                        "kind": "relationship",
                        "from_table": relationship.from_table,
                        "to_table": relationship.to_table,
                    },
                )
            )
        for rule in rules:
            synonyms = ", ".join(rule.synonyms)
            table_names = ", ".join(rule.tables)
            documents.append(
                IndexDocument(
                    id=f"business_rule:{rule.name}",
                    text=(
                        f"Business rule {rule.name}. Definition: {rule.description}. "
                        f"Synonyms: {synonyms}. Applies to tables: {table_names}. "
                        f"Exact SQL expression: {rule.sql_expression}"
                    ),
                    metadata={"kind": "business_rule", "rule_name": rule.name},
                )
            )
        return documents
