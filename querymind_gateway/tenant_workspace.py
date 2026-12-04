"""Tenant workspaces: per-database storage, indexing and context retrieval.

A tenant is a workspace holding exactly one uploaded SQLite database, identified
by a UUID generated at upload. The tenant id selects the database file and is
the metadata filter on every vector-index query, so schemas from different
workspaces never mix. It is not an authentication credential.

  - TenantDatabaseCatalog: SQLite catalog of workspaces plus the stored files.
    Uploads are validated (header, size, readable schema), written atomically,
    and a replacement upload swaps the file and clears the indexed flag.
  - ChromaTenantVectorIndex: one shared Chroma collection, filtered by tenant_id.
  - TenantSchemaContextService: ties them together. refresh() indexes a
    database and builds its profile; build_context() retrieves the schema slice
    for a question; vocabulary() feeds the intent router; delete_tenant()
    removes every trace of a workspace.
"""

import os
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO, Protocol

from pydantic import BaseModel

from querymind_gateway.product_store import ProductStore
from querymind_gateway.profile import build_profile, coverage_lines
from querymind_gateway.schema_context import (
    MAX_ALL_TABLES,
    MAX_COSINE_DISTANCE,
    BusinessRule,
    BusinessRuleSource,
    ForeignKeyMapping,
    IndexDocument,
    SchemaContextResponse,
    SchemaDataError,
    SchemaIndexNotReady,
    SchemaRetrievalMetadata,
    SQLiteSchemaSource,
    TableMetadata,
    VectorSearchHit,
    wants_all_tables,
)

SQLITE_HEADER = b"SQLite format 3\x00"
MAX_DATABASE_UPLOAD_BYTES = 100 * 1024 * 1024


class TenantWorkspaceError(Exception):
    """Base error for tenant workspace and schema indexing."""


class TenantWorkspaceConfigurationError(TenantWorkspaceError):
    """Raised when local workspace storage cannot be configured."""


class TenantWorkspaceDataError(TenantWorkspaceError):
    """Raised when an uploaded database or catalog entry is invalid."""


class TenantWorkspaceNotFound(TenantWorkspaceError):
    """Raised when the requested tenant workspace does not exist."""


class TenantDatabaseRecord(BaseModel):
    """A catalog row. storage_path is server-internal and must not be returned to clients."""
    tenant_id: str
    database_id: str
    filename: str
    storage_path: str
    uploaded_at: str
    indexed_at: str | None
    table_count: int
    relationship_count: int


class TenantDatabaseUploadResponse(BaseModel):
    """Result of an upload; indexed is False until refresh() has run."""
    tenant_id: str
    database_id: str
    filename: str
    table_count: int
    relationship_count: int
    indexed: bool


class TenantSchemaRefreshResponse(BaseModel):
    """Counts returned after a workspace's schema is indexed."""
    tenant_id: str
    database_id: str
    table_count: int
    relationship_count: int
    indexed_document_count: int


class TenantVectorIndex(Protocol):
    """What the service needs from a vector store (Chroma in production, a fake in tests).

    All operations are scoped by tenant_id.
    """
    def replace_tenant_documents(
        self, tenant_id: str, documents: list[IndexDocument]
    ) -> None: ...

    def search(
        self, tenant_id: str, query: str, kind: str, limit: int
    ) -> list[VectorSearchHit]: ...

    def has_documents(self, tenant_id: str) -> bool: ...


class TenantDatabaseCatalog:
    """Catalog of workspaces and their stored database files under the data directory.

    Layout: <data>/tenant_catalog.sqlite3, <data>/databases/<tenant>/<uuid>.sqlite and
    <data>/staging/ for in-flight uploads.
    """
    def __init__(self, data_directory: str | Path) -> None:
        self.data_directory = Path(data_directory).expanduser().resolve()
        self.database_directory = self.data_directory / "databases"
        self.staging_directory = self.data_directory / "staging"
        self.catalog_path = self.data_directory / "tenant_catalog.sqlite3"
        try:
            self.database_directory.mkdir(parents=True, exist_ok=True)
            self.staging_directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise TenantWorkspaceConfigurationError(
                "Could not create local workspace storage"
            ) from exc
        self._initialize_catalog()

    @classmethod
    def from_environment(cls) -> "TenantDatabaseCatalog":
        """Use QUERYMIND_DATA_DIRECTORY (default .querymind)."""
        return cls(os.getenv("QUERYMIND_DATA_DIRECTORY", ".querymind"))

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.catalog_path, timeout=10)

    def _initialize_catalog(self) -> None:
        try:
            with self._connect() as connection:
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS tenant_databases (
                        tenant_id TEXT PRIMARY KEY,
                        filename TEXT NOT NULL,
                        storage_path TEXT NOT NULL,
                        uploaded_at TEXT NOT NULL,
                        indexed_at TEXT,
                        table_count INTEGER NOT NULL,
                        relationship_count INTEGER NOT NULL
                    )
                    """
                )
        except sqlite3.Error as exc:
            raise TenantWorkspaceConfigurationError(
                "Could not initialize the tenant database catalog"
            ) from exc

    @staticmethod
    def _canonical_tenant_id(tenant_id: str) -> str:
        """Normalise to the canonical UUID string; raises TenantWorkspaceDataError if malformed."""
        try:
            return str(uuid.UUID(tenant_id))
        except (ValueError, AttributeError) as exc:
            raise TenantWorkspaceDataError(
                "tenant_id must be a UUID returned by a previous database upload"
            ) from exc

    def upload_database(
        self,
        file_stream: BinaryIO,
        filename: str,
        tenant_id: str | None = None,
    ) -> TenantDatabaseUploadResponse:
        """Validate and store an uploaded SQLite file as a (new or existing) workspace.

        With no tenant_id a new UUID is generated; with one, that workspace's database is
        replaced (TenantWorkspaceNotFound if it does not exist). The upload is staged,
        checked (SQLite header, 100 MiB limit, readable schema, at least one table) and
        moved into place before the catalog row is updated; the previous file is deleted
        only after the row points at the new one. A replaced workspace is marked
        unindexed. Raises TenantWorkspaceDataError for invalid files.
        """
        if not filename.strip():
            raise TenantWorkspaceDataError("An uploaded SQLite filename is required")
        is_new_tenant = tenant_id is None or not tenant_id.strip()
        canonical_tenant_id = (
            str(uuid.uuid4())
            if is_new_tenant
            else self._canonical_tenant_id(tenant_id.strip())
        )
        if (
            not is_new_tenant
            and self.get_database_or_none(canonical_tenant_id) is None
        ):
            raise TenantWorkspaceNotFound(
                "No uploaded database is registered for this tenant_id"
            )

        staging_path = self.staging_directory / f"{uuid.uuid4()}.upload"
        final_directory = self.database_directory / canonical_tenant_id
        try:
            final_directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise TenantWorkspaceConfigurationError(
                "Could not create storage for this workspace"
            ) from exc
        final_path = final_directory / f"{uuid.uuid4()}.sqlite"
        try:
            size = self._copy_upload(file_stream, staging_path)
            with staging_path.open("rb") as uploaded_file:
                header = uploaded_file.read(len(SQLITE_HEADER))
            if size < len(SQLITE_HEADER) or header != SQLITE_HEADER:
                raise TenantWorkspaceDataError(
                    "The uploaded file is not a SQLite database"
                )
            try:
                tables, relationships = SQLiteSchemaSource(staging_path).fetch()
            except SchemaDataError as exc:
                raise TenantWorkspaceDataError(
                    "Could not read the uploaded SQLite schema"
                ) from exc
            if not tables:
                raise TenantWorkspaceDataError(
                    "The uploaded SQLite database has no user tables"
                )

            try:
                os.replace(staging_path, final_path)
            except OSError as exc:
                raise TenantWorkspaceConfigurationError(
                    "Could not save the uploaded SQLite database"
                ) from exc
            old_path: Path | None = None
            uploaded_at = datetime.now(timezone.utc).isoformat()
            try:
                with self._connect() as connection:
                    old_record = connection.execute(
                        "SELECT storage_path FROM tenant_databases WHERE tenant_id = ?",
                        (canonical_tenant_id,),
                    ).fetchone()
                    old_path = Path(old_record[0]) if old_record else None
                    connection.execute(
                        """
                        INSERT INTO tenant_databases (
                            tenant_id, filename, storage_path, uploaded_at,
                            indexed_at, table_count, relationship_count
                        ) VALUES (?, ?, ?, ?, NULL, ?, ?)
                        ON CONFLICT(tenant_id) DO UPDATE SET
                            filename = excluded.filename,
                            storage_path = excluded.storage_path,
                            uploaded_at = excluded.uploaded_at,
                            indexed_at = NULL,
                            table_count = excluded.table_count,
                            relationship_count = excluded.relationship_count
                        """,
                        (
                            canonical_tenant_id,
                            self._safe_filename(filename),
                            str(final_path),
                            uploaded_at,
                            len(tables),
                            len(relationships),
                        ),
                    )
            except sqlite3.Error as exc:
                final_path.unlink(missing_ok=True)
                raise TenantWorkspaceDataError(
                    "Could not register the uploaded database"
                ) from exc

            if old_path and old_path != final_path:
                old_path.unlink(missing_ok=True)
            return TenantDatabaseUploadResponse(
                tenant_id=canonical_tenant_id,
                database_id=canonical_tenant_id,
                filename=self._safe_filename(filename),
                table_count=len(tables),
                relationship_count=len(relationships),
                indexed=False,
            )
        finally:
            staging_path.unlink(missing_ok=True)

    @staticmethod
    def _safe_filename(filename: str) -> str:
        name = re.split(r"[/\\]", filename)[-1].strip()
        return name[:255] or "uploaded.sqlite"

    @staticmethod
    def _copy_upload(file_stream: BinaryIO, destination: Path) -> int:
        """Stream the upload to disk in 1 MiB chunks, enforcing the size limit; returns bytes written."""
        total_size = 0
        with destination.open("wb") as target:
            while chunk := file_stream.read(1024 * 1024):
                total_size += len(chunk)
                if total_size > MAX_DATABASE_UPLOAD_BYTES:
                    raise TenantWorkspaceDataError(
                        "SQLite uploads are limited to 100 MiB"
                    )
                target.write(chunk)
        return total_size

    def get_database_or_none(self, tenant_id: str) -> TenantDatabaseRecord | None:
        """Look up a workspace; None if unknown. Raises TenantWorkspaceDataError for a malformed id."""
        canonical_id = self._canonical_tenant_id(tenant_id)
        try:
            with self._connect() as connection:
                row = connection.execute(
                    """
                    SELECT tenant_id, filename, storage_path, uploaded_at,
                           indexed_at, table_count, relationship_count
                    FROM tenant_databases
                    WHERE tenant_id = ?
                    """,
                    (canonical_id,),
                ).fetchone()
        except sqlite3.Error as exc:
            raise TenantWorkspaceDataError(
                "Could not read the tenant database catalog"
            ) from exc
        if row is None:
            return None
        return TenantDatabaseRecord(
            tenant_id=row[0],
            database_id=row[0],
            filename=row[1],
            storage_path=row[2],
            uploaded_at=row[3],
            indexed_at=row[4],
            table_count=row[5],
            relationship_count=row[6],
        )

    def list_databases(self) -> list[TenantDatabaseRecord]:
        """All workspaces, newest upload first."""
        try:
            with self._connect() as connection:
                ids = [
                    r[0] for r in connection.execute(
                        "SELECT tenant_id FROM tenant_databases ORDER BY uploaded_at DESC"
                    ).fetchall()
                ]
        except sqlite3.Error as exc:
            raise TenantWorkspaceDataError(
                "Could not read the tenant database catalog"
            ) from exc
        return [r for r in (self.get_database_or_none(i) for i in ids) if r]

    def delete_database(self, tenant_id: str) -> None:
        """Remove the catalog row and the stored file. Raises TenantWorkspaceNotFound.

        Vector documents and product data are removed by TenantSchemaContextService.delete_tenant().
        """
        record = self.get_database_or_none(tenant_id)
        if record is None:
            raise TenantWorkspaceNotFound(
                "No uploaded database is registered for this tenant_id"
            )
        try:
            with self._connect() as connection:
                connection.execute(
                    "DELETE FROM tenant_databases WHERE tenant_id = ?",
                    (record.tenant_id,),
                )
        except sqlite3.Error as exc:
            raise TenantWorkspaceDataError("Could not delete the workspace") from exc
        Path(record.storage_path).unlink(missing_ok=True)
        try:
            (self.database_directory / record.tenant_id).rmdir()
        except OSError:
            pass

    def get_database(self, tenant_id: str) -> TenantDatabaseRecord:
        """Like get_database_or_none but raises TenantWorkspaceNotFound, or TenantWorkspaceDataError if the file is missing."""
        record = self.get_database_or_none(tenant_id)
        if record is None:
            raise TenantWorkspaceNotFound(
                "No uploaded database is registered for this tenant_id"
            )
        if not Path(record.storage_path).is_file():
            raise TenantWorkspaceDataError(
                "The registered SQLite database file is missing"
            )
        return record

    def mark_indexed(self, tenant_id: str) -> None:
        """Record that the workspace's schema is now in the vector index."""
        canonical_id = self._canonical_tenant_id(tenant_id)
        indexed_at = datetime.now(timezone.utc).isoformat()
        try:
            with self._connect() as connection:
                result = connection.execute(
                    """
                    UPDATE tenant_databases SET indexed_at = ?
                    WHERE tenant_id = ?
                    """,
                    (indexed_at, canonical_id),
                )
                if result.rowcount != 1:
                    raise TenantWorkspaceNotFound(
                        "No uploaded database is registered for this tenant_id"
                    )
        except sqlite3.Error as exc:
            raise TenantWorkspaceDataError(
                "Could not update the tenant index status"
            ) from exc

    def mark_unindexed(self, tenant_id: str) -> None:
        """Clear the indexed flag so questions fail with SchemaIndexNotReady until re-indexed."""
        canonical_id = self._canonical_tenant_id(tenant_id)
        try:
            with self._connect() as connection:
                result = connection.execute(
                    "UPDATE tenant_databases SET indexed_at = NULL WHERE tenant_id = ?",
                    (canonical_id,),
                )
                if result.rowcount != 1:
                    raise TenantWorkspaceNotFound(
                        "No uploaded database is registered for this tenant_id"
                    )
        except sqlite3.Error as exc:
            raise TenantWorkspaceDataError(
                "Could not update the tenant index status"
            ) from exc


class ChromaTenantVectorIndex:
    """One Chroma collection (cosine space) shared by all tenants, filtered by a tenant_id metadata field."""
    def __init__(self, persist_directory: str | Path) -> None:
        import chromadb

        from querymind_gateway.chroma_embedding import QueryMindEmbeddingFunction

        self.client = chromadb.PersistentClient(path=str(Path(persist_directory)))
        self.embedding_function = QueryMindEmbeddingFunction()
        self.collection = self.client.get_or_create_collection(
            name="querymind_tenant_schema_v1",
            embedding_function=self.embedding_function,
            metadata={"hnsw:space": "cosine"},
        )

    def replace_tenant_documents(
        self, tenant_id: str, documents: list[IndexDocument]
    ) -> None:
        """Atomically-ish swap a tenant's documents: embed first, then delete the old ones and upsert the new."""
        batches = [
            (
                documents[start : start + 500],
                self.embedding_function(
                    [document.text for document in documents[start : start + 500]]
                ),
            )
            for start in range(0, len(documents), 500)
        ]
        existing_ids = self.collection.get(
            where={"tenant_id": tenant_id}, include=["metadatas"]
        )["ids"]
        for start in range(0, len(existing_ids), 500):
            self.collection.delete(ids=existing_ids[start : start + 500])
        for batch, embeddings in batches:
            self.collection.upsert(
                ids=[document.id for document in batch],
                documents=[document.text for document in batch],
                metadatas=[
                    {**document.metadata, "tenant_id": tenant_id}
                    for document in batch
                ],
                embeddings=embeddings,
            )

    def delete_tenant_documents(self, tenant_id: str) -> None:
        """Remove every document for a tenant (used when a workspace is deleted)."""
        ids = self.collection.get(
            where={"tenant_id": tenant_id}, include=["metadatas"]
        )["ids"]
        for start in range(0, len(ids), 500):
            self.collection.delete(ids=ids[start : start + 500])

    def search(
        self, tenant_id: str, query: str, kind: str, limit: int
    ) -> list[VectorSearchHit]:
        """Nearest documents of one kind for this tenant only, closest first (empty if none indexed)."""
        where = {"$and": [{"tenant_id": tenant_id}, {"kind": kind}]}
        count = len(self.collection.get(where=where, include=["metadatas"])["ids"])
        if count == 0:
            return []
        result = self.collection.query(
            query_texts=[query],
            n_results=min(limit, count),
            where=where,
            include=["metadatas", "distances"],
        )
        metadatas = result["metadatas"][0] or []
        distances = result["distances"][0] or []
        return [
            VectorSearchHit(metadata=metadata, distance=distance)
            for metadata, distance in zip(metadatas, distances, strict=True)
        ]

    def has_documents(self, tenant_id: str) -> bool:
        """Whether the tenant has been indexed."""
        return bool(
            self.collection.get(
                where={"tenant_id": tenant_id}, include=["metadatas"]
            )["ids"]
        )


class TenantSchemaContextService:
    """Facade used by the API: uploads, indexing, context retrieval and workspace lifecycle.

    Business rules come from two places: the shared registry file (BUSINESS_RULES_PATH)
    and per-workspace definitions in the ProductStore; workspace rules win on name clashes.
    """
    def __init__(
        self,
        catalog: TenantDatabaseCatalog,
        vector_index: TenantVectorIndex,
        rule_source: BusinessRuleSource | None = None,
        store: ProductStore | None = None,
    ) -> None:
        self.catalog = catalog
        self.vector_index = vector_index
        self.rule_source = rule_source or BusinessRuleSource(None)
        self.store = store or ProductStore(catalog.catalog_path)

    @classmethod
    def from_environment(cls) -> "TenantSchemaContextService":
        """Wire up the catalog, a Chroma index (CHROMA_PERSIST_DIRECTORY) and the rule registry."""
        catalog = TenantDatabaseCatalog.from_environment()
        data_directory = catalog.data_directory
        vector_path = os.getenv(
            "CHROMA_PERSIST_DIRECTORY", str(data_directory / "chroma")
        )
        return cls(
            catalog,
            ChromaTenantVectorIndex(vector_path),
            BusinessRuleSource(os.getenv("BUSINESS_RULES_PATH")),
        )

    def upload_database(
        self,
        file_stream: BinaryIO,
        filename: str,
        tenant_id: str | None = None,
    ) -> TenantDatabaseUploadResponse:
        """Delegate to the catalog. The caller must then call refresh() before asking questions."""
        return self.catalog.upload_database(file_stream, filename, tenant_id)

    def refresh(self, tenant_id: str) -> TenantSchemaRefreshResponse:
        """(Re)index a workspace: read its schema, embed tables/relationships/rules, build the profile.

        The workspace is marked unindexed while this runs. Profile failures are swallowed
        because the profile is a convenience and must not block indexing.
        """
        record = self.catalog.get_database(tenant_id)
        try:
            tables, relationships = SQLiteSchemaSource(record.storage_path).fetch()
        except SchemaDataError as exc:
            raise TenantWorkspaceDataError(
                "Could not inspect the registered SQLite database"
            ) from exc
        rules = self._fetch_rules(tables, record.tenant_id)
        self.catalog.mark_unindexed(record.tenant_id)
        documents = self._build_documents(tables, relationships, rules, record)
        self.vector_index.replace_tenant_documents(record.tenant_id, documents)
        try:
            self.store.save_profile(
                record.tenant_id,
                build_profile(record.storage_path, tables, relationships),
            )
        except Exception:  # the profile is a convenience; never block indexing
            pass
        self.catalog.mark_indexed(record.tenant_id)
        return TenantSchemaRefreshResponse(
            tenant_id=record.tenant_id,
            database_id=record.database_id,
            table_count=len(tables),
            relationship_count=len(relationships),
            indexed_document_count=len(documents),
        )

    def build_context(
        self, tenant_id: str, question: str, top_k: int
    ) -> SchemaContextResponse:
        """Retrieve the schema slice for a question.

        Steps: similarity search per kind (table, relationship, business rule) with the
        cosine cutoff; add tables named by matched rules; expand along foreign keys so
        join paths are present; for "all tables" questions (wants_all_tables) include
        everything when the schema has at most MAX_ALL_TABLES tables. Also attaches data
        coverage dates and approved example queries. An empty result means no table was
        close enough. Raises SchemaIndexNotReady if the workspace is not indexed.
        """
        record = self.catalog.get_database(tenant_id)
        if record.indexed_at is None or not self.vector_index.has_documents(
            record.tenant_id
        ):
            raise SchemaIndexNotReady(
                "Upload a database and refresh this tenant's schema index first"
            )
        try:
            all_tables, all_relationships = SQLiteSchemaSource(
                record.storage_path
            ).fetch()
        except SchemaDataError as exc:
            raise TenantWorkspaceDataError(
                "Could not inspect the registered SQLite database"
            ) from exc
        all_rules = self._fetch_rules(all_tables, record.tenant_id)

        table_hits = self._relevant(
            self.vector_index.search(record.tenant_id, question, "table", top_k)
        )
        relationship_hits = self._relevant(
            self.vector_index.search(
                record.tenant_id, question, "relationship", top_k
            )
        )
        rule_hits = self._relevant(
            self.vector_index.search(record.tenant_id, question, "business_rule", top_k)
        )
        table_names = {table.name.casefold(): table.name for table in all_tables}
        matched_tables = {
            table_names[name.casefold()]
            for hit in table_hits
            if hit.metadata.get("tenant_id") == record.tenant_id
            and (name := hit.metadata.get("table_name"))
            and name.casefold() in table_names
        }
        selected_tables = set(matched_tables)
        known_rule_names = {rule.name for rule in all_rules}
        matched_rules = {
            rule_name
            for hit in rule_hits
            if hit.metadata.get("tenant_id") == record.tenant_id
            and (rule_name := hit.metadata.get("rule_name")) in known_rule_names
        }
        for rule in all_rules:
            if rule.name in matched_rules:
                selected_tables.update(rule.tables)
        related_tables: set[str] = set()
        for hit in relationship_hits:
            if hit.metadata.get("tenant_id") != record.tenant_id:
                continue
            for key in ("from_table", "to_table"):
                name = hit.metadata.get(key)
                if name and name.casefold() in table_names:
                    canonical_name = table_names[name.casefold()]
                    if canonical_name not in selected_tables:
                        related_tables.add(canonical_name)
                    selected_tables.add(canonical_name)

        # Foreign-key expansion: include any table linked to a selected one so the
        # model can write the join.
        for relationship in all_relationships:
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

        # Retrieval top-k would silently drop tables for questions about every table.
        if wants_all_tables(question) and len(all_tables) <= MAX_ALL_TABLES:
            # Question spans every table: retrieval top-k would silently drop some.
            related_tables.update(
                table.name for table in all_tables if table.name not in matched_tables
            )
            selected_tables = {table.name for table in all_tables}

        profile = self.store.get_profile(record.tenant_id)
        return SchemaContextResponse(
            tenant_id=record.tenant_id,
            database_id=record.database_id,
            question=question,
            data_coverage=coverage_lines(profile, selected_tables)[:8],
            approved_examples=[
                {"name": f"approved_{a['id']}", "question": a["question"], "sql": a["sql"]}
                for a in self.store.list_approved(record.tenant_id)
            ],
            tables=[
                table.model_copy(
                    update={
                        "database_id": record.database_id,
                        "database_name": record.filename,
                    }
                )
                for table in all_tables
                if table.name in selected_tables
            ],
            relationships=[
                relationship
                for relationship in all_relationships
                if relationship.from_table in selected_tables
                and relationship.to_table in selected_tables
            ],
            business_rules=[
                rule for rule in all_rules if rule.name in matched_rules
            ],
            retrieval=SchemaRetrievalMetadata(
                matched_tables=sorted(matched_tables),
                related_tables=sorted(related_tables),
                matched_business_rules=sorted(matched_rules),
            ),
        )

    def _fetch_rules(
        self, tables: list[TableMetadata], tenant_id: str | None = None
    ) -> list[BusinessRule]:
        """Shared-registry rules merged with the workspace's own (workspace wins on name).

        Workspace rules whose tables no longer exist (e.g. after a database replacement)
        are skipped; an invalid shared-registry rule raises TenantWorkspaceDataError.
        """
        try:
            rules = self.rule_source.fetch()
        except SchemaDataError as exc:
            raise TenantWorkspaceDataError(str(exc)) from exc
        canonical = self._canonicalize_rules(rules, tables)
        if tenant_id is None:
            return canonical
        names = {t.name.casefold(): t.name for t in tables}
        own: dict[str, BusinessRule] = {}
        for rule in self.store.list_rules(tenant_id):
            # A replaced database may no longer have a rule's tables: skip it.
            if all(t.casefold() in names for t in rule.tables):
                own[rule.name] = rule.model_copy(
                    update={"tables": [names[t.casefold()] for t in rule.tables]}
                )
        merged = {r.name: r for r in canonical}
        merged.update(own)  # workspace rules override the shared registry
        return list(merged.values())

    def get_profile(self, tenant_id: str) -> dict | None:
        """Stored profile, built on demand for workspaces indexed before profiles existed."""
        record = self.catalog.get_database(tenant_id)
        profile = self.store.get_profile(record.tenant_id)
        if profile is None and record.indexed_at is not None:
            try:
                tables, relationships = SQLiteSchemaSource(record.storage_path).fetch()
                profile = build_profile(record.storage_path, tables, relationships)
                self.store.save_profile(record.tenant_id, profile)
            except (SchemaDataError, OSError):
                return None
        return profile

    def vocabulary(self, tenant_id: str, limit: int = 5000) -> str:
        """Compact list of table/column names and business definitions, for the
        intent router to check that a question's terms exist in this database."""
        record = self.catalog.get_database(tenant_id)
        try:
            tables, _ = SQLiteSchemaSource(record.storage_path).fetch()
        except SchemaDataError as exc:
            raise TenantWorkspaceDataError("Could not inspect the registered SQLite database") from exc
        rules = self._fetch_rules(tables, record.tenant_id)
        extra = ""
        if rules:
            extra = "\nBusiness definitions: " + "; ".join(
                r.name + (f" (also: {', '.join(r.synonyms)})" if r.synonyms else "") for r in rules
            )
        full = [f"{t.name}({', '.join(c.name for c in t.columns)})" for t in tables]
        text = "Tables: " + "; ".join(full)
        if len(text) + len(extra) > limit:  # very wide schema: table names only
            text = "Tables: " + ", ".join(t.name for t in tables)
        return (text + extra)[:limit]

    def validate_rule(self, tenant_id: str, rule: BusinessRule) -> BusinessRule:
        """Check a rule's tables exist in this workspace's database and return it with canonical table casing.

        Raises TenantWorkspaceDataError for unknown tables.
        """
        record = self.catalog.get_database(tenant_id)
        try:
            tables, _ = SQLiteSchemaSource(record.storage_path).fetch()
        except SchemaDataError as exc:
            raise TenantWorkspaceDataError(
                "Could not inspect the registered SQLite database"
            ) from exc
        return self._canonicalize_rules([rule], tables)[0]

    def delete_tenant(self, tenant_id: str) -> None:
        """Delete a workspace completely: vector documents, product data (chats, rules, traces,
        profile) and the database file. Raises TenantWorkspaceNotFound.
        """
        record = self.catalog.get_database(tenant_id)
        deleter = getattr(self.vector_index, "delete_tenant_documents", None)
        if deleter is not None:
            deleter(record.tenant_id)
        self.store.delete_tenant(record.tenant_id)
        self.catalog.delete_database(record.tenant_id)

    @staticmethod
    def _canonicalize_rules(
        rules: list[BusinessRule], tables: list[TableMetadata]
    ) -> list[BusinessRule]:
        table_names = {table.name.casefold(): table.name for table in tables}
        canonical_rules = []
        for rule in rules:
            missing_tables = [
                table for table in rule.tables if table.casefold() not in table_names
            ]
            if missing_tables:
                raise TenantWorkspaceDataError(
                    f"Business rule '{rule.name}' references unknown table(s): "
                    + ", ".join(missing_tables)
                )
            canonical_rules.append(
                rule.model_copy(
                    update={
                        "tables": [
                            table_names[name.casefold()] for name in rule.tables
                        ]
                    }
                )
            )
        return canonical_rules

    @staticmethod
    def _relevant(hits: list[VectorSearchHit]) -> list[VectorSearchHit]:
        """Keep only hits within MAX_COSINE_DISTANCE."""
        return [hit for hit in hits if hit.distance <= MAX_COSINE_DISTANCE]

    @staticmethod
    def _build_documents(
        tables: list[TableMetadata],
        relationships: list[ForeignKeyMapping],
        rules: list[BusinessRule],
        record: TenantDatabaseRecord,
    ) -> list[IndexDocument]:
        documents = []
        for table in tables:
            columns = ", ".join(
                f"{column.name} ({column.data_type})" for column in table.columns
            )
            documents.append(
                IndexDocument(
                    id=f"{record.tenant_id}:table:{table.name}",
                    text=f"SQLite table {table.name}. Columns: {columns}.",
                    metadata={"kind": "table", "table_name": table.name},
                )
            )
        for index, relationship in enumerate(relationships):
            documents.append(
                IndexDocument(
                    id=(
                        f"{record.tenant_id}:relationship:{index}:"
                        f"{relationship.from_table}:{relationship.from_column}"
                    ),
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
            documents.append(
                IndexDocument(
                    id=f"{record.tenant_id}:business_rule:{rule.name}",
                    text=(
                        f"Business rule {rule.name}. Definition: {rule.description}. "
                        f"Synonyms: {', '.join(rule.synonyms)}. "
                        f"Applies to tables: {', '.join(rule.tables)}. "
                        f"Exact SQL expression: {rule.sql_expression}"
                    ),
                    metadata={"kind": "business_rule", "rule_name": rule.name},
                )
            )
        return documents
