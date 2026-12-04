"""Per-tenant product data kept next to the tenant catalog: business rules,
approved queries, saved conversations, execution traces and database profiles."""

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from querymind_gateway.schema_context import BusinessRule

# Per-workspace caps keep the single SQLite catalog file small.
MAX_APPROVED_QUERIES = 50
MAX_CONVERSATIONS = 100
MAX_MESSAGES_PER_CONVERSATION = 500


class StoreNotFound(Exception):
    """A conversation or trace id does not exist."""
    pass


class StoreError(Exception):
    """A store operation was refused (cap reached, payload too large)."""
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ProductStore:
    """SQLite-backed store for everything a workspace owns besides its database file.

    Shares the catalog file with TenantDatabaseCatalog. Every row is keyed by the
    canonical tenant UUID, and delete_tenant() removes all of it. The schema is
    created on first use (CREATE TABLE IF NOT EXISTS), so no migration step exists.
    """
    def __init__(self, catalog_path: str | Path) -> None:
        self.path = Path(catalog_path)
        with self._connect() as c:
            c.executescript(
                """
                CREATE TABLE IF NOT EXISTS business_rules (
                    tenant_id TEXT NOT NULL, name TEXT NOT NULL, payload TEXT NOT NULL,
                    PRIMARY KEY (tenant_id, name));
                CREATE TABLE IF NOT EXISTS approved_queries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, tenant_id TEXT NOT NULL,
                    question TEXT NOT NULL, sql TEXT NOT NULL, created_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, title TEXT NOT NULL,
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL, payload TEXT NOT NULL, created_at TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS messages_conv ON messages (conversation_id);
                CREATE TABLE IF NOT EXISTS traces (
                    id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, created_at TEXT NOT NULL,
                    payload TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS profiles (
                    tenant_id TEXT PRIMARY KEY, built_at TEXT NOT NULL, payload TEXT NOT NULL);
                """
            )

    def _connect(self) -> sqlite3.Connection:
        """Open a short-lived connection (10 s lock timeout); callers use it as a context manager."""
        return sqlite3.connect(self.path, timeout=10)

    # ---- business rules -------------------------------------------------
    def list_rules(self, tenant_id: str) -> list[BusinessRule]:
        """Workspace-defined business definitions, ordered by name."""
        with self._connect() as c:
            rows = c.execute(
                "SELECT payload FROM business_rules WHERE tenant_id=? ORDER BY name",
                (tenant_id,),
            ).fetchall()
        return [BusinessRule.model_validate_json(r[0]) for r in rows]

    def save_rule(self, tenant_id: str, rule: BusinessRule) -> None:
        """Insert or update a definition (upsert by name). Re-index afterwards so retrieval sees it."""
        with self._connect() as c:
            c.execute(
                "INSERT INTO business_rules (tenant_id, name, payload) VALUES (?,?,?) "
                "ON CONFLICT(tenant_id, name) DO UPDATE SET payload=excluded.payload",
                (tenant_id, rule.name, rule.model_dump_json()),
            )

    def delete_rule(self, tenant_id: str, name: str) -> bool:
        """Delete by name; returns False if it did not exist."""
        with self._connect() as c:
            return c.execute(
                "DELETE FROM business_rules WHERE tenant_id=? AND name=?",
                (tenant_id, name),
            ).rowcount > 0

    def replace_rules(self, tenant_id: str, rules: list[BusinessRule]) -> None:
        """Replace all definitions in one transaction (used by JSON import with replace=True)."""
        with self._connect() as c:
            c.execute("DELETE FROM business_rules WHERE tenant_id=?", (tenant_id,))
            c.executemany(
                "INSERT INTO business_rules (tenant_id, name, payload) VALUES (?,?,?)",
                [(tenant_id, r.name, r.model_dump_json()) for r in rules],
            )

    # ---- approved queries ----------------------------------------------
    def list_approved(self, tenant_id: str) -> list[dict[str, Any]]:
        """Approved question/SQL pairs, newest first."""
        with self._connect() as c:
            rows = c.execute(
                "SELECT id, question, sql, created_at FROM approved_queries "
                "WHERE tenant_id=? ORDER BY id DESC",
                (tenant_id,),
            ).fetchall()
        return [
            {"id": r[0], "question": r[1], "sql": r[2], "created_at": r[3]} for r in rows
        ]

    def add_approved(self, tenant_id: str, question: str, sql: str) -> dict[str, Any]:
        """Store an approved pair; a repeated question replaces the old SQL.

        Raises StoreError beyond MAX_APPROVED_QUERIES. The caller must have validated the SQL.
        """
        with self._connect() as c:
            c.execute(
                "DELETE FROM approved_queries WHERE tenant_id=? AND question=?",
                (tenant_id, question),
            )
            count = c.execute(
                "SELECT COUNT(*) FROM approved_queries WHERE tenant_id=?", (tenant_id,)
            ).fetchone()[0]
            if count >= MAX_APPROVED_QUERIES:
                raise StoreError(
                    f"At most {MAX_APPROVED_QUERIES} approved queries per workspace"
                )
            created = _now()
            cur = c.execute(
                "INSERT INTO approved_queries (tenant_id, question, sql, created_at) "
                "VALUES (?,?,?,?)",
                (tenant_id, question, sql, created),
            )
        return {"id": cur.lastrowid, "question": question, "sql": sql, "created_at": created}

    def delete_approved(self, tenant_id: str, approved_id: int) -> bool:
        """Delete one approved query by id; False if not found for this tenant."""
        with self._connect() as c:
            return c.execute(
                "DELETE FROM approved_queries WHERE tenant_id=? AND id=?",
                (tenant_id, approved_id),
            ).rowcount > 0

    # ---- conversations --------------------------------------------------
    def create_conversation(self, tenant_id: str, title: str = "New chat") -> dict[str, Any]:
        """Start a saved chat. The title is replaced by the first user message.

        Only the newest MAX_CONVERSATIONS chats per workspace are kept.
        """
        cid, now = str(uuid.uuid4()), _now()
        with self._connect() as c:
            c.execute(
                "INSERT INTO conversations (id, tenant_id, title, created_at, updated_at) "
                "VALUES (?,?,?,?,?)",
                (cid, tenant_id, title[:120], now, now),
            )
            # Keep the list bounded: drop the oldest beyond the cap.
            old = c.execute(
                "SELECT id FROM conversations WHERE tenant_id=? ORDER BY updated_at DESC "
                "LIMIT -1 OFFSET ?",
                (tenant_id, MAX_CONVERSATIONS),
            ).fetchall()
            for (oid,) in old:
                c.execute("DELETE FROM messages WHERE conversation_id=?", (oid,))
                c.execute("DELETE FROM conversations WHERE id=?", (oid,))
        return {"id": cid, "tenant_id": tenant_id, "title": title[:120],
                "created_at": now, "updated_at": now}

    def list_conversations(self, tenant_id: str) -> list[dict[str, Any]]:
        """Chats for a workspace, most recently active first (no messages)."""
        with self._connect() as c:
            rows = c.execute(
                "SELECT id, title, created_at, updated_at FROM conversations "
                "WHERE tenant_id=? ORDER BY updated_at DESC",
                (tenant_id,),
            ).fetchall()
        return [
            {"id": r[0], "title": r[1], "created_at": r[2], "updated_at": r[3]}
            for r in rows
        ]

    def get_conversation(self, conversation_id: str) -> dict[str, Any]:
        """A chat with its messages in order. Raises StoreNotFound."""
        with self._connect() as c:
            row = c.execute(
                "SELECT id, tenant_id, title, created_at, updated_at FROM conversations "
                "WHERE id=?",
                (conversation_id,),
            ).fetchone()
            if row is None:
                raise StoreNotFound("Conversation not found")
            msgs = c.execute(
                "SELECT role, payload, created_at FROM messages WHERE conversation_id=? "
                "ORDER BY id",
                (conversation_id,),
            ).fetchall()
        return {
            "id": row[0], "tenant_id": row[1], "title": row[2],
            "created_at": row[3], "updated_at": row[4],
            "messages": [
                {"role": m[0], "payload": json.loads(m[1]), "created_at": m[2]}
                for m in msgs
            ],
        }

    def add_message(self, conversation_id: str, role: str, payload: dict[str, Any]) -> None:
        """Append a message (payload is JSON the UI renders back as-is).

        Raises StoreNotFound, or StoreError if the payload exceeds ~4 MB or the chat is full.
        """
        text = json.dumps(payload, default=str)
        if len(text) > 4_000_000:
            raise StoreError("Message is too large to store")
        with self._connect() as c:
            row = c.execute(
                "SELECT title FROM conversations WHERE id=?", (conversation_id,)
            ).fetchone()
            if row is None:
                raise StoreNotFound("Conversation not found")
            count = c.execute(
                "SELECT COUNT(*) FROM messages WHERE conversation_id=?", (conversation_id,)
            ).fetchone()[0]
            if count >= MAX_MESSAGES_PER_CONVERSATION:
                raise StoreError("This conversation is full; start a new chat")
            c.execute(
                "INSERT INTO messages (conversation_id, role, payload, created_at) "
                "VALUES (?,?,?,?)",
                (conversation_id, role, text, _now()),
            )
            title = row[0]
            if role == "user" and title == "New chat" and payload.get("text"):
                title = str(payload["text"])[:60]
            c.execute(
                "UPDATE conversations SET title=?, updated_at=? WHERE id=?",
                (title, _now(), conversation_id),
            )

    def delete_conversation(self, conversation_id: str) -> bool:
        """Delete a chat and its messages; False if it did not exist."""
        with self._connect() as c:
            c.execute("DELETE FROM messages WHERE conversation_id=?", (conversation_id,))
            return c.execute(
                "DELETE FROM conversations WHERE id=?", (conversation_id,)
            ).rowcount > 0

    # ---- traces ---------------------------------------------------------
    def save_trace(self, tenant_id: str, trace: dict[str, Any]) -> None:
        """Persist a per-answer trace, keeping the latest 500 per workspace."""
        with self._connect() as c:
            c.execute(
                "INSERT OR REPLACE INTO traces (id, tenant_id, created_at, payload) "
                "VALUES (?,?,?,?)",
                (trace["id"], tenant_id, trace.get("started_at", _now()),
                 json.dumps(trace, default=str)),
            )
            # Keep only the most recent traces per tenant.
            c.execute(
                "DELETE FROM traces WHERE tenant_id=? AND id NOT IN "
                "(SELECT id FROM traces WHERE tenant_id=? ORDER BY created_at DESC LIMIT 500)",
                (tenant_id, tenant_id),
            )

    def get_trace(self, trace_id: str) -> dict[str, Any]:
        """Load a trace by id. Raises StoreNotFound."""
        with self._connect() as c:
            row = c.execute("SELECT payload FROM traces WHERE id=?", (trace_id,)).fetchone()
        if row is None:
            raise StoreNotFound("Trace not found")
        return json.loads(row[0])

    # ---- profiles -------------------------------------------------------
    def save_profile(self, tenant_id: str, profile: dict[str, Any]) -> None:
        """Store the database profile built at index time (overwrites)."""
        with self._connect() as c:
            c.execute(
                "INSERT OR REPLACE INTO profiles (tenant_id, built_at, payload) VALUES (?,?,?)",
                (tenant_id, _now(), json.dumps(profile, default=str)),
            )

    def get_profile(self, tenant_id: str) -> dict[str, Any] | None:
        """The stored profile, or None if the workspace has not been profiled."""
        with self._connect() as c:
            row = c.execute(
                "SELECT payload FROM profiles WHERE tenant_id=?", (tenant_id,)
            ).fetchone()
        return json.loads(row[0]) if row else None

    # ---- lifecycle ------------------------------------------------------
    def delete_tenant(self, tenant_id: str) -> None:
        """Remove every row this store holds for a workspace (chats, messages, rules, approvals, traces, profile)."""
        with self._connect() as c:
            convs = [r[0] for r in c.execute(
                "SELECT id FROM conversations WHERE tenant_id=?", (tenant_id,)).fetchall()]
            for cid in convs:
                c.execute("DELETE FROM messages WHERE conversation_id=?", (cid,))
            for table in ("conversations", "business_rules", "approved_queries",
                          "traces", "profiles"):
                c.execute(f"DELETE FROM {table} WHERE tenant_id=?", (tenant_id,))
