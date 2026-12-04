"""Pluggable database connectors.

Every backend is described by an adapter: its SQL dialect (used by the AST
guardrail and the SQL prompt), how it connects (file upload vs. connection
settings) and how a read-only executor is built. SQLite is fully implemented;
the other connectors are registered with their dialect and required settings so
a client's preferred database can be enabled by implementing one class.
"""

import os
from dataclasses import dataclass, field
from typing import Any

from querymind_gateway.execution import SQLiteExecutor


class ConnectorNotAvailable(Exception):
    """The connector is registered but its driver/executor is not implemented yet."""


@dataclass(frozen=True)
class ConnectorSpec:
    """Static description of one database connector.

    key: value of QUERYMIND_DB_CONNECTOR. dialect: sqlglot dialect used by the
    guardrail. connection: "file" (upload) or "settings" (host/credentials).
    implemented: whether a read-only executor exists in this build.
    """
    key: str
    label: str
    dialect: str  # sqlglot dialect name
    connection: str  # "file" (upload) or "settings" (host/credentials)
    implemented: bool
    settings: tuple[str, ...] = field(default_factory=tuple)
    notes: str = ""

    def describe(self, active: str) -> dict[str, Any]:
        """JSON-ready summary for the /connectors endpoint and the UI picker."""
        return {
            "key": self.key,
            "label": self.label,
            "dialect": self.dialect,
            "connection": self.connection,
            "status": "available" if self.implemented else "configurable",
            "active": self.key == active,
            "settings": list(self.settings),
            "notes": self.notes,
        }


_NETWORK_SETTINGS = ("host", "port", "database", "user", "password (secret ref)", "ssl mode")

# Registry of known connectors. Adding a backend = one entry here plus a
# read-only executor in build_executor(); retrieval, guardrail, repair loop
# and UI are database-independent.
CONNECTORS: dict[str, ConnectorSpec] = {
    "sqlite": ConnectorSpec(
        "sqlite", "SQLite (file upload)", "sqlite", "file", True,
        notes="Upload a .db/.sqlite file; opened read-only.",
    ),
    "postgres": ConnectorSpec(
        "postgres", "PostgreSQL", "postgres", "settings", False, _NETWORK_SETTINGS,
        "Connect with a read-only role; statements run in a READ ONLY transaction.",
    ),
    "mysql": ConnectorSpec(
        "mysql", "MySQL / MariaDB", "mysql", "settings", False, _NETWORK_SETTINGS,
        "Connect with a SELECT-only user.",
    ),
    "sqlserver": ConnectorSpec(
        "sqlserver", "Microsoft SQL Server", "tsql", "settings", False,
        _NETWORK_SETTINGS + ("driver",), "Connect with a db_datareader login.",
    ),
    "snowflake": ConnectorSpec(
        "snowflake", "Snowflake", "snowflake", "settings", False,
        ("account", "warehouse", "database", "schema", "role", "user", "key / secret ref"),
        "Use a read-only role and a dedicated warehouse.",
    ),
}
DEFAULT_CONNECTOR = "sqlite"


def active_connector() -> ConnectorSpec:
    """Connector selected by QUERYMIND_DB_CONNECTOR (defaults to SQLite)."""
    key = os.getenv("QUERYMIND_DB_CONNECTOR", DEFAULT_CONNECTOR).strip().lower()
    return CONNECTORS.get(key, CONNECTORS[DEFAULT_CONNECTOR])


def list_connectors() -> list[dict[str, Any]]:
    """All registered connectors, with the active one flagged."""
    active = active_connector().key
    return [spec.describe(active) for spec in CONNECTORS.values()]


def build_executor(spec: ConnectorSpec | None = None):
    """Return the read-only executor for a connector.

    Raises ConnectorNotAvailable for registered-but-unimplemented backends so the
    API can report a clear 503 instead of failing at query time.
    """
    spec = spec or active_connector()
    if spec.key == "sqlite":
        return SQLiteExecutor()
    raise ConnectorNotAvailable(
        f"The {spec.label} connector is configured but its driver is not installed in "
        f"this build. SQLite is available now; {spec.label} needs a read-only "
        f"executor implementation for dialect '{spec.dialect}'."
    )
