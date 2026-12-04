"""Database profile built at index time: table overview, date coverage,
sample questions and upload warnings. Reads schema and aggregate stats only."""

import re
import sqlite3
from pathlib import Path
from typing import Any

from querymind_gateway.schema_context import ForeignKeyMapping, TableMetadata

# Heuristics used to recognise date columns, ids, money-like measures and
# descriptive labels from names/types alone (no data sampling).
_DATE_NAME = re.compile(r"(date|time|_at$|^created|^updated|timestamp)", re.I)
_DATE_TYPE = re.compile(r"(date|time)", re.I)
_ISO = re.compile(r"^\d{4}-\d{2}-\d{2}")
_ID_COL = re.compile(r"(^|_)id$", re.I)
_STRONG_MEASURE = re.compile(
    r"(amount|total|price|cost|revenue|sales|salary|balance|profit|spend|fee)", re.I
)
_WEAK_MEASURE = re.compile(r"(quantity|qty|rate|score|duration|length|units|count)", re.I)
# Bookkeeping timestamps say nothing about the business data's period.
_AUDIT_DATE = re.compile(r"(last_update|updated|modified|created_by|etl|load)", re.I)
_LABEL = re.compile(r"(name|title|description|category|type|status|city|country|region)", re.I)
_NUMERIC_TYPE = re.compile(r"(int|real|float|double|numeric|decimal|number)", re.I)
MAX_SUGGESTIONS = 6
MAX_COVERAGE = 12


def _q(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _words(name: str) -> str:
    return name.replace("_", " ").strip().lower()


def _singular(name: str) -> str:
    w = _words(name)
    if w.endswith("ies"):
        return w[:-3] + "y"
    if w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _is_date_column(column) -> bool:
    """True for date/time-looking columns, ignoring audit timestamps."""
    if _AUDIT_DATE.search(column.name):
        return False
    return bool(_DATE_TYPE.search(column.data_type) or _DATE_NAME.search(column.name))


def build_profile(
    database_path: str | Path,
    tables: list[TableMetadata],
    relationships: list[ForeignKeyMapping],
) -> dict[str, Any]:
    """Summarise a database for the overview card and the SQL prompt.

    Runs read-only COUNT/MIN/MAX queries (query_only pragma) and returns a JSON-ready
    dict: per-table row counts, date coverage per column (ISO text dates spanning more
    than one day), warnings (empty tables, no foreign keys, very large schemas) and
    suggested starter questions. No row values are stored.
    """
    path = Path(database_path).resolve()
    table_info: list[dict[str, Any]] = []
    coverage: list[dict[str, Any]] = []
    warnings: list[str] = []
    counts: dict[str, int] = {}
    with sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True) as connection:
        connection.execute("PRAGMA query_only = ON")
        for table in tables:
            try:
                count = connection.execute(
                    f"SELECT COUNT(*) FROM {_q(table.name)}"
                ).fetchone()[0]
            except sqlite3.Error:
                count = 0
            counts[table.name] = count
            table_info.append(
                {"name": table.name, "rows": count, "columns": len(table.columns)}
            )
            if count == 0:
                continue
            for column in table.columns:
                if len(coverage) >= MAX_COVERAGE or not _is_date_column(column):
                    continue
                try:
                    low, high = connection.execute(
                        f"SELECT MIN({_q(column.name)}), MAX({_q(column.name)}) "
                        f"FROM {_q(table.name)}"
                    ).fetchone()
                except sqlite3.Error:
                    continue
                if (
                    isinstance(low, str) and isinstance(high, str)
                    and _ISO.match(low) and _ISO.match(high)
                    and low[:10] != high[:10]  # a single day says nothing about the period
                ):
                    coverage.append(
                        {"table": table.name, "column": column.name,
                         "min": low[:10], "max": high[:10]}
                    )
    empty = [t["name"] for t in table_info if t["rows"] == 0]
    if empty:
        warnings.append(
            f"{len(empty)} empty table(s): {', '.join(empty[:6])}"
            + ("…" if len(empty) > 6 else "")
        )
    if tables and not relationships:
        warnings.append(
            "No foreign keys are declared, so QueryMind cannot infer joins "
            "automatically; add business definitions for important joins."
        )
    if len(tables) > 60:
        warnings.append(
            f"{len(tables)} tables: very large schemas reduce question-to-table "
            "matching accuracy."
        )
    return {
        "tables": sorted(table_info, key=lambda t: -t["rows"]),
        "table_count": len(tables),
        "relationship_count": len(relationships),
        "total_rows": sum(counts.values()),
        "date_coverage": coverage,
        "warnings": warnings,
        "suggested_questions": suggest_questions(tables, relationships, counts, coverage),
    }


def suggest_questions(
    tables: list[TableMetadata],
    relationships: list[ForeignKeyMapping],
    counts: dict[str, int],
    coverage: list[dict[str, Any]],
) -> list[str]:
    """Deterministic, schema-derived starter questions (no LLM call at index time)."""
    by_name = {t.name: t for t in tables}
    dated = {c["table"] for c in coverage}

    def numeric(t: TableMetadata):
        return [
            c for c in t.columns
            if not _ID_COL.search(c.name) and not c.primary_key
            and _NUMERIC_TYPE.search(c.data_type)
        ]

    def best_measure(t: TableMetadata):
        cols = numeric(t)
        strong = [c for c in cols if _STRONG_MEASURE.search(c.name)]
        return (strong or [c for c in cols if _WEAK_MEASURE.search(c.name)] or [None])[0], bool(strong)

    def label_of(t: TableMetadata):
        for c in t.columns:
            if _LABEL.search(c.name) and not _ID_COL.search(c.name):
                return c
        return None

    populated = [t for t in tables if counts.get(t.name, 0) > 0]
    # Fact tables: a money-like measure, preferring ones that are dated and linked
    # to a descriptive table (orders/payments/invoices beat catalogue tables).
    def score(t: TableMetadata, m) -> tuple:
        """Rank a candidate fact table; higher is a better source of sample questions."""
        linked = any(r.from_table == t.name and r.to_table in by_name for r in relationships)
        revenue = bool(re.search(r"(amount|total|revenue|sales)", m.name, re.I))
        return (2 * (t.name in dated) + linked + revenue, counts[t.name])

    facts = []
    for t in populated:
        m, strong = best_measure(t)
        if m is not None and strong:
            facts.append((t, m))
    facts.sort(key=lambda tm: score(*tm), reverse=True)
    facts = [tm for tm in facts if score(*tm)[0] >= 2]  # skip catalogue-style tables
    out: list[str] = []
    for fact, m in facts[:2]:
        measure = _words(m.name)
        total = f"combined {measure}" if measure.startswith("total") else f"total {measure}"
        dims = sorted(
            {r.to_table for r in relationships
             if r.from_table == fact.name and r.to_table in by_name
             and counts.get(r.to_table, 0) > 0 and label_of(by_name[r.to_table])},
            key=lambda d: -counts[d],
        )
        if dims:
            out.append(f"Which {_singular(dims[0])} has the highest {total} in {_words(fact.name)}?")
        if fact.name in dated:
            out.append(f"Show {total} per month from {_words(fact.name)}.")
        else:
            out.append(f"What is the {total} and the average {measure} in {_words(fact.name)}?")
    for t in sorted(populated, key=lambda t: -counts[t.name])[:2]:
        out.append(f"How many records are in the {_words(t.name)} table?")
    for t in populated:
        lab = label_of(t)
        if lab:
            out.append(f"List 10 rows of the {_words(t.name)} table with their {_words(lab.name)}.")
            break
    out.append("How many rows are in each table?")
    seen: set[str] = set()
    return [q for q in out if not (q in seen or seen.add(q))][:MAX_SUGGESTIONS]


def coverage_lines(profile: dict[str, Any] | None, tables: set[str] | None = None) -> list[str]:
    """Human-readable date ranges, optionally limited to some tables."""
    if not profile:
        return []
    lines = []
    for c in profile.get("date_coverage", []):
        if tables is None or c["table"] in tables:
            lines.append(f"{c['table']}.{c['column']}: {c['min']} to {c['max']}")
    return lines
