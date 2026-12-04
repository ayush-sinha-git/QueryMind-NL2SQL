"""AST guardrail: blocks anything that is not a plain read-only query and
bounds result size before the SQL is ever executed."""

import sqlglot
from sqlglot import exp

MAX_ROWS = 1000

_SET_OPS = (exp.Union, exp.Intersect, exp.Except)

# Any of these nodes anywhere in the tree rejects the statement.
_FORBIDDEN_NODES = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Merge,
    exp.Create,
    exp.Drop,
    exp.Alter,
    exp.TruncateTable,
    exp.Command,  # PRAGMA, ATTACH, VACUUM etc. parse as generic commands
    exp.Pragma,
    exp.Attach,
    exp.Detach,
    exp.Into,
    exp.Transaction,
    exp.Commit,
    exp.Rollback,
)


class GuardrailViolation(Exception):
    """Raised when SQL fails a guardrail check."""


class SQLGuardrail:
    """Validates SQL and returns it with a bounded LIMIT; raises GuardrailViolation otherwise."""

    def __init__(self, max_rows: int = MAX_ROWS, dialect: str = "sqlite") -> None:
        self.max_rows = max_rows
        self.dialect = dialect

    def check(self, sql: str) -> str:
        """Return the guarded SQL (without trailing semicolon) or raise."""
        tree = self.parse(sql)
        self.assert_read_only(tree)
        tree = self.enforce_limit(tree)
        return tree.sql(dialect=self.dialect)

    def parse(self, sql: str) -> exp.Expression:
        """Parse into exactly one statement (SQLite dialect)."""
        try:
            statements = [s for s in sqlglot.parse(sql, read=self.dialect) if s]
        except sqlglot.errors.ParseError as exc:
            raise GuardrailViolation("Generated SQL is not valid SQLite syntax") from exc
        if len(statements) != 1:
            raise GuardrailViolation("Exactly one SQL statement is allowed")
        return statements[0]

    def assert_read_only(self, tree: exp.Expression) -> None:
        # Check 1: physically block write/DDL/admin nodes anywhere in the AST.
        """Reject non-SELECT roots, forbidden nodes anywhere in the tree, comments and CTEs."""
        if isinstance(tree, (exp.Pragma, exp.Command)) and tree.sql().lstrip().upper().startswith("PRAGMA"):
            raise GuardrailViolation(
                "PRAGMA statements are not allowed; use the read-only table-valued "
                "form inside a SELECT instead, e.g. SELECT * FROM pragma_table_info('film')"
            )
        if not isinstance(tree, (exp.Select, *_SET_OPS)):
            raise GuardrailViolation("Only SELECT statements are allowed")
        for node in tree.walk():
            if isinstance(node, _FORBIDDEN_NODES):
                raise GuardrailViolation(
                    f"Blocked SQL operation: {type(node).__name__.upper()}"
                )
            if node.comments:
                raise GuardrailViolation("SQL comments are not allowed")
        if tree.find(exp.CTE):
            raise GuardrailViolation("CTEs are not allowed")

    def enforce_limit(self, tree: exp.Expression) -> exp.Expression:
        # Check 2: cap result size unless the query collapses to aggregate rows.
        """Add LIMIT 1000, or clamp a larger/non-literal limit; ungrouped aggregates return one row and need none."""
        existing = tree.args.get("limit")
        if existing is not None:
            value = existing.expression
            if (
                isinstance(value, exp.Literal)
                and value.is_int
                and int(value.name) <= self.max_rows
            ):
                return tree
            return tree.limit(self.max_rows, copy=True)  # clamp / replace
        if self._is_aggregate_only(tree):
            return tree
        return tree.limit(self.max_rows, copy=True)

    def _is_aggregate_only(self, tree: exp.Expression) -> bool:
        """True when the query collapses to a single aggregate row (grouped results can still be large)."""
        if isinstance(tree, _SET_OPS):
            return self._is_aggregate_only(tree.left) and self._is_aggregate_only(
                tree.right
            )
        # Grouped results can still be arbitrarily wide, so only ungrouped
        # aggregates (one output row) skip the LIMIT.
        if tree.args.get("group"):
            return False
        for agg in tree.find_all(exp.AggFunc):
            if agg.find_ancestor(exp.Select) is tree:
                return True
        return False
