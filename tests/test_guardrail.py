import pytest

from querymind_gateway.guardrail import GuardrailViolation, SQLGuardrail

guard = SQLGuardrail()


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE customer",
        "DELETE FROM customer",
        "UPDATE customer SET first_name = 'x'",
        "INSERT INTO customer(first_name) VALUES ('x')",
        "SELECT 1; DROP TABLE customer",
        "PRAGMA table_info(customer)",
        "ATTACH DATABASE 'x.db' AS x",
        "SELECT * FROM customer -- hi",
        "WITH c AS (SELECT 1) SELECT * FROM c",
        "SELECT * FROM (DELETE FROM customer)",
    ],
)
def test_blocks_unsafe_sql(sql: str) -> None:
    with pytest.raises(GuardrailViolation):
        guard.check(sql)


def test_appends_limit_without_aggregation() -> None:
    assert guard.check("SELECT * FROM customer;").endswith("LIMIT 1000")


def test_skips_limit_for_ungrouped_aggregate() -> None:
    assert "LIMIT" not in guard.check("SELECT COUNT(*) FROM customer")
    assert "LIMIT" not in guard.check("SELECT SUM(amount) FROM payment")


def test_limits_grouped_aggregate() -> None:
    sql = "SELECT store_id, COUNT(*) FROM customer GROUP BY store_id"
    assert guard.check(sql).endswith("LIMIT 1000")


def test_subquery_aggregate_does_not_skip_limit() -> None:
    sql = "SELECT * FROM customer WHERE id IN (SELECT MAX(id) FROM payment)"
    assert guard.check(sql).endswith("LIMIT 1000")


def test_clamps_oversized_limit_and_keeps_small_one() -> None:
    assert guard.check("SELECT * FROM customer LIMIT 50").endswith("LIMIT 50")
    assert guard.check("SELECT * FROM customer LIMIT 99999").endswith("LIMIT 1000")


def test_pragma_statement_error_points_to_table_valued_form() -> None:
    with pytest.raises(GuardrailViolation, match="pragma_table_info"):
        guard.check("PRAGMA table_info(film)")


def test_pragma_table_function_in_select_is_allowed() -> None:
    assert "pragma_table_info" in guard.check("SELECT name FROM pragma_table_info('film')").lower()
