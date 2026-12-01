"""Unit tests for the strict read-only SQL guard.

These tests never open a database connection: the guard is pure parsing.
Multi-dialect samples cover nested queries, data-modifying CTEs, stacked
statements and comment/string boundaries that keyword-based checks miss.
"""

import pytest

from private_gpt.components.database.sql_guard import (
    ReadOnlySqlViolation,
    is_readonly_sql,
    validate_readonly_sql,
)

# (label, sql, dialect) -- every entry must be accepted unchanged.
ALLOWED_QUERIES: list[tuple[str, str, str | None]] = [
    ("simple select", "SELECT 1", None),
    ("select with where", "SELECT id, name FROM users WHERE active = TRUE", None),
    (
        "nested subquery",
        "SELECT * FROM (SELECT id FROM users) t WHERE id IN "
        "(SELECT user_id FROM orders)",
        None,
    ),
    (
        "deeply nested postgres",
        "SELECT id FROM (SELECT * FROM (SELECT id FROM users) a) b",
        "postgres",
    ),
    (
        "correlated subquery mysql",
        "SELECT u.id, (SELECT COUNT(*) FROM orders o WHERE o.user_id = u.id) "
        "AS n_orders FROM users u",
        "mysql",
    ),
    ("benign CTE", "WITH c AS (SELECT id FROM users) SELECT * FROM c", None),
    (
        "chained benign CTEs",
        "WITH a AS (SELECT 1 AS x), b AS (SELECT x FROM a) SELECT * FROM b",
        "tsql",
    ),
    ("union", "SELECT id FROM a UNION SELECT id FROM b", None),
    ("union all", "SELECT id FROM a UNION ALL SELECT id FROM b", "postgres"),
    ("intersect", "SELECT id FROM a INTERSECT SELECT id FROM b", None),
    ("except", "SELECT id FROM a EXCEPT SELECT id FROM b", None),
    ("cte feeding union", "WITH c AS (SELECT 1) SELECT * FROM c UNION SELECT 2", None),
    ("parenthesised select", "(SELECT 1)", None),
    ("join", "SELECT a.id FROM a JOIN b ON a.id = b.a_id", "mysql"),
    (
        "line comments around select",
        "-- leading comment\nSELECT id FROM users -- trailing comment\n",
        None,
    ),
    (
        "stacked drop neutralised by line comment",
        "SELECT 1 -- ; DROP TABLE users\n",
        None,
    ),
    (
        "stacked drop neutralised by block comment",
        "SELECT 1 /* ; DROP TABLE users */",
        None,
    ),
    (
        "block comment around select",
        "/* leading */ SELECT id FROM users /* trailing */",
        "tsql",
    ),
    (
        "mysql hash comment",
        "# leading hash comment\nSELECT id FROM users",
        "mysql",
    ),
    (
        "semicolon inside string literal",
        "SELECT 'a;b;c' AS marker FROM users",
        None,
    ),
    (
        "comment-like text inside string",
        "SELECT '-- not a comment; DROP TABLE t' AS s",
        "postgres",
    ),
    (
        "stacked-looking text inside string",
        "SELECT 'SELECT 1; DELETE FROM t' AS payload",
        None,
    ),
    (
        "trailing semicolon",
        "SELECT id FROM users;",
        None,
    ),
    (
        "db2 catalog select",
        "SELECT * FROM SYSIBM.SYSDUMMY1",
        None,
    ),
    (
        "window function",
        "SELECT ROW_NUMBER() OVER (PARTITION BY dept ORDER BY salary DESC) "
        "AS rn FROM employees",
        "tsql",
    ),
    (
        "case expression",
        "SELECT CASE WHEN x > 0 THEN 'pos' ELSE 'neg' END FROM t",
        "mysql",
    ),
]

# (label, sql, dialect) -- every entry must be rejected, never executed.
REJECTED_QUERIES: list[tuple[str, str, str | None]] = [
    # Stacked statements, including the exact first-statement bypass
    (
        "stacked drop after select",
        "SELECT * FROM users; DROP TABLE users",
        None,
    ),
    (
        "stacked delete after select postgres",
        "SELECT 1; DELETE FROM users",
        "postgres",
    ),
    (
        "stacked update mysql",
        "SELECT 1; UPDATE users SET name = 'x'",
        "mysql",
    ),
    (
        "stacked drop tsql",
        "SELECT 1; DROP TABLE users;",
        "tsql",
    ),
    ("two stacked selects", "SELECT 1; SELECT 2", None),
    (
        "stacked after benign CTE",
        "WITH c AS (SELECT 1) SELECT * FROM c; DELETE FROM t",
        None,
    ),
    # Data-modifying CTEs hidden behind an outer SELECT
    (
        "delete CTE postgres",
        "WITH x AS (DELETE FROM users RETURNING id) SELECT * FROM x",
        "postgres",
    ),
    (
        "update CTE postgres",
        "WITH u AS (UPDATE users SET a = 1 RETURNING id) SELECT * FROM u",
        "postgres",
    ),
    (
        "insert CTE postgres",
        "WITH ins AS (INSERT INTO t VALUES (1) RETURNING id) SELECT * FROM ins",
        "postgres",
    ),
    (
        "nested data-modifying CTE",
        "WITH a AS (WITH b AS (DELETE FROM t RETURNING id) "
        "SELECT * FROM b) SELECT * FROM a",
        "postgres",
    ),
    # SELECT INTO
    ("select into tsql", "SELECT * INTO new_table FROM users", "tsql"),
    ("select into postgres", "SELECT * INTO new_table FROM users", "postgres"),
    ("select into variable mysql", "SELECT COUNT(*) INTO @c FROM users", "mysql"),
    # Plain DML
    ("insert", "INSERT INTO users (id) VALUES (1)", None),
    ("update", "UPDATE users SET name = 'x' WHERE id = 1", None),
    ("delete", "DELETE FROM users WHERE id = 1", None),
    (
        "upsert",
        "INSERT INTO t VALUES (1) ON CONFLICT (id) DO UPDATE SET a = 1",
        "postgres",
    ),
    (
        "merge",
        "MERGE INTO users USING src ON users.id = src.id WHEN MATCHED THEN DELETE",
        None,
    ),
    ("truncate", "TRUNCATE TABLE users", None),
    ("mysql replace", "REPLACE INTO users (id) VALUES (1)", "mysql"),
    # Plain DDL
    ("create table", "CREATE TABLE t (id INT)", None),
    ("alter table", "ALTER TABLE t ADD COLUMN c INT", None),
    ("drop table", "DROP TABLE t", None),
    # Access / session / transaction control
    ("grant", "GRANT SELECT ON users TO bob", None),
    ("revoke", "REVOKE SELECT ON users FROM bob", None),
    ("set", "SET x = 1", None),
    ("use", "USE other_database", "mysql"),
    ("begin", "BEGIN", None),
    ("commit", "COMMIT", None),
    ("rollback", "ROLLBACK", None),
    ("call", "CALL do_evil()", None),
    ("exec proc", "EXEC sp_who", "tsql"),
    ("show", "SHOW TABLES", None),
    ("explain", "EXPLAIN SELECT 1", None),
    ("copy", "COPY t FROM '/tmp/x.csv'", "postgres"),
    # Row locks inside a SELECT
    ("select for update", "SELECT * FROM users WHERE id = 1 FOR UPDATE", "postgres"),
    # Comment/string boundary attacks
    (
        "comment between two live statements",
        "SELECT 1 /* hi */; DROP TABLE users -- x",
        None,
    ),
    (
        "real semicolon after string",
        "SELECT ';' ; DROP TABLE t",
        None,
    ),
    # Unparseable / unreliable input -> fail closed
    ("unterminated string", "SELECT 'unterminated", None),
    ("garbled tokens", "SELECT FROM (((", None),
    ("bare hashes", "###", None),
    ("empty string", "   ", None),
    ("only semicolons", ";;;", None),
    ("only a comment", "-- just a comment", None),
    ("only a block comment", "/* nothing here */", None),
]


@pytest.mark.parametrize(
    ("label", "sql", "dialect"),
    ALLOWED_QUERIES,
    ids=[case[0] for case in ALLOWED_QUERIES],
)
def test_allows_genuine_readonly_queries(
    label: str, sql: str, dialect: str | None
) -> None:
    validate_readonly_sql(sql, dialect=dialect)
    assert is_readonly_sql(sql, dialect=dialect) is True


@pytest.mark.parametrize(
    ("label", "sql", "dialect"),
    REJECTED_QUERIES,
    ids=[case[0] for case in REJECTED_QUERIES],
)
def test_rejects_every_non_readonly_or_unreliable_input(
    label: str, sql: str, dialect: str | None
) -> None:
    with pytest.raises(ReadOnlySqlViolation):
        validate_readonly_sql(sql, dialect=dialect)
    assert is_readonly_sql(sql, dialect=dialect) is False


@pytest.mark.parametrize("dialect", ["postgres", "mysql", "tsql", None])
def test_stacked_statements_reported_with_count(dialect: str | None) -> None:
    with pytest.raises(ReadOnlySqlViolation, match="exactly one statement"):
        validate_readonly_sql("SELECT 1; SELECT 2; SELECT 3", dialect=dialect)


def test_empty_input_message() -> None:
    with pytest.raises(ReadOnlySqlViolation, match="empty SQL statement"):
        validate_readonly_sql("")


def test_parse_failure_message_explains_fail_closed_policy() -> None:
    with pytest.raises(ReadOnlySqlViolation, match="cannot reliably parse"):
        validate_readonly_sql("SELECT FROM (((")


def test_violation_is_a_value_error() -> None:
    # Callers that already catch ValueError keep working unchanged.
    with pytest.raises(ValueError):
        validate_readonly_sql("DROP TABLE t")
