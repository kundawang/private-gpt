"""Integration tests for read-only enforcement in DatabaseQueryGenerator.

The rejection path is proven to perform *zero* database executions by
patching the engine/connection layer with mocks that fail loudly if any
SQL is ever sent to a database. Legal SELECTs still flow through the same
mocked connection and produce the same QueryResult shape as before.
"""

from collections.abc import Sequence
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from private_gpt.components.database.sql_guard import ReadOnlySqlViolation
from private_gpt.components.tabular.database_query_generator import (
    DatabaseQueryGenerator,
    ErrorQueryResult,
    QueryResult,
)

POSTGRES_URL = "postgresql://user:pass@localhost:5432/testdb"
MYSQL_URL = "mysql+pymysql://user:pass@localhost:3306/testdb?charset=utf8mb4"
MSSQL_URL = (
    "mssql+pyodbc://user:pass@server:1433/testdb?driver=ODBC+Driver+18+for+SQL+Server"
)

DIALECT_URLS = [POSTGRES_URL, MYSQL_URL, MSSQL_URL]


class _RecordingCursor:
    """Fake SQLAlchemy result recording the SQL statements it executed."""

    def __init__(self, rows: Sequence[Any], columns: Sequence[str]) -> None:
        self._rows = list(rows)
        self._columns = list(columns)

    def keys(self) -> list[str]:
        return self._columns

    def fetchall(self) -> list[Any]:
        return list(self._rows)

    def fetchmany(self, size: int) -> list[Any]:
        batch = self._rows[:size]
        del self._rows[:size]
        return batch

    def close(self) -> None:
        pass


class _RecordingConnection:
    """Fake SQLAlchemy connection that records every executed statement."""

    def __init__(
        self,
        rows: Sequence[Any] = ((1,),),
        columns: Sequence[str] = ("one",),
    ) -> None:
        self.closed = False
        self.executed_sql: list[str] = []
        self._rows = rows
        self._columns = columns

    def execute(self, statement: Any, *_args: Any, **_kwargs: Any) -> _RecordingCursor:
        self.executed_sql.append(str(statement))
        return _RecordingCursor(self._rows, self._columns)

    def execution_options(self, **_kwargs: Any) -> "_RecordingConnection":
        return self

    def close(self) -> None:
        self.closed = True


def _patch_database_layer(connection: _RecordingConnection) -> Any:
    """Patch engine creation so no real database is ever contacted."""
    engine = MagicMock(name="mock_engine")
    engine.connect.return_value = connection
    engine.dialect.name = "postgresql"
    engine.dispose = MagicMock()
    return patch(
        "private_gpt.components.tabular.database_query_generator."
        "create_engine_for_connection_string",
        return_value=engine,
    )


# SQL payloads that must never reach a connection in read-only mode.
DANGEROUS_SQL = [
    "SELECT 1; DROP TABLE users",
    "SELECT 1; DELETE FROM users",
    "SELECT 1; SELECT 2",
    "WITH x AS (DELETE FROM users RETURNING id) SELECT * FROM x",
    "SELECT * INTO secret_table FROM users",
    "INSERT INTO users (id) VALUES (1)",
    "UPDATE users SET name = 'x'",
    "DELETE FROM users",
    "CREATE TABLE t (id INT)",
    "ALTER TABLE users ADD COLUMN c INT",
    "TRUNCATE TABLE users",
    "GRANT SELECT ON users TO bob",
    "CALL do_evil()",
    "SELECT * FROM users WHERE id = 1 FOR UPDATE",
    "SELECT 'unterminated",
    "SELECT FROM (((",
    "   ",
]


@pytest.mark.parametrize("sql", DANGEROUS_SQL)
def test_readonly_rejection_executes_nothing(sql: str) -> None:
    generator = DatabaseQueryGenerator(POSTGRES_URL, is_readonly=True)
    connection = _RecordingConnection()

    with _patch_database_layer(connection) as create_engine:
        with pytest.raises(ReadOnlySqlViolation):
            generator._query(sql)
        generator.close()

    # The rejection path must not create an engine, open a connection or
    # execute any statement whatsoever.
    create_engine.assert_not_called()
    assert connection.executed_sql == []
    assert not connection.closed  # close() was never even reachable


@pytest.mark.parametrize("url", DIALECT_URLS)
def test_readonly_rejection_before_connection_across_dialects(url: str) -> None:
    generator = DatabaseQueryGenerator(url, is_readonly=True)
    connection = _RecordingConnection()

    with (
        _patch_database_layer(connection) as create_engine,
        pytest.raises(ReadOnlySqlViolation),
    ):
        generator._query("SELECT 1; DROP TABLE users")

    create_engine.assert_not_called()
    assert connection.executed_sql == []
    generator.close()


def test_legal_select_still_executes_in_readonly_mode() -> None:
    generator = DatabaseQueryGenerator(POSTGRES_URL, is_readonly=True)
    connection = _RecordingConnection(rows=[(1, "alice")], columns=["id", "name"])

    with _patch_database_layer(connection):
        result = generator._query("SELECT id, name FROM users")

    assert isinstance(result, QueryResult)
    assert result.error is None
    assert result.row_count == 1
    assert result.columns == ["id", "name"]
    assert result.rows == [(1, "alice")]
    # Exactly one statement reached the connection, wrapped by the existing
    # read-only transaction template -- same shape as before the guard.
    assert len(connection.executed_sql) == 1
    assert "SELECT id, name FROM users" in connection.executed_sql[0]
    generator.close()


def test_nested_select_executes_in_readonly_mode() -> None:
    generator = DatabaseQueryGenerator(POSTGRES_URL, is_readonly=True)
    connection = _RecordingConnection()

    nested = (
        "SELECT * FROM (SELECT id FROM users) t "
        "WHERE id IN (SELECT user_id FROM orders)"
    )
    with _patch_database_layer(connection):
        result = generator._query(nested)

    assert result.error is None
    assert len(connection.executed_sql) == 1
    generator.close()


@pytest.mark.parametrize(
    "fenced",
    [
        "```sql\nSELECT id, name FROM users\n```",
        "```\nSELECT id, name FROM users\n```",
        "```sql\nSELECT * FROM (SELECT id FROM users) t\n```",
    ],
)
def test_markdown_fenced_select_is_extracted_then_executed(
    fenced: str,
) -> None:
    # The LLM routinely wraps SQL in markdown fences; extraction must run
    # before the guard so a legitimate fenced SELECT is not false-rejected.
    generator = DatabaseQueryGenerator(POSTGRES_URL, is_readonly=True)
    connection = _RecordingConnection(rows=[(1, "alice")], columns=["id", "name"])

    with _patch_database_layer(connection):
        result = generator._query(fenced)

    assert result.error is None
    assert result.row_count == 1
    assert len(connection.executed_sql) == 1
    generator.close()


@pytest.mark.parametrize(
    "fenced",
    [
        "```sql\nSELECT 1; DROP TABLE users\n```",
        "```\nDELETE FROM users\n```",
        "```sql\nWITH x AS (DELETE FROM users RETURNING id) SELECT * FROM x\n```",
    ],
)
def test_markdown_fenced_danger_is_still_rejected_without_execution(
    fenced: str,
) -> None:
    # Fences must not hide a dangerous statement: extraction first, then the
    # guard rejects the payload before any connection is opened.
    generator = DatabaseQueryGenerator(POSTGRES_URL, is_readonly=True)
    connection = _RecordingConnection()

    with (
        _patch_database_layer(connection) as create_engine,
        pytest.raises(ReadOnlySqlViolation),
    ):
        generator._query(fenced)

    create_engine.assert_not_called()
    assert connection.executed_sql == []
    generator.close()


def test_non_readonly_mode_does_not_block_writes() -> None:
    # The guard must be a no-op when read-only mode is disabled: behaviour
    # (including execution of DML) stays fully compatible.
    generator = DatabaseQueryGenerator(POSTGRES_URL, is_readonly=False)
    connection = _RecordingConnection(rows=[], columns=[])

    with _patch_database_layer(connection):
        result = generator._query("DELETE FROM users WHERE id = 1")

    assert result.error is None
    assert len(connection.executed_sql) == 1
    assert "DELETE FROM users" in connection.executed_sql[0]
    generator.close()


def test_non_readonly_mode_still_runs_stacked_sql() -> None:
    generator = DatabaseQueryGenerator(POSTGRES_URL, is_readonly=False)
    connection = _RecordingConnection()

    with _patch_database_layer(connection):
        result = generator._query("SELECT 1; DROP TABLE users")

    assert result.error is None
    assert len(connection.executed_sql) == 1
    generator.close()


def test_is_readonly_query_helper_matches_policy() -> None:
    generator = DatabaseQueryGenerator(POSTGRES_URL, is_readonly=True)

    assert generator._is_readonly_query("SELECT * FROM users") is True
    assert generator._is_readonly_query("WITH c AS (SELECT 1) SELECT * FROM c") is True
    assert generator._is_readonly_query("SELECT 1; DROP TABLE t") is False
    assert (
        generator._is_readonly_query(
            "WITH x AS (DELETE FROM t RETURNING id) SELECT * FROM x"
        )
        is False
    )
    assert generator._is_readonly_query("SELECT * INTO t FROM s") is False
    assert generator._is_readonly_query("not valid sql (((") is False
    generator.close()


@pytest.mark.asyncio
async def test_query_loop_returns_error_result_without_execution() -> None:
    """The NL query path turns violations into error QueryResults.

    No retries and no connections: the error is deterministic and the
    builder renders it through its existing error-feedback channel.
    """
    generator = DatabaseQueryGenerator(POSTGRES_URL, is_readonly=True)
    connection = _RecordingConnection()

    schema = MagicMock()

    async def _always_dangerous(*_args: Any, **_kwargs: Any) -> str:
        return "SELECT 1; DELETE FROM users"

    with (
        _patch_database_layer(connection) as create_engine,
        patch.object(generator, "_extract_database_schema", return_value=[schema]),
        patch.object(generator, "generate_sql_query", side_effect=_always_dangerous),
    ):
        result = await generator.query("remove everyone")

    assert result.row_count == -1
    assert isinstance(result.error, ErrorQueryResult)
    assert "exactly one statement" in str(result.error)
    create_engine.assert_not_called()
    assert connection.executed_sql == []
    generator.close()


@pytest.mark.asyncio
async def test_query_loop_rejects_fenced_danger_without_execution() -> None:
    # Markdown wrapping must not smuggle a stacked statement past the guard.
    generator = DatabaseQueryGenerator(POSTGRES_URL, is_readonly=True)
    connection = _RecordingConnection()
    schema = MagicMock()

    async def _fenced_danger(*_args: Any, **_kwargs: Any) -> str:
        return "```sql\nSELECT 1; DROP TABLE users\n```"

    with (
        _patch_database_layer(connection) as create_engine,
        patch.object(generator, "_extract_database_schema", return_value=[schema]),
        patch.object(generator, "generate_sql_query", side_effect=_fenced_danger),
    ):
        result = await generator.query("drop it")

    assert result.row_count == -1
    assert isinstance(result.error, ErrorQueryResult)
    create_engine.assert_not_called()
    assert connection.executed_sql == []
    generator.close()


@pytest.mark.asyncio
async def test_query_loop_legal_fenced_select_passes_guard() -> None:
    generator = DatabaseQueryGenerator(POSTGRES_URL, is_readonly=True, max_retries=1)
    connection = _RecordingConnection(rows=[(7,)], columns=["n"])
    schema = MagicMock()

    async def _fenced_select(*_args: Any, **_kwargs: Any) -> str:
        return "```sql\nSELECT 7 AS n\n```"

    with (
        _patch_database_layer(connection),
        patch.object(generator, "_extract_database_schema", return_value=[schema]),
        patch.object(generator, "generate_sql_query", side_effect=_fenced_select),
    ):
        result = await generator.query("lucky number")

    assert result.error is None
    assert result.row_count == 1
    assert len(connection.executed_sql) >= 1
    generator.close()


@pytest.mark.asyncio
async def test_query_loop_legal_select_passes_guard_and_executes() -> None:
    generator = DatabaseQueryGenerator(POSTGRES_URL, is_readonly=True, max_retries=1)
    connection = _RecordingConnection(rows=[(42,)], columns=["answer"])
    schema = MagicMock()

    async def _always_select(*_args: Any, **_kwargs: Any) -> str:
        return "SELECT 42 AS answer"

    with (
        _patch_database_layer(connection),
        patch.object(generator, "_extract_database_schema", return_value=[schema]),
        patch.object(generator, "generate_sql_query", side_effect=_always_select),
    ):
        result = await generator.query("the answer")

    assert result.error is None
    assert result.row_count == 1
    assert result.rows == [(42,)]
    assert len(connection.executed_sql) >= 1
    generator.close()
