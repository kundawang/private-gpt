"""Strict read-only validation for model-generated SQL.

The database AI tool runs in read-only mode by default. Relying on the
database driver to reject writes is not enough -- some dialects execute
stacked statements inside a single call, and transaction-level read-only
guards are only available for a subset of backends. This module validates
the *complete* SQL text before any database call is made, using a parsed
AST rather than keyword matching, so that comments and string literals
cannot smuggle statements past the check.

The policy is intentionally strict (fail-closed):

* exactly **one** statement is allowed -- stacked statements (even two
  ``SELECT``s) are rejected;
* that statement must be a genuine read-only query (``SELECT`` /
  ``WITH ... SELECT`` / set operations such as ``UNION``);
* any data-modifying node anywhere in the tree rejects the query, which
  covers data-modifying CTEs (``WITH x AS (DELETE ...) SELECT ...``);
* ``SELECT ... INTO`` (which creates/populates a table or binds a
  variable) is rejected;
* every DDL/DML statement (``INSERT``, ``UPDATE``, ``DELETE``, ``MERGE``,
  ``TRUNCATE``, ``CREATE``, ``ALTER``, ``DROP``, ``GRANT``, ...) is
  rejected;
* anything that cannot be reliably parsed for the target dialect --
  including tokenizer failures and vendor syntax sqlglot can only model
  as an opaque ``Command`` -- is rejected instead of being optimistically
  executed.
"""

from __future__ import annotations

import contextlib

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

# Top-level statement shapes that return a result set without modifying
# data. ``Subquery`` covers a parenthesised single ``SELECT`` such as
# ``(SELECT 1)``; the other entries cover SELECT, ``WITH ... SELECT`` and
# set operations (UNION/INTERSECT/EXCEPT and their ALL variants).
_ALLOWED_ROOT_EXPRESSIONS: tuple[type[exp.Expression], ...] = (
    exp.Select,
    exp.Subquery,
    exp.Union,
    exp.Intersect,
    exp.Except,
)

# Side-effectful expression types that are not DML subclasses and whose
# presence anywhere in the tree must reject the query (e.g. a SELECT
# containing ``FOR UPDATE`` carries a ``Lock`` node). Names are resolved
# defensively so the guard keeps working across sqlglot versions.
_EXTRA_FORBIDDEN_EXPRESSION_NAMES: tuple[str, ...] = (
    # DDL that is not modelled under exp.DDL in every sqlglot version
    "Create",
    "Alter",
    "Drop",
    "TruncateTable",
    "RenameTable",
    # Access / session / transaction control
    "Command",  # opaque vendor syntax: CALL, SHOW, EXEC, REPLACE, ...
    "Grant",
    "Revoke",
    "Set",
    "Use",
    "Lock",
    "Commit",
    "Rollback",
    "Savepoint",
    "Transaction",  # BEGIN / START TRANSACTION
    # SELECT ... INTO <table or variable>
    "Into",
)

_FORBIDDEN_EXPRESSIONS: tuple[type[exp.Expression], ...] = tuple(
    expression_class
    for expression_class in (
        # exp.DML is the common base of Insert/Update/Delete/Merge/Copy and
        # any future write statement sqlglot adds under it.
        exp.DML,
        *(getattr(exp, name, None) for name in _EXTRA_FORBIDDEN_EXPRESSION_NAMES),
    )
    if expression_class is not None
)


class ReadOnlySqlViolation(ValueError):
    """Raised when SQL fails the strict read-only policy."""


def _validate_single_readonly(statement: exp.Expression) -> None:
    if not isinstance(statement, _ALLOWED_ROOT_EXPRESSIONS):
        raise ReadOnlySqlViolation(
            "Read-only mode allows exactly one read-only query "
            f"(got a {type(statement).__name__} statement)."
        )

    for node in statement.walk():
        if isinstance(node, _FORBIDDEN_EXPRESSIONS):
            raise ReadOnlySqlViolation(
                f"Read-only mode forbids statements containing {type(node).__name__}."
            )


def validate_readonly_sql(sql: str, dialect: str | None = None) -> None:
    """Validate that ``sql`` is a single, strictly read-only query.

    Raises :class:`ReadOnlySqlViolation` for every policy violation or
    unparseable input. Does not touch any database connection.
    """
    if sql is None or not sql.strip():
        raise ReadOnlySqlViolation("Read-only mode received an empty SQL statement.")

    try:
        statements = sqlglot.parse(sql, dialect=dialect)
    except SqlglotError as error:
        # Covers ParseError, TokenError (e.g. unterminated strings) and
        # UnsupportedError: anything we cannot parse reliably is rejected.
        raise ReadOnlySqlViolation(
            f"Read-only mode cannot reliably parse the generated SQL: {error}"
        ) from error

    # Trailing semicolons produce trailing ``None`` entries; anything else
    # in the list is a real statement, so more than one means stacked SQL.
    statements = [statement for statement in statements if statement is not None]
    if len(statements) != 1:
        raise ReadOnlySqlViolation(
            "Read-only mode allows exactly one statement, but received "
            f"{len(statements)}."
        )

    _validate_single_readonly(statements[0])


def is_readonly_sql(sql: str, dialect: str | None = None) -> bool:
    """Boolean companion used by callers/tests that prefer no exception."""
    with contextlib.suppress(ReadOnlySqlViolation):
        validate_readonly_sql(sql, dialect=dialect)
        return True
    return False
