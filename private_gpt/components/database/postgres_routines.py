"""PostgreSQL routine (functions and procedures) discovery.

The two database inspectors (``DatabaseFunctionsInspector`` and
``DatabaseProcedureInspector``) previously shipped an unfinished,
string-concatenated PostgreSQL query that was never wired into dispatch.
This module provides the single, tested implementation used by both:

* every ``pg_proc`` row (i.e. every overload) becomes its own inspected
  object, keyed by the routine OID so same-name overloads are never merged;
* zero-argument routines are returned with an empty parameter list thanks
  to a ``LEFT JOIN LATERAL`` against ``unnest`` (a plain cross join would
  drop them);
* parameter directions (``IN``/``OUT``/``INOUT``/``VARIADIC``) are read
  from ``pg_proc.proargmodes``;
* the schema name is always passed as a bound parameter -- it is never
  interpolated into the SQL text;
* system schemas (``pg_catalog``, ``information_schema``, ``pg_toast`` and
  ``pg_temp_*``/``pg_toast_temp_*``) and routines the current role cannot
  execute (or whose schema it cannot use) are filtered out catalog-side.
"""

import logging
from typing import TYPE_CHECKING, Any, cast

from sqlalchemy import Engine, text

from private_gpt.components.database.inspected_schema import (
    InspectedFunction,
    InspectedFunctionParams,
    InspectedProcedure,
    InspectedProcedureParams,
)

if TYPE_CHECKING:
    from sqlalchemy.engine import RowMapping

logger = logging.getLogger(__name__)

# ``pg_proc.prokind`` values.
POSTGRES_FUNCTION_KIND = "f"
POSTGRES_PROCEDURE_KIND = "p"

# The query has no literal ``%`` characters on purpose: SQLAlchemy hands the
# statement to psycopg2 with a mapping of bound parameters, and psycopg2
# treats ``%`` as its interpolation marker. System schemas are excluded via
# the ``pg_`` prefix on the first three characters instead of ``LIKE 'pg_%'``.
_ROUTINES_QUERY = text(
    """
    SELECT
        n.nspname                                          AS schema_name,
        p.oid                                              AS routine_oid,
        p.proname                                          AS routine_name,
        p.prokind                                          AS routine_kind,
        pg_get_function_result(p.oid)                      AS result_signature,
        obj_description(p.oid, 'pg_proc')                  AS routine_comment,
        pa.param_position                                  AS param_position,
        pa.param_name                                      AS param_name,
        pa.param_mode                                      AS param_mode,
        format_type(pa.param_type_oid, NULL)                AS param_type
    FROM pg_proc p
    JOIN pg_namespace n ON n.oid = p.pronamespace
    LEFT JOIN LATERAL (
        SELECT
            ord.ordinality                                 AS param_position,
            COALESCE(
                p.proargnames[ord.ordinality],
                'arg' || ord.ordinality::text
            )                                              AS param_name,
            CASE COALESCE(p.proargmodes[ord.ordinality]::text, 'i')
                WHEN 'i' THEN 'IN'
                WHEN 'o' THEN 'OUT'
                WHEN 'b' THEN 'INOUT'
                WHEN 'v' THEN 'VARIADIC'
                WHEN 't' THEN 'TABLE'
                ELSE 'IN'
            END                                            AS param_mode,
            ord.type_oid                                   AS param_type_oid
        FROM unnest(COALESCE(p.proallargtypes, p.proargtypes::oid[]))
             WITH ORDINALITY AS ord(type_oid, ordinality)
    ) pa ON TRUE
    WHERE p.prokind = :prokind
      AND (:schema IS NULL OR n.nspname = :schema)
      AND has_schema_privilege(n.oid, 'USAGE')
      AND has_function_privilege(p.oid, 'EXECUTE')
      AND n.nspname <> 'information_schema'
      AND left(n.nspname, 3) <> 'pg_'
    ORDER BY n.nspname, p.proname, p.oid, pa.param_position
    """
)

_INPUT_MODES = {"IN", "INOUT", "VARIADIC", "TABLE"}


def discover_postgres_functions(
    engine: Engine | None,
    schema: str | None,
) -> list[InspectedFunction]:
    """Discover PostgreSQL functions (``pg_proc.prokind = 'f'``)."""
    return cast(
        "list[InspectedFunction]",
        _discover_postgres_routines(engine, schema, POSTGRES_FUNCTION_KIND),
    )


def discover_postgres_procedures(
    engine: Engine | None,
    schema: str | None,
) -> list[InspectedProcedure]:
    """Discover PostgreSQL procedures (``pg_proc.prokind = 'p'``)."""
    return cast(
        "list[InspectedProcedure]",
        _discover_postgres_routines(engine, schema, POSTGRES_PROCEDURE_KIND),
    )


def _build_call_hint(
    routine_kind: str,
    schema: str,
    name: str,
    parameters: list[InspectedFunctionParams] | list[InspectedProcedureParams],
) -> str:
    """Build the invocation skeleton shown to the model.

    Functions are invoked with ``SELECT schema.name(...)`` and procedures
    with ``CALL schema.name(...)``. For procedure ``OUT`` positions a
    ``NULL`` placeholder is used (PostgreSQL requires every argument of a
    procedure, including OUT parameters, in the CALL argument list and
    returns the OUT values as a result row); the parameter list carries the
    direction so the model knows what comes back.
    """
    qualified = f"{schema}.{name}"
    if routine_kind == POSTGRES_FUNCTION_KIND:
        args = ", ".join(
            parameter.name
            for parameter in parameters
            if (parameter.mode or "IN") in _INPUT_MODES
        )
        return f"SELECT {qualified}({args})"

    call_args: list[str] = []
    for parameter in parameters:
        if parameter.mode == "OUT":
            call_args.append("NULL")
        else:
            call_args.append(parameter.name)
    return f"CALL {qualified}({', '.join(call_args)})"


def _apply_result_types(
    routine: InspectedFunction | InspectedProcedure,
    routine_kind: str,
    result_signature: str | None,
) -> None:
    """Populate ``return_types`` from the catalog result signature.

    ``record`` means the routine returns its OUT/INOUT parameters (already
    listed with directions); reporting the generic word ``record`` would
    only add noise, so it is skipped. Procedures report no scalar result.
    """
    if routine_kind != POSTGRES_FUNCTION_KIND:
        return
    if result_signature and result_signature.lower() != "record":
        routine.return_types = [result_signature]


def _discover_postgres_routines(
    engine: Engine | None,
    schema: str | None,
    prokind: str,
) -> list[InspectedFunction | InspectedProcedure]:
    """Discover PostgreSQL routines of one ``prokind`` in ``schema``.

    Returns one inspected object per ``pg_proc`` row (one per overload).
    The schema filter is bound as a parameter; ``schema=None``/``""``
    discovers every schema the role may use (system schemas still excluded).

    Failures are logged and result in an empty list so schema extraction
    never breaks the database query tool.
    """
    if engine is None:
        logger.warning("PostgreSQL routine discovery skipped: no engine available")
        return []

    is_function = prokind == POSTGRES_FUNCTION_KIND
    routine_cls: type[InspectedFunction] | type[InspectedProcedure] = (
        InspectedFunction if is_function else InspectedProcedure
    )
    param_cls: type[InspectedFunctionParams] | type[InspectedProcedureParams] = (
        InspectedFunctionParams if is_function else InspectedProcedureParams
    )

    try:
        with engine.connect() as connection:
            rows = (
                connection.execute(
                    _ROUTINES_QUERY,
                    {
                        "prokind": prokind,
                        "schema": schema or None,
                    },
                )
                .mappings()
                .all()
            )
    except Exception:
        logger.warning(
            "PostgreSQL %s discovery failed for schema=%r",
            prokind,
            schema,
            exc_info=True,
        )
        return []

    routines: list[InspectedFunction | InspectedProcedure] = []
    current: InspectedFunction | InspectedProcedure | None = None
    # The concrete parameter type is correlated with ``routine_cls``; the
    # accumulator itself is untyped at this internal boundary.
    current_parameters: list[Any] = []
    current_oid: int | None = None
    result_signature: str | None = None

    for row in rows:  # type: ignore[assignment]
        row_mapping: RowMapping = row
        routine_oid = row_mapping["routine_oid"]

        # Each pg_proc OID is exactly one overload; the ORDER BY keeps all
        # parameter rows of the same OID contiguous.
        if current is None or routine_oid != current_oid:
            if current is not None:
                _finalize_routine(current, prokind, result_signature)
            current = routine_cls()
            current.schema = row_mapping["schema_name"]
            current.name = row_mapping["routine_name"]
            current.comment = row_mapping["routine_comment"]
            current_parameters = []
            current.parameters = current_parameters
            current.return_types = []
            result_signature = row_mapping["result_signature"]
            routines.append(current)
            current_oid = routine_oid

        param_position = row_mapping["param_position"]
        if param_position is None:
            # Zero-argument routine: the LEFT JOIN produced a single NULL
            # parameter row; nothing to append.
            continue

        parameter = param_cls()
        parameter.name = row_mapping["param_name"] or f"arg{param_position}"
        parameter.data_type = row_mapping["param_type"]
        parameter.mode = row_mapping["param_mode"]
        current_parameters.append(parameter)

    if current is not None:
        _finalize_routine(current, prokind, result_signature)

    return routines


def _finalize_routine(
    routine: InspectedFunction | InspectedProcedure,
    prokind: str,
    result_signature: str | None,
) -> None:
    parameters = routine.parameters or []
    routine.call_hint = _build_call_hint(
        prokind, routine.schema, routine.name, parameters
    )
    _apply_result_types(routine, prokind, result_signature)
    if not routine.return_types:
        routine.return_types = None
