"""Acceptance tests for PostgreSQL function/procedure discovery.

The two database inspectors (``DatabaseFunctionsInspector`` and
``DatabaseProcedureInspector``) must discover routine signatures inside a
specified schema: same-name overloads stay separate, zero-argument routines
are listed, and IN/OUT/INOUT parameters are distinguished so the query tool
can pick the right object and build a valid call. Schema names are bound
parameters; unprivileged objects and system schemas never leak.

These tests require a reachable PostgreSQL server. Point them at one with
``TEST_POSTGRES_URL`` (SQLAlchemy URL of a superuser/login role, e.g.
``postgresql://postgres@127.0.0.1:55432/postgres``). Without a reachable
server the integration tests skip, keeping the default suite green in CI
(which has no PostgreSQL service).

The dialect-dispatch and rendering tests below need no database and guard
the compatibility of the MSSQL/DB2/unknown paths.
"""

import os
from dataclasses import dataclass
from urllib.parse import urlparse, urlunparse

import pytest
from sqlalchemy import create_engine, text

from private_gpt.components.database.connection_factory import DatabaseDialect
from private_gpt.components.database.function_inspector import (
    DatabaseFunctionsInspector,
)
from private_gpt.components.database.inspected_schema import (
    InspectedFunction,
    InspectedFunctionParams,
)
from private_gpt.components.database.inspector_interface import (
    DatabaseObjectType,
)
from private_gpt.components.database.postgres_routines import (
    _ROUTINES_QUERY,
)
from private_gpt.components.database.procedure_inspector import (
    DatabaseProcedureInspector,
)
from private_gpt.components.tabular.database_query_generator import (
    DatabaseQueryGenerator,
)

TEST_DB = "pgpt_routine_inspect_test"
TEST_ROLE = "pgpt_ro_test"
# Ordinary schema names (the fixture database is dedicated to this test, so
# these cannot collide with real schemas). Avoid a ``pg_``-prefixed name:
# SQLAlchemy's get_schema_names() filters with ``NOT LIKE 'pg_%'`` where
# ``_`` is a wildcard, which would hide e.g. ``pgpt_shop`` from the
# generator's schema list before the inspectors run.
SHOP_SCHEMA = "shop"
ANALYTICS_SCHEMA = "analytics"
SECRET_SCHEMA = "secret"

DEFAULT_SERVER_URL = "postgresql://postgres@localhost:5432/postgres"

# Fixture topology requested by the acceptance spec:
#  * two overload groups (shop.calc_price x2 functions,
#    shop.daily_report x2 procedures)
#  * zero-argument procedures (and a zero-argument function)
#  * same-name objects in a different schema (analytics)
#  * IN/OUT/INOUT parameters
#  * objects whose EXECUTE privilege is revoked from a restricted role
FIXTURE_DDL = f"""
CREATE SCHEMA {SHOP_SCHEMA};
CREATE SCHEMA {ANALYTICS_SCHEMA};
CREATE SCHEMA {SECRET_SCHEMA};

CREATE ROLE {TEST_ROLE} LOGIN;
GRANT CONNECT ON DATABASE {TEST_DB} TO {TEST_ROLE};
GRANT USAGE ON SCHEMA {SHOP_SCHEMA}, {ANALYTICS_SCHEMA} TO {TEST_ROLE};

CREATE TABLE {SHOP_SCHEMA}.orders (
    id integer PRIMARY KEY,
    customer text NOT NULL,
    amount numeric NOT NULL
);
INSERT INTO {SHOP_SCHEMA}.orders VALUES (1, 'ada', 42.50);

-- Overload group A: functions sharing the name calc_price in shop.
CREATE FUNCTION {SHOP_SCHEMA}.calc_price(amount integer)
RETURNS integer LANGUAGE sql IMMUTABLE
AS $$ SELECT amount * 100 $$;

CREATE FUNCTION {SHOP_SCHEMA}.calc_price(amount numeric, discount numeric DEFAULT 0)
RETURNS numeric LANGUAGE sql IMMUTABLE
AS $$ SELECT round(amount * (1 - COALESCE(discount, 0)), 2) $$;

-- Zero-argument function.
CREATE FUNCTION {SHOP_SCHEMA}.current_batch_id()
RETURNS text LANGUAGE sql STABLE
AS $$ SELECT 'batch-1'::text $$;

-- Function with OUT parameters.
CREATE FUNCTION {SHOP_SCHEMA}.split_payment(
    IN total numeric,
    OUT part_one numeric,
    OUT part_two numeric
) LANGUAGE plpgsql AS $$
BEGIN
    part_one := round(total / 2, 2);
    part_two := total - part_one;
END;
$$;

-- Function with INOUT parameters.
CREATE FUNCTION {SHOP_SCHEMA}.normalize_range(
    IN value integer,
    INOUT low integer,
    INOUT high integer
) LANGUAGE plpgsql AS $$
BEGIN
    IF value < low THEN low := value; END IF;
    IF value > high THEN high := value; END IF;
END;
$$;

-- Overload group B: procedures sharing the name daily_report in shop.
CREATE PROCEDURE {SHOP_SCHEMA}.daily_report(IN day date)
LANGUAGE plpgsql AS $$ BEGIN PERFORM 1; END; $$;

CREATE PROCEDURE {SHOP_SCHEMA}.daily_report(IN month integer, IN year integer)
LANGUAGE plpgsql AS $$ BEGIN PERFORM 1; END; $$;

-- Zero-argument procedures.
CREATE PROCEDURE {SHOP_SCHEMA}.run_daily_maintenance()
LANGUAGE plpgsql AS $$ BEGIN PERFORM 1; END; $$;

CREATE PROCEDURE {SHOP_SCHEMA}.refresh_summary()
LANGUAGE plpgsql AS $$ BEGIN PERFORM 1; END; $$;

-- Procedure with an IN and an OUT parameter.
CREATE PROCEDURE {SHOP_SCHEMA}.get_account_balance(
    IN account_id integer,
    OUT balance numeric
) LANGUAGE plpgsql AS $$
BEGIN
    SELECT 1000.00::numeric INTO balance;
END;
$$;

-- Same-name objects in a different schema.
CREATE FUNCTION {ANALYTICS_SCHEMA}.calc_price(sku text, qty integer)
RETURNS numeric LANGUAGE sql IMMUTABLE
AS $$ SELECT length(sku)::numeric * qty $$;

CREATE PROCEDURE {ANALYTICS_SCHEMA}.daily_report(IN kind text)
LANGUAGE plpgsql AS $$ BEGIN PERFORM 1; END; $$;

-- Permission-restricted objects.
CREATE FUNCTION {SECRET_SCHEMA}.top_secret_fn()
RETURNS text LANGUAGE sql IMMUTABLE
AS $$ SELECT 'secret'::text $$;

CREATE PROCEDURE {SECRET_SCHEMA}.secret_proc()
LANGUAGE plpgsql AS $$ BEGIN PERFORM 1; END; $$;

CREATE FUNCTION {SHOP_SCHEMA}.restricted_calc(IN x integer)
RETURNS integer LANGUAGE sql IMMUTABLE
AS $$ SELECT x * 2 $$;

REVOKE EXECUTE ON FUNCTION {SECRET_SCHEMA}.top_secret_fn() FROM PUBLIC;
REVOKE EXECUTE ON PROCEDURE {SECRET_SCHEMA}.secret_proc() FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION {SHOP_SCHEMA}.restricted_calc(integer) FROM PUBLIC;
"""


@dataclass(frozen=True)
class PgFixture:
    admin_url: str
    ro_url: str
    host: str
    port: int


def _psycopg2_connect(url: str, dbname: str | None = None):
    import psycopg2
    from sqlalchemy.engine import make_url

    parsed = make_url(url)
    return psycopg2.connect(
        host=parsed.host or "localhost",
        port=parsed.port or 5432,
        user=parsed.username,
        password=parsed.password,
        dbname=dbname or parsed.database or "postgres",
        connect_timeout=3,
    )


@pytest.fixture(scope="module")
def pg() -> PgFixture:
    server_url = os.environ.get("TEST_POSTGRES_URL", DEFAULT_SERVER_URL)
    try:
        maintenance = _psycopg2_connect(server_url)
    except Exception as exc:
        pytest.skip(f"PostgreSQL not reachable at {server_url}: {exc}")

    maintenance.autocommit = True
    try:
        with maintenance.cursor() as cursor:
            cursor.execute(f"DROP DATABASE IF EXISTS {TEST_DB} WITH (FORCE)")
            cursor.execute(f"CREATE DATABASE {TEST_DB}")
            cursor.execute(f"DROP ROLE IF EXISTS {TEST_ROLE}")
    finally:
        maintenance.close()

    setup_conn = _psycopg2_connect(server_url, dbname=TEST_DB)
    setup_conn.autocommit = True
    try:
        with setup_conn.cursor() as cursor:
            cursor.execute(FIXTURE_DDL)
    finally:
        setup_conn.close()

    parsed = urlparse(server_url)
    admin_url = urlunparse(parsed._replace(path=f"/{TEST_DB}"))
    host = parsed.hostname or "localhost"
    port = parsed.port or 5432
    ro_url = f"postgresql://{TEST_ROLE}@{host}:{port}/{TEST_DB}"

    yield PgFixture(admin_url=admin_url, ro_url=ro_url, host=host, port=port)

    # Teardown: drop the fixture database (terminating leftover backends)
    # and the restricted role.
    try:
        cleanup = _psycopg2_connect(server_url)
        cleanup.autocommit = True
        with cleanup.cursor() as cursor:
            cursor.execute(f"DROP DATABASE IF EXISTS {TEST_DB} WITH (FORCE)")
            cursor.execute(f"DROP ROLE IF EXISTS {TEST_ROLE}")
        cleanup.close()
    except Exception:
        pass


def _function_inspector(url: str) -> DatabaseFunctionsInspector:
    engine = create_engine(url)
    return DatabaseFunctionsInspector(engine, None, url, is_readonly=True)


def _procedure_inspector(url: str) -> DatabaseProcedureInspector:
    engine = create_engine(url)
    return DatabaseProcedureInspector(engine, None, url, is_readonly=True)


# ---------------------------------------------------------------------------
# Integration: function inspector
# ---------------------------------------------------------------------------


def test_function_inspector_discovers_overloads_zero_args_and_modes(
    pg: PgFixture,
) -> None:
    inspector = _function_inspector(pg.admin_url)
    try:
        functions = inspector.get_objects(SHOP_SCHEMA)
    finally:
        inspector._engine.dispose()  # type: ignore[union-attr]

    assert functions, f"function inspector returned no objects for {SHOP_SCHEMA}"
    by_name: dict[str, list[InspectedFunction]] = {}
    for function in functions:
        assert function.schema == SHOP_SCHEMA
        assert function.get_type() == DatabaseObjectType.FUNCTION
        by_name.setdefault(function.name, []).append(function)

    # Two same-name overloads must be separate objects with distinct signatures.
    calc_overloads = by_name["calc_price"]
    assert len(calc_overloads) == 2
    signatures = {
        tuple((p.name, p.data_type, p.mode) for p in f.parameters or [])
        for f in calc_overloads
    }
    assert (("amount", "integer", "IN"),) in signatures
    assert (
        ("amount", "numeric", "IN"),
        ("discount", "numeric", "IN"),
    ) in signatures

    hints = {f.call_hint for f in calc_overloads}
    assert f"SELECT {SHOP_SCHEMA}.calc_price(amount)" in hints
    assert f"SELECT {SHOP_SCHEMA}.calc_price(amount, discount)" in hints
    rendered = "\n".join(str(f) for f in calc_overloads)
    assert f"Call: SELECT {SHOP_SCHEMA}.calc_price(amount)" in rendered
    assert "IN amount integer" in rendered
    assert "Returns:integer" in rendered
    assert "Returns:numeric" in rendered

    # Zero-argument function is listed with no parameters and an empty call.
    zero_arg = by_name["current_batch_id"]
    assert len(zero_arg) == 1
    assert zero_arg[0].parameters == []
    assert zero_arg[0].call_hint == f"SELECT {SHOP_SCHEMA}.current_batch_id()"
    zero_text = str(zero_arg[0])
    assert f"Call: SELECT {SHOP_SCHEMA}.current_batch_id()" in zero_text
    assert "Params" not in zero_text
    assert "Returns:text" in zero_text

    # OUT parameters are preserved and labeled.
    split = by_name["split_payment"][0]
    assert [(p.name, p.mode, p.data_type) for p in split.parameters or []] == [
        ("total", "IN", "numeric"),
        ("part_one", "OUT", "numeric"),
        ("part_two", "OUT", "numeric"),
    ]
    split_text = str(split)
    assert "OUT part_one numeric" in split_text
    assert "OUT part_two numeric" in split_text
    # OUT-only columns are not passed in the SELECT call hint.
    assert split.call_hint == f"SELECT {SHOP_SCHEMA}.split_payment(total)"

    # INOUT parameters are preserved and treated as input in the hint.
    normalize = by_name["normalize_range"][0]
    assert [p.mode for p in normalize.parameters or []] == [
        "IN",
        "INOUT",
        "INOUT",
    ]
    assert normalize.call_hint == (
        f"SELECT {SHOP_SCHEMA}.normalize_range(value, low, high)"
    )
    assert "INOUT low integer" in str(normalize)


# ---------------------------------------------------------------------------
# Integration: procedure inspector
# ---------------------------------------------------------------------------


def test_procedure_inspector_discovers_overloads_zero_args_and_out_params(
    pg: PgFixture,
) -> None:
    inspector = _procedure_inspector(pg.admin_url)
    try:
        procedures = inspector.get_objects(SHOP_SCHEMA)
    finally:
        inspector._engine.dispose()  # type: ignore[union-attr]

    assert procedures, f"procedure inspector returned no objects for {SHOP_SCHEMA}"
    by_name: dict[str, list] = {}
    for procedure in procedures:
        assert procedure.schema == SHOP_SCHEMA
        assert procedure.get_type() == DatabaseObjectType.PROCEDURE
        by_name.setdefault(procedure.name, []).append(procedure)

    # Two procedure overloads, distinguished by their argument lists.
    report_overloads = by_name["daily_report"]
    assert len(report_overloads) == 2
    signatures = {
        tuple((p.name, p.data_type, p.mode) for p in p.parameters or [])
        for p in report_overloads
    }
    assert (("day", "date", "IN"),) in signatures
    assert (
        ("month", "integer", "IN"),
        ("year", "integer", "IN"),
    ) in signatures
    hints = {p.call_hint for p in report_overloads}
    assert f"CALL {SHOP_SCHEMA}.daily_report(day)" in hints
    assert f"CALL {SHOP_SCHEMA}.daily_report(month, year)" in hints

    # Zero-argument procedures are listed with empty parameter lists.
    for name in ("run_daily_maintenance", "refresh_summary"):
        zero = by_name[name]
        assert len(zero) == 1
        assert zero[0].parameters == []
        assert zero[0].call_hint == f"CALL {SHOP_SCHEMA}.{name}()"
        text = str(zero[0])
        assert f"Call: CALL {SHOP_SCHEMA}.{name}()" in text
        assert "Params" not in text

    # IN + OUT procedure: the OUT slot gets a NULL placeholder in the
    # CALL hint (PostgreSQL requires it) and the direction is documented.
    balance = by_name["get_account_balance"][0]
    assert [(p.name, p.mode) for p in balance.parameters or []] == [
        ("account_id", "IN"),
        ("balance", "OUT"),
    ]
    assert balance.call_hint == (
        f"CALL {SHOP_SCHEMA}.get_account_balance(account_id, NULL)"
    )
    balance_text = str(balance)
    assert (
        f"Call: CALL {SHOP_SCHEMA}.get_account_balance(account_id, NULL)"
        in balance_text
    )
    assert "IN account_id integer" in balance_text
    assert "OUT balance numeric" in balance_text


# ---------------------------------------------------------------------------
# Integration: same-name objects across schemas
# ---------------------------------------------------------------------------


def test_same_named_routines_are_isolated_per_schema(pg: PgFixture) -> None:
    fn_shop = _function_inspector(pg.admin_url)
    fn_analytics = _function_inspector(pg.admin_url)
    proc_shop = _procedure_inspector(pg.admin_url)
    proc_analytics = _procedure_inspector(pg.admin_url)
    try:
        shop_functions = fn_shop.get_objects(SHOP_SCHEMA)
        analytics_functions = fn_analytics.get_objects(ANALYTICS_SCHEMA)
        shop_procedures = proc_shop.get_objects(SHOP_SCHEMA)
        analytics_procedures = proc_analytics.get_objects(ANALYTICS_SCHEMA)
    finally:
        fn_shop._engine.dispose()  # type: ignore[union-attr]
        fn_analytics._engine.dispose()  # type: ignore[union-attr]
        proc_shop._engine.dispose()  # type: ignore[union-attr]
        proc_analytics._engine.dispose()  # type: ignore[union-attr]

    analytics_calc = [f for f in analytics_functions if f.name == "calc_price"]
    assert len(analytics_calc) == 1
    assert analytics_calc[0].schema == ANALYTICS_SCHEMA
    assert [p.data_type for p in analytics_calc[0].parameters or []] == [
        "text",
        "integer",
    ]
    assert analytics_calc[0].call_hint == (
        f"SELECT {ANALYTICS_SCHEMA}.calc_price(sku, qty)"
    )

    # The shop calc_price overloads must not pick up the analytics signature.
    shop_calc = [f for f in shop_functions if f.name == "calc_price"]
    assert len(shop_calc) == 2
    assert all(
        not any(p.data_type == "text" for p in f.parameters or []) for f in shop_calc
    )

    analytics_report = [p for p in analytics_procedures if p.name == "daily_report"]
    assert len(analytics_report) == 1
    assert analytics_report[0].schema == ANALYTICS_SCHEMA
    assert [(p.name, p.data_type) for p in analytics_report[0].parameters or []] == [
        ("kind", "text"),
    ]
    assert len([p for p in shop_procedures if p.name == "daily_report"]) == 2


# ---------------------------------------------------------------------------
# Security: parameterized schema and privilege/system-schema filtering
# ---------------------------------------------------------------------------


def test_schema_name_is_bound_as_parameter(pg: PgFixture) -> None:
    engine = create_engine(pg.admin_url)
    inspector = DatabaseFunctionsInspector(engine, None, pg.admin_url, True)
    try:
        # A classic concatenation injection payload. With bound parameters
        # this is a literal schema name that matches nothing; with string
        # interpolation it would broaden the query to every schema.
        malicious_schema = f"{SHOP_SCHEMA}' OR '1'='1"
        assert inspector.get_objects(malicious_schema) == []

        # The fixture table is untouched (the payload never reaches SQL).
        with engine.connect() as conn:
            table = conn.execute(
                text("SELECT to_regclass(:name)"),
                {"name": f"{SHOP_SCHEMA}.orders"},
            ).scalar_one()
        assert table == f"{SHOP_SCHEMA}.orders"
    finally:
        engine.dispose()

    # The shipped query text must carry a bind placeholder for the schema
    # (and prokind), never an interpolated literal.
    sql_text = _ROUTINES_QUERY.text
    assert ":schema" in sql_text
    assert ":prokind" in sql_text
    assert "n.nspname = :schema" in sql_text
    assert "n.nspname = '" not in sql_text


def test_unprivileged_role_does_not_see_revoked_or_system_objects(
    pg: PgFixture,
) -> None:
    ro_engine = create_engine(pg.ro_url)
    try:
        functions = DatabaseFunctionsInspector(
            ro_engine, None, pg.ro_url, True
        ).get_objects(SHOP_SCHEMA)
        procedures = DatabaseProcedureInspector(
            ro_engine, None, pg.ro_url, True
        ).get_objects(SHOP_SCHEMA)

        function_names = {f.name for f in functions}
        procedure_names = {p.name for p in procedures}
        # EXECUTE revoked from PUBLIC for shop.restricted_calc.
        assert "restricted_calc" not in function_names
        # PUBLIC-executable routines remain visible.
        assert {"calc_price", "current_batch_id", "split_payment"} <= function_names
        assert {"daily_report", "run_daily_maintenance", "get_account_balance"} <= (
            procedure_names
        )

        # The secret schema is neither USAGE-granted nor EXECUTE-granted.
        assert (
            DatabaseFunctionsInspector(ro_engine, None, pg.ro_url, True).get_objects(
                SECRET_SCHEMA
            )
            == []
        )
        assert (
            DatabaseProcedureInspector(ro_engine, None, pg.ro_url, True).get_objects(
                SECRET_SCHEMA
            )
            == []
        )

        # No schema filter: only granted non-system schemas may appear, and
        # pg_catalog/information_schema routines (e.g. now/count) never leak.
        all_functions = DatabaseFunctionsInspector(
            ro_engine, None, pg.ro_url, True
        ).get_objects("")
        leaked_schemas = {
            f.schema
            for f in all_functions
            if f.schema.startswith("pg_") or f.schema == "information_schema"
        }
        assert leaked_schemas == set()
        assert {f.schema for f in all_functions} <= {
            SHOP_SCHEMA,
            ANALYTICS_SCHEMA,
        }
        assert all(f.name not in {"now", "count", "version"} for f in all_functions)
    finally:
        ro_engine.dispose()

    # The privileged owner still sees the revoked objects: filtering is
    # role-aware, not a hard-coded hide list.
    admin_engine = create_engine(pg.admin_url)
    try:
        secret_functions = DatabaseFunctionsInspector(
            admin_engine, None, pg.admin_url, True
        ).get_objects(SECRET_SCHEMA)
        secret_procedures = DatabaseProcedureInspector(
            admin_engine, None, pg.admin_url, True
        ).get_objects(SECRET_SCHEMA)
        assert [f.name for f in secret_functions] == ["top_secret_fn"]
        assert [p.name for p in secret_procedures] == ["secret_proc"]
        shop_functions = DatabaseFunctionsInspector(
            admin_engine, None, pg.admin_url, True
        ).get_objects(SHOP_SCHEMA)
        assert "restricted_calc" in {f.name for f in shop_functions}
    finally:
        admin_engine.dispose()


# ---------------------------------------------------------------------------
# End-to-end through the database query tool (prompt/list construction)
# ---------------------------------------------------------------------------


def test_generator_schema_extraction_contains_call_hints(pg: PgFixture) -> None:
    generator = DatabaseQueryGenerator(
        connection_string=pg.admin_url,
        schemas=[SHOP_SCHEMA, ANALYTICS_SCHEMA],
        is_readonly=True,
        enable_tables=True,
        enable_views=True,
        enable_functions=True,
        enable_procedures=True,
    )
    try:
        schemas = generator._extract_database_schema()
        prompt = generator._build_system_prompt(schemas)
    finally:
        generator.close()

    schema_names = {schema.name for schema in schemas}
    assert {SHOP_SCHEMA, ANALYTICS_SCHEMA} <= schema_names

    shop = next(schema for schema in schemas if schema.name == SHOP_SCHEMA)
    analytics = next(schema for schema in schemas if schema.name == ANALYTICS_SCHEMA)

    assert len([f for f in shop.functions if f.name == "calc_price"]) == 2
    assert len([p for p in shop.procedures if p.name == "daily_report"]) == 2
    assert len(analytics.functions) == 1
    assert len(analytics.procedures) == 1

    expected_snippets = [
        f"Function: {SHOP_SCHEMA}.calc_price",
        f"Call: SELECT {SHOP_SCHEMA}.calc_price(amount, discount)",
        f"Function: {SHOP_SCHEMA}.current_batch_id",
        f"Call: SELECT {SHOP_SCHEMA}.current_batch_id()",
        f"Procedure: {SHOP_SCHEMA}.run_daily_maintenance",
        f"Call: CALL {SHOP_SCHEMA}.run_daily_maintenance()",
        f"Call: CALL {SHOP_SCHEMA}.get_account_balance(account_id, NULL)",
        "OUT balance numeric",
        f"Function: {ANALYTICS_SCHEMA}.calc_price",
        f"Call: SELECT {ANALYTICS_SCHEMA}.calc_price(sku, qty)",
        "PostgreSQL: invoke listed functions",
    ]
    for snippet in expected_snippets:
        assert snippet in prompt, f"missing prompt snippet: {snippet!r}"


# ---------------------------------------------------------------------------
# Dialect dispatch compatibility (no database needed)
# ---------------------------------------------------------------------------


def _bare_inspector(cls: type, dialect: DatabaseDialect):
    inspector = cls.__new__(cls)
    inspector.dialect = dialect
    inspector._is_readonly = True
    inspector._engine = None
    inspector._connection = None
    inspector.connection_string = "unused://"
    return inspector


@pytest.mark.parametrize(
    ("inspector_cls", "method_name"),
    [
        (DatabaseFunctionsInspector, "_get_postgresql_functions"),
        (DatabaseFunctionsInspector, "_get_sqlserver_functions"),
        (DatabaseFunctionsInspector, "_get_db2_functions"),
        (DatabaseProcedureInspector, "_get_postgresql_procedures"),
        (DatabaseProcedureInspector, "_get_sqlserver_procedures"),
        (DatabaseProcedureInspector, "_get_db2_procedures"),
    ],
)
def test_dialect_dispatch_routes_to_existing_implementations(
    inspector_cls: type, method_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    dialect_map = {
        "_get_postgresql_functions": DatabaseDialect.POSTGRES,
        "_get_sqlserver_functions": DatabaseDialect.MSSQL,
        "_get_db2_functions": DatabaseDialect.DB2,
        "_get_postgresql_procedures": DatabaseDialect.POSTGRES,
        "_get_sqlserver_procedures": DatabaseDialect.MSSQL,
        "_get_db2_procedures": DatabaseDialect.DB2,
    }
    inspector = _bare_inspector(inspector_cls, dialect_map[method_name])
    sentinel = [object()]
    monkeypatch.setattr(inspector, method_name, lambda schema: sentinel)
    assert inspector.get_objects("some_schema") is sentinel


@pytest.mark.parametrize(
    "inspector_cls", [DatabaseFunctionsInspector, DatabaseProcedureInspector]
)
def test_unknown_dialect_keeps_empty_list_behavior(inspector_cls: type) -> None:
    inspector = _bare_inspector(inspector_cls, DatabaseDialect.UNKNOWN)
    assert inspector.get_objects("some_schema") == []


# ---------------------------------------------------------------------------
# Rendering / model unit tests (no database needed)
# ---------------------------------------------------------------------------


def test_function_model_renders_directions_and_call_hint() -> None:
    input_param = InspectedFunctionParams()
    input_param.name = "total"
    input_param.data_type = "numeric"
    input_param.mode = "IN"
    out_param = InspectedFunctionParams()
    out_param.name = "part_one"
    out_param.data_type = "numeric"
    out_param.mode = "OUT"
    function = InspectedFunction()
    function.schema = "sales"
    function.name = "split"
    function.parameters = [input_param, out_param]
    function.call_hint = "SELECT sales.split(total)"

    rendered = str(function)
    assert rendered.startswith("Function: sales.split\n")
    assert "Call: SELECT sales.split(total)" in rendered
    assert "IN total numeric" in rendered
    assert "OUT part_one numeric" in rendered
    # Regression: InspectedFunction.get_type() previously returned PROCEDURE.
    assert function.get_type() == DatabaseObjectType.FUNCTION


def test_legacy_param_without_direction_renders_unchanged() -> None:
    param = InspectedFunctionParams()
    param.name = "old_param"
    param.data_type = "varchar(50)"
    assert str(param) == "old_param varchar"
