from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from private_gpt.components.database.connection_factory import DatabaseDialect
from private_gpt.components.database.inspected_schema import (
    InspectedProcedure,
    InspectedProcedureParams,
)
from private_gpt.components.database.inspector_interface import (
    DatabaseObjectInspector,
    DatabaseObjectType,
)
from private_gpt.components.database.postgres_routines import (
    discover_postgres_procedures,
)


class DatabaseProcedureInspector(DatabaseObjectInspector):
    def get_inspector_type(self) -> str:
        return DatabaseObjectType.PROCEDURE

    def get_objects(self, schema: str) -> list[InspectedProcedure]:
        try:
            if self.dialect == DatabaseDialect.MSSQL:
                return self._get_sqlserver_procedures(schema)
            if self.dialect == DatabaseDialect.DB2:
                return self._get_db2_procedures(schema)
            if self.dialect == DatabaseDialect.POSTGRES:
                return self._get_postgresql_procedures(schema)
            # MySQL and other dialects do not have a routine inspector yet.
            return []
        except SQLAlchemyError:
            return []

    def _get_postgresql_procedures(self, schema: str) -> list[InspectedProcedure]:
        """Discover PostgreSQL procedures (``pg_proc.prokind = 'p'``).

        Overloads are returned as separate objects keyed by their OID,
        zero-argument procedures are included with an empty parameter list,
        and IN/OUT/INOUT modes are preserved for the CALL hint.
        """
        engine = self._engine
        if engine is None:
            self._ensure_connected()
            engine = self._engine
        return discover_postgres_procedures(engine=engine, schema=schema)

    def _get_sqlserver_procedures(self, schema: str) -> list[InspectedProcedure]:
        schema_filter = f"AND s.name = '{schema}'" if schema else ""
        if self._is_readonly:
            schema_filter += "AND s.name NOT IN ('sys', 'INFORMATION_SCHEMA')"
            schema_filter += "AND UPPER(m.definition) NOT LIKE '%DELETE%'"
            schema_filter += "AND UPPER(m.definition) NOT LIKE '%UPDATE%'"
            schema_filter += "AND UPPER(m.definition) NOT LIKE '%INSERT%'"
            schema_filter += "AND UPPER(m.definition) NOT LIKE '%DROP%'"
            schema_filter += "AND UPPER(m.definition) NOT LIKE '%ALTER%'"
        types = "('P')"  # Only stored procedures
        query = text(
            f"""
                SELECT
                    s.name AS schema_name,
                    o.name AS object_name,
                    CAST(ep_proc.value AS NVARCHAR(MAX)) AS comment,
                    prm.name AS parameter_name,
                    t.name AS parameter_type,
                    CAST(ep_param.value AS NVARCHAR(MAX)) AS parameter_comment
                FROM sys.objects o
                    JOIN sys.schemas s ON o.schema_id = s.schema_id
                    LEFT JOIN sys.parameters prm ON o.object_id = prm.object_id
                    LEFT JOIN sys.types t ON prm.user_type_id = t.user_type_id
                    JOIN sys.sql_modules m ON o.object_id = m.object_id
                    LEFT JOIN sys.extended_properties ep_proc ON
                        ep_proc.major_id = o.object_id
                        AND ep_proc.minor_id = 0
                        AND ep_proc.name = 'MS_Description'
                        AND ep_proc.class = 1
                    LEFT JOIN sys.extended_properties ep_param ON
                        ep_param.major_id = o.object_id
                        AND ep_param.minor_id = prm.parameter_id
                        AND ep_param.name = 'MS_Description'
                        AND ep_param.class = 2
                WHERE o.type IN {types}
                  {schema_filter}
                  ORDER BY s.name, o.name;
            """
        )

        procedures = []
        try:
            self._ensure_connected()
            if self._engine is None:
                return []
            conn = self._engine.connect()
            result = conn.execute(query)
            current_procedure = None

            for row in result:
                schema, name, comment, param_name, param_type, parameter_comment = (
                    row[0],
                    row[1],
                    row[2],
                    row[3],
                    row[4],
                    row[5],
                )
                if current_procedure is None or (
                    current_procedure.schema != schema or current_procedure.name != name
                ):
                    if current_procedure is not None:
                        procedures.append(current_procedure)
                    current_procedure = InspectedProcedure()
                    current_procedure.schema = schema
                    current_procedure.name = name
                    current_procedure.comment = comment
                    current_procedure.parameters = []
                    current_procedure.return_types = []
                if param_name:
                    parameter = InspectedProcedureParams()
                    parameter.name = param_name
                    parameter.data_type = param_type
                    parameter.comment = parameter_comment
                    if not current_procedure.parameters:
                        current_procedure.parameters = []
                    current_procedure.parameters.append(parameter)
                elif param_type:
                    if not current_procedure.return_types:
                        current_procedure.return_types = []
                    current_procedure.return_types.append(param_type)

            if current_procedure is not None:
                procedures.append(current_procedure)
        except Exception:
            return []
        return procedures

    def _get_db2_procedures(self, schema: str) -> list[InspectedProcedure]:
        schema_filter = (
            f"AND LOWER(r.routineschema) = LOWER('{schema}')" if schema else ""
        )

        if self._is_readonly:
            schema_filter += " AND r.routineschema NOT IN ('SYSIBM', 'SYSPROC', 'SYSIBMADM', 'SYSTOOLS')"
            schema_filter += " AND UPPER(r.text) NOT LIKE '%DELETE%'"
            schema_filter += " AND UPPER(r.text) NOT LIKE '%UPDATE%'"
            schema_filter += " AND UPPER(r.text) NOT LIKE '%INSERT%'"
            schema_filter += " AND UPPER(r.text) NOT LIKE '%DROP%'"
            schema_filter += " AND UPPER(r.text) NOT LIKE '%ALTER%'"

        query = text(
            f"""
                SELECT
                    r.routineschema AS schema_name,
                    r.routinename AS object_name,
                    r.remarks AS comment,
                    p.parmname AS parameter_name,
                    p.typename AS parameter_type,
                    p.rowtype AS param_direction
                FROM syscat.routines r
                    LEFT JOIN syscat.routineparms p ON
                        r.routineschema = p.routineschema
                        AND r.specificname = p.specificname
                WHERE r.routinetype = 'P'
                  AND r.routineschema NOT LIKE 'SYS%'
                  {schema_filter}
                ORDER BY r.routineschema, r.routinename, p.ordinal
            """
        )

        procedures = []
        try:
            self._ensure_connected()
            if self._engine is None:
                return []
            conn = self._engine.connect()
            result = conn.execute(query)
            current_procedure = None

            for row in result:
                (schema, name, comment, param_name, param_type, param_direction) = (
                    row[0],
                    row[1],
                    row[2],
                    row[3],
                    row[4],
                    row[5],
                )

                if current_procedure is None or (
                    current_procedure.schema != schema or current_procedure.name != name
                ):
                    if current_procedure is not None:
                        procedures.append(current_procedure)
                    current_procedure = InspectedProcedure()
                    current_procedure.schema = schema
                    current_procedure.name = name
                    current_procedure.comment = comment
                    current_procedure.parameters = []
                    current_procedure.return_types = []

                if param_name and param_direction in ("P"):
                    parameter = InspectedProcedureParams()
                    parameter.name = param_name
                    parameter.data_type = param_type
                    parameter.comment = None
                    assert current_procedure.parameters is not None
                    current_procedure.parameters.append(parameter)
                elif param_direction == "O" and param_type:
                    assert current_procedure.return_types is not None
                    current_procedure.return_types.append(
                        f"{param_name if param_name else ''} {param_type}"
                    )
            if current_procedure is not None:
                procedures.append(current_procedure)
        except Exception:
            return []
        return procedures
