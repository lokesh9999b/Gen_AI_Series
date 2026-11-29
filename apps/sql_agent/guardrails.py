"""SQL guardrails: pure functions, no Streamlit, no DB access.

Rules enforced before any SQL reaches the database:
1. Blocklist  - schema-changing / dangerous statements never run.
2. Scope      - every table the statement touches (FROM, JOIN, subqueries,
                UNION branches, INSERT/UPDATE/DELETE targets) must be allow-listed.
3. Read cap   - SELECTs without LIMIT get one; larger LIMITs are lowered.
4. Confirm    - writes run only after the user approved them (see tools.py).

The SQL is parsed with sqlglot instead of being matched with regular
expressions, so quoted text such as ``INSERT ... VALUES ('drop the ball')``
is treated as data, while real tables are found wherever they appear.

These are application-level safeguards. They do not replace database
permissions: connect with a least-privilege account for real data.
"""
from __future__ import annotations

import re

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

WRITE_RE = re.compile(r"^\s*(insert|update|delete|replace)\b", re.IGNORECASE)
SELECT_RE = re.compile(r"^\s*select\b", re.IGNORECASE)
LIMIT_RE = re.compile(r"\blimit\s+\d+", re.IGNORECASE)
TRAILING_LIMIT_RE = re.compile(
    r"\blimit\s+(\d+)(\s+offset\s+\d+)?\s*;?\s*$", re.IGNORECASE
)

# Tables that are never reachable, whatever the allow-list says.
NEVER_TABLES = frozenset({
    "sqlite_master", "sqlite_sequence", "sqlite_stat1", "sqlite_temp_master",
    "users", "user", "accounts", "account", "passwords", "password",
})
NEVER_PREFIXES = ("sqlite_", "pg_")
SYSTEM_SCHEMAS = frozenset({
    "information_schema", "pg_catalog", "mysql", "performance_schema", "sys",
})
# A schema qualifier is accepted only if it is the connection's default one.
DEFAULT_SCHEMAS = frozenset({"main", "public", "dbo"})

# Functions that read files, run commands, or stall the server.
BLOCKED_FUNCTIONS = frozenset({
    "load_extension", "readfile", "writefile", "load_file", "sleep", "benchmark",
    "xp_cmdshell", "sys_exec", "sys_eval",
})
BLOCKED_FUNCTION_PREFIXES = ("pg_", "lo_", "dblink")

_DIALECTS = {"postgresql": "postgres"}
_SET_OPERATION = getattr(exp, "SetOperation", exp.Union)
_QUERY_ROOTS = (exp.Select, _SET_OPERATION)
_ALLOWED_ROOTS = _QUERY_ROOTS + (exp.Insert, exp.Update, exp.Delete)
_SCHEMA_NODES = tuple(
    getattr(exp, name)
    for name in ("Drop", "Alter", "Create", "TruncateTable", "Pragma",
                 "Attach", "Detach", "Grant", "Revoke")
    if hasattr(exp, name)
)
_SCHEMA_WORDS = {"drop", "truncate", "alter", "attach", "detach", "pragma",
                 "vacuum", "reindex", "grant", "revoke", "create"}


def _inside(node: exp.Expression, container: exp.Expression) -> bool:
    """True if `node` is `container` or one of its descendants."""
    while node is not None:
        if node is container:
            return True
        node = node.parent
    return False


class Guardrails:
    """Parameterizable SQL policy for one agent instance."""

    def __init__(self, allowed_tables: tuple = ("tasks",), read_limit: int = 10,
                 dialect: str | None = None):
        self.allowed_tables = tuple(t.lower() for t in allowed_tables)
        self.read_limit = read_limit
        self.dialect = _DIALECTS.get(dialect, dialect) if dialect else None

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def is_write(sql: str) -> bool:
        try:
            statements = [s for s in sqlglot.parse(sql) if s is not None]
        except SqlglotError:
            return bool(WRITE_RE.match(sql))
        return len(statements) == 1 and isinstance(
            statements[0], (exp.Insert, exp.Update, exp.Delete)
        )

    @staticmethod
    def normalize(sql: str) -> str:
        """Canonical form so reworded-but-identical SQL matches approvals."""
        return re.sub(r"\s+", " ", sql.strip().rstrip(";")).lower()

    def _parse_one(self, sql: str) -> exp.Expression | None:
        """Parse a single statement, or return None if that is not possible."""
        try:
            statements = [s for s in sqlglot.parse(sql, read=self.dialect) if s is not None]
        except SqlglotError:
            return None
        return statements[0] if len(statements) == 1 else None

    # ------------------------------------------------------------------- policy
    def check_blocked(self, sql: str) -> str | None:
        """Return a reason if the SQL must never run, else None."""
        try:
            tokens = sqlglot.tokenize(sql, read=self.dialect)
            statements = [s for s in sqlglot.parse(sql, read=self.dialect) if s is not None]
        except SqlglotError:
            return "the SQL could not be parsed safely"

        if any(token.comments for token in tokens):
            return "SQL comments are not allowed"
        if not statements:
            return "empty query"
        if len(statements) > 1:
            return "multi-statement queries are not allowed"

        root = statements[0]
        if not isinstance(root, _ALLOWED_ROOTS):
            if isinstance(root, _SCHEMA_NODES) or (
                isinstance(root, exp.Command) and str(root.this).lower() in _SCHEMA_WORDS
            ):
                return "schema-changing commands (DROP/TRUNCATE/ALTER/...) are not allowed"
            return "only SELECT/INSERT/UPDATE/DELETE statements are allowed"

        if root.find(exp.Into) is not None:
            return "SELECT ... INTO (creating tables) is not allowed"
        return self._check_functions(root) or self._check_tables(root)

    def _check_functions(self, root: exp.Expression) -> str | None:
        for func in root.find_all(exp.Func):
            name = (func.name if isinstance(func, exp.Anonymous) else func.sql_name()).lower()
            if name in BLOCKED_FUNCTIONS or name.startswith(BLOCKED_FUNCTION_PREFIXES):
                return f"function {name}() is not allowed"
        return None

    def _check_tables(self, root: exp.Expression) -> str | None:
        scope_msg = f"only {sorted(self.allowed_tables)} may be accessed"
        for table in root.find_all(exp.Table):
            if not isinstance(table.this, exp.Identifier):
                return "table-valued functions are not allowed"
            name = table.name.lower()
            schema = (table.db or "").lower()
            if table.catalog:
                return scope_msg
            if self._is_cte_reference(table, name):
                continue
            if schema in SYSTEM_SCHEMAS or (schema and schema not in DEFAULT_SCHEMAS):
                return scope_msg
            if name in NEVER_TABLES or name.startswith(NEVER_PREFIXES):
                return scope_msg
            if name not in self.allowed_tables:
                return scope_msg
        return None

    @staticmethod
    def _is_cte_reference(table: exp.Table, name: str) -> bool:
        """True if `table` names a CTE that is in scope at this point.

        A CTE is visible in the query body and in CTEs defined after it (or in
        itself for WITH RECURSIVE). Anywhere else the name refers to a real
        table, so `WITH a AS (SELECT * FROM secrets), secrets AS (...)` cannot
        hide the real `secrets` table behind a CTE with the same name.
        """
        if table.db:
            return False
        for cte in table.root().find_all(exp.CTE):
            if cte.alias.lower() != name:
                continue
            with_clause = cte.parent
            if not isinstance(with_clause, exp.With):
                continue
            owner = with_clause.parent
            if owner is None or not _inside(table, owner):
                continue
            if not _inside(table, with_clause):
                return True  # in the body of the statement that owns the WITH
            members = with_clause.expressions
            index = next(i for i, member in enumerate(members) if member is cte)
            start = index if with_clause.args.get("recursive") else index + 1
            if any(_inside(table, later) for later in members[start:]):
                return True
        return False

    def cap_select(self, sql: str) -> str:
        """Append LIMIT when a SELECT has none; lower a LIMIT above the cap."""
        root = self._parse_one(sql)
        if root is not None:
            if not isinstance(root, _QUERY_ROOTS):
                return sql
            has_limit = bool(root.args.get("limit") or root.args.get("fetch"))
        else:  # could not parse: fall back to a plain text check
            if not SELECT_RE.match(sql):
                return sql
            has_limit = bool(LIMIT_RE.search(sql))

        if not has_limit:
            return sql.rstrip().rstrip(";") + f" LIMIT {self.read_limit}"
        match = TRAILING_LIMIT_RE.search(sql)
        if match and int(match.group(1)) > self.read_limit:
            return (sql[:match.start()] + f"LIMIT {self.read_limit}"
                    + (match.group(2) or "")).rstrip()
        return sql
