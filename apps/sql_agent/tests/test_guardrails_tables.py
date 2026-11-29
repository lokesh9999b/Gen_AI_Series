"""Table allow-list, parsing and read-cap tests for the SQL guardrails.

Pure functions only: no database, no API keys.
"""
import pytest

from sql_agent.guardrails import Guardrails


@pytest.fixture()
def guard():
    return Guardrails(allowed_tables=("tasks",), read_limit=10)


# --- Every way of reaching a table outside the allow-list must be blocked ----

BYPASS_ATTEMPTS = [
    "SELECT * FROM tasks t JOIN secrets s ON 1=1",
    "SELECT * FROM tasks, secrets",
    "SELECT * FROM tasks WHERE id IN (SELECT id FROM secrets)",
    "SELECT (SELECT count(*) FROM secrets) AS n FROM tasks",
    "SELECT id FROM tasks UNION SELECT id FROM secrets",
    "SELECT id FROM tasks UNION ALL SELECT id FROM secrets",
    "INSERT INTO secrets(title) VALUES ('tasks')",
    "INSERT INTO tasks(title) SELECT title FROM secrets",
    "UPDATE secrets SET x = 1 WHERE y = 'tasks'",
    "DELETE FROM secrets WHERE id IN (SELECT id FROM tasks)",
    "DELETE FROM tasks WHERE id IN (SELECT id FROM secrets)",
    'SELECT * FROM "secrets"',
    "SELECT * FROM `secrets`",
    "SELECT * FROM SECRETS",
    "SELECT * FROM tasks WHERE EXISTS (SELECT 1 FROM secrets)",
]


@pytest.mark.parametrize("sql", BYPASS_ATTEMPTS)
def test_other_tables_are_blocked_wherever_they_appear(guard, sql):
    assert guard.check_blocked(sql) is not None


CTE_ATTEMPTS = [
    # the CTE hides the real `secrets` table behind a same-named alias
    "WITH a AS (SELECT * FROM secrets), secrets AS (SELECT 1 AS id) SELECT * FROM a",
    "WITH secrets AS (SELECT * FROM secrets) SELECT * FROM secrets",
    "WITH x AS (SELECT * FROM secrets) SELECT * FROM tasks",
    "WITH x AS (SELECT * FROM secrets) SELECT * FROM x",
]


@pytest.mark.parametrize("sql", CTE_ATTEMPTS)
def test_cte_cannot_hide_a_forbidden_table(guard, sql):
    assert guard.check_blocked(sql) is not None


SYSTEM_ATTEMPTS = [
    "SELECT * FROM sqlite_master",
    "SELECT * FROM main.sqlite_master",
    "SELECT * FROM information_schema.tables",
    "SELECT * FROM pg_catalog.pg_tables",
    "SELECT * FROM pg_tables",
    "SELECT * FROM otherdb.tasks",
    "SELECT * FROM cat.main.tasks",
    "SELECT * FROM pragma_table_info('tasks')",
    "SELECT * FROM users",
    "DELETE FROM users WHERE id = 1",
]


@pytest.mark.parametrize("sql", SYSTEM_ATTEMPTS)
def test_system_and_foreign_schemas_are_blocked(guard, sql):
    assert guard.check_blocked(sql) is not None


def test_never_tables_stay_blocked_even_when_allow_listed():
    assert Guardrails(allowed_tables=("users",)).check_blocked("SELECT * FROM users") is not None


@pytest.mark.parametrize("sql", [
    "SELECT * INTO copy FROM tasks",
    "SELECT load_extension('x') FROM tasks",
    "SELECT pg_read_file('/etc/passwd') FROM tasks",
    "SELECT sleep(10) FROM tasks",
    "PRAGMA table_info(tasks)",
    "ATTACH DATABASE 'x.db' AS x",
    "DROP TABLE tasks",
    "CREATE TABLE t2 AS SELECT * FROM tasks",
    "SELECT * FROM tasks; DROP TABLE tasks",
    "SELECT * FROM tasks -- hidden",
    "SELECT /* hidden */ * FROM tasks",
    "SELECT * FROM tasks WHERE",
    "",
])
def test_other_dangerous_or_unparseable_sql_is_blocked(guard, sql):
    assert guard.check_blocked(sql) is not None


# --- Legitimate queries must keep working ------------------------------------

LEGITIMATE = [
    "SELECT * FROM tasks",
    "SELECT * FROM tasks;",
    "SELECT * FROM main.tasks LIMIT 5",
    "SELECT * FROM tasks a JOIN tasks b ON a.id = b.id",
    "SELECT * FROM tasks WHERE id IN (SELECT id FROM tasks WHERE status = 'pending')",
    "SELECT id FROM tasks UNION SELECT id FROM tasks",
    "WITH recent AS (SELECT * FROM tasks) SELECT * FROM recent",
    "WITH a AS (SELECT * FROM tasks), b AS (SELECT * FROM a) SELECT * FROM b",
    "WITH RECURSIVE r AS (SELECT 1 AS n UNION ALL SELECT n + 1 FROM r WHERE n < 3) SELECT * FROM r",
    "SELECT user_name, account_id FROM tasks",
    "INSERT INTO tasks(title) VALUES ('drop the ball')",
    "INSERT INTO tasks(title) VALUES ('a; b')",
    "INSERT INTO tasks(title) VALUES ('wait -- later')",
    "INSERT INTO tasks(title) VALUES ('review account and user permissions')",
    "SELECT * FROM tasks WHERE title = 'select * from secrets'",
    "UPDATE tasks SET status = 'completed' WHERE id = 1",
    "DELETE FROM tasks WHERE id = 1",
]


@pytest.mark.parametrize("sql", LEGITIMATE)
def test_legitimate_queries_are_allowed(guard, sql):
    assert guard.check_blocked(sql) is None, guard.check_blocked(sql)


def test_cte_defined_after_its_use_does_not_count_as_a_cte():
    # `b` is used by `a` before it is defined, so it is the real table `b`.
    g = Guardrails(allowed_tables=("tasks",))
    sql = "WITH a AS (SELECT * FROM b), b AS (SELECT * FROM tasks) SELECT * FROM a"
    assert g.check_blocked(sql) is not None


@pytest.mark.parametrize("dialect", ["sqlite", "postgresql", "mysql"])
def test_dialects_parse_common_queries(dialect):
    g = Guardrails(allowed_tables=("tasks",), dialect=dialect)
    assert g.check_blocked("SELECT * FROM tasks ORDER BY id LIMIT 5 OFFSET 2") is None
    assert g.check_blocked("SELECT * FROM tasks JOIN secrets ON 1=1") is not None


def test_postgres_style_names_are_mapped():
    assert Guardrails(dialect="postgresql").dialect == "postgres"


# --- Writes and the read cap -------------------------------------------------

def test_is_write_detects_writes_including_cte_wrapped():
    assert Guardrails.is_write("INSERT INTO tasks(title) VALUES ('a')")
    assert Guardrails.is_write("update tasks set status='x'")
    assert Guardrails.is_write("WITH x AS (SELECT id FROM tasks) DELETE FROM tasks WHERE id IN (SELECT id FROM x)")
    assert not Guardrails.is_write("SELECT * FROM tasks")
    assert not Guardrails.is_write("INSERT INTO tasks(title) VALUES ('a'); DROP TABLE tasks")


def test_cap_adds_limit_when_missing(guard):
    assert guard.cap_select("SELECT * FROM tasks") == "SELECT * FROM tasks LIMIT 10"
    assert guard.cap_select("SELECT * FROM tasks;") == "SELECT * FROM tasks LIMIT 10"


def test_cap_ignores_the_word_limit_inside_a_string(guard):
    sql = "SELECT * FROM tasks WHERE title = 'limit 5'"
    assert guard.cap_select(sql).endswith("LIMIT 10")


def test_cap_keeps_small_limits_and_lowers_large_ones(guard):
    assert guard.cap_select("SELECT * FROM tasks LIMIT 5") == "SELECT * FROM tasks LIMIT 5"
    assert guard.cap_select("SELECT * FROM tasks LIMIT 100000") == "SELECT * FROM tasks LIMIT 10"
    assert guard.cap_select("SELECT * FROM tasks LIMIT 500 OFFSET 20") == "SELECT * FROM tasks LIMIT 10 OFFSET 20"


def test_cap_leaves_writes_alone(guard):
    sql = "DELETE FROM tasks WHERE id = 1"
    assert guard.cap_select(sql) == sql
