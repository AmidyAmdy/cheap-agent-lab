import sqlite3
import time

from cheap_agents_lab.sql.verifier import check_sql, make_demo_db

conn = make_demo_db()

assert not check_sql(conn, "SELECT id FROM orders ORDER BY id", "SELECT id FROM orders ORDER BY id", timeout_s=0, progress_every=1)
assert check_sql(conn, "SELECT id FROM orders ORDER BY id", "SELECT id FROM orders ORDER BY id")
assert not check_sql(conn, "SELECT id FROM orders ORDER BY id", "SELECT id FROM orders ORDER BY id", max_rows=2)
assert check_sql(conn, "SELECT id FROM orders ORDER BY id", "SELECT id FROM orders ORDER BY id", max_rows=3)
assert check_sql(conn, "SELECT COUNT(id) FROM orders", "SELECT COUNT(*) FROM orders")
assert not check_sql(conn, "SELECT SUM(total) FROM orders", "SELECT COUNT(*) FROM orders")
assert not check_sql(conn, "SELECT missing_column FROM orders", "SELECT COUNT(*) FROM orders")
assert not check_sql(conn, "DELETE FROM orders", "SELECT COUNT(*) FROM orders")
assert conn.execute("SELECT COUNT(*) FROM orders").fetchall() == [(3,)]