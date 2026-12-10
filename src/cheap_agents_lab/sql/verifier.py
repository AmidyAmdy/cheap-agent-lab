import sqlite3
import time
from contextlib import closing

def make_demo_db():
    conn = sqlite3.connect(':memory:')
    conn.execute('CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT)')
    conn.execute('''
        CREATE TABLE orders (
            id INTEGER PRIMARY KEY,
            total INTEGER,
            customer_id INTEGER REFERENCES customers(id)
        )
    ''')    
    conn.execute('INSERT INTO orders (id, total, customer_id) VALUES (1, 100, 1)')
    conn.execute('INSERT INTO orders (id, total, customer_id) VALUES (2, 200, 2)')
    conn.execute('INSERT INTO orders (id, total, customer_id) VALUES (3, 300, 1)')
    conn.execute('INSERT INTO customers (id, name) VALUES (1, "Alice")')
    conn.execute('INSERT INTO customers (id, name) VALUES (2, "Bob")')
    conn.execute("INSERT INTO customers (id, name) VALUES (?, ?)", (3, "Carol"))
    conn.commit()
    conn.execute("PRAGMA query_only = ON")
    conn.set_authorizer(lambda action_code, *args: sqlite3.SQLITE_OK if action_code in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION) else sqlite3.SQLITE_DENY)
    return conn

def check_sql(conn, candidate_sql, reference_sql, max_rows=100, timeout_s=0.5, progress_every=1000):
    end_time = time.monotonic() + timeout_s

    def callback():
        return 1 if time.monotonic() >= end_time else 0

    try:
        conn.set_progress_handler(callback, progress_every)
        cursor = conn.execute(candidate_sql)
        candidate_result = cursor.fetchmany(max_rows + 1)
        if len(candidate_result) > max_rows:
            return False
    except sqlite3.Error:
        return False
    finally:
        conn.set_progress_handler(None, 0)
    cursor = conn.execute(reference_sql)
    reference_result = cursor.fetchall()
    return candidate_result == reference_result


def exec_sql(conn, sql, timeout_s=0.5):
    deadline = time.monotonic() + timeout_s

    def timed_out():
        return time.monotonic() >= deadline

    try:
        conn.set_progress_handler(timed_out, 1000)
        if timed_out():
            return "SQL error: query timed out"
        with closing(conn.execute(sql)) as cursor:
            return cursor.fetchmany(10)
    except sqlite3.Error as e:
        return f"SQL error: {e}"
    finally:
        conn.set_progress_handler(None, 0)


def make_run_sql(conn):
    def run_sql(sql: str) -> str:
        """Выполняет SQL и возвращает до 10 строк или ошибку."""
        if not isinstance(sql, str) or not sql.strip():
            return "Tool error: sql must be a non-empty string"
        return str(exec_sql(conn, sql))

    return run_sql

