import sqlite3

from cheap_agents_lab.sql.verifier import make_demo_db

def get_schema():
    """Возвращает имена таблиц и колонок базы данных"""

    def describe_sql(conn):
        schema = ""
        try:
            cursor = conn.execute("SELECT * FROM orders LIMIT 0")
            schema = f"orders({', '.join(description[0] for description in cursor.description)})"
            cursor = conn.execute("SELECT * FROM customers LIMIT 0")
            schema += f", customers({', '.join(description[0] for description in cursor.description)})"
            schema += f", foreign key: orders.customer_id REFERENCES customers(id)"
            return schema
        except sqlite3.Error as e:
            return str(e)

    return describe_sql

conn = make_demo_db()
