import re
from contextlib import closing

import ollama

from cheap_agents_lab.sql.describe import get_schema
from cheap_agents_lab.sql.verifier import check_sql, make_demo_db, make_run_sql

MODEL = "qwen3.5:9b"
FORMAT = "Финальный ответ начинается с SELECT или WITH и содержит только текст одного SQL-запроса, даже после вызова run_sql. Не выводи данные из результата: «верни только имена» и похожие условия относятся к столбцам запроса. Без Markdown и пояснений."
CASES = [
    ("Сколько всего заказов?", "SELECT COUNT(*) FROM orders"),
    ("Какова общая сумма заказов?", "SELECT SUM(total) FROM orders"),
    ("Сколько заказов строго дороже 200?", "SELECT COUNT(*) FROM orders WHERE total > 200"),
    ("На какую сумму заказал Bob?", "SELECT SUM(total) FROM orders WHERE customer_id = (SELECT id FROM customers WHERE name = 'Bob')"),
    (
        "Сколько заказов сделал каждый клиент, включая клиентов без заказов? Верни имя и число заказов, отсортируй по имени.",
        "SELECT c.name, COUNT(o.id) FROM customers c "
        "LEFT JOIN orders o ON o.customer_id = c.id GROUP BY c.id, c.name ORDER BY c.name",
    ),
    (
        "Какие клиенты сделали больше одного заказа? Верни только имена, отсортируй по имени.",
        "SELECT c.name FROM customers c JOIN orders o ON o.customer_id = c.id "
        "GROUP BY c.id, c.name HAVING COUNT(*) > 1 ORDER BY c.name",
    ),
    (
        "Кто потратил больше всех по общей сумме заказов? Верни только имя одного клиента. При равенстве выбери первое имя по алфавиту.",
        "SELECT c.name FROM customers c JOIN orders o ON o.customer_id = c.id "
        "GROUP BY c.id, c.name ORDER BY SUM(o.total) DESC, c.name LIMIT 1",
    ),
    (
        "У каких клиентов нет ни одного заказа? Верни только имена, отсортируй по имени.",
        "SELECT c.name FROM customers c WHERE NOT EXISTS "
        "(SELECT 1 FROM orders o WHERE o.customer_id = c.id) ORDER BY c.name",
    ),
]


def unwrap_sql(text):
    text = text.strip()
    fenced = re.fullmatch(r"```(?:sql)?[ \t]*\r?\n(.+?)\r?\n```", text, re.IGNORECASE | re.DOTALL)
    if fenced and not any(line.lstrip().startswith("```") for line in fenced[1].splitlines()):
        return fenced[1].strip()
    return text


def run_case(conn, question, reference_sql):
    run_sql = make_run_sql(conn)
    print(question, flush=True)
    messages = [
        {"role": "user", "content": f"{question} Перед тем как писать SQL, запроси схему через get_schema. Затем проверь черновик через run_sql и при ошибке исправь запрос. {FORMAT}"}
    ]

    for _ in range(5):
        answer = ollama.chat(model=MODEL, messages=messages, tools=[get_schema, run_sql])
        if answer.message.tool_calls:
            messages.append(answer.message)
            for call in answer.message.tool_calls:
                name = call.function.name
                print("Tool:", name, flush=True)
                if name == "get_schema":
                    schema = get_schema()(conn)
                    result = schema if isinstance(schema, str) and schema else "Tool error: схема недоступна"
                elif name == "run_sql":
                    sql = (call.function.arguments or {}).get("sql")
                    result = run_sql(sql) if isinstance(sql, str) and sql.strip() else "Tool error: sql должен быть непустой строкой"
                else:
                    result = f"Tool error: неизвестный инструмент {name}"
                messages.append({"role": "tool", "tool_name": name, "content": result})
        else:
            answer = (answer.message.content or "").strip()
            print("SQL:", answer)
            sql = unwrap_sql(answer)
            if sql != answer:
                print("Формат: снята Markdown-обёртка.")
            passed = bool(sql) and check_sql(conn, sql, reference_sql)
            print("PASSED\n" if passed else "FAILED\n", flush=True)
            return passed
    print("FAILED: не удалось получить SQL после 5 попыток.\n")
    return False


def main():
    with closing(make_demo_db()) as conn:
        results = [run_case(conn, question, reference_sql) for question, reference_sql in CASES]
    print(f"Итого: {sum(results)}/{len(results)}")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
