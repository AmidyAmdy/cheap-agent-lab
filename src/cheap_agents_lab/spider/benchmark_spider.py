"""Оценка text-to-SQL на Spider 1.0."""
import argparse
import json
import os
import re
import sqlite3
import time
from collections import Counter
from contextlib import closing, nullcontext
from pathlib import Path
from statistics import median

import httpx
import ollama
from gigachat import GigaChat
from gigachat.exceptions import GigaChatException

from cheap_agents_lab.agent import AgentLimitError, run_agent
from cheap_agents_lab.gigachat.adapter import make_gigachat_generate
from cheap_agents_lab.sql.verifier import make_run_sql
from cheap_agents_lab.spider.mlx_adapter import (
    MLX_MODEL, MlxModelError, load_mlx, make_mlx_generate,
)
from main import MODEL, unwrap_sql


PROJECT_ROOT = Path(__file__).resolve().parents[3]
GIGACHAT_MODEL = "GigaChat-3-Ultra"

SPLITS = {
    "dev": ("dev.json", "tables.json", "database"),
    "test": ("test.json", "test_tables.json", "test_database"),
    "train": ("train_spider.json", "tables.json", "database"),
    "train-others": ("train_others.json", "tables.json", "database"),
}
RULE = (
    "Return only one SQLite SELECT query (WITH is allowed). Do not return "
    "query results, Markdown or explanations. Output columns must match the question."
)
SQL_ACTIONS = {
    sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
}


def allow_read(action, arg1, arg2, database, source):
    if action not in SQL_ACTIONS:
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() == "load_extension":
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def format_schema(meta):
    names = meta["table_names_original"]
    columns = meta["column_names_original"]
    by_table = [[] for _ in names]
    for index, name in columns:
        if index >= 0:
            by_table[index].append(name)
    lines = [f"{name}({', '.join(cols)})" for name, cols in zip(names, by_table)]

    def qualified(index):
        table_index, col = columns[index]
        return f"{names[table_index]}.{col}"

    if meta.get("primary_keys"):
        lines.append("Primary keys: " + ", ".join(map(qualified, meta["primary_keys"])))
    if meta.get("foreign_keys"):
        lines.append("Foreign keys: " + ", ".join(
            f"{qualified(child)} -> {qualified(parent)}"
            for child, parent in meta["foreign_keys"]
        ))
    return "\n".join(lines)


def open_database(path):
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    # В некоторых текстовых полях Spider есть некорректные байты UTF-8.
    conn.text_factory = lambda raw: raw.decode("utf-8", errors="surrogateescape")
    conn.execute("PRAGMA query_only = ON")
    conn.execute("PRAGMA trusted_schema = OFF")
    conn.set_authorizer(allow_read)
    return conn


def query_rows(conn, sql, timeout_s, max_rows):
    deadline = time.monotonic() + timeout_s
    conn.set_progress_handler(lambda: time.monotonic() >= deadline, 1_000)
    try:
        with closing(conn.execute(sql)) as cursor:
            rows = cursor.fetchmany(max_rows + 1)
            if len(rows) > max_rows:
                raise ValueError(f"result exceeds {max_rows} rows")
            return len(cursor.description), rows
    finally:
        conn.set_progress_handler(None, 0)


def same_result(candidate, gold, ordered):
    n_candidate, candidate_rows = candidate
    n_gold, gold_rows = gold
    if n_candidate != n_gold:
        return False
    if ordered:
        return candidate_rows == gold_rows
    return Counter(candidate_rows) == Counter(gold_rows)


def make_generate(client, *, provider, model, tools, seed, mlx_max_tokens=512):
    """Возвращает функцию одного вызова модели для общего цикла агента."""
    def generate_ollama(history):
        return client.chat(
            model=model, messages=history, tools=tools,
            options={"temperature": 0, "seed": seed},
        )

    if provider == "ollama":
        return generate_ollama

    if provider == "mlx":
        return make_mlx_generate(client, tools=tools, seed=seed, max_tokens=mlx_max_tokens)
    return make_gigachat_generate(client, model=model, tools=tools)


def predict(client, args, mode, conn, question, schema, counters, trace=None):
    def get_schema() -> str:
        """Return the SQLite database schema and relationships."""
        return schema

    run_sql = make_run_sql(conn)
    tools = None if mode == "direct" else [get_schema, run_sql]
    prompt = f"SQLite schema:\n{schema}\n\nQuestion: {question}" if tools is None else (
        f"Question: {question}\nCall get_schema to inspect the database. "
        "Check the draft with run_sql and correct any errors before answering."
        "After run_sql, return the final SQLite query itself, not the rows, the answer in words, or an explanation."
    )
    messages = [
        {"role": "system", "content": RULE},
        {"role": "user", "content": prompt},
    ]
    generate_once = make_generate(
        client, provider=args.provider, model=args.model, tools=tools, seed=args.seed,
        mlx_max_tokens=args.mlx_max_tokens,
    )

    def generate(history):
        response = generate_once(history)
        # Учитываем ответ, даже если агент отбросит его по дедлайну.
        for key, field in (("input_tokens", "prompt_eval_count"), ("output_tokens", "eval_count")):
            value = getattr(response, field, None)
            if value is not None:
                counters[key] = (counters.get(key) or 0) + value
        return response

    def collect(event):
        if event["event"] == "model_call":
            counters["calls"] += 1
        elif event["event"] == "tool_result":
            counters["tools"][event["name"]] += 1
        elif event["event"] == "stop":
            counters["stop_reason"] = event["reason"]
        if trace is not None:
            trace.append(event)

    result = run_agent(
        generate, messages, tools, max_steps=1 if tools is None else args.max_steps,
        on_event=collect,
        timeout_s=args.timeout_s, max_output_tokens=args.max_output_tokens
    )
    return unwrap_sql(result)


def positive(raw):
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "spider_data")
    parser.add_argument("--split", choices=SPLITS, default="dev")
    parser.add_argument("--mode", choices=("direct", "agent", "both"), default="direct")
    parser.add_argument("--provider", choices=("ollama", "gigachat", "mlx"), default="ollama")
    parser.add_argument("--adapter-path", type=Path, help="directory with the MLX LoRA adapter")
    parser.add_argument("--mlx-max-tokens", type=positive, default=512, help="MLX token cap per model call")
    parser.add_argument("--db-id", help="only questions for this database")
    parser.add_argument(
        "--indices-file", type=Path,
        help="JSON array of unique zero-based indices in the selected split",
    )
    parser.add_argument("--limit", type=positive, help="number of cases; default is the entire selection")
    parser.add_argument("--offset", type=int, default=0, help="skip N cases after applying --db-id")
    parser.add_argument("--model", help="model ID; defaults to the provider's baseline")
    parser.add_argument("--ca-bundle-file", type=Path, help="CA bundle for GigaChat")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=positive, default=5)
    parser.add_argument("--sql-timeout", type=positive, default=3, help="seconds for each evaluated SQL query")
    parser.add_argument("--max-rows", type=positive, default=50_000)
    parser.add_argument("--output", type=Path, help="new JSONL file; existing files are not overwritten")
    parser.add_argument("--gold-only", action="store_true", help="validate reference SQL without Ollama")
    parser.add_argument("--timeout-s", type=positive, help="seconds for every question, including model calls and tool calls")
    parser.add_argument("--max-output-tokens", type=positive, help="stop if the model produces more than this many tokens")
    args = parser.parse_args()
    args.model = args.model or {"ollama": MODEL, "gigachat": GIGACHAT_MODEL, "mlx": MLX_MODEL}[args.provider]
    if args.adapter_path is not None:
        if args.provider != "mlx" or args.gold_only:
            parser.error("--adapter-path requires --provider mlx without --gold-only")
        args.adapter_path = args.adapter_path.expanduser().resolve()
        if not (args.adapter_path / "adapters.safetensors").is_file():
            parser.error(f"MLX adapter weights not found: {args.adapter_path}")
    if args.offset < 0:
        parser.error("--offset must be >= 0")
    if args.indices_file and (args.db_id is not None or args.offset or args.limit is not None):
        parser.error("--indices-file cannot be combined with --db-id, --offset or --limit")

    question_file, schema_file, db_dir = SPLITS[args.split]
    try:
        questions = json.loads((args.data / question_file).read_text(encoding="utf-8"))
        metadata = json.loads((args.data / schema_file).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        parser.error(f"Cannot read Spider data at {args.data}: {error}")
    schemas = {row["db_id"]: format_schema(row) for row in metadata}
    if args.indices_file:
        try:
            indices = json.loads(args.indices_file.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            parser.error(f"Cannot read indices from {args.indices_file}: {error}")
        if (not isinstance(indices, list) or not indices
                or any(type(i) is not int or not 0 <= i < len(questions) for i in indices)):
            parser.error("--indices-file must contain a non-empty JSON list of valid zero-based indices")
        if len(set(indices)) != len(indices):
            parser.error("--indices-file contains duplicate indices")
        cases = [(i, questions[i]) for i in indices]
    else:
        cases = [(i, row) for i, row in enumerate(questions)
                 if args.db_id is None or row["db_id"] == args.db_id]
        cases = cases[args.offset:]
        if args.limit is not None:
            cases = cases[:args.limit]
    if not cases:
        parser.error("No cases selected; check --db-id and --offset")

    modes = ("gold",) if args.gold_only else (
        ("direct", "agent") if args.mode == "both" else (args.mode,)
    )

    client_context = nullcontext()
    if not args.gold_only and args.provider == "ollama":
        client = ollama.Client(timeout=120)
        try:
            client.show(args.model)
        except (ollama.ResponseError, ConnectionError, httpx.HTTPError) as error:
            parser.error(f"Ollama or model {args.model} unavailable: {error}")
        client_context = nullcontext(client)
    elif not args.gold_only and args.provider == "mlx":
        try:
            client_context = nullcontext(load_mlx(args.model, args.adapter_path))
        except (ImportError, OSError, ValueError, RuntimeError) as error:
            parser.error(f"MLX model {args.model} unavailable: {error}")
    elif not args.gold_only:
        credentials = os.environ.get("GIGACHAT_AUTH_KEY")
        if not credentials:
            parser.error("GIGACHAT_AUTH_KEY is not set")
        ca = (args.ca_bundle_file or os.environ.get("GIGACHAT_CA_BUNDLE_FILE")
              or PROJECT_ROOT / "russian_trusted_root_ca_pem.crt")
        ca = Path(ca).expanduser().resolve()
        if not ca.is_file():
            parser.error(f"GigaChat CA bundle not found: {ca}")
        client_context = GigaChat(
            credentials=credentials, scope="GIGACHAT_API_PERS",
            ca_bundle_file=str(ca), timeout=120,
        )

    if args.output:
        try:
            if args.output.parent == Path("."):
                args.output = PROJECT_ROOT / "runs" / "spider" / args.output
            args.output.parent.mkdir(parents=True, exist_ok=True)
            output = args.output.open("x", encoding="utf-8", buffering=1)
        except OSError as error:
            parser.error(str(error))
    else:
        output = nullcontext()

    counts = {mode: Counter() for mode in modes}
    latencies = {mode: [] for mode in modes}
    print(f"Spider {args.split}: {len(cases)} cases, {len({x['db_id'] for _, x in cases})} databases",
          flush=True)
    with client_context as client, output as file:
        for index, example in cases:
            db_id, question, reference = (example[k] for k in ("db_id", "question", "query"))
            try:
                if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", db_id):
                    raise ValueError(f"invalid db_id {db_id!r}")
                path = args.data / db_dir / db_id / f"{db_id}.sqlite"
                schema = schemas[db_id]
                with closing(open_database(path)) as conn:
                    gold = query_rows(conn, reference, args.sql_timeout, args.max_rows)
                gold_error = None
            except (OSError, sqlite3.Error, ValueError, KeyError) as error:
                gold_error = str(error)

            for mode in modes:
                elapsed, candidate, error_detail = None, None, None
                counters = {"calls": 0, "tools": Counter()}
                trace = [] if file is not None else None
                if gold_error is not None:
                    status, error_detail = "gold_error", gold_error
                elif mode == "gold":
                    status = "pass"
                else:
                    try:
                        with closing(open_database(path)) as conn:
                            started = time.monotonic()
                            try:
                                candidate = predict(client, args, mode, conn, question, schema, counters, trace)
                            finally:
                                elapsed = round(time.monotonic() - started, 3)
                            if not candidate:
                                raise ValueError("empty model output")
                            rows = query_rows(conn, candidate, args.sql_timeout, args.max_rows)
                        ordered = bool(example["sql"].get("orderBy"))
                        status = "pass" if same_result(rows, gold, ordered) else "wrong_result"
                    except (ollama.ResponseError, GigaChatException, ConnectionError, httpx.HTTPError, MlxModelError) as error:
                        status, error_detail = "model_error", str(error)
                    except AgentLimitError as error:
                        status, error_detail = "agent_limit", str(error)
                    except (OSError, sqlite3.Error, ValueError) as error:
                        status, error_detail = "prediction_error", str(error)

                counts[mode][status] += 1
                if elapsed is not None:
                    latencies[mode].append(elapsed)
                print(f"[{index}] {db_id} {mode}: {status}"
                      + (f" ({elapsed:.2f}s)" if elapsed is not None else "")
                      + (f" — {error_detail}" if error_detail else ""), flush=True)
                if file:
                    record = {
                        "split": args.split, "index": index, "db_id": db_id,
                        "question": question, "mode": mode, "model": args.model,
                        "provider": args.provider if mode != "gold" else None,
                        "seed": args.seed if mode != "gold" and args.provider in ("ollama", "mlx") else None,
                        "status": status, "stop_reason": counters.get("stop_reason"),
                        "input_tokens": counters.get("input_tokens"),
                        "output_tokens": counters.get("output_tokens"),
                        "gold_sql": reference,
                        "prediction_sql": candidate, "error": error_detail,
                        "latency_s": elapsed, "model_calls": counters["calls"],
                        "tool_calls": counters["tools"], "trace": trace,
                    }
                    if mode != "gold" and args.provider == "mlx":
                        record.update(
                            adapter_path=str(args.adapter_path) if args.adapter_path else None,
                            mlx_max_tokens=args.mlx_max_tokens, thinking=False,
                        )
                    file.write(json.dumps(record, ensure_ascii=True) + "\n")

    for mode in modes:
        result = counts[mode]
        ok = result["pass"]
        eligible = len(cases) if mode == "gold" else len(cases) - result["gold_error"]
        score = f"{100 * ok / eligible:.1f}%" if eligible else "n/a"
        latency = f"; median model+tool time {median(latencies[mode]):.2f}s" if latencies[mode] else ""
        details = ", ".join(f"{key}={value}" for key, value in result.items())
        print(f"{mode}: {ok}/{eligible} ({score}){latency}; {details}")
    return int(any(c["gold_error"] or c["model_error"] for c in counts.values()))


if __name__ == "__main__":
    raise SystemExit(main())
