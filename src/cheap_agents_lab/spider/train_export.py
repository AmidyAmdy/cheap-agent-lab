import json
import argparse
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_schema",
            "description": "Return the SQLite database schema and relationships.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_sql",
            "description": "Выполняет SQL и возвращает до 10 строк или ошибку.",
            "parameters": {
                "type": "object",
                "properties": {"sql": {"type": "string"}},
                "required": ["sql"],
            },
        },
    }
]

def parse_file(input, output):
    train_dataset = []
    with open(input, "r") as teacher:
        for line in teacher:
            data = json.loads(line)
            if data["split"] == "train" and data["mode"] == "agent" and data["status"] == "pass":
                trace = data["trace"]
                messages = trace[0]["messages"].copy()
                for event in trace:
                    if event["event"] == "assistant":
                        messages.append({
                            "role": "assistant",
                            "content": event["content"],
                            "tool_calls": event["tool_calls"],
                        })
                    elif event["event"] == "tool_result":
                        messages.append({
                            "role": "tool",
                            "tool_name": event["name"],
                            "content": event["content"],
                        })
                has_tool = any(message["role"] == "tool" for message in messages)
                last = messages[-1]

                if has_tool and last["role"] == "assistant" and last["content"].strip() and not last["tool_calls"]:
                    train_dataset.append(messages)

    with open(output, "w") as out:
        for line in train_dataset:
            out.write(json.dumps({"messages": line}, ensure_ascii=False) + "\n")


def get_train_data(input, output):
    examples = []
    with open(input, "r") as file:
        for line in file:
            messages = json.loads(line)["messages"]
            for i, message in enumerate(messages):
                if message["role"] == "assistant":
                    examples.append(messages[:i+1])
    with open(output, "w") as out:
        for line in examples:
            out.write(json.dumps({"messages": line, "tools": TOOLS}, ensure_ascii=False) + "\n")



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=PROJECT_ROOT / "runs" / "spider" / "teacher-train.jsonl")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "runs" / "spider" / "teacher-trajectories.jsonl")
    parser.add_argument("--train", type=Path, default=PROJECT_ROOT / "runs" / "spider" / "train-dataset.jsonl")
    args = parser.parse_args()
    parse_file(input=args.input, output=args.output)
    get_train_data(input=args.output, output=args.train)

if __name__ == "__main__":
    raise SystemExit(main())
