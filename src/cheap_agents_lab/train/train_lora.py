from transformers import AutoTokenizer
import json
from mlx_lm import load
from functools import partial
from types import SimpleNamespace
from mlx_lm.lora import build_parser, CONFIG_DEFAULTS, train_model
from mlx_lm.tuner.datasets import load_dataset


def check_dataset(path, tokenizer):
    count = 0
    with open(path, "r") as file:
        for i, line in enumerate(file, 1):
            row = json.loads(line)
            messages = row["messages"]
            opts = dict(tools=row["tools"], tokenize=True, return_dict=False, enable_thinking=False)
            full = tokenizer.apply_chat_template(messages, **opts)
            prefix = tokenizer.apply_chat_template(
                messages[:-1], add_generation_prompt=True, **opts
            )
            assert len(full) > len(prefix) and full[:len(prefix)] == prefix, f"{path}:{i}"
            count += 1
    return count


def main():
    model, tokenizer = load("mlx-community/Qwen3.5-4B-MLX-4bit")
    count1 = check_dataset("/Users/dmitry/cheap-agents-lab/runs/spider/lora-smoke-1797366629/train.jsonl", tokenizer=tokenizer)
    count2 = check_dataset("/Users/dmitry/cheap-agents-lab/runs/spider/lora-smoke-1797366629/valid.jsonl", tokenizer=tokenizer)
    print(count1, count2)

    training_tokenizer = SimpleNamespace(
        apply_chat_template=partial(tokenizer.apply_chat_template, enable_thinking=False)
    )
    args = build_parser().parse_args([
        "--train", "--mask-prompt",
        "--data", "runs/spider/lora-smoke-1797366629",
    ])
    train_set, valid_set, _ = load_dataset(args, training_tokenizer)
    print("MLX:", len(train_set), len(valid_set))
    for key, value in CONFIG_DEFAULTS.items():
        if getattr(args, key, None) is None:
            setattr(args, key, value)

    args.iters = 2
    args.batch_size = 1
    args.num_layers = 1
    args.val_batches = 1
    args.steps_per_report = 1
    args.save_every = 2
    args.model = "mlx-community/Qwen3.5-4B-MLX-4bit"
    args.grad_checkpoint = True
    args.adapter_path = "runs/spider/lora-smoke-1797366629/adapters"

    train_model(args, model, train_set, valid_set)



if __name__=="__main__":
    main()