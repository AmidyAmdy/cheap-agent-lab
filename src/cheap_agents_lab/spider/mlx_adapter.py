"""Адаптер MLX-LM для общего цикла SQL-агента."""
import re
from types import SimpleNamespace


MLX_MODEL = "mlx-community/Qwen3.5-4B-MLX-4bit"
TOOL_PROPERTIES = {"get_schema": {}, "run_sql": {"sql": {"type": "string"}}}


class MlxModelError(RuntimeError):
    """Ошибка локальной генерации MLX."""


def load_mlx(model_id, adapter_path):
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    model, tokenizer = load(model_id, adapter_path=str(adapter_path) if adapter_path else None)
    return SimpleNamespace(
        model=model, tokenizer=tokenizer, stream_generate=stream_generate,
        sampler=make_sampler(temp=0), seed=mx.random.seed,
    )


def describe_tools(tools):
    schemas = []
    for tool in tools or ():
        params = TOOL_PROPERTIES[tool.__name__]
        schemas.append({"type": "function", "function": {
            "name": tool.__name__, "description": tool.__doc__,
            "parameters": {
                "type": "object", "properties": params, "required": list(params),
            },
        }})
    return schemas


def encode_history(history):
    return [
        message if isinstance(message, dict) else {
            "role": "assistant", "content": message.content,
            "tool_calls": [
                {"name": call.function.name, "arguments": call.function.arguments}
                for call in message.tool_calls
            ],
        }
        for message in history
    ]


def decode_reply(text, tokenizer, schemas):
    start, end = tokenizer.tool_call_start, tokenizer.tool_call_end
    if not start or not end:
        return text.strip(), []
    pattern = re.escape(start) + "(.*?)" + re.escape(end)
    parts = re.split(pattern, text, flags=re.DOTALL)
    content = "".join(parts[::2]).strip()
    if start in content or end in content or any(start in block for block in parts[1::2]):
        raise ValueError("incomplete MLX tool call")
    calls = []
    for block in parts[1::2]:
        parsed = tokenizer.tool_parser(block.strip(), schemas)
        for call in parsed if isinstance(parsed, list) else (parsed,):
            if not isinstance(call.get("name"), str) or not isinstance(call.get("arguments"), dict):
                raise ValueError("invalid MLX tool call")
            calls.append(SimpleNamespace(function=SimpleNamespace(
                name=call["name"], arguments=call["arguments"],
            )))
    return content, calls


def make_mlx_generate(client, *, tools, seed, max_tokens):
    schemas = describe_tools(tools)
    tokenizer = client.tokenizer
    if schemas and not tokenizer.tool_parser:
        raise MlxModelError("the MLX tokenizer has no tool parser")
    client.seed(seed)

    def generate(history):
        prompt = tokenizer.apply_chat_template(
            encode_history(history), tools=schemas or None, tokenize=True,
            return_dict=False, add_generation_prompt=True, enable_thinking=False,
        )
        pieces = []
        last = None
        try:
            for last in client.stream_generate(
                client.model, tokenizer, prompt, max_tokens=max_tokens, sampler=client.sampler,
            ):
                pieces.append(last.text)
        except RuntimeError as error:
            raise MlxModelError(str(error)) from error
        if last is None:
            raise MlxModelError("MLX returned no generation")
        if last.finish_reason == "length":
            raise ValueError("MLX reached the per-call token cap before a complete reply")
        content, calls = decode_reply("".join(pieces), tokenizer, schemas)
        return SimpleNamespace(
            message=SimpleNamespace(content=content, tool_calls=calls),
            prompt_eval_count=last.prompt_tokens, eval_count=last.generation_tokens,
        )

    return generate
