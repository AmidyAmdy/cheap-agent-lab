"""Преобразование вызовов общего цикла агента в протокол GigaChat v1."""
import json
from types import SimpleNamespace


TOOL_PROPERTIES = {
    "get_schema": {},
    "run_sql": {"sql": {"type": "string"}},
}


def _describe_tools(tools):
    functions = []
    for tool in tools or ():
        name = tool.__name__
        params = TOOL_PROPERTIES[name]
        functions.append({
            "name": name,
            "description": tool.__doc__,
            "parameters": {
                "type": "object", "properties": params, "required": list(params),
            },
        })
    return functions


def _encode_history(history):
    messages = []
    for message in history:
        if not isinstance(message, dict):
            # Сохраняем идентификаторы вызова и состояния из ответа API.
            messages.append(message.gigachat_message)
        elif message["role"] == "tool":
            messages.append({
                "role": "function",
                "name": message["tool_name"],
                "content": json.dumps({"result": message["content"]}),
            })
        else:
            messages.append(message)
    return messages


def _normalize_response(response):
    message = response.choices[0].message
    call = message.function_call
    return SimpleNamespace(
        message=SimpleNamespace(
            content=message.content,
            tool_calls=[SimpleNamespace(function=call)] if call is not None else [],
            gigachat_message=message.model_dump(by_alias=True, exclude_none=True),
        ),
        prompt_eval_count=getattr(response.usage, "prompt_tokens", None),
        eval_count=getattr(response.usage, "completion_tokens", None),
    )


def make_gigachat_generate(client, *, model, tools):
    functions = _describe_tools(tools)

    def generate(history):
        payload = {"model": model, "messages": _encode_history(history), "temperature": 0}
        if functions:
            payload.update(functions=functions, function_call="auto")
        return _normalize_response(client.chat(payload=payload))

    return generate
