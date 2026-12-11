"""Общий цикл агента с нативными вызовами инструментов. Модель и инструменты передаёт вызывающий код."""
from inspect import signature
from time import monotonic
import json

class AgentLimitError(ValueError):
    """Модель не вернула финальный ответ за отведённое число вызовов."""


def run_agent(generate, messages, tools=None, *, max_steps=5, on_event=None, timeout_s=None, max_output_tokens=None):
    """Возвращает финальный текст и, если задан обработчик, передаёт ему события для записи в JSON.

    generate(history) возвращает объект ответа с полем .message, как в Ollama.
    В tools передаются только разрешённые функции; цикл находит их по имени.
    timeout_s задаёт общий дедлайн, но не прерывает синхронные вызовы.
    max_output_tokens задаёт максимальное число токенов в выходном тексте.
    """
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    history = list(messages)
    functions = {fn.__name__: fn for fn in (tools or ())}

    def emit(event, **data):
        if on_event is not None:
            on_event({"event": event, **data})

    emit("start", messages=history[:], tools=list(functions), max_steps=max_steps)
    deadline = monotonic() + timeout_s if timeout_s is not None else None
    total_output_tokens = 0

    def check_deadline(step):
        if deadline is not None and monotonic() >= deadline:
            emit("stop", step=step, reason="time_limit")
            raise AgentLimitError("agent timeout")

    tool_counts = {}
    for step in range(1, max_steps + 1):
        check_deadline(step)
        emit("model_call", step=step)
        started = monotonic()
        try:
            response = generate(history[:])
        except Exception as error:
            emit("stop", step=step, reason="model_error", error_type=type(error).__name__)
            raise
        check_deadline(step)
        message = response.message
        calls = [
            (call.function.name, call.function.arguments)
            for call in (message.tool_calls or [])
        ]
        content = message.content or ""
        emit(
            "assistant",
            step=step,
            content=content,
            tool_calls=[{"name": name, "arguments": args} for name, args in calls],
            input_tokens=getattr(response, "prompt_eval_count", None),
            output_tokens=getattr(response, "eval_count", None),
            elapsed_s=round(monotonic() - started, 6),
        )
        check_deadline(step)
        total_output_tokens += getattr(response, "eval_count", 0) or 0
        if max_output_tokens is not None and total_output_tokens > max_output_tokens:
            emit("stop", step=step, reason="token_limit")
            raise AgentLimitError("output token limit exceeded")
        if not calls:
            emit("stop", step=step, reason="final_answer")
            return content
        if not functions:
            emit("stop", step=step, reason="unexpected_tool_call")
            raise ValueError("unexpected tool call in direct mode")

        history.append(message)
        for name, args in calls:
            started = monotonic()
            handler = functions.get(name)
            if handler is None:
                result, status = "Tool error: unknown tool", "unknown_tool"
            elif not isinstance(args, dict):
                result, status = "Tool error: arguments must be an object", "invalid_arguments"
            else:
                try:
                    signature(handler).bind(**args)
                except TypeError as error:
                    result, status = f"Tool error: {error}", "invalid_arguments"
                else:
                    key = (name, json.dumps(args, sort_keys=True))
                    tool_counts[key] = tool_counts.get(key, 0) + 1
                    if tool_counts[key] > 2:
                        emit("stop", step=step, reason="repeated_call", name=name, arguments=args)
                        raise AgentLimitError("repeated tool call")
                    check_deadline(step)
                    try:
                        result = str(handler(**args))
                        status = "tool_error" if result.startswith(("Tool error:", "SQL error:")) else "ok"
                    except Exception as error:
                        result, status = f"Tool error: {type(error).__name__}", "tool_error"
            history.append({"role": "tool", "tool_name": name, "content": result})
            emit("tool_result", step=step, name=name, arguments=args, content=result,
                 status=status, elapsed_s=round(monotonic() - started, 6))
            check_deadline(step)


    emit("stop", step=max_steps, reason="max_steps")
    raise AgentLimitError("no final SQL within the model call limit")
