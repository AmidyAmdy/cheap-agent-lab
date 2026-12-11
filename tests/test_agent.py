import unittest
from types import SimpleNamespace
from unittest.mock import patch

from cheap_agents_lab.agent import AgentLimitError, run_agent


class TestRunAgent(unittest.TestCase):
    def test_schema_then_final_sql(self):
        schema = "singer(id, name)"
        expected_sql = "SELECT COUNT(*) FROM singer"
        calls = []

        def get_schema():
            return schema

        def generate(history):
            calls.append(history)
            if len(calls) == 1:
                tool_call = SimpleNamespace(
                    function=SimpleNamespace(name="get_schema", arguments={})
                )
                return SimpleNamespace(
                    message=SimpleNamespace(content="", tool_calls=[tool_call])
                )

            self.assertEqual(history[-1], {"role": "tool", "tool_name": "get_schema", "content": schema})
            return SimpleNamespace(
                message=SimpleNamespace(content=expected_sql, tool_calls=[])
            )

        messages = [{"role": "user", "content": "How many singers?"}]
        actual_sql = run_agent(generate, messages, tools=[get_schema], max_steps=2)
        # TODO: проверь actual_sql и количество вызовов generate.
        self.assertEqual(actual_sql, expected_sql)
        self.assertEqual(len(calls), 2)

    def test_raises_when_model_never_finishes(self):
        calls = []
        def get_schema():
            return ""

        def generate(history):
            calls.append(history)
            tool_call = SimpleNamespace(
                function=SimpleNamespace(name="get_schema", arguments={})
            )
            return SimpleNamespace(
                message=SimpleNamespace(content="", tool_calls=[tool_call])
            )

        messages = [{"role": "user", "content": "How many singers?"}]
        with self.assertRaises(AgentLimitError):
            run_agent(generate, messages, tools=[get_schema], max_steps=2)

        self.assertEqual(len(calls), 2)

    def test_stops_before_third_identical_tool_call(self):
        calls = []
        events = []
        tool_calls = []
        def get_schema():
            tool_calls.append("get_schema")
            return ""

        def generate(history):
            calls.append(history)
            tool_call = SimpleNamespace(
                function=SimpleNamespace(name="get_schema", arguments={})
            )
            return SimpleNamespace(
                message=SimpleNamespace(content="", tool_calls=[tool_call])
            )

        messages = [{"role": "user", "content": "How many singers?"}]
        with self.assertRaises(AgentLimitError):
            run_agent(generate, messages, tools=[get_schema], max_steps=5, on_event=events.append)

        self.assertEqual(len(calls), 3)
        self.assertEqual(len(tool_calls), 2)
        self.assertEqual(events[-1]["reason"], "repeated_call")

    def test_argument_order_does_not_reset_repeat_limit(self):

        requests = [
            {"table": "singer", "column": "id"},
            {"table": "singer", "column": "name"},
            {"column": "id", "table": "singer"},
            {"table": "singer", "column": "id"},
        ]

        calls = []
        events = []
        tool_calls = []

        def lookup(table, column):
            tool_calls.append((table, column))
            return "ok"

        def generate(history):
            args = requests[len(calls)]
            calls.append(history)
            tool_call = SimpleNamespace(
                function=SimpleNamespace(name="lookup", arguments=args)
            )
            return SimpleNamespace(
                message=SimpleNamespace(content="", tool_calls=[tool_call])
            )

        messages = [{"role": "user", "content": "How many singers?"}]
        with self.assertRaises(AgentLimitError):
            run_agent(generate, messages, tools=[lookup], max_steps=5, on_event=events.append)

        self.assertEqual(len(calls), 4)
        self.assertEqual(tool_calls, [("singer", "id"), ("singer", "name"), ("singer", "id")])
        self.assertEqual(events[-1]["reason"], "repeated_call")

    def test_time_limit_stops_before_tool_execution(self):
        calls = []
        events = []
        tool_calls = []

        def get_schema():
            tool_calls.append("get_schema")
            return ""

        def generate(history):
            nonlocal now
            now = 2.0
            calls.append(history)
            tool_call = SimpleNamespace(
                function=SimpleNamespace(name="get_schema", arguments={})
            )
            return SimpleNamespace(
                message=SimpleNamespace(content="", tool_calls=[tool_call])
            )

        messages = [{"role": "user", "content": "How many singers?"}]
        now = 0.0
        with patch("cheap_agents_lab.agent.monotonic", side_effect=lambda: now):
            with self.assertRaises(AgentLimitError):
                run_agent(generate, messages, tools=[get_schema], max_steps=5, on_event=events.append, timeout_s=1)

        self.assertEqual(len(calls), 1)
        self.assertEqual(len(tool_calls), 0)
        self.assertEqual(events[-1]["reason"], "time_limit")

    def test_cumulative_output_token_limit_stops_before_tool_execution(self):
        calls = []
        events = []
        tool_calls = []

        def get_schema():
            tool_calls.append("get_schema")
            return ""

        def generate(history):
            calls.append(history)
            tool_call = SimpleNamespace(
                function=SimpleNamespace(name="get_schema", arguments={})
            )
            return SimpleNamespace(
                message=SimpleNamespace(content="", tool_calls=[tool_call]),
                eval_count=6,
            )

        messages = [{"role": "user", "content": "How many singers?"}]
        with self.assertRaises(AgentLimitError):
            run_agent(generate, messages, tools=[get_schema], max_steps=5, on_event=events.append, max_output_tokens=10)

        self.assertEqual(len(calls), 2)
        self.assertEqual(len(tool_calls), 1)
        self.assertEqual(events[-1]["reason"], "token_limit")
