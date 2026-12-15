import unittest
from types import SimpleNamespace

from cheap_agents_lab.agent import run_agent
from cheap_agents_lab.spider.mlx_adapter import make_mlx_generate


class TestMlxAdapter(unittest.TestCase):
    def setUp(self):
        self.templates = []
        self.seeds = []

        def template(history, **opts):
            self.templates.append((history, opts))
            return [42]

        def parser(block, schemas):
            self.assertEqual(schemas[0]["function"]["name"], "get_schema")
            self.assertEqual(block, "<function=get_schema>\n</function>")
            return {"name": "get_schema", "arguments": {}}

        self.tokenizer = SimpleNamespace(
            apply_chat_template=template, tool_parser=parser,
            tool_call_start="<tool_call>", tool_call_end="</tool_call>",
        )

    def client(self, replies):
        replies = iter(replies)

        def stream(*args, **kwargs):
            self.assertEqual(kwargs["max_tokens"], 64)
            text = next(replies)
            yield SimpleNamespace(
                text=text, finish_reason="stop", prompt_tokens=42, generation_tokens=8,
            )

        return SimpleNamespace(
            model=None, tokenizer=self.tokenizer, sampler=None, seed=self.seeds.append,
            stream_generate=stream,
        )

    def test_round_trip(self):
        def get_schema():
            """Возвращает схему тестовой базы."""
            return "singer(id)"
        generate = make_mlx_generate(self.client([
            "<tool_call>\n<function=get_schema>\n</function>\n</tool_call>",
            "SELECT COUNT(*) FROM singer;",
        ]), tools=[get_schema], seed=2, max_tokens=64)
        answer = run_agent(generate, [{"role": "user", "content": "Question"}],
                           tools=[get_schema], max_steps=2)
        self.assertEqual(answer, "SELECT COUNT(*) FROM singer;")
        self.assertEqual(self.seeds, [2])
        history, opts = self.templates[-1]
        self.assertFalse(opts["enable_thinking"])
        self.assertEqual(history[-2]["tool_calls"], [{"name": "get_schema", "arguments": {}}])
        self.assertEqual(history[-1], {"role": "tool", "tool_name": "get_schema", "content": "singer(id)"})

    def test_rejects_incomplete_call(self):
        generate = make_mlx_generate(self.client(["<tool_call>"]), tools=None, seed=2, max_tokens=64)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            generate([{"role": "user", "content": "Question"}])


if __name__ == "__main__":
    unittest.main()
