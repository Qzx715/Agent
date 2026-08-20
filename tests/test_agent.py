from __future__ import annotations

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mini_agent import Settings, create_default_agent  # noqa: E402
from mini_agent.llm import OpenAICompatibleChatClient, normalize_chat_completions_url  # noqa: E402
from mini_agent.planner import LLMPlanner  # noqa: E402
from mini_agent.tools import create_default_registry  # noqa: E402


TEST_SETTINGS = Settings(
    planner="rule",
    weather_provider="mock",
)


class AgentTest(unittest.TestCase):
    def test_weather_task_calls_weather_tool(self) -> None:
        agent = create_default_agent(TEST_SETTINGS)

        response = agent.run("帮我查上海天气")

        self.assertEqual(len(response.tool_calls), 1)
        self.assertEqual(response.tool_calls[0].name, "get_weather")
        self.assertEqual(response.tool_calls[0].arguments, {"city": "上海"})
        self.assertIn("上海天气", response.answer)

    def test_unknown_city_still_returns_demo_weather(self) -> None:
        agent = create_default_agent(TEST_SETTINGS)

        response = agent.run("帮我查苏州天气")

        self.assertEqual(response.tool_calls[0].arguments, {"city": "苏州"})
        self.assertIn("苏州天气", response.answer)

    def test_non_weather_task_explains_current_scope(self) -> None:
        agent = create_default_agent(TEST_SETTINGS)

        response = agent.run("帮我写一封求职邮件")

        self.assertEqual(response.tool_calls, [])
        self.assertIn("目前只会处理天气类任务", response.answer)

    def test_llm_planner_can_parse_tool_call_json(self) -> None:
        class FakeClient(OpenAICompatibleChatClient):
            @property
            def is_configured(self) -> bool:
                return True

            def complete_json(self, messages: list[dict[str, str]]) -> dict[str, object]:
                return {
                    "tool_calls": [
                        {
                            "name": "get_weather",
                            "arguments": {"city": "杭州"},
                        }
                    ]
                }

        planner = LLMPlanner(
            FakeClient(
                api_key="test-key",
                base_url="https://example.test/v1/chat/completions",
                model="test-model",
            )
        )

        calls = planner.plan("杭州今天适合出门吗", create_default_registry(weather_provider="mock"))

        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "get_weather")
        self.assertEqual(calls[0].arguments, {"city": "杭州"})

    def test_llm_base_url_accepts_provider_root_or_full_endpoint(self) -> None:
        self.assertEqual(
            normalize_chat_completions_url("https://api.deepseek.com"),
            "https://api.deepseek.com/chat/completions",
        )
        self.assertEqual(
            normalize_chat_completions_url("https://api.openai.com/v1/chat/completions"),
            "https://api.openai.com/v1/chat/completions",
        )


if __name__ == "__main__":
    unittest.main()
