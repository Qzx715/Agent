from __future__ import annotations

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mini_agent import (  # noqa: E402
    Agent,
    LLMAnswerer,
    LLMReActReasoner,
    Settings,
    TemplateAnswerer,
    create_default_agent,
)
from mini_agent.llm import (  # noqa: E402
    LLMClientError,
    OpenAICompatibleChatClient,
    normalize_chat_completions_url,
)
from mini_agent.planner import LLMPlanner, RuleBasedPlanner  # noqa: E402
from mini_agent.react import RuleBasedReActReasoner  # noqa: E402
from mini_agent.tools import create_default_registry  # noqa: E402


TEST_SETTINGS = Settings(
    agent_mode="rule_react",
    planner="rule",
    answerer="template",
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

    def test_llm_answerer_generates_final_answer(self) -> None:
        class FakeAnswerClient(OpenAICompatibleChatClient):
            @property
            def is_configured(self) -> bool:
                return True

            def complete_text(self, messages: list[dict[str, str]]) -> str:
                return "LLM整理后的回答：上海当前有降雨风险，建议带伞。"

        agent = Agent(
            name="TestAgent",
            tools=create_default_registry(weather_provider="mock"),
            planner=RuleBasedPlanner(),
            answerer=LLMAnswerer(
                FakeAnswerClient(
                    api_key="test-key",
                    base_url="https://example.test/v1/chat/completions",
                    model="test-model",
                )
            ),
            system_prompt="test",
        )

        response = agent.run("帮我查上海天气")

        self.assertEqual(response.answer, "LLM整理后的回答：上海当前有降雨风险，建议带伞。")
        self.assertEqual(response.messages[-1].metadata["answer_source"], "llm")

    def test_llm_answerer_falls_back_to_template_answer(self) -> None:
        class BrokenAnswerClient(OpenAICompatibleChatClient):
            @property
            def is_configured(self) -> bool:
                return True

            def complete_text(self, messages: list[dict[str, str]]) -> str:
                raise LLMClientError("test llm failure")

        agent = Agent(
            name="TestAgent",
            tools=create_default_registry(weather_provider="mock"),
            planner=RuleBasedPlanner(),
            answerer=LLMAnswerer(
                BrokenAnswerClient(
                    api_key="test-key",
                    base_url="https://example.test/v1/chat/completions",
                    model="test-model",
                )
            ),
            system_prompt="test",
        )

        response = agent.run("帮我查上海天气")

        self.assertIn("我查到了：上海天气", response.answer)
        self.assertEqual(response.messages[-1].metadata["answer_source"], "template_fallback")
        self.assertEqual(response.messages[-1].metadata["answer_error"], "test llm failure")

    def test_default_agent_records_react_steps(self) -> None:
        agent = create_default_agent(TEST_SETTINGS)

        response = agent.run("帮我查上海天气")

        self.assertEqual(len(response.react_steps), 2)
        self.assertEqual(response.react_steps[0].action, "get_weather")
        self.assertIn("上海天气", response.react_steps[0].observation or "")
        self.assertIn("上海天气", response.react_steps[1].final_answer or "")

    def test_llm_react_reasoner_runs_action_then_final(self) -> None:
        class FakeReActClient(OpenAICompatibleChatClient):
            def __init__(self) -> None:
                super().__init__(
                    api_key="test-key",
                    base_url="https://example.test/v1/chat/completions",
                    model="test-model",
                )
                self.calls = 0

            @property
            def is_configured(self) -> bool:
                return True

            def complete_json(self, messages: list[dict[str, str]]) -> dict[str, object]:
                self.calls += 1
                if self.calls == 1:
                    return {
                        "type": "action",
                        "thought": "需要查询上海天气。",
                        "action": {
                            "name": "get_weather",
                            "arguments": {"city": "上海"},
                        },
                    }
                return {
                    "type": "final",
                    "thought": "已经根据天气观察生成回答。",
                    "final_answer": "上海现在可以骑车，但注意补水。",
                }

        answerer = TemplateAnswerer()
        fallback = RuleBasedReActReasoner(
            planner=RuleBasedPlanner(),
            answerer=answerer,
        )
        client = FakeReActClient()
        agent = Agent(
            name="TestReActAgent",
            tools=create_default_registry(weather_provider="mock"),
            planner=RuleBasedPlanner(),
            answerer=answerer,
            react_reasoner=LLMReActReasoner(client, fallback=fallback),
            react_max_steps=4,
            system_prompt="test",
        )

        response = agent.run("上海现在适合骑车出门吗")

        self.assertEqual(response.answer, "上海现在可以骑车，但注意补水。")
        self.assertEqual(client.calls, 2)
        self.assertEqual(response.tool_calls[0].name, "get_weather")
        self.assertEqual(response.react_steps[0].source, "llm_react")
        self.assertEqual(response.react_steps[1].source, "llm_react")

    def test_short_term_memory_resolves_contextual_follow_up(self) -> None:
        agent = create_default_agent(TEST_SETTINGS)

        first = agent.run("帮我查上海天气")
        second = agent.run("那适合骑车吗")

        self.assertEqual(first.memory_turns[0].metadata["latest_city"], "上海")
        self.assertEqual(second.tool_calls[0].arguments, {"city": "上海"})
        self.assertEqual(len(second.memory_turns), 2)
        self.assertTrue(
            any(message.metadata.get("memory_turn") == 1 for message in second.messages)
        )
        self.assertIsNotNone(second.memory_snapshot)
        self.assertTrue(
            any(
                message.metadata.get("memory_layer") == "layered_context"
                for message in second.messages
            )
        )

    def test_short_term_memory_keeps_recent_turn_limit(self) -> None:
        settings = Settings(
            agent_mode="rule_react",
            planner="rule",
            answerer="template",
            weather_provider="mock",
            memory_max_turns=1,
        )
        agent = create_default_agent(settings)

        agent.run("帮我查上海天气")
        response = agent.run("帮我查北京天气")

        self.assertEqual(len(response.memory_turns), 1)
        self.assertEqual(response.memory_turns[0].index, 2)
        self.assertEqual(response.memory_turns[0].metadata["latest_city"], "北京")

    def test_layered_memory_keeps_structured_state_and_summary(self) -> None:
        settings = Settings(
            agent_mode="rule_react",
            planner="rule",
            answerer="template",
            weather_provider="mock",
            memory_max_turns=1,
        )
        agent = create_default_agent(settings)

        agent.run("帮我查上海天气")
        response = agent.run("帮我查北京天气")

        self.assertIsNotNone(response.memory_snapshot)
        snapshot = response.memory_snapshot
        assert snapshot is not None
        self.assertEqual(snapshot.structured_state.latest_city, "北京")
        self.assertEqual(snapshot.structured_state.task_goal, "查询北京天气")
        self.assertIn("上海", snapshot.summary)
        self.assertEqual(snapshot.long_term_count, 2)
        self.assertEqual(len(snapshot.short_term_turns), 1)

    def test_layered_memory_retrieves_long_term_records_by_similarity(self) -> None:
        settings = Settings(
            agent_mode="rule_react",
            planner="rule",
            answerer="template",
            weather_provider="mock",
            memory_max_turns=1,
        )
        agent = create_default_agent(settings)

        agent.run("帮我查上海天气")
        agent.run("帮我查北京天气")

        self.assertIsNotNone(agent.memory)
        memory = agent.memory
        assert memory is not None
        results = memory.retrieve("上海适合骑车吗")

        self.assertGreaterEqual(len(results), 1)
        self.assertEqual(results[0].metadata["latest_city"], "上海")
        self.assertGreater(results[0].score, 0)


if __name__ == "__main__":
    unittest.main()
