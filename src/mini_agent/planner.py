from __future__ import annotations

import json
import re
from typing import Protocol

from mini_agent.llm import LLMClientError, OpenAICompatibleChatClient
from mini_agent.models import ToolCall
from mini_agent.tools import ToolRegistry
from mini_agent.weather import WEATHER_DATABASE


class Planner(Protocol):
    def plan(self, task: str, tools: ToolRegistry) -> list[ToolCall]:
        ...


class RuleBasedPlanner:
    """本地规则规划器：用关键词和城市提取模拟 LLM 的工具选择。"""

    def plan(self, task: str, tools: ToolRegistry) -> list[ToolCall]:
        if "get_weather" not in tools.names():
            return []

        if not self._is_weather_task(task):
            return []

        city = self._extract_city(task)
        if not city:
            return []

        return [ToolCall(name="get_weather", arguments={"city": city})]

    def _is_weather_task(self, task: str) -> bool:
        weather_keywords = (
            "天气",
            "气温",
            "温度",
            "下雨",
            "出门带伞",
            "带伞",
            "骑车",
            "出门",
            "户外",
            "跑步",
            "通勤",
        )
        return any(keyword in task for keyword in weather_keywords)

    def _extract_city(self, task: str) -> str | None:
        for city in sorted(WEATHER_DATABASE, key=len, reverse=True):
            if city in task:
                return city

        match = re.search(r"([\u4e00-\u9fa5A-Za-z\s]{2,30}?)(?:的)?(?:天气|气温|温度)", task)
        if not match:
            return None

        city = match.group(1)
        city = self._clean_city_text(city)
        return city or None

    def _clean_city_text(self, text: str) -> str:
        noise_words = (
            "帮我",
            "请",
            "查询",
            "查一下",
            "查",
            "看看",
            "看一下",
            "告诉我",
            "今天",
            "明天",
            "现在",
            "目前",
            "一下",
            "的",
        )
        city = text.strip()
        for word in noise_words:
            city = city.replace(word, "")
        return city.strip()


class LLMPlanner:
    def __init__(
        self,
        client: OpenAICompatibleChatClient,
        *,
        fallback: Planner | None = None,
    ) -> None:
        self.client = client
        self.fallback = fallback or RuleBasedPlanner()
        self.last_error: str | None = None

    def plan(self, task: str, tools: ToolRegistry) -> list[ToolCall]:
        if not self.client.is_configured:
            self.last_error = "LLM API key is not configured; used rule fallback."
            return self.fallback.plan(task, tools)

        try:
            parsed = self.client.complete_json(self._messages(task, tools))
            return self._parse_tool_calls(parsed, tools)
        except (LLMClientError, ValueError, KeyError, TypeError) as exc:
            self.last_error = str(exc)
            return self.fallback.plan(task, tools)

    def _messages(self, task: str, tools: ToolRegistry) -> list[dict[str, str]]:
        return [
            {
                "role": "system",
                "content": (
                    "你是一个 agent 工具规划器。你只负责判断用户任务是否需要调用工具，"
                    "不要回答用户问题。你必须只输出 JSON。"
                    "JSON 格式：{\"tool_calls\":[{\"name\":\"工具名\","
                    "\"arguments\":{\"参数名\":\"参数值\"}}]}。"
                    "如果不需要工具，输出：{\"tool_calls\":[]}。"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"用户任务：{task}\n\n"
                    "可用工具 JSON Schema：\n"
                    f"{json.dumps(tools.as_llm_tools(), ensure_ascii=False, indent=2)}"
                ),
            },
        ]

    def _parse_tool_calls(
        self,
        parsed: dict[str, object],
        tools: ToolRegistry,
    ) -> list[ToolCall]:
        raw_calls = parsed.get("tool_calls", [])
        if raw_calls is None:
            return []
        if not isinstance(raw_calls, list):
            raise ValueError("tool_calls must be a list")

        allowed_tools = set(tools.names())
        calls: list[ToolCall] = []
        for raw_call in raw_calls:
            if not isinstance(raw_call, dict):
                continue

            name = raw_call.get("name")
            arguments = raw_call.get("arguments", {})
            if not isinstance(name, str) or name not in allowed_tools:
                continue
            if not isinstance(arguments, dict):
                arguments = {}

            cleaned_arguments = {
                str(key): value
                for key, value in arguments.items()
                if isinstance(key, str)
            }
            calls.append(ToolCall(name=name, arguments=cleaned_arguments))
        return calls
