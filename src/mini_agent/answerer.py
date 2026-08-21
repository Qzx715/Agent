from __future__ import annotations

import json
from typing import Protocol

from mini_agent.llm import LLMClientError, OpenAICompatibleChatClient
from mini_agent.models import AnswerResult, Message, ToolResult


class Answerer(Protocol):
    def generate(
        self,
        *,
        task: str,
        messages: list[Message],
        tool_results: list[ToolResult],
    ) -> AnswerResult:
        ...


class TemplateAnswerer:
    """不依赖 LLM 的模板回答器，用作稳定兜底。"""

    def generate(
        self,
        *,
        task: str,
        messages: list[Message],
        tool_results: list[ToolResult],
    ) -> AnswerResult:
        if not tool_results:
            return AnswerResult(
                content="我没有拿到工具结果，暂时无法完成这个任务。",
                source="template",
            )

        if len(tool_results) == 1:
            return AnswerResult(
                content=f"我查到了：{tool_results[0].content}",
                source="template",
            )

        joined = "\n".join(f"- {result.content}" for result in tool_results)
        return AnswerResult(content=f"我查到了这些结果：\n{joined}", source="template")


class LLMAnswerer:
    def __init__(
        self,
        client: OpenAICompatibleChatClient,
        *,
        fallback: Answerer | None = None,
    ) -> None:
        self.client = client
        self.fallback = fallback or TemplateAnswerer()
        self.last_error: str | None = None

    def generate(
        self,
        *,
        task: str,
        messages: list[Message],
        tool_results: list[ToolResult],
    ) -> AnswerResult:
        if not self.client.is_configured:
            self.last_error = "LLM API key is not configured; used template fallback."
            return self._fallback(task, messages, tool_results, self.last_error)

        try:
            content = self.client.complete_text(self._messages(task, tool_results))
        except (LLMClientError, ValueError, KeyError, TypeError) as exc:
            self.last_error = str(exc)
            return self._fallback(task, messages, tool_results, self.last_error)

        content = content.strip()
        if not content:
            self.last_error = "LLM returned an empty answer; used template fallback."
            return self._fallback(task, messages, tool_results, self.last_error)

        return AnswerResult(content=content, source="llm")

    def _fallback(
        self,
        task: str,
        messages: list[Message],
        tool_results: list[ToolResult],
        error: str,
    ) -> AnswerResult:
        result = self.fallback.generate(
            task=task,
            messages=messages,
            tool_results=tool_results,
        )
        return AnswerResult(
            content=result.content,
            source="template_fallback",
            error=error,
        )

    def _messages(self, task: str, tool_results: list[ToolResult]) -> list[dict[str, str]]:
        # 回答阶段只允许基于用户任务和工具结果总结，避免模型编造未查询到的信息。
        tool_payload = [
            {
                "name": result.name,
                "content": result.content,
                "data": result.data,
            }
            for result in tool_results
        ]
        return [
            {
                "role": "system",
                "content": (
                    "你是一个 agent 最终回答生成器。请基于工具结果回答用户，"
                    "不要编造工具结果之外的事实。回答要自然、简洁、中文表达。"
                    "如果工具结果里包含出行建议，请结合用户问题给出明确建议。"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"用户任务：{task}\n\n"
                    "工具结果 JSON：\n"
                    f"{json.dumps(tool_payload, ensure_ascii=False, indent=2)}"
                ),
            },
        ]
