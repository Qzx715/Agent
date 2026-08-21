from __future__ import annotations

import json
from typing import Protocol

from mini_agent.answerer import Answerer
from mini_agent.llm import LLMClientError, OpenAICompatibleChatClient
from mini_agent.models import Message, ReActDecision, ToolCall, ToolResult
from mini_agent.planner import Planner, RuleBasedPlanner
from mini_agent.tools import ToolRegistry


class ReActReasoner(Protocol):
    def next_step(
        self,
        *,
        task: str,
        tools: ToolRegistry,
        messages: list[Message],
        tool_results: list[ToolResult],
        step_index: int,
    ) -> ReActDecision:
        ...


class RuleBasedReActReasoner:
    """本地 ReAct 兜底：先按规则行动，拿到观察后用 answerer 结束。"""

    def __init__(
        self,
        *,
        planner: Planner | None = None,
        answerer: Answerer,
    ) -> None:
        self.planner = planner or RuleBasedPlanner()
        self.answerer = answerer

    def next_step(
        self,
        *,
        task: str,
        tools: ToolRegistry,
        messages: list[Message],
        tool_results: list[ToolResult],
        step_index: int,
    ) -> ReActDecision:
        if tool_results:
            answer = self.answerer.generate(
                task=task,
                messages=messages,
                tool_results=tool_results,
            )
            return ReActDecision(
                kind="final",
                thought="已经拿到工具观察结果，可以生成最终回答。",
                final_answer=answer.content,
                source=answer.source,
                error=answer.error,
            )

        tool_calls = self.planner.plan(task, tools)
        if tool_calls:
            return ReActDecision(
                kind="action",
                thought="需要先调用工具获取外部信息。",
                tool_call=tool_calls[0],
                source="rule",
            )

        return ReActDecision(
            kind="final",
            thought="当前没有合适工具可以继续行动。",
            final_answer=(
                "这个最小 ReAct 版本目前只会处理天气类任务。"
                "你可以试试：`帮我查上海天气`。"
                f"\n\n收到的任务是：{task}"
            ),
            source="rule",
        )


class LLMReActReasoner:
    def __init__(
        self,
        client: OpenAICompatibleChatClient,
        *,
        fallback: ReActReasoner,
    ) -> None:
        self.client = client
        self.fallback = fallback
        self.last_error: str | None = None

    def next_step(
        self,
        *,
        task: str,
        tools: ToolRegistry,
        messages: list[Message],
        tool_results: list[ToolResult],
        step_index: int,
    ) -> ReActDecision:
        if not self.client.is_configured:
            self.last_error = "LLM API key is not configured; used rule ReAct fallback."
            return self._fallback(task, tools, messages, tool_results, step_index)

        try:
            parsed = self.client.complete_json(
                self._messages(task, tools, messages, tool_results, step_index)
            )
            return self._parse_decision(parsed, tools)
        except (LLMClientError, ValueError, KeyError, TypeError) as exc:
            self.last_error = str(exc)
            return self._fallback(task, tools, messages, tool_results, step_index)

    def _fallback(
        self,
        task: str,
        tools: ToolRegistry,
        messages: list[Message],
        tool_results: list[ToolResult],
        step_index: int,
    ) -> ReActDecision:
        decision = self.fallback.next_step(
            task=task,
            tools=tools,
            messages=messages,
            tool_results=tool_results,
            step_index=step_index,
        )
        if decision.error is None:
            decision.error = self.last_error
        if decision.source == "rule":
            decision.source = "rule_fallback"
        return decision

    def _messages(
        self,
        task: str,
        tools: ToolRegistry,
        messages: list[Message],
        tool_results: list[ToolResult],
        step_index: int,
    ) -> list[dict[str, str]]:
        # thought 字段是公开的一句话步骤摘要，不要求模型输出隐藏推理链。
        context = {
            "task": task,
            "step_index": step_index,
            "available_tools": tools.as_llm_tools(),
            "observations": [
                {
                    "tool": result.name,
                    "content": result.content,
                    "data": result.data,
                }
                for result in tool_results
            ],
            "trace": [
                {
                    "role": message.role,
                    "content": message.content,
                    "metadata": message.metadata,
                }
                for message in messages
            ],
        }
        return [
            {
                "role": "system",
                "content": (
                    "你是一个 ReAct agent 控制器。每一步只能二选一："
                    "1) action：选择一个工具并给出参数；2) final：给出最终回答。"
                    "请根据 Observation 决定是否继续行动。"
                    "必须只输出 JSON，不要输出 Markdown。"
                    "thought 只能是一句话公开步骤摘要，不要输出隐藏推理链。"
                    "如果需要工具，格式为："
                    "{\"type\":\"action\",\"thought\":\"步骤摘要\","
                    "\"action\":{\"name\":\"工具名\",\"arguments\":{\"参数名\":\"参数值\"}}}。"
                    "如果可以结束，格式为："
                    "{\"type\":\"final\",\"thought\":\"步骤摘要\","
                    "\"final_answer\":\"最终回答\"}。"
                    "最终回答必须基于用户任务和已有 Observation，不能编造工具结果之外的事实。"
                ),
            },
            {
                "role": "user",
                "content": json.dumps(context, ensure_ascii=False, indent=2),
            },
        ]

    def _parse_decision(
        self,
        parsed: dict[str, object],
        tools: ToolRegistry,
    ) -> ReActDecision:
        decision_type = parsed.get("type")
        thought = parsed.get("thought") or ""
        if not isinstance(thought, str):
            thought = ""

        if decision_type == "final":
            final_answer = parsed.get("final_answer") or ""
            if not isinstance(final_answer, str) or not final_answer.strip():
                raise ValueError("final decision requires final_answer")
            return ReActDecision(
                kind="final",
                thought=thought.strip() or "基于已有观察生成最终回答。",
                final_answer=final_answer.strip(),
                source="llm_react",
            )

        if decision_type == "action":
            action = parsed.get("action")
            if not isinstance(action, dict):
                raise ValueError("action decision requires action object")

            name = action.get("name")
            arguments = action.get("arguments", {})
            if not isinstance(name, str) or name not in tools.names():
                raise ValueError(f"unknown ReAct action tool: {name}")
            if not isinstance(arguments, dict):
                arguments = {}

            return ReActDecision(
                kind="action",
                thought=thought.strip() or "需要调用工具获取观察结果。",
                tool_call=ToolCall(
                    name=name,
                    arguments={
                        str(key): value
                        for key, value in arguments.items()
                        if isinstance(key, str)
                    },
                ),
                source="llm_react",
            )

        raise ValueError(f"unknown ReAct decision type: {decision_type}")
