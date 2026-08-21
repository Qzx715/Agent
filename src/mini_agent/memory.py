from __future__ import annotations

from mini_agent.models import AgentResponse, MemoryTurn, Message


class SessionMemory:
    """最小短期会话记忆：只保存在当前 Agent 实例内，不落盘。"""

    def __init__(self, *, max_turns: int = 3) -> None:
        self.max_turns = max(1, max_turns)
        self._turns: list[MemoryTurn] = []
        self._next_index = 1

    def remember(self, user_task: str, response: AgentResponse) -> None:
        tool_summaries = [result.content for result in response.tool_results]
        turn = MemoryTurn(
            index=self._next_index,
            user_task=user_task,
            assistant_answer=response.answer,
            tool_summaries=tool_summaries,
            metadata={
                "tool_names": [call.name for call in response.tool_calls],
                "latest_city": self._latest_city_from_response(response),
                "react_step_count": len(response.react_steps),
            },
        )
        self._next_index += 1
        self._turns.append(turn)
        self._turns = self._turns[-self.max_turns :]

    def to_messages(self) -> list[Message]:
        messages: list[Message] = []
        for turn in self._turns:
            messages.append(
                Message(
                    role="user",
                    content=f"[历史第 {turn.index} 轮用户] {turn.user_task}",
                    metadata={"memory_turn": turn.index},
                )
            )
            messages.append(
                Message(
                    role="assistant",
                    content=f"[历史第 {turn.index} 轮助手] {turn.assistant_answer}",
                    metadata={
                        "memory_turn": turn.index,
                        "tool_summaries": turn.tool_summaries,
                    },
                )
            )
        return messages

    def contextualize_task(self, task: str) -> str:
        city = self.latest_city()
        if not city or city in task or not self._looks_contextual(task):
            return task
        return f"关于{city}，{task}"

    def latest_city(self) -> str | None:
        for turn in reversed(self._turns):
            city = turn.metadata.get("latest_city")
            if isinstance(city, str) and city:
                return city
        return None

    def snapshot(self) -> list[MemoryTurn]:
        return list(self._turns)

    def clear(self) -> None:
        self._turns.clear()
        self._next_index = 1

    def _latest_city_from_response(self, response: AgentResponse) -> str | None:
        for result in reversed(response.tool_results):
            city = result.data.get("city")
            if isinstance(city, str) and city:
                return city
        return None

    def _looks_contextual(self, task: str) -> bool:
        contextual_markers = (
            "那",
            "这个",
            "那里",
            "当地",
            "刚才",
            "继续",
            "适合",
            "骑车",
            "出门",
            "户外",
            "跑步",
            "通勤",
            "带伞",
            "天气",
            "温度",
            "下雨",
        )
        return any(marker in task for marker in contextual_markers)
