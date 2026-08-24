from __future__ import annotations

import json
import math

from mini_agent.models import (
    AgentResponse,
    LongTermMemoryRecord,
    MemorySearchResult,
    MemorySnapshot,
    MemoryTurn,
    Message,
    StructuredMemoryState,
)


class SessionMemory:
    """分层会话记忆：保存在当前 Agent 实例内，先不引入外部数据库。"""

    def __init__(
        self,
        *,
        max_turns: int = 3,
        retrieval_limit: int = 3,
        summary_max_chars: int = 1200,
    ) -> None:
        self.max_turns = max(1, max_turns)
        self.retrieval_limit = max(1, retrieval_limit)
        self.summary_max_chars = max(200, summary_max_chars)
        self._short_term_turns: list[MemoryTurn] = []
        self._structured_state = StructuredMemoryState()
        self._summary = ""
        self._long_term_records: list[LongTermMemoryRecord] = []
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
        self._update_structured_state(turn, response)
        self._add_long_term_record(turn)
        self._short_term_turns.append(turn)

        while len(self._short_term_turns) > self.max_turns:
            old_turn = self._short_term_turns.pop(0)
            self._merge_into_summary(old_turn)

    def to_messages(self, current_task: str | None = None) -> list[Message]:
        messages: list[Message] = []
        memory_context = self._memory_context(current_task)
        if memory_context:
            messages.append(memory_context)

        for turn in self._short_term_turns:
            messages.append(
                Message(
                    role="user",
                    content=f"[历史第 {turn.index} 轮用户] {turn.user_task}",
                    metadata={
                        "memory_layer": "short_term",
                        "memory_turn": turn.index,
                    },
                )
            )
            messages.append(
                Message(
                    role="assistant",
                    content=f"[历史第 {turn.index} 轮助手] {turn.assistant_answer}",
                    metadata={
                        "memory_layer": "short_term",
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
        return self._structured_state.latest_city

    def snapshot(self, current_task: str | None = None) -> MemorySnapshot:
        retrieved = self.retrieve(current_task) if current_task else []
        return MemorySnapshot(
            short_term_turns=list(self._short_term_turns),
            structured_state=self._copy_structured_state(),
            summary=self._summary,
            retrieved_memories=retrieved,
            long_term_count=len(self._long_term_records),
        )

    def retrieve(
        self,
        query: str | None,
        *,
        limit: int | None = None,
    ) -> list[MemorySearchResult]:
        if not query or not query.strip() or not self._long_term_records:
            return []

        query_vector = self._vectorize(query)
        if not query_vector:
            return []

        scored: list[MemorySearchResult] = []
        for record in self._long_term_records:
            score = self._cosine_similarity(query_vector, record.vector)
            if score <= 0:
                continue
            scored.append(
                MemorySearchResult(
                    index=record.index,
                    text=record.text,
                    score=round(score, 4),
                    metadata=dict(record.metadata),
                )
            )

        scored.sort(key=lambda item: (item.score, item.index), reverse=True)
        return scored[: max(1, limit or self.retrieval_limit)]

    def clear(self) -> None:
        self._short_term_turns.clear()
        self._structured_state = StructuredMemoryState()
        self._summary = ""
        self._long_term_records.clear()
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

    def _memory_context(self, current_task: str | None) -> Message | None:
        state = self._structured_state_to_dict()
        retrieved = self.retrieve(current_task)
        has_memory = any(
            (
                state["latest_city"],
                state["user_preferences"],
                state["task_goal"],
                self._summary,
                retrieved,
            )
        )
        if not has_memory:
            return None

        payload = {
            "structured_memory": state,
            "summary_memory": self._summary,
            "retrieved_long_term_memory": [
                self._search_result_to_dict(result) for result in retrieved
            ],
        }
        return Message(
            role="system",
            content=(
                "分层记忆上下文 JSON：\n"
                f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
            ),
            metadata={
                "memory_layer": "layered_context",
                "structured_state": state,
                "summary": self._summary,
                "retrieved_memories": payload["retrieved_long_term_memory"],
            },
        )

    def _update_structured_state(
        self,
        turn: MemoryTurn,
        response: AgentResponse,
    ) -> None:
        # 结构化记忆只保存关键变量，避免完全依赖历史自然语言传递状态。
        city = self._latest_city_from_response(response)
        if city:
            self._structured_state.latest_city = city

        preferences = self._extract_preferences(turn.user_task)
        for preference in preferences:
            if preference not in self._structured_state.user_preferences:
                self._structured_state.user_preferences.append(preference)

        task_goal = self._infer_task_goal(turn, city)
        if task_goal:
            self._structured_state.task_goal = task_goal

        self._structured_state.last_tool_names = [
            name
            for name in turn.metadata.get("tool_names", [])
            if isinstance(name, str)
        ]
        self._structured_state.last_tool_summary = (
            "；".join(turn.tool_summaries) if turn.tool_summaries else None
        )
        self._structured_state.turn_count = turn.index

    def _extract_preferences(self, task: str) -> list[str]:
        preference_rules = {
            "简洁回答": ("简洁", "简单说", "短一点", "不用太长"),
            "详细解释": ("详细", "展开说", "解释一下", "全流程"),
            "中文表达": ("中文", "用中文"),
            "初学者友好": ("小白", "初学者", "零基础", "入门"),
            "需要出行建议": ("骑车", "出门", "带伞", "通勤", "跑步", "户外"),
        }
        return [
            label
            for label, markers in preference_rules.items()
            if any(marker in task for marker in markers)
        ]

    def _infer_task_goal(self, turn: MemoryTurn, city: str | None) -> str | None:
        task = turn.user_task
        if city:
            if any(marker in task for marker in ("骑车", "出门", "带伞", "通勤", "跑步")):
                return f"判断{city}天气是否适合出行"
            return f"查询{city}天气"

        if "agent" in task.lower() or "Agent" in task:
            return "学习或开发 Agent 项目"
        if task.strip():
            return task.strip()[:40]
        return None

    def _add_long_term_record(self, turn: MemoryTurn) -> None:
        text = self._long_term_text(turn)
        self._long_term_records.append(
            LongTermMemoryRecord(
                index=turn.index,
                text=text,
                metadata={
                    "latest_city": turn.metadata.get("latest_city"),
                    "tool_names": turn.metadata.get("tool_names", []),
                },
                vector=self._vectorize(text),
            )
        )

    def _long_term_text(self, turn: MemoryTurn) -> str:
        parts = [
            f"用户：{turn.user_task}",
            f"助手：{turn.assistant_answer}",
        ]
        if turn.tool_summaries:
            parts.append(f"工具摘要：{'；'.join(turn.tool_summaries)}")
        return "\n".join(parts)

    def _merge_into_summary(self, turn: MemoryTurn) -> None:
        # 摘要记忆接收被短时窗口挤出的旧轮次，控制后续 LLM 上下文长度。
        summary_line = self._summarize_turn(turn)
        self._summary = "\n".join(part for part in (self._summary, summary_line) if part)
        if len(self._summary) > self.summary_max_chars:
            self._summary = self._summary[-self.summary_max_chars :].lstrip()

    def _summarize_turn(self, turn: MemoryTurn) -> str:
        user = self._compact_text(turn.user_task, 60)
        assistant = self._compact_text(turn.assistant_answer, 80)
        tool_text = "；".join(turn.tool_summaries)
        if tool_text:
            tool_text = f"；工具：{self._compact_text(tool_text, 80)}"
        return f"第 {turn.index} 轮：用户={user}；助手={assistant}{tool_text}"

    def _compact_text(self, text: str, max_chars: int) -> str:
        compacted = " ".join(text.split())
        if len(compacted) <= max_chars:
            return compacted
        return f"{compacted[: max_chars - 3]}..."

    def _vectorize(self, text: str) -> dict[str, float]:
        chars = [char.lower() for char in text if not char.isspace()]
        tokens = chars[:]
        tokens.extend("".join(chars[index : index + 2]) for index in range(len(chars) - 1))

        vector: dict[str, float] = {}
        for token in tokens:
            vector[token] = vector.get(token, 0.0) + 1.0
        return vector

    def _cosine_similarity(
        self,
        left: dict[str, float],
        right: dict[str, float],
    ) -> float:
        if not left or not right:
            return 0.0

        shared = set(left) & set(right)
        dot_product = sum(left[token] * right[token] for token in shared)
        left_norm = math.sqrt(sum(value * value for value in left.values()))
        right_norm = math.sqrt(sum(value * value for value in right.values()))
        if left_norm == 0 or right_norm == 0:
            return 0.0
        return dot_product / (left_norm * right_norm)

    def _copy_structured_state(self) -> StructuredMemoryState:
        return StructuredMemoryState(
            latest_city=self._structured_state.latest_city,
            user_preferences=list(self._structured_state.user_preferences),
            task_goal=self._structured_state.task_goal,
            last_tool_names=list(self._structured_state.last_tool_names),
            last_tool_summary=self._structured_state.last_tool_summary,
            turn_count=self._structured_state.turn_count,
        )

    def _structured_state_to_dict(self) -> dict[str, object]:
        return {
            "latest_city": self._structured_state.latest_city,
            "user_preferences": list(self._structured_state.user_preferences),
            "task_goal": self._structured_state.task_goal,
            "last_tool_names": list(self._structured_state.last_tool_names),
            "last_tool_summary": self._structured_state.last_tool_summary,
            "turn_count": self._structured_state.turn_count,
        }

    def _search_result_to_dict(self, result: MemorySearchResult) -> dict[str, object]:
        return {
            "index": result.index,
            "text": result.text,
            "score": result.score,
            "metadata": dict(result.metadata),
        }
