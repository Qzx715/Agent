from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


MessageRole = Literal["system", "user", "assistant", "tool"]


@dataclass
class Message:
    role: MessageRole
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]


@dataclass
class ToolResult:
    name: str
    content: str
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class AnswerResult:
    content: str
    source: str
    error: str | None = None


@dataclass
class ReActStep:
    index: int
    thought: str
    action: str | None = None
    action_input: dict[str, Any] = field(default_factory=dict)
    observation: str | None = None
    final_answer: str | None = None
    source: str = "react"
    error: str | None = None


@dataclass
class ReActDecision:
    kind: Literal["action", "final"]
    thought: str
    source: str
    tool_call: ToolCall | None = None
    final_answer: str | None = None
    error: str | None = None


@dataclass
class MemoryTurn:
    index: int
    user_task: str
    assistant_answer: str
    tool_summaries: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class StructuredMemoryState:
    latest_city: str | None = None
    user_preferences: list[str] = field(default_factory=list)
    task_goal: str | None = None
    last_tool_names: list[str] = field(default_factory=list)
    last_tool_summary: str | None = None
    turn_count: int = 0


@dataclass
class LongTermMemoryRecord:
    index: int
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    vector: dict[str, float] = field(default_factory=dict)


@dataclass
class MemorySearchResult:
    index: int
    text: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class MemorySnapshot:
    short_term_turns: list[MemoryTurn] = field(default_factory=list)
    structured_state: StructuredMemoryState = field(default_factory=StructuredMemoryState)
    summary: str = ""
    retrieved_memories: list[MemorySearchResult] = field(default_factory=list)
    long_term_count: int = 0


@dataclass
class AgentResponse:
    task: str
    answer: str
    messages: list[Message]
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_results: list[ToolResult] = field(default_factory=list)
    react_steps: list[ReActStep] = field(default_factory=list)
    memory_turns: list[MemoryTurn] = field(default_factory=list)
    memory_snapshot: MemorySnapshot | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
