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
class AgentResponse:
    task: str
    answer: str
    messages: list[Message]
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_results: list[ToolResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
