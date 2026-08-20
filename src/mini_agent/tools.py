from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from mini_agent.models import ToolCall, ToolResult
from mini_agent.weather import WeatherService


ToolHandler = Callable[..., ToolResult]


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, str]
    handler: ToolHandler

    def run(self, **kwargs: object) -> ToolResult:
        return self.handler(**kwargs)

    def as_llm_schema(self) -> dict[str, object]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                "type": "object",
                "properties": {
                    name: {"type": "string", "description": description}
                    for name, description in self.parameters.items()
                },
                "required": list(self.parameters),
            },
        }


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError as exc:
            raise KeyError(f"Unknown tool: {name}") from exc

    def execute(self, call: ToolCall) -> ToolResult:
        tool = self.get(call.name)
        return tool.run(**call.arguments)

    def describe(self) -> str:
        if not self._tools:
            return "No tools registered."

        lines: list[str] = []
        for tool in self._tools.values():
            params = ", ".join(
                f"{name}: {description}"
                for name, description in tool.parameters.items()
            )
            lines.append(f"- {tool.name}: {tool.description} 参数: {params}")
        return "\n".join(lines)

    def names(self) -> list[str]:
        return list(self._tools)

    def as_llm_tools(self) -> list[dict[str, object]]:
        return [tool.as_llm_schema() for tool in self._tools.values()]


def create_weather_tool(weather_service: WeatherService | None = None) -> Tool:
    service = weather_service or WeatherService(provider="auto")
    return Tool(
        name="get_weather",
        description="查询指定城市的天气信息。",
        parameters={"city": "城市名称，例如北京、上海、深圳"},
        handler=service.query,
    )


def create_default_registry(
    *,
    weather_provider: str = "auto",
    weather_timeout_seconds: float = 10.0,
) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        create_weather_tool(
            WeatherService(
                provider=weather_provider,
                timeout_seconds=weather_timeout_seconds,
            )
        )
    )
    return registry
