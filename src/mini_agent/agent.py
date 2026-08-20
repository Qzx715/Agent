from __future__ import annotations

from mini_agent.config import Settings, load_settings
from mini_agent.llm import OpenAICompatibleChatClient
from mini_agent.models import AgentResponse, Message, ToolCall, ToolResult
from mini_agent.planner import LLMPlanner, Planner, RuleBasedPlanner
from mini_agent.tools import ToolRegistry, create_default_registry


class Agent:
    def __init__(
        self,
        *,
        name: str,
        tools: ToolRegistry,
        planner: Planner,
        system_prompt: str,
    ) -> None:
        self.name = name
        self.tools = tools
        self.planner = planner
        self.system_prompt = system_prompt

    def run(self, task: str) -> AgentResponse:
        # messages 是 agent 的运行轨迹，既用于调试，也方便后续接入真实 LLM 多轮对话。
        messages = [
            Message(role="system", content=self.system_prompt),
            Message(role="user", content=task),
        ]

        # planner 只负责“决定是否调工具以及生成参数”，真正执行由工具注册表完成。
        tool_calls = self.planner.plan(task, self.tools)
        if not tool_calls:
            answer = self._answer_without_tool(task)
            messages.append(Message(role="assistant", content=answer))
            return AgentResponse(task=task, answer=answer, messages=messages)

        messages.append(
            Message(
                role="assistant",
                content="我需要调用工具来完成这个任务。",
                metadata={"tool_calls": [call.__dict__ for call in tool_calls]},
            )
        )

        tool_results = self._execute_tools(tool_calls, messages)
        answer = self._compose_final_answer(tool_results)
        messages.append(Message(role="assistant", content=answer))

        return AgentResponse(
            task=task,
            answer=answer,
            messages=messages,
            tool_calls=tool_calls,
            tool_results=tool_results,
        )

    def _execute_tools(
        self,
        tool_calls: list[ToolCall],
        messages: list[Message],
    ) -> list[ToolResult]:
        results: list[ToolResult] = []
        for call in tool_calls:
            try:
                # 统一通过 ToolRegistry 执行，避免 Agent 和具体工具实现强耦合。
                result = self.tools.execute(call)
            except Exception as exc:
                result = ToolResult(
                    name=call.name,
                    content=f"工具调用失败：{exc}",
                    data={"error": str(exc)},
                )
            results.append(result)
            messages.append(
                Message(
                    role="tool",
                    content=result.content,
                    metadata={"tool_name": result.name, "data": result.data},
                )
            )
        return results

    def _compose_final_answer(self, tool_results: list[ToolResult]) -> str:
        if not tool_results:
            return "我没有拿到工具结果，暂时无法完成这个任务。"

        if len(tool_results) == 1:
            return f"我查到了：{tool_results[0].content}"

        joined = "\n".join(f"- {result.content}" for result in tool_results)
        return f"我查到了这些结果：\n{joined}"

    def _answer_without_tool(self, task: str) -> str:
        return (
            "这个最小版本目前只会处理天气类任务。"
            "你可以试试：`帮我查上海天气`。"
            f"\n\n收到的任务是：{task}"
        )


def create_default_agent(settings: Settings | None = None) -> Agent:
    settings = settings or load_settings()
    planner = create_planner(settings)

    return Agent(
        name="MiniAgent",
        tools=create_default_registry(
            weather_provider=settings.weather_provider,
            weather_timeout_seconds=settings.weather_timeout_seconds,
        ),
        planner=planner,
        system_prompt=(
            "你是一个最小 agent。你的职责是理解用户任务，"
            "必要时调用工具，并基于工具结果回复用户。"
        ),
    )


def create_planner(settings: Settings) -> Planner:
    if settings.planner == "rule":
        return RuleBasedPlanner()

    llm_client = OpenAICompatibleChatClient(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        timeout_seconds=settings.llm_timeout_seconds,
    )
    return LLMPlanner(llm_client, fallback=RuleBasedPlanner())
