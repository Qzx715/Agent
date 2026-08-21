from __future__ import annotations

from mini_agent.answerer import Answerer, LLMAnswerer, TemplateAnswerer
from mini_agent.config import Settings, load_settings
from mini_agent.llm import OpenAICompatibleChatClient
from mini_agent.models import AgentResponse, AnswerResult, Message, ToolCall, ToolResult
from mini_agent.planner import LLMPlanner, Planner, RuleBasedPlanner
from mini_agent.tools import ToolRegistry, create_default_registry


class Agent:
    def __init__(
        self,
        *,
        name: str,
        tools: ToolRegistry,
        planner: Planner,
        answerer: Answerer,
        system_prompt: str,
    ) -> None:
        self.name = name
        self.tools = tools
        self.planner = planner
        self.answerer = answerer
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
        answer_result = self._generate_final_answer(task, messages, tool_results)
        answer = answer_result.content
        messages.append(
            Message(
                role="assistant",
                content=answer,
                metadata={
                    "answer_source": answer_result.source,
                    "answer_error": answer_result.error,
                },
            )
        )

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

    def _generate_final_answer(
        self,
        task: str,
        messages: list[Message],
        tool_results: list[ToolResult],
    ) -> AnswerResult:
        # 回答生成独立成一层：LLM 可负责自然表达，模板回答器保证无 key 时仍可运行。
        return self.answerer.generate(
            task=task,
            messages=messages,
            tool_results=tool_results,
        )

    def _answer_without_tool(self, task: str) -> str:
        return (
            "这个最小版本目前只会处理天气类任务。"
            "你可以试试：`帮我查上海天气`。"
            f"\n\n收到的任务是：{task}"
        )


def create_default_agent(settings: Settings | None = None) -> Agent:
    settings = settings or load_settings()
    llm_client = create_llm_client(settings)
    planner = create_planner(settings, llm_client)
    answerer = create_answerer(settings, llm_client)

    return Agent(
        name="MiniAgent",
        tools=create_default_registry(
            weather_provider=settings.weather_provider,
            weather_timeout_seconds=settings.weather_timeout_seconds,
        ),
        planner=planner,
        answerer=answerer,
        system_prompt=(
            "你是一个最小 agent。你的职责是理解用户任务，"
            "必要时调用工具，并基于工具结果回复用户。"
        ),
    )


def create_llm_client(settings: Settings) -> OpenAICompatibleChatClient:
    return OpenAICompatibleChatClient(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        timeout_seconds=settings.llm_timeout_seconds,
    )


def create_planner(
    settings: Settings,
    llm_client: OpenAICompatibleChatClient,
) -> Planner:
    if settings.planner == "rule":
        return RuleBasedPlanner()

    return LLMPlanner(llm_client, fallback=RuleBasedPlanner())


def create_answerer(
    settings: Settings,
    llm_client: OpenAICompatibleChatClient,
) -> Answerer:
    if settings.answerer == "template":
        return TemplateAnswerer()

    return LLMAnswerer(llm_client, fallback=TemplateAnswerer())
