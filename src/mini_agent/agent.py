from __future__ import annotations

from mini_agent.answerer import Answerer, LLMAnswerer, TemplateAnswerer
from mini_agent.config import Settings, load_settings
from mini_agent.llm import OpenAICompatibleChatClient
from mini_agent.memory import SessionMemory
from mini_agent.models import (
    AgentResponse,
    AnswerResult,
    Message,
    ReActStep,
    ToolCall,
    ToolResult,
)
from mini_agent.planner import LLMPlanner, Planner, RuleBasedPlanner
from mini_agent.react import LLMReActReasoner, ReActReasoner, RuleBasedReActReasoner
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
        react_reasoner: ReActReasoner | None = None,
        react_max_steps: int = 4,
        memory: SessionMemory | None = None,
    ) -> None:
        self.name = name
        self.tools = tools
        self.planner = planner
        self.answerer = answerer
        self.system_prompt = system_prompt
        self.react_reasoner = react_reasoner
        self.react_max_steps = react_max_steps
        self.memory = memory

    def run(self, task: str) -> AgentResponse:
        if self.react_reasoner is not None:
            response = self._run_react(task)
        else:
            response = self._run_plan_once(task)

        self._remember(task, response)
        return response

    def _run_plan_once(self, task: str) -> AgentResponse:
        reasoning_task = self._contextualize_task(task)
        # messages 是 agent 的运行轨迹，既用于调试，也方便后续接入真实 LLM 多轮对话。
        messages = [
            Message(role="system", content=self.system_prompt),
            *self._memory_messages(reasoning_task),
            Message(role="user", content=task),
        ]

        # planner 只负责“决定是否调工具以及生成参数”，真正执行由工具注册表完成。
        tool_calls = self.planner.plan(reasoning_task, self.tools)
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
        answer_result = self._generate_final_answer(reasoning_task, messages, tool_results)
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

    def _run_react(self, task: str) -> AgentResponse:
        reasoning_task = self._contextualize_task(task)
        # ReAct 主循环：Thought -> Action -> Observation -> ... -> Final Answer。
        messages = [
            Message(role="system", content=self.system_prompt),
            *self._memory_messages(reasoning_task),
            Message(role="user", content=task),
        ]
        tool_calls: list[ToolCall] = []
        tool_results: list[ToolResult] = []
        react_steps: list[ReActStep] = []

        for step_index in range(1, self.react_max_steps + 1):
            decision = self.react_reasoner.next_step(
                task=reasoning_task,
                tools=self.tools,
                messages=messages,
                tool_results=tool_results,
                step_index=step_index,
            )

            if decision.kind == "final":
                answer = decision.final_answer or self._answer_without_tool(task)
                react_steps.append(
                    ReActStep(
                        index=step_index,
                        thought=decision.thought,
                        final_answer=answer,
                        source=decision.source,
                        error=decision.error,
                    )
                )
                messages.append(
                    Message(
                        role="assistant",
                        content=answer,
                        metadata={
                            "react_step": step_index,
                            "thought": decision.thought,
                            "answer_source": decision.source,
                            "answer_error": decision.error,
                        },
                    )
                )
                return AgentResponse(
                    task=task,
                    answer=answer,
                    messages=messages,
                    tool_calls=tool_calls,
                    tool_results=tool_results,
                    react_steps=react_steps,
                )

            if decision.tool_call is None:
                answer = self._answer_without_tool(task)
                react_steps.append(
                    ReActStep(
                        index=step_index,
                        thought=decision.thought or "ReAct action 缺少工具调用。",
                        final_answer=answer,
                        source="react_error",
                        error="action decision missing tool_call",
                    )
                )
                messages.append(Message(role="assistant", content=answer))
                return AgentResponse(
                    task=task,
                    answer=answer,
                    messages=messages,
                    tool_calls=tool_calls,
                    tool_results=tool_results,
                    react_steps=react_steps,
                )

            call = decision.tool_call
            tool_calls.append(call)
            messages.append(
                Message(
                    role="assistant",
                    content=f"Action: {call.name}",
                    metadata={
                        "react_step": step_index,
                        "thought": decision.thought,
                        "action": call.__dict__,
                        "action_source": decision.source,
                        "action_error": decision.error,
                    },
                )
            )
            result = self._execute_tools([call], messages)[0]
            tool_results.append(result)
            react_steps.append(
                ReActStep(
                    index=step_index,
                    thought=decision.thought,
                    action=call.name,
                    action_input=call.arguments,
                    observation=result.content,
                    source=decision.source,
                    error=decision.error,
                )
            )

        answer_result = self._generate_final_answer(reasoning_task, messages, tool_results)
        answer = answer_result.content
        react_steps.append(
            ReActStep(
                index=self.react_max_steps + 1,
                thought="达到最大 ReAct 步数，基于已有观察生成最终回答。",
                final_answer=answer,
                source=f"max_steps_{answer_result.source}",
                error=answer_result.error,
            )
        )
        messages.append(
            Message(
                role="assistant",
                content=answer,
                metadata={
                    "react_max_steps_hit": True,
                    "answer_source": f"max_steps_{answer_result.source}",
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
            react_steps=react_steps,
        )

    def _memory_messages(self, task: str) -> list[Message]:
        if self.memory is None:
            return []
        return self.memory.to_messages(task)

    def _contextualize_task(self, task: str) -> str:
        if self.memory is None:
            return task
        return self.memory.contextualize_task(task)

    def _remember(self, task: str, response: AgentResponse) -> None:
        if self.memory is None:
            return
        self.memory.remember(task, response)
        memory_snapshot = self.memory.snapshot(task)
        response.memory_turns = memory_snapshot.short_term_turns
        response.memory_snapshot = memory_snapshot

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
    react_reasoner = create_react_reasoner(settings, llm_client, planner, answerer)
    memory = create_memory(settings)

    return Agent(
        name="MiniAgent",
        tools=create_default_registry(
            weather_provider=settings.weather_provider,
            weather_timeout_seconds=settings.weather_timeout_seconds,
        ),
        planner=planner,
        answerer=answerer,
        react_reasoner=react_reasoner,
        react_max_steps=settings.react_max_steps,
        memory=memory,
        system_prompt=(
            "你是一个最小 ReAct agent。你的职责是理解用户任务，"
            "必要时按 Thought/Action/Observation 流程调用工具，"
            "并基于工具观察结果回复用户。"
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


def create_react_reasoner(
    settings: Settings,
    llm_client: OpenAICompatibleChatClient,
    planner: Planner,
    answerer: Answerer,
) -> ReActReasoner | None:
    if settings.agent_mode in {"plan", "single"}:
        return None

    fallback = RuleBasedReActReasoner(planner=planner, answerer=answerer)
    if settings.agent_mode == "rule_react":
        return fallback

    return LLMReActReasoner(llm_client, fallback=fallback)


def create_memory(settings: Settings) -> SessionMemory | None:
    if not settings.memory_enabled:
        return None
    return SessionMemory(
        max_turns=settings.memory_max_turns,
        retrieval_limit=settings.memory_retrieval_limit,
    )
