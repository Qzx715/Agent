# agent-20260821-ReAct框架升级

## 1. 功能变化

### 新增

- 新增 `src/mini_agent/react.py`，实现 ReAct 控制层。
- 新增 `ReActReasoner` 协议，统一约定每一步如何生成下一步决策。
- 新增 `LLMReActReasoner`，由 LLM 根据用户任务、工具描述、历史 trace 和 Observation 判断下一步：
  - `action`：调用工具。
  - `final`：输出最终回答。
- 新增 `RuleBasedReActReasoner`，在没有 LLM API key 或 LLM 调用失败时兜底执行本地规则 ReAct。
- 新增 `ReActDecision` 和 `ReActStep` 数据结构。
- `AgentResponse` 新增 `react_steps` 字段，用于展示完整 ReAct 轨迹。
- 新增配置项：

```bash
AGENT_MODE=react
REACT_MAX_STEPS=4
```

### 优化

- `Agent.run()` 默认从“单步 planner -> 工具 -> answerer”升级为 ReAct 循环。
- 保留旧单步流程，可通过配置切换：

```bash
AGENT_MODE=plan
```

- trace 现在不仅包含 `messages`、`tool_calls`、`tool_results`，还包含 `react_steps`：

```json
{
  "index": 1,
  "thought": "需要先调用工具获取外部信息。",
  "action": "get_weather",
  "action_input": {
    "city": "上海"
  },
  "observation": "上海天气：多云，30°C..."
}
```

### 删减

- 没有删除旧 planner 和 answerer。
- 旧流程被降级为兼容模式和兜底路径，避免学习项目突然失去可读性。

## 2. 代码前后对比

### 2.1 Agent 主流程

修改前：

```python
def run(self, task: str) -> AgentResponse:
    messages = [
        Message(role="system", content=self.system_prompt),
        Message(role="user", content=task),
    ]

    tool_calls = self.planner.plan(task, self.tools)
    tool_results = self._execute_tools(tool_calls, messages)
    answer_result = self._generate_final_answer(task, messages, tool_results)
```

修改后：

```python
def run(self, task: str) -> AgentResponse:
    if self.react_reasoner is not None:
        return self._run_react(task)

    return self._run_plan_once(task)
```

变化说明：

- 修改前：一次性规划工具调用，执行后直接回答。
- 修改后：默认进入 ReAct 循环；旧流程仍保留为 `AGENT_MODE=plan`。

### 2.2 ReAct 循环

新增核心代码：

```python
for step_index in range(1, self.react_max_steps + 1):
    decision = self.react_reasoner.next_step(
        task=task,
        tools=self.tools,
        messages=messages,
        tool_results=tool_results,
        step_index=step_index,
    )

    if decision.kind == "final":
        return AgentResponse(...)

    result = self._execute_tools([decision.tool_call], messages)[0]
    tool_results.append(result)
```

变化说明：

- 每一步先做决策。
- 如果是 `action`，执行工具并得到 Observation。
- 如果是 `final`，结束循环。
- 如果达到最大步数，用已有 Observation 兜底生成最终回答。

### 2.3 响应数据结构

修改前：

```python
@dataclass
class AgentResponse:
    task: str
    answer: str
    messages: list[Message]
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_results: list[ToolResult] = field(default_factory=list)
```

修改后：

```python
@dataclass
class AgentResponse:
    task: str
    answer: str
    messages: list[Message]
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_results: list[ToolResult] = field(default_factory=list)
    react_steps: list[ReActStep] = field(default_factory=list)
```

变化说明：

- `react_steps` 是专门给学习和调试看的结构化轨迹。
- 它比普通 `messages` 更接近 ReAct 的 Thought / Action / Observation / Final Answer。

### 2.4 ReAct LLM 输出格式

新增 action 格式：

```json
{
  "type": "action",
  "thought": "需要查询上海天气。",
  "action": {
    "name": "get_weather",
    "arguments": {
      "city": "上海"
    }
  }
}
```

新增 final 格式：

```json
{
  "type": "final",
  "thought": "已经根据天气观察生成回答。",
  "final_answer": "上海现在适合出门，但建议带伞。"
}
```

变化说明：

- 原来的 `LLMPlanner` 只输出 `tool_calls`。
- 现在 `LLMReActReasoner` 每一步都能选择继续行动或结束回答。

## 3. 选型说明和方案对比

### 本次是否引入额外开发工具或数据库

没有引入新的开发工具、第三方库或数据库。

本次仍然只使用：

- Python 标准库
- 现有 OpenAI-compatible Chat Completions 调用
- 现有天气工具

### 为什么选择自实现 ReAct，而不是引入框架

当前项目面向 agent 开发初学者，目标是看懂底层机制。自实现 ReAct 有三个好处：

- 能直接看到 Thought / Action / Observation / Final Answer 是如何流转的。
- 不需要先学习 LangChain、LlamaIndex 等框架概念。
- 更容易调试 trace，定位每一步是 LLM 决策问题、工具问题还是最终回答问题。

### 与其他常用方案对比

| 方案 | 优点 | 缺点 | 本项目是否采用 |
| --- | --- | --- | --- |
| 自实现 ReAct 循环 | 结构透明，适合学习，依赖少 | 需要自己处理最大步数、错误兜底和 JSON 解析 | 采用 |
| LangChain AgentExecutor | 生态成熟，工具封装多 | 抽象较重，初学者不易看见底层循环 | 暂不采用 |
| LlamaIndex Agent | 适合知识库和检索型场景 | 对当前天气工具示例偏重 | 暂不采用 |
| 单步 tool calling | 简单稳定 | Observation 后不能继续决策，不是完整 ReAct | 保留为兼容模式 |
| 图编排框架，如 LangGraph | 状态控制强，适合复杂工作流 | 项目复杂度明显上升 | 暂不采用 |

## 4. 当前调用链

默认 ReAct 模式：

```text
用户任务
  -> LLMReActReasoner / RuleBasedReActReasoner
  -> Thought
  -> Action: ToolCall
  -> ToolRegistry 执行工具
  -> Observation: ToolResult
  -> LLMReActReasoner / RuleBasedReActReasoner
  -> Final Answer
  -> AgentResponse.react_steps
```

兼容单步模式：

```text
AGENT_MODE=plan
用户任务 -> Planner -> ToolCall -> ToolResult -> Answerer -> Final Answer
```

## 5. 验证结果

单元测试：

```text
Ran 9 tests
OK
```

本地 ReAct trace 验证：

```json
{
  "react_steps": [
    {
      "index": 1,
      "thought": "需要先调用工具获取外部信息。",
      "action": "get_weather",
      "observation": "上海天气：多云，30°C..."
    },
    {
      "index": 2,
      "thought": "已经拿到工具观察结果，可以生成最终回答。",
      "final_answer": "我查到了：上海天气：多云..."
    }
  ]
}
```

真实 LLM ReAct 验证：

```text
react_steps[0].source = llm_react
react_steps[0].action = get_weather
react_steps[1].source = llm_react
react_steps[1].final_answer = 根据天气 Observation 生成的骑车建议
```

说明 LLM 已经不只是生成最终回答，而是在 ReAct 循环中先决定 `Action`，再根据 `Observation` 决定 `Final Answer`。验证时真实天气接口因 SSL 问题回退到 mock 天气数据，但 ReAct 控制链路正常。
