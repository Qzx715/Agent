# 最小 Agent 框架全流程说明

这份文档面向 agent 开发初学者，目标是帮你从代码层面理解：一个 agent 是如何接收任务、决定调用工具、执行工具，并把结果返回给用户的。

本项目不是一个“生产级 agent 平台”，而是一个刻意压缩后的学习版本。它只保留最关键的骨架，让你先看懂 agent 的运行链路。

## 1. 什么是 Agent

在工程里，agent 通常可以理解为一个“带工具使用能力的任务执行器”。它不只是回答文本，还能根据任务决定是否调用外部能力，例如：

- 查天气
- 搜索网页
- 查询数据库
- 调用公司内部 API
- 操作文件
- 发起订单或工单

一个最小 ReAct agent 至少需要五个部分：

1. 任务输入：用户告诉 agent 要做什么。
2. ReAct 控制器：判断下一步是继续调用工具，还是输出最终回答。
3. 规划/兜底器：LLM 不可用时，用规则判断需要哪个工具和参数。
4. 工具系统：把可用工具注册起来，并按名称调用。
5. 短期记忆：保存最近几轮任务和回答，支持上下文追问。
6. 结果生成：把工具返回的数据交给 LLM 或模板回答器，整理成用户能看懂的回答。

本项目中，这四个部分分别对应：

```text
用户任务      -> main.py
规划器        -> src/mini_agent/planner.py
ReAct 控制器  -> src/mini_agent/react.py
工具系统      -> src/mini_agent/tools.py
短期记忆      -> src/mini_agent/memory.py
结果生成      -> src/mini_agent/answerer.py
```

## 2. 一次完整调用发生了什么

运行命令：

```bash
.venv/bin/python main.py "帮我查上海天气" --trace
```

完整流程如下：

1. `main.py` 读取命令行里的用户任务。
2. `create_default_agent()` 创建一个默认 agent。
3. `agent.run(task)` 开始执行任务。
4. ReAct reasoner 判断下一步应该是 `Action`。
5. ReAct reasoner 生成一个工具调用：

```python
ToolCall(name="get_weather", arguments={"city": "上海"})
```

6. agent 通过 `ToolRegistry.execute()` 找到名为 `get_weather` 的工具。
7. 天气工具执行 `WeatherService.query(city="上海")`。
8. 工具返回 `ToolResult`，这个结果成为 ReAct 的 `Observation`。
9. ReAct reasoner 根据 Observation 决定输出 `Final Answer`。
10. agent 返回最终回答和完整 trace。

你可以把它理解成这条链路：

```text
User Task
  -> Thought
  -> Action / ToolCall
  -> Observation / ToolResult
  -> Thought
  -> Final Answer
```

## 3. 数据结构：为什么要有 Message、ToolCall、ToolResult

文件：`src/mini_agent/models.py`

这个文件定义了 agent 内部流转的数据结构。

### Message

`Message` 用来记录对话过程：

```python
Message(role="user", content="帮我查上海天气")
```

常见角色包括：

- `system`：系统提示，定义 agent 的行为边界。
- `user`：用户输入。
- `assistant`：agent 的中间思考或最终回答。
- `tool`：工具返回的结果。

真实 LLM agent 里也会维护类似消息列表，然后把消息传给模型。

### ToolCall

`ToolCall` 表示“agent 想调用哪个工具，以及传什么参数”：

```python
ToolCall(name="get_weather", arguments={"city": "上海"})
```

这是 agent 工程里非常核心的协议。无论背后是 OpenAI tool calling、LangChain、AutoGen，还是你自己写框架，本质上都需要把“调用意图”表达成结构化数据。

### ToolResult

`ToolResult` 表示工具执行后的结果：

```python
ToolResult(
    name="get_weather",
    content="上海天气：多云，30°C...",
    data={"city": "上海", "condition": "多云"}
)
```

其中：

- `content` 适合直接给用户看。
- `data` 适合后续程序继续处理。

## 4. 工具系统：如何注册和调用工具

文件：`src/mini_agent/tools.py`

工具系统包含两个核心类：

```python
Tool
ToolRegistry
```

### Tool

`Tool` 是一个工具的包装对象：

```python
Tool(
    name="get_weather",
    description="查询指定城市的天气信息。",
    parameters={"city": "城市名称，例如北京、上海、深圳"},
    handler=query_weather,
)
```

重点是 `handler`。它是真正执行业务逻辑的函数。

在本项目中，天气工具的 handler 来自 `WeatherService.query`：

```python
WeatherService.query(city: str) -> ToolResult
```

### ToolRegistry

`ToolRegistry` 是工具注册表。它负责：

- 保存所有工具
- 根据工具名找到工具
- 执行工具调用

核心调用是：

```python
registry.execute(ToolCall(name="get_weather", arguments={"city": "上海"}))
```

内部等价于：

```python
tool = registry.get("get_weather")
result = tool.run(city="上海")
```

为什么要有注册表？因为一个真实 agent 往往有很多工具。你不希望在 `Agent.run()` 里写大量 `if tool_name == ...`。注册表让工具扩展更干净。

## 5. 天气工具：真实 API 与本地兜底

升级后的天气工具默认会先调用真实 Open-Meteo API：

```text
城市名 -> 地理编码 API -> 经纬度 -> 天气预报 API -> 实时天气结果
```

如果网络不可用、接口失败或城市无法解析，项目会回退到本地模拟数据。这样做有两个好处：

- 学习和测试时不被网络状态卡住。
- 配置好网络后可以看到真实天气工具调用。

真实天气相关代码在：

```text
src/mini_agent/weather.py
```

工具注册代码在：

```text
src/mini_agent/tools.py
```

这就是工具抽象的价值：agent 不关心天气数据从哪里来，它只关心工具输入和工具输出是否符合协议。

## 6. ReAct：agent 如何边思考边行动

文件：`src/mini_agent/react.py`

ReAct 是 `Reasoning + Acting`。在本项目里，它不是只规划一次工具，而是循环执行：

```text
Thought -> Action -> Observation -> Thought -> Final Answer
```

当前实现中，LLM 需要每一步返回结构化 JSON。需要工具时：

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

拿到 Observation 后可以结束：

```json
{
  "type": "final",
  "thought": "已经根据天气观察生成回答。",
  "final_answer": "上海现在适合出门，但建议带伞。"
}
```

如果没有配置 LLM，或者 LLM 调用失败，项目会使用 `RuleBasedReActReasoner`：

1. 第一步使用 `RuleBasedPlanner` 判断是否调用天气工具。
2. 工具执行后拿到 Observation。
3. 使用 `TemplateAnswerer` 或 `LLMAnswerer` 生成最终回答。

## 7. 规划器：本地兜底如何决定调用工具

文件：`src/mini_agent/planner.py`

生产环境里，这一步通常交给大模型完成。大模型会根据工具描述判断：

- 用户想做什么？
- 哪个工具能完成？
- 工具参数是什么？

升级后的项目提供两个 planner：

```text
LLMPlanner       # 调真实 LLM，让模型根据工具描述生成 JSON 工具调用
RuleBasedPlanner # 本地规则兜底，没有 key 或网络失败时仍能跑通
```

`RuleBasedPlanner` 的结构如下：

```python
class RuleBasedPlanner:
    def plan(self, task: str, tools: ToolRegistry) -> list[ToolCall]:
        ...
```

它做三件事：

1. 检查是否注册了 `get_weather` 工具。
2. 判断任务是否包含天气相关关键词。
3. 从任务文本里提取城市名，并生成 `ToolCall`。

例如：

```text
帮我查上海天气
```

会被规划成：

```python
[
    ToolCall(name="get_weather", arguments={"city": "上海"})
]
```

如果输入：

```text
帮我写一封求职邮件
```

planner 不会生成工具调用，因为当前最小版本只支持天气工具。

`LLMPlanner` 会把用户任务和工具描述发给模型，要求模型返回结构化 JSON：

```json
{
  "tool_calls": [
    {
      "name": "get_weather",
      "arguments": {
        "city": "上海"
      }
    }
  ]
}
```

这个 JSON 会被解析成 `ToolCall`，然后交给 agent 执行。

## 8. Agent 主流程

文件：`src/mini_agent/agent.py`

核心方法是：

```python
Agent.run(task: str) -> AgentResponse
```

它的执行顺序是：

1. 记录系统消息和用户消息。
2. 如果启用了 ReAct，进入 `_run_react()` 循环。
3. 每一步调用 ReAct reasoner 生成 `action` 或 `final`。
4. 如果是 `action`，通过工具注册表执行工具，并把结果作为 Observation。
5. 如果是 `final`，写入最终回答并返回。
6. 如果达到最大步数，基于已有 Observation 兜底生成最终回答。

关键代码结构如下：

```python
decision = self.react_reasoner.next_step(...)

if decision.kind == "action":
    result = self._execute_tools([decision.tool_call], messages)

if decision.kind == "final":
    return AgentResponse(...)
```

这就是 agent loop 的最小形态。

很多更复杂的 agent 会把这个 loop 扩展成多轮：

```text
思考 -> 调工具 -> 观察结果 -> 再思考 -> 再调工具 -> 最终回答
```

本项目只做一轮工具调用，方便初学者建立第一层理解。

## 9. 命令行入口

文件：`main.py`

命令行入口负责把用户输入传给 agent：

```bash
.venv/bin/python main.py "帮我查上海天气"
```

如果加上 `--trace`：

```bash
.venv/bin/python main.py "帮我查上海天气" --trace
```

如果要体验短期会话记忆，使用 `--chat`：

```bash
.venv/bin/python main.py --chat --trace
```

示例：

```text
你：帮我查上海天气
助手：我查到了：上海天气...

你：那适合骑车吗？
助手：会结合上一轮记住的上海继续处理。
```

你会看到完整的内部数据，包括：

- 用户任务
- 最终回答
- messages
- tool_calls
- tool_results
- react_steps
- memory_turns

这对学习 agent 非常有帮助，因为 agent 开发的一个核心习惯就是观察 trace。

## 10. 短期会话记忆是如何工作的

文件：`src/mini_agent/memory.py`

当前实现是 `SessionMemory`，它只保存在当前 `Agent` 实例里：

```text
Agent 实例创建
  -> 第 1 轮 run() 后写入 MemoryTurn
  -> 第 2 轮 run() 前读取历史 memory messages
  -> ReAct reasoner 基于当前任务 + 历史记忆做决策
```

每一轮记忆会保存：

- 用户任务
- 助手回答
- 工具结果摘要
- 最近城市等 metadata

这让本地规则兜底也能处理一类简单追问：

```text
第 1 轮：帮我查上海天气
第 2 轮：那适合骑车吗？
```

第 2 轮会被补充上下文为“关于上海，那适合骑车吗？”，再交给 ReAct 处理。

这不是长期记忆：

- 不落盘
- 不跨进程
- 不接数据库
- 不做向量检索

它的目标是先让你理解多轮记忆的最小工程形态。

## 11. 如何新增一个工具

假设你想新增一个“计算器工具”。

第一步，写 handler：

```python
def calculate(expression: str) -> ToolResult:
    result = eval(expression)
    return ToolResult(
        name="calculator",
        content=f"计算结果：{result}",
        data={"expression": expression, "result": result},
    )
```

真实项目里不要直接使用 `eval` 执行用户输入，这里只是说明工具接入方式。

第二步，创建 Tool：

```python
def create_calculator_tool() -> Tool:
    return Tool(
        name="calculator",
        description="执行简单数学计算。",
        parameters={"expression": "数学表达式，例如 1 + 2"},
        handler=calculate,
    )
```

第三步，注册工具：

```python
registry.register(create_calculator_tool())
```

第四步，让 planner 能识别什么时候调用它。

在真实 LLM agent 中，第四步通常由大模型根据工具描述自动完成。

## 12. 真实 LLM 是如何接入的

真实 LLM 接入代码在：

```text
src/mini_agent/llm.py
src/mini_agent/planner.py
```

配置在 `.env` 中：

```bash
AGENT_PLANNER=auto
LLM_API_KEY=你的真实 API Key
LLM_MODEL=gpt-5
```

当前 ReAct 控制器做四件事：

1. 把用户任务、工具描述、历史 trace 和 Observation 发送给模型。
2. 要求模型返回结构化 JSON，类型是 `action` 或 `final`。
3. 如果是 `action`，解析成 `ToolCall` 并交给 agent 执行。
4. 如果是 `final`，直接作为最终回答返回。

伪代码：

```python
decision = self.react_reasoner.next_step(...)
```

关键点是：只要 `next_step()` 返回结构化 `ReActDecision`，`Agent` 就能统一处理下一步行动或最终回答。

这说明好的框架设计会把“决策”“执行”“观察”“回答”分开。

## 13. 为什么要写测试

文件：`tests/test_agent.py`

测试覆盖了多个核心场景：

1. 天气任务会调用天气工具。
2. 未收录城市也能返回演示结果。
3. 非天气任务不会乱调用工具。
4. LLM 返回 JSON 时可以被解析成 `ToolCall`。
5. 默认 agent 会记录 `react_steps`。
6. LLM ReAct 可以先执行 action，再输出 final。
7. 短期记忆能解析“那适合骑车吗？”这类上下文追问。
8. 短期记忆会按最大轮数裁剪。

运行：

```bash
.venv/bin/python -m unittest discover -s tests
```

agent 开发很容易出现“模型看似聪明，但调用错工具”的问题。测试可以帮你固定关键行为。

## 14. 面试视角：你应该讲清楚什么

如果面试官问你“agent 框架怎么设计”，你可以从这几个点讲：

- Agent 不是单纯聊天，它需要把自然语言任务转成可执行动作。
- 工具调用要结构化，不能只靠字符串拼接。
- 工具要有统一协议：名称、描述、参数、执行函数、返回结果。
- 规划器和执行器要分离，这样可以从规则规划器平滑升级到 LLM 规划器。
- trace 很重要，因为 agent 的错误通常发生在“选错工具”或“参数提取错”。
- ReAct 比单步 tool calling 多了 Observation 后继续决策的循环能力。
- 短期记忆和长期记忆不同，当前项目只实现进程内最近 N 轮会话记忆。
- 真实系统还需要权限控制、错误重试、超时、日志、评估和安全边界。

## 15. 下一步学习建议

你可以按这个顺序继续扩展：

1. 加一个计算器工具。
2. 增加一个新的真实工具，例如新闻查询或汇率查询。
3. 支持多轮工具调用。
4. 给每次运行保存 trace 日志。
5. 增加工具超时、重试和错误分类。
6. 给工具参数加更严格的 schema 校验。
7. 让 LLM 根据历史对话做多轮追问和澄清。

做完这些，你就已经接触到 agent 开发岗里非常核心的一组工程问题了。
