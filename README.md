# Mini Agent Framework

这是一个给 agent 开发初学者学习用的最小版本 agent 框架。它演示了 agent 的核心闭环：

1. 接收用户任务
2. 判断是否需要调用工具
3. 生成工具调用参数
4. 执行工具
5. 汇总工具结果并回复用户

项目默认使用 ReAct 流程：LLM 每一步在 `Action` 调工具和 `Final Answer` 之间做选择，工具返回会作为 `Observation` 进入下一步。项目也保留本地规则兜底和模板回答兜底。天气工具默认优先调用真实 Open-Meteo API，失败时回退到本地模拟数据。项目不需要安装第三方依赖。

项目还支持最小分层记忆体系：短时记忆保留当前任务附近的原始对话；结构化记忆保存城市、偏好、任务目标等关键变量；摘要记忆压缩更早历史；长期记忆使用本地向量相似度检索相关历史。记忆只保存在当前进程内，不会写入数据库或文件。

## 快速运行

```bash
.venv/bin/python main.py "帮我查上海天气"
```

输出示例：

```text
我查到了：上海天气：多云，30°C，湿度 65%，东南风 3 级。建议：体感略闷，建议带伞并选择透气衣物。
```

查看 agent 内部过程：

```bash
.venv/bin/python main.py "帮我查上海天气" --trace
```

启动多轮会话：

```bash
.venv/bin/python main.py --chat --trace
```

运行测试：

```bash
.venv/bin/python -m unittest discover -s tests
```

如果你已经安装好系统 Python，也可以把 `.venv/bin/python` 换成 `python3` 或 `python`。

## 配置 LLM 和真实天气

参考 `.env.example` 创建 `.env` 后配置：

```bash
AGENT_PLANNER=auto
AGENT_ANSWERER=auto
AGENT_MODE=react
REACT_MAX_STEPS=4
AGENT_MEMORY_ENABLED=true
AGENT_MEMORY_MAX_TURNS=3
AGENT_MEMORY_RETRIEVAL_LIMIT=3
LLM_API_KEY=你的真实 API Key
LLM_MODEL=gpt-5
WEATHER_PROVIDER=auto
```

更详细说明见 `docs/environment_git_and_upgrade.md`。

## 项目结构

```text
.
├── main.py                         # 命令行入口
├── pyproject.toml                  # 项目元信息
├── src/mini_agent/
│   ├── agent.py                    # Agent 主流程
│   ├── answerer.py                 # 最终回答生成器
│   ├── config.py                   # 环境变量配置
│   ├── llm.py                      # OpenAI-compatible LLM 客户端
│   ├── memory.py                   # 分层会话记忆和本地向量检索
│   ├── models.py                   # Message、ToolCall、ToolResult 等数据结构
│   ├── planner.py                  # 规则规划器：判断是否调用工具
│   ├── react.py                    # ReAct Thought/Action/Observation 循环
│   ├── tools.py                    # 工具抽象、工具注册表
│   └── weather.py                  # 真实天气客户端和模拟天气兜底
├── tests/test_agent.py             # 单元测试
├── docs/full_process_guide.md      # 中文全流程学习文档
└── docs/environment_git_and_upgrade.md
```

## 学习路线

建议先阅读 `docs/full_process_guide.md`，再按顺序看：

1. `src/mini_agent/models.py`
2. `src/mini_agent/tools.py`
3. `src/mini_agent/planner.py`
4. `src/mini_agent/react.py`
5. `src/mini_agent/memory.py`
6. `src/mini_agent/agent.py`
7. `main.py`
8. `docs/environment_git_and_upgrade.md`
