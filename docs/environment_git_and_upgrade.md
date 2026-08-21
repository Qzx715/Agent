# 本地环境、Git 与项目升级说明

这份文档对应当前升级版项目，覆盖三件事：

1. 如何检查和配置 Python 环境
2. Git 是什么，以及初学者如何使用
3. 如何配置 LLM API key 并调用真实天气工具

## 1. Python 环境检查

在终端里执行：

```bash
which python3
python3 --version
```

如果输出了 Python 版本，例如：

```text
Python 3.12.x
```

说明系统 Python 可用。

当前这台机器的情况是：

```text
/usr/bin/python3
xcode-select: error: No developer tools were found
```

这表示命令存在，但被 macOS 的 Xcode Command Line Tools 拦住了，暂时不可用。

我已经在项目里创建了一个可用的本地虚拟环境：

```bash
.venv/bin/python --version
```

验证结果：

```text
Python 3.12.13
```

以后在这个项目里运行命令，可以优先使用：

```bash
.venv/bin/python main.py "帮我查上海天气" --trace
.venv/bin/python -m unittest discover -s tests
```

## 2. 如果要安装系统级 Python

在 macOS 上，推荐方式有两种。

方式一：安装 Xcode Command Line Tools。

```bash
xcode-select --install
```

安装完成后重新打开终端，再执行：

```bash
python3 --version
git --version
```

方式二：安装 Homebrew 后安装 Python。

```bash
brew install python
python3 --version
```

当前环境没有检测到 Homebrew：

```text
/opt/homebrew/bin/brew 不存在
/usr/local/bin/brew 不存在
```

## 3. Git 是什么

Git 是一个版本控制工具。你可以把它理解成“代码项目的时间机器”。

它能帮你做这些事：

- 记录每次代码修改
- 查看哪些文件改过
- 回到某个历史版本
- 创建分支做实验
- 和 GitHub、GitLab 等远程仓库协作

在开发 agent 项目时，Git 很重要，因为你会不断改 prompt、工具、配置、测试。没有 Git，很容易改乱后不知道怎么回退。

## 4. Git 常用命令

查看 Git 是否可用：

```bash
git --version
```

查看当前项目状态：

```bash
git status
```

查看文件改动：

```bash
git diff
```

把文件加入暂存区：

```bash
git add README.md src/mini_agent
```

提交一次版本：

```bash
git commit -m "Upgrade mini agent with LLM planner and real weather"
```

查看提交历史：

```bash
git log --oneline
```

创建新分支：

```bash
git switch -c codex/llm-weather-upgrade
```

切回主分支：

```bash
git switch main
```

## 5. 当前环境里的 Git 状态

这台机器的系统 Git 也被 Xcode Command Line Tools 拦住了：

```text
/usr/bin/git
xcode-select: error: No developer tools were found
```

但 Codex 自带 Git 可用：

```text
git version 2.53.0
```

如果你在自己的终端里也遇到这个问题，优先安装 Xcode Command Line Tools。

## 6. LLM API Key 配置

项目不会把真实密钥写进代码。密钥应该放在 `.env` 文件里，`.env` 会被 `.gitignore` 忽略。

配置项示例：

```bash
AGENT_MODE=react
REACT_MAX_STEPS=4
AGENT_MEMORY_ENABLED=true
AGENT_MEMORY_MAX_TURNS=3
AGENT_PLANNER=auto
AGENT_ANSWERER=auto
LLM_API_KEY=你的真实 API Key
LLM_MODEL=gpt-5
WEATHER_PROVIDER=auto
```

如果你使用默认 OpenAI-compatible 地址，可以省略 `LLM_BASE_URL`。如果你使用其他兼容服务，再填写：

```bash
LLM_BASE_URL=https://your-provider.example/v1/chat/completions
```

当前项目也兼容 OpenAI 常见环境变量：

```bash
OPENAI_API_KEY=你的真实 API Key
OPENAI_MODEL=gpt-5
OPENAI_BASE_URL=https://api.openai.com/v1/chat/completions
```

## 7. LLM 在项目里做什么

当前项目默认使用 ReAct 循环：

```text
用户任务 -> Thought -> Action -> Observation -> Thought -> Final Answer
```

其中 LLM 主要参与两件事：

- ReAct 控制：判断下一步是调用工具还是最终回答。
- 最终回答：基于工具 Observation 给出自然语言回复。

如果 LLM 不可用，项目会回退到本地规则 ReAct：

```text
RuleBasedPlanner -> ToolCall -> ToolResult -> TemplateAnswerer
```

ReAct 控制器会返回类似这样的 JSON：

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

如果已经可以回答，则返回：

```json
{
  "type": "final",
  "thought": "已经根据天气观察生成回答。",
  "final_answer": "上海现在适合出门，但建议带伞。"
}
```

如果没有配置 API key，或者 LLM 调用失败，项目会自动回退到本地规则和模板回答，保证学习流程不中断。

## 7.1 短期会话记忆

当前项目支持最小短期会话记忆：

```bash
AGENT_MEMORY_ENABLED=true
AGENT_MEMORY_MAX_TURNS=3
```

它的作用是：同一个 `Agent` 实例会保存最近几轮用户任务、助手回答和工具摘要。这样用户可以连续追问：

```text
用户：帮我查上海天气
用户：那适合骑车吗？
```

第二轮里的“那”会结合上一轮记住的城市“上海”来理解。

注意：

- 这是进程内短期记忆。
- 关闭程序后记忆消失。
- 不会写入 `.env`、数据库、文件或远程服务。
- 适合当前学习阶段，不会引入数据库和向量检索复杂度。

命令行多轮会话：

```bash
.venv/bin/python main.py --chat --trace
```

## 8. 真实天气工具

天气工具现在默认使用 Open-Meteo：

```text
城市名 -> Open-Meteo Geocoding API -> 经纬度 -> Forecast API -> 实时天气
```

默认配置：

```bash
WEATHER_PROVIDER=auto
```

含义是：优先调用真实天气 API，如果网络不可用或接口失败，就回退到本地模拟天气数据。

你也可以强制只使用真实天气：

```bash
WEATHER_PROVIDER=open_meteo
```

或者只使用本地模拟数据：

```bash
WEATHER_PROVIDER=mock
```

## 9. 推荐运行方式

使用本地虚拟环境运行：

```bash
.venv/bin/python main.py "帮我查上海天气" --trace
```

运行测试：

```bash
.venv/bin/python -m unittest discover -s tests
```

如果你已经安装好系统 Python，也可以使用：

```bash
python3 main.py "帮我查上海天气" --trace
```

## 10. 你现在应该重点理解的升级点

这次升级真正重要的不是某个 API，而是这几个工程思想：

- API key 不进代码，只进环境变量。
- LLM 负责规划，工具负责执行。
- 工具输入输出保持结构化。
- 真实外部服务可能失败，所以要有 fallback。
- 测试不要依赖真实网络，否则会不稳定。
