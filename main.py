from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mini_agent import create_default_agent  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the minimal agent framework from the command line."
    )
    parser.add_argument(
        "task",
        nargs="*",
        help='The user task, for example: "帮我查上海天气"',
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Show the agent's internal messages and tool-calling trace.",
    )
    parser.add_argument(
        "--chat",
        action="store_true",
        help="Start an interactive multi-turn chat session with short-term memory.",
    )
    return parser


def print_response(response: Any, *, trace: bool) -> None:
    print(response.answer)

    if trace:
        print("\n--- Trace ---")
        print(
            json.dumps(
                response.to_dict(),
                ensure_ascii=False,
                indent=2,
            )
        )


def run_chat(agent: Any, first_task: str, *, trace: bool) -> None:
    print("进入多轮会话模式。输入 exit、quit 或 q 退出。")

    if first_task:
        print_response(agent.run(first_task), trace=trace)

    while True:
        task = input("\n你：").strip()
        if task.lower() in {"exit", "quit", "q"}:
            print("已退出多轮会话。")
            return
        if not task:
            continue
        print_response(agent.run(task), trace=trace)


def main() -> int:
    args = build_parser().parse_args()
    task = " ".join(args.task).strip()

    if not task and not args.chat:
        task = input("请输入任务，例如“帮我查上海天气”：").strip()

    agent = create_default_agent()
    if args.chat:
        run_chat(agent, task, trace=args.trace)
        return 0

    response = agent.run(task)
    print_response(response, trace=args.trace)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
