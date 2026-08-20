from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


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
    return parser


def main() -> int:
    args = build_parser().parse_args()
    task = " ".join(args.task).strip()

    if not task:
        task = input("请输入任务，例如“帮我查上海天气”：").strip()

    agent = create_default_agent()
    response = agent.run(task)

    print(response.answer)

    if args.trace:
        print("\n--- Trace ---")
        print(
            json.dumps(
                response.to_dict(),
                ensure_ascii=False,
                indent=2,
            )
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
