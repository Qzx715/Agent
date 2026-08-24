from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


DEFAULT_LLM_BASE_URL = "https://api.openai.com/v1/chat/completions"


@dataclass(frozen=True)
class Settings:
    agent_mode: str = "react"
    planner: str = "auto"
    answerer: str = "auto"
    react_max_steps: int = 4
    memory_enabled: bool = True
    memory_max_turns: int = 3
    memory_retrieval_limit: int = 3
    llm_api_key: str = ""
    llm_base_url: str = DEFAULT_LLM_BASE_URL
    llm_model: str = "gpt-5"
    llm_timeout_seconds: float = 20.0
    weather_provider: str = "auto"
    weather_timeout_seconds: float = 10.0

    @property
    def has_llm_api_key(self) -> bool:
        return bool(self.llm_api_key.strip())


def load_env_file(path: Path) -> None:
    if not path.exists():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def load_settings(env_file: str | Path = ".env") -> Settings:
    load_env_file(Path(env_file))

    return Settings(
        agent_mode=os.getenv("AGENT_MODE", "react").strip().lower(),
        planner=os.getenv("AGENT_PLANNER", "auto").strip().lower(),
        answerer=os.getenv("AGENT_ANSWERER", "auto").strip().lower(),
        react_max_steps=_int_env("REACT_MAX_STEPS", 4),
        memory_enabled=_bool_env("AGENT_MEMORY_ENABLED", True),
        memory_max_turns=_int_env("AGENT_MEMORY_MAX_TURNS", 3),
        memory_retrieval_limit=_int_env("AGENT_MEMORY_RETRIEVAL_LIMIT", 3),
        llm_api_key=(
            os.getenv("LLM_API_KEY")
            or os.getenv("OPENAI_API_KEY")
            or ""
        ).strip(),
        llm_base_url=(
            os.getenv("LLM_BASE_URL")
            or os.getenv("OPENAI_BASE_URL")
            or DEFAULT_LLM_BASE_URL
        ).strip(),
        llm_model=(
            os.getenv("LLM_MODEL")
            or os.getenv("OPENAI_MODEL")
            or "gpt-5"
        ).strip(),
        llm_timeout_seconds=_float_env("LLM_TIMEOUT_SECONDS", 20.0),
        weather_provider=os.getenv("WEATHER_PROVIDER", "auto").strip().lower(),
        weather_timeout_seconds=_float_env("WEATHER_TIMEOUT_SECONDS", 10.0),
    )


def _float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default

    try:
        return float(raw)
    except ValueError:
        return default


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default

    try:
        value = int(raw)
    except ValueError:
        return default
    return max(1, value)


def _bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default

    return raw.strip().lower() in {"1", "true", "yes", "on"}
