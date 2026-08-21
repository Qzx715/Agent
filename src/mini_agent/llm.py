from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any


class LLMClientError(RuntimeError):
    pass


def normalize_chat_completions_url(base_url: str) -> str:
    # 兼容两种配置习惯：既支持 provider base_url，也支持完整 chat completions URL。
    url = base_url.strip().rstrip("/")
    if not url:
        raise LLMClientError("LLM base URL is empty.")
    if url.endswith("/chat/completions"):
        return url
    return f"{url}/chat/completions"


@dataclass(frozen=True)
class OpenAICompatibleChatClient:
    api_key: str
    base_url: str
    model: str
    timeout_seconds: float = 20.0

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key.strip() and self.base_url.strip() and self.model.strip())

    def complete_json(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        if not self.is_configured:
            raise LLMClientError("LLM client is not configured. Please set LLM_API_KEY.")

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }
        content = self._complete(payload)

        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as exc:
            raise LLMClientError(f"LLM did not return valid JSON: {content}") from exc

        if not isinstance(parsed, dict):
            raise LLMClientError(f"LLM JSON must be an object: {parsed}")
        return parsed

    def complete_text(self, messages: list[dict[str, str]]) -> str:
        if not self.is_configured:
            raise LLMClientError("LLM client is not configured. Please set LLM_API_KEY.")

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.2,
        }
        return self._complete(payload)

    def _complete(self, payload: dict[str, object]) -> str:
        # Chat Completions 调用集中在这里，规划阶段和回答阶段共享同一套 HTTP 逻辑。
        request_url = normalize_chat_completions_url(self.base_url)
        request = urllib.request.Request(
            request_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise LLMClientError(f"LLM HTTP error {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise LLMClientError(f"LLM network error: {exc.reason}") from exc

        data = json.loads(body)
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMClientError(f"Unexpected LLM response: {data}") from exc

        if not isinstance(content, str):
            raise LLMClientError(f"LLM content must be a string: {content}")
        return content
