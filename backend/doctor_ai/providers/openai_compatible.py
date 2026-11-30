from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from doctor_ai.providers.remote_base import ProviderUnavailable, RemoteProviderBase


class OpenAICompatibleProvider(RemoteProviderBase):
    """Adapter for services implementing OpenAI's models and chat-completions APIs."""

    @property
    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    async def list_models(self) -> list[dict[str, Any]]:
        payload = await self._request_json("GET", "models", headers=self._headers)
        raw_models = payload.get("data")
        if not isinstance(raw_models, list):
            raise ProviderUnavailable("The provider returned an unexpected model catalog.")
        return [
            {
                "name": item["id"],
                "display_name": item.get("name", item["id"]),
                "capabilities": ["chat", "streaming"],
            }
            for item in raw_models
            if isinstance(item, dict) and isinstance(item.get("id"), str)
        ]

    async def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        options: dict[str, Any] | None = None,
    ) -> str:
        settings = options or {}
        payload = await self._request_json(
            "POST",
            "chat/completions",
            headers=self._headers,
            payload={
                "model": model,
                "messages": messages,
                "stream": False,
                "temperature": settings.get("temperature", 0.7),
                "max_tokens": settings.get("num_predict", 1024),
            },
        )
        choices = payload.get("choices")
        message = choices[0].get("message") if isinstance(choices, list) and choices else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise ProviderUnavailable("The provider returned an unexpected chat response.")
        return content

    async def stream_chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        options: dict[str, Any] | None = None,
    ) -> AsyncIterator[str]:
        settings = options or {}
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "temperature": settings.get("temperature", 0.7),
            "max_tokens": settings.get("num_predict", 1024),
        }
        try:
            async with self._stream(
                "POST", "chat/completions", headers=self._headers, payload=payload
            ) as response:
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    event = json.loads(data)
                    choices = event.get("choices") if isinstance(event, dict) else None
                    delta = choices[0].get("delta") if isinstance(choices, list) and choices else None
                    token = delta.get("content") if isinstance(delta, dict) else None
                    if isinstance(token, str) and token:
                        yield token
        except (json.JSONDecodeError, TypeError) as exc:
            raise ProviderUnavailable("The provider returned an invalid stream event.") from exc
