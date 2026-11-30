from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any
from urllib.parse import quote

from doctor_ai.providers.remote_base import ProviderUnavailable, RemoteProviderBase


class GeminiProvider(RemoteProviderBase):
    """Adapter for Google's Gemini generateContent and models.list APIs."""

    async def list_models(self) -> list[dict[str, Any]]:
        payload = await self._request_json(
            "GET", "models", params={"key": self.api_key, "pageSize": "1000"}
        )
        raw_models = payload.get("models")
        if not isinstance(raw_models, list):
            raise ProviderUnavailable("Gemini returned an unexpected model catalog.")
        available = []
        for item in raw_models:
            if not isinstance(item, dict) or not isinstance(item.get("name"), str):
                continue
            methods = item.get("supportedGenerationMethods", [])
            if not isinstance(methods, list) or "generateContent" not in methods:
                continue
            model_id = item["name"].removeprefix("models/")
            available.append({
                "name": model_id,
                "display_name": item.get("displayName", model_id),
                "capabilities": ["chat", "streaming"] if "streamGenerateContent" in methods else ["chat"],
            })
        return available

    @staticmethod
    def _payload(model: str, messages: list[dict[str, str]], options: dict[str, Any]) -> dict[str, Any]:
        system_messages = [message["content"] for message in messages if message["role"] == "system"]
        contents = []
        for message in messages:
            if message["role"] == "system":
                continue
            contents.append({
                "role": "model" if message["role"] == "assistant" else "user",
                "parts": [{"text": message["content"]}],
            })
        payload: dict[str, Any] = {"contents": contents}
        if system_messages:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_messages)}]}
        payload["generationConfig"] = {
            "temperature": options.get("temperature", 0.7),
            "maxOutputTokens": options.get("num_predict", 1024),
        }
        return payload

    @staticmethod
    def _text(payload: dict[str, Any]) -> str:
        candidates = payload.get("candidates")
        content = candidates[0].get("content") if isinstance(candidates, list) and candidates else None
        parts = content.get("parts") if isinstance(content, dict) else None
        if not isinstance(parts, list):
            raise ProviderUnavailable("Gemini returned an unexpected chat response.")
        return "".join(
            part["text"] for part in parts if isinstance(part, dict) and isinstance(part.get("text"), str)
        )

    async def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        options: dict[str, Any] | None = None,
    ) -> str:
        payload = await self._request_json(
            "POST",
            f"models/{quote(model, safe='')}:generateContent",
            params={"key": self.api_key},
            payload=self._payload(model, messages, options or {}),
        )
        return self._text(payload)

    async def stream_chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        options: dict[str, Any] | None = None,
    ) -> AsyncIterator[str]:
        try:
            async with self._stream(
                "POST",
                f"models/{quote(model, safe='')}:streamGenerateContent",
                params={"key": self.api_key, "alt": "sse"},
                payload=self._payload(model, messages, options or {}),
            ) as response:
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    event = json.loads(line[5:].strip())
                    if isinstance(event, dict):
                        token = self._text(event)
                        if token:
                            yield token
        except (json.JSONDecodeError, TypeError) as exc:
            raise ProviderUnavailable("Gemini returned an invalid stream event.") from exc
