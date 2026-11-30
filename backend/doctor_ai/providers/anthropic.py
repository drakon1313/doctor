from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from doctor_ai.providers.remote_base import ProviderUnavailable, RemoteProviderBase


class AnthropicProvider(RemoteProviderBase):
    """Adapter for Anthropic's Messages and Models APIs."""

    @property
    def _headers(self) -> dict[str, str]:
        return {
            "x-api-key": self.api_key,
            "anthropic-version": "2026-10-21",
            "content-type": "application/json",
        }

    async def list_models(self) -> list[dict[str, Any]]:
        payload = await self._request_json("GET", "v1/models", headers=self._headers)
        raw_models = payload.get("data")
        if not isinstance(raw_models, list):
            raise ProviderUnavailable("Anthropic returned an unexpected model catalog.")
        return [
            {
                "name": item["id"],
                "display_name": item.get("display_name", item["id"]),
                "capabilities": ["chat", "streaming"],
            }
            for item in raw_models
            if isinstance(item, dict) and isinstance(item.get("id"), str)
        ]

    @staticmethod
    def _payload(model: str, messages: list[dict[str, str]], options: dict[str, Any], stream: bool) -> dict[str, Any]:
        system_messages = [message["content"] for message in messages if message["role"] == "system"]
        conversation = [
            {"role": message["role"], "content": message["content"]}
            for message in messages
            if message["role"] in {"user", "assistant"}
        ]
        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": options.get("num_predict", 1024),
            "messages": conversation,
            "stream": stream,
        }
        if system_messages:
            payload["system"] = "\n\n".join(system_messages)
        if "temperature" in options:
            payload["temperature"] = options["temperature"]
        return payload

    @staticmethod
    def _text(payload: dict[str, Any]) -> str:
        blocks = payload.get("content")
        if not isinstance(blocks, list):
            raise ProviderUnavailable("Anthropic returned an unexpected chat response.")
        return "".join(
            block["text"]
            for block in blocks
            if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str)
        )

    async def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        options: dict[str, Any] | None = None,
    ) -> str:
        payload = await self._request_json(
            "POST", "v1/messages", headers=self._headers,
            payload=self._payload(model, messages, options or {}, False),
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
                "POST", "v1/messages", headers=self._headers,
                payload=self._payload(model, messages, options or {}, True),
            ) as response:
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    event = json.loads(line[5:].strip())
                    if not isinstance(event, dict) or event.get("type") != "content_block_delta":
                        continue
                    delta = event.get("delta")
                    token = delta.get("text") if isinstance(delta, dict) else None
                    if isinstance(token, str) and token:
                        yield token
        except (json.JSONDecodeError, TypeError) as exc:
            raise ProviderUnavailable("Anthropic returned an invalid stream event.") from exc
