from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any
from urllib.parse import urlparse

import httpx


class OllamaUnavailable(RuntimeError):
    """Raised when the local Ollama service cannot be reached."""


class OllamaModelNotFound(OllamaUnavailable):
    """Raised when the selected model is not installed in Ollama."""


class OllamaProvider:
    def __init__(self, base_url: str = "http://127.0.0.1:11434", timeout: float = 180.0) -> None:
        parsed = urlparse(base_url)
        if parsed.scheme not in {"http", "https"} or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("Ollama must use a local loopback address.")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    async def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.request(method, f"{self.base_url}{path}", **kwargs)
                response.raise_for_status()
                payload = response.json()
                if not isinstance(payload, dict):
                    raise ValueError("Ollama returned a non-object response.")
                return payload
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404 and path == "/api/chat":
                raise OllamaModelNotFound("Selected model was not found in Ollama. Install it and retry.") from exc
            raise OllamaUnavailable("Ollama is unavailable. Start Ollama and retry.") from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise OllamaUnavailable("Ollama is unavailable. Start Ollama and retry.") from exc

    async def health(self) -> bool:
        try:
            await self._request("GET", "/api/tags")
            return True
        except OllamaUnavailable:
            return False

    async def list_models(self) -> list[dict[str, Any]]:
        payload = await self._request("GET", "/api/tags")
        raw_models = payload.get("models", [])
        if not isinstance(raw_models, list):
            raise OllamaUnavailable("Ollama returned an unexpected model list.")
        return [
            {
                "name": model.get("name", ""),
                "size": model.get("size", 0),
                "modified_at": model.get("modified_at"),
                "capabilities": ["chat", "streaming"],
            }
            for model in raw_models
            if isinstance(model, dict) and isinstance(model.get("name"), str)
        ]

    async def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        options: dict[str, Any] | None = None,
    ) -> str:
        payload = await self._request(
            "POST",
            "/api/chat",
            json={"model": model, "messages": messages, "stream": False, "options": options or {}},
        )
        message = payload.get("message")
        answer = message.get("content") if isinstance(message, dict) else None
        if not isinstance(answer, str):
            raise OllamaUnavailable("Ollama returned an unexpected response.")
        return answer

    async def stream_chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        options: dict[str, Any] | None = None,
    ) -> AsyncIterator[str]:
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                async with client.stream(
                    "POST",
                    f"{self.base_url}/api/chat",
                    json={"model": model, "messages": messages, "stream": True, "options": options or {}},
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line:
                            continue
                        payload = json.loads(line)
                        if not isinstance(payload, dict):
                            raise OllamaUnavailable("Ollama returned an unexpected stream event.")
                        error = payload.get("error")
                        if isinstance(error, str):
                            if "not found" in error.lower():
                                raise OllamaModelNotFound("Selected model was not found in Ollama. Install it and retry.")
                            raise OllamaUnavailable("Ollama could not complete this request.")
                        message = payload.get("message")
                        token = message.get("content") if isinstance(message, dict) else None
                        if isinstance(token, str) and token:
                            yield token
                        if payload.get("done") is True:
                            break
        except OllamaUnavailable:
            raise
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                raise OllamaModelNotFound("Selected model was not found in Ollama. Install it and retry.") from exc
            raise OllamaUnavailable("Ollama is unavailable. Start Ollama and retry.") from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise OllamaUnavailable("Ollama is unavailable. Start Ollama and retry.") from exc
