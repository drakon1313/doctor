from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from urllib.parse import urlparse

import httpx


class ProviderUnavailable(RuntimeError):
    """Raised when a configured provider cannot be reached or used."""


class RemoteProviderBase:
    def __init__(self, base_url: str, api_key: str, timeout: float = 90.0) -> None:
        parsed = urlparse(base_url)
        local_hosts = {"localhost", "127.0.0.1", "::1"}
        local_http = parsed.scheme == "http" and parsed.hostname in local_hosts
        if (
            parsed.scheme != "https" and not local_http
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("Provider endpoints must use HTTPS, except for loopback development endpoints.")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def _url(self, path: str) -> str:
        return f"{self.base_url}/{path.lstrip('/')}"

    async def _request_json(
        self,
        method: str,
        path: str,
        *,
        headers: dict[str, str] | None = None,
        params: dict[str, str] | None = None,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        try:
            async with httpx.AsyncClient(timeout=self.timeout, follow_redirects=False) as client:
                response = await client.request(
                    method,
                    self._url(path),
                    headers=headers,
                    params=params,
                    json=payload,
                )
                response.raise_for_status()
                result = response.json()
                if not isinstance(result, dict):
                    raise ProviderUnavailable("The provider returned an unexpected response.")
                return result
        except ProviderUnavailable:
            raise
        except (httpx.HTTPError, ValueError) as exc:
            raise ProviderUnavailable("The provider request failed. Check its endpoint, credentials, and status.") from exc

    @asynccontextmanager
    async def _stream(
        self,
        method: str,
        path: str,
        *,
        headers: dict[str, str] | None = None,
        params: dict[str, str] | None = None,
        payload: dict[str, Any] | None = None,
    ) -> AsyncIterator[httpx.Response]:
        try:
            async with httpx.AsyncClient(timeout=self.timeout, follow_redirects=False) as client:
                async with client.stream(
                    method,
                    self._url(path),
                    headers=headers,
                    params=params,
                    json=payload,
                ) as response:
                    response.raise_for_status()
                    yield response
        except ProviderUnavailable:
            raise
        except httpx.HTTPError as exc:
            raise ProviderUnavailable("The provider stream failed. Check its endpoint, credentials, and status.") from exc

    async def health(self) -> bool:
        try:
            await self.list_models()
            return True
        except ProviderUnavailable:
            return False

    async def list_models(self) -> list[dict[str, Any]]:
        raise NotImplementedError

    async def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        options: dict[str, Any] | None = None,
    ) -> str:
        raise NotImplementedError

    def stream_chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        options: dict[str, Any] | None = None,
    ) -> AsyncIterator[str]:
        raise NotImplementedError
