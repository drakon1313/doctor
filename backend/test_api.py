import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from doctor_ai.api import create_app
from doctor_ai.database import SQLiteDatabase
from doctor_ai.providers.ollama import OllamaProvider


class FakeOllama:
    base_url = "http://127.0.0.1:11434"

    def __init__(self) -> None:
        self.received: list[dict[str, str]] = []

    async def health(self) -> bool:
        return True

    async def list_models(self) -> list[dict[str, object]]:
        return [{"name": "qwen3:4b", "size": 1, "modified_at": None}]

    async def chat(self, model: str, messages: list[dict[str, str]], **options: object) -> str:
        self.received = messages
        return f"reply from {model}"

    async def stream_chat(self, model: str, messages: list[dict[str, str]], **options: object):
        self.received = messages
        yield "stream "
        yield "works"


class LocalApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.provider = FakeOllama()
        self.temp_directory = tempfile.TemporaryDirectory()
        database = SQLiteDatabase(Path(self.temp_directory.name) / "api.sqlite3")
        transport = httpx.ASGITransport(app=create_app(self.provider, database=database))
        self.client = httpx.AsyncClient(transport=transport, base_url="http://testserver")

    async def asyncTearDown(self) -> None:
        await self.client.aclose()
        self.temp_directory.cleanup()

    async def test_health_reports_local_provider(self) -> None:
        response = await self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["ollama"], "connected")

    async def test_models_are_returned_from_provider(self) -> None:
        response = await self.client.get("/api/models")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["models"][0]["name"], "qwen3:4b")

    async def test_chat_forwards_bounded_conversation(self) -> None:
        response = await self.client.post("/api/chat", json={
            "model": "qwen3:4b",
            "provider_id": "ollama",
            "message": "Hi",
            "history": [{"role": "user", "content": "Hello"}],
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["response"], "reply from qwen3:4b")
        self.assertEqual(response.json()["agent_id"], "general-assistant")
        self.assertEqual([item["role"] for item in self.provider.received], ["system", "user", "user"])
        self.assertIn("DOCTOR AI", self.provider.received[0]["content"])

    async def test_stream_endpoint_sends_tokens_and_completion(self) -> None:
        response = await self.client.post("/api/chat/stream", json={
            "model": "qwen3:4b",
            "provider_id": "ollama",
            "message": "Hi",
            "system_prompt": "Reply simply",
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "text/event-stream; charset=utf-8")
        self.assertIn('"text": "stream "', response.text)
        self.assertIn('"text": "works"', response.text)
        self.assertIn('"type": "done"', response.text)
        self.assertEqual(self.provider.received[0]["role"], "system")
        self.assertIn("DOCTOR AI", self.provider.received[0]["content"])
        self.assertTrue(self.provider.received[0]["content"].endswith("Reply simply"))

    async def test_invalid_model_is_rejected(self) -> None:
        response = await self.client.post("/api/chat", json={"model": "../invalid", "message": "Hi"})
        self.assertEqual(response.status_code, 422)

    async def test_cors_allows_only_local_frontend_origin(self) -> None:
        local = await self.client.options("/api/chat/stream", headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        })
        remote = await self.client.options("/api/chat/stream", headers={
            "Origin": "https://example.com",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        })
        self.assertEqual(local.status_code, 200)
        self.assertEqual(local.headers.get("access-control-allow-origin"), "http://localhost:3000")
        self.assertEqual(remote.status_code, 400)

    def test_provider_refuses_non_loopback_url(self) -> None:
        with self.assertRaises(ValueError):
            OllamaProvider(base_url="http://example.com")


class OllamaStreamingTests(unittest.IsolatedAsyncioTestCase):
    async def test_provider_decodes_ollama_stream_events(self) -> None:
        received: dict[str, object] = {}
        stream = (
            b'{"message":{"content":"Good"},"done":false}\n'
            b'{"message":{"content":" morning"},"done":true}\n'
        )

        def response_for_ollama(request: httpx.Request) -> httpx.Response:
            received["path"] = request.url.path
            received["body"] = json.loads(request.content)
            return httpx.Response(200, content=stream, headers={"content-type": "application/x-ndjson"})

        transport = httpx.MockTransport(response_for_ollama)
        actual_client = httpx.AsyncClient

        def client_factory(**kwargs: object) -> httpx.AsyncClient:
            return actual_client(transport=transport, **kwargs)

        tokens: list[str] = []
        with patch("doctor_ai.providers.ollama.httpx.AsyncClient", side_effect=client_factory):
            async for token in OllamaProvider().stream_chat(
                "qwen3:4b",
                [{"role": "user", "content": "Say hi"}],
                options={"num_ctx": 8192},
            ):
                tokens.append(token)

        self.assertEqual(tokens, ["Good", " morning"])
        self.assertEqual(received["path"], "/api/chat")
        self.assertTrue(received["body"]["stream"])
        self.assertEqual(received["body"]["options"]["num_ctx"], 8192)


if __name__ == "__main__":
    unittest.main()
