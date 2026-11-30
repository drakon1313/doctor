from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from doctor_ai.api import create_app
from doctor_ai.database.session import SQLiteDatabase
from doctor_ai.providers.anthropic import AnthropicProvider
from doctor_ai.providers.credentials import CredentialStore
from doctor_ai.providers.gemini import GeminiProvider
from doctor_ai.providers.openai_compatible import OpenAICompatibleProvider


class MemoryCredentialStore:
    def __init__(self) -> None:
        self.values: dict[str, str] = {}

    def get(self, provider_id: str) -> str | None:
        return self.values.get(provider_id)

    def set(self, provider_id: str, secret: str) -> None:
        self.values[provider_id] = secret

    def delete(self, provider_id: str) -> None:
        self.values.pop(provider_id, None)


class ProviderManagementApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.credentials = MemoryCredentialStore()
        app = create_app(
            database=SQLiteDatabase(Path(self.temporary_directory.name) / "providers.sqlite3"),
            credential_store=self.credentials,
        )
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        )

    async def asyncTearDown(self) -> None:
        await self.client.aclose()
        self.temporary_directory.cleanup()

    async def test_provider_test_stores_catalog_and_router_uses_selected_provider(self) -> None:
        requests: list[httpx.Request] = []
        chat_payloads: list[dict[str, object]] = []

        def response_for_provider(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            if request.url.path == "/v1/models":
                return httpx.Response(200, json={"data": [{"id": "demo-chat"}]})
            if request.url.path == "/v1/chat/completions":
                self.assertEqual(request.headers.get("authorization"), "Bearer do-not-return-this")
                body = json.loads(request.content)
                chat_payloads.append(body)
                self.assertEqual(body["model"], "demo-chat")
                return httpx.Response(200, json={"choices": [{"message": {"content": "remote reply"}}]})
            return httpx.Response(404)

        transport = httpx.MockTransport(response_for_provider)
        actual_client = httpx.AsyncClient

        def client_factory(**kwargs: object) -> httpx.AsyncClient:
            return actual_client(transport=transport, **kwargs)

        created = await self.client.post(
            "/api/providers",
            json={
                "provider_id": "test-openai",
                "provider_type": "openai-compatible",
                "display_name": "Test provider",
                "endpoint": "https://provider.example/v1",
                "api_key": "do-not-return-this",
            },
        )
        self.assertEqual(created.status_code, 201, created.text)
        self.assertTrue(created.json()["provider"]["credential_configured"])
        self.assertNotIn("do-not-return-this", created.text)

        with patch("doctor_ai.providers.remote_base.httpx.AsyncClient", side_effect=client_factory):
            tested = await self.client.post("/api/providers/test-openai/test")
            self.assertEqual(tested.status_code, 200, tested.text)
            model = tested.json()["models"][0]
            self.assertEqual(model["model_id"], "demo-chat")
            self.assertTrue(model["available"])
            configured_options = await self.client.put(
                "/api/model-center/models/options",
                json={"model_key": model["model_key"], "temperature": 0.3, "num_predict": 77},
            )
            self.assertEqual(configured_options.status_code, 200, configured_options.text)
            self.assertEqual(configured_options.json()["model"]["options"]["num_predict"], 77)
            provider_request_count = sum(request.url.host == "provider.example" for request in requests)
            legacy_request = await self.client.post(
                "/api/chat", json={"model": "demo-chat", "message": "stay local"}
            )
            self.assertEqual(legacy_request.status_code, 503)
            self.assertEqual(
                sum(request.url.host == "provider.example" for request in requests),
                provider_request_count,
            )
            manual_answer = await self.client.post(
                "/api/chat",
                json={"provider_id": "test-openai", "model": "demo-chat", "message": "manual"},
            )
            self.assertEqual(manual_answer.status_code, 200, manual_answer.text)
            self.assertEqual(manual_answer.json()["provider_id"], "test-openai")

            activated = await self.client.post(
                "/api/model-center/active", json={"model_key": model["model_key"]}
            )
            self.assertEqual(activated.status_code, 200, activated.text)
            routed = await self.client.put(
                "/api/model-center/routes/chat",
                json={"preferred_model_key": model["model_key"], "automatic": True},
            )
            self.assertEqual(routed.status_code, 200, routed.text)
            answer = await self.client.post(
                "/api/chat",
                json={"message": "hello", "automatic_routing": True},
            )

        self.assertEqual(answer.status_code, 200, answer.text)
        self.assertEqual(answer.json()["provider_id"], "test-openai")
        self.assertEqual(answer.json()["response"], "remote reply")
        self.assertTrue(chat_payloads)
        self.assertTrue(all(payload["temperature"] == 0.3 for payload in chat_payloads))
        self.assertTrue(all(payload["max_tokens"] == 77 for payload in chat_payloads))
        self.assertGreaterEqual(len(requests), 2)
        center = await self.client.get("/api/model-center")
        self.assertEqual(center.status_code, 200)
        self.assertEqual(center.json()["active_model"]["model_id"], "demo-chat")

    async def test_provider_types_and_unconfigured_state_are_truthful(self) -> None:
        types = await self.client.get("/api/providers/types")
        self.assertEqual(types.status_code, 200)
        self.assertIn("anthropic", {item["provider_type"] for item in types.json()["providers"]})
        created = await self.client.post(
            "/api/providers",
            json={
                "provider_id": "needs-key",
                "provider_type": "openai",
                "display_name": "OpenAI",
            },
        )
        self.assertEqual(created.status_code, 201, created.text)
        self.assertEqual(created.json()["provider"]["connection_status"], "not_configured")
        self.assertFalse(created.json()["provider"]["credential_configured"])
        failed_test = await self.client.post("/api/providers/needs-key/test")
        self.assertEqual(failed_test.status_code, 409)

    async def test_invalid_credential_payload_is_not_echoed(self) -> None:
        secret = "must-not-appear-in-validation-response"
        response = await self.client.post(
            "/api/providers",
            json={
                "provider_id": "invalid-key",
                "provider_type": "openai",
                "display_name": "Invalid key payload",
                "api_key": {"value": secret},
            },
        )
        self.assertEqual(response.status_code, 422)
        self.assertNotIn(secret, response.text)

    async def test_provider_endpoint_rejects_plaintext_remote_http(self) -> None:
        response = await self.client.post(
            "/api/providers",
            json={
                "provider_id": "insecure-provider",
                "provider_type": "openai-compatible",
                "display_name": "Insecure endpoint",
                "endpoint": "http://provider.example/v1",
                "api_key": "secret",
            },
        )
        self.assertEqual(response.status_code, 422)
        self.assertNotIn("secret", response.text)


class CredentialStoreTests(unittest.TestCase):
    def test_environment_credentials_are_used_without_exposing_them_in_configuration(self) -> None:
        variable = "DOCTOR_AI_PROVIDER_KEY_MY_PROVIDER"
        with patch.dict(os.environ, {variable: "environment-secret"}):
            self.assertEqual(CredentialStore().get("my-provider"), "environment-secret")


class RemoteAdapterTests(unittest.IsolatedAsyncioTestCase):
    async def test_openai_compatible_discovery_chat_and_sse(self) -> None:
        observed: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            observed.append(request)
            if request.url.path.endswith("/models"):
                return httpx.Response(200, json={"data": [{"id": "model-a"}]})
            body = json.loads(request.content)
            if body["stream"]:
                return httpx.Response(
                    200,
                    content=b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\ndata: [DONE]\n\n',
                    headers={"content-type": "text/event-stream"},
                )
            return httpx.Response(200, json={"choices": [{"message": {"content": "hello"}}]})

        transport = httpx.MockTransport(handler)
        actual_client = httpx.AsyncClient
        factory = lambda **kwargs: actual_client(transport=transport, **kwargs)
        provider = OpenAICompatibleProvider("https://openai.example/v1", "secret")
        with patch("doctor_ai.providers.remote_base.httpx.AsyncClient", side_effect=factory):
            self.assertEqual((await provider.list_models())[0]["name"], "model-a")
            self.assertEqual(await provider.chat("model-a", [{"role": "user", "content": "hi"}]), "hello")
            tokens = [token async for token in provider.stream_chat("model-a", [{"role": "user", "content": "hi"}])]
        self.assertEqual(tokens, ["hello"])
        self.assertTrue(all(request.headers.get("authorization") == "Bearer secret" for request in observed))

    async def test_anthropic_uses_messages_shape_and_version_header(self) -> None:
        observed: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            observed.append(request)
            if request.url.path.endswith("/models"):
                return httpx.Response(200, json={"data": [{"id": "claude-test", "display_name": "Claude Test"}]})
            body = json.loads(request.content)
            self.assertEqual(body["system"], "Be concise")
            self.assertEqual(body["messages"][0]["role"], "user")
            return httpx.Response(200, json={"content": [{"type": "text", "text": "answer"}]})

        transport = httpx.MockTransport(handler)
        actual_client = httpx.AsyncClient
        factory = lambda **kwargs: actual_client(transport=transport, **kwargs)
        provider = AnthropicProvider("https://api.anthropic.com", "secret")
        with patch("doctor_ai.providers.remote_base.httpx.AsyncClient", side_effect=factory):
            models = await provider.list_models()
            answer = await provider.chat(
                "claude-test",
                [{"role": "system", "content": "Be concise"}, {"role": "user", "content": "hi"}],
            )
        self.assertEqual(models[0]["display_name"], "Claude Test")
        self.assertEqual(answer, "answer")
        self.assertTrue(all(request.headers.get("x-api-key") == "secret" for request in observed))
        self.assertTrue(all(request.headers.get("anthropic-version") == "2026-10-21" for request in observed))

    async def test_gemini_lists_supported_generation_models_and_uses_key_parameter(self) -> None:
        observed: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            observed.append(request)
            if request.method == "GET":
                return httpx.Response(200, json={"models": [
                    {"name": "models/gemini-chat", "supportedGenerationMethods": ["generateContent", "streamGenerateContent"]},
                    {"name": "models/embedding-only", "supportedGenerationMethods": ["embedContent"]},
                ]})
            body = json.loads(request.content)
            self.assertEqual(body["contents"][0]["role"], "user")
            self.assertEqual(body["systemInstruction"]["parts"][0]["text"], "Be concise")
            return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "answer"}]}}]})

        transport = httpx.MockTransport(handler)
        actual_client = httpx.AsyncClient
        factory = lambda **kwargs: actual_client(transport=transport, **kwargs)
        provider = GeminiProvider("https://generativelanguage.googleapis.com/v1beta", "secret")
        with patch("doctor_ai.providers.remote_base.httpx.AsyncClient", side_effect=factory):
            models = await provider.list_models()
            answer = await provider.chat(
                "gemini-chat",
                [{"role": "system", "content": "Be concise"}, {"role": "user", "content": "hi"}],
            )
        self.assertEqual([item["name"] for item in models], ["gemini-chat"])
        self.assertEqual(answer, "answer")
        self.assertTrue(all(request.url.params.get("key") == "secret" for request in observed))

    async def test_remote_endpoint_rejects_credentials_in_url(self) -> None:
        with self.assertRaises(ValueError):
            OpenAICompatibleProvider("https://user:password@api.example/v1", "secret")
        with self.assertRaises(ValueError):
            OpenAICompatibleProvider("http://api.example/v1", "secret")


if __name__ == "__main__":
    unittest.main()
