import asyncio
import tempfile
import unittest
from pathlib import Path

import httpx

from doctor_ai.api import create_app
from doctor_ai.database import SQLiteDatabase
from doctor_ai.events import TaskEventHub
from doctor_ai.tasks import TaskManager
from doctor_ai.tools import ToolDefinition, ToolPermissionError, ToolRegistry


class FakeProvider:
    base_url = "http://127.0.0.1:11434"

    async def health(self) -> bool:
        return True

    async def list_models(self) -> list[dict[str, object]]:
        return [{"name": "qwen3:4b", "size": 1, "modified_at": None}]

    async def chat(self, model: str, messages: list[dict[str, str]], **options: object) -> str:
        return "task response"

    async def stream_chat(self, model: str, messages: list[dict[str, str]], **options: object):
        await asyncio.sleep(0)
        yield "task response"


class SlowProvider(FakeProvider):
    async def chat(self, model: str, messages: list[dict[str, str]], **options: object) -> str:
        await asyncio.sleep(60)
        return "unreachable"

    async def stream_chat(self, model: str, messages: list[dict[str, str]], **options: object):
        await asyncio.sleep(60)
        yield "unreachable"


class AgentAndTaskApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.temp_directory = tempfile.TemporaryDirectory()
        self.database = SQLiteDatabase(Path(self.temp_directory.name) / "tasks.sqlite3")
        self.provider = FakeProvider()
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app(self.provider, database=self.database)),
            base_url="http://testserver",
        )

    async def asyncTearDown(self) -> None:
        await self.client.aclose()
        self.temp_directory.cleanup()

    async def test_agent_profiles_persist_and_disabled_agents_cannot_run(self) -> None:
        agents = await self.client.get("/api/agents")
        self.assertEqual(agents.status_code, 200)
        agent_ids = {agent["agent_id"] for agent in agents.json()["agents"]}
        self.assertEqual(len(agent_ids), 9)
        self.assertTrue({
            "general-assistant", "medical-knowledge", "coding-assistant", "research-assistant",
            "computer-control", "document-assistant", "voice-assistant", "vision-assistant", "image-generation",
        }.issubset(agent_ids))
        unavailable = next(agent for agent in agents.json()["agents"] if agent["agent_id"] == "vision-assistant")
        self.assertEqual(unavailable["availability"], "not_configured")

        updated = await self.client.put("/api/agents/general-assistant", json={
            "enabled": False,
            "system_prompt": "Private profile prompt",
        })
        self.assertEqual(updated.status_code, 200, updated.text)
        self.assertFalse(updated.json()["agent"]["enabled"])

        restarted_client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app(self.provider, database=self.database)),
            base_url="http://testserver",
        )
        try:
            persisted = await restarted_client.get("/api/agents")
            self.assertFalse(persisted.json()["agents"][0]["enabled"])
            self.assertEqual(persisted.json()["agents"][0]["system_prompt"], "Private profile prompt")
            response = await restarted_client.post("/api/chat", json={"message": "hello"})
            self.assertEqual(response.status_code, 409)
        finally:
            await restarted_client.aclose()

    async def test_unknown_agent_is_not_substituted_with_general_agent(self) -> None:
        response = await self.client.post("/api/chat", json={
            "agent_id": "unregistered-agent",
            "model": "qwen3:4b",
            "provider_id": "ollama",
            "message": "hello",
        })
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["detail"], "Agent not found.")

    async def test_unconfigured_modality_agents_fail_clearly(self) -> None:
        response = await self.client.post("/api/chat", json={
            "agent_id": "vision-assistant",
            "capability": "vision",
            "message": "Describe this image",
        })
        self.assertEqual(response.status_code, 409)
        self.assertIn("image upload", response.json()["detail"])

    async def test_agent_task_completes_with_persistent_result_logs_and_replayable_events(self) -> None:
        created = await self.client.post("/api/tasks", json={
            "title": "Smoke test task",
            "agent_id": "general-assistant",
            "model": "qwen3:4b",
            "provider_id": "ollama",
            "message": "Run this task",
        })
        self.assertEqual(created.status_code, 202, created.text)
        task_id = created.json()["task"]["task_id"]

        task = None
        for _ in range(100):
            result = await self.client.get(f"/api/tasks/{task_id}")
            self.assertEqual(result.status_code, 200)
            task = result.json()
            if task["task"]["status"] in {"completed", "failed", "cancelled"}:
                break
            await asyncio.sleep(0.005)

        self.assertEqual(task["task"]["status"], "completed", task)
        self.assertEqual(task["task"]["result"], "task response")
        self.assertTrue(any("Task started" in log["message"] for log in task["logs"]))
        self.assertTrue(any("Task completed" in log["message"] for log in task["logs"]))

        listed = await self.client.get("/api/tasks")
        self.assertEqual(listed.json()["tasks"][0]["task_id"], task_id)
        events = await self.client.get(f"/api/tasks/{task_id}/events")
        self.assertEqual(events.status_code, 200)
        self.assertIn("event: completed", events.text)
        self.assertIn("task response", events.text)

    async def test_running_task_can_be_cancelled(self) -> None:
        await self.client.aclose()
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app(SlowProvider(), database=self.database)),
            base_url="http://testserver",
        )
        created = await self.client.post("/api/tasks", json={
            "model": "qwen3:4b",
            "provider_id": "ollama",
            "message": "This should be cancelled",
        })
        task_id = created.json()["task"]["task_id"]
        cancelled = await self.client.post(f"/api/tasks/{task_id}/cancel")
        self.assertEqual(cancelled.status_code, 200, cancelled.text)
        self.assertEqual(cancelled.json()["task"]["status"], "cancelled")

    async def test_interrupted_tasks_are_marked_failed_and_emit_recovery_event(self) -> None:
        self.database.initialize()
        with self.database.session() as connection:
            connection.execute(
                "INSERT INTO tasks (task_id, title, status, progress, created_at, task_type) "
                "VALUES ('interrupted', 'Interrupted run', 'running', 20, '2026-01-01T00:00:00Z', 'agent_execution')"
            )
        events = TaskEventHub()
        manager = TaskManager(self.database, events)
        task = manager.get_task("interrupted")
        self.assertEqual(task.status, "failed")
        self.assertEqual(task.error, "Task interrupted by application restart.")
        replay = [event async for event in events.stream("interrupted")]
        self.assertEqual(replay[-1]["type"], "failed")


class ToolPermissionTests(unittest.IsolatedAsyncioTestCase):
    async def test_tool_allow_list_requires_agent_permission_and_user_confirmation(self) -> None:
        async def handler(arguments: dict[str, object]) -> dict[str, object]:
            return {"value": arguments["value"]}

        registry = ToolRegistry()
        registry.register(
            ToolDefinition(
                tool_id="approved.lookup",
                name="Lookup",
                description="A test-only handler.",
                handler=handler,
                permissions=frozenset({"lookup.read"}),
                requires_confirmation=True,
            ),
            agent_ids={"research-agent"},
        )
        with self.assertRaises(ToolPermissionError):
            await registry.execute(
                "approved.lookup", agent_id="research-agent", arguments={"value": "x"},
                granted_permissions=set(), user_approved=True,
            )
        with self.assertRaises(ToolPermissionError):
            await registry.execute(
                "approved.lookup", agent_id="research-agent", arguments={"value": "x"},
                granted_permissions={"lookup.read"}, user_approved=False,
            )
        with self.assertRaises(ToolPermissionError):
            await registry.execute(
                "approved.lookup", agent_id="another-agent", arguments={"value": "x"},
                granted_permissions={"lookup.read"}, user_approved=True,
            )
        result = await registry.execute(
            "approved.lookup", agent_id="research-agent", arguments={"value": "x"},
            granted_permissions={"lookup.read"}, user_approved=True,
        )
        self.assertEqual(result, {"value": "x"})


if __name__ == "__main__":
    unittest.main()
