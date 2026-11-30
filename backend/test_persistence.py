from __future__ import annotations

import os
import sqlite3
import tempfile
import unittest
from pathlib import Path

import httpx

from doctor_ai.api import create_app
from doctor_ai.database.models import TaskRecord
from doctor_ai.database.session import SQLiteDatabase


class FakeProvider:
    base_url = "http://127.0.0.1:11434"

    async def health(self) -> bool:
        return True

    async def list_models(self) -> list[dict[str, object]]:
        return []

    async def chat(self, model: str, messages: list[dict[str, str]], **options: object) -> str:
        return "reply"

    async def stream_chat(self, model: str, messages: list[dict[str, str]], **options: object):
        yield "reply"


class PersistenceApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temporary_directory.name) / "doctor-ai.sqlite3"
        app = create_app(FakeProvider(), SQLiteDatabase(self.database_path))
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        )

    async def asyncTearDown(self) -> None:
        await self.client.aclose()
        self.temporary_directory.cleanup()

    async def test_conversations_and_messages_persist_with_cascade_delete(self) -> None:
        created = await self.client.post(
            "/api/conversations",
            json={"title": "Medical notes", "category": "medical"},
        )
        self.assertEqual(created.status_code, 201)
        conversation = created.json()["conversation"]
        conversation_id = conversation["conversation_id"]

        message = await self.client.post(
            f"/api/conversations/{conversation_id}/messages",
            json={"role": "user", "content": "Explain this lab term"},
        )
        self.assertEqual(message.status_code, 201)

        reopened = create_app(FakeProvider(), SQLiteDatabase(self.database_path))
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=reopened),
            base_url="http://testserver",
        )
        try:
            result = await client.get(f"/api/conversations/{conversation_id}")
        finally:
            await client.aclose()
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()["conversation"]["category"], "medical")
        self.assertEqual(result.json()["messages"][0]["content"], "Explain this lab term")

        deleted = await self.client.delete(f"/api/conversations/{conversation_id}")
        self.assertEqual(deleted.status_code, 204)
        self.assertEqual((await self.client.get(f"/api/conversations/{conversation_id}")).status_code, 404)

    async def test_long_term_memory_requires_consent_and_keeps_categories_separate(self) -> None:
        denied = await self.client.post(
            "/api/memories",
            json={"content": "private medical detail", "category": "medical", "consent": False},
        )
        self.assertEqual(denied.status_code, 403)
        self.assertEqual((await self.client.get("/api/memories")).json()["memories"], [])

        conversation = (await self.client.post("/api/conversations", json={})).json()["conversation"]
        saved = await self.client.post(
            "/api/memories",
            json={
                "content": "Medication allergy noted by user",
                "category": "medical",
                "consent": True,
                "source_conversation_id": conversation["conversation_id"],
            },
        )
        self.assertEqual(saved.status_code, 201)
        memory = saved.json()["memory"]
        memory_id = memory["memory_id"]
        self.assertEqual(memory["category"], "medical")
        self.assertEqual((await self.client.get("/api/memories?category=general")).json()["memories"], [])
        self.assertEqual(len((await self.client.get("/api/memories?category=medical")).json()["memories"]), 1)

        denied_update = await self.client.put(
            f"/api/memories/{memory_id}",
            json={"content": "updated detail", "consent": False},
        )
        self.assertEqual(denied_update.status_code, 403)
        updated = await self.client.put(
            f"/api/memories/{memory_id}",
            json={"content": "updated detail", "consent": True},
        )
        self.assertEqual(updated.json()["memory"]["content"], "updated detail")
        self.assertEqual((await self.client.delete(f"/api/memories/{memory_id}")).status_code, 204)

    async def test_backup_is_a_valid_sqlite_snapshot(self) -> None:
        await self.client.post("/api/conversations", json={"title": "Keep me"})
        response = await self.client.get("/api/database/backup")
        self.assertEqual(response.status_code, 200)
        backup_path = Path(self.temporary_directory.name) / "downloaded-backup.sqlite3"
        backup_path.write_bytes(response.content)
        backup_connection = sqlite3.connect(backup_path)
        try:
            self.assertEqual(backup_connection.execute("PRAGMA quick_check").fetchone()[0], "ok")
            self.assertEqual(
                backup_connection.execute("SELECT title FROM conversations").fetchone()[0],
                "Keep me",
            )
        finally:
            backup_connection.close()

    async def test_task_record_lives_in_models_module_and_schema_is_migrated(self) -> None:
        self.assertEqual(TaskRecord.__module__, "doctor_ai.database.models")
        database = SQLiteDatabase(self.database_path)
        database.initialize()
        with database.session() as connection:
            tables = {
                row["name"]
                for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
            }
            migration_versions = {
                row["version"] for row in connection.execute("SELECT version FROM schema_migrations")
            }
        self.assertTrue({
            "conversations", "messages", "memories", "tasks", "task_logs",
            "providers", "managed_models", "route_profiles", "agent_profiles",
        }.issubset(tables))
        self.assertEqual(migration_versions, {1, 2, 3, 4})
        if os.name != "nt":
            self.assertEqual(self.database_path.stat().st_mode & 0o777, 0o600)


if __name__ == "__main__":
    unittest.main()
