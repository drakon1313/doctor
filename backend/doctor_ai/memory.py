from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Literal

from doctor_ai.database.models import ConversationRecord, MemoryRecord, MessageRecord
from doctor_ai.database.session import SQLiteDatabase

MemoryCategory = Literal["general", "medical", "coding", "research"]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _conversation(row: sqlite3.Row) -> ConversationRecord:
    return ConversationRecord(**dict(row))


def _message(row: sqlite3.Row) -> MessageRecord:
    return MessageRecord(**dict(row))


def _memory(row: sqlite3.Row) -> MemoryRecord:
    return MemoryRecord(**dict(row))


class LocalMemoryStore:
    """Persistent local conversations and explicitly consented long-term memories."""

    def __init__(self, database: SQLiteDatabase) -> None:
        self.database = database

    def create_conversation(self, title: str, category: MemoryCategory = "general") -> ConversationRecord:
        conversation_id = str(uuid.uuid4())
        timestamp = _now()
        with self.database.session() as connection:
            connection.execute(
                "INSERT INTO conversations (conversation_id, title, category, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (conversation_id, title, category, timestamp, timestamp),
            )
            row = connection.execute(
                "SELECT conversation_id, title, category, created_at, updated_at "
                "FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
        return _conversation(row)

    def list_conversations(self, limit: int = 100) -> list[ConversationRecord]:
        with self.database.session() as connection:
            rows = connection.execute(
                "SELECT conversation_id, title, category, created_at, updated_at "
                "FROM conversations ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [_conversation(row) for row in rows]

    def get_conversation(self, conversation_id: str) -> tuple[ConversationRecord, list[MessageRecord]] | None:
        with self.database.session() as connection:
            conversation_row = connection.execute(
                "SELECT conversation_id, title, category, created_at, updated_at "
                "FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            if conversation_row is None:
                return None
            message_rows = connection.execute(
                "SELECT message_id, conversation_id, role, content, created_at FROM messages "
                "WHERE conversation_id = ? ORDER BY rowid",
                (conversation_id,),
            ).fetchall()
        return _conversation(conversation_row), [_message(row) for row in message_rows]

    def add_message(self, conversation_id: str, role: str, content: str) -> MessageRecord | None:
        message_id = str(uuid.uuid4())
        timestamp = _now()
        with self.database.session() as connection:
            updated = connection.execute(
                "UPDATE conversations SET updated_at = ? WHERE conversation_id = ?",
                (timestamp, conversation_id),
            )
            if updated.rowcount == 0:
                return None
            connection.execute(
                "INSERT INTO messages (message_id, conversation_id, role, content, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (message_id, conversation_id, role, content, timestamp),
            )
            row = connection.execute(
                "SELECT message_id, conversation_id, role, content, created_at FROM messages "
                "WHERE message_id = ?",
                (message_id,),
            ).fetchone()
        return _message(row)

    def delete_conversation(self, conversation_id: str) -> bool:
        with self.database.session() as connection:
            result = connection.execute(
                "DELETE FROM conversations WHERE conversation_id = ?", (conversation_id,)
            )
        return result.rowcount > 0

    def list_memories(
        self,
        category: MemoryCategory | None = None,
        query: str | None = None,
        limit: int = 200,
    ) -> list[MemoryRecord]:
        clauses: list[str] = []
        values: list[object] = []
        if category is not None:
            clauses.append("category = ?")
            values.append(category)
        if query:
            escaped = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            clauses.append("content LIKE ? ESCAPE '\\'")
            values.append(f"%{escaped}%")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        values.append(limit)
        with self.database.session() as connection:
            rows = connection.execute(
                "SELECT memory_id, content, category, source_conversation_id, created_at, updated_at "
                f"FROM memories {where} ORDER BY updated_at DESC LIMIT ?",
                values,
            ).fetchall()
        return [_memory(row) for row in rows]

    def create_memory(
        self,
        content: str,
        category: MemoryCategory,
        *,
        consent: bool,
        source_conversation_id: str | None = None,
    ) -> MemoryRecord:
        if not consent:
            raise PermissionError("Explicit user consent is required to save a long-term memory.")
        memory_id = str(uuid.uuid4())
        timestamp = _now()
        with self.database.session() as connection:
            connection.execute(
                "INSERT INTO memories "
                "(memory_id, content, category, source_conversation_id, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (memory_id, content, category, source_conversation_id, timestamp, timestamp),
            )
            row = connection.execute(
                "SELECT memory_id, content, category, source_conversation_id, created_at, updated_at "
                "FROM memories WHERE memory_id = ?",
                (memory_id,),
            ).fetchone()
        return _memory(row)

    def update_memory(self, memory_id: str, content: str, *, consent: bool) -> MemoryRecord | None:
        if not consent:
            raise PermissionError("Explicit user consent is required to update a long-term memory.")
        with self.database.session() as connection:
            result = connection.execute(
                "UPDATE memories SET content = ?, updated_at = ? WHERE memory_id = ?",
                (content, _now(), memory_id),
            )
            if result.rowcount == 0:
                return None
            row = connection.execute(
                "SELECT memory_id, content, category, source_conversation_id, created_at, updated_at "
                "FROM memories WHERE memory_id = ?",
                (memory_id,),
            ).fetchone()
        return _memory(row)

    def delete_memory(self, memory_id: str) -> bool:
        with self.database.session() as connection:
            result = connection.execute("DELETE FROM memories WHERE memory_id = ?", (memory_id,))
        return result.rowcount > 0
