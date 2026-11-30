from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ConversationRecord:
    conversation_id: str
    title: str
    category: str
    created_at: str
    updated_at: str


@dataclass(frozen=True, slots=True)
class MessageRecord:
    message_id: str
    conversation_id: str
    role: str
    content: str
    created_at: str


@dataclass(frozen=True, slots=True)
class MemoryRecord:
    memory_id: str
    content: str
    category: str
    source_conversation_id: str | None
    created_at: str
    updated_at: str


@dataclass(frozen=True, slots=True)
class TaskRecord:
    task_id: str
    title: str
    status: str
    progress: int
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    error: str | None = None
