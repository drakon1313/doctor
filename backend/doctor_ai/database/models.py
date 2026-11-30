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
class ProviderConnectionRecord:
    provider_id: str
    provider_type: str
    display_name: str
    category: str
    endpoint: str
    enabled: bool
    connection_status: str
    last_error: str | None
    last_tested_at: str | None
    updated_at: str


@dataclass(frozen=True, slots=True)
class ManagedModelRecord:
    model_key: str
    provider_id: str
    model_id: str
    display_name: str
    capabilities: tuple[str, ...]
    available: bool
    is_active: bool
    options: dict[str, object]
    updated_at: str


@dataclass(frozen=True, slots=True)
class TaskRecord:
    task_id: str
    title: str
    task_type: str
    status: str
    progress: int
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    error: str | None = None
    result: str | None = None


@dataclass(frozen=True, slots=True)
class TaskLogRecord:
    log_id: str
    task_id: str
    message: str
    created_at: str
