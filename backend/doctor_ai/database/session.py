from __future__ import annotations

import os
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


def default_database_path() -> Path:
    configured = os.environ.get("DOCTOR_AI_DATABASE_PATH")
    if configured:
        return Path(configured).expanduser()

    data_dir = os.environ.get("DOCTOR_AI_DATA_DIR")
    if data_dir:
        return Path(data_dir).expanduser() / "doctor-ai.sqlite3"

    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return base / "doctor-ai" / "doctor-ai.sqlite3"


_MIGRATIONS: tuple[tuple[int, tuple[str, ...]], ...] = (
    (
        1,
        (
            """CREATE TABLE IF NOT EXISTS conversations (
                conversation_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'general',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )""",
            """CREATE TABLE IF NOT EXISTS messages (
                message_id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL REFERENCES conversations(conversation_id) ON DELETE CASCADE,
                role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            )""",
            """CREATE TABLE IF NOT EXISTS memories (
                memory_id TEXT PRIMARY KEY,
                content TEXT NOT NULL,
                category TEXT NOT NULL CHECK (category IN ('general', 'medical', 'coding', 'research')),
                source_conversation_id TEXT REFERENCES conversations(conversation_id) ON DELETE SET NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )""",
            """CREATE TABLE IF NOT EXISTS tasks (
                task_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('pending', 'running', 'completed', 'failed', 'cancelled')),
                progress INTEGER NOT NULL DEFAULT 0 CHECK (progress BETWEEN 0 AND 100),
                created_at TEXT NOT NULL,
                started_at TEXT,
                finished_at TEXT,
                error TEXT
            )""",
            """CREATE TABLE IF NOT EXISTS task_logs (
                log_id TEXT PRIMARY KEY,
                task_id TEXT NOT NULL REFERENCES tasks(task_id) ON DELETE CASCADE,
                message TEXT NOT NULL,
                created_at TEXT NOT NULL
            )""",
            "CREATE INDEX IF NOT EXISTS idx_messages_conversation_created ON messages(conversation_id, created_at)",
            "CREATE INDEX IF NOT EXISTS idx_memories_category_updated ON memories(category, updated_at)",
            "CREATE INDEX IF NOT EXISTS idx_tasks_status_created ON tasks(status, created_at)",
        ),
    ),
    (
        2,
        (
            """CREATE TABLE IF NOT EXISTS providers (
                provider_id TEXT PRIMARY KEY,
                provider_type TEXT NOT NULL,
                display_name TEXT NOT NULL,
                category TEXT NOT NULL CHECK (category IN ('local', 'online', 'image', 'speech', 'embedding')),
                endpoint TEXT NOT NULL,
                enabled INTEGER NOT NULL DEFAULT 1 CHECK (enabled IN (0, 1)),
                connection_status TEXT NOT NULL DEFAULT 'not_configured',
                last_error TEXT,
                last_tested_at TEXT,
                updated_at TEXT NOT NULL
            )""",
            """CREATE TABLE IF NOT EXISTS managed_models (
                model_key TEXT PRIMARY KEY,
                provider_id TEXT NOT NULL REFERENCES providers(provider_id) ON DELETE CASCADE,
                model_id TEXT NOT NULL,
                display_name TEXT NOT NULL,
                capabilities TEXT NOT NULL DEFAULT '[]',
                available INTEGER NOT NULL DEFAULT 0 CHECK (available IN (0, 1)),
                is_active INTEGER NOT NULL DEFAULT 0 CHECK (is_active IN (0, 1)),
                options_json TEXT NOT NULL DEFAULT '{}',
                updated_at TEXT NOT NULL,
                UNIQUE (provider_id, model_id)
            )""",
            """CREATE TABLE IF NOT EXISTS route_profiles (
                capability TEXT PRIMARY KEY,
                preferred_model_key TEXT REFERENCES managed_models(model_key) ON DELETE SET NULL,
                fallback_model_key TEXT REFERENCES managed_models(model_key) ON DELETE SET NULL,
                automatic INTEGER NOT NULL DEFAULT 1 CHECK (automatic IN (0, 1)),
                updated_at TEXT NOT NULL
            )""",
            "CREATE INDEX IF NOT EXISTS idx_providers_status ON providers(enabled, connection_status)",
            "CREATE INDEX IF NOT EXISTS idx_models_provider_available ON managed_models(provider_id, available)",
        ),
    ),
    (
        3,
        (
            "ALTER TABLE tasks ADD COLUMN task_type TEXT NOT NULL DEFAULT 'agent_execution'",
            "ALTER TABLE tasks ADD COLUMN result TEXT",
        ),
    ),
    (
        4,
        (
            """CREATE TABLE IF NOT EXISTS agent_profiles (
                agent_id TEXT PRIMARY KEY,
                enabled INTEGER NOT NULL DEFAULT 1 CHECK (enabled IN (0, 1)),
                model_id TEXT,
                provider_id TEXT,
                automatic_routing INTEGER NOT NULL DEFAULT 1 CHECK (automatic_routing IN (0, 1)),
                system_prompt TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )""",
        ),
    ),
)


class SQLiteDatabase:
    """Small synchronous SQLite boundary with additive, versioned migrations."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path).expanduser() if path is not None else default_database_path()
        self._secure_default_directory = (
            path is None
            and not os.environ.get("DOCTOR_AI_DATABASE_PATH")
            and not os.environ.get("DOCTOR_AI_DATA_DIR")
        )
        self._initialized = False
        self._initialization_lock = threading.Lock()

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if self._secure_default_directory and os.name != "nt":
            self.path.parent.chmod(0o700)
        if os.name != "nt":
            try:
                file_descriptor = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
            except FileExistsError:
                pass
            else:
                os.close(file_descriptor)
        connection = sqlite3.connect(self.path, timeout=10, check_same_thread=False)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 10000")
        return connection

    def initialize(self) -> None:
        if self._initialized:
            return
        with self._initialization_lock:
            if self._initialized:
                return
            connection = self._connect()
            try:
                connection.execute("PRAGMA journal_mode = WAL")
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS schema_migrations "
                    "(version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)"
                )
                for version, statements in _MIGRATIONS:
                    connection.execute("BEGIN IMMEDIATE")
                    try:
                        applied = connection.execute(
                            "SELECT 1 FROM schema_migrations WHERE version = ?", (version,)
                        ).fetchone()
                        if not applied:
                            for statement in statements:
                                connection.execute(statement)
                            connection.execute(
                                "INSERT INTO schema_migrations (version, applied_at) "
                                "VALUES (?, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))",
                                (version,),
                            )
                        connection.commit()
                    except Exception:
                        connection.rollback()
                        raise
                self._initialized = True
            finally:
                connection.close()

    @contextmanager
    def session(self) -> Iterator[sqlite3.Connection]:
        self.initialize()
        connection = self._connect()
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def backup(self, destination: str | Path) -> Path:
        target = Path(destination).expanduser().resolve()
        source = self.path.resolve()
        if target == source:
            raise ValueError("The backup destination must differ from the active database.")
        if target.exists():
            raise FileExistsError(f"Backup destination already exists: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
        self.initialize()
        source_connection = self._connect()
        try:
            if os.name != "nt":
                file_descriptor = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
                os.close(file_descriptor)
            destination_connection = sqlite3.connect(temporary)
            try:
                source_connection.backup(destination_connection)
            finally:
                destination_connection.close()
            temporary.replace(target)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
        finally:
            source_connection.close()
        return target
