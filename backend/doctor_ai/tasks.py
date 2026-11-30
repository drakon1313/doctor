from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from typing import Any

from doctor_ai.database.models import TaskLogRecord, TaskRecord
from doctor_ai.database.session import SQLiteDatabase
from doctor_ai.events import TaskEventHub

TaskExecutor = Callable[[dict[str, Any], "TaskContext"], Awaitable[str | None]]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _task(row: Any) -> TaskRecord:
    return TaskRecord(
        task_id=row["task_id"],
        title=row["title"],
        task_type=row["task_type"],
        status=row["status"],
        progress=row["progress"],
        created_at=row["created_at"],
        started_at=row["started_at"],
        finished_at=row["finished_at"],
        error=row["error"],
        result=row["result"],
    )


def _log(row: Any) -> TaskLogRecord:
    return TaskLogRecord(
        log_id=row["log_id"],
        task_id=row["task_id"],
        message=row["message"],
        created_at=row["created_at"],
    )


class TaskContext:
    def __init__(self, manager: "TaskManager", task_id: str) -> None:
        self._manager = manager
        self.task_id = task_id

    async def report_progress(self, percent: int, message: str | None = None) -> None:
        self._manager.update_progress(self.task_id, percent)
        if message:
            self._manager.add_log(self.task_id, message)
        self._manager.publish_task(self.task_id)

    async def log(self, message: str) -> None:
        self._manager.add_log(self.task_id, message)
        self._manager.publish_task(self.task_id)

    def is_cancelled(self) -> bool:
        task = self._manager.get_task(self.task_id)
        return task is None or task.status == "cancelled"


class TaskManager:
    def __init__(self, database: SQLiteDatabase, events: TaskEventHub | None = None) -> None:
        self.database = database
        self.events = events or TaskEventHub()
        self._executors: dict[str, TaskExecutor] = {}
        self._jobs: dict[str, asyncio.Task[None]] = {}
        self._recovered = False

    def register_executor(self, task_type: str, executor: TaskExecutor) -> None:
        if not task_type or task_type in self._executors:
            raise ValueError("Task executor IDs must be unique and non-empty.")
        self._executors[task_type] = executor

    def recover_interrupted(self) -> None:
        if self._recovered:
            return
        timestamp = _now()
        interrupted_ids: list[str] = []
        with self.database.session() as connection:
            rows = connection.execute(
                "SELECT task_id FROM tasks WHERE status IN ('pending', 'running')"
            ).fetchall()
            for row in rows:
                task_id = row["task_id"]
                interrupted_ids.append(task_id)
                connection.execute(
                    "UPDATE tasks SET status = 'failed', progress = 0, finished_at = ?, "
                    "error = 'Task interrupted by application restart.' WHERE task_id = ?",
                    (timestamp, task_id),
                )
                connection.execute(
                    "INSERT INTO task_logs (log_id, task_id, message, created_at) VALUES (?, ?, ?, ?)",
                    (str(uuid.uuid4()), task_id, "Task stopped because the application restarted.", timestamp),
                )
        self._recovered = True
        for task_id in interrupted_ids:
            self.publish_task(task_id, terminal="failed")

    def create_task(self, task_type: str, title: str, payload: dict[str, Any]) -> TaskRecord:
        self.recover_interrupted()
        executor = self._executors.get(task_type)
        if executor is None:
            raise ValueError("No task executor is registered for this task type.")
        task_id = str(uuid.uuid4())
        timestamp = _now()
        with self.database.session() as connection:
            connection.execute(
                """INSERT INTO tasks
                    (task_id, title, status, progress, created_at, task_type)
                    VALUES (?, ?, 'pending', 0, ?, ?)""",
                (task_id, title, timestamp, task_type),
            )
        record = self.get_task(task_id)
        if record is None:
            raise RuntimeError("The task could not be loaded after creation.")
        self.events.publish(task_id, "created", {
            "task_id": record.task_id,
            "task_type": record.task_type,
            "title": record.title,
            "status": record.status,
            "progress": record.progress,
            "error": record.error,
            "result": record.result,
        })
        job = asyncio.create_task(self._run(task_id, payload, executor), name=f"doctor-ai-task-{task_id}")
        self._jobs[task_id] = job
        job.add_done_callback(lambda _job, current=task_id: self._jobs.pop(current, None))
        return record

    async def _run(self, task_id: str, payload: dict[str, Any], executor: TaskExecutor) -> None:
        task = self.get_task(task_id)
        if task is None or task.status != "pending":
            return
        timestamp = _now()
        with self.database.session() as connection:
            result = connection.execute(
                "UPDATE tasks SET status = 'running', started_at = ?, progress = 1 "
                "WHERE task_id = ? AND status = 'pending'",
                (timestamp, task_id),
            )
        if not result.rowcount:
            return
        self.add_log(task_id, "Task started.")
        self.publish_task(task_id)
        context = TaskContext(self, task_id)
        try:
            result = await executor(payload, context)
            task = self.get_task(task_id)
            if task is None or task.status == "cancelled":
                return
            finished = _now()
            with self.database.session() as connection:
                connection.execute(
                    "UPDATE tasks SET status = 'completed', progress = 100, finished_at = ?, "
                    "result = ?, error = NULL WHERE task_id = ?",
                    (finished, (result or "")[:100_000], task_id),
                )
            self.add_log(task_id, "Task completed.")
            self.publish_task(task_id, terminal="completed")
        except asyncio.CancelledError:
            self._mark_cancelled(task_id)
        except Exception:
            with self.database.session() as connection:
                connection.execute(
                    "UPDATE tasks SET status = 'failed', finished_at = ?, "
                    "error = 'Task execution failed. Check its configuration and retry.' WHERE task_id = ?",
                    (_now(), task_id),
                )
            self.add_log(task_id, "Task failed. Sensitive provider details were not included in the task log.")
            self.publish_task(task_id, terminal="failed")

    def _mark_cancelled(self, task_id: str) -> None:
        with self.database.session() as connection:
            result = connection.execute(
                "UPDATE tasks SET status = 'cancelled', finished_at = ?, "
                "error = NULL WHERE task_id = ? AND status IN ('pending', 'running')",
                (_now(), task_id),
            )
        if result.rowcount:
            self.add_log(task_id, "Task cancelled by user.")
            self.publish_task(task_id, terminal="cancelled")

    def update_progress(self, task_id: str, percent: int) -> None:
        bounded = max(0, min(99, int(percent)))
        with self.database.session() as connection:
            connection.execute(
                "UPDATE tasks SET progress = MAX(progress, ?) WHERE task_id = ? AND status = 'running'",
                (bounded, task_id),
            )

    def add_log(self, task_id: str, message: str) -> None:
        with self.database.session() as connection:
            connection.execute(
                "INSERT INTO task_logs (log_id, task_id, message, created_at) "
                "SELECT ?, task_id, ?, ? FROM tasks WHERE task_id = ?",
                (str(uuid.uuid4()), message[:2_000], _now(), task_id),
            )

    def get_task(self, task_id: str) -> TaskRecord | None:
        self.recover_interrupted()
        with self.database.session() as connection:
            row = connection.execute("SELECT * FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
        return _task(row) if row else None

    def get_task_with_logs(self, task_id: str) -> tuple[TaskRecord, list[TaskLogRecord]] | None:
        task = self.get_task(task_id)
        if task is None:
            return None
        with self.database.session() as connection:
            rows = connection.execute(
                "SELECT log_id, task_id, message, created_at FROM task_logs "
                "WHERE task_id = ? ORDER BY rowid",
                (task_id,),
            ).fetchall()
        return task, [_log(row) for row in rows]

    def list_tasks(self, limit: int = 100) -> list[TaskRecord]:
        self.recover_interrupted()
        with self.database.session() as connection:
            rows = connection.execute(
                "SELECT * FROM tasks ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [_task(row) for row in rows]

    def publish_task(self, task_id: str, terminal: str | None = None) -> None:
        task = self.get_task(task_id)
        if task is None:
            return
        event_type = terminal or "updated"
        self.events.publish(task_id, event_type, {
            "task_id": task.task_id,
            "task_type": task.task_type,
            "title": task.title,
            "status": task.status,
            "progress": task.progress,
            "error": task.error,
            "result": task.result if terminal == "completed" else None,
        })

    def ensure_terminal_event(self, task: TaskRecord) -> None:
        if task.status in {"completed", "failed", "cancelled"} and not self.events.has_terminal_event(task.task_id):
            self.publish_task(task.task_id, terminal=task.status)

    def cancel_task(self, task_id: str) -> bool:
        self.recover_interrupted()
        task = self.get_task(task_id)
        if task is None or task.status not in {"pending", "running"}:
            return False
        job = self._jobs.get(task_id)
        if job is not None:
            job.cancel()
        self._mark_cancelled(task_id)
        return True

    def shutdown(self) -> None:
        for task_id, job in tuple(self._jobs.items()):
            if not job.done():
                job.cancel()
                self._mark_cancelled(task_id)
