from __future__ import annotations

import asyncio
from collections import defaultdict, deque
from collections.abc import AsyncIterator
from typing import Any


_TERMINAL_EVENTS = {"completed", "failed", "cancelled"}


class TaskEventHub:
    """In-process task event fan-out with bounded replay for reconnecting clients."""

    def __init__(self, history_limit: int = 100, subscriber_limit: int = 100) -> None:
        self._history_limit = history_limit
        self._subscriber_limit = subscriber_limit
        self._sequences: dict[str, int] = defaultdict(int)
        self._history: dict[str, deque[dict[str, Any]]] = defaultdict(
            lambda: deque(maxlen=self._history_limit)
        )
        self._subscribers: dict[str, set[asyncio.Queue[dict[str, Any]]]] = defaultdict(set)

    def has_terminal_event(self, task_id: str) -> bool:
        history = self._history.get(task_id)
        return bool(history and history[-1]["type"] in _TERMINAL_EVENTS)

    def publish(self, task_id: str, event_type: str, data: dict[str, Any]) -> dict[str, Any]:
        self._sequences[task_id] += 1
        event = {"id": self._sequences[task_id], "type": event_type, "data": data}
        self._history[task_id].append(event)
        for queue in tuple(self._subscribers[task_id]):
            if queue.full():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            queue.put_nowait(event)
        return event

    async def stream(self, task_id: str, after_event_id: int = 0) -> AsyncIterator[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=self._subscriber_limit)
        self._subscribers[task_id].add(queue)
        last_event_id = max(0, after_event_id)
        try:
            for event in tuple(self._history[task_id]):
                if event["id"] <= last_event_id:
                    continue
                yield event
                last_event_id = event["id"]
                if event["type"] in _TERMINAL_EVENTS:
                    return
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15)
                except TimeoutError:
                    yield {"id": last_event_id, "type": "heartbeat", "data": {}}
                    continue
                if event["id"] <= last_event_id:
                    continue
                yield event
                last_event_id = event["id"]
                if event["type"] in _TERMINAL_EVENTS:
                    return
        finally:
            self._subscribers[task_id].discard(queue)
            if not self._subscribers[task_id]:
                self._subscribers.pop(task_id, None)
