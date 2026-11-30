from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

ToolHandler = Callable[[dict[str, Any]], Awaitable[Any]]


class ToolPermissionError(PermissionError):
    pass


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    tool_id: str
    name: str
    description: str
    handler: ToolHandler
    permissions: frozenset[str] = frozenset()
    requires_confirmation: bool = False


class ToolRegistry:
    """Explicit allow-list for tools; no shell or filesystem tool is enabled by default."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}
        self._agent_tools: dict[str, set[str]] = {}

    def register(self, definition: ToolDefinition, *, agent_ids: set[str]) -> None:
        if not definition.tool_id or definition.tool_id in self._tools:
            raise ValueError("Tool IDs must be unique and non-empty.")
        if not agent_ids:
            raise ValueError("A tool must be assigned to at least one agent.")
        self._tools[definition.tool_id] = definition
        for agent_id in agent_ids:
            self._agent_tools.setdefault(agent_id, set()).add(definition.tool_id)

    def ids_for_agent(self, agent_id: str) -> tuple[str, ...]:
        return tuple(sorted(self._agent_tools.get(agent_id, set())))

    async def execute(
        self,
        tool_id: str,
        *,
        agent_id: str,
        arguments: dict[str, Any],
        granted_permissions: set[str],
        user_approved: bool = False,
    ) -> Any:
        definition = self._tools.get(tool_id)
        if definition is None or tool_id not in self._agent_tools.get(agent_id, set()):
            raise ToolPermissionError("This tool is not available to the selected agent.")
        if not definition.permissions.issubset(granted_permissions):
            raise ToolPermissionError("The agent does not have the required tool permissions.")
        if definition.requires_confirmation and not user_approved:
            raise ToolPermissionError("User confirmation is required before this tool can run.")
        return await definition.handler(arguments)
