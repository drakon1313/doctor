from __future__ import annotations

from abc import ABC
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from doctor_ai.model_router import ModelRouter, RoutedModel
from doctor_ai.tasks import TaskContext
from doctor_ai.tools import ToolRegistry


@dataclass(frozen=True, slots=True)
class AgentExecutionRequest:
    messages: list[dict[str, str]]
    model_id: str | None = None
    provider_id: str | None = None
    capability: str = "chat"
    automatic_routing: bool = False
    options: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class PreparedAgentRun:
    agent_id: str
    target: RoutedModel
    messages: list[dict[str, str]]
    options: dict[str, Any]


@dataclass(frozen=True, slots=True)
class AgentEvent:
    event_type: str
    data: dict[str, Any]


@dataclass(frozen=True, slots=True)
class AgentResult:
    agent_id: str
    provider_id: str
    model_id: str
    response: str


class BaseAgent(ABC):
    agent_id: str
    name: str
    description: str
    system_prompt: str
    required_capabilities: tuple[str, ...] = ("chat",)
    required_permissions: tuple[str, ...] = ()
    availability = "ready"
    configuration_message = ""

    def __init__(self, router: ModelRouter, tools: ToolRegistry | None = None) -> None:
        self.router = router
        self.tools = tools or ToolRegistry()
        self.enabled = True
        self.model_id: str | None = None
        self.provider_id: str | None = None
        self.automatic_routing = True

    def public_info(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "name": self.name,
            "description": self.description,
            "availability": self.availability,
            "configuration_message": self.configuration_message,
            "required_capabilities": list(self.required_capabilities),
            "required_permissions": list(self.required_permissions),
            "tool_ids": list(self.tools.ids_for_agent(self.agent_id)),
            "enabled": self.enabled,
            "model_id": self.model_id,
            "provider_id": self.provider_id,
            "automatic_routing": self.automatic_routing,
            "system_prompt": self.system_prompt,
        }

    async def prepare(self, request: AgentExecutionRequest) -> PreparedAgentRun:
        if not self.enabled:
            raise PermissionError("This agent is disabled.")
        if self.availability != "ready":
            raise PermissionError(self.configuration_message or "This agent is not configured.")
        if request.capability not in self.required_capabilities:
            raise ValueError("The selected agent does not support this capability.")
        model_id = request.model_id if request.model_id is not None else self.model_id
        provider_id = request.provider_id if request.provider_id is not None else self.provider_id
        automatic = request.automatic_routing or (model_id is None and self.automatic_routing)
        target = await self.router.resolve(
            model_id,
            provider_id=provider_id,
            capability=request.capability,
            automatic=automatic,
        )
        messages = list(request.messages)
        if messages and messages[0].get("role") == "system":
            messages[0] = {
                "role": "system",
                "content": f"{self.system_prompt}\n\n{messages[0]['content']}",
            }
        else:
            messages.insert(0, {"role": "system", "content": self.system_prompt})
        return PreparedAgentRun(
            agent_id=self.agent_id,
            target=target,
            messages=messages,
            options={**target.options, **(request.options or {})},
        )

    async def stream(
        self,
        prepared: PreparedAgentRun,
        task_context: TaskContext | None = None,
    ) -> AsyncIterator[AgentEvent]:
        decision = prepared.target.decision
        yield AgentEvent("route", {
            "agent_id": self.agent_id,
            "provider_id": decision.provider_id,
            "model": prepared.target.model_id,
            "capability": decision.capability,
            "automatic": decision.automatic,
            "fallback_used": decision.fallback_used,
        })
        if task_context:
            await task_context.report_progress(20, "Model route selected; generation started.")
        async for token in prepared.target.adapter.stream_chat(
            prepared.target.model_id,
            prepared.messages,
            options=prepared.options,
        ):
            yield AgentEvent("token", {"text": token})
        yield AgentEvent("done", {
            "agent_id": self.agent_id,
            "provider_id": decision.provider_id,
            "model": prepared.target.model_id,
        })

    async def invoke_tool(
        self,
        tool_id: str,
        arguments: dict[str, Any],
        *,
        granted_permissions: set[str],
        user_approved: bool = False,
    ) -> Any:
        return await self.tools.execute(
            tool_id,
            agent_id=self.agent_id,
            arguments=arguments,
            granted_permissions=granted_permissions,
            user_approved=user_approved,
        )

    async def execute(
        self,
        prepared: PreparedAgentRun,
        task_context: TaskContext | None = None,
    ) -> AgentResult:
        if task_context:
            await task_context.report_progress(20, "Model route selected; generation started.")
        response = await prepared.target.adapter.chat(
            prepared.target.model_id,
            prepared.messages,
            options=prepared.options,
        )
        if task_context:
            await task_context.report_progress(90, "Model response received.")
        return AgentResult(
            agent_id=self.agent_id,
            provider_id=prepared.target.decision.provider_id,
            model_id=prepared.target.model_id,
            response=response,
        )
