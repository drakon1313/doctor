from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from doctor_ai.agents.base import BaseAgent
from doctor_ai.agents.general import GeneralAssistantAgent
from doctor_ai.agents.specialized import (
    CodingAgent,
    ComputerControlAgent,
    DocumentAgent,
    ImageGenerationAgent,
    MedicalKnowledgeAgent,
    ResearchAgent,
    VisionAgent,
    VoiceAgent,
)
from doctor_ai.database.session import SQLiteDatabase
from doctor_ai.model_router import ModelRouter
from doctor_ai.tools import ToolRegistry


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class AgentRegistry:
    def __init__(
        self,
        router: ModelRouter,
        tools: ToolRegistry | None = None,
        database: SQLiteDatabase | None = None,
    ) -> None:
        self.database = database
        self._agents: dict[str, BaseAgent] = {}
        self._loaded: set[str] = set()
        for agent_type in (
            GeneralAssistantAgent,
            MedicalKnowledgeAgent,
            CodingAgent,
            ResearchAgent,
            ComputerControlAgent,
            DocumentAgent,
            VoiceAgent,
            VisionAgent,
            ImageGenerationAgent,
        ):
            self.register(agent_type(router, tools))

    def register(self, agent: BaseAgent) -> None:
        if not agent.agent_id or agent.agent_id in self._agents:
            raise ValueError("Agent IDs must be unique and non-empty.")
        self._agents[agent.agent_id] = agent

    def _load(self, agent: BaseAgent) -> None:
        if agent.agent_id in self._loaded:
            return
        self._loaded.add(agent.agent_id)
        if self.database is None:
            return
        with self.database.session() as connection:
            row = connection.execute(
                "SELECT * FROM agent_profiles WHERE agent_id = ?", (agent.agent_id,)
            ).fetchone()
        if row is None:
            return
        agent.enabled = bool(row["enabled"])
        agent.model_id = row["model_id"]
        agent.provider_id = row["provider_id"]
        agent.automatic_routing = bool(row["automatic_routing"])
        agent.system_prompt = row["system_prompt"]

    def get(self, agent_id: str) -> BaseAgent | None:
        agent = self._agents.get(agent_id)
        if agent is not None:
            self._load(agent)
        return agent

    def update(self, agent_id: str, updates: dict[str, Any]) -> BaseAgent | None:
        agent = self.get(agent_id)
        if agent is None:
            return None
        allowed = {"enabled", "model_id", "provider_id", "automatic_routing", "system_prompt"}
        if set(updates) - allowed:
            raise ValueError("Unsupported agent configuration field.")
        for field in allowed & updates.keys():
            value = updates[field]
            if field == "enabled" and value is not None:
                agent.enabled = bool(value)
            elif field == "model_id":
                agent.model_id = value
            elif field == "provider_id":
                agent.provider_id = value
            elif field == "automatic_routing" and value is not None:
                agent.automatic_routing = bool(value)
            elif field == "system_prompt" and value is not None:
                agent.system_prompt = value
        if self.database is not None:
            with self.database.session() as connection:
                connection.execute(
                    """INSERT INTO agent_profiles
                        (agent_id, enabled, model_id, provider_id, automatic_routing, system_prompt, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(agent_id) DO UPDATE SET
                            enabled = excluded.enabled,
                            model_id = excluded.model_id,
                            provider_id = excluded.provider_id,
                            automatic_routing = excluded.automatic_routing,
                            system_prompt = excluded.system_prompt,
                            updated_at = excluded.updated_at""",
                    (
                        agent.agent_id, int(agent.enabled), agent.model_id, agent.provider_id,
                        int(agent.automatic_routing), agent.system_prompt, _now(),
                    ),
                )
        return agent

    def set_enabled(self, agent_id: str, enabled: bool) -> bool:
        return self.update(agent_id, {"enabled": enabled}) is not None

    def list_agents(self) -> list[dict[str, object]]:
        return [self.get(agent_id).public_info() for agent_id in self._agents]
