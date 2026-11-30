from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import asdict
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from doctor_ai.agents import AgentExecutionRequest, AgentRegistry, BaseAgent
from doctor_ai.agents.base import PreparedAgentRun
from doctor_ai.database import SQLiteDatabase
from doctor_ai.events import TaskEventHub
from doctor_ai.memory import LocalMemoryStore, MemoryCategory
from doctor_ai.model_router import ModelRouter, ModelRoutingError
from doctor_ai.providers.base import LLMProvider
from doctor_ai.providers.credentials import CredentialStore, CredentialStoreUnavailable
from doctor_ai.providers.manager import MODEL_CAPABILITIES, ProviderManager
from doctor_ai.providers.ollama import OllamaProvider, OllamaUnavailable
from doctor_ai.providers.remote_base import ProviderUnavailable
from doctor_ai.tasks import TaskContext, TaskManager

MODEL_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")


class MessageInput(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=12_000)


class GenerationOptions(BaseModel):
    temperature: float = Field(default=0.7, ge=0, le=2)
    num_ctx: int = Field(default=8192, ge=256, le=32768)
    num_predict: int = Field(default=1024, ge=1, le=8192)


class ChatInput(BaseModel):
    agent_id: str = Field(default="general-assistant", min_length=1, max_length=63)
    model: str | None = Field(default=None, min_length=1, max_length=128)
    provider_id: str | None = Field(default=None, min_length=1, max_length=63)
    capability: str = "chat"
    automatic_routing: bool = False
    message: str = Field(min_length=1, max_length=12_000)
    history: list[MessageInput] = Field(default_factory=list, max_length=40)
    system_prompt: str = Field(default="", max_length=4_000)
    options: GenerationOptions | None = None


class ChatOutput(BaseModel):
    model: str
    provider_id: str = "ollama"
    agent_id: str = "general-assistant"
    response: str


class ConversationInput(BaseModel):
    title: str = Field(default="گفت‌وگوی تازه", min_length=1, max_length=200)
    category: MemoryCategory = "general"


class PersistedMessageInput(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str = Field(min_length=1, max_length=12_000)


class MemoryInput(BaseModel):
    content: str = Field(min_length=1, max_length=12_000)
    category: MemoryCategory = "general"
    consent: bool
    source_conversation_id: str | None = Field(default=None, max_length=36)


class MemoryUpdateInput(BaseModel):
    content: str = Field(min_length=1, max_length=12_000)
    consent: bool


class ProviderInput(BaseModel):
    provider_id: str = Field(min_length=1, max_length=63, pattern=r"^[a-z0-9](?:[a-z0-9-]{0,62})$")
    provider_type: Literal["ollama", "openai", "openai-compatible", "anthropic", "gemini"]
    display_name: str = Field(min_length=1, max_length=100)
    endpoint: str | None = Field(default=None, max_length=2_000)
    enabled: bool = True
    api_key: str | None = Field(default=None, min_length=1, max_length=4_096)


class ActiveModelInput(BaseModel):
    model_key: str = Field(min_length=1, max_length=256)


class ModelOptionsInput(BaseModel):
    model_key: str = Field(min_length=1, max_length=256)
    temperature: float | None = Field(default=None, ge=0, le=2)
    num_ctx: int | None = Field(default=None, ge=256, le=32_768)
    num_predict: int | None = Field(default=None, ge=1, le=8_192)


class RouteProfileInput(BaseModel):
    preferred_model_key: str | None = Field(default=None, max_length=256)
    fallback_model_key: str | None = Field(default=None, max_length=256)
    automatic: bool = True


class AgentConfigInput(BaseModel):
    enabled: bool | None = None
    model_id: str | None = Field(default=None, max_length=128, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")
    provider_id: str | None = Field(default=None, max_length=63, pattern=r"^[a-z0-9](?:[a-z0-9-]{0,62})$")
    automatic_routing: bool | None = None
    system_prompt: str | None = Field(default=None, max_length=8_000)


class TaskCreateInput(ChatInput):
    title: str = Field(default="Agent task", min_length=1, max_length=200)


def build_messages(body: ChatInput) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    if body.system_prompt.strip():
        messages.append({"role": "system", "content": body.system_prompt.strip()})
    messages.extend(item.model_dump() for item in body.history)
    messages.append({"role": "user", "content": body.message})
    return messages


def create_app(
    provider: LLMProvider | None = None,
    database: SQLiteDatabase | None = None,
    credential_store: CredentialStore | None = None,
) -> FastAPI:
    app = FastAPI(title="DOCTOR AI Local API", version="0.1.0", docs_url="/api/docs")
    app.state.provider = provider or OllamaProvider(
        base_url=os.getenv("DOCTOR_AI_OLLAMA_URL", "http://127.0.0.1:11434"),
        timeout=float(os.getenv("DOCTOR_AI_OLLAMA_TIMEOUT", "180")),
    )
    app.state.database = database or SQLiteDatabase()
    app.state.memory = LocalMemoryStore(app.state.database)
    app.state.provider_manager = ProviderManager(app.state.database, credentials=credential_store)
    app.state.model_router = ModelRouter(app.state.provider_manager, app.state.provider)
    app.state.agent_registry = AgentRegistry(app.state.model_router, database=app.state.database)
    app.state.task_events = TaskEventHub()
    app.state.task_manager = TaskManager(app.state.database, app.state.task_events)

    async def execute_agent_task(payload: dict[str, object], context: TaskContext) -> str:
        body = TaskCreateInput.model_validate(payload)
        agent = app.state.agent_registry.get(body.agent_id)
        if agent is None:
            raise ValueError("Requested agent is not registered.")
        request_data = AgentExecutionRequest(
            messages=build_messages(body),
            model_id=body.model,
            provider_id=body.provider_id,
            capability=body.capability,
            automatic_routing=body.automatic_routing,
            options=body.options.model_dump(exclude_unset=True, exclude_none=True) if body.options else None,
        )
        prepared = await agent.prepare(request_data)
        result = await agent.execute(prepared, context)
        return result.response

    app.state.task_manager.register_executor("agent_execution", execute_agent_task)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            origin.strip()
            for origin in os.getenv(
                "DOCTOR_AI_ALLOWED_ORIGINS",
                "http://localhost:3000,http://127.0.0.1:3000",
            ).split(",")
            if origin.strip()
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "DELETE"],
        allow_headers=["Content-Type"],
    )

    @app.exception_handler(RequestValidationError)
    async def redact_validation_input(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        errors = [
            {key: error[key] for key in ("type", "loc", "msg") if key in error}
            for error in exc.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": errors})

    @app.get("/api/health")
    async def health(request: Request) -> dict[str, object]:
        connected = await request.app.state.provider.health()
        return {
            "ok": True,
            "ollama": "connected" if connected else "disconnected",
        }

    @app.get("/api/models")
    async def models(request: Request) -> dict[str, list[dict[str, object]]]:
        try:
            return {"models": await request.app.state.provider.list_models()}
        except OllamaUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    def provider_payload(record: object) -> dict[str, object]:
        provider_record = asdict(record)
        definition = request_registry.definition(provider_record["provider_type"])
        provider_record["requires_api_key"] = bool(definition and definition.requires_api_key)
        provider_record["credential_configured"] = request_manager.credential_configured(
            provider_record["provider_id"]
        )
        return provider_record

    request_manager = app.state.provider_manager
    request_registry = request_manager.registry
    agent_registry = app.state.agent_registry

    @app.get("/api/agents")
    async def list_agents() -> dict[str, object]:
        return {"agents": agent_registry.list_agents()}

    @app.put("/api/agents/{agent_id}")
    async def update_agent(agent_id: str, body: AgentConfigInput) -> dict[str, object]:
        try:
            agent = agent_registry.update(
                agent_id,
                body.model_dump(exclude_unset=True),
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if agent is None:
            raise HTTPException(status_code=404, detail="Agent not found.")
        return {"agent": agent.public_info()}

    @app.get("/api/providers/types")
    async def provider_types() -> dict[str, object]:
        return {"providers": [asdict(definition) for definition in request_registry.definitions()]}

    @app.get("/api/providers")
    async def list_providers() -> dict[str, object]:
        return {"providers": [provider_payload(record) for record in request_manager.list_providers()]}

    @app.post("/api/providers", status_code=201)
    async def create_provider(body: ProviderInput) -> dict[str, object]:
        if request_manager.get_provider(body.provider_id):
            raise HTTPException(status_code=409, detail="Provider ID already exists.")
        try:
            record = request_manager.configure(
                body.provider_id, body.provider_type, body.display_name,
                body.endpoint, body.enabled, body.api_key,
            )
        except CredentialStoreUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"provider": provider_payload(record)}

    @app.put("/api/providers/{provider_id}")
    async def update_provider(provider_id: str, body: ProviderInput) -> dict[str, object]:
        if body.provider_id != provider_id:
            raise HTTPException(status_code=422, detail="Provider ID cannot be changed.")
        if request_manager.get_provider(provider_id) is None:
            raise HTTPException(status_code=404, detail="Provider not found.")
        try:
            record = request_manager.configure(
                body.provider_id, body.provider_type, body.display_name,
                body.endpoint, body.enabled, body.api_key,
            )
        except CredentialStoreUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"provider": provider_payload(record)}

    @app.delete("/api/providers/{provider_id}", status_code=204)
    async def delete_provider(provider_id: str) -> Response:
        try:
            deleted = request_manager.delete_provider(provider_id)
        except CredentialStoreUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail="Provider not found.")
        return Response(status_code=204)

    @app.post("/api/providers/{provider_id}/test")
    async def test_provider(provider_id: str) -> dict[str, object]:
        provider_record = request_manager.get_provider(provider_id)
        if provider_record is None:
            raise HTTPException(status_code=404, detail="Provider not found.")
        try:
            adapter = request_manager.adapter_for(provider_record)
            discovered = await adapter.list_models()
        except CredentialStoreUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (OllamaUnavailable, ProviderUnavailable) as exc:
            request_manager.set_status(provider_id, "error", str(exc))
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        saved_models = request_manager.save_model_catalog(provider_id, discovered)
        request_manager.set_status(provider_id, "connected")
        updated = request_manager.get_provider(provider_id)
        return {
            "provider": provider_payload(updated),
            "models": [asdict(model) for model in saved_models],
        }

    @app.get("/api/model-center")
    async def model_center() -> dict[str, object]:
        providers = request_manager.list_providers()
        active = request_manager.active_model()
        return {
            "provider_types": [asdict(definition) for definition in request_registry.definitions()],
            "providers": [provider_payload(record) for record in providers],
            "models": [asdict(model) for model in request_manager.list_models()],
            "active_model": asdict(active) if active else None,
            "routes": request_manager.list_route_profiles(),
        }

    @app.post("/api/model-center/active")
    async def set_active_model(body: ActiveModelInput) -> dict[str, object]:
        try:
            model = request_manager.set_active_model(body.model_key)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"model": asdict(model)}

    @app.put("/api/model-center/models/options")
    async def update_model_options(body: ModelOptionsInput) -> dict[str, object]:
        options = body.model_dump(exclude={"model_key"}, exclude_unset=True, exclude_none=True)
        try:
            model = request_manager.update_model_options(body.model_key, options)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if model is None:
            raise HTTPException(status_code=404, detail="Model not found.")
        return {"model": asdict(model)}

    @app.put("/api/model-center/routes/{capability}")
    async def set_route_profile(
        capability: str,
        body: RouteProfileInput,
    ) -> dict[str, object]:
        if capability not in MODEL_CAPABILITIES:
            raise HTTPException(status_code=422, detail="Unknown model capability.")
        try:
            profile = request_manager.set_route_profile(
                capability,
                body.preferred_model_key,
                body.fallback_model_key,
                body.automatic,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"route": profile}

    async def prepare_agent_request(body: ChatInput) -> tuple[BaseAgent, PreparedAgentRun]:
        if body.model is not None and not MODEL_NAME.fullmatch(body.model):
            raise HTTPException(status_code=422, detail="Invalid model name.")
        if body.capability not in MODEL_CAPABILITIES:
            raise HTTPException(status_code=422, detail="Unsupported model capability.")
        agent = agent_registry.get(body.agent_id)
        if agent is None:
            raise HTTPException(status_code=404, detail="Agent not found.")
        try:
            prepared = await agent.prepare(AgentExecutionRequest(
                messages=build_messages(body),
                model_id=body.model,
                provider_id=body.provider_id,
                capability=body.capability,
                automatic_routing=body.automatic_routing,
                options=body.options.model_dump(exclude_unset=True, exclude_none=True) if body.options else None,
            ))
        except ModelRoutingError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return agent, prepared

    @app.post("/api/chat", response_model=ChatOutput)
    async def chat(body: ChatInput, request: Request) -> ChatOutput:
        agent, prepared = await prepare_agent_request(body)
        target = prepared.target
        try:
            result = await agent.execute(prepared)
        except (OllamaUnavailable, ProviderUnavailable) as exc:
            if target.decision.provider_id != "ollama":
                request.app.state.provider_manager.set_status(target.decision.provider_id, "error", str(exc))
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return ChatOutput(
            model=result.model_id,
            provider_id=result.provider_id,
            agent_id=result.agent_id,
            response=result.response,
        )

    @app.post("/api/chat/stream")
    async def stream_chat(body: ChatInput, request: Request) -> StreamingResponse:
        agent, prepared = await prepare_agent_request(body)
        target = prepared.target

        async def events() -> AsyncIterator[str]:
            try:
                async for agent_event in agent.stream(prepared):
                    event = json.dumps(
                        {"type": agent_event.event_type, **agent_event.data},
                        ensure_ascii=False,
                    )
                    yield f"data: {event}\n\n"
            except (OllamaUnavailable, ProviderUnavailable) as exc:
                if target.decision.provider_id != "ollama":
                    request.app.state.provider_manager.set_status(target.decision.provider_id, "error", str(exc))
                event = json.dumps({"type": "error", "message": str(exc)}, ensure_ascii=False)
                yield f"data: {event}\n\n"

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/tasks")
    async def list_tasks(
        request: Request,
        limit: int = Query(default=100, ge=1, le=500),
    ) -> dict[str, object]:
        tasks = request.app.state.task_manager.list_tasks(limit)
        return {"tasks": [asdict(task) for task in tasks]}

    @app.post("/api/tasks", status_code=202)
    async def create_task(body: TaskCreateInput, request: Request) -> dict[str, object]:
        agent = agent_registry.get(body.agent_id)
        if agent is None:
            raise HTTPException(status_code=404, detail="Agent not found.")
        if not agent.enabled:
            raise HTTPException(status_code=409, detail="This agent is disabled.")
        if agent.availability != "ready":
            raise HTTPException(
                status_code=409,
                detail=agent.configuration_message or "This agent is not configured.",
            )
        try:
            task = request.app.state.task_manager.create_task(
                "agent_execution",
                body.title,
                body.model_dump(exclude={"title"}),
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"task": asdict(task)}

    @app.get("/api/tasks/{task_id}")
    async def get_task(task_id: str, request: Request) -> dict[str, object]:
        result = request.app.state.task_manager.get_task_with_logs(task_id)
        if result is None:
            raise HTTPException(status_code=404, detail="Task not found.")
        task, logs = result
        return {"task": asdict(task), "logs": [asdict(log) for log in logs]}

    @app.post("/api/tasks/{task_id}/cancel")
    async def cancel_task(task_id: str, request: Request) -> dict[str, object]:
        if not request.app.state.task_manager.cancel_task(task_id):
            task = request.app.state.task_manager.get_task(task_id)
            if task is None:
                raise HTTPException(status_code=404, detail="Task not found.")
            raise HTTPException(status_code=409, detail="Task is no longer cancellable.")
        task = request.app.state.task_manager.get_task(task_id)
        return {"task": asdict(task)}

    @app.get("/api/tasks/{task_id}/events")
    async def task_events(task_id: str, request: Request) -> StreamingResponse:
        task = request.app.state.task_manager.get_task(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="Task not found.")
        request.app.state.task_manager.ensure_terminal_event(task)
        raw_event_id = request.headers.get("last-event-id", request.query_params.get("after", "0"))
        try:
            after_event_id = max(0, int(raw_event_id))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="Invalid event cursor.") from exc
        if task.status in {"completed", "failed", "cancelled"}:
            after_event_id = 0

        async def events() -> AsyncIterator[str]:
            async for event in request.app.state.task_events.stream(task_id, after_event_id):
                if await request.is_disconnected():
                    break
                data = json.dumps(event["data"], ensure_ascii=False)
                yield f"id: {event['id']}\nevent: {event['type']}\ndata: {data}\n\n"

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/conversations")
    async def list_conversations(
        request: Request,
        limit: int = Query(default=100, ge=1, le=500),
    ) -> dict[str, object]:
        records = request.app.state.memory.list_conversations(limit=limit)
        return {"conversations": [asdict(record) for record in records]}

    @app.post("/api/conversations", status_code=201)
    async def create_conversation(body: ConversationInput, request: Request) -> dict[str, object]:
        record = request.app.state.memory.create_conversation(body.title, body.category)
        return {"conversation": asdict(record)}

    @app.get("/api/conversations/{conversation_id}")
    async def get_conversation(conversation_id: str, request: Request) -> dict[str, object]:
        result = request.app.state.memory.get_conversation(conversation_id)
        if result is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        conversation, messages = result
        return {
            "conversation": asdict(conversation),
            "messages": [asdict(message) for message in messages],
        }

    @app.post("/api/conversations/{conversation_id}/messages", status_code=201)
    async def add_conversation_message(
        conversation_id: str,
        body: PersistedMessageInput,
        request: Request,
    ) -> dict[str, object]:
        record = request.app.state.memory.add_message(conversation_id, body.role, body.content)
        if record is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        return {"message": asdict(record)}

    @app.delete("/api/conversations/{conversation_id}", status_code=204)
    async def delete_conversation(conversation_id: str, request: Request) -> Response:
        if not request.app.state.memory.delete_conversation(conversation_id):
            raise HTTPException(status_code=404, detail="Conversation not found.")
        return Response(status_code=204)

    @app.get("/api/memories")
    async def list_memories(
        request: Request,
        category: MemoryCategory | None = None,
        query: str | None = Query(default=None, max_length=200),
        limit: int = Query(default=200, ge=1, le=500),
    ) -> dict[str, object]:
        records = request.app.state.memory.list_memories(category, query, limit)
        return {"memories": [asdict(record) for record in records]}

    @app.post("/api/memories", status_code=201)
    async def create_memory(body: MemoryInput, request: Request) -> dict[str, object]:
        if not body.consent:
            raise HTTPException(status_code=403, detail="Confirm that you want to save this memory.")
        if body.source_conversation_id and request.app.state.memory.get_conversation(body.source_conversation_id) is None:
            raise HTTPException(status_code=422, detail="Source conversation not found.")
        try:
            record = request.app.state.memory.create_memory(
                body.content,
                body.category,
                consent=body.consent,
                source_conversation_id=body.source_conversation_id,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        return {"memory": asdict(record)}

    @app.put("/api/memories/{memory_id}")
    async def update_memory(
        memory_id: str,
        body: MemoryUpdateInput,
        request: Request,
    ) -> dict[str, object]:
        if not body.consent:
            raise HTTPException(status_code=403, detail="Confirm that you want to update this memory.")
        record = request.app.state.memory.update_memory(memory_id, body.content, consent=body.consent)
        if record is None:
            raise HTTPException(status_code=404, detail="Memory not found.")
        return {"memory": asdict(record)}

    @app.delete("/api/memories/{memory_id}", status_code=204)
    async def delete_memory(memory_id: str, request: Request) -> Response:
        if not request.app.state.memory.delete_memory(memory_id):
            raise HTTPException(status_code=404, detail="Memory not found.")
        return Response(status_code=204)

    @app.get("/api/database/backup")
    async def download_database_backup(request: Request) -> FileResponse:
        file_descriptor, temporary_path = tempfile.mkstemp(prefix="doctor-ai-backup-", suffix=".sqlite3")
        os.close(file_descriptor)
        Path(temporary_path).unlink(missing_ok=True)
        try:
            backup_path = request.app.state.database.backup(temporary_path)
        except (OSError, ValueError) as exc:
            Path(temporary_path).unlink(missing_ok=True)
            raise HTTPException(status_code=503, detail="A database backup could not be created.") from exc
        return FileResponse(
            backup_path,
            media_type="application/vnd.sqlite3",
            filename="doctor-ai-backup.sqlite3",
            background=BackgroundTask(os.unlink, str(backup_path)),
        )

    return app


app = create_app()
