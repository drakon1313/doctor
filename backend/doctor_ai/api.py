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
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from doctor_ai.database import SQLiteDatabase
from doctor_ai.memory import LocalMemoryStore, MemoryCategory
from doctor_ai.providers.base import LLMProvider
from doctor_ai.providers.ollama import OllamaProvider, OllamaUnavailable

MODEL_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")


class MessageInput(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=12_000)


class GenerationOptions(BaseModel):
    temperature: float = Field(default=0.7, ge=0, le=2)
    num_ctx: int = Field(default=8192, ge=256, le=32768)
    num_predict: int = Field(default=1024, ge=1, le=8192)


class ChatInput(BaseModel):
    model: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=12_000)
    history: list[MessageInput] = Field(default_factory=list, max_length=40)
    system_prompt: str = Field(default="", max_length=4_000)
    options: GenerationOptions = Field(default_factory=GenerationOptions)


class ChatOutput(BaseModel):
    model: str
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
) -> FastAPI:
    app = FastAPI(title="DOCTOR AI Local API", version="0.1.0", docs_url="/api/docs")
    app.state.provider = provider or OllamaProvider(
        base_url=os.getenv("DOCTOR_AI_OLLAMA_URL", "http://127.0.0.1:11434"),
        timeout=float(os.getenv("DOCTOR_AI_OLLAMA_TIMEOUT", "180")),
    )
    app.state.database = database or SQLiteDatabase()
    app.state.memory = LocalMemoryStore(app.state.database)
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

    @app.post("/api/chat", response_model=ChatOutput)
    async def chat(body: ChatInput, request: Request) -> ChatOutput:
        if not MODEL_NAME.fullmatch(body.model):
            raise HTTPException(status_code=422, detail="Invalid model name.")
        try:
            response = await request.app.state.provider.chat(
                body.model,
                build_messages(body),
                options=body.options.model_dump(),
            )
        except OllamaUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return ChatOutput(model=body.model, response=response)

    @app.post("/api/chat/stream")
    async def stream_chat(body: ChatInput, request: Request) -> StreamingResponse:
        if not MODEL_NAME.fullmatch(body.model):
            raise HTTPException(status_code=422, detail="Invalid model name.")
        provider_instance: LLMProvider = request.app.state.provider
        messages = build_messages(body)
        options = body.options.model_dump()

        async def events() -> AsyncIterator[str]:
            try:
                async for token in provider_instance.stream_chat(body.model, messages, options=options):
                    event = json.dumps({"type": "token", "text": token}, ensure_ascii=False)
                    yield f"data: {event}\n\n"
                yield 'data: {"type":"done"}\n\n'
            except OllamaUnavailable as exc:
                event = json.dumps({"type": "error", "message": str(exc)}, ensure_ascii=False)
                yield f"data: {event}\n\n"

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
