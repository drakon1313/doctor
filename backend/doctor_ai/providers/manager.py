from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any

from doctor_ai.database.models import ManagedModelRecord, ProviderConnectionRecord
from doctor_ai.database.session import SQLiteDatabase
from doctor_ai.providers.credentials import CredentialStore
from doctor_ai.providers.registry import ProviderConfig, ProviderDefinition, ProviderRegistry

PROVIDER_ID_PATTERN = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,62})$")
MODEL_CAPABILITIES = frozenset({
    "chat", "streaming", "vision", "image_generation", "speech_to_text",
    "text_to_speech", "embeddings", "tools",
})


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _provider(row: Any) -> ProviderConnectionRecord:
    return ProviderConnectionRecord(
        provider_id=row["provider_id"],
        provider_type=row["provider_type"],
        display_name=row["display_name"],
        category=row["category"],
        endpoint=row["endpoint"],
        enabled=bool(row["enabled"]),
        connection_status=row["connection_status"],
        last_error=row["last_error"],
        last_tested_at=row["last_tested_at"],
        updated_at=row["updated_at"],
    )


def _model(row: Any) -> ManagedModelRecord:
    try:
        capabilities = json.loads(row["capabilities"])
        options = json.loads(row["options_json"])
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError("Stored model configuration is invalid.") from exc
    return ManagedModelRecord(
        model_key=row["model_key"],
        provider_id=row["provider_id"],
        model_id=row["model_id"],
        display_name=row["display_name"],
        capabilities=tuple(item for item in capabilities if isinstance(item, str)),
        available=bool(row["available"]),
        is_active=bool(row["is_active"]),
        options=options if isinstance(options, dict) else {},
        updated_at=row["updated_at"],
    )


class ProviderManager:
    def __init__(
        self,
        database: SQLiteDatabase,
        registry: ProviderRegistry | None = None,
        credentials: CredentialStore | None = None,
    ) -> None:
        self.database = database
        self.registry = registry or ProviderRegistry()
        self.credentials = credentials or CredentialStore()

    @staticmethod
    def validate_endpoint(provider_type: str, endpoint: str) -> None:
        from doctor_ai.providers.ollama import OllamaProvider
        from doctor_ai.providers.remote_base import RemoteProviderBase

        if provider_type == "ollama":
            OllamaProvider(base_url=endpoint)
        else:
            RemoteProviderBase(base_url=endpoint, api_key="validation-only")

    def configure(
        self,
        provider_id: str,
        provider_type: str,
        display_name: str,
        endpoint: str | None,
        enabled: bool,
        api_key: str | None,
    ) -> ProviderConnectionRecord:
        if not PROVIDER_ID_PATTERN.fullmatch(provider_id):
            raise ValueError("Provider IDs must use lowercase letters, digits, and hyphens.")
        definition = self.registry.definition(provider_type)
        if definition is None:
            raise ValueError("This provider adapter is not implemented.")
        resolved_endpoint = (endpoint or definition.default_endpoint).rstrip("/")
        self.validate_endpoint(provider_type, resolved_endpoint)
        if definition.requires_api_key and not (api_key or self.credential_configured(provider_id)):
            status = "not_configured"
        else:
            status = "untested" if enabled else "disabled"

        if api_key:
            self.credentials.set(provider_id, api_key)
        timestamp = _now()
        with self.database.session() as connection:
            connection.execute(
                """INSERT INTO providers
                    (provider_id, provider_type, display_name, category, endpoint, enabled,
                     connection_status, last_error, last_tested_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?)
                    ON CONFLICT(provider_id) DO UPDATE SET
                        provider_type = excluded.provider_type,
                        display_name = excluded.display_name,
                        category = excluded.category,
                        endpoint = excluded.endpoint,
                        enabled = excluded.enabled,
                        connection_status = excluded.connection_status,
                        last_error = NULL,
                        last_tested_at = NULL,
                        updated_at = excluded.updated_at""",
                (
                    provider_id, provider_type, display_name, definition.category, resolved_endpoint,
                    int(enabled), status, timestamp,
                ),
            )
        record = self.get_provider(provider_id)
        if record is None:
            raise RuntimeError("The provider configuration could not be read after saving.")
        return record

    def get_provider(self, provider_id: str) -> ProviderConnectionRecord | None:
        with self.database.session() as connection:
            row = connection.execute("SELECT * FROM providers WHERE provider_id = ?", (provider_id,)).fetchone()
        return _provider(row) if row else None

    def list_providers(self) -> list[ProviderConnectionRecord]:
        if self.get_provider("ollama") is None:
            import os

            self.configure(
                "ollama",
                "ollama",
                "Ollama",
                os.environ.get("DOCTOR_AI_OLLAMA_URL", "http://127.0.0.1:11434"),
                True,
                None,
            )
        with self.database.session() as connection:
            rows = connection.execute("SELECT * FROM providers ORDER BY display_name").fetchall()
        return [_provider(row) for row in rows]

    def credential_configured(self, provider_id: str) -> bool:
        try:
            return bool(self.credentials.get(provider_id))
        except Exception:
            return False

    def adapter_for(self, provider: ProviderConnectionRecord) -> object:
        definition = self.registry.definition(provider.provider_type)
        if definition is None:
            raise ValueError("No adapter is registered for this provider.")
        if not provider.enabled:
            raise PermissionError("This provider is disabled.")
        api_key = self.credentials.get(provider.provider_id)
        if definition.requires_api_key and not api_key:
            raise PermissionError("Configure this provider's API key before connecting.")
        return self.registry.create_adapter(
            ProviderConfig(
                provider_id=provider.provider_id,
                provider_type=provider.provider_type,
                display_name=provider.display_name,
                category=provider.category,
                endpoint=provider.endpoint,
                enabled=provider.enabled,
                connection_status=provider.connection_status,
            ),
            api_key,
        )

    def set_status(self, provider_id: str, status: str, error: str | None = None) -> None:
        timestamp = _now()
        with self.database.session() as connection:
            connection.execute(
                "UPDATE providers SET connection_status = ?, last_error = ?, last_tested_at = ?, updated_at = ? "
                "WHERE provider_id = ?",
                (status, error, timestamp, timestamp, provider_id),
            )

    def save_model_catalog(self, provider_id: str, models: list[dict[str, Any]]) -> list[ManagedModelRecord]:
        timestamp = _now()
        with self.database.session() as connection:
            connection.execute(
                "UPDATE managed_models SET available = 0, updated_at = ? WHERE provider_id = ?",
                (timestamp, provider_id),
            )
            for item in models:
                model_id = item.get("name")
                if not isinstance(model_id, str) or not model_id:
                    continue
                display_name = item.get("display_name", model_id)
                if not isinstance(display_name, str):
                    display_name = model_id
                raw_capabilities = item.get("capabilities", ["chat"])
                capabilities = sorted(
                    {capability for capability in raw_capabilities if capability in MODEL_CAPABILITIES}
                ) if isinstance(raw_capabilities, list) else ["chat"]
                model_key = f"{provider_id}:{model_id}"
                connection.execute(
                    """INSERT INTO managed_models
                        (model_key, provider_id, model_id, display_name, capabilities, available, is_active,
                         options_json, updated_at)
                        VALUES (?, ?, ?, ?, ?, 1, 0, '{}', ?)
                        ON CONFLICT(provider_id, model_id) DO UPDATE SET
                            display_name = excluded.display_name,
                            capabilities = excluded.capabilities,
                            available = 1,
                            updated_at = excluded.updated_at""",
                    (model_key, provider_id, model_id, display_name, json.dumps(capabilities), timestamp),
                )
            rows = connection.execute(
                "SELECT * FROM managed_models WHERE provider_id = ? ORDER BY display_name", (provider_id,)
            ).fetchall()
        return [_model(row) for row in rows]

    def list_models(self, available_only: bool = False) -> list[ManagedModelRecord]:
        query = "SELECT * FROM managed_models"
        if available_only:
            query += " WHERE available = 1"
        query += " ORDER BY display_name"
        with self.database.session() as connection:
            rows = connection.execute(query).fetchall()
        return [_model(row) for row in rows]

    def get_model(self, model_key: str) -> ManagedModelRecord | None:
        with self.database.session() as connection:
            row = connection.execute("SELECT * FROM managed_models WHERE model_key = ?", (model_key,)).fetchone()
        return _model(row) if row else None

    def find_models(self, model_id: str, provider_id: str | None = None) -> list[ManagedModelRecord]:
        with self.database.session() as connection:
            if provider_id:
                rows = connection.execute(
                    "SELECT * FROM managed_models WHERE model_id = ? AND provider_id = ?",
                    (model_id, provider_id),
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT * FROM managed_models WHERE model_id = ? ORDER BY is_active DESC",
                    (model_id,),
                ).fetchall()
        return [_model(row) for row in rows]

    def active_model(self) -> ManagedModelRecord | None:
        with self.database.session() as connection:
            row = connection.execute("SELECT * FROM managed_models WHERE is_active = 1 LIMIT 1").fetchone()
        return _model(row) if row else None

    def update_model_options(
        self,
        model_key: str,
        options: dict[str, int | float],
    ) -> ManagedModelRecord | None:
        allowed = {"temperature", "num_ctx", "num_predict"}
        if not options or set(options) - allowed:
            raise ValueError("Only temperature, context length, and output token limits can be configured.")
        current = self.get_model(model_key)
        if current is None:
            return None
        merged = {**current.options, **options}
        timestamp = _now()
        with self.database.session() as connection:
            connection.execute(
                "UPDATE managed_models SET options_json = ?, updated_at = ? WHERE model_key = ?",
                (json.dumps(merged), timestamp, model_key),
            )
        return self.get_model(model_key)

    def set_active_model(self, model_key: str) -> ManagedModelRecord:
        model = self.get_model(model_key)
        if model is None or not model.available:
            raise ValueError("Select a model discovered from an available provider.")
        provider = self.get_provider(model.provider_id)
        if provider is None or not provider.enabled or provider.connection_status != "connected":
            raise ValueError("Test and enable the model's provider before making it active.")
        timestamp = _now()
        with self.database.session() as connection:
            connection.execute("UPDATE managed_models SET is_active = 0")
            connection.execute(
                "UPDATE managed_models SET is_active = 1, updated_at = ? WHERE model_key = ?",
                (timestamp, model_key),
            )
        updated = self.get_model(model_key)
        if updated is None:
            raise RuntimeError("The active model could not be loaded.")
        return updated

    def set_route_profile(
        self,
        capability: str,
        preferred_model_key: str | None,
        fallback_model_key: str | None,
        automatic: bool,
    ) -> dict[str, Any]:
        if preferred_model_key:
            model = self.get_model(preferred_model_key)
            provider = self.get_provider(model.provider_id) if model else None
            if (
                not model or not model.available or capability not in model.capabilities
                or not provider or not provider.enabled or provider.connection_status != "connected"
            ):
                raise ValueError("The preferred model is unavailable or lacks the required capability.")
        if fallback_model_key:
            model = self.get_model(fallback_model_key)
            provider = self.get_provider(model.provider_id) if model else None
            if (
                not model or not model.available or capability not in model.capabilities
                or not provider or not provider.enabled or provider.connection_status != "connected"
            ):
                raise ValueError("The fallback model is unavailable or lacks the required capability.")
        timestamp = _now()
        with self.database.session() as connection:
            connection.execute(
                """INSERT INTO route_profiles
                    (capability, preferred_model_key, fallback_model_key, automatic, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(capability) DO UPDATE SET
                        preferred_model_key = excluded.preferred_model_key,
                        fallback_model_key = excluded.fallback_model_key,
                        automatic = excluded.automatic,
                        updated_at = excluded.updated_at""",
                (capability, preferred_model_key, fallback_model_key, int(automatic), timestamp),
            )
        return self.get_route_profile(capability) or {}

    def get_route_profile(self, capability: str) -> dict[str, Any] | None:
        with self.database.session() as connection:
            row = connection.execute("SELECT * FROM route_profiles WHERE capability = ?", (capability,)).fetchone()
        if row is None:
            return None
        return {
            "capability": row["capability"],
            "preferred_model_key": row["preferred_model_key"],
            "fallback_model_key": row["fallback_model_key"],
            "automatic": bool(row["automatic"]),
            "updated_at": row["updated_at"],
        }

    def list_route_profiles(self) -> list[dict[str, Any]]:
        with self.database.session() as connection:
            rows = connection.execute("SELECT * FROM route_profiles ORDER BY capability").fetchall()
        return [
            {
                "capability": row["capability"],
                "preferred_model_key": row["preferred_model_key"],
                "fallback_model_key": row["fallback_model_key"],
                "automatic": bool(row["automatic"]),
                "updated_at": row["updated_at"],
            }
            for row in rows
        ]

    def delete_provider(self, provider_id: str) -> bool:
        if self.get_provider(provider_id) is None:
            return False
        self.credentials.delete(provider_id)
        with self.database.session() as connection:
            result = connection.execute("DELETE FROM providers WHERE provider_id = ?", (provider_id,))
        return result.rowcount > 0
