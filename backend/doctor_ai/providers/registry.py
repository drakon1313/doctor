from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from doctor_ai.providers.anthropic import AnthropicProvider
from doctor_ai.providers.gemini import GeminiProvider
from doctor_ai.providers.ollama import OllamaProvider
from doctor_ai.providers.openai_compatible import OpenAICompatibleProvider


@dataclass(frozen=True, slots=True)
class ProviderDefinition:
    provider_type: str
    display_name: str
    category: str
    default_endpoint: str
    requires_api_key: bool
    capabilities: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ProviderConfig:
    provider_id: str
    provider_type: str
    display_name: str
    category: str
    endpoint: str
    enabled: bool
    connection_status: str


_DEFINITIONS = (
    ProviderDefinition("ollama", "Ollama", "local", "http://127.0.0.1:11434", False, ("chat", "streaming")),
    ProviderDefinition("openai", "OpenAI", "online", "https://api.openai.com/v1", True, ("chat", "streaming")),
    ProviderDefinition(
        "openai-compatible", "OpenAI-compatible API", "online", "", True,
        ("chat", "streaming"),
    ),
    ProviderDefinition("anthropic", "Anthropic", "online", "https://api.anthropic.com", True, ("chat", "streaming")),
    ProviderDefinition(
        "gemini", "Google Gemini", "online", "https://generativelanguage.googleapis.com/v1beta", True,
        ("chat", "streaming"),
    ),
)


class ProviderRegistry:
    """Explicit adapter catalog; unsupported provider families cannot appear connected."""

    def __init__(self) -> None:
        self._definitions = {definition.provider_type: definition for definition in _DEFINITIONS}
        self._factories: dict[str, Callable[..., object]] = {
            "ollama": lambda config, _key: OllamaProvider(base_url=config.endpoint),
            "openai": lambda config, key: OpenAICompatibleProvider(config.endpoint, key or ""),
            "openai-compatible": lambda config, key: OpenAICompatibleProvider(config.endpoint, key or ""),
            "anthropic": lambda config, key: AnthropicProvider(config.endpoint, key or ""),
            "gemini": lambda config, key: GeminiProvider(config.endpoint, key or ""),
        }

    def definitions(self) -> list[ProviderDefinition]:
        return list(self._definitions.values())

    def definition(self, provider_type: str) -> ProviderDefinition | None:
        return self._definitions.get(provider_type)

    def create_adapter(self, config: ProviderConfig, api_key: str | None) -> object:
        factory = self._factories.get(config.provider_type)
        if factory is None:
            raise ValueError("No adapter is registered for this provider type.")
        return factory(config, api_key)
