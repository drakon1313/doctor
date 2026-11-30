from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from doctor_ai.database.models import ManagedModelRecord, ProviderConnectionRecord
from doctor_ai.providers.credentials import CredentialStoreUnavailable
from doctor_ai.providers.manager import ProviderManager
from doctor_ai.providers.ollama import OllamaProvider, OllamaUnavailable
from doctor_ai.providers.remote_base import ProviderUnavailable


class ModelRoutingError(RuntimeError):
    """Raised when no configured model can satisfy a request."""


@dataclass(frozen=True, slots=True)
class RoutingDecision:
    provider_id: str
    model_id: str
    capability: str
    automatic: bool
    fallback_used: bool = False


@dataclass(frozen=True, slots=True)
class RoutedModel:
    adapter: Any
    model_id: str
    decision: RoutingDecision
    options: dict[str, Any] = field(default_factory=dict)


class ModelRouter:
    def __init__(self, providers: ProviderManager, legacy_ollama: OllamaProvider) -> None:
        self.providers = providers
        self.legacy_ollama = legacy_ollama

    def _resolve_registered(
        self,
        model: ManagedModelRecord,
        capability: str = "chat",
        automatic: bool = True,
    ) -> RoutedModel:
        provider = self.providers.get_provider(model.provider_id)
        if provider is None:
            raise ModelRoutingError("The selected model's provider configuration was removed.")
        if not model.available:
            raise ModelRoutingError("The selected model is not currently available.")
        if not provider.enabled or provider.connection_status != "connected":
            raise ModelRoutingError("Test and enable the selected provider before using this model.")
        try:
            adapter = self.providers.adapter_for(provider)
        except (CredentialStoreUnavailable, PermissionError) as exc:
            raise ModelRoutingError(str(exc)) from exc
        return RoutedModel(
            adapter=adapter,
            model_id=model.model_id,
            decision=RoutingDecision(provider.provider_id, model.model_id, capability, automatic),
            options=model.options,
        )

    async def resolve(
        self,
        model_id: str | None,
        *,
        provider_id: str | None = None,
        capability: str = "chat",
        automatic: bool = False,
    ) -> RoutedModel:
        if automatic:
            profile = self.providers.get_route_profile(capability)
            if profile and profile.get("automatic"):
                for index, model_key in enumerate((profile.get("preferred_model_key"), profile.get("fallback_model_key"))):
                    if not model_key:
                        continue
                    candidate = self.providers.get_model(model_key)
                    if candidate is None or capability not in candidate.capabilities:
                        continue
                    try:
                        routed = self._resolve_registered(candidate, capability, automatic=True)
                        return RoutedModel(
                            routed.adapter,
                            routed.model_id,
                            RoutingDecision(
                                candidate.provider_id,
                                candidate.model_id,
                                capability,
                                True,
                                fallback_used=index == 1,
                            ),
                            routed.options,
                        )
                    except ModelRoutingError:
                        continue
            active = self.providers.active_model()
            if active and capability in active.capabilities:
                return self._resolve_registered(active, capability, automatic=True)
            raise ModelRoutingError(
                f"No tested and available model is configured for the '{capability}' capability."
            )

        if model_id:
            if provider_id is None:
                if capability != "chat":
                    raise ModelRoutingError(
                        f"Choose a provider explicitly for the '{capability}' capability."
                    )
                try:
                    local_models = await self.legacy_ollama.list_models()
                except OllamaUnavailable as exc:
                    raise ModelRoutingError(str(exc)) from exc
                if any(item.get("name") == model_id for item in local_models):
                    return RoutedModel(
                        self.legacy_ollama,
                        model_id,
                        RoutingDecision("ollama", model_id, capability, False),
                    )
                raise ModelRoutingError("Selected model was not found in Ollama. Install it and retry.")

            matches = self.providers.find_models(model_id, provider_id)
            eligible = next(
                (model for model in matches if model.available and capability in model.capabilities),
                None,
            )
            if eligible:
                routed = self._resolve_registered(eligible, capability, automatic=False)
                return RoutedModel(
                    routed.adapter,
                    routed.model_id,
                    RoutingDecision(eligible.provider_id, eligible.model_id, capability, False),
                    routed.options,
                )
            if matches:
                raise ModelRoutingError("The selected model does not support the requested capability.")
            if provider_id == "ollama" and capability == "chat":
                try:
                    local_models = await self.legacy_ollama.list_models()
                except OllamaUnavailable as exc:
                    raise ModelRoutingError(str(exc)) from exc
                if any(item.get("name") == model_id for item in local_models):
                    return RoutedModel(
                        self.legacy_ollama,
                        model_id,
                        RoutingDecision("ollama", model_id, capability, False),
                    )
            raise ModelRoutingError("The selected provider has no available model with this capability.")

        raise ModelRoutingError("Choose an available model or enable automatic model routing.")
