from __future__ import annotations

import os
import re


class CredentialStoreUnavailable(RuntimeError):
    """Raised when the operating system credential store is unavailable."""


class CredentialStore:
    SERVICE_NAME = "doctor-ai"

    @staticmethod
    def _environment_name(provider_id: str) -> str:
        normalized = re.sub(r"[^A-Za-z0-9]", "_", provider_id).upper()
        return f"DOCTOR_AI_PROVIDER_KEY_{normalized}"

    def get(self, provider_id: str) -> str | None:
        environment_value = os.environ.get(self._environment_name(provider_id))
        if environment_value:
            return environment_value
        try:
            import keyring

            return keyring.get_password(self.SERVICE_NAME, provider_id)
        except Exception as exc:
            raise CredentialStoreUnavailable(
                "The operating system credential store is unavailable. Configure a provider key in the OS vault or environment."
            ) from exc

    def set(self, provider_id: str, secret: str) -> None:
        try:
            import keyring

            keyring.set_password(self.SERVICE_NAME, provider_id, secret)
        except Exception as exc:
            raise CredentialStoreUnavailable(
                "The operating system credential store is unavailable; the credential was not saved."
            ) from exc

    def delete(self, provider_id: str) -> None:
        try:
            import keyring

            keyring.delete_password(self.SERVICE_NAME, provider_id)
        except Exception as exc:
            import keyring

            if isinstance(exc, keyring.errors.PasswordDeleteError):
                return
            raise CredentialStoreUnavailable("The credential could not be removed from the OS vault.") from exc
