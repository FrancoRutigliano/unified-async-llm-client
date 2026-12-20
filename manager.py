"""AsyncLLMManager: elige el proveedor según LLM_PROVIDER (versión ampliada del LLMFactory)."""

import os
from collections.abc import Mapping

from anthropic_client import AnthropicClient
from base_client import BaseLLMClient
from openai_client import OpenAIClient
from schemas import ModelConfig

PROVIDERS: dict[str, tuple[type[BaseLLMClient], str, str, str]] = {
    # proveedor: (clase, variable de API key, variable de modelo, modelo por defecto)
    "openai": (OpenAIClient, "OPENAI_API_KEY", "OPENAI_MODEL", "gpt-4o-mini"),
    "anthropic": (AnthropicClient, "ANTHROPIC_API_KEY", "ANTHROPIC_MODEL", "claude-haiku-5-5"),
}

DEFAULT_TEMPERATURE = 0.7
DEFAULT_MAX_TOKENS = 512


class ConfigurationError(ValueError):
    """Falta o es inválida alguna variable de entorno."""


class AsyncLLMManager:
    """Lee la configuración del entorno y devuelve el cliente que corresponde."""

    def __init__(self, env: Mapping[str, str] | None = None) -> None:
        self._env = env if env is not None else os.environ

    @property
    def provider(self) -> str:
        provider = self._env.get("LLM_PROVIDER", "").strip().lower()
        if provider not in PROVIDERS:
            valid = ", ".join(PROVIDERS)
            raise ConfigurationError(
                f"LLM_PROVIDER='{provider}' no es válido. Opciones: {valid}."
            )
        return provider

    def build_config(self) -> ModelConfig:
        _, _, model_var, default_model = PROVIDERS[self.provider]
        return ModelConfig(
            model=self._env.get(model_var, default_model),
            temperature=float(self._env.get("LLM_TEMPERATURE", DEFAULT_TEMPERATURE)),
            max_tokens=int(self._env.get("LLM_MAX_TOKENS", DEFAULT_MAX_TOKENS)),
        )

    def get_client(self) -> BaseLLMClient:
        client_cls, key_var, _, _ = PROVIDERS[self.provider]
        api_key = self._env.get(key_var, "").strip()
        if not api_key:
            raise ConfigurationError(f"Falta {key_var} en el .env para usar '{self.provider}'.")
        return client_cls(config=self.build_config(), api_key=api_key)
