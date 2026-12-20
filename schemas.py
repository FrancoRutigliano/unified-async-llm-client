"""Modelos de Pydantic para los mensajes, la configuración y las respuestas."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Role = Literal["system", "user", "assistant"]


class ChatMessage(BaseModel):
    """Un mensaje de la conversación."""

    model_config = ConfigDict(frozen=True)

    role: Role
    content: str = Field(min_length=1)


class ModelConfig(BaseModel):
    """Parámetros del modelo, validados antes de llamar a la API."""

    model_config = ConfigDict(frozen=True)

    model: str = Field(min_length=1)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, gt=0)


class LLMResponse(BaseModel):
    """Respuesta controlada: nunca lanza excepción, informa el error en `error`."""

    model_config = ConfigDict(frozen=True)

    provider: str
    model: str
    content: str = ""
    error: str | None = None

    @property
    def is_success(self) -> bool:
        return self.error is None
