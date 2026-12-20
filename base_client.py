"""Clase base abstracta común a todos los proveedores."""

import asyncio
import logging
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import TypeVar

from schemas import ChatMessage, LLMResponse, ModelConfig

logger = logging.getLogger(__name__)

T = TypeVar("T")

MAX_RETRIES = 3
BASE_BACKOFF_SECONDS = 1.0


class BaseLLMClient(ABC):
    """Interfaz común: `generate()` devuelve la respuesta completa y
    `stream()` devuelve los tokens a medida que llegan.

    Cada proveedor declara qué excepciones del SDK son reintentables
    (red y rate limit) y cuáles son errores de la API en general.
    """

    provider_name: str = "base"

    def __init__(
        self,
        config: ModelConfig,
        max_retries: int = MAX_RETRIES,
        base_backoff: float = BASE_BACKOFF_SECONDS,
    ) -> None:
        self.config = config
        self.max_retries = max_retries
        self.base_backoff = base_backoff

    # --- Lo que implementa cada proveedor -------------------------------

    @abstractmethod
    async def _generate_text(self, messages: list[ChatMessage]) -> str:
        """Llama al SDK y devuelve el texto completo."""

    @abstractmethod
    def _stream_text(self, messages: list[ChatMessage]) -> AsyncIterator[str]:
        """Recorre el stream del SDK y va devolviendo tokens."""

    @abstractmethod
    def _retryable_errors(self) -> tuple[type[Exception], ...]:
        """Errores de red y rate limit, que vale la pena reintentar."""

    @abstractmethod
    def _api_errors(self) -> tuple[type[Exception], ...]:
        """Cualquier error del SDK (API key inválida, cuota, 4xx/5xx...)."""

    # --- API pública -----------------------------------------------------

    async def generate(self, messages: list[ChatMessage]) -> LLMResponse:
        """Devuelve la respuesta completa. Nunca lanza: si falla, `error` tiene el motivo."""
        try:
            text = await self._with_retry(lambda: self._generate_text(messages))
        except self._api_errors() as exc:
            return self._error_response(exc)
        return LLMResponse(provider=self.provider_name, model=self.config.model, content=text)

    async def stream(self, messages: list[ChatMessage]) -> AsyncIterator[str]:
        """Generador asíncrono de tokens. Si falla, emite un mensaje de error controlado."""
        for attempt in range(1, self.max_retries + 1):
            has_yielded = False
            try:
                async for token in self._stream_text(messages):
                    has_yielded = True
                    yield token
                return
            except self._retryable_errors() as exc:
                # Si ya mandamos tokens no reintentamos: duplicaríamos texto.
                if has_yielded or attempt == self.max_retries:
                    yield self._error_message(exc)
                    return
                await self._backoff(attempt, exc)
            except self._api_errors() as exc:
                yield self._error_message(exc)
                return

    # --- Helpers -----------------------------------------------------------

    async def _with_retry(self, call: Callable[[], Awaitable[T]]) -> T:
        for attempt in range(1, self.max_retries + 1):
            try:
                return await call()
            except self._retryable_errors() as exc:
                if attempt == self.max_retries:
                    raise
                await self._backoff(attempt, exc)
        raise RuntimeError("unreachable")  # pragma: no cover

    async def _backoff(self, attempt: int, exc: Exception) -> None:
        delay = self.base_backoff * 2 ** (attempt - 1)
        logger.warning(
            "%s: intento %d/%d falló (%s). Reintentando en %.1fs",
            self.provider_name, attempt, self.max_retries, type(exc).__name__, delay,
        )
        await asyncio.sleep(delay)

    def _error_message(self, exc: Exception) -> str:
        logger.error("%s: error de la API: %r", self.provider_name, exc)
        return f"[Error {self.provider_name}: {type(exc).__name__}] No se pudo obtener respuesta del modelo."

    def _error_response(self, exc: Exception) -> LLMResponse:
        return LLMResponse(
            provider=self.provider_name,
            model=self.config.model,
            error=self._error_message(exc),
        )
