"""Cliente de Anthropic usando el SDK asíncrono (AsyncAnthropic)."""

from collections.abc import AsyncIterator

import anthropic
from anthropic import AsyncAnthropic

from base_client import BaseLLMClient
from schemas import ChatMessage, ModelConfig


class AnthropicClient(BaseLLMClient):
    provider_name = "anthropic"

    def __init__(
        self,
        config: ModelConfig,
        api_key: str | None = None,
        sdk_client: AsyncAnthropic | None = None,
        **kwargs,
    ) -> None:
        super().__init__(config, **kwargs)
        # max_retries=0: los reintentos los maneja BaseLLMClient.
        self._client = sdk_client or AsyncAnthropic(api_key=api_key, max_retries=0)

    def _build_request(self, messages: list[ChatMessage]) -> dict:
        """Anthropic recibe el prompt de sistema aparte, no como un mensaje más.

        Nota: la Messages API actual (SDK anthropic>=2) ya no acepta `temperature`,
        así que acá solo se usa `max_tokens`. `ModelConfig` lo sigue validando igual,
        porque OpenAI sí lo usa y la interfaz es común.
        """
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        chat = [m.model_dump() for m in messages if m.role != "system"]
        request = {
            "model": self.config.model,
            "messages": chat,
            "max_tokens": self.config.max_tokens,
        }
        return {**request, "system": system} if system else request

    async def _generate_text(self, messages: list[ChatMessage]) -> str:
        response = await self._client.messages.create(**self._build_request(messages))
        return "".join(block.text for block in response.content if block.type == "text")

    async def _stream_text(self, messages: list[ChatMessage]) -> AsyncIterator[str]:
        async with self._client.messages.stream(**self._build_request(messages)) as stream:
            async for token in stream.text_stream:
                yield token

    def _retryable_errors(self) -> tuple[type[Exception], ...]:
        return (anthropic.RateLimitError, anthropic.APIConnectionError)

    def _api_errors(self) -> tuple[type[Exception], ...]:
        return (anthropic.APIError,)
