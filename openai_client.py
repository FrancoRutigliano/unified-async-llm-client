"""Cliente de OpenAI usando el SDK asíncrono (AsyncOpenAI)."""

from collections.abc import AsyncIterator

import openai
from openai import AsyncOpenAI

from base_client import BaseLLMClient
from schemas import ChatMessage, ModelConfig


class OpenAIClient(BaseLLMClient):
    provider_name = "openai"

    def __init__(
        self,
        config: ModelConfig,
        api_key: str | None = None,
        sdk_client: AsyncOpenAI | None = None,
        **kwargs,
    ) -> None:
        super().__init__(config, **kwargs)
        # max_retries=0: los reintentos los maneja BaseLLMClient.
        self._client = sdk_client or AsyncOpenAI(api_key=api_key, max_retries=0)

    def _to_payload(self, messages: list[ChatMessage]) -> list[dict]:
        return [m.model_dump() for m in messages]

    async def _generate_text(self, messages: list[ChatMessage]) -> str:
        response = await self._client.chat.completions.create(
            model=self.config.model,
            messages=self._to_payload(messages),
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )
        return response.choices[0].message.content or ""

    async def _stream_text(self, messages: list[ChatMessage]) -> AsyncIterator[str]:
        stream = await self._client.chat.completions.create(
            model=self.config.model,
            messages=self._to_payload(messages),
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            stream=True,
        )
        async for chunk in stream:
            if not chunk.choices:
                continue
            token = chunk.choices[0].delta.content
            if token:
                yield token

    def _retryable_errors(self) -> tuple[type[Exception], ...]:
        return (openai.RateLimitError, openai.APIConnectionError)

    def _api_errors(self) -> tuple[type[Exception], ...]:
        return (openai.APIError,)
