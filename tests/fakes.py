"""Dobles de prueba de los SDK, para testear sin red ni API keys."""

from types import SimpleNamespace

import anthropic
import openai

try:  # openai>=3 / anthropic>=2 usan httpx2
    import httpx2 as httpx
except ImportError:  # pragma: no cover
    import httpx

REQUEST = httpx.Request("POST", "https://api.test/v1")


def rate_limit(sdk) -> Exception:
    return sdk.RateLimitError("rate limited", response=httpx.Response(429, request=REQUEST), body=None)


def auth_error(sdk) -> Exception:
    return sdk.AuthenticationError("bad key", response=httpx.Response(401, request=REQUEST), body=None)


def connection_error(sdk) -> Exception:
    return sdk.APIConnectionError(request=REQUEST)


class _AsyncList:
    def __init__(self, items: list, fail_after: Exception | None = None) -> None:
        self._items = items
        self._fail_after = fail_after

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        for item in self._items:
            yield item
        if self._fail_after:
            raise self._fail_after


class FakeOpenAI:
    """Imita `AsyncOpenAI().chat.completions.create`. `outcomes` se consume en orden:
    una excepción se lanza; un str se devuelve como respuesta o como tokens."""

    def __init__(self, outcomes: list, fail_mid_stream: Exception | None = None) -> None:
        self._outcomes = list(outcomes)
        self._fail_mid_stream = fail_mid_stream
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        if kwargs.get("stream"):
            chunks = [SimpleNamespace(choices=[])] + [
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=t))])
                for t in outcome.split(" ")
            ]
            return _AsyncList(chunks, self._fail_mid_stream)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=outcome))])


class _FakeAnthropicStream:
    def __init__(self, outcome) -> None:
        self._outcome = outcome

    async def __aenter__(self):
        if isinstance(self._outcome, Exception):
            raise self._outcome
        return SimpleNamespace(text_stream=_AsyncList(self._outcome.split(" ")))

    async def __aexit__(self, *exc_info) -> bool:
        return False


class FakeAnthropic:
    """Imita `AsyncAnthropic().messages.create` y `.messages.stream`."""

    def __init__(self, outcomes: list) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict] = []
        self.messages = SimpleNamespace(create=self._create, stream=self._stream)

    async def _create(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=outcome)])

    def _stream(self, **kwargs):
        self.calls.append(kwargs)
        return _FakeAnthropicStream(self._outcomes.pop(0))


__all__ = ["FakeOpenAI", "FakeAnthropic", "rate_limit", "auth_error", "connection_error", "openai", "anthropic"]
