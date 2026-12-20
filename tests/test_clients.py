import pytest

from anthropic_client import AnthropicClient
from openai_client import OpenAIClient
from schemas import ChatMessage, ModelConfig
from tests.fakes import (
    FakeAnthropic,
    FakeOpenAI,
    anthropic,
    auth_error,
    connection_error,
    openai,
    rate_limit,
)

CONFIG = ModelConfig(model="test-model", temperature=0.5, max_tokens=50)
MESSAGES = [
    ChatMessage(role="system", content="Sé breve."),
    ChatMessage(role="user", content="¿Qué es la entropía?"),
]


def make_openai(outcomes, **kwargs):
    fake = FakeOpenAI(outcomes, **kwargs)
    return OpenAIClient(CONFIG, sdk_client=fake, base_backoff=0), fake


def make_anthropic(outcomes):
    fake = FakeAnthropic(outcomes)
    return AnthropicClient(CONFIG, sdk_client=fake, base_backoff=0), fake


async def collect(stream):
    return [token async for token in stream]


# --- OpenAI -------------------------------------------------------------


async def test_openai_generate_returns_full_text_and_sends_config():
    client, fake = make_openai(["medida del desorden"])

    response = await client.generate(MESSAGES)

    assert response.is_success
    assert response.content == "medida del desorden"
    assert fake.calls[0]["temperature"] == 0.5
    assert fake.calls[0]["max_tokens"] == 50
    assert fake.calls[0]["messages"][0] == {"role": "system", "content": "Sé breve."}


async def test_openai_stream_yields_tokens_and_skips_empty_chunks():
    client, fake = make_openai(["a b c"])

    tokens = await collect(client.stream(MESSAGES))

    assert tokens == ["a", "b", "c"]
    assert fake.calls[0]["stream"] is True


async def test_openai_generate_retries_rate_limit_then_succeeds():
    client, fake = make_openai([rate_limit(openai), connection_error(openai), "ok"])

    response = await client.generate(MESSAGES)

    assert response.content == "ok"
    assert len(fake.calls) == 3


async def test_openai_generate_returns_controlled_error_after_max_retries():
    client, fake = make_openai([rate_limit(openai)] * 3)

    response = await client.generate(MESSAGES)

    assert not response.is_success
    assert "RateLimitError" in response.error
    assert len(fake.calls) == 3


async def test_openai_auth_error_is_not_retried():
    client, fake = make_openai([auth_error(openai)])

    response = await client.generate(MESSAGES)

    assert "AuthenticationError" in response.error
    assert len(fake.calls) == 1


async def test_openai_stream_retries_before_first_token():
    client, fake = make_openai([connection_error(openai), "hola mundo"])

    tokens = await collect(client.stream(MESSAGES))

    assert tokens == ["hola", "mundo"]
    assert len(fake.calls) == 2


async def test_openai_stream_does_not_retry_after_tokens_were_sent():
    client, fake = make_openai(["hola mundo"], fail_mid_stream=connection_error(openai))

    tokens = await collect(client.stream(MESSAGES))

    assert tokens[:2] == ["hola", "mundo"]
    assert "APIConnectionError" in tokens[-1]
    assert len(fake.calls) == 1


async def test_openai_stream_returns_controlled_error_on_auth_failure():
    client, _ = make_openai([auth_error(openai)])

    tokens = await collect(client.stream(MESSAGES))

    assert len(tokens) == 1
    assert tokens[0].startswith("[Error openai: AuthenticationError]")


async def test_openai_stream_gives_up_after_max_retries():
    client, fake = make_openai([rate_limit(openai)] * 3)

    tokens = await collect(client.stream(MESSAGES))

    assert "RateLimitError" in tokens[0]
    assert len(fake.calls) == 3


# --- Anthropic ----------------------------------------------------------


async def test_anthropic_moves_system_prompt_out_of_messages():
    client, fake = make_anthropic(["ok"])

    await client.generate(MESSAGES)

    request = fake.calls[0]
    assert request["system"] == "Sé breve."
    assert request["messages"] == [{"role": "user", "content": "¿Qué es la entropía?"}]
    assert request["max_tokens"] == 50
    assert "temperature" not in request


async def test_anthropic_without_system_prompt_omits_system_field():
    client, fake = make_anthropic(["ok"])

    await client.generate(MESSAGES[1:])

    assert "system" not in fake.calls[0]


async def test_anthropic_stream_yields_tokens():
    client, _ = make_anthropic(["x y"])

    assert await collect(client.stream(MESSAGES)) == ["x", "y"]


async def test_anthropic_generate_handles_rate_limit():
    client, fake = make_anthropic([rate_limit(anthropic)] * 3)

    response = await client.generate(MESSAGES)

    assert "RateLimitError" in response.error
    assert len(fake.calls) == 3


async def test_anthropic_stream_handles_auth_error():
    client, _ = make_anthropic([auth_error(anthropic)])

    tokens = await collect(client.stream(MESSAGES))

    assert tokens[0].startswith("[Error anthropic: AuthenticationError]")


@pytest.mark.parametrize("client_cls", [OpenAIClient, AnthropicClient])
def test_clients_share_the_common_interface(client_cls):
    from base_client import BaseLLMClient

    assert issubclass(client_cls, BaseLLMClient)
