import pytest
from pydantic import ValidationError

from anthropic_client import AnthropicClient
from manager import AsyncLLMManager, ConfigurationError
from openai_client import OpenAIClient


def test_returns_openai_client():
    client = AsyncLLMManager({"LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-test"}).get_client()

    assert isinstance(client, OpenAIClient)
    assert client.config.model == "gpt-4o-mini"


def test_returns_anthropic_client_and_is_case_insensitive():
    env = {"LLM_PROVIDER": " Anthropic ", "ANTHROPIC_API_KEY": "sk-ant-test", "ANTHROPIC_MODEL": "custom"}

    client = AsyncLLMManager(env).get_client()

    assert isinstance(client, AnthropicClient)
    assert client.config.model == "custom"


def test_reads_temperature_and_max_tokens_from_env():
    env = {"LLM_PROVIDER": "openai", "OPENAI_API_KEY": "k", "LLM_TEMPERATURE": "1.5", "LLM_MAX_TOKENS": "64"}

    config = AsyncLLMManager(env).get_client().config

    assert (config.temperature, config.max_tokens) == (1.5, 64)


@pytest.mark.parametrize("provider", ["", "gemini"])
def test_rejects_unknown_provider(provider):
    with pytest.raises(ConfigurationError, match="LLM_PROVIDER"):
        AsyncLLMManager({"LLM_PROVIDER": provider}).get_client()


def test_rejects_missing_api_key():
    with pytest.raises(ConfigurationError, match="OPENAI_API_KEY"):
        AsyncLLMManager({"LLM_PROVIDER": "openai"}).get_client()


def test_invalid_temperature_in_env_fails_validation():
    env = {"LLM_PROVIDER": "openai", "OPENAI_API_KEY": "k", "LLM_TEMPERATURE": "5"}

    with pytest.raises(ValidationError):
        AsyncLLMManager(env).get_client()
