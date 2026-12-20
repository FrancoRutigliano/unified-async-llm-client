import pytest
from pydantic import ValidationError

from schemas import ChatMessage, LLMResponse, ModelConfig


def test_chat_message_accepts_valid_role():
    msg = ChatMessage(role="user", content="hola")
    assert msg.model_dump() == {"role": "user", "content": "hola"}


@pytest.mark.parametrize("role", ["admin", "", "USER"])
def test_chat_message_rejects_unknown_role(role):
    with pytest.raises(ValidationError):
        ChatMessage(role=role, content="hola")


def test_chat_message_rejects_empty_content():
    with pytest.raises(ValidationError):
        ChatMessage(role="user", content="")


@pytest.mark.parametrize("temperature", [0, 1.3, 2])
def test_model_config_accepts_temperature_in_range(temperature):
    assert ModelConfig(model="m", temperature=temperature).temperature == temperature


@pytest.mark.parametrize("temperature", [-0.1, 2.01])
def test_model_config_rejects_temperature_out_of_range(temperature):
    with pytest.raises(ValidationError):
        ModelConfig(model="m", temperature=temperature)


@pytest.mark.parametrize("max_tokens", [0, -5])
def test_model_config_rejects_non_positive_max_tokens(max_tokens):
    with pytest.raises(ValidationError):
        ModelConfig(model="m", max_tokens=max_tokens)


def test_models_are_immutable():
    config = ModelConfig(model="m")
    with pytest.raises(ValidationError):
        config.temperature = 1.0


def test_llm_response_success_flag():
    assert LLMResponse(provider="p", model="m", content="ok").is_success
    assert not LLMResponse(provider="p", model="m", error="x").is_success
