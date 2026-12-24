# Unified Async LLM Client

Pre-entrega 1 · AI Engineering (Coderhouse).

Cliente asíncrono en Python 3.12 que expone **una sola interfaz** para OpenAI y Anthropic, con generación completa, streaming de tokens, validación con Pydantic y manejo de errores de red y rate limit.

## Estructura

| Archivo | Qué hace |
|---|---|
| `schemas.py` | Modelos de Pydantic: `ChatMessage` (role, content), `ModelConfig` (temperatura 0–2, `max_tokens` > 0) y `LLMResponse` (respuesta o error controlado). |
| `base_client.py` | `BaseLLMClient`, clase base abstracta con `async generate()` y `async stream()`. Acá vive la lógica común de reintentos y errores. |
| `openai_client.py` | `OpenAIClient`, usa `AsyncOpenAI`. |
| `anthropic_client.py` | `AnthropicClient`, usa `AsyncAnthropic`. |
| `manager.py` | `AsyncLLMManager`: lee `LLM_PROVIDER` del `.env` y devuelve el cliente que corresponde (versión ampliada del `LLMFactory`). |
| `main.py` | Script de validación: pregunta "¿Qué es la entropía?" en modo normal y en streaming. |
| `tests/` | Tests con pytest y SDKs falsos (no necesitan red ni API keys). |

## Cómo correrlo

Requiere Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # completá LLM_PROVIDER y la API key del proveedor elegido
python main.py
```

Con `uv`:

```bash
uv venv --python 3.12 && uv pip install -r requirements.txt
uv run python main.py
```

## Variables de entorno

| Variable | Obligatoria | Descripción |
|---|---|---|
| `LLM_PROVIDER` | sí | `openai` o `anthropic` |
| `OPENAI_API_KEY` | si usás OpenAI | API key de OpenAI |
| `ANTHROPIC_API_KEY` | si usás Anthropic | API key de Anthropic |
| `OPENAI_MODEL` | no | Por defecto `gpt-4o-mini` |
| `ANTHROPIC_MODEL` | no | Por defecto `claude-haiku-5-5` |
| `LLM_TEMPERATURE` | no | Entre 0 y 2 (por defecto 0.7) |
| `LLM_MAX_TOKENS` | no | Mayor que 0 (por defecto 512) |

Si falta la API key o `LLM_PROVIDER` no es válido, `main.py` muestra un mensaje claro y termina sin traceback. Si la temperatura o `max_tokens` están fuera de rango, Pydantic lo rechaza antes de llamar a la API.

## Uso desde código

```python
from manager import AsyncLLMManager
from schemas import ChatMessage

client = AsyncLLMManager().get_client()   # OpenAIClient o AnthropicClient
messages = [ChatMessage(role="user", content="¿Qué es la entropía?")]

response = await client.generate(messages)
print(response.content if response.is_success else response.error)

async for token in client.stream(messages):
    print(token, end="", flush=True)
```

## Decisiones de diseño

- **Todo es no bloqueante.** Solo se usan `AsyncOpenAI` y `AsyncAnthropic` con `await`; nunca el cliente síncrono dentro de una función `async`.
- **Streaming.** `stream()` es un generador asíncrono: hace `yield` dentro de un `async for` que recorre el stream del SDK.
- **Errores controlados.** `generate()` nunca lanza excepciones de la API: devuelve un `LLMResponse` con `error`. `stream()` emite un mensaje de error como último token.
- **Reintentos.** Los errores de red (`APIConnectionError`, incluye timeouts) y de rate limit (`RateLimitError`) se reintentan con backoff exponencial (1s, 2s), hasta 3 intentos en total. La cuota agotada también se reintenta, porque los SDKs la informan como `RateLimitError`. Una API key inválida no se reintenta. En streaming solo se reintenta si todavía no se envió ningún token, para no duplicar texto. Los reintentos internos de los SDKs están desactivados (`max_retries=0`) para que la política sea una sola y explícita.
- **Anthropic y el prompt de sistema.** Anthropic recibe el `system` aparte; `AnthropicClient` lo separa de los mensajes automáticamente.
- **Anthropic y la temperatura.** La Messages API actual (SDK `anthropic>=2`) ya no acepta `temperature`, así que `AnthropicClient` solo envía `max_tokens`. `ModelConfig` la sigue validando porque es parte de la interfaz común y OpenAI la usa.

## Tests

```bash
pip install -r requirements-dev.txt
pytest --cov=. --cov-report=term-missing
```

37 tests cubren validación de esquemas, generación, streaming, reintentos ante rate limit y fallas de red, errores no reintentables y la selección de proveedor.
