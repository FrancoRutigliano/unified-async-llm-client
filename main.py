"""Script de validación: pregunta en modo normal y en streaming."""

import asyncio
import logging
import sys

from dotenv import load_dotenv
from pydantic import ValidationError

from manager import AsyncLLMManager, ConfigurationError
from schemas import ChatMessage

QUESTION = "¿Qué es la entropía?"


async def run() -> int:
    load_dotenv()
    try:
        client = AsyncLLMManager().get_client()
    except (ConfigurationError, ValidationError, ValueError) as exc:
        print(f"Error de configuración: {exc}", file=sys.stderr)
        return 1

    messages = [
        ChatMessage(role="system", content="Respondé en español, en no más de 3 oraciones."),
        ChatMessage(role="user", content=QUESTION),
    ]
    print(f"Proveedor: {client.provider_name} · Modelo: {client.config.model}\n")

    print("=== Modo normal ===")
    response = await client.generate(messages)
    print(response.content if response.is_success else response.error)

    print("\n=== Modo streaming ===")
    async for token in client.stream(messages):
        print(token, end="", flush=True)
    print()
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    sys.exit(asyncio.run(run()))
