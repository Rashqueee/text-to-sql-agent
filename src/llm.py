"""Create the fixed Ollama configurations used across agent architectures."""

from __future__ import annotations

import json
import urllib.request

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_ollama import ChatOllama

from config import (
    MODEL_IDS,
    MODEL_MAX_OUTPUT_TOKENS,
    MODEL_NUM_CTX,
    MODEL_TEMPERATURE,
    MODEL_TIMEOUT_MS,
    required_env,
)


def warmup_model(model_id: str, timeout_seconds: float = 300.0) -> None:
    """Preload the selected model and allocate its 16K KV cache via a 1-token warmup call."""
    if model_id not in MODEL_IDS:
        raise ValueError(f"Unsupported research model: {model_id}")

    base_url = required_env("OLLAMA_BASE_URL").rstrip("/")
    payload = json.dumps({
        "model": model_id,
        "messages": [{"role": "user", "content": "Reply OK"}],
        "stream": False,
        "options": {"num_ctx": MODEL_NUM_CTX, "temperature": MODEL_TEMPERATURE, "num_predict": 1},
        "keep_alive": "30m",
    }).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url}/api/chat",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "ngrok-skip-browser-warning": "true",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
        response.read()


def create_model(model_id: str) -> BaseChatModel:
    """Create one of the three fixed research models through the Ollama endpoint."""
    if model_id not in MODEL_IDS:
        raise ValueError(f"Unsupported research model: {model_id}")

    base_url = required_env("OLLAMA_BASE_URL").rstrip("/")
    return ChatOllama(
        model=model_id,
        base_url=base_url,
        temperature=MODEL_TEMPERATURE,
        num_ctx=MODEL_NUM_CTX,
        num_predict=MODEL_MAX_OUTPUT_TOKENS,
        keep_alive="30m",
        client_kwargs={
            "headers": {"ngrok-skip-browser-warning": "true"},
            "timeout": MODEL_TIMEOUT_MS / 1000,
        },
    )
