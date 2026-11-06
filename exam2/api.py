"""Clients for API-based baselines (Azure OpenAI and Ollama)."""

from __future__ import annotations

import os

import requests


def azure_client():
    """Azure OpenAI client configured from environment variables.

    ``AZURE_OPENAI_API_KEY`` and ``AZURE_OPENAI_ENDPOINT`` are required;
    ``AZURE_OPENAI_API_VERSION`` defaults to ``2025-01-01-preview``.
    """
    from openai import AzureOpenAI

    key = os.environ.get("AZURE_OPENAI_API_KEY")
    endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT")
    if not key or not endpoint:
        raise SystemExit("Please set AZURE_OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT.")
    return AzureOpenAI(
        api_key=key,
        azure_endpoint=endpoint,
        api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2025-01-01-preview"),
    )


def is_content_filtered(err: Exception) -> bool:
    """Whether an Azure error was raised by the content management policy."""
    return "content management policy" in str(err).lower() or "content_filter" in str(err)


def ollama_generate(
    prompt: str,
    model: str,
    url: str = "http://localhost:11434",
    temperature: float | None = None,
    timeout: int = 600,
) -> str:
    """Single non-streaming completion from a local Ollama server."""
    payload = {"model": model, "prompt": prompt, "stream": False}
    if temperature is not None:
        payload["options"] = {"temperature": temperature}
    r = requests.post(f"{url.rstrip('/')}/api/generate", json=payload, timeout=timeout)
    r.raise_for_status()
    return r.json()["response"].strip()
