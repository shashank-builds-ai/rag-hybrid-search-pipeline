"""Optional external providers, keyed only from the environment.

Both adapters speak the widely implemented OpenAI-style HTTP JSON shapes
(``/embeddings`` and ``/chat/completions``) over the standard library, so
the offline default carries no extra dependency. The transport is
injectable, which is how the test suite exercises these adapters with a
fake in-process transport -- no network, no real key, ever.

Nothing here is required: without the environment variables set, the
pipeline runs entirely on the local embedder and extractive answerer.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Callable

# (url, headers, payload) -> decoded JSON response
Transport = Callable[[str, dict[str, str], dict[str, object]], dict[str, object]]


class ProviderError(RuntimeError):
    pass


def urllib_transport(
    url: str, headers: dict[str, str], payload: dict[str, object]
) -> dict[str, object]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:  # network, DNS, HTTP status
        raise ProviderError(f"provider request to {url} failed: {exc}") from exc


def _required_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise ProviderError(f"{name} is not set; the external provider is optional")
    return value


class ExternalEmbedder:
    """Embeddings from an OpenAI-style ``/embeddings`` endpoint.

    Environment: ``RAG_EMBEDDING_API_KEY`` (required),
    ``RAG_EMBEDDING_MODEL`` (required),
    ``RAG_EMBEDDING_BASE_URL`` (default ``https://api.openai.com/v1``).
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        transport: Transport = urllib_transport,
    ) -> None:
        self._api_key = api_key or _required_env("RAG_EMBEDDING_API_KEY")
        self.model = model or _required_env("RAG_EMBEDDING_MODEL")
        self.base_url = (
            base_url or os.environ.get("RAG_EMBEDDING_BASE_URL", "https://api.openai.com/v1")
        ).rstrip("/")
        self._transport = transport

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        response = self._transport(
            f"{self.base_url}/embeddings",
            {"Authorization": f"Bearer {self._api_key}"},
            {"model": self.model, "input": texts},
        )
        try:
            data = sorted(response["data"], key=lambda item: item["index"])  # type: ignore[arg-type,index]
            vectors = [[float(v) for v in item["embedding"]] for item in data]
        except (KeyError, TypeError, ValueError) as exc:
            raise ProviderError(f"unexpected embedding response shape: {exc}") from exc
        if len(vectors) != len(texts):
            raise ProviderError("embedding provider returned the wrong number of vectors")
        return vectors


class ExternalChatClient:
    """Chat completions from an OpenAI-style endpoint, temperature 0.

    Environment: ``RAG_LLM_API_KEY`` (required), ``RAG_LLM_MODEL``
    (required), ``RAG_LLM_BASE_URL`` (default ``https://api.openai.com/v1``).
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        transport: Transport = urllib_transport,
    ) -> None:
        self._api_key = api_key or _required_env("RAG_LLM_API_KEY")
        self.model = model or _required_env("RAG_LLM_MODEL")
        self.base_url = (
            base_url or os.environ.get("RAG_LLM_BASE_URL", "https://api.openai.com/v1")
        ).rstrip("/")
        self._transport = transport

    def complete(self, system: str, user: str) -> str:
        response = self._transport(
            f"{self.base_url}/chat/completions",
            {"Authorization": f"Bearer {self._api_key}"},
            {
                "model": self.model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
        )
        try:
            return str(response["choices"][0]["message"]["content"])  # type: ignore[index]
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(f"unexpected chat response shape: {exc}") from exc
