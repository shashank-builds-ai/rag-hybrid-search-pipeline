"""External adapters, exercised only through a fake in-process transport."""

import pytest

from rag_hybrid.providers import ExternalChatClient, ExternalEmbedder, ProviderError


def test_external_embedder_sorts_by_index_and_sends_key():
    seen = {}

    def transport(url, headers, payload):
        seen.update(url=url, headers=headers, payload=payload)
        return {
            "data": [
                {"index": 1, "embedding": [0.0, 1.0]},
                {"index": 0, "embedding": [1.0, 0.0]},
            ]
        }

    embedder = ExternalEmbedder(
        api_key="test-key", model="embed-x", base_url="https://example.invalid/v1/",
        transport=transport,
    )
    assert embedder.embed(["one", "two"]) == [[1.0, 0.0], [0.0, 1.0]]
    assert seen["url"] == "https://example.invalid/v1/embeddings"
    assert seen["headers"]["Authorization"] == "Bearer test-key"
    assert seen["payload"] == {"model": "embed-x", "input": ["one", "two"]}
    assert embedder.embed([]) == []


def test_external_embedder_rejects_wrong_vector_count():
    embedder = ExternalEmbedder(
        api_key="k", model="m",
        transport=lambda *_: {"data": [{"index": 0, "embedding": [1.0]}]},
    )
    with pytest.raises(ProviderError):
        embedder.embed(["one", "two"])


def test_external_chat_client_parses_content():
    def transport(url, headers, payload):
        assert payload["temperature"] == 0
        assert payload["messages"][0]["role"] == "system"
        return {"choices": [{"message": {"content": "hello"}}]}

    client = ExternalChatClient(api_key="k", model="m", transport=transport)
    assert client.complete("system", "user") == "hello"


def test_external_chat_client_bad_shape_raises():
    client = ExternalChatClient(api_key="k", model="m", transport=lambda *_: {"choices": []})
    with pytest.raises(ProviderError):
        client.complete("s", "u")


def test_missing_environment_key_is_a_clear_error(monkeypatch):
    monkeypatch.delenv("RAG_EMBEDDING_API_KEY", raising=False)
    with pytest.raises(ProviderError, match="RAG_EMBEDDING_API_KEY"):
        ExternalEmbedder(model="m")
