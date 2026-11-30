"""Vertex AI path tests. The client is faked; no network call is made."""

import pytest

from src import remote_llm, router, vertex_llm


class _Response:
    def __init__(self, text):
        self.text = text


class _Models:
    def __init__(self, outcome):
        self.outcome = outcome

    def generate_content(self, **kwargs):
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return _Response(self.outcome)


class _Client:
    def __init__(self, outcome):
        self.models = _Models(outcome)


def _fake(monkeypatch, outcome):
    monkeypatch.setattr(vertex_llm, "_get_client", lambda: _Client(outcome))


def test_parses_json_captions(monkeypatch):
    _fake(monkeypatch, '{"captions": ["one", "two", "three"]}')
    assert vertex_llm.generate_captions("a cat", "Dad Joke", n=2) == ["one", "two"]


def test_sdk_error_becomes_vertex_error(monkeypatch):
    _fake(monkeypatch, RuntimeError("403 PERMISSION_DENIED"))
    with pytest.raises(vertex_llm.VertexCaptionError, match="PERMISSION_DENIED"):
        vertex_llm.generate_captions("a cat", "Dad Joke")


def test_unparseable_reply_is_an_error(monkeypatch):
    _fake(monkeypatch, "Sure! Here are some captions")
    with pytest.raises(vertex_llm.VertexCaptionError):
        vertex_llm.generate_captions("a cat", "Dad Joke")


def test_router_uses_vertex_when_configured(monkeypatch):
    monkeypatch.setenv("REMOTE_PROVIDER", "vertex")
    monkeypatch.setattr(vertex_llm, "generate_captions", lambda *a, **k: ["gemini"])
    result = router.make_captions("a cat", "Dad Joke", mode=router.REMOTE_ONLY_MODE)
    assert result["captions"] == ["gemini"]
    assert result["source"] == router.VERTEX_LABEL


def test_router_defaults_to_hugging_face(monkeypatch):
    monkeypatch.delenv("REMOTE_PROVIDER", raising=False)
    assert router._remote_provider() == (remote_llm, router.REMOTE_LABEL)