import json
from types import SimpleNamespace

from snob.rerank import PICK_COUNT, llm_rerank, validate_picks
from snob.scoring import Scored

ALLOWED = {1, 2, 3}


def test_validate_drops_unknown_duplicate_and_malformed():
    raw = {"picks": [
        {"tmdb_id": 2, "reason": "Great."},
        {"tmdb_id": 99, "reason": "Not a candidate."},
        {"tmdb_id": 2, "reason": "Duplicate."},
        {"tmdb_id": "3", "reason": "String id is fine."},
        {"tmdb_id": "abc", "reason": "Bad id."},
        {"tmdb_id": 1, "reason": "   "},
        {"tmdb_id": 1},
        "junk",
    ]}
    picks = validate_picks(raw, ALLOWED)
    assert [(p.tmdb_id, p.reason) for p in picks] == [(2, "Great."), (3, "String id is fine.")]


def test_validate_accepts_bare_list_and_rejects_garbage():
    assert [p.tmdb_id for p in validate_picks([{"tmdb_id": 1, "reason": "x"}], ALLOWED)] == [1]
    assert validate_picks("nope", ALLOWED) == []
    assert validate_picks({"something": []}, ALLOWED) == []


def test_validate_caps_at_limit():
    raw = [{"tmdb_id": i, "reason": "r"} for i in range(20)]
    assert len(validate_picks(raw, set(range(20)), limit=10)) == 10


class FakeClient:
    def __init__(self, text=None, stop_reason="end_turn", exc=None):
        self.calls = []
        self.text, self.stop_reason, self.exc = text, stop_reason, exc
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.exc:
            raise self.exc
        return SimpleNamespace(stop_reason=self.stop_reason,
                               content=[SimpleNamespace(type="text", text=self.text)])


def setup_data(n=30):
    scored = [Scored(i, 30 - i, {}, [f"Plot similar to Film {i}"]) for i in range(1, n + 1)]
    movies = {i: {"tmdb_id": i, "title": f"Film {i}", "year": 2000, "genres": ["Drama"], "overview": "Plot."}
              for i in range(1, n + 1)}
    movies[500] = {"tmdb_id": 500, "title": "Fav", "year": 1990, "genres": [], "director": "Someone"}
    return scored, {500: 5.0}, movies


def test_llm_rerank_uses_model_order_and_tops_up():
    scored, ratings, movies = setup_data()
    text = json.dumps({"picks": [{"tmdb_id": 7, "reason": "Because."}, {"tmdb_id": 12345, "reason": "Hallucinated."},
                                 {"tmdb_id": 3, "reason": "Also."}]})
    client = FakeClient(text)
    picks, error = llm_rerank(scored, ratings, movies, model="m", client=client)
    assert error is None
    assert [p.tmdb_id for p in picks[:2]] == [7, 3]
    assert all(p.by_llm for p in picks[:2]) and not any(p.by_llm for p in picks[2:])
    assert len(picks) == PICK_COUNT
    assert len({p.tmdb_id for p in picks}) == PICK_COUNT
    assert [p.tmdb_id for p in picks[2:]] == [1, 2, 4, 5, 6, 8, 9, 10]
    call = client.calls[0]
    assert call["output_config"]["format"]["type"] == "json_schema"
    assert "Fav (1990) ★5" in call["messages"][0]["content"]
    assert "[7] Film 7" in call["messages"][0]["content"]


def test_fallbacks_only_sent_to_models_that_support_them():
    scored, ratings, movies = setup_data()
    text = json.dumps({"picks": [{"tmdb_id": 1, "reason": "r"}]})
    opus, haiku = FakeClient(text), FakeClient(text)
    llm_rerank(scored, ratings, movies, model="claude-opus-5-5", client=opus)
    llm_rerank(scored, ratings, movies, model="claude-haiku-5-5", client=haiku)
    assert opus.calls[0]["fallbacks"] == "default"
    assert "fallbacks" not in haiku.calls[0] and "betas" not in haiku.calls[0]
    assert haiku.calls[0]["model"] == "claude-haiku-5-5"


def test_llm_rerank_falls_back_on_bad_json_refusal_and_errors():
    scored, ratings, movies = setup_data()
    for client in (FakeClient("not json"), FakeClient("{}", stop_reason="refusal"), FakeClient(exc=RuntimeError("boom"))):
        picks, error = llm_rerank(scored, ratings, movies, model="m", client=client)
        assert error
        assert [p.tmdb_id for p in picks] == list(range(1, 11))
        assert not any(p.by_llm for p in picks)


def test_ollama_provider_sends_schema_and_context_size():
    import httpx

    scored, ratings, movies = setup_data()
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append((request.url.path, body))
        content = json.dumps({"picks": [{"tmdb_id": "4", "reason": "Local pick."}, {"tmdb_id": 999, "reason": "x"}]})
        return httpx.Response(200, json={"message": {"role": "assistant", "content": content}})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    picks, error = llm_rerank(scored, ratings, movies, provider="ollama", model="qwen2.5:3b",
                              ollama_host="http://pi:11434/", client=client)
    assert error is None
    assert (picks[0].tmdb_id, picks[0].reason, picks[0].by_llm) == (4, "Local pick.", True)
    assert len(picks) == PICK_COUNT
    path, body = seen[0]
    assert path == "/api/chat"
    assert body["model"] == "qwen2.5:3b" and body["stream"] is False
    assert body["format"]["required"] == ["picks"]
    assert body["options"]["num_ctx"] >= 8192
    assert body["messages"][0]["role"] == "system"


def test_ollama_missing_model_gives_helpful_error():
    import httpx

    scored, ratings, movies = setup_data()
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(404, json={"error": "model not found"})))
    picks, error = llm_rerank(scored, ratings, movies, provider="ollama", model="qwen2.5:3b", client=client)
    assert "ollama pull qwen2.5:3b" in error
    assert len(picks) == PICK_COUNT and not any(p.by_llm for p in picks)


def test_provider_resolution(monkeypatch):
    from snob.config import Settings

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert Settings(llm_provider="auto").rerank_provider is None
    assert Settings(llm_provider="anthropic").rerank_provider is None
    s = Settings(llm_provider="ollama", ollama_model="llama3.2:3b", llm_model="claude-haiku-5-5")
    assert (s.rerank_provider, s.rerank_model) == ("ollama", "llama3.2:3b")
    assert Settings(llm_provider="none").rerank_provider is None
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    s = Settings(llm_provider="auto", llm_model="claude-haiku-5-5")
    assert (s.rerank_provider, s.rerank_model) == ("anthropic", "claude-haiku-5-5")
