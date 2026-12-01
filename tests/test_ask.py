import json

import httpx
import pytest
from fastapi.testclient import TestClient

from snob import llm
from snob.ask import ask, discover_params
from snob.config import Settings
from snob.db import connect
from snob.llm import LLMError, complete_json, gemini_schema

from .conftest import FakeTMDB, add_movie, rate


@pytest.fixture(autouse=True)
def no_retry_delay(monkeypatch):
    monkeypatch.setattr(llm, "RETRY_DELAY", 0)


def gemini_reply(obj):
    return {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": json.dumps(obj)}]}}]}


def test_gemini_schema_conversion():
    s = gemini_schema({"type": "object", "properties": {"a": {"type": "array", "items": {"type": "integer"}}},
                       "required": ["a"], "additionalProperties": False})
    assert s == {"type": "OBJECT", "properties": {"a": {"type": "ARRAY", "items": {"type": "INTEGER"}}},
                 "propertyOrdering": ["a"], "required": ["a"]}


def test_gemini_falls_back_to_next_model_and_keeps_key_out_of_url():
    calls = []

    def handler(request):
        calls.append(request)
        if "gemini-a" in request.url.path:
            return httpx.Response(503, json={"error": {"message": "high demand"}})
        return httpx.Response(200, json=gemini_reply({"ok": True}))

    meta = {}
    out = complete_json("gemini", "gemini-a, gemini-b", "sys", "hi", {"type": "object"}, api_key="SECRET",
                        client=httpx.Client(transport=httpx.MockTransport(handler)), meta=meta)
    assert out == {"ok": True} and meta["model"] == "gemini-b"
    assert [c.url.path.split("/")[-1] for c in calls] == ["gemini-a:generateContent"] * 2 + ["gemini-b:generateContent"]
    assert all("SECRET" not in str(c.url) and c.headers["x-goog-api-key"] == "SECRET" for c in calls)
    body = json.loads(calls[-1].content)
    assert body["generationConfig"]["responseMimeType"] == "application/json"


def test_gemini_all_overloaded_gives_friendly_error():
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(503, json={})))
    with pytest.raises(LLMError, match="overloaded"):
        complete_json("gemini", "a,b", "s", "p", {"type": "object"}, api_key="k", client=client)


def test_gemini_timeout_moves_on_and_deadline_stops(monkeypatch):
    calls = []

    def handler(request):
        calls.append(request.url.path.split("/")[-1])
        raise httpx.ReadTimeout("slow", request=request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(LLMError, match="overloaded"):
        complete_json("gemini", "a,b,c", "s", "p", {"type": "object"}, api_key="k", client=client)
    assert calls == ["a:generateContent", "b:generateContent", "c:generateContent"]  # no retry after a timeout

    calls.clear()
    monkeypatch.setattr(llm, "GEMINI_DEADLINE", 0)
    with pytest.raises(LLMError):
        complete_json("gemini", "a,b", "s", "p", {"type": "object"}, api_key="k", client=client)
    assert calls == []


def test_openrouter_request_and_fallback_model(monkeypatch):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json={
            "model": "baidu/ernie-5.5-flash-preview:free",
            "choices": [{"finish_reason": "stop", "message": {"content": "```json\n{\"ok\": true}\n```"}}],
        })

    meta = {}
    out = complete_json("openrouter", "a:free, b:free", "sys", "hi", {"type": "object"}, api_key="KEY",
                        client=httpx.Client(transport=httpx.MockTransport(handler)), meta=meta)
    assert out == {"ok": True}  # code fences stripped
    assert meta["model"] == "baidu/ernie-5.5-flash-preview:free"  # the model that actually answered
    req = calls[0]
    assert req.headers["Authorization"] == "Bearer KEY" and "KEY" not in str(req.url)
    body = json.loads(req.content)
    assert body["model"] == "a:free" and body["models"] == ["a:free", "b:free"]
    assert body["response_format"]["json_schema"]["strict"] is True
    assert body["reasoning"] == {"effort": "low"} and body["max_tokens"] >= 16000
    assert "JSON Schema" in body["messages"][0]["content"]


def test_openrouter_cut_off_answer_moves_to_next_model():
    calls = []

    def handler(request):
        body = json.loads(request.content)
        calls.append(body["models"])
        if body["model"] == "thinker:free":
            return httpx.Response(200, json={"model": "thinker:free",
                                             "choices": [{"finish_reason": "length", "message": {"content": "{\"pi"}}]})
        return httpx.Response(200, json={"model": body["model"],
                                         "choices": [{"finish_reason": "stop", "message": {"content": "{}"}}]})

    meta = {}
    out = complete_json("openrouter", "thinker:free,steady:free", "s", "p", {"type": "object"}, api_key="k",
                        client=httpx.Client(transport=httpx.MockTransport(handler)), meta=meta)
    assert out == {} and meta["model"] == "steady:free"
    assert calls == [["thinker:free", "steady:free"], ["steady:free"]]

    only = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={
        "choices": [{"finish_reason": "length", "message": {"content": ""}}]})))
    with pytest.raises(LLMError, match="cut off"):
        complete_json("openrouter", "a:free,b:free", "s", "p", {"type": "object"}, api_key="k", client=only)


@pytest.mark.parametrize("status,body,expected", [
    (401, {"error": {"message": "No auth"}}, "rejected the API key"),
    (429, {"error": {"message": "Rate limit"}}, "rate limit"),
    (404, {"error": {"message": "No endpoints found matching your data policy"}}, "privacy"),
    (200, {"error": {"code": 502, "message": "Provider returned error"}}, "Provider returned error"),
    (200, {"choices": []}, "no answer"),
])
def test_openrouter_errors(status, body, expected):
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(status, json=body)))
    with pytest.raises(LLMError, match=expected):
        complete_json("openrouter", "m:free", "s", "p", {"type": "object"}, api_key="k", client=client)


def test_openrouter_settings(monkeypatch):
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    s = Settings(llm_provider="auto", openrouter_api_key="or-key", gemini_api_key="g-key")
    assert s.rerank_provider == "openrouter" and s.llm_api_key == "or-key"
    assert s.rerank_model.startswith("nvidia/") and s.for_you_llm is None
    assert Settings(llm_provider="gemini", openrouter_api_key="or", gemini_api_key="g").llm_api_key == "g"
    assert Settings(llm_provider="openrouter", openrouter_api_key=None).rerank_provider is None


def test_gemini_bad_key_is_not_retried():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(400, json={"error": {"message": "API key not valid"}})

    with pytest.raises(LLMError, match="API key not valid"):
        complete_json("gemini", "a,b", "s", "p", {"type": "object"}, api_key="k",
                      client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert len(calls) == 1


PLAN = {
    "summary": "French New Wave, 1958-1970",
    "titles": [
        {"title": "Breathless", "year": 1960, "reason": "Godard's founding jump-cut manifesto."},
        {"title": "Pauline at the Beach", "year": 1983, "reason": "Rohmer, a New Wave veteran."},
        {"title": "Imaginary Film", "year": 1961, "reason": "Does not exist."},
    ],
    "filters": {"genres": [], "keywords": ["french new wave"], "countries": ["FR"], "original_language": "fr",
                "year_from": 1958, "year_to": 1970, "min_rating": 0, "min_votes": 0},
}


def r(id, title, date):
    return {"id": id, "title": title, "original_title": title, "release_date": date, "genre_ids": [18],
            "overview": f"{title} plot.", "vote_average": 7.5, "vote_count": 1000, "poster_path": f"/{id}.jpg"}


def make_tmdb():
    return FakeTMDB(
        search={
            ("Breathless", (("primary_release_year", 1960),)): [r(269, "Breathless", "1960-03-16")],
            ("Pauline at the Beach", (("primary_release_year", 1983),)): [r(37, "Pauline at the Beach", "1983-03-23")],
        },
        keywords={"french new wave": [{"id": 1234, "name": "french new wave"}]},
        discover=[r(147, "The 400 Blows", "1959-05-04"), r(269, "Breathless", "1960-03-16")],
    )


def test_resolve_title_requires_matching_title():
    from snob.ask import resolve_title

    tmdb = FakeTMDB(search={
        ("Brick", (("primary_release_year", 2005),)): [r(1, "Brick Vision", "2005-01-01")],
        "Brick": [r(1, "Brick Vision", "2005-01-01"), r(9312, "Brick", "2006-04-07"), r(5, "Brick", "2019-01-01")],
    })
    assert resolve_title(tmdb, "Brick", 2005)["id"] == 9312  # not the same-year film with another title
    assert resolve_title(tmdb, "Nonexistent", 2000) is None


def test_named_films_already_stored_need_no_tmdb_search(conn):
    from snob.ask import gather

    add_movie(conn, 269, "Breathless", year=1960)
    add_movie(conn, 999, "Breathless", year=1983)  # the remake: a different year, must not be picked
    conn.commit()
    tmdb = make_tmdb()
    plan = {"titles": [{"title": "Breathless", "year": 1960, "reason": "Godard."},
                       {"title": "Pauline at the Beach", "year": 1983, "reason": "Rohmer."}],
            "filters": {}}
    cands = gather(tmdb, conn, plan)
    assert {269, 37} <= set(cands) and 999 not in cands
    # Only the film we didn't have was searched for on TMDB.
    assert [q for q, _ in tmdb.search_calls] == ["Pauline at the Beach"]


def test_discover_params():
    params = discover_params(make_tmdb(), PLAN["filters"])
    assert params["with_keywords"] == "1234"
    assert params["with_origin_country"] == "FR" and params["with_original_language"] == "fr"
    assert params["primary_release_date.gte"] == "1958-01-01" and params["primary_release_date.lte"] == "1970-12-31"
    assert params["sort_by"] == "vote_count.desc"
    rated = discover_params(make_tmdb(), {"genres": ["Mystery"], "min_rating": 7.5})
    assert rated["vote_average.gte"] == 7.5 and rated["vote_count.gte"] >= 200 and rated["sort_by"] == "vote_average.desc"
    assert rated["with_genres"] == "9648"
    assert discover_params(make_tmdb(), {"genres": [], "keywords": []}) is None
    assert discover_params(make_tmdb(), {"min_rating": 8.0})["vote_average.gte"] == 8.0


def test_ask_end_to_end(conn, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    add_movie(conn, 37, "Pauline at the Beach", candidate=False)
    rate(conn, 37, 5.0)  # already watched: must not come back
    conn.commit()
    calls = []

    def handler(request):
        calls.append(json.loads(request.content))
        return httpx.Response(200, json=gemini_reply(PLAN))

    client = httpx.Client(transport=httpx.MockTransport(handler))
    settings = Settings(llm_provider="gemini", gemini_api_key="k", gemini_model="gemini-x")
    result = ask(conn, settings, "  A Nouvelle Vague film ", tmdb=make_tmdb(), client=client)
    assert result["error"] is None and result["summary"] == "French New Wave, 1958-1970"
    assert result["model"] == "gemini-x"
    titles = [it["title"] for it in result["items"]]
    assert set(titles) == {"Breathless", "The 400 Blows"}
    assert titles[0] == "Breathless"  # named by the model *and* found by the filters
    breathless = result["items"][0]
    assert breathless["reason"] == "Godard's founding jump-cut manifesto."
    # The watched list was sent so the model can skip it.
    assert "Pauline at the Beach (2000)" in calls[0]["contents"][0]["parts"][0]["text"]

    assert set(result["timing"]) == {"model", "tmdb"} and not result.get("cached")

    # Same prompt again (normalised): served from cache, no second LLM call.
    again = ask(conn, settings, "a nouvelle   vague film", tmdb=make_tmdb(), client=client)
    assert again["items"] == result["items"] and len(calls) == 1 and again["cached"] is True


def test_ask_reports_llm_failure_without_caching(conn):
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(503, json={})))
    settings = Settings(llm_provider="gemini", gemini_api_key="k", gemini_model="gemini-x")
    result = ask(conn, settings, "anything", tmdb=make_tmdb(), client=client)
    assert "overloaded" in result["error"] and result["items"] == []
    assert conn.execute("SELECT COUNT(*) FROM ask_cache").fetchone()[0] == 0


def test_ask_page(tmp_path, monkeypatch):
    from snob.web import create_app

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=gemini_reply(PLAN))))
    settings = Settings(db_path=tmp_path / "a.db", tmdb_api_key="x", llm_provider="gemini", gemini_api_key="k",
                        gemini_model="gemini-x")
    assert settings.for_you_llm is None  # "For you" stays instant with Gemini
    app = create_app(settings, tmdb_factory=lambda conn: make_tmdb(), llm_client=client)
    c = TestClient(app)
    home = c.get("/")
    assert 'class="ask"' in home.text and 'id="ask-results"' in home.text
    page = c.get("/ask", params={"q": "a nouvelle vague film"})
    assert page.status_code == 200 and "<html" in page.text
    assert "Godard&#39;s founding jump-cut manifesto." in page.text and "French New Wave" in page.text
    partial = c.get("/ask", params={"q": "a nouvelle vague film"}, headers={"HX-Request": "true"})
    assert "<html" not in partial.text and "The 400 Blows" in partial.text

    no_llm = Settings(db_path=tmp_path / "b.db", tmdb_api_key="x", llm_provider="none")
    c2 = TestClient(create_app(no_llm, tmdb_factory=lambda conn: make_tmdb()))
    assert "Set GEMINI_API_KEY" in c2.get("/").text
