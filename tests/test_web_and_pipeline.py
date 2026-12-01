import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from snob import recommend
from snob.config import Settings
from snob.db import connect
from snob.embed import embed_missing, embedding_text

from .conftest import FakeTMDB, add_movie, rate, unit_vector
from .test_rerank import FakeClient


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    s = Settings(db_path=tmp_path / "web.db", tmdb_api_key="x", llm_model="claude-opus-5-5")
    conn = connect(s.db_path)
    add_movie(conn, 1, "Fav", candidate=False, vector=unit_vector((0, 1.0)))
    rate(conn, 1, 5.0)
    for i in range(2, 16):
        add_movie(conn, i, f"Cand {i}", director=f"Director {i}", vector=unit_vector((0, 1.0), (i, 0.5 + i / 10)))
    conn.commit()
    conn.close()
    return s


def test_generate_and_cache(settings):
    conn = connect(settings.db_path)
    llm = FakeClient(json.dumps({"picks": [{"tmdb_id": 9, "reason": "Top pick."}]}))
    tmdb = FakeTMDB(providers={9: {"flatrate": [{"provider_name": "MUBI", "logo_path": "/m.png"}]}})
    payload = recommend.generate(conn, settings, tmdb=tmdb, llm_client=llm)
    assert payload["items"][0]["tmdb_id"] == 9
    assert payload["items"][0]["providers"] == [{"name": "MUBI", "logo_path": "/m.png"}]
    assert len(payload["items"]) == 10
    assert payload["model"] == "claude-opus-5-5"
    assert not recommend.is_stale(conn, recommend.latest_cached(conn))
    conn.execute("INSERT INTO feedback(tmdb_id, kind) VALUES (9, 'not_interested')")
    conn.commit()
    assert recommend.is_stale(conn, recommend.latest_cached(conn))
    assert 9 not in [it["tmdb_id"] for it in recommend.visible_items(conn, recommend.latest_cached(conn))]


def test_web_flow(settings):
    from snob.web import create_app

    llm = FakeClient(json.dumps({"picks": [{"tmdb_id": 5, "reason": "Because you loved Fav."}]}))
    app = create_app(settings, tmdb_factory=lambda conn: FakeTMDB(), llm_client=llm)
    client = TestClient(app)

    page = client.get("/")
    assert page.status_code == 200
    assert "Nothing generated yet" in page.text
    assert "tmdb.svg" not in page.text and "not endorsed" not in page.text
    assert "?v=" in page.text  # cache-busted static assets

    recs = client.post("/refresh")
    assert recs.status_code == 200
    assert "Because you loved Fav." in recs.text
    assert recs.text.count('class="card"') == 10

    done = client.post("/feedback/5", data={"kind": "seen", "rating": "4.5"})
    assert done.status_code == 200 and "marked as seen" in done.text
    conn = connect(settings.db_path)
    assert tuple(conn.execute("SELECT rating, source FROM ratings WHERE tmdb_id=5").fetchone()) == (4.5, "app")
    assert "your ratings changed since then" in client.get("/").text

    assert client.post("/feedback/6", data={"kind": "want_to_watch"}).status_code == 200
    assert "Cand 6" in client.get("/watchlist").text
    page = client.get("/")
    assert page.text.count('class="card"') == 8

    client.post("/undo/5")
    assert conn.execute("SELECT COUNT(*) FROM ratings WHERE tmdb_id=5").fetchone()[0] == 0
    assert client.post("/feedback/5", data={"kind": "bogus"}).status_code == 400
    assert client.post("/feedback/5", data={"kind": "seen", "rating": "7"}).status_code == 400
    assert client.get("/healthz").text == "ok"


def test_embed_missing_with_fake_encoder(conn):
    add_movie(conn, 1, "A", overview="Heist in LA.", genres=["Crime"])
    add_movie(conn, 2, "B", overview="")
    conn.commit()
    seen = []

    def encode(texts):
        seen.extend(texts)
        return np.tile(unit_vector((0, 1.0)), (len(texts), 1))

    assert embed_missing(conn, encode) == 1
    assert seen == ["Genres: Crime. Heist in LA."]
    assert embed_missing(conn, encode) == 0
    assert embedding_text({"overview": "x", "genres": [], "keywords": ["a", "b"]}) == "Keywords: a, b. x"
