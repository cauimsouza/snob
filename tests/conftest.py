import json

import numpy as np
import pytest
import sqlite_vec

from snob.db import EMBED_DIM, connect


@pytest.fixture
def conn(tmp_path):
    c = connect(tmp_path / "test.db")
    yield c
    c.close()


def add_movie(conn, tmdb_id, title, *, year=2000, genres=(), director=None, cast=(), overview="A film.",
              vote_average=7.0, vote_count=1000, candidate=True, vector=None):
    conn.execute(
        """INSERT INTO movies(tmdb_id, title, year, overview, genres, director, "cast", keywords,
                              vote_average, vote_count, detailed)
           VALUES (?, ?, ?, ?, ?, ?, ?, '[]', ?, ?, 1)""",
        (tmdb_id, title, year, overview, json.dumps(list(genres)), director, json.dumps(list(cast)),
         vote_average, vote_count),
    )
    if candidate:
        conn.execute("INSERT INTO candidates(tmdb_id, source) VALUES (?, 'top_rated')", (tmdb_id,))
    if vector is not None:
        conn.execute(
            "INSERT INTO movie_vectors(tmdb_id, embedding) VALUES (?, ?)",
            (tmdb_id, sqlite_vec.serialize_float32(np.asarray(vector, dtype=np.float32))),
        )


def unit_vector(*hot: tuple[int, float]) -> np.ndarray:
    v = np.zeros(EMBED_DIM, dtype=np.float32)
    for i, x in hot:
        v[i] = x
    return v / np.linalg.norm(v)


def rate(conn, tmdb_id, rating, source="csv"):
    conn.execute("INSERT INTO ratings(tmdb_id, rating, source) VALUES (?, ?, ?)", (tmdb_id, rating, source))


class FakeTMDB:
    """Stands in for snob.tmdb.TMDB."""

    def __init__(self, search=None, details=None, providers=None, keywords=None, discover=None):
        self._search = search or {}       # (query, kwargs-tuple) or query -> results
        self._details = details or {}
        self._providers = providers or {}
        self._keywords = keywords or {}   # query -> [{id, name}]
        self._discover = discover or []   # results for any discover call
        self.search_calls = []
        self.discover_calls = []

    def genres(self):
        return {18: "Drama", 80: "Crime", 878: "Science Fiction", 9648: "Mystery"}

    def search_movie(self, query, **kwargs):
        self.search_calls.append((query, kwargs))
        key = (query, tuple(sorted(kwargs.items())))
        if key in self._search:
            return self._search[key]
        return self._search.get(query, [])

    def movie(self, tmdb_id):
        from snob.tmdb import TMDBError

        if tmdb_id not in self._details:
            raise TMDBError("not found")
        return self._details[tmdb_id]

    def search_keyword(self, query):
        return self._keywords.get(query, [])

    def discover(self, params, page=1):
        self.discover_calls.append((dict(params), page))
        return {"results": self._discover if page == 1 else [], "total_pages": 1}

    def watch_providers(self, tmdb_id, region):
        return self._providers.get(tmdb_id, {})
