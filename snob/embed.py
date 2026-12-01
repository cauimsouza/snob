"""Plot embeddings (all-MiniLM-L6-v2, 384-dim) stored in the sqlite-vec `movie_vectors` table.

sentence-transformers (and torch) are imported lazily so the web service never loads them.
"""

from __future__ import annotations

import logging
import sqlite3
from typing import Callable, Sequence

import numpy as np
import sqlite_vec

from .db import EMBED_DIM, movie_row_to_dict

log = logging.getLogger(__name__)

EncodeFn = Callable[[Sequence[str]], np.ndarray]


def embedding_text(movie: dict) -> str:
    parts = []
    if movie.get("genres"):
        parts.append("Genres: " + ", ".join(movie["genres"]) + ".")
    if movie.get("keywords"):
        parts.append("Keywords: " + ", ".join(movie["keywords"][:15]) + ".")
    parts.append(movie.get("overview") or "")
    return " ".join(parts).strip()


def sentence_transformer_encoder(model_name: str) -> EncodeFn:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device="cpu")

    def encode(texts: Sequence[str]) -> np.ndarray:
        return model.encode(list(texts), batch_size=64, normalize_embeddings=True, convert_to_numpy=True)

    return encode


def embed_missing(conn: sqlite3.Connection, encode: EncodeFn, *, batch_size: int = 256, reembed: bool = False) -> int:
    """Embed every movie with an overview that has no vector yet (or all, with reembed=True).

    Films with only a placeholder (not yet enriched) are skipped until enrichment fills them in.
    """
    if reembed:
        conn.execute("DELETE FROM movie_vectors")
    rows = conn.execute(
        """SELECT * FROM movies
           WHERE overview IS NOT NULL AND overview <> ''
             AND tmdb_id NOT IN (SELECT tmdb_id FROM movie_vectors)"""
    ).fetchall()
    movies = [movie_row_to_dict(r) for r in rows]
    done = 0
    for start in range(0, len(movies), batch_size):
        batch = movies[start : start + batch_size]
        vecs = np.asarray(encode([embedding_text(m) for m in batch]), dtype=np.float32)
        assert vecs.shape == (len(batch), EMBED_DIM), vecs.shape
        conn.executemany(
            "INSERT OR REPLACE INTO movie_vectors(tmdb_id, embedding) VALUES (?, ?)",
            [(m["tmdb_id"], sqlite_vec.serialize_float32(v)) for m, v in zip(batch, vecs)],
        )
        conn.commit()
        done += len(batch)
        log.info("embedded %d/%d", done, len(movies))
    return done


def drop_vector(conn: sqlite3.Connection, tmdb_id: int) -> None:
    """Call when a movie's text changes, so the next embed run refreshes it."""
    conn.execute("DELETE FROM movie_vectors WHERE tmdb_id=?", (tmdb_id,))
