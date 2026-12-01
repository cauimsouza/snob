from snob.db import load_ratings
from snob.evaluate import evaluate
from snob.scoring import Weights, score_candidates

from .conftest import add_movie, rate, unit_vector


def build_world(conn):
    """Two taste clusters (dims 0 and 1) and one disliked cluster (dim 2)."""
    # Rated films (not candidates).
    add_movie(conn, 1, "Heist Fav", director="Mann", cast=["Pacino"], genres=["Crime"], candidate=False,
              vector=unit_vector((0, 1.0)))
    add_movie(conn, 2, "Space Fav", director="Kubrick", genres=["Science Fiction"], candidate=False,
              vector=unit_vector((1, 1.0)))
    add_movie(conn, 3, "Romcom Bad", genres=["Romance"], candidate=False, vector=unit_vector((2, 1.0)))
    rate(conn, 1, 5.0)
    rate(conn, 2, 4.0)
    rate(conn, 3, 1.0)
    # Candidates.
    add_movie(conn, 10, "Heist Like", genres=["Crime"], vector=unit_vector((0, 1.0), (5, 0.3)))
    add_movie(conn, 11, "Space Like", genres=["Science Fiction"], vector=unit_vector((1, 1.0), (5, 0.3)))
    add_movie(conn, 12, "Romcom Like", genres=["Romance"], vector=unit_vector((2, 1.0), (5, 0.3)))
    add_movie(conn, 13, "Unrelated", vector=unit_vector((6, 1.0)))
    add_movie(conn, 14, "Same Director", director="Mann", vector=unit_vector((7, 1.0)))
    add_movie(conn, 15, "Already Seen", vector=unit_vector((0, 1.0)))
    rate(conn, 15, None, source="app")
    add_movie(conn, 16, "Dismissed", vector=unit_vector((0, 1.0), (1, 0.1)))
    conn.execute("INSERT INTO feedback(tmdb_id, kind) VALUES (16, 'not_interested')")
    conn.commit()


def test_scoring_ranks_and_excludes(conn):
    build_world(conn)
    # Pin the weights: this tests the mechanics, not the tuned defaults.
    scored = score_candidates(conn, load_ratings(conn), weights=Weights(director=0.35, cast=0.08))
    order = [s.tmdb_id for s in scored]
    assert 15 not in order and 16 not in order
    assert order[0] == 10  # nearest to the 5-star film
    assert order.index(11) < order.index(13)
    assert order.index(14) < order.index(13)  # director bonus
    assert order[-1] == 12  # near the 1-star film
    by_id = {s.tmdb_id: s for s in scored}
    assert by_id[12].components["dislike"] < 0
    assert any("Heist Fav" in r for r in by_id[10].reasons)
    assert any("Mann" in r for r in by_id[14].reasons)


def test_not_interested_penalises_neighbours(conn):
    build_world(conn)
    add_movie(conn, 20, "Like Dismissed", vector=unit_vector((0, 1.0), (1, 0.1), (5, 0.05)))
    conn.commit()
    base = Weights(not_interested=0.0)
    with_penalty = Weights(not_interested=1.0)
    s0 = {s.tmdb_id: s.score for s in score_candidates(conn, load_ratings(conn), weights=base)}
    s1 = {s.tmdb_id: s.score for s in score_candidates(conn, load_ratings(conn), weights=with_penalty)}
    assert s1[20] < s0[20]


def test_tmdb_rec_bonus_only_from_liked_seeds(conn):
    build_world(conn)
    conn.execute("INSERT INTO candidates(tmdb_id, source, seed_id) VALUES (13, 'tmdb_rec', 1)")
    conn.execute("INSERT INTO candidates(tmdb_id, source, seed_id) VALUES (12, 'tmdb_rec', 3)")
    conn.commit()
    by_id = {s.tmdb_id: s for s in score_candidates(conn, load_ratings(conn))}
    assert by_id[13].components["tmdb_rec"] > 0
    assert "tmdb_rec" not in by_id[12].components


def test_weights_from_json():
    w = Weights.from_json('{"director": 0.9, "neighbours": "20"}')
    assert w.director == 0.9 and w.neighbours == 20
    try:
        Weights.from_json('{"nope": 1}')
    except ValueError as e:
        assert "nope" in str(e)
    else:
        raise AssertionError


def test_evaluate_runs(conn):
    # 10 favourites, each with a candidate twin; hiding a favourite should still rank it highly
    # because its twin-of-twin... simplest: favourites come in pairs that are near each other.
    for i in range(10):
        a, b = 100 + 2 * i, 101 + 2 * i
        add_movie(conn, a, f"A{i}", candidate=False, vector=unit_vector((i, 1.0)))
        add_movie(conn, b, f"B{i}", candidate=False, vector=unit_vector((i, 1.0), (50, 0.2)))
        rate(conn, a, 5.0)
        rate(conn, b, 4.5)
    for j in range(60):
        add_movie(conn, 1000 + j, f"Filler {j}", vector=unit_vector((60 + j, 1.0)))
    conn.commit()
    result = evaluate(conn, fraction=0.2, k=10, trials=3)
    assert result.held_out_per_trial == 4
    assert result.recall == 1.0
    assert result.pool_coverage == 0.0
    assert "recall@10" in result.report()


def test_diversify_caps_films_per_director(conn):
    from snob.recommend import diversify
    from snob.scoring import Scored

    for i in range(1, 7):
        add_movie(conn, i, f"F{i}", director="Bergman" if i <= 4 else f"D{i}")
    conn.commit()
    scored = [Scored(i, 10 - i) for i in range(1, 7)]
    assert [s.tmdb_id for s in diversify(conn, scored, 4, 2)] == [1, 2, 5, 6]
    assert [s.tmdb_id for s in diversify(conn, scored, 4, 0)] == [1, 2, 3, 4]
