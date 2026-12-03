"""The API on a bundle with a knowledge graph: film pages name the people, and the ranker uses them."""

from __future__ import annotations

from recsys.serving.testing import make_tiny_bundle

from tests.conftest import make_client

ALICE = {"X-User-Id": "00000000-0000-4000-8000-00000000a11c"}


def test_film_pages_and_recommendations_with_a_knowledge_graph(tmp_path):
    bundle = make_tiny_bundle(tmp_path / "kg", with_forecast=True, with_kg=True)
    with make_client(bundle) as c:
        film = c.get("/movies/100").json()
        assert film["directors"] == ["Director 0"] and film["music"] == ["Composer"]
        assert film["cast"] == ["Actor 0", "Actor 1"]  # no TMDB cast: Wikidata's
        for movie_id in (100, 104, 108):  # three films by Director 0
            assert c.put(f"/ratings/{movie_id}", json={"rating": 5}, headers=ALICE).status_code in (200, 201)
        recs = c.get("/recommendations", params={"k": 5}, headers=ALICE).json()
        assert recs and not {r["movie_id"] for r in recs} & {100, 104, 108}
        # the explanation works on a ranker with graph features (which signals show depends on the ranker)
        why = c.get(f"/recommendations/why/{recs[0]['movie_id']}", headers=ALICE)
        assert why.status_code == 200 and why.json()["parts"]


def test_film_pages_without_a_knowledge_graph_have_no_people(client):
    film = client.get("/movies/100").json()
    assert film["directors"] == [] and film["music"] == [] and film["cast"] == []
