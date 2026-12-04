"""The API for versions, the taste bridge, "what if", steering, the taste profile and private mode."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from recsys.serving.scorers import IALSScorer
from recsys.serving.testing import make_tiny_bundle

from tests.conftest import make_client

ALICE = {"X-User-Id": "00000000-0000-4000-8000-0000000000a1"}


@pytest.fixture
def client(tmp_path):
    path = make_tiny_bundle(tmp_path / "b", with_forecast=True, with_kg=True)
    pd.DataFrame({"movie_id": np.arange(100, 120), "language": ["Telugu"] * 10 + ["Tamil"] * 10}).to_parquet(
        path / "film_languages.parquet"
    )
    pd.DataFrame(
        {
            "movie_id": [100, 112, 100],
            "qid": ["Q12", "Q0", "Q77"],
            "title": ["Movie 12", "Movie 0", "Movie Zero (Hindi)"],
            "year": pd.array([2002, 1990, 2005], dtype="Int16"),
            "language": ["Tamil", "Telugu", "Hindi"],
            "version_movie_id": pd.array([112, 100, None], dtype="Int64"),
        }
    ).to_parquet(path / "versions.parquet")
    with make_client(path) as c:
        yield c


def like(c, *movie_ids):
    for m in movie_ids:
        assert c.put(f"/ratings/{m}", json={"rating": 5}, headers=ALICE).status_code in (200, 201)


def with_ials(c):
    e = c.app.state.engine
    e.scorers["ials"] = IALSScorer(np.random.default_rng(0).normal(size=(e.n_items, 4)), alpha=2.0, reg=1.0)
    e._private = None


def test_versions_are_public(client):
    out = client.get("/movies/100/versions").json()
    assert out["language"] == "Telugu"
    by_title = {v["title"]: v for v in out["versions"]}
    assert by_title["Movie 12"]["movie_id"] == 112 and by_title["Movie 12"]["url"] is None
    assert by_title["Movie Zero (Hindi)"]["movie_id"] is None and by_title["Movie Zero (Hindi)"]["url"]
    assert client.get("/movies/105/versions").json() == {"language": "Telugu", "versions": []}


def test_the_taste_bridge(client):
    assert client.get("/bridge/languages").json() == []  # under 30 films per language in this bundle
    like(client, 100, 101, 102)
    assert client.get("/recommendations/bridge", headers=ALICE).json()["items"] == []


def test_the_taste_bridge_with_a_taste_space(client, monkeypatch):
    e = client.app.state.engine
    monkeypatch.setattr(
        type(e), "bridge_languages", lambda self, min_films=30: [("Telugu", 10), ("Tamil", 10)]
    )
    like(client, 100, 101, 102)
    with_ials(client)
    out = client.get("/recommendations/bridge", headers=ALICE).json()
    assert out["language"] == "Tamil"  # the language this user rarely watches
    assert out["items"][0]["movie_id"] == 112 and "Tamil version of Movie 0" in out["items"][0]["reason"]
    assert (
        client.get("/recommendations/bridge", params={"language": "Klingon"}, headers=ALICE).status_code
        == 422
    )


def test_what_if_and_steering(client):
    like(client, 100, 101, 102, 103, 104, 105)
    top = client.get("/recommendations", params={"k": 1}, headers=ALICE).json()[0]
    out = client.get(f"/recommendations/whatif/{top['movie_id']}", headers=ALICE)
    assert out.status_code == 200
    body = out.json()
    assert (
        body["rank"] >= 1
        and body["without"]
        and {w["movie"]["movie_id"] for w in body["without"]} <= set(range(100, 106))
    )
    assert client.get("/recommendations/whatif/100", headers=ALICE).status_code == 404  # a film you rated
    newer = client.post("/recommendations/steer", json={"era": 1, "k": 5}, headers=ALICE).json()
    older = client.post("/recommendations/steer", json={"era": -1, "k": 5}, headers=ALICE).json()
    assert np.mean([r["year"] for r in newer]) > np.mean([r["year"] for r in older])
    asked = client.post("/recommendations/steer", json={"more": [115], "k": 5}, headers=ALICE).json()
    assert any("as you asked" in r["reason"] for r in asked)
    assert client.post("/recommendations/steer", json={"era": 3}, headers=ALICE).status_code == 422


def test_taste_profile(client):
    like(client, 100, 104, 108, 112)
    t = client.get("/me/taste", headers=ALICE).json()
    assert t["films"] == 4 and t["directors"][0] == {"name": "Director 0", "films": 4}
    assert {x["name"] for x in t["languages"]} == {"Telugu", "Tamil"}


def test_private_mode_model(client):
    assert client.get("/private/model.json").status_code == 404  # no iALS model in this bundle
    with_ials(client)
    plain = client.get("/private/model.json", headers={"Accept-Encoding": "identity"})
    assert plain.status_code == 200 and "max-age" in plain.headers["cache-control"]
    meta = plain.json()
    zipped = client.get("/private/model.json", headers={"Accept-Encoding": "gzip"})
    assert zipped.headers["content-encoding"] == "gzip" and zipped.json() == meta  # the client unzips
    blob = client.get("/private/factors.bin").content
    assert len(blob) == len(meta["films"]) * meta["dim"] * 4 and meta["films"][0][0] == 100
