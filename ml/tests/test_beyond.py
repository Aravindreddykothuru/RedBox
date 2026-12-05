"""Versions across languages, the taste bridge, "what if" explanations, steering and private mode."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from recsys.data.versions import build_versions, main_language, summary_links
from recsys.serving.engine import Engine
from recsys.serving.scorers import IALSScorer
from recsys.serving.testing import make_tiny_bundle


def test_summary_links_read_the_usual_phrasings():
    assert summary_links("It is a remake of Sandeep's own Telugu film Arjun Reddy (2017).") == [
        ("original", "Arjun Reddy", "Telugu")
    ]
    assert summary_links(
        "The film was remade in Hindi as Kabir Singh (2019) and in Tamil as Adithya Varma."
    ) == [
        ("remake", "Kabir Singh", "Hindi"),
        ("remake", "Adithya Varma", "Tamil"),
    ]
    assert summary_links("a remake of the 2019 Telugu-language film of the same name.") == [
        ("original", None, "Telugu")
    ]
    assert summary_links("Based on the novel Remake of Life. He grew up in Tamil Nadu as a child.") == []


def test_versions_join_wikidata_and_summaries_across_languages():
    films = pd.DataFrame(
        {
            "movie_id": [1, 2, 3, 4, 5],
            "qid": ["Q1", "Q2", "Q3", "Q4", None],
            "title": ["Drishyam", "Papanasam", "Arjun Reddy", "Kabir Singh", "Arjun Reddy (2017 film)"],
            "year": [2013, 2015, 2017, 2019, 2017],
            "language": [None, None, None, None, "Telugu"],
            "overview": [
                None,
                "It is a remake of the 2013 Malayalam film Drishyam.",
                None,
                "It is a remake of the Telugu film Arjun Reddy.",
                None,
            ],
        }
    )
    wiki = {
        "Q1": {
            "languages": ["Malayalam"],
            "links": [
                {"qid": "Q9", "title": "Drishyam", "year": 2015, "language": "Hindi", "relation": "remade_as"}
            ],
        },
        "Q2": {"languages": ["Tamil"], "links": []},
        "Q3": {"languages": ["Telugu"], "links": []},
        "Q4": {"languages": ["Hindi"], "links": []},
    }
    langs, versions = build_versions(films, wiki)
    assert dict(zip(langs["movie_id"], langs["language"], strict=True))[2] == "Tamil"
    by_film = versions.groupby("movie_id")
    papanasam = by_film.get_group(2)
    assert set(papanasam["title"]) == {"Drishyam"} and set(papanasam["language"]) == {"Malayalam", "Hindi"}
    assert papanasam["version_movie_id"].dropna().tolist() == [1]  # the original, in the app
    # Kabir Singh's summary names Arjun Reddy (Telugu): one mention, one film (two share the title)
    assert set(by_film.get_group(4)["version_movie_id"].dropna()) == {3}
    assert 5 not in set(by_film.get_group(3)["version_movie_id"].dropna())  # same language: not a version


def test_wikidata_labels_become_the_apps_language_names():
    films = pd.DataFrame(
        {
            "movie_id": [1, 2],
            "qid": ["Q1", "Q2"],
            "title": ["Pather Panchali", "Hero"],
            "year": [1955, 2002],
            "language": ["Bengali", None],
            "overview": [None, None],
        }
    )
    remake = {
        "qid": "Q9",
        "title": "Hero (remake)",
        "year": 2010,
        "language": "Bangla",
        "relation": "remade_as",
    }
    wiki = {
        "Q1": {"languages": ["Bangla"], "links": []},
        "Q2": {"languages": ["Standard Chinese"], "links": [remake]},
    }
    langs, versions = build_versions(films, wiki)
    assert dict(zip(langs["movie_id"], langs["language"], strict=True)) == {1: "Bengali", 2: "Mandarin"}
    assert versions["language"].tolist() == ["Bengali"]


def test_a_film_in_several_languages_gets_its_main_one():
    # Wikidata lists a film's languages in no particular order
    assert (
        main_language(["Hindi", "English"], "Million Dollar Arm is a 2014 American sports film.") == "English"
    )
    assert (
        main_language(["Tamil", "Telugu"], "Baahubali is a 2015 Indian Telugu-language epic film.")
        == "Telugu"
    )
    assert main_language(["Spanish", "English"], "It is a 2003 American Spanish-language film.") == "Spanish"
    first_says_nothing = (
        "Baahubali: The Beginning is a 2015 Indian epic action film. Produced in the Telugu film industry, "
        "the film was shot in both Telugu and Tamil languages."
    )
    assert main_language(["Tamil", "Telugu"], first_says_nothing) == "Telugu"
    assert (
        main_language(["Korean", "Mandarin"], "A 2020 South Korean film. It is in Mandarin too.") == "Korean"
    )
    assert main_language(["Hindi", "English"], None) == "Hindi"  # nothing to go by: as listed
    assert main_language([], "anything") is None
    films = pd.DataFrame(
        {
            "movie_id": [1],
            "qid": ["Q1"],
            "title": ["Million Dollar Arm"],
            "year": [2014],
            "language": ["Hindi"],
            "overview": ["Million Dollar Arm is a 2014 American biographical sports drama film."],
        }
    )
    langs, _ = build_versions(films, {"Q1": {"languages": ["Hindi", "English"], "links": []}})
    assert langs["language"].tolist() == ["English"]


@pytest.fixture
def engine(tmp_path):
    path = make_tiny_bundle(tmp_path / "b", with_kg=True)
    # films 0-9 Telugu, 10-19 Tamil; film 12 is the Tamil version of film 0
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
    return Engine(path)


def with_ials(e: Engine) -> None:
    rng = np.random.default_rng(0)
    e.scorers["ials"] = IALSScorer(rng.normal(size=(e.n_items, 4)), alpha=2.0, reg=1.0)


def test_versions_and_the_taste_bridge(engine):
    e = engine
    assert e.film_language(3) == "Telugu" and e.film_language(15) == "Tamil"
    versions = e.film_versions(0)
    assert {v["title"] for v in versions} == {"Movie 12", "Movie Zero (Hindi)"}
    assert [v["item"] for v in versions if v["title"] == "Movie 12"] == [12]
    assert next(v for v in versions if v["item"] is None)["url"].endswith("/Q77")
    assert e.bridge_languages(min_films=5) == [("Telugu", 10), ("Tamil", 10)]
    assert e.bridge([0, 1, 2], "Tamil") == []  # no iALS generator: no taste space
    with_ials(e)
    picks = e.bridge([0, 1, 2], "Tamil", k=5)
    assert picks[0].item_idx == 12 and picks[0].reason == "The Tamil version of Movie 0, which you liked"
    assert all(e.film_language(p.item_idx) == "Tamil" for p in picks) and len(picks) == 5
    assert all(p.reason.startswith("Your taste") for p in picks[1:])
    assert all(p.item_idx != 12 for p in e.bridge([0, 1, 2], "Tamil", exclude={12}))


def test_what_if_finds_the_liked_film_that_matters(engine):
    e = engine
    history = [0, 1, 2, 3, 4, 5]
    item = e.recommend(history, k=1, calibration=0.0)[0].item_idx
    out = e.whatif(item, history)
    assert out is not None and out["rank"] >= 1 and out["candidates"] > 1
    assert {w["item"] for w in out["without"]} <= set(history) and out["without"]
    ranks = [10**6 if w["rank"] is None else w["rank"] for w in out["without"]]
    assert ranks == sorted(ranks, reverse=True)  # the film that matters most comes first
    assert e.whatif(item, []) is None


def test_steering_turns_the_list_the_way_asked(engine):
    e = engine
    history = [0, 1, 2, 3]
    newer = e.steer(history, k=5, era=1.0)
    older = e.steer(history, k=5, era=-1.0)
    assert np.mean([e.years[r.item_idx] for r in newer]) > np.mean([e.years[r.item_idx] for r in older])
    drama = e.steer(history, k=5, genres_up=["Drama"])
    plain = e.steer(history, k=5)
    share = lambda recs: np.mean(["Drama" in r.genres for r in recs])  # noqa: E731
    assert share(drama) >= share(plain)
    liked_like = e.steer(history, k=5, more=[15])
    assert 15 not in {r.item_idx for r in liked_like} and any("as you asked" in r.reason for r in liked_like)
    assert all(r.item_idx not in (7, 8) for r in e.steer(history, k=10, less=[7, 8]))


def test_taste_profile(engine):
    t = engine.taste([0, 4, 8, 12])
    assert t["films"] == 4 and t["genres"][0]["share"] > 0
    assert t["directors"] == [{"name": "Director 0", "films": 4}]  # films 0, 4, 8, 12 share their director
    assert {lang["name"] for lang in t["languages"]} == {"Telugu", "Tamil"}
    assert 0 <= t["mainstream"] <= 1
    assert engine.taste([])["films"] == 0


def test_private_mode_recommends_like_the_server(engine):
    e = engine
    assert e.private_model() is None  # no iALS generator
    with_ials(e)
    e._private = None
    meta, blob = e.private_model()
    Q = np.frombuffer(blob, dtype="<f4").reshape(len(meta["films"]), meta["dim"])
    gram = np.array(meta["gram"]).reshape(meta["dim"], meta["dim"])
    liked = [0, 4, 9]
    Qu = Q[liked].astype(np.float64)  # what the browser computes
    u = np.linalg.solve(gram + meta["alpha"] * Qu.T @ Qu, (1 + meta["alpha"]) * Qu.sum(axis=0))
    assert np.allclose(u, e._ials_vector(liked), atol=1e-4)  # the same vector as the server's iALS
    assert [f[0] for f in meta["films"]][:3] == [100, 101, 102] and meta["n_model"] == e.n_items


def test_own_languages_keep_every_list_to_them(engine, monkeypatch):
    e = engine
    hybrid = e.recommend

    def recommend(*args, **kwargs):  # the tiny bundle's ranker was trained without iALS features
        ials = e.scorers.pop("ials")
        try:
            return hybrid(*args, **kwargs)
        finally:
            e.scorers["ials"] = ials

    with_ials(e)
    monkeypatch.setattr(e, "recommend", recommend)
    telugu, tamil = set(range(10)), set(range(10, 20))
    picks = e.language_picks([10, 11, 12], [10, 11, 12], ["Telugu"], k=6)
    assert len(picks) == 6 and {p.item_idx for p in picks} <= telugu
    both = e.language_picks([10, 11, 12], [10, 11, 12], ["Telugu", "Tamil"], k=8)
    langs = [e.film_language(p.item_idx) for p in both]
    assert langs.count("Tamil") > langs.count("Telugu") > 0  # the language they watch leads; the other shows
    assert not {p.item_idx for p in both} & {10, 11, 12}
    new_viewer = e.language_picks([], [], ["Tamil"], k=4)
    assert len(new_viewer) == 4 and {p.item_idx for p in new_viewer} <= tamil
    anchor, similar = e.because_you_liked_in([0, 15], ["Telugu"], k=3)
    assert anchor is not None and anchor.item_idx == 0
    assert similar and {r.item_idx for r in similar} <= telugu - {0}
    assert {r.item_idx for r in e.trending_in(["Telugu"], k=5)} <= telugu
    seeds = e.onboarding_seeds_in(["Telugu", "Tamil"], n=6)
    assert [e.film_language(r.item_idx) for r in seeds].count("Telugu") == 3  # the languages take turns


def test_turns_and_shares_merge_lists_evenly():
    from recsys.serving.beyond import _mix, _take_turns
    from recsys.serving.engine import Recommendation

    def recs(ids):
        return [Recommendation(i, i, str(i), None, [], 0.0, "") for i in ids]

    mixed = _mix(recs([1, 2, 3, 4]), recs([10, 11, 12, 1]), share=0.75, k=4)
    assert [r.item_idx for r in mixed] == [1, 2, 10, 3]  # three of four from the first, spread evenly
    turns = _take_turns([recs([1, 2, 3, 4, 5]), recs([10, 11, 1])], [3.0, 1.0], k=6)
    assert [r.item_idx for r in turns] == [1, 2, 10, 3, 4, 5]  # 3 to 1: the first list leads
