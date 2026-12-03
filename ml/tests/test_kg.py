"""Knowledge-graph features (directors, cast, crew from Wikidata) and calibrated re-ranking."""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from recsys.data.kg import _select, entity_table, item_entity_links, kind_matrices
from recsys.hybrid.features import _KG, KG_FEATURES
from recsys.hybrid.ranker import (
    calibrated_order,
    genre_distributions,
    miscalibration,
    user_genre_distribution,
)


def binding(kind, e, label, links=0):
    return {
        "kind": {"value": kind},
        "e": {"value": f"http://www.wikidata.org/entity/{e}"},
        "eLabel": {"value": label},
        "links": {"value": str(links)},
    }


def test_select_keeps_the_best_known_people_of_each_role():
    rows = [binding("cast", f"Q{i}", f"Actor {i}", links=i) for i in range(1, 12)]
    rows += [binding("director", "Q100", "Rajamouli", 40), binding("cast", "_:unknown", "?")]
    picked = _select(rows)
    assert picked[0] == ["director", "Q100", "Rajamouli"]
    cast = [e for kind, e, _ in picked if kind == "cast"]
    assert cast == [f"Q{i}" for i in range(11, 3, -1)]  # 8, most Wikipedia articles first


# films: 0 and 1 by director D1 (both with actor A); 2 by D2 with A as director; 3 with A acting, D1 composing
FILMS = {
    "Qf0": [["director", "D1", "d1"], ["cast", "A", "a"]],
    "Qf1": [["director", "D1", "d1"], ["cast", "A", "a"], ["cast", "B", "b"]],
    "Qf2": [["director", "A", "a"]],
    "Qf3": [["cast", "A", "a"], ["composer", "D1", "d1"]],
}


def matrices(n_rows=None):
    qids = ["Qf0", "Qf1", "Qf2", "Qf3", None]
    links = item_entity_links(qids, FILMS, entity_table(FILMS))
    return kind_matrices(links, n_rows=n_rows)


def test_roles_belong_to_the_film_not_the_person():
    m = matrices()
    names = list(entity_table(FILMS)["entity"])  # A, B, D1
    assert m["director"].shape == (5, 3)
    assert m["director"][2, names.index("A")] == 1 and m["cast"][2, names.index("A")] == 0
    assert m["crew"][3, names.index("D1")] == 1  # D1 composed film 3
    assert m["all"][4].nnz == 0  # a film without a Wikidata id
    assert matrices(n_rows=3)["all"].shape == (3, 3)  # the models' films only


def test_kg_features_count_shared_people_in_the_same_role():
    kg = _KG(matrices())
    history = sp.csr_matrix(np.array([[1, 0, 0, 0, 0]], dtype=np.float32) * 5)  # liked film 0 (weight 5)
    rows, cols = np.zeros(4, dtype=int), np.array([1, 2, 3, 4])
    director, cast, crew, profile, shared = kg.features(history, np.array([0]), rows, cols)
    assert np.allclose(director, np.log1p([1, 0, 0, 0]))  # film 1 shares D1 as director; 3 only as composer
    assert np.allclose(cast, np.log1p([1, 0, 1, 0]))  # A acts in 1 and 3, directs 2
    assert np.allclose(crew, 0)
    assert profile[0] > profile[1] > 0 and profile[3] == 0  # film 1 shares two people, film 2 one
    assert np.allclose(shared, [2, 1, 2, 0])  # people shared with the last film, any role
    none = kg.features(history, np.array([-1]), rows, cols)[-1]
    assert np.allclose(none, 0)  # no last film
    assert len(KG_FEATURES) == 5


def test_calibration_follows_the_user_s_genre_mix():
    genres = np.array([[1, 0], [1, 0], [1, 0], [0, 1], [0, 1]], dtype=float)  # 3 action, 2 drama
    P = genre_distributions(genres)
    p = user_genre_distribution(np.array([0, 3]), P)  # half action, half drama
    assert np.allclose(p, [0.5, 0.5])
    items = np.arange(5)
    relevance = np.array([0.9, 0.8, 0.7, 0.2, 0.1])  # the ranker prefers action
    plain = calibrated_order(items, relevance, P, p, lam=0.0, k=4)
    assert list(plain) == [0, 1, 2, 3]
    calibrated = calibrated_order(items, relevance, P, p, lam=0.9, k=4)
    assert sorted(calibrated) == [0, 1, 3, 4]  # two of each
    assert miscalibration(p, P[calibrated].mean(axis=0)) < miscalibration(p, P[plain].mean(axis=0))
    assert miscalibration(p, p) == 0.0
    assert list(calibrated_order(items, relevance, P, np.zeros(2), lam=0.9, k=3)) == [0, 1, 2]  # no history


def test_entity_table_has_one_row_per_person():
    t = entity_table(FILMS)
    assert isinstance(t, pd.DataFrame) and list(t["entity"]) == ["A", "B", "D1"]
    assert t.set_index("entity").loc["A", "kind"] == "cast"  # the first role seen


def test_the_graph_is_matched_to_films_by_id():
    from recsys.data.kg import align

    links = item_entity_links(["Qf0", "Qf1", "Qf2"], FILMS, entity_table(FILMS))
    links["movie_ids"] = np.array([10, 11, 12])
    moved = align(links, [12, 99, 10])  # another order, and a film the graph does not have
    m = kind_matrices(moved)
    assert m["director"].shape == (3, 3)
    assert m["all"][0].nnz == 1 and m["all"][1].nnz == 0 and m["all"][2].nnz == 2  # film 12, -, film 10


def test_an_engine_with_a_knowledge_graph(tmp_path):
    import json

    import pytest

    from recsys.serving.engine import Engine, signal_of
    from recsys.serving.testing import make_tiny_bundle

    path = make_tiny_bundle(tmp_path / "kg", with_kg=True)
    e = Engine(path)
    names = e.manifest["feature_names"]
    assert names[-5:] == KG_FEATURES and e.kg_model is not None  # the ranker reads the graph
    assert e.people(0) == {
        "director": ["Director 0"],
        "cast": ["Actor 0", "Actor 1"],
        "composer": ["Composer"],
    }
    history = [0, 4, 8]  # three films by Director 0
    recs = e.recommend(history, k=5)
    assert recs and all(r.item_idx not in history for r in recs)
    assert e.explain(12, history) == "From Director 0, director of films you liked"
    why = e.why(recs[0].item_idx, history)
    assert why is not None and all(p["signal"] for p in why["parts"])
    assert (
        signal_of("kg_director_liked") == "Directors you like"
        and signal_of("kg_cast_liked") == "Actors you like"
    )
    calibrated = e.recommend(history, k=5, calibration=0.9)
    assert len(calibrated) == 5

    (path / "kg.npz").unlink()  # a ranker trained on the graph cannot run without it
    with pytest.raises(ValueError, match="knowledge-graph"):
        Engine(path)

    plain = make_tiny_bundle(tmp_path / "plain")
    assert Engine(plain).kg_model is None and Engine(plain).people(0) == {}
    manifest = json.loads((plain / "manifest.json").read_text())
    assert not any(n.startswith("kg_") for n in manifest["feature_names"])
