"""Added films that MovieLens viewers have rated, trained on those ratings; the rest, helped by how well
known they are.

The app's models learned from MovieLens-32M's likes since 2018, for the 8,487 films with enough of them
(the k-core). Many films added from Wikipedia (new_items) are in MovieLens too, with ratings from 1995 to
2023 that no model had seen, because those films had too few recent likes to make the k-core.

- **Trained on their ratings.** Each such film's iALS factors are estimated from its ratings exactly as a
  new film's are when the app's viewers rate it (newfilms.warm_factors: the story's guess as a prior, each
  rating an observation of the rater's taste). A rater's taste is their iALS vector, folded in from the
  catalogue films they liked. The app's own ratings then move the films on from there
  (Engine.set_feedback).
- **Films nobody has rated** keep their story's guess, which knows what a film is about but not how
  widely it was seen. Among them, how many Wikipedias cover a film is added to its score
  (Engine.taste_scores), with a weight chosen on held-out viewers.

Tried and left out: refitting the text-to-factors map with the trained added films did not improve the
guesses for films nobody rated (NDCG@10 0.0446 against 0.0452 over five folds).

`evaluate` measures both on MovieLens viewers left out; `train_on_movielens` writes the result into a
bundle.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from recsys.serving.engine import Engine
from recsys.serving.newfilms import STRENGTHS, _ials, fold_in, predict_factors, text_mapping, warm_factors

log = logging.getLogger(__name__)
K = 10
KNOWN_WEIGHTS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)


@dataclass
class Ratings:
    """MovieLens ratings of the added films, one entry per rating: ``film`` (index among the added films),
    ``rater`` (row of ``tastes``) and ``liked`` (1.0 for a like, 0.0 for a lower rating). ``tastes``: each
    rater's iALS vector, from the catalogue films they liked. ``matched``: added films MovieLens has."""

    film: np.ndarray
    rater: np.ndarray
    liked: np.ndarray
    tastes: np.ndarray
    matched: int

    def likes_per_film(self, n_films: int, raters: np.ndarray | None = None) -> np.ndarray:
        keep = self.liked > 0
        if raters is not None:
            keep &= np.isin(self.rater, raters)
        return np.bincount(self.film[keep], minlength=n_films)


def movielens_ratings(engine: Engine, raw_dir: Path, threshold: float = 4.0) -> Ratings:
    """The ratings MovieLens (``raw_dir``: links.csv and ratings.csv) has for the engine's added films,
    matched by IMDb id, with each rater's taste folded in from the catalogue films they rated
    ``threshold`` or more (the models' definition of a like). Raters who liked no catalogue film show no
    taste and are left out."""
    ials = _ials(engine)
    n = engine.n_items
    imdb = pd.to_numeric(engine.items["imdb_id"].iloc[n:], errors="coerce").to_numpy(dtype=np.float64)
    links = pd.read_csv(raw_dir / "links.csv", usecols=["movieId", "imdbId"]).dropna()
    by_imdb = dict(zip(links["imdbId"].astype("int64"), links["movieId"].astype("int64"), strict=True))
    film_of: dict[int, int] = {}  # MovieLens id -> index among the added films
    for j, x in enumerate(imdb):
        if not np.isnan(x) and int(x) in by_imdb:
            film_of.setdefault(by_imdb[int(x)], j)
    catalogue = {int(m): i for i, m in enumerate(engine.items["movie_id"].iloc[:n])}
    ratings = pd.read_csv(
        raw_dir / "ratings.csv",
        usecols=["userId", "movieId", "rating"],
        dtype={"userId": "int32", "movieId": "int32", "rating": "float32"},
    )
    on_new = ratings[ratings["movieId"].isin(list(film_of))]
    liked = ratings[ratings["userId"].isin(on_new["userId"].unique()) & (ratings["rating"] >= threshold)]
    del ratings
    liked = liked.assign(item=liked["movieId"].map(catalogue)).dropna(subset=["item"])
    row: dict[int, int] = {}
    tastes = []
    for user, items in liked.groupby("userId")["item"]:
        row[int(user)] = len(tastes)
        tastes.append(fold_in(ials.Q, items.to_numpy(dtype=np.int64), ials.alpha, ials.gram))
    on_new = on_new[on_new["userId"].isin(list(row))]
    out = Ratings(
        film=on_new["movieId"].map(film_of).to_numpy(dtype=np.int64),
        rater=on_new["userId"].map(row).to_numpy(dtype=np.int64),
        liked=(on_new["rating"] >= threshold).to_numpy(dtype=np.float64),
        tastes=np.array(tastes, dtype=np.float64).reshape(len(tastes), ials.Q.shape[1]),
        matched=len(film_of),
    )
    log.info(
        "MovieLens has %d of %d added films: %d ratings (%d likes) from %d viewers with a taste",
        out.matched,
        len(imdb),
        len(out.film),
        int(out.liked.sum()),
        len(out.tastes),
    )
    return out


def trained_factors(
    prior: np.ndarray, ratings: Ratings, strength: float, confidence: float, raters: np.ndarray | None = None
) -> np.ndarray:
    """The added films' factors after their ratings (only those of ``raters`` when given): each rated
    film's estimate from its story's guess and its raters' tastes; unrated films keep the guess."""
    out = np.array(prior, dtype=np.float64, copy=True)
    keep = np.ones(len(ratings.film), dtype=bool) if raters is None else np.isin(ratings.rater, raters)
    order = np.argsort(ratings.film[keep], kind="stable")
    film, rater, liked = ratings.film[keep][order], ratings.rater[keep][order], ratings.liked[keep][order]
    if not len(film):
        return out
    starts = np.flatnonzero(np.r_[True, film[1:] != film[:-1]])
    for a, b in zip(starts, np.r_[starts[1:], len(film)], strict=True):
        j = film[a]
        out[j] = warm_factors(prior[j], ratings.tastes[rater[a:b]], liked[a:b], confidence, strength)
    return out


def story_prior(engine: Engine) -> np.ndarray:
    """Every added film's story's guess: its text vector mapped to iALS factors (newfilms.text_mapping)."""
    n = engine.n_items
    return predict_factors(text_mapping(engine)[0], engine.text_emb[n:].astype(np.float64))


def with_known(scores: np.ndarray, known: np.ndarray, weight: float) -> np.ndarray:
    """Scores (users x films) with how well known each film is added: ``weight`` standard deviations of
    each user's scores per standard deviation of ``known`` (as Engine.taste_scores does)."""
    if not weight or known.std() == 0:
        return scores
    z = (known - known.mean()) / known.std()
    return scores + weight * scores.std(axis=1, keepdims=True) * z


def _per_user(scores: np.ndarray, relevant: list[list[int]]) -> np.ndarray:
    """(hit@10, NDCG@10) of each user's ranking by their row of ``scores``: an (m, 2) array."""
    if not len(scores):
        return np.zeros((0, 2))
    k = min(K, scores.shape[1])
    top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    top = np.take_along_axis(top, np.argsort(-np.take_along_axis(scores, top, axis=1), axis=1), axis=1)
    discount = 1 / np.log2(np.arange(2, k + 2))
    out = np.zeros((len(scores), 2))
    for r, (row, rel) in enumerate(zip(top, relevant, strict=True)):
        found = np.isin(row, rel).astype(np.float64)
        out[r] = found.any(), (found * discount).sum() / discount[: min(k, len(rel))].sum()
    return out


def _audience(ratings: Ratings, viewers: np.ndarray, among: np.ndarray, max_users: int):
    """The tastes of ``viewers`` who liked any of the films ``among``, and which of them (positions)."""
    position = {int(j): c for c, j in enumerate(among)}
    sel = (ratings.liked > 0) & np.isin(ratings.rater, viewers) & np.isin(ratings.film, among)
    relevant: dict[int, list[int]] = {}
    for r, f in zip(ratings.rater[sel], ratings.film[sel], strict=True):
        relevant.setdefault(int(r), []).append(position[int(f)])
    users = list(relevant)[:max_users]
    return ratings.tastes[users], [relevant[u] for u in users]


def _row(name: str, m: np.ndarray) -> dict:
    return {"method": name, "hit@10": m[:, 0].mean(), "NDCG@10": m[:, 1].mean(), "viewers": len(m)}


def evaluate(
    engine: Engine,
    ratings: Ratings,
    seed: int = 42,
    strengths: tuple[float, ...] = STRENGTHS,
    weights: tuple[float, ...] = KNOWN_WEIGHTS,
    max_users: int = 5000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Both ideas, measured on MovieLens viewers left out. The viewers are split at random: half are
    raters (their ratings train the films), a quarter validation viewers (to choose the prior strength and
    the weight of how well known a film is) and a quarter test viewers. Each viewer gets the added films
    MovieLens has ranked for them, from the catalogue films they liked; the films to find are the added
    films they liked.

    - ``rated``: by their likes among the raters, by the story's guess alone (what the app served
      before), and trained on the raters' ratings.
    - ``unrated``: as if nobody had rated these films (no ratings used): random, the story's guess, how
      many Wikipedias cover the film, and the two together."""
    ials = _ials(engine)
    n = engine.n_items
    n_new = len(engine.items) - n
    prior = story_prior(engine)
    links = pd.to_numeric(engine.items["links"].iloc[n:], errors="coerce").fillna(0).to_numpy()
    rng = np.random.default_rng(seed)
    people = rng.permutation(len(ratings.tastes))
    half, three = len(people) // 2, 3 * len(people) // 4
    raters, val, test = people[:half], people[half:three], people[three:]
    films = np.unique(ratings.film)
    known = np.log1p(links[films].astype(np.float64))
    U_val, rel_val = _audience(ratings, val, films, max_users)
    U, rel = _audience(ratings, test, films, max_users)

    trained = {s: trained_factors(prior, ratings, s, 1.0 + ials.alpha, raters) for s in strengths}
    choice = {s: float(_per_user(U_val @ trained[s][films].T, rel_val)[:, 1].mean()) for s in strengths}
    strength = max(choice, key=choice.get)
    log.info(
        "prior strength %s (validation NDCG@10 %s)", strength, {k: round(v, 4) for k, v in choice.items()}
    )
    likes = ratings.likes_per_film(n_new, raters)[films].astype(np.float64)
    popular = np.tile(likes + 1e-3 * rng.random(len(films)), (len(U), 1))
    rated = pd.DataFrame(
        [
            _row("most liked by the other viewers", _per_user(popular, rel)),
            _row("story only (served before)", _per_user(U @ prior[films].T, rel)),
            _row("trained on their MovieLens ratings", _per_user(U @ trained[strength][films].T, rel)),
        ]
    )
    rated.attrs.update({"prior strength": strength, "films": len(films), "validation": choice})

    story_val = U_val @ prior[films].T
    by_weight = {w: float(_per_user(with_known(story_val, known, w), rel_val)[:, 1].mean()) for w in weights}
    weight = max(by_weight, key=by_weight.get)
    log.info(
        "known weight %s (validation NDCG@10 %s)", weight, {k: round(v, 4) for k, v in by_weight.items()}
    )
    story = U @ prior[films].T
    unrated = pd.DataFrame(
        [
            _row("random", _per_user(rng.random(story.shape), rel)),
            _row(
                "how many Wikipedias cover it",
                _per_user(np.tile(known + 1e-6 * rng.random(len(films)), (len(U), 1)), rel),
            ),
            _row("story only (served before)", _per_user(story, rel)),
            _row(
                f"story + how well known (weight {weight})", _per_user(with_known(story, known, weight), rel)
            ),
        ]
    )
    unrated.attrs.update({"known weight": weight, "validation": by_weight})
    return rated, unrated


def train_on_movielens(engine: Engine, ratings: Ratings, strength: float, known_weight: float) -> dict:
    """Write the result into the engine's bundle: the added films' factors (new_items_factors.npy: the
    prior the app's own ratings start from), each film's MovieLens ratings and likes (new_items.parquet:
    ml_ratings, ml_likes) and the manifest's record, with the weight Engine.taste_scores gives how well
    known an unrated film is. The story's guesses are recomputed from the text each time, so running this
    again starts from them, not from the last result."""
    n = engine.n_items
    n_new = len(engine.items) - n
    factors = trained_factors(story_prior(engine), ratings, strength, 1.0 + _ials(engine).alpha)
    bundle = Path(engine.bundle)
    rows = engine.items.iloc[n:].drop(columns=["item_idx"]).reset_index(drop=True)
    rows["ml_ratings"] = np.bincount(ratings.film, minlength=n_new).astype("int32")
    rows["ml_likes"] = ratings.likes_per_film(n_new).astype("int32")
    rows.to_parquet(bundle / "new_items.parquet", index=False)
    np.save(bundle / "new_items_factors.npy", factors.astype(np.float32))
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    record = {
        "source": "MovieLens-32M ratings of the added films (matched by IMDb id), 1995-2023",
        "films_in_movielens": int(ratings.matched),
        "films_trained": int((rows["ml_ratings"] > 0).sum()),
        "ratings": len(ratings.film),
        "likes": int(ratings.liked.sum()),
        "raters": len(ratings.tastes),
        "prior_strength": float(strength),
        "known_weight": float(known_weight),
    }
    manifest.setdefault("new_items", {})["movielens"] = record
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return record
