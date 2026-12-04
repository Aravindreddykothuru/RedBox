"""Four things today's streaming apps do not do, served by the same engine (Engine wraps each one).

1. **Versions and the taste bridge.** A film's versions in other languages (remakes and originals,
   data/versions.py), and "your taste, in Tamil": the films of one language, ranked in the shared iALS
   taste space for a user whose history is in other languages. A remake of a film they liked comes first.
2. **"What if" explanations** (counterfactual). For a recommended film, the ranker is run again without
   each of the liked films most likely to matter: the one whose absence moves the film furthest is the
   real cause, not a template's guess.
3. **Steering.** The user sees what the engine thinks their taste is (taste_profile) and turns it: more
   like these films, less like those, newer or older, more popular or more niche, genres up or down. The
   ranker's candidates are re-scored live; the "more like" films' neighbours join the candidates.
4. **Private mode.** The iALS model (its item factors and the fold-in's Gram matrix) is sent to the
   browser, which computes the recommendations itself: the history never leaves the device.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from recsys.serving.engine import Engine, Recommendation

WIKIPEDIA = "https://www.wikidata.org/wiki/Special:GoToLinkedPage/enwiki/"


# ------------------------------------------------------------------------------------- 1. versions, bridge
def load_versions(engine: Engine) -> None:
    """Each film's language (film_languages.parquet, else a new film's own) and its versions."""
    langs = engine.items["language"].to_numpy(dtype=object) if "language" in engine.items else None
    engine.item_language = np.array(langs if langs is not None else [None] * len(engine.items), dtype=object)
    path = engine.bundle / "film_languages.parquet"
    if path.exists():
        table = pd.read_parquet(path)
        for m, lang in zip(table["movie_id"], table["language"], strict=True):
            i = engine.movie_to_idx.get(int(m))
            if i is not None and i < len(engine.item_language):
                engine.item_language[i] = lang
    engine.versions = {}
    path = engine.bundle / "versions.parquet"
    if path.exists():
        for row in pd.read_parquet(path).itertuples(index=False):
            i = engine.movie_to_idx.get(int(row.movie_id))
            if i is None:
                continue
            other = (
                None if pd.isna(row.version_movie_id) else engine.movie_to_idx.get(int(row.version_movie_id))
            )
            engine.versions.setdefault(int(i), []).append(
                {
                    "title": str(row.title),
                    "year": None if pd.isna(row.year) else int(row.year),
                    "language": None if pd.isna(row.language) else str(row.language),
                    "item": other,
                    "url": None if other is not None or not isinstance(row.qid, str) else WIKIPEDIA + row.qid,
                }
            )


def language_of(engine: Engine, item: int) -> str | None:
    if item < len(engine.item_language):
        lang = engine.item_language[item]
        return lang if isinstance(lang, str) else None
    lang = engine.items["language"].iloc[item] if "language" in engine.items else None  # added at runtime
    return lang if isinstance(lang, str) else None


def bridge_languages(engine: Engine, min_films: int = 30) -> list[tuple[str, int]]:
    """Languages with at least ``min_films`` films, most films first."""
    langs = [language_of(engine, i) for i in range(len(engine.items))]
    counts = pd.Series([lang for lang in langs if lang]).value_counts()
    return [(str(lang), int(n)) for lang, n in counts.items() if n >= min_films]


def _all_factors(engine: Engine) -> np.ndarray | None:
    scorer = engine.scorers.get("ials")
    if scorer is None:
        return None
    parts = [scorer.Q]
    if engine.new_factors is not None and len(engine.new_factors):
        parts.append(engine.new_factors[: len(engine.items) - engine.n_items])
    return np.vstack(parts)


def bridge(
    engine: Engine, history: list[int], language: str, k: int = 20, exclude: set[int] | None = None
) -> list[Recommendation]:
    """The films of ``language`` ranked for this history in the shared iALS taste space (the models' films
    by their trained factors, new films by their story-based ones). Versions of liked films come first."""
    u = engine._ials_vector(history) if history else None
    factors = _all_factors(engine)
    if u is None or factors is None or not np.any(u):
        return []
    pool = np.array([i for i in range(len(factors)) if language_of(engine, i) == language], dtype=np.int64)
    skip = set(exclude or ()) | set(history)
    pool = np.array([i for i in pool if int(i) not in skip], dtype=np.int64)
    if not pool.size:
        return []
    scores = factors[pool] @ u
    title = engine.items["title"].to_numpy()
    remakes: dict[int, int] = {}  # a version of a liked film -> that liked film
    for h in history:
        for v in engine.versions.get(int(h), []):
            if v["item"] is not None and language_of(engine, v["item"]) == language:
                remakes.setdefault(int(v["item"]), int(h))
    liked = np.array([h for h in history if h < len(factors)], dtype=np.int64)
    text = engine.text_emb
    out = []
    order = sorted(range(pool.size), key=lambda j: (int(pool[j]) not in remakes, -scores[j]))
    for j in order[:k]:
        i = int(pool[j])
        if i in remakes:
            reason = f"The {language} version of {title[remakes[i]]}, which you liked"
        else:
            anchor = None
            if text is not None and i < len(text) and np.any(text[i]) and liked.size:
                sims = text[liked[liked < len(text)]] @ text[i]
                anchor = int(liked[liked < len(text)][int(np.argmax(sims))]) if sims.size else None
            reason = (
                f"Your taste in {language}: like {title[anchor]}"
                if anchor is not None
                else (f"Your taste, in {language}")
            )
        out.append(engine._rec(i, float(scores[j]) + (100.0 if i in remakes else 0.0), reason))
    return out


# ------------------------------------------------------------------------------------- 2. what if
def _rank(engine: Engine, item: int, history: list[int], exclude: set[int]) -> tuple[int | None, int]:
    """The film's rank among this history's candidates by the ranker (None: not a candidate any more)."""
    table = engine.features(history)
    pred = engine.ranker.predict(table.X)
    keep = np.array([int(i) not in exclude for i in table.items], dtype=bool)
    items, pred = table.items[keep], pred[keep]
    pos = np.flatnonzero(items == item)
    if not pos.size:
        return None, int(items.size)
    return int((pred > pred[pos[0]]).sum()) + 1, int(items.size)


def whatif(
    engine: Engine, item: int, history: list[int], exclude: set[int] | None = None, checks: int = 12
) -> dict | None:
    """For a film the ranker scores for this history: its rank, and its rank again without each of the
    liked films most likely to matter (the ones most similar to it by co-watching, and the latest three).
    The film whose removal moves it furthest is the cause; None if the film is not a candidate."""
    known = [h for h in history if h < engine.n_items]
    if not known or item >= engine.n_items:
        return None
    exclude = set(exclude or ()) | set(known)
    rank, n = _rank(engine, item, known, exclude)
    if rank is None:
        return None
    sims = engine.item_sim[item, known]
    order = [known[j] for j in np.argsort(-sims, kind="stable")[: max(checks - 3, 1)]]
    tested = list(dict.fromkeys(order + known[-3:]))[:checks]
    without = []
    for h in tested:
        rest = [x for x in known if x != h]
        if not rest:
            continue
        new_rank, _ = _rank(engine, item, rest, exclude - {h})
        without.append({"item": int(h), "rank": new_rank})
    without.sort(key=lambda w: -(10**6 if w["rank"] is None else w["rank"]))
    return {"rank": rank, "candidates": n, "without": without}


# ------------------------------------------------------------------------------------- 3. steering
def _zscore(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(
        np.asarray(x, dtype=np.float64), nan=float(np.nanmean(x)) if np.isfinite(x).any() else 0.0
    )
    return (x - x.mean()) / (x.std() + 1e-9)


def _similarity(engine: Engine, items: np.ndarray, anchors: list[int]) -> np.ndarray:
    """For each item, its highest similarity to one of ``anchors``: co-watching cosine and story cosine
    (when the bundle has text vectors), averaged."""
    anchors = [a for a in anchors if a < engine.n_items]
    if not anchors or not items.size:
        return np.zeros(items.size)
    model = items < engine.n_items
    co = np.zeros((items.size, len(anchors)))
    co[model] = engine.item_sim[np.ix_(items[model], anchors)]
    text = engine.text_emb
    if text is None:
        return co.max(axis=1)
    story = np.clip(text[items] @ text[anchors].T, 0.0, None)
    return (0.5 * co + 0.5 * story).max(axis=1)


def steer(
    engine: Engine,
    history: list[int],
    exclude: set[int] | None = None,
    k: int = 20,
    more: list[int] | None = None,
    less: list[int] | None = None,
    era: float = 0.0,
    popularity: float = 0.0,
    genres_up: list[str] | None = None,
    genres_down: list[str] | None = None,
) -> list[Recommendation]:
    """The user's picks, turned the way they ask: the ranker's scores (standardised per list) plus
    2 x similarity to the "more like" films, minus 2 x similarity to the "less like" ones, era x the
    standardised release year (+1 newer, -1 older), popularity x standardised log popularity (+1 popular,
    -1 niche), and +-0.8 per genre asked up or down. The "more like" films' 30 nearest neighbours join the
    candidates, so films the models had not proposed can appear."""
    more, less = list(more or []), list(less or [])
    known = [h for h in history if h < engine.n_items]
    if not known and not more:
        return []
    base = known or [m for m in more if m < engine.n_items]
    extra = np.unique(np.concatenate([engine.nb_idx[m][:30] for m in more if m < engine.n_items] or [[]]))
    table = engine.features(base, extra_items=extra.astype(np.int64) if extra.size else None)
    skip = set(exclude or ()) | set(history) | set(more) | set(less)
    keep = np.array([int(i) not in skip for i in table.items], dtype=bool)
    items = table.items[keep].astype(np.int64)
    if not items.size:
        return []
    score = _zscore(engine.ranker.predict(table.X)[keep])
    sim_more = _similarity(engine, items, more)
    score = score + 2.0 * sim_more - 2.0 * _similarity(engine, items, less)
    if era and engine.years is not None:
        score = score + float(np.clip(era, -1, 1)) * _zscore(engine.years[items])
    if popularity:
        score = score + float(np.clip(popularity, -1, 1)) * _zscore(np.log1p(engine.popularity[items]))
    if (genres_up or genres_down) and engine.genres_dense is not None:
        names = engine.genre_names
        up = [names.index(g) for g in genres_up or [] if g in names]
        down = [names.index(g) for g in genres_down or [] if g in names]
        g = engine.genres_dense[items]
        score = score + 0.8 * g[:, up].sum(axis=1) - 0.8 * g[:, down].sum(axis=1)
    title = engine.items["title"].to_numpy()
    out = []
    for j in np.argsort(-score, kind="stable")[:k]:
        i = int(items[j])
        if more and sim_more[j] >= 0.3:
            anchor = max(
                (m for m in more if m < engine.n_items),
                key=lambda m: _similarity(engine, np.array([i]), [m])[0],
            )
            reason = f"Like {title[anchor]}, as you asked"
        else:
            reason = engine.explain(i, base)
        out.append(engine._rec(i, float(score[j]), reason))
    return out


def taste_profile(engine: Engine, history: list[int]) -> dict:
    """What the engine knows of a taste: genres, people, languages, eras and how mainstream it is."""
    films = [int(h) for h in history if 0 <= int(h) < len(engine.items)]
    if not films:
        return {
            "films": 0,
            "genres": [],
            "directors": [],
            "actors": [],
            "languages": [],
            "decades": [],
            "mainstream": None,
        }
    genre_counts = pd.Series([g for h in films for g in engine.items["genres"].iloc[h]]).value_counts()
    people: dict[str, dict[str, int]] = {"director": {}, "cast": {}}
    for h in films:
        for role, name in engine.kg_people.get(h, []):
            if role in people:
                people[role][name] = people[role].get(name, 0) + 1
    langs = pd.Series([language_of(engine, h) for h in films if language_of(engine, h)]).value_counts()
    years = engine.items["year"].iloc[films].dropna().astype(int)
    decades = (years // 10 * 10).value_counts().sort_index()
    model = [h for h in films if h < engine.n_items]
    mainstream = None
    if model:
        pop = np.log1p(engine.popularity[: engine.n_items])
        mainstream = float(np.mean([(pop < pop[h]).mean() for h in model]))
    n = len(films)

    def top(d: dict[str, int], k: int) -> list[dict]:
        return [
            {"name": name, "films": c} for name, c in sorted(d.items(), key=lambda kv: -kv[1])[:k] if c >= 2
        ]

    return {
        "films": n,
        "genres": [{"name": g, "share": float(c / n)} for g, c in genre_counts.head(8).items()],
        "directors": top(people["director"], 6),
        "actors": top(people["cast"], 8),
        "languages": [{"name": lang, "share": float(c / n)} for lang, c in langs.head(6).items()],
        "decades": [{"name": f"{d}s", "share": float(c / len(years))} for d, c in decades.items()]
        if len(years)
        else [],
        "mainstream": mainstream,
    }


# ------------------------------------------------------------------------------------- 4. private mode
def private_model(engine: Engine) -> tuple[dict, bytes] | None:
    """What a browser needs to recommend on its own: every film (id, title, year, two genres, poster or
    not, popularity), the iALS factors as little-endian float32 rows in the same order, the fold-in's
    Gram matrix (Q'Q + reg I over the models' films) and alpha. The browser folds a history over the
    models' films (rows < n_model), exactly like the server's iALS, and scores every row."""
    scorer = engine.scorers.get("ials")
    factors = _all_factors(engine)
    if scorer is None or factors is None:
        return None
    n = len(factors)
    items = engine.items.iloc[:n]
    poster = items["poster"].notna().to_numpy() if "poster" in items else np.zeros(n, dtype=bool)
    films = [
        [int(m), str(t), None if pd.isna(y) else int(y), list(g)[:2], bool(p), int(n)]
        for m, t, y, g, p, n in zip(
            items["movie_id"],
            items["title"],
            items["year"],
            items["genres"],
            poster,
            items["popularity"],
            strict=True,
        )
    ]
    meta = {
        "version": f"{engine.manifest.get('created', '')}-{n}",
        "dim": int(factors.shape[1]),
        "n_model": int(engine.n_items),
        "alpha": float(scorer.alpha),
        "gram": [float(x) for x in scorer.gram.ravel()],
        "films": films,
    }
    return meta, np.ascontiguousarray(factors, dtype="<f4").tobytes()
