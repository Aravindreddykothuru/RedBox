"""Things today's streaming apps do not do, served by the same engine (Engine wraps each one).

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
5. **Your own languages.** A viewer who watches Telugu films only gets Telugu films in every list,
   although the models were trained on two Telugu films. The hybrid ranks the films it knows; the shared
   iALS taste space ranks the rest (the added films by their story's factors), and the two are mixed in
   proportion to how many of those languages' films each one covers.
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
    scores = engine.taste_scores(u, pool)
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


# ------------------------------------------------------------------------------- 5. your own languages
def languages_array(engine: Engine) -> np.ndarray:
    """Every film's language in item order (None when unknown), rebuilt when films are added."""
    items = engine.items
    cached = getattr(engine, "_language_cache", None)
    if cached is not None and len(cached) == len(items):
        return cached
    own = items["language"].to_numpy(dtype=object) if "language" in items else np.full(len(items), None)
    out = np.array(own, dtype=object)
    known = min(len(items), len(engine.item_language))
    out[:known] = engine.item_language[:known]
    engine._language_cache = out
    return out


def language_mask(engine: Engine, languages) -> np.ndarray:
    """Which films are in one of ``languages`` (None: every film, of any language or none known)."""
    if languages is None:
        return np.ones(len(engine.items), dtype=bool)
    return pd.Series(languages_array(engine)).isin(set(languages)).to_numpy()


def _known(engine: Engine, pool: np.ndarray) -> np.ndarray:
    """How widely known each film of ``pool`` is, 0 to 1: its MovieLens popularity for the models' films,
    the number of Wikipedia language editions about it for the added ones (each scaled within its kind)."""
    out = np.zeros(len(pool))
    model = pool < engine.n_items
    if model.any():
        top = max(float(np.log1p(engine.popularity.max())), 1.0)
        out[model] = np.log1p(engine.popularity[pool[model]].astype(np.float64)) / top
    if (~model).any() and "links" in engine.items:
        links = pd.to_numeric(engine.items["links"], errors="coerce").fillna(0).to_numpy(dtype=np.float64)
        top = max(float(np.log1p(links[engine.n_items :].max())), 1.0)
        out[~model] = np.log1p(links[pool[~model]]) / top
    return out


def _genre_match(engine: Engine, pool: np.ndarray, genres) -> np.ndarray:
    wanted = set(genres or ())
    if not wanted:
        return np.zeros(len(pool))
    film_genres = engine.items["genres"].to_numpy()
    return np.array([len(wanted & set(film_genres[i])) / max(len(film_genres[i]), 1) for i in pool])


def _anchor(engine: Engine, item: int, liked: np.ndarray) -> int | None:
    """The liked film whose story is nearest this film's (what "like <title>" names)."""
    text = engine.text_emb
    if text is None or not liked.size or item >= len(text) or not np.any(text[item]):
        return None
    liked = liked[liked < len(text)]
    return int(liked[int(np.argmax(text[liked] @ text[item]))]) if liked.size else None


def _taste_ranked(
    engine: Engine,
    taste: list[int],
    mask: np.ndarray,
    skip: set[int],
    n: int,
    genres=None,
    name_language: bool = True,
) -> list[Recommendation]:
    """The films of ``mask`` in the shared iALS taste space, best first: against the viewer's taste vector
    (their liked films, the added ones by their current factors), or, with no taste yet, the most widely
    known first (those in the genres they picked ahead). ``name_language``: the reasons say the film's
    language (for lists kept to some languages; not for every-language picks)."""
    factors = _all_factors(engine)
    if factors is None:
        return []
    pool = np.flatnonzero(mask[: len(factors)])
    pool = pool[np.array([int(i) not in skip for i in pool], dtype=bool)] if pool.size else pool
    if not pool.size:
        return []
    langs, title = languages_array(engine), engine.items["title"].to_numpy()
    u = engine._ials_vector(taste) if taste else None
    out = []
    if u is not None and np.any(u):
        scores = engine.taste_scores(u, pool)
        liked = np.array(sorted(set(taste)), dtype=np.int64)
        for j in np.argsort(-scores, kind="stable")[:n]:
            i = int(pool[j])
            anchor = _anchor(engine, i, liked)
            lang = langs[i] if name_language and isinstance(langs[i], str) and langs[i] else None
            if anchor is not None:
                reason = (
                    f"Your taste in {lang}: like {title[anchor]}"
                    if lang
                    else f"Your taste: like {title[anchor]}"
                )
            else:
                reason = f"Your taste, in {lang}" if lang else "Matches your taste"
            out.append(engine._rec(i, float(scores[j]), reason))
        return out
    match = _genre_match(engine, pool, genres)
    scores = _known(engine, pool) + 0.8 * match
    for j in np.argsort(-scores, kind="stable")[:n]:
        i = int(pool[j])
        where = f" in {langs[i]}" if name_language and isinstance(langs[i], str) and langs[i] else ""
        reason = f"Widely known{where}" + (": matches the genres you picked" if match[j] > 0 else "")
        out.append(engine._rec(i, float(scores[j]), reason))
    return out


def _mix(first: list[Recommendation], second: list[Recommendation], share: float, k: int) -> list:
    """Up to k films, ``share`` of them from ``first`` (in order, spread evenly), the rest from ``second``;
    a film in both is shown once. One list runs out: the other fills in."""
    out, used, a, b, from_first = [], set(), 0, 0, 0
    while len(out) < k and (a < len(first) or b < len(second)):
        take_first = b >= len(second) or (a < len(first) and (len(out) + 1) * share - from_first >= 0.5)
        r = first[a] if take_first else second[b]
        a, b = (a + 1, b) if take_first else (a, b + 1)
        if r.item_idx in used:
            continue
        used.add(r.item_idx)
        out.append(r)
        from_first += int(take_first)
    return out


def language_picks(
    engine: Engine,
    history: list[int],
    taste: list[int],
    languages,
    k: int = 20,
    exclude: set[int] | None = None,
    genres: list[str] | None = None,
    lam: float = 1.0,
) -> list[Recommendation]:
    """Top picks in the viewer's own ``languages``. ``history``: their liked films that the models know
    (chronological, for the hybrid); ``taste``: all their liked films, the added ones too.

    Each language gets its own list. The hybrid ranks the language's films among the models' films; the
    shared taste space ranks every film of it. Each gives its share of the list in proportion to how many
    of the language's films it covers: Telugu (2 of the models' films, about 1,700 added) comes almost all
    from the taste space, English (about 6,500 and 1,400) mostly from the hybrid. The languages' lists then
    take turns, each as often as 1 + the viewer's liked films in it: every chosen language shows, even one
    they have not rated yet, and the one they watch most leads."""
    wanted = [x for x in dict.fromkeys(languages) if x]
    mask = language_mask(engine, wanted)
    if not mask.any():
        return []
    skip = set(exclude or ()) | set(history) | set(taste)
    langs = languages_array(engine)
    hybrid: list[Recommendation] = []
    if mask[: engine.n_items].any():
        ask = min(engine.n_items, max(10 * k, 300))
        hybrid = [
            r
            for r in engine.recommend(history, exclude=skip, k=ask, lam=lam, genres=genres)
            if mask[r.item_idx]
        ]
    lists, weights = [], []
    for language in wanted:
        own = language_mask(engine, [language])
        if not own.any():
            continue
        share = float(own[: engine.n_items].sum()) / float(own.sum())
        first = [r for r in hybrid if langs[r.item_idx] == language]
        second = _taste_ranked(engine, taste, own, skip, 3 * k, genres)
        lists.append(_mix(first, second, share, k))
        weights.append(1.0 + sum(1 for h in taste if langs[h] == language))
    return _take_turns(lists, weights, k)


def _take_turns(lists: list[list[Recommendation]], weights: list[float], k: int) -> list[Recommendation]:
    """Up to k films from several lists (each in its order), each list as often as its weight (smooth
    weighted round robin); a film in two lists is shown once, and an empty list drops out."""
    out, used = [], set()
    pos, credit = [0] * len(lists), [0.0] * len(lists)
    while len(out) < k:
        live = [j for j in range(len(lists)) if pos[j] < len(lists[j])]
        if not live:
            break
        for j in live:
            credit[j] += weights[j]
        j = max(live, key=lambda x: credit[x])
        credit[j] -= sum(weights[x] for x in live)
        r = lists[j][pos[j]]
        pos[j] += 1
        if r.item_idx not in used:
            used.add(r.item_idx)
            out.append(r)
    return out


def because_you_liked_in(
    engine: Engine, taste: list[int], languages, k: int = 12, exclude: set[int] | None = None
) -> tuple[Recommendation | None, list[Recommendation]]:
    """Films like the latest liked film in these languages, in these languages: its co-watched
    neighbours when the models know it, then the films nearest its story."""
    mask = language_mask(engine, languages)
    anchors = [h for h in reversed(taste) if mask[h]]
    if not anchors:
        return None, []
    anchor = anchors[0]
    seen = set(exclude or ()) | set(taste)
    picks: list[tuple[int, float]] = []
    if anchor < engine.n_items:
        picks = [
            (int(n), float(s))
            for n, s in zip(engine.nb_idx[anchor], engine.nb_sim[anchor], strict=True)
            if mask[n] and int(n) not in seen
        ][:k]
    text = engine.text_emb
    if len(picks) < k and text is not None and anchor < len(text) and np.any(text[anchor]):
        sims = (text @ text[anchor]).astype(np.float64)
        sims[~mask[: len(sims)]] = -np.inf
        sims[anchor] = -np.inf
        for i in engine._top(sims, seen | {p for p, _ in picks}, k - len(picks)):
            picks.append((int(i), float(sims[i])))
    title = engine.items.iloc[anchor]["title"]
    return engine._rec(anchor, 1.0, ""), [engine._rec(i, s, f"Because you liked {title}") for i, s in picks]


def trending_in(
    engine: Engine, languages, k: int = 20, exclude: set[int] | None = None, since: int | None = None
) -> list[Recommendation]:
    """What many viewers are predicted to watch next, in these languages; the most talked-about new
    releases of them (from ``since`` on) fill the row when the models know too few of their films."""
    mask = language_mask(engine, languages)
    skip = set(exclude or ())
    base = engine.crowd if engine.crowd is not None else engine.popularity
    scores = engine._tie_break(base).astype(np.float64)
    scores[~mask[: len(scores)]] = -np.inf
    reason = (
        "Predicted next for many viewers" if engine.crowd is not None else "Popular with viewers right now"
    )
    out = [engine._rec(i, float(base[i]), reason) for i in engine._top(scores, skip, k)]
    if len(out) < k:
        shown = skip | {r.item_idx for r in out}
        out += engine.new_films([], k=k - len(out), exclude=shown, languages=languages, since=since)
    return out


def onboarding_seeds_in(
    engine: Engine, languages, n: int = 36, exclude: set[int] | None = None, genres: list[str] | None = None
) -> list[Recommendation]:
    """Films to rate first, in these languages: for each language the seeds the models chose (well known
    and divisive), then its most widely known films; the languages take turns so each one is there."""
    skip = set(exclude or ())
    by_language = []
    for language in dict.fromkeys(languages):
        mask = language_mask(engine, [language])
        seeds = [int(i) for i in engine.seeds if mask[i] and int(i) not in skip]
        taken = skip | set(seeds)
        pool = np.flatnonzero(mask)
        pool = pool[np.array([int(i) not in taken for i in pool], dtype=bool)]
        scores = _known(engine, pool) + 0.5 * _genre_match(engine, pool, genres) if pool.size else np.zeros(0)
        rest = [int(pool[j]) for j in np.argsort(-scores, kind="stable")[:n]]
        by_language.append(seeds[:n] + rest)
    out: list[int] = []
    for turn in range(n):
        for films in by_language:
            if turn < len(films) and films[turn] not in out:
                out.append(films[turn])
    return [engine._rec(i, 0.0, "Tell us what you think") for i in out[:n]]


# ------------------------------------------------------------------------------------------ 6. every film
def every_film_picks(
    engine: Engine,
    history: list[int],
    taste: list[int],
    k: int = 20,
    exclude: set[int] | None = None,
    genres=None,
    lam: float = 1.0,
    share: float | None = None,
) -> list[Recommendation]:
    """Top picks over every film, in every language. The hybrid ranks the films it was trained on
    (``history``: the viewer's liked ones among them); the iALS taste space ranks every film, the added
    ones too (``taste``: all the viewer's liked films). The lists are mixed in proportion to the viewer's
    liked films each side knows (or ``share`` of them from the hybrid): a viewer whose likes are all the
    hybrid's films gets its list, as before; one who has liked only added films (Telugu films MovieLens
    never had) gets their taste's picks."""
    skip = set(exclude or ()) | set(history) | set(taste)
    liked = set(taste)
    added = sum(1 for t in liked if t >= engine.n_items)
    hybrid = engine.recommend(history, exclude=skip, k=k, lam=lam, genres=genres)
    if not added and share is None:
        return hybrid
    first = 1.0 - added / len(liked) if share is None else share
    if first >= 1.0:
        return hybrid
    every = np.ones(len(engine.items), dtype=bool)
    ranked = _taste_ranked(engine, taste, every, skip, 3 * k, genres, name_language=False)
    return _mix(hybrid, ranked, first, k)
