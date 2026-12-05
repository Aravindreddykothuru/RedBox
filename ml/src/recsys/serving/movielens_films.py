"""MovieLens films the app lacked, added so their ratings can train them.

The models' catalogue keeps MovieLens-32M's films with at least 20 likes since 2018 (the k-core), so a
film most people rated before 2018 was not in the app at all: Les Misérables (1995), Circle of Friends,
A Christmas Carol (1938) and some 9,900 more with 10 likes or more. They are added the way films from
Wikipedia are (new_items): with their English Wikipedia article's poster and summary, their original
language from Wikidata, MovieLens's viewer keywords and genres, and a text vector. newfilms_ratings then
trains each one on its MovieLens ratings, so the app can recommend every MovieLens film enough viewers
liked.

Their ids follow the added films' scheme (NEW_ID_OFFSET + Wikidata number), so ratings, where to watch,
posters and the warm-up from the app's ratings treat them like the other added films. Films with no
English Wikipedia article are left out.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from recsys.data.movielens import ml32m_genres, split_title
from recsys.data.versions import app_language, fetch_versions, main_language
from recsys.data.wikipedia import (
    NEW_ID_OFFSET,
    WIKIDATA,
    _article,
    _get,
    _session,
    describes_film,
    wikipedia_pages,
)
from recsys.serving.engine import Engine
from recsys.serving.newfilms import (
    embed_vectors,
    item_encoder,
    predict_factors,
    text_mapping,
    write_new_items,
)

log = logging.getLogger(__name__)
MIN_LIKES = 10


def missing_films(
    engine: Engine, raw_dir: Path, min_likes: int = MIN_LIKES, threshold: float = 4.0
) -> pd.DataFrame:
    """MovieLens films the app has neither in its catalogue nor among its added films (by IMDb id), with at
    least ``min_likes`` likes (ratings of ``threshold`` or more) over all years: movieId, imdb ("tt..."),
    title, year, genres, likes; most liked first."""
    have = set(pd.to_numeric(engine.items["imdb_id"], errors="coerce").dropna().astype("int64"))
    catalogue = set(engine.items["movie_id"].iloc[: engine.n_items].astype("int64"))
    links = pd.read_csv(raw_dir / "links.csv", usecols=["movieId", "imdbId"]).dropna()
    links = links[~links["movieId"].isin(catalogue) & ~links["imdbId"].astype("int64").isin(have)]
    ratings = pd.read_csv(
        raw_dir / "ratings.csv",
        usecols=["movieId", "rating"],
        dtype={"movieId": "int32", "rating": "float32"},
    )
    likes = ratings.loc[ratings["rating"] >= threshold, "movieId"].value_counts()
    del ratings
    films = links.assign(likes=links["movieId"].map(likes).fillna(0).astype("int64"))
    films = films[films["likes"] >= min_likes]
    movies = pd.read_csv(raw_dir / "movies.csv").set_index("movieId")
    parsed = films["movieId"].map(lambda m: split_title(movies["title"].get(m, "")))
    return pd.DataFrame(
        {
            "movieId": films["movieId"].astype("int64").to_numpy(),
            "imdb": "tt" + films["imdbId"].astype("int64").astype(str).str.zfill(7).to_numpy(),
            "title": parsed.map(lambda t: t[0]).to_numpy(),
            "year": pd.array(parsed.map(lambda t: t[1]).tolist(), dtype="Int16"),
            "genres": films["movieId"].map(lambda m: ml32m_genres(movies["genres"].get(m, ""))).to_numpy(),
            "likes": films["likes"].to_numpy(),
        }
    ).sort_values("likes", ascending=False, ignore_index=True)


def wikidata_details(imdb_ids: list[str], batch: int = 200) -> dict[str, tuple[str, str, int]]:
    """IMDb id -> (Wikidata id, English Wikipedia article, how many Wikipedias cover the film)."""
    s = _session()
    out: dict[str, tuple[str, str, int]] = {}
    for i in range(0, len(imdb_ids), batch):
        values = " ".join(f'"{x}"' for x in imdb_ids[i : i + batch])
        query = f"""SELECT ?imdb ?film ?article ?links WHERE {{
          VALUES ?imdb {{ {values} }}
          ?film wdt:P345 ?imdb ; wikibase:sitelinks ?links .
          ?article schema:about ?film ; schema:isPartOf <https://en.wikipedia.org/> .
        }}"""
        for b in _get(s, WIKIDATA, {"query": query, "format": "json"})["results"]["bindings"]:
            out.setdefault(
                b["imdb"]["value"],
                (
                    b["film"]["value"].rsplit("/", 1)[1],
                    _article(b["article"]["value"]),
                    int(b["links"]["value"]),
                ),
            )
        log.info("Wikidata: %d / %d IMDb ids looked up", min(i + batch, len(imdb_ids)), len(imdb_ids))
    return out


def with_details(films: pd.DataFrame, cache_dir: Path) -> pd.DataFrame:
    """``films`` (missing_films) with their Wikidata id, poster, summary, original language and Wikipedia
    count. The articles and languages are cached in ``cache_dir`` (resumable: a rerun skips what is
    there). Films with no English article are dropped; a summary that is not about this film (an article
    that became a redirect) is dropped with its poster."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    details_path = cache_dir / "movielens_films_wikidata.json"
    details = json.loads(details_path.read_text(encoding="utf-8")) if details_path.exists() else {}
    todo = [x for x in films["imdb"] if x not in details]
    if todo:
        found = wikidata_details(todo)
        details.update({x: found.get(x) for x in todo})
        details_path.write_text(json.dumps(details), encoding="utf-8")
    films = films[films["imdb"].map(lambda x: details.get(x) is not None)].copy()
    films["wikidata"] = films["imdb"].map(lambda x: details[x][0])
    films["article"] = films["imdb"].map(lambda x: details[x][1])
    films["links"] = films["imdb"].map(lambda x: details[x][2]).astype("int32")
    films = films.drop_duplicates("wikidata")
    pages = wikipedia_pages(sorted(set(films["article"])), cache=cache_dir / "movielens_films_pages.json")
    films["summary"] = films["article"].map(lambda t: pages.get(t, {}).get("summary"))
    films["poster_url"] = films["article"].map(lambda t: pages.get(t, {}).get("poster"))
    # a summary about something else (a person, a list): the article is not this film's; no summary at
    # all says nothing against the poster
    wrong = [
        isinstance(s, str) and not describes_film(s, None if pd.isna(y) else int(y))
        for s, y in zip(films["summary"], films["year"], strict=True)
    ]
    films.loc[np.asarray(wrong, dtype=bool), ["summary", "poster_url"]] = None
    languages = fetch_versions(list(films["wikidata"]), cache=cache_dir / "versions_cache.json")
    films["language"] = [
        main_language([app_language(x) for x in languages.get(q, {}).get("languages", [])], s)
        for q, s in zip(films["wikidata"], films["summary"], strict=True)
    ]
    return films.reset_index(drop=True)


def movielens_rows(films: pd.DataFrame, keywords: dict[int, list[str]]) -> pd.DataFrame:
    """Bundle rows (new_items.parquet's columns) for films from with_details."""
    return pd.DataFrame(
        {
            "movie_id": [NEW_ID_OFFSET + int(q[1:]) for q in films["wikidata"]],
            "title": films["title"].to_numpy(),
            "year": pd.array(films["year"], dtype="Int16"),
            "genres": [list(g) for g in films["genres"]],
            "popularity": 0,
            "imdb_id": films["imdb"].str.removeprefix("tt").to_numpy(),
            "poster": films["poster_url"].to_numpy(),
            "overview": films["summary"].to_numpy(),
            "overview_source": "wikipedia",
            "language": films["language"].to_numpy(),
            "links": films["links"].astype("int32").to_numpy(),
            "keywords": [list(keywords.get(int(m), [])) for m in films["movieId"]],
        }
    )


def add_movielens_films(
    engine: Engine, raw_dir: Path, cache_dir: Path, min_likes: int = MIN_LIKES, encoder=None
) -> dict:
    """Add to the engine, and save into its bundle, the MovieLens films it lacks with at least
    ``min_likes`` likes: rows, text vectors and the story's guess of their factors (training on their
    ratings follows: newfilms_ratings.train_on_movielens)."""
    from recsys.content.keywords import load_keywords

    films = missing_films(engine, raw_dir, min_likes)
    asked = len(films)
    films = with_details(films, cache_dir)
    films = films[~films["wikidata"].map(lambda q: NEW_ID_OFFSET + int(q[1:]) in engine.movie_to_idx)]
    if films.empty:
        return {"missing": asked, "added": 0}
    rows = movielens_rows(films, load_keywords(films["movieId"].tolist()))
    vectors = embed_vectors(
        encoder or item_encoder(engine),
        zip(rows["title"], rows["year"], rows["genres"], rows["keywords"], rows["overview"], strict=True),
    )
    factors = predict_factors(text_mapping(engine)[0], vectors.astype(np.float64))
    engine.add_new_films(rows, factors, vectors)
    write_new_items(engine)
    info = {
        "missing": asked,
        "added": len(rows),
        "with_poster": int(rows["poster"].notna().sum()),
        "with_summary": int(rows["overview"].notna().sum()),
        "with_language": int(rows["language"].notna().sum()),
    }
    log.info("MovieLens films added: %s", info)
    return info
