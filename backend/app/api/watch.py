"""Where to watch a film (app/watch.py): streaming services with links, for the viewer's country."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Request
from recsys.serving.engine import Engine

from app import schemas
from app.services import _opt, get_engine, item_index
from app.watch import WatchFinder

router = APIRouter()


def get_watch(request: Request) -> WatchFinder:
    return request.app.state.watch


@router.get("/movies/{movie_id}/watch", response_model=schemas.WatchOut, tags=["movies"])
def where_to_watch(
    movie_id: int,
    region: str | None = Query(None, pattern="^[A-Za-z]{2}$", description="country code, e.g. IN or US"),
    engine: Engine = Depends(get_engine),
    watch: WatchFinder = Depends(get_watch),
) -> schemas.WatchOut:
    """Where the film can be watched in a country: the services that stream, rent or sell it (JustWatch's
    data, when the API has a TMDB key), else the film's pages on services (Wikidata), with links. Public."""
    row = engine.items.iloc[item_index(engine, movie_id)]
    year, tmdb = _opt(row, "year"), _opt(row, "tmdb_id")
    return schemas.WatchOut(
        **watch.find(
            movie_id,
            title=str(row["title"]),
            year=None if year is None else int(year),
            imdb_id=_opt(row, "imdb_id"),
            tmdb_id=None if tmdb is None else int(tmdb),
            region=region,
        )
    )
