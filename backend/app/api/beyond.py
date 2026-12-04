"""What today's streaming apps do not do (recsys/serving/beyond.py): a film's versions in other
languages and "your taste, in another language"; "what if" explanations; steering your own picks; and
private mode, where the browser computes recommendations itself from a model it downloads."""

from __future__ import annotations

import gzip
import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from recsys.serving.engine import Engine
from sqlalchemy.orm import Session

from app import schemas
from app.auth import current_user
from app.services import get_db, get_engine, item_index, movie, recs, user_history
from app.settings import Settings, get_settings

router = APIRouter()


@router.get("/movies/{movie_id}/versions", response_model=schemas.VersionsOut, tags=["movies"])
def versions(movie_id: int, engine: Engine = Depends(get_engine)) -> schemas.VersionsOut:
    """The film's original language and its versions in other languages (remakes and originals). Public."""
    item = item_index(engine, movie_id)
    out = []
    for v in engine.film_versions(item):
        in_app = v["item"] is not None and v["item"] < len(engine.items)
        out.append(
            schemas.FilmVersion(
                title=engine.items["title"].iloc[v["item"]] if in_app else v["title"],
                year=v["year"],
                language=v["language"],
                movie_id=int(engine.items["movie_id"].iloc[v["item"]]) if in_app else None,
                url=None if in_app else v["url"],
            )
        )
    return schemas.VersionsOut(language=engine.film_language(item), versions=out)


@router.get("/bridge/languages", response_model=list[schemas.LanguageCount], tags=["recommendations"])
def bridge_languages(engine: Engine = Depends(get_engine)) -> list[schemas.LanguageCount]:
    """Languages with at least 30 films, most films first. Public."""
    return [schemas.LanguageCount(language=lang, films=n) for lang, n in engine.bridge_languages()]


@router.get("/recommendations/bridge", response_model=schemas.BridgeOut, tags=["recommendations"])
def bridge(
    language: str | None = Query(None, description="e.g. Tamil; omit for the language you watch least"),
    k: int = Query(20, ge=1, le=50),
    engine: Engine = Depends(get_engine),
    db: Session = Depends(get_db),
    user: uuid.UUID = Depends(current_user),
    settings: Settings = Depends(get_settings),
) -> schemas.BridgeOut:
    """Your taste, in another language: that language's films ranked in the models' shared taste space
    for your history, with versions of films you liked first."""
    languages = engine.bridge_languages()
    names = [lang for lang, _ in languages]
    if language is not None and language not in names:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"no films to bridge to in {language!r}")
    liked, seen = user_history(db, engine, user, settings.positive_threshold)
    if language is None:  # the biggest language you rarely watch
        mine = [engine.film_language(i) for i in liked]
        language = next((lang for lang in names if mine.count(lang) < max(1, 0.2 * len(mine))), None)
    items = engine.bridge(liked, language, k=k, exclude=seen) if language else []
    return schemas.BridgeOut(
        language=language,
        languages=[schemas.LanguageCount(language=lang, films=n) for lang, n in languages],
        items=recs(engine, items),
    )


@router.get("/recommendations/whatif/{movie_id}", response_model=schemas.WhatIfOut, tags=["recommendations"])
def whatif(
    movie_id: int,
    engine: Engine = Depends(get_engine),
    db: Session = Depends(get_db),
    user: uuid.UUID = Depends(current_user),
    settings: Settings = Depends(get_settings),
) -> schemas.WhatIfOut:
    """Which liked films really cause this recommendation: its rank again without each of those most
    likely to matter (counterfactual explanation). 404 when the ranker does not score the film for you."""
    item = item_index(engine, movie_id)
    liked, seen = user_history(db, engine, user, settings.positive_threshold)
    out = engine.whatif(item, liked, exclude=seen)
    if out is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "this film is not among your candidates")
    return schemas.WhatIfOut(
        rank=out["rank"],
        candidates=out["candidates"],
        without=[schemas.WhatIfPart(movie=movie(engine, w["item"]), rank=w["rank"]) for w in out["without"]],
    )


@router.post("/recommendations/steer", response_model=list[schemas.Recommendation], tags=["recommendations"])
def steer(
    body: schemas.SteerIn,
    engine: Engine = Depends(get_engine),
    db: Session = Depends(get_db),
    user: uuid.UUID = Depends(current_user),
    settings: Settings = Depends(get_settings),
) -> list[schemas.Recommendation]:
    """Your picks, turned the way you ask: more or less like some films, newer or older, more popular or
    more niche, genres up or down."""
    liked, seen = user_history(db, engine, user, settings.positive_threshold)
    out = engine.steer(
        liked,
        exclude=seen,
        k=body.k,
        more=engine.to_idx(body.more),
        less=engine.to_idx(body.less),
        era=body.era,
        popularity=body.popularity,
        genres_up=body.genres_up,
        genres_down=body.genres_down,
    )
    return recs(engine, out)


@router.get("/me/taste", response_model=schemas.TasteOut, tags=["me"])
def taste(
    engine: Engine = Depends(get_engine),
    db: Session = Depends(get_db),
    user: uuid.UUID = Depends(current_user),
    settings: Settings = Depends(get_settings),
) -> schemas.TasteOut:
    """What Red Box thinks your taste is: genres, directors, actors, languages, decades, how mainstream."""
    liked, _ = user_history(db, engine, user, settings.positive_threshold)
    return schemas.TasteOut(**engine.taste(liked))


_GZIPPED: dict[str, tuple[str, bytes, bytes]] = {}


def _private(engine: Engine) -> tuple[dict, bytes]:
    model = engine.private_model()
    if model is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "private mode needs the iALS model")
    return model


@router.get("/private/model.json", tags=["private mode"])
def private_model(request: Request, engine: Engine = Depends(get_engine)) -> Response:
    """Everything a browser needs to recommend on its own, except the factors: every film (id, title,
    year, two genres, has a poster, popularity), the fold-in's Gram matrix and alpha. Public, cached by
    version."""
    import json

    meta, _ = _private(engine)
    version = meta["version"]
    cached = _GZIPPED.get("model")
    if cached is None or cached[0] != version:
        raw = json.dumps(meta, separators=(",", ":")).encode()
        _GZIPPED["model"] = cached = (version, raw, gzip.compress(raw, 6))
    headers = {"Cache-Control": "public, max-age=86400", "ETag": f'"{version}"', "Vary": "Accept-Encoding"}
    if "gzip" in request.headers.get("accept-encoding", ""):
        return Response(
            cached[2], media_type="application/json", headers=headers | {"Content-Encoding": "gzip"}
        )
    return Response(cached[1], media_type="application/json", headers=headers)


@router.get("/private/factors.bin", tags=["private mode"])
def private_factors(engine: Engine = Depends(get_engine)) -> Response:
    """The iALS item factors, little-endian float32, one row of `dim` numbers per film of model.json."""
    meta, blob = _private(engine)
    headers = {"Cache-Control": "public, max-age=86400", "ETag": f'"{meta["version"]}"'}
    return Response(blob, media_type="application/octet-stream", headers=headers)
