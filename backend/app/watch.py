"""Where to watch a film: the services that stream, rent or sell it in the viewer's country, with links.

Two free sources, because no free source does both jobs:
- **TMDB's watch providers**: JustWatch's data, per country, refreshed daily. It says which services carry
  the film in India today, by subscription, free, with ads, to rent or to buy. It needs a free TMDB key
  (REDBOX_TMDB_API_KEY or REDBOX_TMDB_READ_TOKEN).
- **Wikidata** (no key): the film's own page on a service (Netflix, Prime Video, JioHotstar...). A page is
  not proof that the film streams in your country today: many Netflix ids date from its DVD rental, and a
  title moves between services every month. So without TMDB, these are shown as the film's pages, and
  the viewer is sent to JustWatch for the live list.

Each service links to the film's own page there when Wikidata knows it, else to JustWatch's list for the
film. Lookups are cached on disk: Wikidata for 30 days, TMDB for a day; a failed lookup is not cached.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import quote

import requests

from app.settings import Settings

log = logging.getLogger("redbox.watch")

WIKIDATA_API = "https://www.wikidata.org/w/api.php"
TMDB_API = "https://api.themoviedb.org/3"
TMDB_LOGO = "https://image.tmdb.org/t/p/w92"
USER_AGENT = "RedBoxRecommender/1.0 (film recommender; where to watch; python-requests)"
NEW_ID_OFFSET = 1_000_000_000  # new films' ids: this + their Wikidata number (recsys.serving.newfilms)
WIKIDATA_FOR = timedelta(days=30)
TMDB_FOR = timedelta(days=1)
TIMEOUT = 8.0


@dataclass(frozen=True)
class Service:
    key: str
    name: str
    ids: tuple[tuple[str, str], ...]  # (Wikidata property, URL template), in order of preference
    match: tuple[str, ...]  # words in a TMDB/JustWatch provider name (lower case, letters only)
    page_without_tmdb: bool  # worth showing as a "page" from Wikidata alone


# Order matters for matching: "Disney Plus Hotstar" is JioHotstar, not Disney+.
SERVICES = (
    Service(
        "jiohotstar",
        "JioHotstar",
        (("P11049", "https://www.hotstar.com/$1"),),
        ("hotstar", "jiocinema"),
        True,
    ),
    Service("netflix", "Netflix", (("P1874", "https://www.netflix.com/title/$1"),), ("netflix",), True),
    Service(
        "prime",
        "Prime Video",
        (
            ("P14440", "https://www.primevideo.com/detail/$1"),
            ("P8055", "https://www.amazon.com/gp/video/detail/$1"),
        ),
        ("primevideo", "amazonvideo", "amazon"),
        True,
    ),
    Service("disney", "Disney+", (("P7595", "https://www.disneyplus.com/movies/wd/$1"),), ("disney",), False),
    Service(
        "appletv", "Apple TV", (("P9586", "https://tv.apple.com/movie/$1"),), ("appletv", "itunes"), True
    ),
    Service(
        "googleplay",
        "Google Play Movies",
        (("P6562", "https://play.google.com/store/movies/details?id=$1"),),
        ("googleplay",),
        True,
    ),
    Service("mubi", "MUBI", (("P7299", "https://mubi.com/films/$1"),), ("mubi",), False),
    Service("hulu", "Hulu", (("P6466", "https://www.hulu.com/movie/$1"),), ("hulu",), False),
    Service("tubi", "Tubi", (("P7760", "https://tubitv.com/movies/$1"),), ("tubi",), False),
)
KINDS = (("flatrate", "stream"), ("free", "free"), ("ads", "ads"), ("rent", "rent"), ("buy", "buy"))


def service_for(provider_name: str) -> Service | None:
    """The service a TMDB/JustWatch provider name belongs to ("Netflix basic with Ads" is Netflix)."""
    name = re.sub(r"[^a-z]", "", provider_name.lower())
    return next((s for s in SERVICES if any(w in name for w in s.match)), None)


def justwatch_search(title: str, region: str) -> str:
    """JustWatch's page for a title in a country (its paths use "uk" for the United Kingdom)."""
    country = {"GB": "uk"}.get(region, region.lower())
    return f"https://www.justwatch.com/{country}/search?q={quote(title)}"


def trailer_search(title: str, year: int | None) -> str:
    return "https://www.youtube.com/results?search_query=" + quote(
        f"{title} {year or ''} official trailer".strip()
    )


def links_from_claims(claims: dict) -> tuple[dict[str, str], int | None]:
    """The film's page on each service ({service key: URL}) and its TMDB id, from its Wikidata claims."""

    def first(prop: str) -> str | None:
        for claim in claims.get(prop, []):
            value = claim.get("mainsnak", {}).get("datavalue", {}).get("value")
            if isinstance(value, str) and value.strip() and claim.get("rank") != "deprecated":
                return value.strip()
        return None

    links: dict[str, str] = {}
    for service in SERVICES:
        for prop, template in service.ids:
            if value := first(prop):
                links[service.key] = template.replace("$1", quote(value, safe="/:._-"))
                break
    tmdb = first("P4947")
    return links, int(tmdb) if tmdb and tmdb.isdigit() else None


class WatchFinder:
    """Finds where a film can be watched, with a disk cache per film (safe to share between threads)."""

    def __init__(self, settings: Settings):
        self.cache = Path(settings.watch_cache_dir)
        self.tmdb_key = settings.tmdb_api_key or os.environ.get("TMDB_API_KEY")
        self.tmdb_token = settings.tmdb_read_token or os.environ.get("TMDB_READ_TOKEN")
        self.region = settings.watch_region
        self._session = requests.Session()
        self._session.headers["User-Agent"] = USER_AGENT
        self._lock = threading.Lock()

    @property
    def tmdb_enabled(self) -> bool:
        return bool(self.tmdb_key or self.tmdb_token)

    # -- the disk cache: one small JSON file per film --------------------------------------------------
    def _read(self, movie_id: int) -> dict:
        try:
            return json.loads((self.cache / f"{movie_id}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _write(self, movie_id: int, entry: dict) -> None:
        """Save a film's entry. The cache is a convenience: a full or read-only disk only means the next
        view asks the sources again, never a failed answer."""
        with self._lock:
            try:
                self.cache.mkdir(parents=True, exist_ok=True)
                tmp = self.cache / f"{movie_id}.{threading.get_ident()}.part"
                tmp.write_text(json.dumps(entry), encoding="utf-8")
                tmp.replace(self.cache / f"{movie_id}.json")
            except OSError as e:
                log.warning("where-to-watch cache not written for film %d: %s", movie_id, e)

    @staticmethod
    def _fresh(part: dict | None, ttl: timedelta) -> bool:
        if not part or "at" not in part:
            return False
        return datetime.now(UTC) - datetime.fromisoformat(part["at"]) < ttl

    # -- the sources --------------------------------------------------------------------------------------
    def _wikidata(self, movie_id: int, imdb_id: str | None) -> dict:
        """{"links": {service: URL}, "tmdb_id": int | None} from the film's Wikidata item: new films carry
        their Wikidata number in their id; the catalogue's films are found by IMDb id."""
        if movie_id >= NEW_ID_OFFSET:
            qid = f"Q{movie_id - NEW_ID_OFFSET}"
        elif imdb_id and str(imdb_id).isdigit():
            found = self._session.get(
                WIKIDATA_API,
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": f"haswbstatement:P345=tt{str(imdb_id).zfill(7)}",
                    "srlimit": 1,
                    "format": "json",
                },
                timeout=TIMEOUT,
            )
            found.raise_for_status()
            hits = found.json().get("query", {}).get("search", [])
            if not hits:
                return {"links": {}, "tmdb_id": None}
            qid = hits[0]["title"]
        else:
            return {"links": {}, "tmdb_id": None}
        r = self._session.get(
            WIKIDATA_API,
            params={"action": "wbgetentities", "ids": qid, "props": "claims", "format": "json"},
            timeout=TIMEOUT,
        )
        r.raise_for_status()
        claims = r.json().get("entities", {}).get(qid, {}).get("claims", {})
        links, tmdb_id = links_from_claims(claims)
        return {"links": links, "tmdb_id": tmdb_id}

    def _tmdb(self, tmdb_id: int) -> dict:
        """TMDB's watch providers for the film: {country: {"link", "flatrate", "rent", "buy", ...}}."""
        headers = {"accept": "application/json"}
        params = {}
        if self.tmdb_token:
            headers["Authorization"] = f"Bearer {self.tmdb_token}"
        else:
            params["api_key"] = self.tmdb_key
        r = self._session.get(
            f"{TMDB_API}/movie/{tmdb_id}/watch/providers", params=params, headers=headers, timeout=TIMEOUT
        )
        if r.status_code == 404:
            return {}
        r.raise_for_status()
        return r.json().get("results", {})

    def _cached(self, movie_id: int, entry: dict, part: str, ttl: timedelta, fetch) -> dict | None:
        """entry[part], refreshed with ``fetch()`` when missing or stale; None if it can't be fetched now
        (a stale copy is used then, if there is one)."""
        if self._fresh(entry.get(part), ttl):
            return entry[part]["data"]
        try:
            data = fetch()
        except (requests.RequestException, ValueError) as e:
            log.info("film %d: %s lookup failed (%s)", movie_id, part, e)
            return entry.get(part, {}).get("data")
        entry[part] = {"at": datetime.now(UTC).isoformat(), "data": data}
        self._write(movie_id, entry)
        return data

    # -- the answer -----------------------------------------------------------------------------------------
    def find(
        self,
        movie_id: int,
        title: str,
        year: int | None,
        imdb_id: str | None,
        tmdb_id: int | None,
        region: str | None = None,
    ) -> dict:
        region = (region or self.region).upper()
        entry = self._read(movie_id)
        facts = self._cached(
            movie_id, entry, "wikidata", WIKIDATA_FOR, lambda: self._wikidata(movie_id, imdb_id)
        )
        links: dict[str, str] = (facts or {}).get("links", {})
        tmdb_id = tmdb_id or (facts or {}).get("tmdb_id")
        more = justwatch_search(title, region)
        offers: list[dict] = []
        source, checked = "none", None

        regions = None
        if self.tmdb_enabled and tmdb_id:
            regions = self._cached(movie_id, entry, "tmdb", TMDB_FOR, lambda: self._tmdb(int(tmdb_id)))
        if regions is not None:
            source, checked = "justwatch", entry.get("tmdb", {}).get("at")
            here = regions.get(region) or {}
            more = here.get("link") or more
            for field, kind in KINDS:
                for p in sorted(here.get(field, []), key=lambda p: p.get("display_priority", 999)):
                    service = service_for(p.get("provider_name", ""))
                    direct = links.get(service.key) if service else None
                    offers.append(
                        {
                            "service": p.get("provider_name", ""),
                            "kind": kind,
                            "url": direct or more,
                            "direct": bool(direct),
                            "logo": f"{TMDB_LOGO}{p['logo_path']}" if p.get("logo_path") else None,
                        }
                    )
        elif links:
            source, checked = "wikidata", entry.get("wikidata", {}).get("at")
            offers = [
                {"service": s.name, "kind": "page", "url": links[s.key], "direct": True, "logo": None}
                for s in SERVICES
                if s.page_without_tmdb and s.key in links
            ]
        return {
            "region": region,
            "source": source,
            "offers": offers,
            "more_url": more,
            "trailer_url": trailer_search(title, year),
            "checked_at": checked,
        }
