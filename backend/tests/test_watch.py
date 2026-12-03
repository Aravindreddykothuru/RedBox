"""Where to watch: services and links from TMDB/JustWatch (with a key) or Wikidata (without), cached."""

from __future__ import annotations

import pytest
import requests

from app import watch
from app.settings import Settings
from app.watch import WatchFinder, justwatch_search, links_from_claims, service_for
from tests.conftest import make_client


def claim(value: str, rank: str = "normal") -> dict:
    return {"rank": rank, "mainsnak": {"datavalue": {"value": value}}}


def test_links_from_wikidata_claims():
    links, tmdb = links_from_claims(
        {
            "P1874": [claim("80166185")],
            "P8055": [claim("B0US")],
            "P14440": [claim("amzn1.dv.gti.123")],  # preferred over the US-only Amazon id
            "P9586": [claim("old", rank="deprecated"), claim("umc.cmc.abc")],
            "P4947": [claim("360814")],
        }
    )
    assert links == {
        "netflix": "https://www.netflix.com/title/80166185",
        "prime": "https://www.primevideo.com/detail/amzn1.dv.gti.123",
        "appletv": "https://tv.apple.com/movie/umc.cmc.abc",
    }
    assert tmdb == 360814


@pytest.mark.parametrize(
    "provider, key",
    [
        ("Netflix", "netflix"),
        ("Netflix basic with Ads", "netflix"),
        ("Amazon Prime Video", "prime"),
        ("Amazon Video", "prime"),
        ("Disney Plus Hotstar", "jiohotstar"),  # not Disney+
        ("JioHotstar", "jiohotstar"),
        ("Apple TV Plus", "appletv"),
        ("Google Play Movies", "googleplay"),
        ("Zee5", None),
    ],
)
def test_provider_names_map_to_services(provider, key):
    service = service_for(provider)
    assert (service.key if service else None) == key


def test_justwatch_links_use_its_country_paths():
    assert justwatch_search("Dangal", "IN") == "https://www.justwatch.com/in/search?q=Dangal"
    assert justwatch_search("The Matrix", "GB") == "https://www.justwatch.com/uk/search?q=The%20Matrix"


WIKIDATA = {
    "links": {
        "netflix": "https://www.netflix.com/title/1",
        "appletv": "https://tv.apple.com/movie/x",
        "disney": "https://www.disneyplus.com/movies/wd/y",
    },
    "tmdb_id": 42,
}
TMDB = {
    "IN": {
        "link": "https://www.themoviedb.org/movie/42/watch?locale=IN",
        "flatrate": [
            {"provider_name": "Zee5", "logo_path": "/z.png", "display_priority": 2},
            {"provider_name": "Netflix", "logo_path": "/n.png", "display_priority": 1},
        ],
        "rent": [{"provider_name": "Apple TV", "logo_path": "/a.png", "display_priority": 1}],
    }
}


@pytest.fixture
def finder(tmp_path, monkeypatch):
    def make(tmdb: bool):
        for var in ("TMDB_API_KEY", "TMDB_READ_TOKEN"):
            monkeypatch.delenv(var, raising=False)
        f = WatchFinder(Settings(watch_cache_dir=tmp_path / "watch", tmdb_api_key="k" if tmdb else None))
        f.calls = []

        def wikidata(movie_id, imdb_id):
            f.calls.append("wikidata")
            return WIKIDATA

        def tmdb_fetch(tmdb_id):
            f.calls.append(("tmdb", tmdb_id))
            return TMDB

        monkeypatch.setattr(f, "_wikidata", wikidata)
        monkeypatch.setattr(f, "_tmdb", tmdb_fetch)
        return f

    return make


def test_without_a_tmdb_key_the_film_s_pages_come_from_wikidata(finder):
    f = finder(tmdb=False)
    out = f.find(7, "Dangal", 2016, "5074352", None)
    assert out["source"] == "wikidata" and out["region"] == "IN"
    # pages only, and only services worth showing that way (no Disney+, which India folded into JioHotstar)
    assert [(o["service"], o["kind"]) for o in out["offers"]] == [("Netflix", "page"), ("Apple TV", "page")]
    assert out["more_url"] == "https://www.justwatch.com/in/search?q=Dangal"
    assert "Dangal%202016%20official%20trailer" in out["trailer_url"]
    f.find(7, "Dangal", 2016, "5074352", None)
    assert f.calls == ["wikidata"]  # the second time from the disk cache


def test_with_a_tmdb_key_offers_are_what_each_service_has_in_the_country(finder):
    f = finder(tmdb=True)
    out = f.find(7, "Dangal", 2016, "5074352", None)  # TMDB id from Wikidata
    assert out["source"] == "justwatch" and ("tmdb", 42) in f.calls
    assert [(o["service"], o["kind"], o["direct"]) for o in out["offers"]] == [
        ("Netflix", "stream", True),  # display order
        ("Zee5", "stream", False),  # no page known: JustWatch's list
        ("Apple TV", "rent", True),
    ]
    assert out["offers"][0]["url"] == "https://www.netflix.com/title/1"
    assert out["offers"][1]["url"] == out["more_url"] == TMDB["IN"]["link"]
    assert out["offers"][0]["logo"].endswith("/n.png")
    us = f.find(7, "Dangal", 2016, "5074352", None, region="us")
    assert us["region"] == "US" and us["offers"] == [] and us["source"] == "justwatch"  # nothing there


def test_a_failed_lookup_is_not_cached(finder, monkeypatch):
    f = finder(tmdb=False)

    def down(movie_id, imdb_id):
        f.calls.append("down")
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(f, "_wikidata", down)
    out = f.find(7, "Dangal", 2016, "5074352", None)
    assert (
        out["source"] == "none"
        and out["offers"] == []
        and out["more_url"].startswith("https://www.justwatch")
    )
    f.find(7, "Dangal", 2016, "5074352", None)
    assert f.calls == ["down", "down"]  # tried again: nothing was cached


def test_new_films_are_looked_up_by_their_wikidata_number(tmp_path, monkeypatch):
    f = WatchFinder(Settings(watch_cache_dir=tmp_path))
    asked = []

    class Reply:
        def __init__(self, data):
            self.data, self.status_code = data, 200

        def raise_for_status(self):
            pass

        def json(self):
            return self.data

    def get(url, params, timeout):
        asked.append(params)
        return Reply({"entities": {params["ids"]: {"claims": {"P1874": [claim("81234")]}}}})

    monkeypatch.setattr(f._session, "get", get)
    assert f._wikidata(watch.NEW_ID_OFFSET + 60424165, None)["links"]["netflix"].endswith("/81234")
    assert asked == [{"action": "wbgetentities", "ids": "Q60424165", "props": "claims", "format": "json"}]


def test_the_endpoint(bundle, tmp_path, monkeypatch):
    for var in ("TMDB_API_KEY", "TMDB_READ_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(WatchFinder, "_wikidata", lambda self, movie_id, imdb_id: WIKIDATA)
    with make_client(bundle, watch_cache_dir=tmp_path / "watch") as c:
        movie_id = int(c.app.state.engine.items["movie_id"].iloc[0])
        out = c.get(f"/movies/{movie_id}/watch")
        assert out.status_code == 200
        body = out.json()
        assert body["source"] == "wikidata" and body["offers"][0]["service"] == "Netflix"
        assert (
            c.get(f"/movies/{movie_id}/watch", params={"region": "GB"})
            .json()["more_url"]
            .startswith("https://www.justwatch.com/uk/")
        )
        assert c.get(f"/movies/{movie_id}/watch", params={"region": "IND"}).status_code == 422
        assert c.get("/movies/999999999/watch").status_code == 404


def test_a_cache_that_cannot_be_written_never_fails_the_answer(finder, tmp_path):
    f = finder(tmdb=False)
    f.cache = tmp_path / "a-file"  # a file where the folder should be: every write fails
    f.cache.write_text("x")
    out = f.find(7, "Dangal", 2016, "5074352", None)
    assert out["source"] == "wikidata" and out["offers"]
