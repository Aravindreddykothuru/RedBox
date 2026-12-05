"""Films across languages: each film's original language and its other versions (remakes, originals).

Indian cinema remakes its hits from one language to another (Drishyam: Malayalam, then Telugu, Tamil,
Kannada and Hindi). No streaming app links these versions, or carries a viewer's taste from one industry
to another. Two free sources find them:
- **Wikidata:** a film's original language (P364), and "based on" (P144) / "derivative work" (P4969)
  links between films, in both directions. One SPARQL query per 100 films, cached in a resumable file.
- **Wikipedia summaries** (which the bundle already has), where Wikidata is silent: "It is a remake of
  the 2017 Telugu film Arjun Reddy", "remade in Hindi as Kabir Singh". The named film must exist in the
  app, in another language, to count.

Versions are grouped transitively (a remake of a remake is a version too), at most MAX_GROUP per group.
`add_versions_to_bundle` writes film_languages.parquet and versions.parquet into a bundle.
"""

from __future__ import annotations

import json
import logging
import re
import time
import unicodedata
from pathlib import Path

import pandas as pd
import requests

from recsys.data.kg import NEW_ID_OFFSET, USER_AGENT, _post

log = logging.getLogger(__name__)
MAX_GROUP = 12  # larger "groups" are chains of loose adaptations, not versions of one film


def _query(qids: list[str]) -> str:
    values = " ".join(f"wd:{q}" for q in qids)
    return f"""SELECT ?film ?kind ?other ?otherLabel ?langLabel ?year WHERE {{
      VALUES ?film {{ {values} }}
      {{ ?film wdt:P364 ?other . BIND("language" AS ?kind) }}
      UNION {{ ?film wdt:P144 ?other . ?other wdt:P31 wd:Q11424 . BIND("based_on" AS ?kind) }}
      UNION {{ ?film wdt:P4969 ?other . ?other wdt:P31 wd:Q11424 . BIND("remade_as" AS ?kind) }}
      UNION {{ ?other wdt:P144 ?film . ?other wdt:P31 wd:Q11424 . BIND("remade_as" AS ?kind) }}
      OPTIONAL {{ ?other wdt:P364 ?lang . }}
      OPTIONAL {{ ?other wdt:P577 ?date . BIND(YEAR(?date) AS ?year) }}
      SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en,mul". }}
    }}"""


def _parse(rows: list[dict]) -> dict:
    """One film's {"languages": [...], "links": [{qid, title, year, language, relation}]}."""
    languages: list[str] = []
    links: dict[str, dict] = {}
    for b in rows:
        kind = b["kind"]["value"]
        other = b["other"]["value"].rsplit("/", 1)[1]
        label = b.get("otherLabel", {}).get("value", other)
        if kind == "language":
            if label not in languages and not re.fullmatch(r"Q\d+", label):
                languages.append(label)
            continue
        link = links.setdefault(
            other, {"qid": other, "title": label, "year": None, "language": None, "relation": kind}
        )
        year = b.get("year", {}).get("value")
        if year and (link["year"] is None or int(year) < link["year"]):
            link["year"] = int(year)
        lang = b.get("langLabel", {}).get("value")
        if lang and not link["language"] and not re.fullmatch(r"Q\d+", lang):
            link["language"] = lang
    return {"languages": languages, "links": list(links.values())}


def fetch_versions(qids: list[str], cache: Path | None = None, batch: int = 100, pause: float = 1.0) -> dict:
    """{film qid: {"languages", "links"}} from Wikidata, resumable with ``cache`` (a JSON file)."""
    done: dict[str, dict] = json.loads(cache.read_text(encoding="utf-8")) if cache and cache.exists() else {}
    todo = sorted({q for q in qids if q and q not in done})
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    for i in range(0, len(todo), batch):
        chunk = todo[i : i + batch]
        per_film: dict[str, list[dict]] = {q: [] for q in chunk}
        for b in _post(session, _query(chunk)):
            per_film.setdefault(b["film"]["value"].rsplit("/", 1)[1], []).append(b)
        for q in chunk:
            done[q] = _parse(per_film.get(q, []))
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_suffix(".part")
            tmp.write_text(json.dumps(done), encoding="utf-8")
            tmp.replace(cache)
        log.info("languages and versions: %d / %d films read", min(i + batch, len(todo)), len(todo))
        time.sleep(pause)
    return {q: done.get(q, {"languages": [], "links": []}) for q in qids if q}


def _key(title: str) -> str:
    ascii_title = unicodedata.normalize("NFKD", str(title)).encode("ascii", "ignore").decode().lower()
    ascii_title = re.sub(r"\s*\((?:[^()]*\bfilm|\d{4}[^()]*)\)$", "", ascii_title)
    return re.sub(r"[^a-z0-9]+", "", ascii_title)


# Wikidata's English labels that the app names otherwise: one name per language across the new films
# (wikipedia.LANGUAGES), the bridge, the film page and the summaries' wording
LABELS = {"Bangla": "Bengali", "Standard Chinese": "Mandarin", "Mandarin Chinese": "Mandarin"}


def app_language(label: str | None) -> str | None:
    return LABELS.get(label, label) if label else label


# "is a 2014 American sports film": a film from an English-speaking country is in English, whatever other
# languages are spoken in it
_ENGLISH_SPEAKING = re.compile(
    r"\b(?:American|British|English|Australian|Canadian|Irish|Scottish|Welsh|New Zealand)\b"
)


def main_language(languages: list[str], summary: str | None = None) -> str | None:
    """A film's main language among those Wikidata lists (in no particular order): the one the first
    sentence of its Wikipedia summary names first ("an Indian Telugu-language film"), else English for a
    film from an English-speaking country ("a 2014 American film" that is partly in Hindi), else the one
    the rest of the summary names first ("Produced in the Telugu film industry"), else the first listed."""
    if not languages:
        return None
    if len(languages) == 1 or not isinstance(summary, str) or not summary:
        return languages[0]

    def named_first(text: str) -> str | None:
        named = [
            (m.start(), lang) for lang in languages for m in [re.search(rf"\b{re.escape(lang)}\b", text)] if m
        ]
        return min(named)[1] if named else None

    first = summary.split(". ", 1)[0]
    if lang := named_first(first):
        return lang
    if "English" in languages and _ENGLISH_SPEAKING.search(first):
        return "English"
    return named_first(summary) or languages[0]


LANGUAGES = (
    "Telugu|Tamil|Kannada|Malayalam|Hindi|Bengali|Marathi|Punjabi|Gujarati|English|Korean|Japanese|Chinese|"
    "Cantonese|Mandarin|French|Spanish|Italian|German|Turkish|Thai|Indonesian|Odia|Sinhala|Bhojpuri"
)
_TITLE = (
    r"(?P<title>of the same name|[A-Z0-9][^.,;()]{1,60}?)"
    r"(?=[.,;(]| and | which | starring | by | directed |$)"
)
# "a remake of the 2013 Malayalam film Drishyam", "remake of Sandeep's own Telugu film Arjun Reddy",
# "a remake of the 2019 Telugu-language film of the same name"
_REMAKE_OF = re.compile(
    r"\bremake of (?:the |a |an )?(?:[A-Z][\w.\-]*(?: [A-Z][\w.\-]*)?'s )?(?:own )?(?:\d{4} )?"
    rf"(?:(?P<lang>{LANGUAGES})(?:[- ]language)? )?(?:[a-z\-]+ ){{0,2}}(?:film|movie) " + _TITLE
)
# within a sentence that says "remade": "in Hindi as Kabir Singh", "and in Tamil as Adithya Varma"
_REMADE_IN = re.compile(rf"\bin (?P<lang>{LANGUAGES})(?:[- ]language)? (?:film )?as " + _TITLE)


def summary_links(summary: str | None) -> list[tuple[str, str | None, str | None]]:
    """(relation, title, language) triples a Wikipedia summary states. "a remake of the 2017 Telugu film
    Arjun Reddy" gives ("original", "Arjun Reddy", "Telugu"); "remade in Hindi as Kabir Singh" gives
    ("remake", "Kabir Singh", "Hindi"); "...film of the same name" gives a title of None (the film's own)."""
    if not isinstance(summary, str):
        return []

    def title(m):
        t = m.group("title").strip()
        return None if t == "of the same name" else t

    found = [("original", title(m), m.group("lang")) for m in _REMAKE_OF.finditer(summary)]
    for sentence in re.split(r"(?<=[.!?])\s+", summary):
        if "remade" in sentence:
            found += [("remake", title(m), m.group("lang")) for m in _REMADE_IN.finditer(sentence)]
    return found


def build_versions(films: pd.DataFrame, wiki: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``films``: movie_id, qid, title, year, language (may be empty), overview. ``wiki``: fetch_versions'
    result. Returns (film_languages: movie_id, language; versions: movie_id, qid, title, year, language,
    version_movie_id, source) with every film's versions in other languages, grouped transitively."""
    films = films.copy()
    wiki = {  # in the app's names (the cache keeps Wikidata's)
        q: {
            "languages": [app_language(x) for x in w.get("languages", [])],
            "links": [
                {**link, "language": app_language(link.get("language"))} for link in w.get("links", [])
            ],
        }
        for q, w in wiki.items()
    }
    langs = []
    for q, given, summary in zip(films["qid"], films["language"], films["overview"], strict=True):
        found = wiki.get(q, {}).get("languages", []) if isinstance(q, str) else []
        langs.append(
            main_language(found, summary) if found else (given if isinstance(given, str) and given else None)
        )
    films["language"] = langs
    by_qid = {q: m for q, m in zip(films["qid"], films["movie_id"], strict=True) if isinstance(q, str)}
    qid_of = {int(m): q for q, m in by_qid.items()}
    by_title: dict[str, list[int]] = {}
    for m, t in zip(films["movie_id"], films["title"], strict=True):
        by_title.setdefault(_key(t), []).append(int(m))
    info = {
        int(m): (t, y, lang)
        for m, t, y, lang in films[["movie_id", "title", "year", "language"]].itertuples(index=False)
    }

    # nodes: ("m", movie_id) for films in the app, ("q", qid) for films outside it
    parent: dict[tuple, tuple] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    # every link as (original, derived): the derived film is the remake
    links: list[tuple[tuple, tuple]] = []
    external: dict[str, dict] = {}
    for m, q in zip(films["movie_id"], films["qid"], strict=True):
        for link in wiki.get(q, {}).get("links", []) if isinstance(q, str) else []:
            other = ("m", by_qid[link["qid"]]) if link["qid"] in by_qid else ("q", link["qid"])
            if other[0] == "q":
                if re.fullmatch(r"Q\d+", link["title"]):
                    continue  # no English title to show
                external[link["qid"]] = link
            me = ("m", int(m))
            links.append((me, other) if link["relation"] == "remade_as" else (other, me))
    rows_in = zip(films["movie_id"], films["title"], films["overview"], films["language"], strict=True)
    for m, own_title, summary, lang in rows_in:
        own_year = info[int(m)][1]
        for relation, title, said in summary_links(summary):
            matches = [
                other
                for other in by_title.get(_key(own_title if title is None else title), [])
                if other != int(m)
                and info[other][2] != lang  # a version must be in another language
                and not (said and info[other][2] and info[other][2] != said)  # as the summary says
            ]
            if not matches:
                continue

            # one mention names one film: the original is the closest release at or before the remake
            # (a remake the closest after it)
            def gap(o, rel=relation, year=own_year):
                y = info[o][1]
                if pd.isna(y) or pd.isna(year):
                    return (1, 0, o)
                d = int(year) - int(y) if rel == "original" else int(y) - int(year)
                return (0 if d >= 0 else 1, abs(d), o)

            other = min(matches, key=gap)
            me, them = ("m", int(m)), ("m", other)
            links.append((them, me) if relation == "original" else (me, them))
    # A film derived from two or more different films is a parody or a mash-up (Bullets, Fangs and
    # Dinner at 8 spoofs both Dracula and The Departed), not a version: it would join unrelated films.
    originals: dict[tuple, set[tuple]] = {}
    for original, derived in links:
        originals.setdefault(derived, set()).add(original)
    for original, derived in links:
        if len(originals[derived]) == 1:
            union(original, derived)

    groups: dict[tuple, list[tuple]] = {}
    for node in list(parent):
        groups.setdefault(find(node), []).append(node)
    rows = []
    for members in groups.values():
        if len(members) < 2 or len(members) > MAX_GROUP:
            continue
        for node in members:
            if node[0] != "m":
                continue
            for other in members:
                if other == node:
                    continue
                if other[0] == "m":
                    t, y, lang = info[other[1]]
                    if lang == info[node[1]][2]:
                        continue  # the same language: a re-release or a sequel, not another version
                    rows.append((node[1], qid_of.get(other[1]), t, y, lang, other[1]))
                else:
                    link = external[other[1]]
                    if link["language"] and link["language"] == info[node[1]][2]:
                        continue
                    rows.append((node[1], other[1], link["title"], link["year"], link["language"], None))
    versions = pd.DataFrame(
        rows, columns=["movie_id", "qid", "title", "year", "language", "version_movie_id"]
    )
    versions = versions.drop_duplicates(["movie_id", "qid"]).sort_values(
        ["movie_id", "year"], ignore_index=True
    )
    versions["year"] = pd.array(versions["year"], dtype="Int16")
    versions["version_movie_id"] = pd.array(versions["version_movie_id"], dtype="Int64")
    film_languages = films[["movie_id", "language"]].dropna().reset_index(drop=True)
    return film_languages, versions


def add_versions_to_bundle(bundle: Path, dataset: str) -> dict:
    """Languages and versions of every film in a bundle (the models' films and the new films)."""
    from recsys.paths import processed_dir

    bundle = Path(bundle)
    cols = ["movie_id", "title", "year", "overview"]
    items = pd.read_parquet(bundle / "items.parquet")
    items = items[[c for c in cols if c in items]].assign(language=None)
    parts = [items]
    new_path = bundle / "new_items.parquet"
    if new_path.exists():
        new = pd.read_parquet(new_path)
        parts.append(new[[c for c in [*cols, "language"] if c in new]])
    films = pd.concat(parts, ignore_index=True)
    if "overview" not in films:
        films["overview"] = None
    wiki_path = processed_dir(dataset) / "wiki.parquet"
    by_item = (
        pd.read_parquet(wiki_path, columns=["item_id", "wikidata"])
        .dropna()
        .set_index("item_id")["wikidata"]
        .to_dict()
        if wiki_path.exists()
        else {}
    )
    films["qid"] = [
        f"Q{m - NEW_ID_OFFSET}" if m >= NEW_ID_OFFSET else by_item.get(m) for m in films["movie_id"]
    ]
    wiki = fetch_versions(
        [q for q in films["qid"] if isinstance(q, str)], cache=processed_dir(dataset) / "versions_cache.json"
    )
    film_languages, versions = build_versions(films, wiki)
    film_languages.to_parquet(bundle / "film_languages.parquet", index=False)
    versions.to_parquet(bundle / "versions.parquet", index=False)
    info = {
        "films_with_language": len(film_languages),
        "languages": int(film_languages["language"].nunique()),
        "films_with_versions": int(versions["movie_id"].nunique()),
        "version_links": len(versions),
        "links_within_app": int(versions["version_movie_id"].notna().sum()),
    }
    if new_path.exists():  # the new films' own column too, so every list agrees on a film's language
        new = pd.read_parquet(new_path)
        main = new["movie_id"].map(
            dict(zip(film_languages["movie_id"], film_languages["language"], strict=True))
        )
        info["new_films_relabelled"] = int((main.notna() & (main != new["language"])).sum())
        new["language"] = main.where(main.notna(), new["language"])
        new.to_parquet(new_path, index=False)
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["versions"] = info
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return info
