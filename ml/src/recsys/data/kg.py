"""The people and companies behind each film, from Wikidata: a small knowledge graph for the ranker.

Directors, cast, writers, composers and production companies link films the ratings alone may not:
viewers of Telugu cinema follow a director (S. S. Rajamouli) or a star more than a genre. Each film's
entities come from Wikidata (no key), one SPARQL query per 150 films, cached in a resumable JSON file.
Cast lists on Wikidata have no billing order, so the best-known members (most Wikipedia articles) are
kept: at most 8 cast, 3 directors, 3 writers, 2 composers and 2 companies per film.

`item_entity_matrix` turns them into an (items x entities) 0/1 matrix aligned to a list of item ids; the
ranker's features (hybrid/features.py) and the film page's "Director" and "Cast" read it.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import scipy.sparse as sp

log = logging.getLogger(__name__)

SPARQL = "https://query.wikidata.org/sparql"
USER_AGENT = "RedBoxRecommender/1.0 (educational film recommender; python-requests)"
# P725: the voice cast of animated films
KINDS = {
    "P57": "director",
    "P161": "cast",
    "P725": "cast",
    "P58": "writer",
    "P86": "composer",
    "P272": "company",
}
LIMITS = {"director": 3, "cast": 8, "writer": 3, "composer": 2, "company": 2}


def _query(qids: list[str]) -> str:
    values = " ".join(f"wd:{q}" for q in qids)
    unions = " UNION ".join(f'{{ ?film wdt:{p} ?e . BIND("{kind}" AS ?kind) }}' for p, kind in KINDS.items())
    return f"""SELECT ?film ?kind ?e ?eLabel ?links WHERE {{
      VALUES ?film {{ {values} }}
      {unions}
      OPTIONAL {{ ?e wikibase:sitelinks ?links . }}
      SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en,mul". }}
    }}"""


def _post(session: requests.Session, query: str, tries: int = 5) -> list[dict]:
    for attempt in range(tries):
        try:
            r = session.post(SPARQL, data={"query": query, "format": "json"}, timeout=120)
            if r.status_code == 200:
                return r.json()["results"]["bindings"]
            wait = float(r.headers.get("retry-after", 0) or 0) or 5.0 * (attempt + 1)
            log.info("Wikidata answered %d; waiting %.0fs", r.status_code, wait)
        except (requests.RequestException, ValueError) as e:
            wait = 5.0 * (attempt + 1)
            log.info("Wikidata query failed (%s); waiting %.0fs", e, wait)
        time.sleep(wait)
    raise RuntimeError("Wikidata did not answer the knowledge-graph query")


def _select(rows: list[dict]) -> list[list[str]]:
    """[[kind, entity id, label], ...] for one film: each kind's best-known entities, up to its limit."""
    by_kind: dict[str, dict[str, tuple[int, str]]] = {}
    for b in rows:
        e = b["e"]["value"].rsplit("/", 1)[1]
        if not e.startswith("Q"):  # "unknown value" and similar
            continue
        label = b.get("eLabel", {}).get("value", e)
        links = int(b.get("links", {}).get("value", 0) or 0)
        by_kind.setdefault(b["kind"]["value"], {})[e] = (links, label)
    out = []
    for kind, limit in LIMITS.items():
        best = sorted(by_kind.get(kind, {}).items(), key=lambda kv: (-kv[1][0], kv[0]))[:limit]
        out += [[kind, e, label] for e, (_, label) in best]
    return out


def film_entities(qids: list[str], cache: Path | None = None, batch: int = 150, pause: float = 1.0) -> dict:
    """{film qid: [[kind, entity qid, label], ...]} for every film (an empty list when it has none).
    With ``cache`` (a JSON file), finished films are saved as it goes and skipped on a rerun."""
    done: dict[str, list] = json.loads(cache.read_text(encoding="utf-8")) if cache and cache.exists() else {}
    todo = sorted({q for q in qids if q and q not in done})
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    for i in range(0, len(todo), batch):
        chunk = todo[i : i + batch]
        rows = _post(session, _query(chunk))
        per_film: dict[str, list[dict]] = {q: [] for q in chunk}
        for b in rows:
            per_film.setdefault(b["film"]["value"].rsplit("/", 1)[1], []).append(b)
        for q in chunk:
            done[q] = _select(per_film.get(q, []))
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_suffix(".part")
            tmp.write_text(json.dumps(done), encoding="utf-8")
            tmp.replace(cache)
        log.info("knowledge graph: %d / %d films read", min(i + batch, len(todo)), len(todo))
        time.sleep(pause)
    return {q: done.get(q, []) for q in qids if q}


def entity_table(films: dict[str, list]) -> pd.DataFrame:
    """One row per entity: id, kind and English label (the first kind seen, e.g. a director who acted)."""
    seen: dict[str, tuple[str, str]] = {}
    for entities in films.values():
        for kind, e, label in entities:
            seen.setdefault(e, (kind, label))
    return pd.DataFrame(
        [{"entity": e, "kind": k, "label": label} for e, (k, label) in seen.items()],
        columns=["entity", "kind", "label"],
    ).sort_values("entity", ignore_index=True)


KIND_CODES = {kind: i for i, kind in enumerate(LIMITS)}  # director 0, cast 1, writer 2, composer 3, company 4


def item_entity_links(
    item_qids: list[str | None], films: dict[str, list], entities: pd.DataFrame
) -> dict[str, np.ndarray]:
    """The (item, entity, kind) links in the order of ``item_qids``: items without a Wikidata id have
    none. A role belongs to the link, not the entity: an actor may direct another film."""
    col = {e: j for j, e in enumerate(entities["entity"])}
    rows, cols, kinds = [], [], []
    for i, q in enumerate(item_qids):
        for kind, e, _ in films.get(q, []) if q else []:
            if (j := col.get(e)) is not None:
                rows.append(i)
                cols.append(j)
                kinds.append(KIND_CODES[kind])
    return {
        "rows": np.asarray(rows, dtype=np.int32),
        "cols": np.asarray(cols, dtype=np.int32),
        "kinds": np.asarray(kinds, dtype=np.int8),
        "shape": np.asarray([len(item_qids), len(col)], dtype=np.int64),
    }


def align(links: dict[str, np.ndarray], movie_ids) -> dict[str, np.ndarray]:
    """The links re-indexed to the films ``movie_ids`` in that order (films the graph lacks get no links),
    matched by id: a graph built before the new films changed still describes the right films."""
    row_of = {int(m): r for r, m in enumerate(links["movie_ids"])}
    target = np.array([row_of.get(int(m), -1) for m in movie_ids], dtype=np.int64)
    new_row = np.full(len(links["movie_ids"]), -1, dtype=np.int64)
    present = target >= 0
    new_row[target[present]] = np.flatnonzero(present)
    rows = new_row[links["rows"]]
    keep = rows >= 0
    return {
        "rows": rows[keep].astype(np.int32),
        "cols": links["cols"][keep],
        "kinds": links["kinds"][keep],
        "shape": np.asarray([len(movie_ids), int(links["shape"][1])], dtype=np.int64),
        "movie_ids": np.asarray(movie_ids, dtype=np.int64),
    }


def load_links(path: Path) -> dict[str, np.ndarray]:
    z = np.load(path)
    return {k: z[k] for k in z.files}


def kind_matrices(links: dict[str, np.ndarray], n_rows: int | None = None) -> dict[str, sp.csr_matrix]:
    """One (items x entities) 0/1 matrix per role, plus "crew" (writers, composers, companies) and "all"
    (every role, an entity counted once per film). ``n_rows`` keeps the first rows only (the films the
    models know; new films come after them)."""
    n_items, n_entities = (int(x) for x in links["shape"])
    n_rows = n_items if n_rows is None else n_rows
    keep = links["rows"] < n_rows
    rows, cols, kinds = links["rows"][keep], links["cols"][keep], links["kinds"][keep]

    def matrix(mask: np.ndarray) -> sp.csr_matrix:
        m = sp.csr_matrix(
            (np.ones(int(mask.sum()), dtype=np.float32), (rows[mask], cols[mask])), shape=(n_rows, n_entities)
        )
        m.sum_duplicates()
        m.data[:] = 1.0
        return m

    out = {kind: matrix(kinds == code) for kind, code in KIND_CODES.items()}
    out["crew"] = matrix(np.isin(kinds, [KIND_CODES[k] for k in ("writer", "composer", "company")]))
    out["all"] = matrix(np.ones(kinds.size, dtype=bool))
    return out


NEW_ID_OFFSET = 1_000_000_000  # new films' ids carry their Wikidata number (recsys.serving.newfilms)


def add_kg_to_bundle(bundle: Path, dataset: str) -> dict:
    """Fetch the knowledge graph of every film in a bundle (the models' films, then the new films, in the
    engine's order) and save it there: kg.npz (the links) and kg_entities.parquet (ids, kinds, labels)."""
    from recsys.paths import processed_dir

    bundle = Path(bundle)
    ids = pd.read_parquet(bundle / "items.parquet", columns=["movie_id"])["movie_id"].tolist()
    new_path = bundle / "new_items.parquet"
    if new_path.exists():
        ids += pd.read_parquet(new_path, columns=["movie_id"])["movie_id"].tolist()
    wiki = processed_dir(dataset) / "wiki.parquet"
    by_item = (
        pd.read_parquet(wiki, columns=["item_id", "wikidata"])
        .dropna()
        .set_index("item_id")["wikidata"]
        .to_dict()
        if wiki.exists()
        else {}
    )
    qids = [f"Q{m - NEW_ID_OFFSET}" if m >= NEW_ID_OFFSET else by_item.get(m) for m in ids]
    films = film_entities([q for q in qids if q], cache=processed_dir(dataset) / "kg_cache.json")
    entities = entity_table(films)
    links = item_entity_links(qids, films, entities)
    links["movie_ids"] = np.asarray(ids, dtype=np.int64)  # so the engine matches films by id
    np.savez_compressed(bundle / "kg.npz", **links)
    entities.to_parquet(bundle / "kg_entities.parquet", index=False)
    with_any = np.unique(links["rows"]).size
    info = {
        "films": len(ids),
        "films_with_entities": int(with_any),
        "entities": len(entities),
        "links": int(links["rows"].size),
        "by_kind": {k: int((links["kinds"] == c).sum()) for k, c in KIND_CODES.items()},
    }
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["kg"] = info
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return info
