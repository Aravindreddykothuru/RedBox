"""Measurements for serving/beyond.py (`recsys beyond-eval`): does each feature do what it says?

- **Taste bridge:** test users whose history is mostly in other languages but who went on to like a film
  in language L (the test split, which no model saw). All of L's films are ranked by the bridge (the shared
  iALS taste space), by popularity within L, and at random: hit@10 and NDCG@10. The same sampled test users
  as the export, so the numbers sit next to the served hybrid's.
- **"What if" faithfulness:** for each sampled viewer's top pick, how far it falls when the liked film a
  template reason names ("Because you liked X") is removed, against the film the counterfactual finds, and
  a random liked film. A faithful explanation names a film whose absence actually moves the pick.
- **Steering:** do the controls move the list the way they say (era, popularity, a genre, more-like)?
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from recsys.data.split import Split
from recsys.experiments.config import ExperimentConfig
from recsys.serving.beyond import _rank
from recsys.serving.bundle import _sample_users, sequences_of

log = logging.getLogger(__name__)
K = 10


def _ndcg_hit(ranked: np.ndarray, relevant: set[int]) -> tuple[float, float]:
    gains = np.array([1.0 if int(i) in relevant else 0.0 for i in ranked[:K]])
    ideal = (1 / np.log2(np.arange(2, min(K, len(relevant)) + 2))).sum()
    return float((gains / np.log2(np.arange(2, gains.size + 2))).sum() / ideal), float(gains.any())


def evaluate_bridge(cfg: ExperimentConfig, split: Split, bundle: Path, min_films: int = 50) -> pd.DataFrame:
    serving = cfg.serving
    rng = np.random.default_rng(int(serving.get("seed", 42)))
    val_targets = split.targets("val")
    _sample_users(np.flatnonzero(np.diff(val_targets.indptr) > 0), serving.get("ranker_max_users"), rng)
    targets = split.targets("test").tocsr()
    test_users = np.flatnonzero(np.diff(targets.indptr) > 0)
    sampled = _sample_users(test_users, serving.get("eval_max_users"), rng)

    trainval = split.train_data("train", "val")
    seqs = sequences_of(trainval.interactions, split.n_users)
    pop = np.asarray(trainval.matrix.sum(axis=0)).ravel()
    langs = pd.read_parquet(bundle / "film_languages.parquet").set_index("movie_id")["language"]
    item_lang = np.array([langs.get(int(m)) for m in split.item_ids], dtype=object)
    z = np.load(bundle / "ials.ials.npz")
    Q, alpha, reg = z["Q"].astype(np.float64), float(z["alpha"]), float(z["reg"])
    gram = Q.T @ Q + reg * np.eye(Q.shape[1])
    counts = pd.Series([lang for lang in item_lang if lang]).value_counts()
    languages = [lang for lang, n in counts.items() if n >= min_films and lang != "English"]
    rows, per_user = [], []
    for lang in languages:
        films = np.flatnonzero(item_lang == lang)
        in_lang = np.zeros(split.n_items, dtype=bool)
        in_lang[films] = True
        for u in sampled:
            liked_next = {
                int(i) for i in targets.indices[targets.indptr[u] : targets.indptr[u + 1]] if in_lang[i]
            }
            history = seqs[u]
            if not liked_next or not len(history) or in_lang[history].mean() >= 0.2:
                continue  # not a bridge: no liked film in L next, or already at home in L
            pool = films[~np.isin(films, history)]
            Qu = Q[history]
            vec = np.linalg.solve(gram + alpha * Qu.T @ Qu, (1 + alpha) * Qu.sum(axis=0))
            scored = {
                "Taste bridge (iALS taste space)": Q[pool] @ vec,
                "Popular in the language": pop[pool].astype(np.float64),
                "Random": rng.random(pool.size),
            }
            for method, s in scored.items():
                nd, hit = _ndcg_hit(pool[np.argsort(-s, kind="stable")], liked_next)
                per_user.append(
                    {"language": lang, "user": int(u), "method": method, "NDCG@10": nd, "hit@10": hit}
                )
    table = pd.DataFrame(per_user)
    if table.empty:
        return table
    overall = table.groupby("method")[["NDCG@10", "hit@10"]].mean().reset_index().assign(language="all")
    overall["users"] = table.groupby("method")["user"].count().to_numpy()
    by_lang = table.groupby(["language", "method"])[["NDCG@10", "hit@10"]].mean().reset_index()
    by_lang["users"] = table.groupby(["language", "method"])["user"].count().to_numpy()
    rows = pd.concat([overall, by_lang], ignore_index=True)
    return rows[["language", "method", "users", "NDCG@10", "hit@10"]]


def evaluate_whatif(engine, n_users: int = 200, seed: int = 0, max_history: int = 50) -> pd.DataFrame:
    """Faithfulness of three explanations of each sampled viewer's top pick (see the module text)."""
    users = engine._dataset_users
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(users["user_ids"]))
    title_to_item = {str(t): i for i, t in enumerate(engine.items["title"].iloc[: engine.n_items])}
    rows = []
    for pos in order:
        hist = users["items"][users["indptr"][pos] : users["indptr"][pos + 1]][-max_history:].tolist()
        if len(hist) < 10:
            continue
        top = engine.recommend(hist, k=1, calibration=0.0)
        if not top:
            continue
        item = top[0].item_idx
        out = engine.whatif(item, hist)
        if out is None or not out["without"]:
            continue
        reason = engine.explain(item, hist)
        named = (
            title_to_item.get(reason.removeprefix("Because you liked "))
            if reason.startswith("Because")
            else None
        )
        random_film = int(rng.choice(hist))
        tests = {"Counterfactual (what if)": out["without"][0]["item"], "Random liked film": random_film}
        if named is not None:
            tests["Template reason (Because you liked X)"] = named
        for method, film in tests.items():
            rank = next((w["rank"] for w in out["without"] if w["item"] == film), "untested")
            if rank == "untested":
                rest = [h for h in hist if h != film]
                rank, _ = _rank(engine, item, rest, set(rest))
            rows.append(
                {
                    "method": method,
                    "rank before": out["rank"],
                    "rank after": 1000 if rank is None else rank,
                    "left the top 10": rank is None or rank > 10,
                    "unchanged": rank == out["rank"],
                }
            )
        if sum(r["method"] == "Counterfactual (what if)" for r in rows) >= n_users:
            break
    table = pd.DataFrame(rows)
    summary = table.groupby("method").agg(
        explanations=("method", "size"),
        **{
            "median rank after": ("rank after", "median"),
            "left the top 10": ("left the top 10", "mean"),
            "no effect": ("unchanged", "mean"),
        },
    )
    return summary.reset_index()


def evaluate_steering(engine, n_users: int = 100, seed: int = 1) -> pd.DataFrame:
    """How far each control moves a top 10, averaged over sampled viewers."""
    users = engine._dataset_users
    rng = np.random.default_rng(seed)
    pop = np.log1p(engine.popularity)
    pct = pop.argsort().argsort() / max(len(pop) - 1, 1)
    drama = engine.genre_names.index("Drama") if "Drama" in engine.genre_names else None
    rows = []
    for pos in rng.permutation(len(users["user_ids"]))[: n_users * 3]:
        hist = users["items"][users["indptr"][pos] : users["indptr"][pos + 1]][-50:].tolist()
        if len(hist) < 10:
            continue
        base = [r.item_idx for r in engine.steer(hist, k=K)]
        if not base:
            continue

        def ids(history=hist, **kw):
            return [r.item_idx for r in engine.steer(history, k=K, **kw)]

        anchor = int(rng.choice(hist))
        sim = engine.item_sim
        rows.append(
            {
                "newer (era +1): mean year": np.nanmean(engine.years[ids(era=1.0)])
                - np.nanmean(engine.years[base]),
                "older (era -1): mean year": np.nanmean(engine.years[ids(era=-1.0)])
                - np.nanmean(engine.years[base]),
                "more popular: popularity percentile": pct[ids(popularity=1.0)].mean() - pct[base].mean(),
                "more niche: popularity percentile": pct[ids(popularity=-1.0)].mean() - pct[base].mean(),
                "Drama up: share of dramas": (
                    engine.genres_dense[ids(genres_up=["Drama"]), drama].mean()
                    - engine.genres_dense[base, drama].mean()
                    if drama is not None
                    else np.nan
                ),
                "more like a liked film: similarity to it": sim[ids(more=[anchor]), anchor].mean()
                - sim[base, anchor].mean(),
            }
        )
        if len(rows) >= n_users:
            break
    table = pd.DataFrame(rows)
    return pd.DataFrame(
        {
            "control": table.columns,
            "mean change vs the plain list": table.mean().to_numpy(),
            "viewers": len(table),
        }
    )


def _table(df: pd.DataFrame) -> str:
    """A plain Markdown table: text as is, whole numbers as integers, the rest to 3 decimals."""
    lines = [
        "| " + " | ".join(df.columns) + " |",
        "|" + "|".join("---:" if pd.api.types.is_numeric_dtype(df[c]) else "---" for c in df.columns) + "|",
    ]
    for _, row in df.iterrows():
        cells = []
        for c in df.columns:
            v = row[c]
            if not pd.api.types.is_numeric_dtype(df[c]):
                cells.append(str(v))
            elif pd.isna(v):
                cells.append("n/a")
            elif float(v).is_integer() and pd.api.types.is_integer_dtype(df[c]):
                cells.append(str(int(v)))
            else:
                cells.append(f"{v:.3f}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_readme(out: Path, dataset: str, source: str) -> Path:
    """docs/results/<dataset>/beyond/README.md from the tables `recsys beyond-eval` saved there."""
    bridge = pd.read_csv(out / "bridge.csv")
    whatif = pd.read_csv(out / "whatif.csv")
    steering = pd.read_csv(out / "steering.csv")
    size = json.loads((out / "private.json").read_text(encoding="utf-8"))
    overall = bridge[bridge["language"] == "all"].set_index("method")
    lift = (
        overall.loc["Taste bridge (iALS taste space)", "NDCG@10"]
        / overall.loc["Popular in the language", "NDCG@10"]
        - 1
    )
    lines = [
        f"# Beyond today's apps: {dataset}",
        "",
        f"Reproduce: `recsys beyond-eval -c {source}` (README only: add `--readme-only`).",
        "",
        "## Taste bridge: films in a language the viewer rarely watches",
        "",
        "Test viewers with under 20% of their history in a language who went on to like a film in it. All of "
        "the language's films are ranked; the bridge uses the shared iALS taste space. "
        f"Over all languages the bridge's NDCG@10 is {lift:+.1%} against the language's most popular films.",
        "",
        _table(bridge),
        "",
        '## "What if" explanations: does removing the named film move the pick?',
        "",
        "Each sampled viewer's top pick; the ranker is run again without the film each explanation names. "
        "`rank after` is 1000 when the pick leaves the candidates. A faithful explanation names a film "
        "whose absence moves the pick.",
        "",
        _table(whatif),
        "",
        "## Steering: how far each control moves a top 10",
        "",
        _table(steering),
        "",
        "## Private mode: what a device downloads (once, then cached)",
        "",
        _table(pd.DataFrame([size])),
        "",
    ]
    path = out / "README.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def private_mode_size(engine) -> dict:
    import gzip

    meta, blob = engine.private_model()
    raw = json.dumps(meta, separators=(",", ":")).encode()
    return {
        "films": len(meta["films"]),
        "model.json (gzip) KB": round(len(gzip.compress(raw, 6)) / 1024),
        "factors.bin KB": round(len(blob) / 1024),
    }
