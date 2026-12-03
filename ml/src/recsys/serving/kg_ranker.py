"""Retrain the served ranker with knowledge-graph features, and measure calibration, on the export's users.

`recsys kg-ranker` repeats the export's ranker training (generators fitted on train, labels from the
validation period, the same sampled users and seed), with the kg_* features added (hybrid/features.py).
Both rankers are then scored on one feature table of the same sampled test users the published results
use, so the comparison is paired: Wilcoxon signed-rank on per-user NDCG@10. Calibrated re-ranking (Steck,
2018) is measured on the same table for a range of strengths.

The bundle gets the new ranker only if it is better, significantly: its old ranker is kept as
ranker_base.txt and the manifest records the feature layout, the comparison and the calibration chosen.
"""

from __future__ import annotations

import gc
import json
import logging
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.sparse as sp

from recsys.analysis.results import paired_tests
from recsys.data.kg import align, kind_matrices, load_links
from recsys.data.schema import RecDataset
from recsys.data.split import Split
from recsys.eval.evaluator import evaluate
from recsys.experiments.config import ExperimentConfig
from recsys.experiments.runner import load_model, model_path, params_hash
from recsys.hybrid.features import Context, build_features
from recsys.hybrid.ranker import (
    HybridScores,
    calibrated_order,
    genre_distributions,
    miscalibration,
    score_matrix,
    train_ranker,
    user_genre_distribution,
)
from recsys.paths import processed_dir
from recsys.serving.bundle import _attach, _sample_users, load_ranker, scorers_from_models, sequences_of

log = logging.getLogger(__name__)
CALIBRATION_GRID = (0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9)
MAX_NDCG_LOSS = 0.01  # the strongest calibration that costs at most 1% NDCG@10 is the one served
K = 10
BATCH = 256  # users per feature batch: a smaller peak of memory on a laptop


def load_kg(bundle: Path, item_ids) -> dict[str, sp.csr_matrix]:
    """The knowledge graph of ``item_ids`` (the models' films, in their order), matched by film id."""
    return kind_matrices(align(load_links(bundle / "kg.npz"), item_ids))


def _list_mix(S: sp.csr_matrix, users: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Each user's top-K genre mix q from a score matrix (rows of users)."""
    out = np.zeros((users.size, P.shape[1]))
    for n, u in enumerate(users):
        row = S[u]
        top = row.indices[np.argsort(-row.data, kind="stable")[:K]]
        if top.size:
            out[n] = P[top].mean(axis=0)
    return out


def retrain_with_kg(cfg: ExperimentConfig, split: Split, bundle: Path) -> dict:
    t0 = time.perf_counter()
    serving = cfg.serving
    generators: list[str] = serving["generators"]
    classes = {g: cfg.models[g].get("model", g) for g in generators}
    hashes = {g: params_hash(cfg.models[g]) for g in generators}
    n_cand = int(serving.get("candidates_per_generator", 40))
    seed = int(serving.get("seed", 42))
    catalogue = pd.read_parquet(bundle / "items.parquet", columns=["movie_id"])["movie_id"].to_numpy()
    if not np.array_equal(catalogue[: split.n_items], split.item_ids):
        raise ValueError("the bundle's films are not in the split's order: re-export it first")
    entities = load_kg(bundle, split.item_ids)
    ds = RecDataset.load(processed_dir(split.dataset))
    from recsys.data.features import genre_matrix

    gm = genre_matrix(ds.items, split.item_ids)
    genres = gm[0] if gm else None
    years = ds.items.set_index("item_id")["year"].reindex(split.item_ids).astype("float64").to_numpy()

    def scorers(phase: str):
        models = {g: load_model(model_path(split, g, hashes[g], phase)) for g in generators}
        return scorers_from_models(models, classes)

    # the export's draws, in its order: the ranker's validation users, then the test users
    rng = np.random.default_rng(seed)
    val_targets = split.targets("val")
    val_users = _sample_users(
        np.flatnonzero(np.diff(val_targets.indptr) > 0), serving.get("ranker_max_users"), rng
    )
    test_targets = split.targets("test")
    test_users = np.flatnonzero(np.diff(test_targets.indptr) > 0)
    sampled = _sample_users(test_users, serving.get("eval_max_users"), rng)
    if sampled.size < test_users.size:
        keep = np.zeros(split.n_users, dtype=np.float32)
        keep[sampled] = 1.0
        test_targets = (sp.diags(keep) @ test_targets).tocsr()
        test_targets.eliminate_zeros()

    # 1) the ranker with knowledge-graph features: train-phase generators, validation labels
    train = split.train_data("train")
    seqs = sequences_of(train.interactions, split.n_users)
    gen = scorers("train")
    _attach(gen, train.matrix, seqs)
    last = np.array([s[-1] if len(s) else -1 for s in seqs])
    ctx = Context(train.matrix, last, genres, years, None, item_entities=entities)
    table = build_features(gen, val_users, ctx, n_candidates=n_cand, targets=val_targets, batch_size=BATCH)
    log.info("validation features: %d rows x %d", *table.X.shape)
    booster, info = train_ranker(table, params=serving.get("ranker"), seed=seed)
    info.pop("held_users")
    names = table.names
    del table, gen, ctx
    gc.collect()

    # 2) one test feature table, scored by both rankers (the old one reads its own columns)
    trainval = split.train_data("train", "val")
    seqs_tv = sequences_of(trainval.interactions, split.n_users)
    final = scorers("trainval")
    _attach(final, trainval.matrix, seqs_tv)
    last_tv = np.array([s[-1] if len(s) else -1 for s in seqs_tv])
    ctx_tv = Context(trainval.matrix, last_tv, genres, years, None, item_entities=entities)
    test_table = build_features(
        final, sampled, ctx_tv, n_candidates=n_cand, targets=test_targets, batch_size=BATCH
    )
    del final
    gc.collect()
    # the baseline is always the ranker without the graph: the bundle's original (kept as ranker_base.txt
    # once a graph ranker is installed), reading its own columns
    base = (
        lgb.Booster(model_file=str(bundle / "ranker_base.txt"))
        if (bundle / "ranker_base.txt").exists()
        else (load_ranker(bundle))
    )
    base_cols = [test_table.names.index(n) for n in base.feature_name()]
    pred_kg = booster.predict(test_table.X, num_iteration=booster.best_iteration)
    pred_base = base.predict(test_table.X[:, base_cols])
    shape = (split.n_users, split.n_items)
    S_kg = score_matrix(test_table, booster, shape, pred=pred_kg)
    S_base = score_matrix(test_table, booster, shape, pred=pred_base)
    results = {
        "hybrid_kg": evaluate(
            HybridScores(S_kg), trainval.matrix, test_targets, ks=cfg.ks, item_features=genres
        ),
        "hybrid": evaluate(
            HybridScores(S_base), trainval.matrix, test_targets, ks=cfg.ks, item_features=genres
        ),
    }
    per_user = pd.concat([r.per_user.assign(model=n) for n, r in results.items()], ignore_index=True)
    tests = paired_tests(per_user, "hybrid_kg")
    for name, r in results.items():
        log.info("%s: ndcg@10 %.4f", name, r.metrics["ndcg@10"])

    # 3) calibration on the better ranker's scores, same users
    better = (
        "hybrid_kg"
        if results["hybrid_kg"].metrics["ndcg@10"] > results["hybrid"].metrics["ndcg@10"]
        else "hybrid"
    )
    pred = pred_kg if better == "hybrid_kg" else pred_base
    P = genre_distributions(genres.toarray()) if genres is not None else None
    rows = []
    if P is not None:
        profiles = {int(u): user_genre_distribution(seqs_tv[u], P) for u in sampled}
        for lam in CALIBRATION_GRID:

            def reorder(user, items, scores, lam=lam):
                return calibrated_order(items, scores, P, profiles[user], lam, K)

            S = score_matrix(test_table, booster, shape, pred=pred, reorder=reorder if lam > 0 else None, k=K)
            r = evaluate(HybridScores(S), trainval.matrix, test_targets, ks=cfg.ks, item_features=genres)
            mix = _list_mix(S, sampled, P)
            c_kl = np.mean([miscalibration(profiles[int(u)], mix[n]) for n, u in enumerate(sampled)])
            rows.append(
                {
                    "lambda": lam,
                    "NDCG@10": r.metrics["ndcg@10"],
                    "HR@10": r.metrics["hit@10"],
                    "miscalibration (KL)": c_kl,
                    "ILD@10": r.metrics.get("ild@10"),
                    "coverage@10": r.metrics.get("coverage@10"),
                }
            )
            log.info("calibration %.1f: ndcg@10 %.4f, KL %.4f", lam, r.metrics["ndcg@10"], c_kl)
    calibration = pd.DataFrame(rows)
    chosen = 0.0
    if not calibration.empty:
        base_ndcg = calibration.loc[calibration["lambda"] == 0, "NDCG@10"].item()
        ok = calibration[calibration["NDCG@10"] >= (1 - MAX_NDCG_LOSS) * base_ndcg]
        chosen = float(ok["lambda"].max())

    return {
        "booster": booster,
        "names": names,
        "ranker_info": info,
        "results": results,
        "tests": tests,
        "calibration": calibration,
        "calibration_lambda": chosen,
        "better": better,
        "users": int(sampled.size),
        "seconds": time.perf_counter() - t0,
    }


def install(bundle: Path, report: dict) -> bool:
    """Put the knowledge-graph ranker into the bundle if it beat the old one significantly (p < 0.05);
    the chosen calibration strength is recorded either way. Returns whether the ranker was installed."""
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    row = report["tests"].iloc[0]
    kg, base = (report["results"][n].metrics for n in ("hybrid_kg", "hybrid"))
    better = kg["ndcg@10"] > base["ndcg@10"] and float(row["p-value (Holm)"]) < 0.05
    manifest["kg_ranker"] = {
        "test_users": report["users"],
        "ndcg@10": {"with_kg": kg["ndcg@10"], "without": base["ndcg@10"]},
        "relative_difference": float(row["relative difference"]),
        "p_value": float(row["p-value (Holm)"]),
        "installed": bool(better),
    }
    manifest["calibration"] = {"lambda": report["calibration_lambda"], "max_ndcg_loss": MAX_NDCG_LOSS}
    if better:
        if not (bundle / "ranker_base.txt").exists():
            (bundle / "ranker_base.txt").write_bytes((bundle / "ranker.txt").read_bytes())
        booster = report["booster"]
        booster.save_model(str(bundle / "ranker.txt"), num_iteration=booster.best_iteration)
        manifest["feature_names"] = report["names"]
        manifest["ranker"] = {
            k: (float(v) if isinstance(v, (np.floating, float)) else v)
            for k, v in report["ranker_info"].items()
        }
        manifest["test_metrics"] = {k: float(v) for k, v in kg.items()}
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return bool(better)
