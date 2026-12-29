"""Gradient boosting model with spatial block cross-validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from .config import ModelConfig
from .features import FEATURE_COLUMNS


def make_model(config: ModelConfig) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        learning_rate=config.learning_rate,
        max_iter=config.max_iter,
        max_leaf_nodes=config.max_leaf_nodes,
        min_samples_leaf=config.min_samples_leaf,
        l2_regularization=config.l2_regularization,
        early_stopping=False,
        random_state=config.seed,
    )


def spatial_blocks(x: np.ndarray, y: np.ndarray, block_km: float) -> np.ndarray:
    """Assign each point to a square block of the projected grid."""
    size = block_km * 1000.0
    bx = np.floor(np.asarray(x, float) / size).astype(int)
    by = np.floor(np.asarray(y, float) / size).astype(int)
    return np.array([f"{a}_{b}" for a, b in zip(bx, by, strict=True)])


def assign_folds(groups: np.ndarray, n_splits: int, seed: int) -> np.ndarray:
    """Distribute spatial blocks across folds, balancing well counts.

    Blocks are shuffled and greedily placed in the fold with the fewest wells so far.
    """
    rng = np.random.default_rng(seed)
    unique, counts = np.unique(groups, return_counts=True)
    order = rng.permutation(len(unique))
    n_splits = min(n_splits, len(unique))
    load = np.zeros(n_splits, dtype=int)
    fold_of_group: dict[str, int] = {}
    for i in order:
        f = int(np.argmin(load))
        fold_of_group[unique[i]] = f
        load[f] += counts[i]
    return np.array([fold_of_group[g] for g in groups])


def top_decile_lift(y: np.ndarray, p: np.ndarray) -> float:
    n_top = max(1, int(round(len(p) * 0.1)))
    top = np.argsort(-p)[:n_top]
    base = y.mean()
    return float(y[top].mean() / base) if base > 0 else float("nan")


@dataclass
class CVResult:
    oof_probability: np.ndarray
    folds: np.ndarray
    metrics: dict[str, Any] = field(default_factory=dict)


def spatial_cross_validate(
    features: pd.DataFrame, labels: np.ndarray, x: np.ndarray, y: np.ndarray, config: ModelConfig
) -> CVResult:
    """Out-of-fold predictions where whole spatial blocks are held out together."""
    X = features[FEATURE_COLUMNS].to_numpy(float)
    labels = np.asarray(labels, int)
    groups = spatial_blocks(x, y, config.block_km)
    folds = assign_folds(groups, config.n_splits, config.seed)
    oof = np.full(len(labels), np.nan)
    per_fold = []
    for f in sorted(set(folds)):
        test = folds == f
        train = ~test
        model = make_model(config)
        model.fit(X[train], labels[train])
        oof[test] = model.predict_proba(X[test])[:, 1]
        entry: dict[str, Any] = {
            "fold": int(f),
            "n_test": int(test.sum()),
            "n_blocks": int(len(set(groups[test]))),
            "discovery_rate": float(labels[test].mean()),
        }
        if len(set(labels[test])) == 2:
            entry["roc_auc"] = float(roc_auc_score(labels[test], oof[test]))
        per_fold.append(entry)

    metrics: dict[str, Any] = {
        "n_wells": int(len(labels)),
        "n_discoveries": int(labels.sum()),
        "discovery_rate": float(labels.mean()),
        "n_blocks": int(len(set(groups))),
        "block_km": config.block_km,
        "n_splits": int(len(set(folds))),
        "roc_auc": float(roc_auc_score(labels, oof)),
        "average_precision": float(average_precision_score(labels, oof)),
        "brier_score": float(brier_score_loss(labels, oof)),
        "top_decile_lift": top_decile_lift(labels, oof),
        "folds": per_fold,
    }

    # Reference points: random (non-spatial) CV and two single-feature baselines.
    random_groups = np.arange(len(labels))
    rand_oof = np.full(len(labels), np.nan)
    for train_idx, test_idx in GroupKFold(n_splits=config.n_splits).split(X, labels, random_groups):
        m = make_model(config)
        m.fit(X[train_idx], labels[train_idx])
        rand_oof[test_idx] = m.predict_proba(X[test_idx])[:, 1]
    metrics["random_cv_roc_auc"] = float(roc_auc_score(labels, rand_oof))
    metrics["baseline_auc_local_success_rate"] = float(
        roc_auc_score(labels, features["local_success_rate"].to_numpy(float))
    )
    metrics["baseline_auc_nearest_discovery"] = float(
        roc_auc_score(labels, -features["dist_discovery_km"].to_numpy(float))
    )
    return CVResult(oof_probability=oof, folds=folds, metrics=metrics)


def fit_final(
    features: pd.DataFrame, labels: np.ndarray, config: ModelConfig
) -> HistGradientBoostingClassifier:
    model = make_model(config)
    model.fit(features[FEATURE_COLUMNS].to_numpy(float), np.asarray(labels, int))
    return model


def permutation_importances(
    model: HistGradientBoostingClassifier,
    features: pd.DataFrame,
    labels: np.ndarray,
    seed: int,
    n_repeats: int = 10,
) -> dict[str, float]:
    result = permutation_importance(
        model,
        features[FEATURE_COLUMNS].to_numpy(float),
        np.asarray(labels, int),
        scoring="roc_auc",
        n_repeats=n_repeats,
        random_state=seed,
    )
    pairs = zip(FEATURE_COLUMNS, result.importances_mean, strict=True)
    return {k: float(v) for k, v in sorted(pairs, key=lambda kv: -kv[1])}


def predict(model: HistGradientBoostingClassifier, features: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(features[FEATURE_COLUMNS].to_numpy(float))[:, 1]
