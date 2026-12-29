"""End-to-end training, scoring and export steps."""

from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import Config
from .data import Dataset, load_dataset
from .features import FEATURE_COLUMNS, FEATURE_LABELS, FeatureBuilder
from .grid import build_candidate_grid, export_grid, rank_prospects
from .mapping import build_map
from .model import fit_final, permutation_importances, predict, spatial_cross_validate

log = logging.getLogger(__name__)

MODEL_FILE = "model.pkl"
METRICS_FILE = "metrics.json"
GRID_CSV = "prospectivity_grid.csv"
GRID_GEOJSON = "prospectivity_grid.geojson"
TOP_CSV = "top_prospects.csv"
TOP_GEOJSON = "top_prospects.geojson"
MAP_FILE = "prospectivity_map.html"
WELLS_CSV = "exploration_wells.csv"


def resolve_data_dir(config: Config, sample: bool, data_dir: str | None) -> Path:
    if data_dir:
        return config.resolve(data_dir)
    if sample:
        return config.resolve(config.data.sample_dir)
    raw = config.resolve(config.data.raw_dir)
    if (raw / "wellbores.json").exists():
        return raw
    log.info("No downloaded data in %s, using the bundled sample", raw)
    return config.resolve(config.data.sample_dir)


def _builder(ds: Dataset, config: Config) -> FeatureBuilder:
    return FeatureBuilder(
        ds.exploration, ds.producers, ds.field_production, ds.wells, config.features
    )


def train(config: Config, data_dir: Path, out_dir: Path) -> dict[str, Any]:
    ds = load_dataset(data_dir, config.labels)
    ex = ds.exploration
    log.info(
        "%s labelled exploration wells (%s discoveries) from %s",
        len(ex),
        int(ex["label"].sum()),
        data_dir,
    )
    builder = _builder(ds, config)
    feats = builder.transform(
        ex["x"].to_numpy(),
        ex["y"].to_numpy(),
        self_ids=ex["wellbore_id"].to_numpy(),
        self_fields=ex["field"].to_numpy(),
    )
    labels = ex["label"].to_numpy(int)
    cv = spatial_cross_validate(feats, labels, ex["x"].to_numpy(), ex["y"].to_numpy(), config.model)
    model = fit_final(feats, labels, config.model)
    importance = permutation_importances(model, feats, labels, config.model.seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = dict(cv.metrics)
    metrics["data_dir"] = str(data_dir)
    metrics["n_wellbores"] = int(len(ds.wells))
    metrics["n_producing_wells"] = int(len(ds.producers))
    metrics["n_fields"] = int(len(ds.fields))
    metrics["permutation_importance"] = importance
    metrics["feature_labels"] = {k: FEATURE_LABELS[k] for k in FEATURE_COLUMNS}
    (out_dir / METRICS_FILE).write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    wells_out = ex[
        ["wellbore_id", "name", "lon", "lat", "area", "content", "entry_year", "depth_m", "label"]
    ].copy()
    wells_out["cv_fold"] = cv.folds
    wells_out["oof_probability"] = np.round(cv.oof_probability, 5)
    wells_out.to_csv(out_dir / WELLS_CSV, index=False)

    with (out_dir / MODEL_FILE).open("wb") as fh:
        pickle.dump({"model": model, "data_dir": str(data_dir)}, fh)
    return metrics


def score(config: Config, data_dir: Path, out_dir: Path) -> pd.DataFrame:
    model_path = out_dir / MODEL_FILE
    if not model_path.exists():
        raise FileNotFoundError(f"{model_path} not found; run 'wellscout train' first")
    with model_path.open("rb") as fh:
        model = pickle.load(fh)["model"]
    ds = load_dataset(data_dir, config.labels)
    grid = build_candidate_grid(ds.wells, ds.fields, config.grid)
    log.info("scoring %s undrilled grid cells", len(grid))
    builder = _builder(ds, config)
    feats = builder.transform(grid["x"].to_numpy(), grid["y"].to_numpy())
    grid = pd.concat([grid, feats], axis=1)
    grid["probability"] = predict(model, feats)
    grid = grid.sort_values("probability", ascending=False).reset_index(drop=True)
    export_grid(grid, out_dir / GRID_CSV, out_dir / GRID_GEOJSON)

    top = rank_prospects(
        grid, grid["probability"].to_numpy(), ds.fields, config.grid, exploration=ds.exploration
    )
    export_grid(top, out_dir / TOP_CSV, out_dir / TOP_GEOJSON)
    return top


def make_map(config: Config, data_dir: Path, out_dir: Path) -> Path:
    grid_path = out_dir / GRID_CSV
    top_path = out_dir / TOP_CSV
    if not grid_path.exists() or not top_path.exists():
        raise FileNotFoundError("Scored grid not found; run 'wellscout score' first")
    grid = pd.read_csv(grid_path)
    top = pd.read_csv(top_path)
    ds = load_dataset(data_dir, config.labels)
    return build_map(
        grid, top, ds.exploration, ds.fields, out_dir / MAP_FILE, cell_km=config.grid.cell_km
    )
