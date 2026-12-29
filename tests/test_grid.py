import json

import numpy as np
import pandas as pd
from conftest import needs_sample

from wellscout.config import GridConfig
from wellscout.grid import build_candidate_grid, export_grid, load_land, rank_prospects


def test_land_mask_bundled():
    assert len(load_land()) > 0


@needs_sample
def test_candidate_grid_respects_exclusion(sample):
    cfg = GridConfig(cell_km=5.0, exclusion_km=2.0, max_well_distance_km=30.0)
    grid = build_candidate_grid(sample.wells, sample.fields, cfg)
    assert len(grid) > 100
    assert (grid["dist_nearest_well_km"] >= 2.0 - 1e-9).all()
    assert (grid["dist_nearest_well_km"] <= 30.0 + 1e-9).all()


@needs_sample
def test_rank_prospects_separation_and_export(sample, tmp_path):
    cfg = GridConfig(top_n=5, min_separation_km=10.0)
    grid = build_candidate_grid(sample.wells, sample.fields, cfg)
    rng = np.random.default_rng(0)
    prob = rng.random(len(grid))
    top = rank_prospects(grid, prob, sample.fields, cfg, exploration=sample.exploration)
    assert len(top) == 5
    assert top["rank"].tolist() == [1, 2, 3, 4, 5]
    assert top["probability"].is_monotonic_decreasing
    xy = top[["x", "y"]].to_numpy()
    for i in range(len(xy)):
        for j in range(i + 1, len(xy)):
            assert np.hypot(*(xy[i] - xy[j])) >= 10_000 - 1e-6
    assert "nearest_exploration_well" in top.columns
    export_grid(top, tmp_path / "top.csv", tmp_path / "top.geojson")
    gj = json.loads((tmp_path / "top.geojson").read_text())
    assert gj["type"] == "FeatureCollection"
    assert len(gj["features"]) == 5
    assert len(pd.read_csv(tmp_path / "top.csv")) == 5
