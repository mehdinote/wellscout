import numpy as np
import pandas as pd

from wellscout.config import FeatureConfig
from wellscout.features import FEATURE_COLUMNS, FeatureBuilder


def _frame(xs, ys, **cols):
    df = pd.DataFrame({"x": np.asarray(xs, float) * 1000, "y": np.asarray(ys, float) * 1000})
    for k, v in cols.items():
        df[k] = v
    return df


def make_builder():
    exploration = _frame(
        [0, 10, 20, 30],
        [0, 0, 0, 0],
        wellbore_id=[1, 2, 3, 4],
        label=[1, 0, 1, 0],
        depth_m=[3000.0, 3200.0, 2800.0, 3500.0],
        formation_at_td=["A", "B", "A", "B"],
        field=["F1", "", "F2", ""],
    )
    producers = _frame([1, 21], [1, 1], field=["F1", "F2"])
    fields = _frame([0, 20], [0, 0], field=["F1", "F2"], cumulative_oe_mill_sm3=[100.0, 50.0])
    all_wells = pd.concat([exploration, producers], ignore_index=True)
    all_wells["water_depth_m"] = [100.0, 110.0, 120.0, 130.0, 105.0, 125.0]
    return FeatureBuilder(exploration, producers, fields, all_wells, FeatureConfig())


def test_feature_columns_and_finiteness():
    b = make_builder()
    f = b.transform(np.array([5000.0, 25000.0]), np.array([2000.0, 2000.0]))
    assert list(f.columns) == FEATURE_COLUMNS
    assert np.isfinite(f.to_numpy()).all()
    assert ((f["local_success_rate"] >= 0) & (f["local_success_rate"] <= 1)).all()


def test_self_exclusion_changes_distance_to_discovery():
    b = make_builder()
    x = np.array([0.0])
    y = np.array([0.0])
    included = b.transform(x, y)
    excluded = b.transform(x, y, self_ids=np.array([1]))
    assert included["dist_discovery_km"].iloc[0] == 0.0
    assert abs(excluded["dist_discovery_km"].iloc[0] - 20.0) < 1e-6


def test_same_field_producers_are_ignored_for_labelled_wells():
    b = make_builder()
    x = np.array([0.0])
    y = np.array([0.0])
    plain = b.transform(x, y, self_ids=np.array([1]), self_fields=np.array([""]))
    masked = b.transform(x, y, self_ids=np.array([1]), self_fields=np.array(["F1"]))
    assert plain["dist_producer_km"].iloc[0] < 2.0
    assert masked["dist_producer_km"].iloc[0] > 15.0
    assert masked["production_weighted_nb"].iloc[0] < plain["production_weighted_nb"].iloc[0]


def test_distance_increases_away_from_discoveries():
    b = make_builder()
    f = b.transform(np.array([0.0, 100_000.0]), np.array([0.0, 0.0]))
    assert f["dist_discovery_km"].iloc[1] > f["dist_discovery_km"].iloc[0]
