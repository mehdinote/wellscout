import numpy as np
import pandas as pd
from conftest import needs_sample

from wellscout.config import LabelConfig
from wellscout.data import label_exploration_wells, producer_wells, project, unproject


def test_projection_roundtrip():
    lon = np.array([2.5, 20.0, 30.0])
    lat = np.array([58.0, 72.0, 74.0])
    x, y = project(lon, lat)
    lon2, lat2 = unproject(x, y)
    assert np.allclose(lon, lon2, atol=1e-6)
    assert np.allclose(lat, lat2, atol=1e-6)
    # One degree of latitude is about 111 km.
    _, y0 = project(np.array([5.0]), np.array([60.0]))
    _, y1 = project(np.array([5.0]), np.array([61.0]))
    assert 110_000 < abs(y1[0] - y0[0]) < 112_500


def _wells(rows):
    df = pd.DataFrame(rows)
    df["vertical_depth_m"] = 3000.0
    df["total_depth_m"] = 3100.0
    return df


def test_labels_drop_sidetracks_and_unknown_results():
    wells = _wells(
        [
            {"well_type": "EXPLORATION", "borehole": "initial", "content": "OIL"},
            {"well_type": "EXPLORATION", "borehole": "initial", "content": "DRY"},
            {"well_type": "EXPLORATION", "borehole": "initial", "content": "OIL SHOWS"},
            {"well_type": "EXPLORATION", "borehole": "sidetrack", "content": "OIL"},
            {"well_type": "EXPLORATION", "borehole": "initial", "content": "NOT APPLICABLE"},
            {"well_type": "DEVELOPMENT", "borehole": "initial", "content": "OIL"},
        ]
    )
    out = label_exploration_wells(wells, LabelConfig())
    assert out["label"].tolist() == [1, 0, 0]


def test_producers_only_producing_development_wells():
    wells = pd.DataFrame(
        {
            "well_type": ["DEVELOPMENT", "DEVELOPMENT", "EXPLORATION"],
            "status": ["PRODUCING", "P&A", "PRODUCING"],
        }
    )
    assert len(producer_wells(wells)) == 1


@needs_sample
def test_sample_loads(sample):
    assert len(sample.wells) > 1000
    assert len(sample.exploration) > 100
    assert set(sample.exploration["label"].unique()) == {0, 1}
    assert len(sample.producers) > 50
    assert len(sample.fields) > 10
    assert (sample.field_production["cumulative_oe_mill_sm3"] > 0).sum() > 10
    assert sample.wells["lat"].between(56.0, 60.0).all()
