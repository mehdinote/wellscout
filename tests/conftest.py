from pathlib import Path

import pytest

from wellscout.config import load_config
from wellscout.data import load_dataset

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "sample"

needs_sample = pytest.mark.skipif(
    not (SAMPLE / "wellbores.json").exists(), reason="bundled sample data not available"
)


@pytest.fixture(scope="session")
def config():
    return load_config(ROOT / "wellscout.toml")


@pytest.fixture(scope="session")
def sample(config):
    return load_dataset(SAMPLE, config.labels)
