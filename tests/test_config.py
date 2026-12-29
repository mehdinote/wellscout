from pathlib import Path

import pytest

from wellscout.config import Config, load_config

ROOT = Path(__file__).resolve().parents[1]


def test_defaults_when_no_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = load_config()
    assert isinstance(cfg, Config)
    assert cfg.model.n_splits == 5


def test_repo_config_loads():
    cfg = load_config(ROOT / "wellscout.toml")
    assert cfg.features.bandwidth_km > 0
    assert cfg.grid.cell_km > 0
    assert cfg.resolve("data/sample").is_absolute()


def test_unknown_key_rejected(tmp_path):
    path = tmp_path / "bad.toml"
    path.write_text("[model]\nnot_a_key = 1\n")
    with pytest.raises(ValueError):
        load_config(path)


def test_unknown_section_rejected(tmp_path):
    path = tmp_path / "bad.toml"
    path.write_text("[nope]\nx = 1\n")
    with pytest.raises(ValueError):
        load_config(path)
