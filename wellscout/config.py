"""Configuration loading for wellscout."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - Python 3.10
    import tomli as tomllib


@dataclass
class DataConfig:
    raw_dir: str = "data/raw"
    sample_dir: str = "data/sample"


@dataclass
class LabelConfig:
    discovery_contents: list[str] = field(
        default_factory=lambda: ["OIL", "GAS", "OIL/GAS", "GAS/CONDENSATE", "OIL/GAS/CONDENSATE"]
    )
    dry_contents: list[str] = field(
        default_factory=lambda: ["DRY", "SHOWS", "OIL SHOWS", "GAS SHOWS", "OIL/GAS SHOWS", "WATER"]
    )


@dataclass
class FeatureConfig:
    bandwidth_km: float = 5.0
    success_prior_strength: float = 2.0
    nearest_formations: int = 7
    formation_radius_km: float = 30.0


@dataclass
class ModelConfig:
    n_splits: int = 5
    block_km: float = 50.0
    seed: int = 42
    learning_rate: float = 0.05
    max_iter: int = 300
    max_leaf_nodes: int = 15
    min_samples_leaf: int = 20
    l2_regularization: float = 1.0


@dataclass
class GridConfig:
    cell_km: float = 5.0
    exclusion_km: float = 2.0
    max_well_distance_km: float = 40.0
    top_n: int = 25
    min_separation_km: float = 10.0


@dataclass
class OutputConfig:
    dir: str = "outputs"


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    labels: LabelConfig = field(default_factory=LabelConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    grid: GridConfig = field(default_factory=GridConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    root: Path = field(default_factory=Path.cwd)

    def resolve(self, path: str | Path) -> Path:
        """Resolve a path relative to the directory the config was loaded from."""
        p = Path(path)
        return p if p.is_absolute() else self.root / p


_SECTIONS: dict[str, type] = {
    "data": DataConfig,
    "labels": LabelConfig,
    "features": FeatureConfig,
    "model": ModelConfig,
    "grid": GridConfig,
    "output": OutputConfig,
}


def _build(cls: type, values: dict[str, Any], section: str) -> Any:
    known = {f.name for f in fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"Unknown keys in [{section}]: {', '.join(sorted(unknown))}")
    return cls(**values)


def load_config(path: str | Path | None = None) -> Config:
    """Load a TOML config file. None looks for wellscout.toml in the working directory."""
    if path is None:
        candidate = Path.cwd() / "wellscout.toml"
        if not candidate.exists():
            return Config()
        path = candidate
    path = Path(path)
    with path.open("rb") as fh:
        raw = tomllib.load(fh)
    unknown = set(raw) - set(_SECTIONS)
    if unknown:
        raise ValueError(f"Unknown sections: {', '.join(sorted(unknown))}")
    kwargs = {name: _build(cls, raw.get(name, {}), name) for name, cls in _SECTIONS.items()}
    return Config(**kwargs, root=path.resolve().parent)
