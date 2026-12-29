"""Load and normalise wellbore, field and production records."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

from .config import LabelConfig
from .sources import FIELDS_FILE, PRODUCTION_FILE, WELLBORES_FILE

# ETRS89 / LAEA Europe: equal-area, distances in metres across the Norwegian shelf.
PROJECTED_CRS = "EPSG:3035"
_TO_LAEA = Transformer.from_crs("EPSG:4326", PROJECTED_CRS, always_xy=True)
_TO_WGS84 = Transformer.from_crs(PROJECTED_CRS, "EPSG:4326", always_xy=True)

PRODUCING_STATUSES = {"PRODUCING", "PRODUCING/INJECTING", "ONLINE/OPERATIONAL"}


def project(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project WGS84 longitude/latitude to LAEA metres."""
    x, y = _TO_LAEA.transform(np.asarray(lon, dtype=float), np.asarray(lat, dtype=float))
    return np.asarray(x), np.asarray(y)


def unproject(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of project(), returning longitude and latitude."""
    lon, lat = _TO_WGS84.transform(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    return np.asarray(lon), np.asarray(lat)


def _clean_text(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip()


def _geometry_xy(feature: dict) -> tuple[float, float]:
    geom = feature.get("geometry") or {}
    try:
        return float(geom.get("x")), float(geom.get("y"))
    except (TypeError, ValueError):
        attrs = feature.get("attributes", {})
        try:
            return float(attrs.get("wlbEwDecDeg")), float(attrs.get("wlbNsDecDeg"))
        except (TypeError, ValueError):
            return float("nan"), float("nan")


def load_wellbores(path: Path) -> pd.DataFrame:
    """Read a cached FactMaps wellbore layer into a tidy frame."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = []
    for feat in payload["features"]:
        a = feat.get("attributes", {})
        lon, lat = _geometry_xy(feat)
        rows.append(
            {
                "wellbore_id": a.get("wlbNpdidWellbore"),
                "name": a.get("wlbWellboreName"),
                "well_type": a.get("wlbWellType"),
                "purpose": a.get("wlbPurpose"),
                "status": a.get("wlbStatus"),
                "content": a.get("wlbContent"),
                "borehole": a.get("wlbDiskosWellboreType"),
                "discovery": a.get("wlbDiscovery"),
                "field": a.get("wlbField"),
                "area": a.get("wlbMainArea"),
                "operator": a.get("wlbDrillingOperator"),
                "entry_year": a.get("wlbEntryYear"),
                "water_depth_m": a.get("wlbWaterDepth"),
                "vertical_depth_m": a.get("wlbFinalVerticalDepth"),
                "total_depth_m": a.get("wlbTotalDepth"),
                "formation_at_td": a.get("wlbFormationAtTd"),
                "lon": lon,
                "lat": lat,
            }
        )
    df = pd.DataFrame(rows)
    text_cols = (
        "name",
        "well_type",
        "purpose",
        "status",
        "content",
        "borehole",
        "discovery",
        "field",
        "area",
        "operator",
        "formation_at_td",
    )
    for col in text_cols:
        df[col] = _clean_text(df[col])
    for col in ("water_depth_m", "vertical_depth_m", "total_depth_m", "entry_year", "lon", "lat"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[np.isfinite(df["lon"]) & np.isfinite(df["lat"])].reset_index(drop=True)
    df["x"], df["y"] = project(df["lon"].to_numpy(), df["lat"].to_numpy())
    return df


def label_exploration_wells(wells: pd.DataFrame, labels: LabelConfig) -> pd.DataFrame:
    """Select original exploration wellbores and label them discovery (1) or dry (0).

    Sidetracks and re-entries are dropped because they repeat a location that was already
    tested. Wells with an unknown or non-applicable result are dropped.
    """
    mask = (wells["well_type"] == "EXPLORATION") & (wells["borehole"] == "initial")
    ex = wells[mask].copy()
    content = ex["content"].str.upper()
    discovery = content.isin([c.upper() for c in labels.discovery_contents])
    dry = content.isin([c.upper() for c in labels.dry_contents])
    ex["label"] = np.where(discovery, 1, np.where(dry, 0, -1))
    ex = ex[ex["label"] >= 0].reset_index(drop=True)
    ex["depth_m"] = ex["vertical_depth_m"].fillna(ex["total_depth_m"])
    return ex


def producer_wells(wells: pd.DataFrame) -> pd.DataFrame:
    """Development wellbores that are currently producing."""
    mask = (wells["well_type"] == "DEVELOPMENT") & wells["status"].isin(PRODUCING_STATUSES)
    return wells[mask].reset_index(drop=True)


@dataclass
class FieldOutline:
    name: str
    npdid: int | None
    polygons: list[Polygon]
    lon: float
    lat: float
    x: float
    y: float


def load_fields(path: Path) -> list[FieldOutline]:
    """Read field outlines and compute a representative point for each field."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    out: list[FieldOutline] = []
    for feat in payload["features"]:
        a = feat.get("attributes", {})
        rings = (feat.get("geometry") or {}).get("rings") or []
        polys: list[Polygon] = []
        for ring in rings:
            if len(ring) < 4:
                continue
            poly = orient(Polygon(ring), sign=1.0)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if poly.geom_type == "Polygon" and poly.area > 0:
                polys.append(poly)
        if not polys:
            continue
        biggest = max(polys, key=lambda p: p.area)
        pt = biggest.representative_point()
        x, y = project(np.array([pt.x]), np.array([pt.y]))
        out.append(
            FieldOutline(
                name=str(a.get("fldName") or "").strip(),
                npdid=a.get("fldNpdidField"),
                polygons=polys,
                lon=float(pt.x),
                lat=float(pt.y),
                x=float(x[0]),
                y=float(y[0]),
            )
        )
    return out


def load_production(path: Path) -> pd.DataFrame:
    """Cumulative net oil equivalent production per field, in million Sm3."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["field"] = _clean_text(df["prfInformationCarrier"]).str.upper()
    df["oe"] = pd.to_numeric(df["prfPrdOeNetMillSm3"], errors="coerce").fillna(0.0)
    return df.groupby("field", as_index=False).agg(
        cumulative_oe_mill_sm3=("oe", "sum"),
        first_year=("prfYear", "min"),
        last_year=("prfYear", "max"),
    )


def field_production_points(fields: list[FieldOutline], production: pd.DataFrame) -> pd.DataFrame:
    """Join cumulative production to field locations."""
    lookup = production.set_index("field")["cumulative_oe_mill_sm3"]
    rows = [
        {
            "field": f.name,
            "lon": f.lon,
            "lat": f.lat,
            "x": f.x,
            "y": f.y,
            "cumulative_oe_mill_sm3": float(lookup.get(f.name.upper(), 0.0)),
        }
        for f in fields
    ]
    return pd.DataFrame(rows)


@dataclass
class Dataset:
    wells: pd.DataFrame
    exploration: pd.DataFrame
    producers: pd.DataFrame
    fields: list[FieldOutline]
    field_production: pd.DataFrame
    source_dir: Path


def load_dataset(directory: Path, labels: LabelConfig) -> Dataset:
    """Load all inputs from a directory created by the fetch command or the bundled sample."""
    directory = Path(directory)
    wells = load_wellbores(directory / WELLBORES_FILE)
    fields = load_fields(directory / FIELDS_FILE)
    production = load_production(directory / PRODUCTION_FILE)
    return Dataset(
        wells=wells,
        exploration=label_exploration_wells(wells, labels),
        producers=producer_wells(wells),
        fields=fields,
        field_production=field_production_points(fields, production),
        source_dir=directory,
    )
