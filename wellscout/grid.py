"""Candidate grid of undrilled locations and prospect ranking."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from shapely import contains_xy
from shapely.geometry import Polygon

from .config import GridConfig
from .data import FieldOutline, project, unproject

LAND_FILE = Path(__file__).parent / "assets" / "land_ncs.geojson"


def load_land(path: Path = LAND_FILE) -> list:
    """Load the bundled land polygons (Natural Earth, clipped to the Norwegian shelf)."""
    from shapely.geometry import shape

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return [shape(f["geometry"]) for f in payload["features"]]


def on_land(lon: np.ndarray, lat: np.ndarray, land: list) -> np.ndarray:
    mask = np.zeros(len(lon), dtype=bool)
    for poly in land:
        minx, miny, maxx, maxy = poly.bounds
        box = (lon >= minx) & (lon <= maxx) & (lat >= miny) & (lat <= maxy) & ~mask
        if box.any():
            mask[box] |= contains_xy(poly, lon[box], lat[box])
    return mask


def build_candidate_grid(
    wells: pd.DataFrame, fields: list[FieldOutline], config: GridConfig
) -> pd.DataFrame:
    """Regular grid over the explored shelf, keeping cells that have not been drilled.

    A cell is kept when it lies within max_well_distance_km of an existing wellbore
    (so it is on the explored shelf), at least exclusion_km from every wellbore, and
    outside every field outline.
    """
    step = config.cell_km * 1000.0
    wx = wells["x"].to_numpy(float)
    wy = wells["y"].to_numpy(float)
    margin = config.max_well_distance_km * 1000.0
    xs = np.arange(wx.min() - margin, wx.max() + margin, step)
    ys = np.arange(wy.min() - margin, wy.max() + margin, step)
    gx, gy = np.meshgrid(xs, ys)
    gx, gy = gx.ravel(), gy.ravel()

    tree = cKDTree(np.column_stack([wx, wy]))
    dist, _ = tree.query(np.column_stack([gx, gy]), k=1)
    keep = (dist <= margin) & (dist >= config.exclusion_km * 1000.0)
    gx, gy, dist = gx[keep], gy[keep], dist[keep]

    lon, lat = unproject(gx, gy)
    inside = np.zeros(len(gx), dtype=bool)
    for f in fields:
        for poly in f.polygons:
            minx, miny, maxx, maxy = poly.bounds
            box = (lon >= minx) & (lon <= maxx) & (lat >= miny) & (lat <= maxy)
            if box.any():
                inside[box] |= contains_xy(poly, lon[box], lat[box])
    gx, gy, dist, lon, lat = (a[~inside] for a in (gx, gy, dist, lon, lat))
    land = on_land(lon, lat, load_land())
    gx, gy, dist, lon, lat = (a[~land] for a in (gx, gy, dist, lon, lat))
    return pd.DataFrame(
        {
            "x": gx,
            "y": gy,
            "lon": lon,
            "lat": lat,
            "dist_nearest_well_km": dist / 1000.0,
        }
    )


def _project_polygon(poly: Polygon) -> Polygon:
    xs, ys = poly.exterior.coords.xy
    px, py = project(np.asarray(xs), np.asarray(ys))
    return Polygon(np.column_stack([px, py]))


def nearest_field_names(
    x: np.ndarray, y: np.ndarray, fields: list[FieldOutline]
) -> tuple[list[str], np.ndarray]:
    """Name of, and distance in km to, the closest field outline for each projected point."""
    from shapely import points as shp_points
    from shapely.strtree import STRtree

    n = len(x)
    if not fields:
        return [""] * n, np.full(n, np.nan)
    projected: list[Polygon] = []
    owner: list[int] = []
    for fi, f in enumerate(fields):
        for poly in f.polygons:
            projected.append(_project_polygon(poly))
            owner.append(fi)
    tree = STRtree(projected)
    pts = shp_points(np.asarray(x, float), np.asarray(y, float))
    pairs, dist = tree.query_nearest(pts, return_distance=True, all_matches=False)
    names = [""] * n
    dist_km = np.full(n, np.nan)
    for q, pi, d in zip(pairs[0], pairs[1], dist, strict=True):
        names[q] = fields[owner[pi]].name
        dist_km[q] = d / 1000.0
    return names, dist_km


def rank_prospects(
    grid: pd.DataFrame,
    probability: np.ndarray,
    fields: list[FieldOutline],
    config: GridConfig,
    exploration: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Pick the top cells, suppressing neighbours closer than min_separation_km."""
    scored = grid.copy()
    scored["probability"] = probability
    scored = scored.sort_values("probability", ascending=False).reset_index(drop=True)
    sep = config.min_separation_km * 1000.0
    chosen: list[int] = []
    chosen_xy: list[tuple[float, float]] = []
    for i, row in scored.iterrows():
        if all(np.hypot(row.x - cx, row.y - cy) >= sep for cx, cy in chosen_xy):
            chosen.append(int(i))
            chosen_xy.append((float(row.x), float(row.y)))
        if len(chosen) >= config.top_n:
            break
    top = scored.loc[chosen].reset_index(drop=True)
    top.insert(0, "rank", np.arange(1, len(top) + 1))
    names, fdist = nearest_field_names(top["x"].to_numpy(), top["y"].to_numpy(), fields)
    top["nearest_field"] = names
    top["dist_nearest_field_km"] = fdist
    if exploration is not None and len(exploration):
        ex_tree = cKDTree(exploration[["x", "y"]].to_numpy(float))
        d, i = ex_tree.query(top[["x", "y"]].to_numpy(float), k=1)
        top["nearest_exploration_well"] = exploration["name"].to_numpy()[i]
        top["nearest_exploration_result"] = exploration["content"].to_numpy()[i]
        top["dist_nearest_exploration_km"] = d / 1000.0
    return top


def export_grid(grid: pd.DataFrame, csv_path: Path, geojson_path: Path) -> None:
    cols = [c for c in grid.columns if c not in ("x", "y")]
    grid[cols].to_csv(csv_path, index=False, float_format="%.5f")
    features = []
    for rec in grid[cols].to_dict(orient="records"):
        lon = float(rec.pop("lon"))
        lat = float(rec.pop("lat"))
        props = {
            k: (round(float(v), 5) if isinstance(v, (float, np.floating)) else v)
            for k, v in rec.items()
        }
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [round(lon, 5), round(lat, 5)]},
                "properties": props,
            }
        )
    geojson_path.write_text(
        json.dumps({"type": "FeatureCollection", "features": features}), encoding="utf-8"
    )
