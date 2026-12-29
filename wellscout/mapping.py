"""Interactive Leaflet map of prospectivity scores."""

from __future__ import annotations

from pathlib import Path

import folium
import numpy as np
import pandas as pd
from branca.colormap import LinearColormap
from folium.plugins import HeatMap

from .data import FieldOutline

PALETTE = ["#2c3e80", "#2f7fb8", "#35b0ab", "#9fd356", "#f6d743", "#f28c28", "#d7191c"]


def _colormap(values: np.ndarray) -> LinearColormap:
    lo = float(np.nanpercentile(values, 2))
    hi = float(np.nanpercentile(values, 99.5))
    if hi <= lo:
        hi = lo + 1e-6
    cmap = LinearColormap(PALETTE, vmin=lo, vmax=hi)
    cmap.caption = "Probability of a discovery (model score)"
    return cmap


def build_map(
    grid: pd.DataFrame,
    prospects: pd.DataFrame,
    exploration: pd.DataFrame,
    fields: list[FieldOutline],
    output: Path,
    title: str = "wellscout: next-well prospectivity, Norwegian Continental Shelf",
    cell_km: float = 5.0,
) -> Path:
    """Write a standalone HTML map with the scored grid, wells, fields and top prospects."""
    center = [float(grid["lat"].median()), float(grid["lon"].median())]
    m = folium.Map(location=center, zoom_start=5, tiles="OpenStreetMap", control_scale=True)
    cmap = _colormap(grid["probability"].to_numpy(float))

    heat = folium.FeatureGroup(name="Prospectivity surface", show=True)
    HeatMap(
        grid[["lat", "lon", "probability"]].to_numpy(float).tolist(),
        radius=9,
        blur=12,
        min_opacity=0.25,
        gradient={0.2: "#2c3e80", 0.4: "#35b0ab", 0.6: "#f6d743", 0.8: "#f28c28", 1.0: "#d7191c"},
    ).add_to(heat)
    heat.add_to(m)

    # One GeoJSON layer of square cells keeps the HTML far smaller than one marker per cell.
    half_lat = cell_km / 2.0 / 111.32
    cells = []
    for row in grid.itertuples():
        dlat = half_lat
        dlon = half_lat / max(np.cos(np.radians(row.lat)), 0.1)
        ring = [
            [round(row.lon - dlon, 3), round(row.lat - dlat, 3)],
            [round(row.lon + dlon, 3), round(row.lat - dlat, 3)],
            [round(row.lon + dlon, 3), round(row.lat + dlat, 3)],
            [round(row.lon - dlon, 3), round(row.lat + dlat, 3)],
            [round(row.lon - dlon, 3), round(row.lat - dlat, 3)],
        ]
        cells.append(
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [ring]},
                "properties": {"p": round(float(row.probability), 3)},
            }
        )
    folium.GeoJson(
        {"type": "FeatureCollection", "features": cells},
        name="Scored grid cells",
        show=False,
        style_function=lambda feat: {
            "fillColor": cmap(feat["properties"]["p"]),
            "color": cmap(feat["properties"]["p"]),
            "weight": 0,
            "fillOpacity": 0.7,
        },
        tooltip=folium.GeoJsonTooltip(fields=["p"], aliases=["Score"]),
    ).add_to(m)

    field_layer = folium.FeatureGroup(name="Field outlines", show=True)
    for f in fields:
        for poly in f.polygons:
            simple = poly.simplify(0.002, preserve_topology=True)
            folium.Polygon(
                locations=[(round(lat, 4), round(lon, 4)) for lon, lat in simple.exterior.coords],
                color="#444444",
                weight=1,
                fill=True,
                fill_color="#777777",
                fill_opacity=0.35,
                tooltip=f.name.title(),
            ).add_to(field_layer)
    field_layer.add_to(m)

    disc = folium.FeatureGroup(name="Exploration discoveries", show=True)
    dry = folium.FeatureGroup(name="Exploration dry holes", show=True)
    for label, target, colour in ((1, disc, "#1a9850"), (0, dry, "#555555")):
        sub = exploration[exploration["label"] == label]
        folium.GeoJson(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "geometry": {
                            "type": "Point",
                            "coordinates": [round(r.lon, 4), round(r.lat, 4)],
                        },
                        "properties": {"t": f"{r.name}: {r.content.title()}"},
                    }
                    for r in sub.itertuples()
                ],
            },
            marker=folium.CircleMarker(
                radius=2.2, color=colour, fill=True, fill_opacity=0.8, weight=0.5
            ),
            tooltip=folium.GeoJsonTooltip(fields=["t"], labels=False),
        ).add_to(target)
    disc.add_to(m)
    dry.add_to(m)

    top = folium.FeatureGroup(name="Top prospects", show=True)
    for row in prospects.itertuples():
        popup = (
            f"<b>Rank {row.rank}</b><br>Score {row.probability:.3f}<br>"
            f"{row.lat:.4f} N, {row.lon:.4f} E<br>"
            f"Nearest field: {row.nearest_field.title()} ({row.dist_nearest_field_km:.1f} km)<br>"
            f"Nearest well: {row.dist_nearest_well_km:.1f} km"
        )
        folium.Marker(
            location=[row.lat, row.lon],
            icon=folium.DivIcon(
                icon_size=(26, 26),
                icon_anchor=(13, 13),
                html=(
                    '<div style="background:#d7191c;color:white;border:2px solid white;'
                    "border-radius:50%;width:22px;height:22px;line-height:22px;text-align:center;"
                    'font:bold 11px sans-serif;box-shadow:0 0 4px rgba(0,0,0,.5);">'
                    f"{row.rank}</div>"
                ),
            ),
            popup=folium.Popup(popup, max_width=260),
            tooltip=f"#{row.rank} score {row.probability:.3f}",
        ).add_to(top)
    top.add_to(m)

    cmap.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    title_html = (
        '<div style="position:fixed;top:12px;left:60px;z-index:9999;background:rgba(255,255,255,.92);'
        'padding:8px 14px;border-radius:6px;font:600 15px sans-serif;box-shadow:0 1px 4px rgba(0,0,0,.3);">'
        f"{title}</div>"
    )
    m.get_root().html.add_child(folium.Element(title_html))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(output))
    return output
