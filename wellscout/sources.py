"""Download public wellbore, field and production data from the Norwegian Offshore Directorate."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import requests

log = logging.getLogger(__name__)

MAPSERVER = "https://factmaps.sodir.no/api/rest/services/Factmaps/FactMapsWGS84/MapServer"
WELLBORE_LAYER = 201
FIELD_LAYER = 502
PRODUCTION_URL = (
    "https://factpages.sodir.no/public?/Factpages/external/tableview/field_production_monthly"
    "&rs:Command=Render&rc:Toolbar=false&rc:Parameters=f&IpAddress=not_used"
    "&CultureCode=en&rs:Format=CSV&Top100=false"
)

WELLBORES_FILE = "wellbores.json"
FIELDS_FILE = "fields.json"
PRODUCTION_FILE = "field_production_monthly.csv"

USER_AGENT = "wellscout/0.1 (+https://github.com/mehdinote/wellscout)"
PAGE_SIZE = 1000


def _get(
    session: requests.Session, url: str, params: dict[str, Any] | None = None
) -> requests.Response:
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            resp = session.get(url, params=params, timeout=120)
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:  # pragma: no cover - network dependent
            last_error = exc
            time.sleep(2**attempt)
    raise RuntimeError(f"Failed to download {url}: {last_error}")


def fetch_layer(layer: int, session: requests.Session | None = None) -> dict[str, Any]:
    """Fetch every feature of a FactMaps layer as an Esri JSON feature set."""
    session = session or requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    url = f"{MAPSERVER}/{layer}/query"
    features: list[dict[str, Any]] = []
    offset = 0
    while True:
        params = {
            "where": "1=1",
            "outFields": "*",
            "returnGeometry": "true",
            "outSR": 4326,
            "orderByFields": "OBJECTID",
            "resultOffset": offset,
            "resultRecordCount": PAGE_SIZE,
            "f": "json",
        }
        payload = _get(session, url, params).json()
        if "error" in payload:
            raise RuntimeError(f"FactMaps error for layer {layer}: {payload['error']}")
        page = payload.get("features", [])
        features.extend(page)
        log.info("layer %s: fetched %s features", layer, len(features))
        if not page or (len(page) < PAGE_SIZE and not payload.get("exceededTransferLimit")):
            break
        offset += len(page)
    return {"layer": layer, "source": url, "features": features}


def download_all(raw_dir: Path) -> dict[str, Path]:
    """Download wellbores, field outlines and monthly field production into raw_dir."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    paths = {
        "wellbores": raw_dir / WELLBORES_FILE,
        "fields": raw_dir / FIELDS_FILE,
        "production": raw_dir / PRODUCTION_FILE,
    }
    for key, layer in (("wellbores", WELLBORE_LAYER), ("fields", FIELD_LAYER)):
        data = fetch_layer(layer, session)
        paths[key].write_text(json.dumps(data), encoding="utf-8")
    paths["production"].write_bytes(_get(session, PRODUCTION_URL).content)
    return paths
