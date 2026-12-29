import json

from conftest import ROOT, needs_sample

from wellscout.cli import main
from wellscout.pipeline import GRID_CSV, MAP_FILE, METRICS_FILE, TOP_CSV


@needs_sample
def test_cli_run_on_sample(tmp_path):
    out = tmp_path / "out"
    rc = main(["run", "--sample", "-c", str(ROOT / "wellscout.toml"), "-o", str(out)])
    assert rc == 0
    metrics = json.loads((out / METRICS_FILE).read_text())
    assert 0.5 < metrics["roc_auc"] <= 1.0
    assert (out / GRID_CSV).exists()
    assert (out / TOP_CSV).exists()
    html = (out / MAP_FILE).read_text()
    assert "leaflet" in html.lower()
