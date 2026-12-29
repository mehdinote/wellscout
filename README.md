# wellscout

Rank undrilled locations for the next oil and gas exploration well.

`wellscout` learns from the drilling history of the Norwegian Continental Shelf and scores a
grid of undrilled cells by the probability that an exploration well drilled there would make a
discovery. It uses only public data from the Norwegian Offshore Directorate (Sodir), needs no
API keys, and writes ranked prospects as CSV and GeoJSON plus an interactive Leaflet map.

![Prospectivity map of the Norwegian Continental Shelf](docs/map.png)

## What it does

1. **Fetch** wellbores, field outlines and monthly field production from Sodir.
2. **Label** original exploration wellbores (wildcats and appraisals, sidetracks and re-entries
   excluded) as discoveries (oil, gas, oil/gas, gas/condensate) or dry holes (dry wells, shows
   and water).
3. **Engineer spatial features** for every well, leaving the well itself out of its own
   neighbourhood:
   - distance to the nearest discovery, dry hole, producing development well and producing field;
   - kernel-weighted local success rate and exploration well density (Gaussian kernel);
   - production-weighted neighbourhood, using cumulative field production in oil equivalents;
   - producing-well density;
   - water depth interpolated from nearby wellbores;
   - median depth of nearby exploration wells;
   - historical success rate of the locally dominant formation at total depth.
4. **Train** a gradient boosting classifier (`HistGradientBoostingClassifier`) and evaluate it
   with spatial block cross-validation: the shelf is split into 50 km blocks and whole blocks are
   held out together, so neighbouring wells cannot leak between training and test folds.
5. **Score** a 5 km grid of undrilled cells. Cells are kept if they are on the explored shelf
   (within 40 km of a wellbore), at least 2 km from every wellbore, outside field outlines and
   offshore.
6. **Rank** the top prospects with a minimum separation of 10 km between picks, and export
   CSV, GeoJSON and an interactive map.

### Avoiding target leakage

Development wells and field production exist because a discovery was made. For a labelled
exploration well, producing wells and production belonging to the same field are ignored when
its features are computed, and the well itself is removed from its neighbourhood. Without this,
the model would partly learn from the outcome it is supposed to predict.

## Installation

```bash
git clone https://github.com/mehdinote/wellscout.git
cd wellscout
python -m pip install -e .
```

Python 3.10 or newer is required.

## Usage

```bash
wellscout fetch          # download Sodir data into data/raw
wellscout train          # features, spatial cross-validation, final model
wellscout score          # score the undrilled grid and rank prospects
wellscout map            # interactive map
wellscout run            # train, score and map in one go
```

A small cached sample covering the southern and central North Sea ships with the repository,
so the pipeline can run without downloading anything:

```bash
wellscout run --sample
```

All parameters (kernel bandwidth, block size, grid spacing, exclusion distances, number of
prospects) live in [`wellscout.toml`](wellscout.toml). Pass another file with `--config`.

### Outputs

| File | Content |
| --- | --- |
| `outputs/metrics.json` | Cross-validation metrics, fold details and permutation importances |
| `outputs/exploration_wells.csv` | Labelled wells with out-of-fold probabilities |
| `outputs/model.pkl` | Fitted model |
| `outputs/prospectivity_grid.csv` / `.geojson` | Every scored undrilled cell with its features |
| `outputs/top_prospects.csv` / `.geojson` | Ranked prospects with nearest field and nearest exploration well |
| `outputs/prospectivity_map.html` | Interactive Leaflet map |

## Results

Full run on Sodir data downloaded on 29 December 2026: 9,834 wellbores with coordinates,
1,709 labelled original exploration wellbores (947 discoveries, 55.4%), 1,539 producing
development wells and 141 field outlines.

| Metric | Value |
| --- | --- |
| Spatial CV ROC AUC (5 folds, 50 km blocks, 152 blocks) | **0.743** |
| Spatial CV average precision | 0.754 |
| Spatial CV Brier score | 0.212 |
| Top-decile lift | 1.49 |
| Random 5-fold CV ROC AUC (for comparison) | 0.804 |
| Baseline: distance to nearest discovery, ROC AUC | 0.719 |
| Baseline: kernel local success rate, ROC AUC | 0.678 |

ROC AUC per spatial fold: 0.761, 0.766, 0.687, 0.776, 0.731.

Random cross-validation scores higher (0.804) than spatial cross-validation (0.743), which is
the usual sign that nearby wells share information. The spatial figure is the one to trust for
locations away from existing wells. The model improves on both single-feature baselines.

Permutation importance (drop in ROC AUC on the training data):

| Feature | Importance |
| --- | --- |
| Distance to nearest discovery | 0.130 |
| Kernel exploration well density | 0.072 |
| Distance to nearest dry hole | 0.041 |
| Kernel producing-well density | 0.041 |
| Kernel-weighted local success rate | 0.040 |
| Water depth | 0.040 |
| Median depth of nearby exploration wells | 0.024 |
| Distance to nearest producing well | 0.022 |
| Production-weighted neighbourhood | 0.020 |
| Distance to nearest producing field | 0.016 |
| Success rate of the locally dominant formation | 0.012 |

The model then scored 28,476 undrilled 5 km cells. Top 10 prospects:

| Rank | Latitude | Longitude | Score | Nearest field (km) | Nearest exploration well (result, km) | Water depth (m) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 71.366 N | 22.463 E | 0.975 | Goliat (6.6) | 7122/8-4 S (oil, 2.2) | 406 |
| 2 | 65.598 N | 7.270 E | 0.974 | Skarv (5.4) | 6507/4-5 S (gas, 4.5) | 443 |
| 3 | 61.116 N | 1.998 E | 0.968 | Gullfaks Sør (0.5) | 34/10-37 (oil, 2.3) | 140 |
| 4 | 72.087 N | 22.794 E | 0.961 | Snøhvit (47.6) | 7222/11-2 (oil, 6.7) | 350 |
| 5 | 73.474 N | 24.455 E | 0.955 | Johan Castberg (165.8) | 7324/8-1 (oil, 2.9) | 408 |
| 6 | 67.049 N | 5.288 E | 0.950 | Irpa (1.3) | 6705/10-1 (gas, 3.6) | 1,336 |
| 7 | 58.878 N | 2.426 E | 0.948 | Johan Sverdrup (1.5) | 16/2-4 (oil/gas, 2.2) | 114 |
| 8 | 59.205 N | 1.826 E | 0.945 | Bøyla (10.3) | 24/12-7 (oil, 2.1) | 118 |
| 9 | 67.035 N | 6.659 E | 0.943 | Aasta Hansteen (8.0) | 6706/12-3 (gas, 4.8) | 1,276 |
| 10 | 61.133 N | 3.204 E | 0.941 | Vega (11.6) | 35/10-1 (oil, 2.1) | 362 |

Most top prospects are near-field step-outs close to earlier discoveries in the Barents Sea,
the Norwegian Sea and the northern North Sea. Scores are relative rankings from a model trained
on well results alone; they are not a substitute for seismic interpretation or prospect
evaluation.

## Data sources

- Wellbores: [Sodir FactMaps](https://factmaps.sodir.no/), layer 201 "Wellbores, all".
- Field outlines: Sodir FactMaps, layer 502 "Field by status".
- Monthly field production: [Sodir FactPages](https://factpages.sodir.no/), `field_production_monthly`.
- Land polygons used to keep grid cells offshore: [Natural Earth](https://www.naturalearthdata.com/) 1:50m land (public domain), clipped and simplified.

Sodir data is published under the Norwegian Licence for Open Government Data (NLOD).

## Development

```bash
python -m pip install -e ".[dev]"
ruff check .
pytest
```

The test suite runs offline on the bundled sample.

## License

MIT. See [LICENSE](LICENSE).
