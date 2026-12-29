"""Command-line interface for wellscout."""

from __future__ import annotations

import argparse
import logging
import sys

import pandas as pd

from . import __version__
from .config import load_config
from .pipeline import make_map, resolve_data_dir, score, train
from .sources import download_all


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("-c", "--config", help="path to wellscout.toml (default: ./wellscout.toml)")
    p.add_argument("--sample", action="store_true", help="use the bundled sample data")
    p.add_argument(
        "--data-dir", help="directory with wellbores.json, fields.json and production CSV"
    )
    p.add_argument("-o", "--output", help="output directory (default: outputs)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wellscout",
        description="Rank undrilled locations for the next oil and gas exploration well.",
    )
    parser.add_argument("--version", action="version", version=f"wellscout {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser(
        "fetch", help="download public Sodir wellbore, field and production data"
    )
    fetch.add_argument("-c", "--config")
    fetch.add_argument("--data-dir", help="destination directory (default: data/raw)")

    for name, help_text in (
        ("train", "build features, run spatial cross-validation and fit the model"),
        ("score", "score the undrilled grid and rank top prospects"),
        ("map", "render the interactive prospectivity map"),
        ("run", "train, score and map in one go"),
    ):
        _add_common(sub.add_parser(name, help=help_text))
    return parser


def _print_metrics(metrics: dict) -> None:
    print(f"Labelled exploration wells : {metrics['n_wells']}")
    print(
        f"Discoveries                : {metrics['n_discoveries']} ({metrics['discovery_rate']:.1%})"
    )
    print(
        f"Spatial CV ROC AUC         : {metrics['roc_auc']:.3f} "
        f"({metrics['n_splits']} folds, {metrics['block_km']:.0f} km blocks)"
    )
    print(f"Spatial CV avg precision   : {metrics['average_precision']:.3f}")
    print(f"Spatial CV Brier score     : {metrics['brier_score']:.3f}")
    print(f"Top-decile lift            : {metrics['top_decile_lift']:.2f}")
    print(f"Random CV ROC AUC          : {metrics['random_cv_roc_auc']:.3f}")
    print(f"Baseline AUC local success : {metrics['baseline_auc_local_success_rate']:.3f}")
    print(f"Baseline AUC nearest disc. : {metrics['baseline_auc_nearest_discovery']:.3f}")


def _print_top(top: pd.DataFrame, n: int = 10) -> None:
    cols = ["rank", "lat", "lon", "probability", "nearest_field", "dist_nearest_field_km"]
    view = top[cols].head(n).copy()
    view["nearest_field"] = view["nearest_field"].str.title()
    print(view.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = load_config(args.config)

    if args.command == "fetch":
        dest = config.resolve(args.data_dir or config.data.raw_dir)
        paths = download_all(dest)
        for key, path in paths.items():
            print(f"{key}: {path}")
        return 0

    data_dir = resolve_data_dir(config, args.sample, args.data_dir)
    out_dir = config.resolve(args.output or config.output.dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.command in ("train", "run"):
        _print_metrics(train(config, data_dir, out_dir))
    if args.command in ("score", "run"):
        top = score(config, data_dir, out_dir)
        print(f"\nTop prospects ({len(top)}):")
        _print_top(top)
    if args.command in ("map", "run"):
        path = make_map(config, data_dir, out_dir)
        print(f"\nMap: {path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
