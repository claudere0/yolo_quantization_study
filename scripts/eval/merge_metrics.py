from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from scripts.utils.paths import resolve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge per-variant JSON metrics into one CSV.")
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--output-csv", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics_dir = resolve_path(args.results_root) / "metrics"
    output_csv = resolve_path(args.output_csv)
    rows = []
    for path in sorted(metrics_dir.glob("*.json")):
        rows.append(json.loads(path.read_text(encoding="utf-8")))
    frame = pd.DataFrame(rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_csv, index=False)
    print(f"Wrote merged metrics to {output_csv}")


if __name__ == "__main__":
    main()
