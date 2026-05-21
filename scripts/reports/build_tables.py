from __future__ import annotations

import argparse

import pandas as pd

from scripts.utils.paths import resolve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create article-friendly tables from merged CSV.")
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-csv", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = pd.read_csv(resolve_path(args.input_csv))
    columns = ["variant", "map50_95", "map50", "precision", "recall"]
    table = frame[columns].sort_values("variant")
    output_csv = resolve_path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_csv, index=False)
    print(f"Wrote summary table to {output_csv}")


if __name__ == "__main__":
    main()
