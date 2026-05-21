from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import pandas as pd

from scripts.utils.paths import resolve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot size-performance trade-offs.")
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--x-column", default="variant_file_size")
    parser.add_argument("--y-column", default="map50")
    parser.add_argument("--label-column", default="variant")
    parser.add_argument("--output-png", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = pd.read_csv(resolve_path(args.input_csv))
    output_png = resolve_path(args.output_png)
    output_png.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.scatter(frame[args.x_column], frame[args.y_column])
    for _, row in frame.iterrows():
        plt.annotate(str(row[args.label_column]), (row[args.x_column], row[args.y_column]))
    plt.xlabel(args.x_column)
    plt.ylabel(args.y_column)
    plt.tight_layout()
    plt.savefig(output_png, dpi=200)
    print(f"Wrote plot to {output_png}")


if __name__ == "__main__":
    main()
