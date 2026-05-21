from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from scripts.utils.paths import resolve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute image-level metrics for one variant.")
    parser.add_argument("--original-dir", required=True)
    parser.add_argument("--variant-dir", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--output-json", required=False)
    return parser.parse_args()


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def main() -> None:
    args = parse_args()
    original_dir = resolve_path(args.original_dir)
    variant_dir = resolve_path(args.variant_dir)
    output_csv = resolve_path(args.output_csv)
    output_json = resolve_path(args.output_json) if args.output_json else None

    original_by_stem = {
        path.stem: path
        for path in original_dir.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    }
    variant_by_stem = {
        path.stem: path
        for path in variant_dir.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    }

    rows = []
    for stem, orig_path in sorted(original_by_stem.items()):
        variant_path = variant_by_stem.get(stem)
        if variant_path is None:
            continue
        original = load_rgb(orig_path)
        variant = load_rgb(variant_path)
        psnr = peak_signal_noise_ratio(original, variant, data_range=255)
        ssim = structural_similarity(original, variant, channel_axis=2, data_range=255)
        orig_size = orig_path.stat().st_size
        var_size = variant_path.stat().st_size
        rows.append(
            {
                "image_id": stem,
                "original_file_size": orig_size,
                "variant_file_size": var_size,
                "compression_ratio": orig_size / var_size if var_size else None,
                "psnr": psnr,
                "ssim": ssim,
            }
        )

    frame = pd.DataFrame(rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_csv, index=False)
    print(f"Wrote image metrics to {output_csv}")

    if output_json:
        summary = {
            "count": int(len(frame)),
            "mean_original_file_size": float(frame["original_file_size"].mean()),
            "mean_variant_file_size": float(frame["variant_file_size"].mean()),
            "mean_compression_ratio": float(frame["compression_ratio"].mean()),
            "mean_psnr": float(frame["psnr"].mean()),
            "mean_ssim": float(frame["ssim"].mean()),
        }
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Wrote summary metrics to {output_json}")


if __name__ == "__main__":
    main()
