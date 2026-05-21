from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.utils.paths import resolve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create bit-depth reduction variants.")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--bits", nargs="+", type=int, required=True)
    return parser.parse_args()


def quantize_to_bits(rgb: np.ndarray, bits: int) -> np.ndarray:
    if bits < 1 or bits > 8:
        raise ValueError("bits must be in the range [1, 8]")
    if bits == 8:
        return rgb
    levels = (1 << bits) - 1
    scaled = np.rint(rgb.astype(np.float32) * levels / 255.0)
    restored = np.rint(scaled * 255.0 / levels)
    return restored.clip(0, 255).astype(np.uint8)


def main() -> None:
    args = parse_args()
    input_dir = resolve_path(args.input_dir)
    output_root = resolve_path(args.output_root)
    files = sorted(path for path in input_dir.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"})

    for bits in args.bits:
        variant_dir = output_root / f"b{bits}"
        variant_dir.mkdir(parents=True, exist_ok=True)
        for src in files:
            dst = variant_dir / f"{src.stem}.png"
            with Image.open(src) as image:
                rgb = np.array(image.convert("RGB"))
                reduced = quantize_to_bits(rgb, bits)
                Image.fromarray(reduced, mode="RGB").save(dst, format="PNG")
        print(f"Built BPC variant b{bits} in {variant_dir}")


if __name__ == "__main__":
    main()
