from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from scripts.utils.paths import resolve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create JPEG recompression variants.")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--qualities", nargs="+", type=int, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir = resolve_path(args.input_dir)
    output_root = resolve_path(args.output_root)
    files = sorted(path for path in input_dir.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"})

    for quality in args.qualities:
        variant_dir = output_root / f"q{quality}"
        variant_dir.mkdir(parents=True, exist_ok=True)
        for src in files:
            dst = variant_dir / f"{src.stem}.jpg"
            with Image.open(src) as image:
                image.convert("RGB").save(
                    dst,
                    format="JPEG",
                    quality=quality,
                    optimize=True,
                )
        print(f"Built JPEG variant q{quality} in {variant_dir}")


if __name__ == "__main__":
    main()
