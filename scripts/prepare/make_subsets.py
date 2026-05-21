from __future__ import annotations

import argparse
from pathlib import Path

from scripts.utils.paths import resolve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create deterministic subset lists.")
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--sizes", nargs="+", type=int, required=True)
    parser.add_argument(
        "--extensions",
        nargs="+",
        default=[".jpg", ".jpeg", ".png"],
        help="Allowed image file extensions.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    images_dir = resolve_path(args.images_dir)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    allowed = {ext.lower() for ext in args.extensions}
    image_files = sorted(
        path.name for path in images_dir.iterdir() if path.suffix.lower() in allowed
    )

    for size in args.sizes:
        subset = image_files[:size]
        subset_path = output_dir / f"val{size}.txt"
        subset_path.write_text("\n".join(subset) + ("\n" if subset else ""), encoding="utf-8")
        print(f"Wrote {len(subset)} entries to {subset_path}")


if __name__ == "__main__":
    main()
