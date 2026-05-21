from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

from scripts.utils.paths import resolve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build YOLO dataset tree for one variant.")
    parser.add_argument("--subset-file", required=True)
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--labels-dir", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--variant-name", required=True)
    parser.add_argument(
        "--link-mode",
        choices=["symlink", "hardlink", "copy"],
        default="symlink",
    )
    return parser.parse_args()


def materialize(src: Path, dst: Path, link_mode: str) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if link_mode == "symlink":
        os.symlink(src, dst)
    elif link_mode == "hardlink":
        os.link(src, dst)
    else:
        shutil.copy2(src, dst)


def main() -> None:
    args = parse_args()
    subset_file = resolve_path(args.subset_file)
    images_dir = resolve_path(args.images_dir)
    labels_dir = resolve_path(args.labels_dir)
    output_root = resolve_path(args.output_root)

    image_out = output_root / "images" / args.variant_name
    label_out = output_root / "labels" / args.variant_name
    image_out.mkdir(parents=True, exist_ok=True)
    label_out.mkdir(parents=True, exist_ok=True)

    names = [
        line.strip() for line in subset_file.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    for file_name in names:
        image_src = images_dir / file_name
        if not image_src.exists():
            raise FileNotFoundError(f"Missing image: {image_src}")
        materialize(image_src, image_out / file_name, args.link_mode)

        label_name = f"{Path(file_name).stem}.txt"
        label_src = labels_dir / label_name
        if not label_src.exists():
            raise FileNotFoundError(f"Missing label: {label_src}")
        materialize(label_src, label_out / label_name, args.link_mode)

    print(f"Built dataset variant '{args.variant_name}' with {len(names)} images")


if __name__ == "__main__":
    main()
