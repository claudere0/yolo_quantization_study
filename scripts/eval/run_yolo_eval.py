from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from ultralytics import YOLO

from scripts.utils.paths import PROJECT_ROOT, resolve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLO validation for one dataset variant.")
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="mps")
    parser.add_argument(
        "--names-file",
        default="data/interim/labels_yolo/coco80.names.txt",
    )
    return parser.parse_args()


def build_dataset_yaml(dataset_root: Path, variant: str, names: list[str]) -> str:
    lines = [
        f"path: {dataset_root}",
        f"val: images/{variant}",
        "names:",
    ]
    lines.extend(f"  {idx}: {name}" for idx, name in enumerate(names))
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    dataset_root = resolve_path(args.dataset_root)
    output_root = resolve_path(args.output_root)
    names_file = resolve_path(args.names_file)
    names = [line.strip() for line in names_file.read_text(encoding="utf-8").splitlines() if line.strip()]

    yaml_content = build_dataset_yaml(dataset_root, args.variant, names)
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as handle:
        handle.write(yaml_content)
        dataset_yaml = handle.name

    output_root.mkdir(parents=True, exist_ok=True)
    run_name = args.variant

    model = YOLO(args.model)
    metrics = model.val(
        data=dataset_yaml,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        project=str(output_root / "yolo"),
        name=run_name,
        exist_ok=True,
        verbose=False,
    )

    summary = {
        "variant": args.variant,
        "model": args.model,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "workers": args.workers,
        "device": args.device,
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
        "project_root": str(PROJECT_ROOT),
    }

    metrics_dir = output_root / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    summary_path = metrics_dir / f"{args.variant}.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote YOLO summary to {summary_path}")


if __name__ == "__main__":
    main()
