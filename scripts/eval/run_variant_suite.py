from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import yaml

from scripts.utils.paths import PROJECT_ROOT, resolve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a list of variants sequentially.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--variants", nargs="+", required=True)
    parser.add_argument("--sleep", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = resolve_path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    results_root = resolve_path(config["results_root"])
    progress_path = results_root / "progress.json"
    progress_path.parent.mkdir(parents=True, exist_ok=True)

    completed = set()
    if args.resume and progress_path.exists():
        payload = json.loads(progress_path.read_text(encoding="utf-8"))
        completed = set(payload.get("completed", []))

    for variant in args.variants:
        if variant in completed:
            print(f"Skipping completed variant: {variant}")
            continue
        cmd = [
            "python",
            str(PROJECT_ROOT / "scripts/eval/run_yolo_eval.py"),
            "--dataset-root",
            config["dataset_root"],
            "--variant",
            variant,
            "--output-root",
            config["results_root"],
            "--model",
            config.get("model", "yolov8n.pt"),
            "--imgsz",
            str(config.get("imgsz", 640)),
            "--batch",
            str(config.get("batch", 1)),
            "--workers",
            str(config.get("workers", 0)),
            "--device",
            config.get("device", "mps"),
        ]
        subprocess.run(cmd, check=True)
        completed.add(variant)
        progress_path.write_text(
            json.dumps({"completed": sorted(completed)}, indent=2),
            encoding="utf-8",
        )
        if args.sleep > 0:
            time.sleep(args.sleep)


if __name__ == "__main__":
    main()
