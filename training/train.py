#!/usr/bin/env python3
"""Train the FORTNITEBALLS YOLO baseline with a recorded configuration."""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
import ultralytics
import yaml
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("training/config.yaml"))
    parser.add_argument(
        "--device",
        help="Override config device: auto, cpu, mps, or a CUDA index such as 0.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run one epoch on 5%% of train data without publishing model weights.",
    )
    parser.add_argument(
        "--publish-shared",
        action="store_true",
        help="Also replace the shared models/helmet_detector_{best,last}.pt files after a full run.",
    )
    return parser.parse_args()


def select_device(requested: str | int | None) -> str | int:
    # YAML reads `device: 0` as the integer 0, so a falsy value is not "unset".
    normalized = "auto" if requested is None else str(requested).strip().lower()
    if normalized not in {"", "auto"}:
        if normalized == "mps" and not torch.backends.mps.is_available():
            raise SystemExit("MPS was requested but is unavailable in this process")
        if normalized in {"cuda", "gpu"} or normalized.replace(",", "").isdigit():
            if not torch.cuda.is_available():
                raise SystemExit("CUDA was requested but is unavailable in this process")
        if normalized in {"cuda", "gpu"}:
            return 0
        return int(normalized) if normalized.isdigit() else normalized
    if torch.cuda.is_available():
        return 0
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> int:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model_source = config.pop("model")
    requested_device = args.device or config.pop("device", "auto")
    config["device"] = select_device(requested_device)
    config["data"] = str(Path(config["data"]).resolve())
    config["project"] = str(Path(config["project"]).resolve())

    if args.smoke:
        config.update(
            {
                "epochs": 1,
                "patience": 0,
                "fraction": 0.05,
                "name": "yolov8n_smoke",
                "save_period": -1,
                "plots": False,
                "exist_ok": True,
            }
        )

    model = YOLO(model_source)
    results = model.train(**config)
    save_dir = Path(results.save_dir)
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "mode": "smoke" if args.smoke else "baseline",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "ultralytics": ultralytics.__version__,
        "torch": torch.__version__,
        "mps_available": torch.backends.mps.is_available(),
        "cuda_available": torch.cuda.is_available(),
        "requested_device": str(requested_device),
        "resolved_device": str(config["device"]),
        "model_source": model_source,
        "config": config,
    }
    (save_dir / "environment.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    if not args.smoke:
        models_dir = Path("models")
        models_dir.mkdir(parents=True, exist_ok=True)
        for kind in ("best", "last"):
            weights = save_dir / "weights" / f"{kind}.pt"
            shutil.copy2(weights, models_dir / f"helmet_detector_{save_dir.name}_{kind}.pt")
            if args.publish_shared:
                shutil.copy2(weights, models_dir / f"helmet_detector_{kind}.pt")

    print(f"training_output={save_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
