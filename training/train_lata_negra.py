from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    default_yaml = Path(__file__).with_name("data.yaml")

    parser = argparse.ArgumentParser(description="Train YOLO model for black can detection.")
    parser.add_argument("--data", default=str(default_yaml), help="Path to data.yaml")
    parser.add_argument("--model", default="yolov8s.pt", help="Base model for transfer learning")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--name", default="lata_negra_v1", help="Run name")
    parser.add_argument("--project", default="runs/detect", help="Training output folder")
    parser.add_argument("--device", default="cpu", help="cpu, 0, 0,1 ...")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = Path(args.data).resolve()

    if not data_path.exists():
        raise SystemExit(f"Dataset yaml not found: {data_path}")

    try:
        from ultralytics import YOLO
    except ModuleNotFoundError as exc:
        raise SystemExit("Missing dependency 'ultralytics'. Install with: pip install ultralytics") from exc

    model = YOLO(args.model)
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        name=args.name,
        project=args.project,
        device=args.device,
    )


if __name__ == "__main__":
    main()
