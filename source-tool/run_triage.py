"""Run M29 triage locally on an image directory using an Ultralytics model."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

from triage import apply_review_budget, score_image


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def read_bdd_metadata(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    with path.open("r", encoding="utf-8") as file:
        raw = json.load(file)
    if not isinstance(raw, list):
        raise ValueError("BDD metadata JSON should be a list of image records")
    result: dict[str, dict[str, Any]] = {}
    for record in raw:
        name = record.get("name")
        if not name:
            continue
        result[Path(name).name.casefold()] = dict(record.get("attributes") or {})
    return result


def get_image_paths(source: Path, limit: int | None) -> list[Path]:
    if source.is_file():
        paths = [source]
    elif source.is_dir():
        paths = sorted(p for p in source.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
    else:
        raise FileNotFoundError(f"Images path does not exist: {source}")
    if limit is not None:
        paths = paths[:limit]
    if not paths:
        raise ValueError(f"No supported images found at: {source}")
    return paths


def run(args: argparse.Namespace) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    if args.predictions_json:
        with args.predictions_json.open("r", encoding="utf-8") as file:
            saved_records = json.load(file)
        if not isinstance(saved_records, list):
            raise ValueError("Predictions JSON must contain a list of image records")
        for saved in saved_records:
            records.append(
                score_image(
                    image=saved["image"],
                    width=int(saved["width"]),
                    height=int(saved["height"]),
                    detections=saved.get("detections", []),
                    metadata=saved.get("metadata"),
                    low_confidence=args.low_confidence,
                    min_scoring_confidence=args.min_scoring_confidence,
                    min_box_side_px=args.min_box_side_px,
                    duplicate_iou=args.duplicate_iou,
                )
            )
        return apply_review_budget(records, args.review_rate)

    if args.model is None:
        raise ValueError("--model is required when running inference on --images")
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "Ultralytics is required for image inference. Install it with: "
            "python -m pip install -r source-tool/requirements-inference.txt"
        ) from exc

    paths = get_image_paths(args.images, args.limit)
    metadata = read_bdd_metadata(args.metadata)
    model = YOLO(str(args.model))
    results = model.predict(
        source=[str(path) for path in paths],
        stream=True,
        conf=args.infer_conf,
        imgsz=args.imgsz,
        device=args.device,
        verbose=False,
    )
    for result in results:
        image_path = Path(str(result.path))
        height, width = (int(v) for v in result.orig_shape)
        detections: list[dict[str, Any]] = []
        boxes = result.boxes
        if boxes is not None:
            names = result.names
            for box in boxes:
                class_id = int(box.cls.item())
                class_name = names.get(class_id, str(class_id)) if isinstance(names, dict) else names[class_id]
                detections.append(
                    {
                        "class_id": class_id,
                        "class_name": str(class_name),
                        "confidence": float(box.conf.item()),
                        "xyxy": [float(v) for v in box.xyxy[0].tolist()],
                    }
                )
        record = score_image(
            image=str(image_path),
            width=width,
            height=height,
            detections=detections,
            metadata=metadata.get(image_path.name.casefold()),
            low_confidence=args.low_confidence,
            min_scoring_confidence=args.min_scoring_confidence,
            min_box_side_px=args.min_box_side_px,
            duplicate_iou=args.duplicate_iou,
        )
        records.append(record)
        if len(records) % 100 == 0:
            print(f"Processed {len(records)}/{len(paths)} images", file=sys.stderr)

    return apply_review_budget(records, args.review_rate)


def write_results(records: list[dict[str, Any]], output: Path, csv_output: Path | None) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as file:
        json.dump(records, file, ensure_ascii=False, indent=2)

    if csv_output:
        csv_output.parent.mkdir(parents=True, exist_ok=True)
        with csv_output.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=["sample_id", "image", "decision", "risk_score", "slice_priority", "detection_count", "reason_tags"],
            )
            writer.writeheader()
            for record in records:
                writer.writerow(
                    {
                        **{key: record[key] for key in writer.fieldnames[:-1]},
                        "reason_tags": ";".join(record["reason_tags"]),
                    }
                )

    reviewed = sum(r["decision"] == "PRIORITY_REVIEW" for r in records)
    print(
        f"Done: {len(records)} images | review={reviewed} | "
        f"auto_approve={len(records) - reviewed} | output={output}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run M29 risk triage on a local image batch.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--images", type=Path, help="Image file or directory (searched recursively)")
    source.add_argument("--predictions-json", type=Path, help="Re-score predictions from a previous triage JSON without rerunning YOLO")
    parser.add_argument("--model", type=Path, default=None, help="Ultralytics model weights, e.g. yolo26s.pt")
    parser.add_argument("--output", type=Path, default=Path("source-tool/results/triage.json"))
    parser.add_argument("--csv-output", type=Path, default=None)
    parser.add_argument("--metadata", type=Path, default=None, help="BDD100K image labels JSON for weather/scene/timeofday")
    parser.add_argument("--limit", type=int, default=None, help="Process at most N images")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None, help="Ultralytics device, e.g. cpu, 0")
    parser.add_argument("--infer-conf", type=float, default=0.05, help="Minimum confidence returned by YOLO")
    parser.add_argument("--low-confidence", type=float, default=0.25, help="Flag predictions below this confidence")
    parser.add_argument("--min-scoring-confidence", type=float, default=0.05, help="Ignore lower-confidence candidate noise during scoring")
    parser.add_argument("--review-rate", type=float, default=0.5, help="Maximum share of images to send to review (default: 50%%)")
    parser.add_argument("--min-box-side-px", type=float, default=8.0)
    parser.add_argument("--duplicate-iou", type=float, default=0.85)
    return parser


if __name__ == "__main__":
    cli = build_parser().parse_args()
    try:
        scored = run(cli)
        write_results(scored, cli.output, cli.csv_output)
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        raise SystemExit(f"Error: {error}") from error
