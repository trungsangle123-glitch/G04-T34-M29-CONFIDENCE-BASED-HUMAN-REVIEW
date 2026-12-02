"""Single-pass YOLO inference with raw candidate preservation."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path

from .dataset import read_manifest
from .schema import COCO_TO_BDD


def _write_json(path: str, value: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def run_inference(config: dict, manifest_path: str, output_root: str) -> str:
    try:
        import torch
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Install the configured Ultralytics and PyTorch runtime before inference") from exc

    rows = read_manifest(manifest_path)
    model_path = config["paths"]["model"]
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Detector weights not found: {model_path}")
    model = YOLO(model_path)
    names = model.names
    name_to_id = {str(name): int(class_id) for class_id, name in names.items()}
    requested_classes = config["detector"]["class_filter"]
    missing = [name for name in requested_classes if name not in name_to_id]
    if missing:
        raise ValueError(f"Configured COCO classes are missing from model: {missing}")
    class_ids = [name_to_id[name] for name in requested_classes]
    device = 0 if torch.cuda.is_available() else "cpu"
    infer_config = config["detector"]
    predictions_path = os.path.join(output_root, "predictions", "predictions.jsonl")
    metadata_path = os.path.join(output_root, "predictions", "run_metadata.json")
    os.makedirs(os.path.dirname(predictions_path), exist_ok=True)
    temp_path = predictions_path + ".tmp"
    batch_size = int(infer_config["batch_size"])
    total_seconds = 0.0
    total_predictions = 0
    total_prelabels = 0
    with open(temp_path, "w", encoding="utf-8") as out:
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            started = time.perf_counter()
            results = model.predict(
                source=[row["image_path"] for row in batch],
                imgsz=int(infer_config["imgsz"]),
                conf=float(infer_config["candidate_confidence"]),
                iou=float(infer_config["nms_iou"]),
                max_det=int(infer_config["max_detections"]),
                classes=class_ids,
                device=device,
                verbose=False,
                save=False,
            )
            elapsed = time.perf_counter() - started
            if len(results) != len(batch):
                raise RuntimeError(f"YOLO returned {len(results)} results for a {len(batch)}-image batch")
            per_image_seconds = elapsed / max(1, len(batch))
            total_seconds += elapsed
            for row, result in zip(batch, results):
                boxes = []
                if result.boxes is not None:
                    xyxy = result.boxes.xyxy.detach().cpu().tolist()
                    cls_ids = result.boxes.cls.detach().cpu().tolist()
                    scores = result.boxes.conf.detach().cpu().tolist()
                    for bbox, class_id, confidence in zip(xyxy, cls_ids, scores):
                        class_id = int(class_id)
                        class_name = str(names[class_id])
                        c = min(1.0 - 1e-12, max(1e-12, float(confidence)))
                        boxes.append({
                            "bbox": [float(value) for value in bbox],
                            "width": max(0.0, float(bbox[2]) - float(bbox[0])),
                            "height": max(0.0, float(bbox[3]) - float(bbox[1])),
                            "class_id": class_id,
                            "class_name": class_name,
                            "mapped_class": COCO_TO_BDD[class_name],
                            "raw_confidence": c,
                            "derived_logit": math.log(c) - math.log1p(-c),
                        })
                total_predictions += len(boxes)
                prelabels = [box for box in boxes
                             if box["raw_confidence"] >= float(infer_config["prelabel_confidence"])]
                total_prelabels += len(prelabels)
                out.write(json.dumps({
                    "sample_id": row["sample_id"],
                    "image_path": row["image_path"],
                    "partition": row["partition"],
                    "condition_bucket": row["condition_bucket"],
                    "weather": row["weather"],
                    "timeofday": row["timeofday"],
                    "image_width": int(result.orig_shape[1]),
                    "image_height": int(result.orig_shape[0]),
                    "inference_seconds": per_image_seconds,
                    "candidate_prediction_count": len(boxes),
                    "prelabel_count": len(prelabels),
                    "predictions": boxes,
                    "prelabels": prelabels,
                }, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(temp_path, predictions_path)
    model_size = os.path.getsize(model_path)
    meta = {
        "model_path": model_path,
        "model_sha256": _sha256(model_path),
        "model_size_bytes": model_size,
        "model_class_names": {str(k): v for k, v in names.items()},
        "class_filter": requested_classes,
        "class_mapping": COCO_TO_BDD,
        "device": str(device),
        "image_count": len(rows),
        "prediction_count": total_predictions,
        "official_prelabel_count": total_prelabels,
        "total_inference_seconds": total_seconds,
        "mean_batch_seconds_per_image": total_seconds / max(1, len(rows)),
        "config": infer_config,
        "candidate_confidence_is_not_prelabel_threshold": True,
        "prelabel_confidence": infer_config["prelabel_confidence"],
        "original_logits_available": False,
    }
    _write_json(metadata_path, meta)
    return predictions_path


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_predictions(path: str) -> dict[str, dict]:
    predictions = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["sample_id"] in predictions:
                raise ValueError(f"Duplicate predictions for {row['sample_id']}")
            predictions[row["sample_id"]] = row
    return predictions
