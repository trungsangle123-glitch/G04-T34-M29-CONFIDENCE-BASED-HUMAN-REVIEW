"""Reference manifests and prediction overlays without copying source images."""
from __future__ import annotations

import json
import os


def write_image_artifacts(experiment_dir: str, priority: list[dict], auto: list[dict],
                          audit: list[dict]) -> None:
    root = os.path.abspath(experiment_dir)
    visual_dir = os.path.join(root, "visualized_predictions")
    priority_dir = os.path.join(root, "priority_review_images")
    auto_dir = os.path.join(root, "auto_approve_images")
    audit_dir = os.path.join(root, "qa_audit_images")
    for path in (visual_dir, priority_dir, auto_dir, audit_dir):
        os.makedirs(path, exist_ok=True)

    priority_manifest = []
    audit_manifest = []
    auto_manifest = []
    for record in priority:
        overlay = _render(record, visual_dir)
        priority_manifest.append(_reference(record, overlay))
    for record in audit:
        overlay = _render(record, visual_dir)
        audit_manifest.append(_reference(record, overlay))
    for record in auto:
        auto_manifest.append(_reference(record, None))
    _write(os.path.join(priority_dir, "manifest.json"), priority_manifest)
    _write(os.path.join(auto_dir, "manifest.json"), auto_manifest)
    _write(os.path.join(audit_dir, "manifest.json"), audit_manifest)


def _render(record: dict, output_dir: str) -> str | None:
    try:
        from PIL import Image, ImageDraw, ImageFont
        image = Image.open(record["image_path"]).convert("RGB")
    except (ImportError, OSError, KeyError):
        return None
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    for prediction in record.get("predictions", []):
        x1, y1, x2, y2 = [float(value) for value in prediction["bbox"]]
        color = (225, 35, 35) if prediction.get("priority_review") else (35, 185, 85)
        draw.rectangle((x1, y1, x2, y2), outline=color, width=3)
        calibrated = prediction.get("calibrated_confidence")
        label = f"{prediction['class_name']} raw={prediction['raw_confidence']:.2f}"
        if calibrated is not None:
            label += f" cal={calibrated:.2f}"
        text_y = max(0, y1 - 12)
        draw.text((x1, text_y), label, fill=color, font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    headline = (f"{record['review_status']} risk={record['risk_score']:.3f} "
                f"tags={','.join(record.get('reason_tags', []))}")
    draw.rectangle((0, 0, image.width, 18), fill=(20, 20, 20))
    draw.text((4, 3), headline[:140], fill=(255, 255, 255), font=font)
    filename = _safe_filename(record["image_id"]) + ".jpg"
    output = os.path.join(output_dir, filename)
    image.save(output, quality=92, optimize=True)
    return output


def _reference(record: dict, overlay: str | None) -> dict:
    return {
        "image_id": record["image_id"],
        "image_path": record["image_path"],
        "visualization_path": overlay,
        "review_status": record["review_status"],
        "risk_score": record["risk_score"],
        "reason_tags": record.get("reason_tags", []),
    }


def _safe_filename(value: str) -> str:
    return "".join(character if character.isalnum() or character in "-_." else "_" for character in value)


def _write(path: str, value) -> None:
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
