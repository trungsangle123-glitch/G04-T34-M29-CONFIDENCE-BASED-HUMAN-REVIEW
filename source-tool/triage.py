"""Risk scoring for detector predictions.

This MVP uses low confidence and simple box-geometry checks. Metadata is only
used to prioritize already-flagged images; it does not independently send an
image to review. It cannot detect a missed object when no detector proposes it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import ceil
from typing import Any


RISKY_WEATHER = {"rainy", "snowy", "foggy"}
RISKY_TIMES = {"night"}


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute IoU for two xyxy boxes."""
    left = max(float(a[0]), float(b[0]))
    top = max(float(a[1]), float(b[1]))
    right = min(float(a[2]), float(b[2]))
    bottom = min(float(a[3]), float(b[3]))
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(
        0.0, float(a[3]) - float(a[1])
    )
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(
        0.0, float(b[3]) - float(b[1])
    )
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def score_image(
    *,
    image: str,
    width: int,
    height: int,
    detections: Sequence[Mapping[str, Any]],
    metadata: Mapping[str, Any] | None = None,
    low_confidence: float = 0.25,
    min_scoring_confidence: float = 0.05,
    min_box_side_px: float = 8.0,
    duplicate_iou: float = 0.85,
) -> dict[str, Any]:
    """Score one image and return a JSON-serializable triage record."""
    if not 0 <= low_confidence <= 1:
        raise ValueError("low_confidence must be between 0 and 1")
    if not 0 <= min_scoring_confidence <= 1:
        raise ValueError("min_scoring_confidence must be between 0 and 1")
    if width <= 0 or height <= 0:
        raise ValueError("image width and height must be positive")

    attrs = dict(metadata or {})
    scored: list[dict[str, Any]] = []
    for raw in detections:
        xyxy = [float(v) for v in raw["xyxy"]]
        if len(xyxy) != 4:
            raise ValueError("each detection xyxy must contain four numbers")
        x1, y1, x2, y2 = xyxy
        confidence = min(1.0, max(0.0, float(raw["confidence"])))
        if confidence < min_scoring_confidence:
            continue
        tags: list[str] = []
        geometry_issue = False
        tiny_box = False

        if x1 < 0 or y1 < 0 or x2 > width or y2 > height or x2 <= x1 or y2 <= y1:
            tags.append("INVALID_OR_OUT_OF_FRAME_BOX")
            geometry_issue = True
        if x2 - x1 < min_box_side_px or y2 - y1 < min_box_side_px:
            tags.append("TINY_BOX")
            tiny_box = True
        if confidence < low_confidence:
            tags.append("LOW_CONFIDENCE")

        # Scale low-confidence risk relative to the configured threshold. A
        # tiny box is only a weak hint; an invalid box is a strong anomaly.
        risk = max(0.0, (low_confidence - confidence) / low_confidence) if low_confidence else 0.0
        if tiny_box:
            risk = max(risk, 0.15)
        if geometry_issue:
            risk = 1.0
        scored.append(
            {
                "class_name": str(raw.get("class_name", raw.get("class_id", "unknown"))),
                "class_id": raw.get("class_id"),
                "confidence": round(confidence, 6),
                "xyxy": [round(v, 2) for v in xyxy],
                "risk_score": round(risk, 6),
                "reason_tags": tags,
            }
        )

    # Only flag conflicting classes when both predictions have meaningful
    # confidence; low-confidence candidate noise otherwise creates many false
    # overlap alerts. This remains a review hint, not an automatic correction.
    for i, first in enumerate(scored):
        for second in scored[i + 1 :]:
            if (
                first["confidence"] >= low_confidence
                and second["confidence"] >= low_confidence
                and first["class_name"] != second["class_name"]
                and box_iou(first["xyxy"], second["xyxy"]) >= duplicate_iou
            ):
                for detection in (first, second):
                    if "OVERLAP_DIFFERENT_CLASSES" not in detection["reason_tags"]:
                        detection["reason_tags"].append("OVERLAP_DIFFERENT_CLASSES")
                    detection["risk_score"] = max(detection["risk_score"], 0.75)

    for detection in scored:
        detection["risk_score"] = round(float(detection["risk_score"]), 6)

    # One image becomes one ticket. Averaging the three highest box risks
    # prevents one tiny/noisy candidate from dominating the entire image.
    top_risks = sorted((d["risk_score"] for d in scored), reverse=True)[:3]
    image_risk = sum(top_risks) / len(top_risks) if top_risks else 0.0
    weather = str(attrs.get("weather", "unknown")).strip().lower()
    timeofday = str(attrs.get("timeofday", "unknown")).strip().lower()
    slice_priority = weather in RISKY_WEATHER or timeofday in RISKY_TIMES

    return {
        "image": image,
        "sample_id": image.rsplit("/", 1)[-1].rsplit("\\", 1)[-1],
        "width": width,
        "height": height,
        "metadata": attrs,
        "risk_score": round(float(image_risk), 6),
        "decision": "AUTO_APPROVE",
        "slice_priority": slice_priority,
        "detection_count": len(scored),
        "reason_tags": sorted({tag for d in scored for tag in d["reason_tags"]}),
        "detections": scored,
        "limitations": ["NO_DETECTIONS_FN_NOT_ASSESSED"] if not scored else [],
    }


def sort_queue(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Sort review records by decision, risk, then metadata slice priority."""
    return sorted(
        (dict(record) for record in records),
        key=lambda r: (r["decision"] == "PRIORITY_REVIEW", r["risk_score"], r["slice_priority"]),
        reverse=True,
    )


def apply_review_budget(
    records: Sequence[Mapping[str, Any]], review_rate: float = 0.5
) -> list[dict[str, Any]]:
    """Select the highest-risk images up to a review-rate budget.

    Images with zero risk are not sent to review just to fill the budget. This
    is a workload-control policy, not a guarantee of any target error recall.
    """
    if not 0 <= review_rate <= 1:
        raise ValueError("review_rate must be between 0 and 1")
    ranked = sorted(
        (dict(record) for record in records),
        key=lambda r: (r["risk_score"], r["slice_priority"], r["sample_id"]),
        reverse=True,
    )
    review_limit = ceil(len(ranked) * review_rate)
    selected = 0
    for record in ranked:
        should_review = record["risk_score"] > 0 and selected < review_limit
        record["decision"] = "PRIORITY_REVIEW" if should_review else "AUTO_APPROVE"
        if should_review:
            selected += 1
    return sort_queue(ranked)
