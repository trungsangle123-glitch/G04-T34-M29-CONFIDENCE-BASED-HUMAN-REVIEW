"""Deterministic one-to-one BDD box matching and primary error assignment."""

from __future__ import annotations

from typing import Iterable


def box_iou(a: dict, b: dict) -> float:
    ax1, ay1, ax2, ay2 = (float(v) for v in a["bbox"])
    bx1, by1, bx2, by2 = (float(v) for v in b["bbox"])
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def match_image(predictions: Iterable[dict], ground_truth: Iterable[dict],
                correct_iou: float = 0.70, localization_iou: float = 0.10) -> dict:
    preds = list(predictions)
    gts = list(ground_truth)
    if not 0 <= localization_iou <= correct_iou <= 1:
        raise ValueError("Require 0 <= localization_iou <= correct_iou <= 1")

    candidates = []
    for pi, pred in enumerate(preds):
        for gi, gt in enumerate(gts):
            if pred["mapped_class"] == gt["class_name"]:
                overlap = box_iou(pred, gt)
                if overlap >= correct_iou:
                    candidates.append((overlap, float(pred.get("raw_confidence", 0.0)), pi, gi))
    candidates.sort(key=lambda item: (-item[0], -item[1], item[2], item[3]))

    pred_match: dict[int, tuple[int, float]] = {}
    gt_match: set[int] = set()
    for overlap, _, pi, gi in candidates:
        if pi not in pred_match and gi not in gt_match:
            pred_match[pi] = (gi, overlap)
            gt_match.add(gi)

    pred_rows = []
    events = []
    for pi, pred in enumerate(preds):
        if pi in pred_match:
            gi, overlap = pred_match[pi]
            pred_rows.append({"prediction_index": pi, "correct": 1, "match_iou": overlap,
                              "error_type": "correct", "gt_index": gi})
        else:
            pred_rows.append({"prediction_index": pi, "correct": 0, "match_iou": 0.0,
                              "error_type": None, "gt_index": None})

    unmatched_gt = set(range(len(gts))) - gt_match
    unmatched_preds = [pi for pi in range(len(preds)) if pi not in pred_match]
    unmatched_preds.sort(key=lambda pi: (-float(preds[pi].get("raw_confidence", 0.0)), pi))
    for pi in unmatched_preds:
        pred = preds[pi]
        overlaps = [(box_iou(pred, gts[gi]), gi) for gi in unmatched_gt]
        best_iou, best_gi = max(overlaps, default=(0.0, -1), key=lambda x: (x[0], -x[1]))
        if best_gi >= 0 and best_iou >= correct_iou and pred["mapped_class"] != gts[best_gi]["class_name"]:
            error = "wrong_class"
            unmatched_gt.remove(best_gi)
        elif best_gi >= 0 and best_iou >= localization_iou and pred["mapped_class"] == gts[best_gi]["class_name"]:
            error = "localization"
            unmatched_gt.remove(best_gi)
        else:
            error = "fp"
            best_gi = -1
        pred_rows[pi].update({"error_type": error, "gt_index": best_gi, "match_iou": best_iou if best_gi >= 0 else 0.0})
        events.append({"error_type": error, "prediction_index": pi,
                       "gt_index": best_gi if best_gi >= 0 else None})

    for gi in sorted(unmatched_gt):
        events.append({"error_type": "fn", "prediction_index": None, "gt_index": gi})

    return {
        "prediction_results": pred_rows,
        "events": events,
        "correct_count": len(pred_match),
        "error_counts": {kind: sum(event["error_type"] == kind for event in events)
                         for kind in ("fp", "fn", "wrong_class", "localization")},
    }
