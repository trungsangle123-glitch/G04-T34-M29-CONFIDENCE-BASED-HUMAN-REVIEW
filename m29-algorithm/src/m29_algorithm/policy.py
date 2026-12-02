"""Threshold selection, Top-K queues, and fixed-seed QA audits."""

from __future__ import annotations

import random

from .metrics import evaluate_selection


def ranked_ids(image_rows: list[dict], scores: dict[str, float]) -> list[str]:
    # Shared stable tie handling makes monotonic Global TS vs raw comparisons exact.
    return sorted((row["sample_id"] for row in image_rows), key=lambda image_id: (-scores[image_id], image_id))


def top_k_ids(image_rows: list[dict], scores: dict[str, float], fraction: float) -> set[str]:
    if not 0 <= fraction <= 1:
        raise ValueError("review fraction must be within [0, 1]")
    count = round(len(image_rows) * fraction)
    required = {row["sample_id"] for row in image_rows if row.get("prediction_count", 0) == 0}
    ranked = [image_id for image_id in ranked_ids(image_rows, scores) if image_id not in required]
    return required | set(ranked[:max(0, count - len(required))])


def threshold_curve(image_rows: list[dict], scores: dict[str, float],
                    events_by_image: dict[str, list[dict]]) -> list[dict]:
    values = sorted(set(float(scores[row["sample_id"]]) for row in image_rows))
    candidates = [0.0] + values + [1.0 + 1e-12]
    result = []
    for threshold in sorted(set(candidates)):
        selected = {row["sample_id"] for row in image_rows
                    if scores[row["sample_id"]] >= threshold}
        selected |= {row["sample_id"] for row in image_rows if row.get("prediction_count", 0) == 0}
        metrics = evaluate_selection(image_rows, selected, events_by_image)
        result.append({"threshold": threshold, **metrics})
    return result


def choose_threshold(image_rows: list[dict], scores: dict[str, float],
                     events_by_image: dict[str, list[dict]], target_error_recall: float) -> dict:
    curve = threshold_curve(image_rows, scores, events_by_image)
    feasible = [row for row in curve if row["error_recall"] >= target_error_recall]
    if feasible:
        chosen = min(feasible, key=lambda row: (row["review_count"], -row["error_recall"], row["threshold"]))
        feasible_flag = True
    else:
        chosen = max(curve, key=lambda row: (row["error_recall"], -row["review_count"], -row["threshold"]))
        feasible_flag = False
    return {"threshold": chosen["threshold"], "feasible_on_validation": feasible_flag,
            "target_error_recall": target_error_recall, "validation_metrics": chosen,
            "curve": curve}


def audit_ids(image_rows: list[dict], review_ids: set[str], fraction: float, seed: int) -> set[str]:
    auto_ids = sorted(row["sample_id"] for row in image_rows if row["sample_id"] not in review_ids)
    count = round(len(auto_ids) * fraction)
    return set(random.Random(seed).sample(auto_ids, count)) if count else set()


def random_sample_ids(image_rows: list[dict], fraction: float, seed: int) -> set[str]:
    count = round(len(image_rows) * fraction)
    required = {row["sample_id"] for row in image_rows if row.get("prediction_count", 0) == 0}
    candidates = sorted(row["sample_id"] for row in image_rows if row["sample_id"] not in required)
    return required | set(random.Random(seed).sample(candidates, min(len(candidates), max(0, count - len(required)))))
