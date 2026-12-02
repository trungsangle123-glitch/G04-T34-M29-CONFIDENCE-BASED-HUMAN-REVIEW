"""Review workload, calibration, ranking, and error-slice metrics."""

from __future__ import annotations

import math
import random
from collections import Counter

from .calibration import calibration_metrics


def event_counts(image_rows: list[dict], events_by_image: dict[str, list[dict]]) -> Counter:
    return Counter(event["error_type"] for row in image_rows for event in events_by_image.get(row["sample_id"], []))


def evaluate_selection(image_rows: list[dict], selected_ids: set[str],
                       events_by_image: dict[str, list[dict]]) -> dict:
    all_ids = {row["sample_id"] for row in image_rows}
    selected_ids = selected_ids & all_ids
    all_events = [event for row in image_rows for event in events_by_image.get(row["sample_id"], [])]
    selected_events = [event for row in image_rows if row["sample_id"] in selected_ids
                       for event in events_by_image.get(row["sample_id"], [])]
    errors_in_review = sum(bool(events_by_image.get(row["sample_id"], [])) for row in image_rows
                           if row["sample_id"] in selected_ids)
    total_error_images = sum(bool(events_by_image.get(row["sample_id"], [])) for row in image_rows)
    review_count = len(selected_ids)
    n = len(image_rows)
    event_total = len(all_events)
    selected_counts = Counter(event["error_type"] for event in selected_events)
    total_counts = Counter(event["error_type"] for event in all_events)
    return {
        "image_count": n,
        "review_count": review_count,
        "auto_approve_count_before_audit": n - review_count,
        "workload_reduction": 1.0 - review_count / n if n else 0.0,
        "error_event_count": event_total,
        "reviewed_error_event_count": len(selected_events),
        "error_recall": len(selected_events) / event_total if event_total else 1.0,
        "image_error_count": total_error_images,
        "reviewed_error_image_count": errors_in_review,
        "image_error_recall": errors_in_review / total_error_images if total_error_images else 1.0,
        "review_precision": errors_in_review / review_count if review_count else 0.0,
        "error_leakage_rate": (event_total - len(selected_events)) / event_total if event_total else 0.0,
        "auto_approve_error_rate": (total_error_images - errors_in_review) / (n - review_count)
        if n > review_count else 0.0,
        "error_counts": dict(total_counts),
        "reviewed_error_counts": dict(selected_counts),
        "error_recall_by_type": {kind: selected_counts[kind] / count if count else 1.0
                                 for kind, count in sorted(total_counts.items())},
    }


def ranking_metrics(scores: list[float], labels: list[int]) -> dict:
    pairs = [(float(score), int(label)) for score, label in zip(scores, labels)]
    positives = sum(label for _, label in pairs)
    negatives = len(pairs) - positives
    if not positives or not negatives:
        return {"auroc": None, "auprc": None, "n": len(pairs), "positive": positives}
    sorted_pairs = sorted(pairs, key=lambda x: x[0])
    rank_sum = 0.0
    i = 0
    while i < len(sorted_pairs):
        j = i + 1
        while j < len(sorted_pairs) and sorted_pairs[j][0] == sorted_pairs[i][0]:
            j += 1
        average_rank = ((i + 1) + j) / 2.0
        rank_sum += average_rank * sum(label for _, label in sorted_pairs[i:j])
        i = j
    auc = (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)
    descending = sorted(pairs, key=lambda x: -x[0])
    seen_pos = seen = 0
    ap = 0.0
    for _, label in descending:
        seen += 1
        seen_pos += label
        if label:
            ap += (seen_pos / seen) / positives
    return {"auroc": auc, "auprc": ap, "n": len(pairs), "positive": positives}


def calibration_summary(rows: list[dict], methods: list[str]) -> dict:
    result = {}
    for method in methods:
        probs = [row[method] for row in rows]
        labels = [row["correct"] for row in rows]
        result[method] = {str(bins): calibration_metrics(probs, labels, bins)
                          for bins in (10, 15)}
    return result


def slice_metrics(image_rows: list[dict], scores: dict[str, float],
                  events_by_image: dict[str, list[dict]], field: str) -> list[dict]:
    groups = {}
    for row in image_rows:
        groups.setdefault(str(row.get(field, "unknown")), []).append(row)
    result = []
    for group, rows in sorted(groups.items()):
        risk_scores = [scores[row["sample_id"]] for row in rows]
        labels = [int(bool(events_by_image.get(row["sample_id"], []))) for row in rows]
        ranking = ranking_metrics(risk_scores, labels)
        result.append({"slice": field, "value": group, "image_count": len(rows),
                       "error_image_count": sum(labels), "auroc": ranking["auroc"],
                       "auprc": ranking["auprc"]})
    return result


def bootstrap_image_ci(image_rows: list[dict], selected_ids: set[str],
                       events_by_image: dict[str, list[dict]], seed: int = 29,
                       replicates: int = 1000) -> dict:
    """Percentile 95% CIs from image-level bootstrap resampling."""
    if not image_rows:
        return {"replicates": 0, "unit": "image", "error_recall_95_ci": [None, None],
                "workload_reduction_95_ci": [None, None], "review_precision_95_ci": [None, None]}
    rng = random.Random(seed)
    error_recall, workload_reduction, review_precision = [], [], []
    n = len(image_rows)
    for _ in range(replicates):
        sample = [rng.choice(image_rows) for _ in range(n)]
        selected_count = sum(row["sample_id"] in selected_ids for row in sample)
        total_events = sum(len(events_by_image.get(row["sample_id"], [])) for row in sample)
        selected_events = sum(len(events_by_image.get(row["sample_id"], []))
                              for row in sample if row["sample_id"] in selected_ids)
        total_error_images = sum(bool(events_by_image.get(row["sample_id"], [])) for row in sample)
        selected_error_images = sum(bool(events_by_image.get(row["sample_id"], []))
                                    for row in sample if row["sample_id"] in selected_ids)
        error_recall.append(selected_events / total_events if total_events else 1.0)
        workload_reduction.append(1.0 - selected_count / n)
        review_precision.append(selected_error_images / selected_count if selected_count else 0.0)
    return {
        "replicates": replicates,
        "unit": "image",
        "error_recall_95_ci": _percentile_ci(error_recall),
        "workload_reduction_95_ci": _percentile_ci(workload_reduction),
        "review_precision_95_ci": _percentile_ci(review_precision),
    }


def _percentile_ci(values: list[float]) -> list[float]:
    ordered = sorted(values)
    if not ordered:
        return [None, None]
    low = ordered[int(0.025 * (len(ordered) - 1))]
    high = ordered[int(0.975 * (len(ordered) - 1))]
    return [low, high]
