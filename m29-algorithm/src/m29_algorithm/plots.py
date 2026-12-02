"""Reproducible benchmark visualizations from measured predictions."""
from __future__ import annotations

import os
from collections import Counter

from .calibration import calibration_metrics
from .metrics import evaluate_selection
from .policy import threshold_curve


def create_benchmark_plots(output_root, boxes, test_rows, events, scores,
                           selections, thresholds, curves, result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    folder = os.path.join(output_root, "comparison", "plots")
    os.makedirs(folder, exist_ok=True)
    test_boxes = [box for box in boxes if box["partition"] == "test"]
    fields = {"Raw": "raw_confidence", "Global TS": "calibrated_global",
              "Class-wise TS": "calibrated_classwise", "Condition-wise TS": "calibrated_conditionwise"}

    # 1. Reliability diagram.
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "--", color="black", label="Ideal")
    for label, field in fields.items():
        metric = calibration_metrics([b[field] for b in test_boxes],
                                     [b["correct"] for b in test_boxes], 10)
        bins = [row for row in metric["bins"] if row["count"]]
        ax.plot([r["mean_confidence"] for r in bins], [r["accuracy"] for r in bins],
                marker="o", label=label)
    ax.set(xlabel="Mean confidence", ylabel="Empirical accuracy", title="Reliability diagram (test)")
    ax.legend(); _save(fig, folder, "01_reliability_diagram.png")

    # 2. Confidence distributions.
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, field in fields.items():
        ax.hist([b[field] for b in test_boxes], bins=20, alpha=0.35, label=label)
    ax.set(xlabel="Confidence", ylabel="Number of boxes", title="Raw and calibrated confidence (test)")
    ax.legend(); _save(fig, folder, "02_confidence_histogram.png")

    # 3. NLL vs temperature on calibration data.
    cal_boxes = [box for box in boxes if box["partition"] == "calibration"]
    temperatures = [10 ** (-2 + i * 4 / 80) for i in range(81)]
    losses = []
    for temperature in temperatures:
        probs = [_apply(box["raw_confidence"], temperature) for box in cal_boxes]
        losses.append(_nll(probs, [box["correct"] for box in cal_boxes]))
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.semilogx(temperatures, losses)
    ax.set(xlabel="T (log scale)", ylabel="Binary NLL", title="NLL over temperature (calibration)")
    _save(fig, folder, "03_nll_temperature.png")

    # 4. Error recall vs threshold on validation.
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, score_key in (("exp01_raw_confidence", "raw_risk"),
                            ("exp03_global_temperature", "global_risk"),
                            ("exp04_classwise_temperature", "classwise_risk"),
                            ("exp05_conditionwise_temperature", "conditionwise_risk")):
        if score_key not in thresholds:
            continue
        rows = thresholds[score_key]["curve"]
        ax.plot([row["threshold"] for row in rows],
                [row["error_recall"] for row in rows], label=name)
    ax.axhline(result["protocol"]["target_error_recall"], color="black", linestyle="--", label="90% target")
    ax.set(xlabel="Image risk threshold", ylabel="Error recall", title="Validation threshold sweep")
    ax.legend(); _save(fig, folder, "04_error_recall_threshold.png")

    # 5. Error recall vs workload reduction at common review budgets.
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, method in result["experiments"].items():
        rows = method["test_at_review_budgets"]
        ax.plot([r["workload_reduction"] for r in rows], [r["error_recall"] for r in rows],
                marker="o", label=name)
    ax.set(xlabel="Workload reduction", ylabel="Error recall", title="Error recall at equal review budgets")
    ax.legend(fontsize=8); _save(fig, folder, "05_recall_workload.png")

    # 6. Risk-coverage curves on test (coverage means auto-approved fraction).
    fig, ax = plt.subplots(figsize=(8, 5))
    for method, score_key in (("Raw", "raw_risk"), ("Global TS", "global_risk"),
                              ("Class-wise TS", "classwise_risk"), ("Condition-wise TS", "conditionwise_risk")):
        curve = threshold_curve(test_rows, scores[score_key], events)
        ordered = sorted(curve, key=lambda r: r["auto_approve_count_before_audit"])
        ax.plot([r["workload_reduction"] for r in ordered],
                [r["auto_approve_error_rate"] for r in ordered], label=method)
    ax.set(xlabel="Coverage (auto-approved fraction)", ylabel="Auto-approve error rate",
           title="Risk-coverage curve (test)")
    ax.legend(); _save(fig, folder, "06_risk_coverage.png")

    # 7 and 8. ROC and precision-recall curves for image error ranking.
    test_labels = [int(bool(events[row["sample_id"]])) for row in test_rows]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "--", color="gray")
    for label, score_key in (("Raw", "raw_risk"), ("Global TS", "global_risk"),
                             ("Class-wise TS", "classwise_risk"), ("Condition-wise TS", "conditionwise_risk")):
        fpr, tpr = _roc([scores[score_key][r["sample_id"]] for r in test_rows], test_labels)
        ax.plot(fpr, tpr, label=label)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Image error ROC (test)")
    ax.legend(); _save(fig, folder, "07_roc.png")

    fig, ax = plt.subplots(figsize=(7, 5))
    for label, score_key in (("Raw", "raw_risk"), ("Global TS", "global_risk"),
                             ("Class-wise TS", "classwise_risk"), ("Condition-wise TS", "conditionwise_risk")):
        recall, precision = _pr([scores[score_key][r["sample_id"]] for r in test_rows], test_labels)
        ax.plot(recall, precision, label=label)
    ax.set(xlabel="Recall", ylabel="Precision", title="Image error precision-recall (test)")
    ax.legend(); _save(fig, folder, "08_precision_recall.png")

    # 9. Calibration metric comparison.
    metric_names = ["ECE", "NLL", "Brier"]
    methods = list(fields.items())
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, metric_name in zip(axes, metric_names):
        values = []
        for _, field in methods:
            summary = calibration_metrics([b[field] for b in test_boxes],
                                          [b["correct"] for b in test_boxes], 10)
            values.append(summary[metric_name.lower()])
        ax.bar([name for name, _ in methods], values)
        ax.set(title=metric_name, ylabel=metric_name)
        ax.tick_params(axis="x", rotation=25)
    fig.suptitle("Calibration metrics (test)")
    _save(fig, folder, "09_calibration_metrics.png")

    # 10. Per-error-type recall at the primary review budget.
    error_types = sorted({event["error_type"] for row in test_rows for event in events[row["sample_id"]]})
    exp_names = list(selections)
    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.8 / max(1, len(exp_names))
    x = list(range(len(error_types)))
    for i, name in enumerate(exp_names):
        selected = selections[name]
        vals = []
        for error_type in error_types:
            total = sum(event["error_type"] == error_type for row in test_rows for event in events[row["sample_id"]])
            caught = sum(event["error_type"] == error_type for row in test_rows if row["sample_id"] in selected
                         for event in events[row["sample_id"]])
            vals.append(caught / total if total else 1.0)
        ax.bar([item + i * width for item in x], vals, width=width, label=name)
    ax.set_xticks([item + width * (len(exp_names) - 1) / 2 for item in x], error_types)
    ax.set(ylabel="Error recall", title="Error-type recall at selected policy")
    ax.legend(fontsize=7); _save(fig, folder, "10_error_type_recall.png")

    # 11. Condition slice error recall for selected queues.
    conditions = sorted({row["condition_bucket"] for row in test_rows})
    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.8 / max(1, len(exp_names))
    x = list(range(len(conditions)))
    for i, name in enumerate(exp_names):
        selected = selections[name]
        vals = []
        for condition in conditions:
            subset = [row for row in test_rows if row["condition_bucket"] == condition]
            subset_ids = {row["sample_id"] for row in subset}
            vals.append(evaluate_selection(subset, selected & subset_ids, events)["error_recall"])
        ax.bar([item + i * width for item in x], vals, width=width, label=name)
    ax.set_xticks([item + width * (len(exp_names) - 1) / 2 for item in x], conditions, rotation=20)
    ax.set(ylabel="Error recall", title="Error recall by environment slice")
    ax.legend(fontsize=7); _save(fig, folder, "11_condition_slices.png")

    # 12. Review queue, auto-approve, and audit counts.
    labels = list(selections)
    priority_counts = [len(selections[name]) for name in labels]
    audit_counts = [result["experiments"][name]["qa_audit"]["sample_count"] for name in labels]
    auto_counts = [len(test_rows) - priority_counts[i] - audit_counts[i] for i in range(len(labels))]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(labels, priority_counts, label="Priority review")
    ax.bar(labels, auto_counts, bottom=priority_counts, label="Auto-approve")
    ax.bar(labels, audit_counts, bottom=[a + b for a, b in zip(priority_counts, auto_counts)], label="QA audit")
    ax.set(ylabel="Images", title="Review and auto-approve queue sizes")
    ax.tick_params(axis="x", rotation=25); ax.legend()
    _save(fig, folder, "12_queue_counts.png")

    # 13. Inspect high-confidence errors.
    wrong = [box for box in test_boxes if box["correct"] == 0]
    wrong.sort(key=lambda box: (-box["raw_confidence"], box["sample_id"]))
    _plot_confident_errors(wrong[:20], test_rows, folder, plt, Rectangle)

    # 14. Pairwise review-queue overlap.
    exp_names = list(selections)
    matrix = []
    for left in exp_names:
        row = []
        for right in exp_names:
            union = selections[left] | selections[right]
            row.append(len(selections[left] & selections[right]) / max(1, len(union)))
        matrix.append(row)
    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(len(exp_names)), exp_names, rotation=35, ha="right")
    ax.set_yticks(range(len(exp_names)), exp_names)
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=ax, label="Jaccard overlap")
    ax.set_title("Review queue overlap")
    _save(fig, folder, "14_review_queue_overlap.png")


def _apply(probability, temperature):
    import math
    p = min(1 - 1e-12, max(1e-12, probability))
    z = math.log(p) - math.log1p(-p)
    x = z / temperature
    return 1 / (1 + math.exp(-x)) if x >= 0 else math.exp(x) / (1 + math.exp(x))


def _nll(probabilities, labels):
    import math
    eps = 1e-12
    return sum(-(y * math.log(max(eps, p)) + (1 - y) * math.log(max(eps, 1 - p)))
               for p, y in zip(probabilities, labels)) / max(1, len(labels))


def _roc(scores, labels):
    positives, negatives = sum(labels), len(labels) - sum(labels)
    if not positives or not negatives:
        return [0, 1], [0, 1]
    ordered = sorted(zip(scores, labels), reverse=True)
    tp = fp = 0
    fpr, tpr = [0.0], [0.0]
    last = None
    for score, label in ordered:
        if last is not None and score != last:
            fpr.append(fp / negatives); tpr.append(tp / positives)
        if label: tp += 1
        else: fp += 1
        last = score
    fpr.append(fp / negatives); tpr.append(tp / positives)
    return fpr, tpr


def _pr(scores, labels):
    positives = sum(labels)
    if not positives:
        return [0, 1], [1, 0]
    ordered = sorted(zip(scores, labels), reverse=True)
    tp = fp = 0
    precision, recall = [1.0], [0.0]
    last = None
    for score, label in ordered:
        if last is not None and score != last:
            precision.append(tp / max(1, tp + fp)); recall.append(tp / positives)
        if label: tp += 1
        else: fp += 1
        last = score
    precision.append(tp / max(1, tp + fp)); recall.append(tp / positives)
    return recall, precision


def _plot_confident_errors(boxes, test_rows, folder, plt, Rectangle):
    try:
        import matplotlib.image as mpimg
    except ImportError:
        return
    image_lookup = {row["sample_id"]: row for row in test_rows}
    summary = []
    for index, box in enumerate(boxes, 1):
        row = image_lookup[box["sample_id"]]
        try:
            image = mpimg.imread(row["image_path"])
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.imshow(image)
            x1, y1, x2, y2 = box["bbox"]
            ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color="red", linewidth=2))
            ax.set_title(f"Confident error: {box['sample_id']} | {box['class_name']} | c={box['raw_confidence']:.3f}")
            ax.axis("off")
            _save(fig, os.path.join(folder, "confident_errors"), f"{index:02d}_{box['sample_id']}.png")
            summary.append({"sample_id": box["sample_id"], "class_name": box["class_name"],
                            "raw_confidence": box["raw_confidence"], "error_type": box["error_type"]})
        except (OSError, ValueError):
            continue
    import json
    path = os.path.join(folder, "confident_errors", "index.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)


def _save(fig, folder, filename):
    import matplotlib.pyplot as plt
    try:
        fig.tight_layout()
        fig.savefig(os.path.join(folder, filename), dpi=150, bbox_inches="tight")
    finally:
        plt.close("all")
