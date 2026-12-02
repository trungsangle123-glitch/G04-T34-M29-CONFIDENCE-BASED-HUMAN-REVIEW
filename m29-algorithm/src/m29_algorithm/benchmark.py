"""Leakage-safe calibration, policy selection, and test evaluation."""
from __future__ import annotations

import csv
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

from .calibration import apply_temperature, calibration_metrics, fit_group_temperatures, fit_temperature
from .dataset import load_ground_truth, read_manifest
from .inference import read_predictions
from .matching import match_image
from .metrics import bootstrap_image_ci, evaluate_selection, ranking_metrics
from .policy import audit_ids, choose_threshold, random_sample_ids, threshold_curve, top_k_ids
from .schema import PARTIAL_MAPPINGS, UNSUPPORTED_BDD_OBJECT_CLASSES

EXPERIMENTS = {
    "exp01_raw_confidence": ("raw_risk", "threshold"),
    "exp02_temperature_topk": ("global_risk", "topk"),
    "exp03_global_temperature": ("global_risk", "threshold"),
    "exp04_classwise_temperature": ("classwise_risk", "threshold"),
    "exp05_conditionwise_temperature": ("conditionwise_risk", "threshold"),
}


def run_benchmark(config: dict, manifest_path: str, predictions_path: str, output_root: str) -> dict:
    manifest = read_manifest(manifest_path)
    predictions = read_predictions(predictions_path)
    missing = [r["sample_id"] for r in manifest if r["sample_id"] not in predictions]
    if missing:
        raise ValueError(f"Predictions are missing for {len(missing)} images: {missing[:5]}")
    partitions = {name: [r for r in manifest if r["partition"] == name]
                  for name in ("calibration", "validation", "test")}
    if not all(partitions.values()):
        raise ValueError("Manifest must contain calibration, validation, and test rows")

    boxes, images, events, unsupported = [], [], {}, Counter()
    candidate_summaries = []
    candidate_confidences = []
    candidate_total = prelabel_total = below_prelabel_total = 0
    prelabel_threshold = float(config["detector"]["prelabel_confidence"])
    for image in manifest:
        prediction = predictions[image["sample_id"]]
        candidates = prediction.get("predictions", [])
        dets = prediction.get("prelabels", candidates)
        low_candidates = [det for det in candidates if det["raw_confidence"] < prelabel_threshold]
        candidate_total += len(candidates)
        prelabel_total += len(dets)
        below_prelabel_total += len(low_candidates)
        candidate_confidences.extend(det["raw_confidence"] for det in candidates)
        candidate_summaries.append({
            "sample_id": image["sample_id"], "partition": image["partition"],
            "candidate_prediction_count": len(candidates), "official_prelabel_count": len(dets),
            "below_prelabel_count": len(low_candidates),
            "lowest_candidate_confidence": min((det["raw_confidence"] for det in candidates), default=None),
        })
        gt, unsupported_image = load_ground_truth(image["gt_path"])
        unsupported.update(unsupported_image)
        matching = match_image(dets, gt, float(config["matching"]["correct_iou"]),
                               float(config["matching"]["localization_iou"]))
        for event in matching["events"]:
            pi, gi = event["prediction_index"], event["gt_index"]
            event["class_name"] = dets[pi]["mapped_class"] if pi is not None else (gt[gi]["class_name"] if gi is not None else "unknown")
        events[image["sample_id"]] = matching["events"]
        images.append({**image, "prediction_count": len(dets),
                       "candidate_prediction_count": len(candidates),
                       "below_prelabel_count": len(low_candidates),
                       "inference_seconds": float(prediction.get("inference_seconds", 0)),
                       "error_count": len(matching["events"]),
                       "error_counts": matching["error_counts"],
                       "is_error": bool(matching["events"])})
        for det, outcome in zip(dets, matching["prediction_results"]):
            boxes.append({**det, "sample_id": image["sample_id"], "partition": image["partition"],
                          "condition_bucket": image["condition_bucket"], "weather": image["weather"],
                          "timeofday": image["timeofday"], "correct": outcome["correct"],
                          "error_type": outcome["error_type"], "match_iou": outcome["match_iou"],
                          "gt_index": outcome["gt_index"]})

    partitions = {name: [row for row in images if row["partition"] == name]
                  for name in ("calibration", "validation", "test")}

    cal_boxes = [b for b in boxes if b["partition"] == "calibration"]
    global_fit = fit_temperature([b["raw_confidence"] for b in cal_boxes],
                                 [b["correct"] for b in cal_boxes])
    c = config["calibration"]
    class_fit = fit_group_temperatures(cal_boxes, "mapped_class", global_fit,
                                       int(c["classwise_min_positive"]), int(c["classwise_min_negative"]))
    condition_fit = fit_group_temperatures(cal_boxes, "condition_bucket", global_fit,
                                           int(c["conditionwise_min_positive"]), int(c["conditionwise_min_negative"]))
    for box in boxes:
        box["calibrated_global"] = apply_temperature(box["raw_confidence"], global_fit["temperature"])
        box["calibrated_classwise"] = apply_temperature(
            box["raw_confidence"], class_fit.get(box["mapped_class"], global_fit)["temperature"])
        box["calibrated_conditionwise"] = apply_temperature(
            box["raw_confidence"], condition_fit.get(box["condition_bucket"], global_fit)["temperature"])
    by_image = defaultdict(list)
    for box in boxes:
        by_image[box["sample_id"]].append(box)

    confidence_field = {"raw_risk": "raw_confidence", "global_risk": "calibrated_global",
                        "classwise_risk": "calibrated_classwise",
                        "conditionwise_risk": "calibrated_conditionwise"}
    scores, min_conf = {key: {} for key in confidence_field}, {key: {} for key in confidence_field}
    for image in images:
        detections = by_image.get(image["sample_id"], [])
        for key, field in confidence_field.items():
            value = min((d[field] for d in detections), default=None)
            min_conf[key][image["sample_id"]] = value
            scores[key][image["sample_id"]] = 1.0 - value if value is not None else 1.0

    target = float(config["review"]["target_error_recall"])
    thresholds = {key: choose_threshold(partitions["validation"], score, events, target)
                  for key, score in scores.items()}
    raw_order = _ranked(partitions["test"], scores["raw_risk"])
    ts_order = _ranked(partitions["test"], scores["global_risk"])
    if raw_order != ts_order:
        raise AssertionError("Global binary Temperature Scaling must preserve Top-K ranking")

    budget = float(config["review"]["primary_review_budget"])
    seed = int(config["project"]["seed"])
    policies, selected_by_exp, curves = {}, {}, {}
    for experiment, (score_key, kind) in EXPERIMENTS.items():
        if kind == "threshold":
            info = thresholds[score_key]
            selected = {r["sample_id"] for r in partitions["test"]
                        if scores[score_key][r["sample_id"]] >= info["threshold"] or r["prediction_count"] == 0}
            policies[experiment] = {"policy": "threshold", "score_key": score_key,
                                    "threshold": info["threshold"],
                                    "feasible_on_validation": info["feasible_on_validation"],
                                    "validation_metrics": info["validation_metrics"]}
            curves[experiment] = info["curve"]
        else:
            selected = _topk(partitions["test"], scores[score_key], budget)
            policies[experiment] = {"policy": "top_k", "score_key": score_key, "review_budget": budget}
            curves[experiment] = [
                {"review_budget": float(b), **evaluate_selection(
                    partitions["validation"], _topk(partitions["validation"], scores[score_key], float(b)), events)}
                for b in config["review"]["budgets"]]
        selected_by_exp[experiment] = selected

    # Sensitivity is diagnostic only: keep each policy selected at the primary
    # IoU=.70, and recompute its measured test errors at IoU=.50 and .75.
    iou_events = {
        0.50: _events_at_iou(manifest, predictions, 0.50, config),
        0.70: events,
        0.75: _events_at_iou(manifest, predictions, 0.75, config),
    }
    iou_sensitivity = {
        f"{iou:.2f}": {
            experiment: evaluate_selection(partitions["test"], selected_by_exp[experiment], event_map)
            for experiment in EXPERIMENTS
        }
        for iou, event_map in iou_events.items()
    }

    test_boxes = [b for b in boxes if b["partition"] == "test"]
    test_calibration = {
        name: {str(bin_count): calibration_metrics(
            [b[field] for b in test_boxes], [b["correct"] for b in test_boxes], bin_count)
            for bin_count in (10, 15)}
        for name, field in (("raw", "raw_confidence"), ("global", "calibrated_global"),
                            ("classwise", "calibrated_classwise"),
                            ("conditionwise", "calibrated_conditionwise"))
    }
    result = {
        "protocol": {"calibration_images": len(partitions["calibration"]),
                     "validation_images": len(partitions["validation"]), "test_images": len(partitions["test"]),
                     "source_group_leakage": False, "test_gt_used_for_fit_or_threshold": False,
                     "global_ts_order_equivalent_test": True,
                     "tie_break": "sample_id ascending after descending risk",
                     "empty_prediction_policy": "always review with NO_DETECTION",
                     "prelabel_confidence_threshold": prelabel_threshold,
                     "candidate_confidence_floor": float(config["detector"]["candidate_confidence"]),
                     "primary_review_budget": budget, "target_error_recall": target},
        "candidate_pool": {
            "candidate_floor": float(config["detector"]["candidate_confidence"]),
            "official_prelabel_threshold": prelabel_threshold,
            "all_candidates_saved_for_analysis": True,
            "candidate_prediction_count": candidate_total,
            "official_prelabel_count": prelabel_total,
            "below_prelabel_count": below_prelabel_total,
            "candidate_confidence_min": min(candidate_confidences) if candidate_confidences else None,
            "candidate_confidence_max": max(candidate_confidences) if candidate_confidences else None,
        },
        "temperatures": {"global": global_fit, "classwise": class_fit, "conditionwise": condition_fit},
        "threshold_selection": {key: _threshold_summary(value) for key, value in thresholds.items()},
        "test_calibration": test_calibration,
        "unsupported_ground_truth_object_counts": dict(unsupported),
        "schema_limitations": {"unsupported_bdd_object_classes": UNSUPPORTED_BDD_OBJECT_CLASSES,
                               "partial_coco_to_bdd_mappings": PARTIAL_MAPPINGS},
        "iou_sensitivity": iou_sensitivity,
        "experiments": {}, "baselines": {},
    }

    for experiment, (score_key, _) in EXPERIMENTS.items():
        selected = selected_by_exp[experiment]
        audit = audit_ids(partitions["test"], selected, float(config["review"]["qa_audit_fraction"]), seed)
        test_metrics = evaluate_selection(partitions["test"], selected, events)
        after_audit = evaluate_selection(partitions["test"], selected | audit, events)
        labels = [int(bool(events[r["sample_id"]])) for r in partitions["test"]]
        ranking = ranking_metrics([scores[score_key][r["sample_id"]] for r in partitions["test"]], labels)
        budget_metrics = [{"review_budget": float(b), **evaluate_selection(
            partitions["test"], _topk(partitions["test"], scores[score_key], float(b)), events)}
            for b in config["review"]["budgets"]]
        frontier = [r for r in threshold_curve(partitions["test"], scores[score_key], events)
                    if r["error_recall"] >= target]
        best_frontier = max(frontier, key=lambda r: r["workload_reduction"]) if frontier else None
        method_metrics = {
            "policy": policies[experiment], "test": test_metrics,
            "test_iou_sensitivity": {iou: methods[experiment] for iou, methods in iou_sensitivity.items()},
            "test_calibration": test_calibration[_calibration_key(score_key)],
            "test_after_5pct_qa_audit": after_audit,
            "temperature_fits": {"global": global_fit, "classwise": class_fit, "conditionwise": condition_fit},
            "bootstrap_95_ci_by_image": bootstrap_image_ci(
                partitions["test"], selected, events, seed=seed, replicates=1000),
            "qa_audit": {"fraction_of_auto_approve": float(config["review"]["qa_audit_fraction"]),
                         "seed": seed, "sample_count": len(audit),
                         "audited_error_images": sum(bool(events[i]) for i in audit),
                         "audited_error_events": sum(len(events[i]) for i in audit)},
            "image_ranking": ranking, "test_at_review_budgets": budget_metrics,
            "test_frontier_diagnostic_only": {
                "max_workload_reduction_at_target_recall": best_frontier["workload_reduction"] if best_frontier else None,
                "threshold": best_frontier["threshold"] if best_frontier else None,
                "not_used_for_policy_selection": True},
            "mean_inference_seconds_per_image": sum(r["inference_seconds"] for r in partitions["test"]) / len(partitions["test"]),
        }
        result["experiments"][experiment] = method_metrics
        _write_experiment(output_root, experiment, policies[experiment], partitions["test"],
                          boxes, by_image, scores[score_key], min_conf[score_key], min_conf["raw_risk"],
                          selected, audit, events, curves[experiment], method_metrics, config)

    raw_top, ts_top = _topk(partitions["test"], scores["raw_risk"], budget), _topk(partitions["test"], scores["global_risk"], budget)
    result["baselines"]["raw_confidence_topk"] = {"test_at_primary_budget": evaluate_selection(partitions["test"], raw_top, events)}
    result["baselines"]["global_temperature_topk"] = {
        "test_at_primary_budget": evaluate_selection(partitions["test"], ts_top, events),
        "queue_overlap_with_raw_topk": len(raw_top & ts_top) / max(1, len(raw_top | ts_top))}
    result["baselines"]["full_review"] = evaluate_selection(
        partitions["test"], {r["sample_id"] for r in partitions["test"]}, events)
    random_baseline = {}
    for b in config["review"]["budgets"]:
        vals = [evaluate_selection(partitions["test"],
                                   random_sample_ids(partitions["test"], float(b), int(s)), events)
                for s in config["review"]["random_seeds"]]
        random_baseline[str(b)] = {
            "seed_count": len(vals), "error_recall_mean": _mean(v["error_recall"] for v in vals),
            "error_recall_std": _std(v["error_recall"] for v in vals),
            "workload_reduction_mean": _mean(v["workload_reduction"] for v in vals),
            "review_precision_mean": _mean(v["review_precision"] for v in vals)}
    result["baselines"]["random_sampling"] = random_baseline
    _write_comparison(output_root, result)
    _csv(os.path.join(output_root, "comparison", "candidate_pool_summary.csv"), candidate_summaries)
    _write_report(output_root, result)
    from .plots import create_benchmark_plots
    create_benchmark_plots(output_root, boxes, partitions["test"], events, scores,
                           selected_by_exp, thresholds, curves, result)
    return result


def _ranked(rows, scores):
    return sorted((r["sample_id"] for r in rows), key=lambda image_id: (-scores[image_id], image_id))


def _events_at_iou(manifest, predictions, iou, config):
    events = {}
    localization_iou = min(float(config["matching"]["localization_iou"]), iou)
    for image in manifest:
        prediction = predictions[image["sample_id"]]
        dets = prediction.get("prelabels", prediction.get("predictions", []))
        gt, _ = load_ground_truth(image["gt_path"])
        matching = match_image(dets, gt, iou, localization_iou)
        for event in matching["events"]:
            pi, gi = event["prediction_index"], event["gt_index"]
            event["class_name"] = dets[pi]["mapped_class"] if pi is not None else (
                gt[gi]["class_name"] if gi is not None else "unknown")
        events[image["sample_id"]] = matching["events"]
    return events


def _topk(rows, scores, budget):
    return top_k_ids(rows, scores, budget)


def _threshold_summary(info):
    return {"threshold": info["threshold"], "feasible_on_validation": info["feasible_on_validation"],
            "target_error_recall": info["target_error_recall"], "validation_metrics": info["validation_metrics"]}


def _calibration_key(score_key):
    return {"raw_risk": "raw", "global_risk": "global",
            "classwise_risk": "classwise", "conditionwise_risk": "conditionwise"}[score_key]


def _write_experiment(output_root, name, policy, test_rows, boxes, by_image, scores,
                      confidences, raw_confidences, selected, audit, events, threshold_rows, metrics, config):
    folder = os.path.join(output_root, name)
    os.makedirs(folder, exist_ok=True)
    field = {"raw_risk": None, "global_risk": "calibrated_global",
             "classwise_risk": "calibrated_classwise", "conditionwise_risk": "calibrated_conditionwise"}[policy["score_key"]]
    threshold = policy.get("threshold")
    ordered = sorted(selected, key=lambda image_id: (-scores[image_id], image_id))
    ranks = {image_id: i for i, image_id in enumerate(ordered, 1)}
    image_csv = []
    for row in test_rows:
        image_id = row["sample_id"]
        status = "PRIORITY_REVIEW" if image_id in selected else ("QA_AUDIT" if image_id in audit else "AUTO_APPROVE")
        image_csv.append({"method": name, "sample_id": image_id, "risk_score": scores[image_id],
                          "minimum_confidence": confidences[image_id], "prediction_count": row["prediction_count"],
                          "candidate_prediction_count": row["candidate_prediction_count"],
                          "below_prelabel_count": row["below_prelabel_count"],
                          "review_status": status, "review_rank": ranks.get(image_id),
                          "error_count": row["error_count"],
                          "error_types": ";".join(e["error_type"] for e in events[image_id]),
                          "is_error_image": row["is_error"], "condition_bucket": row["condition_bucket"],
                          "weather": row["weather"], "timeofday": row["timeofday"],
                          "inference_seconds": row["inference_seconds"]})
    _csv(os.path.join(folder, "image_results.csv"), image_csv)
    _csv(os.path.join(folder, "box_results.csv"), [b for b in boxes if b["partition"] == "test"])
    _csv(os.path.join(folder, "threshold_results.csv"), threshold_rows)

    queue, auto, qa = [], [], []
    prelabel = float(config["detector"]["prelabel_confidence"])
    for row in test_rows:
        image_id, dets = row["sample_id"], by_image.get(row["sample_id"], [])
        if not dets:
            tags = ["NO_DETECTION"]
        elif image_id in selected:
            tags = []
            if any(d["raw_confidence"] < prelabel for d in dets):
                tags.append("LOW_RAW_CONFIDENCE")
            if field and any(d[field] < prelabel for d in dets):
                tags.append("LOW_CALIBRATED_CONFIDENCE")
            tags.append("TOP_K_RISK_RANKING" if policy["policy"] == "top_k" else "RISK_THRESHOLD")
        else:
            tags = []
        predictions = []
        box_field = field or "raw_confidence"
        max_risk = max((1.0 - d[box_field] for d in dets), default=1.0)
        for d in sorted(dets, key=lambda d: (-(1.0 - d[box_field]), d["mapped_class"], d["bbox"][0])):
            risk = 1.0 - d[box_field]
            priority = (threshold is not None and risk >= threshold) or abs(risk - max_risk) < 1e-12
            predictions.append({"bbox": d["bbox"], "class_name": d["mapped_class"],
                                "raw_class_name": d["class_name"], "raw_confidence": d["raw_confidence"],
                                "calibrated_confidence": d[field] if field else None,
                                "risk_score": risk, "priority_review": bool(priority and image_id in selected)})
        record = {"image_id": image_id, "image_path": row["image_path"],
                  "condition": row["condition_bucket"], "weather": row["weather"],
                  "timeofday": row["timeofday"], "raw_confidence": raw_confidences[image_id],
                  "candidate_prediction_count": row["candidate_prediction_count"],
                  "below_prelabel_count": row["below_prelabel_count"],
                  "calibrated_confidence": confidences[image_id] if field else None,
                  "risk_score": scores[image_id],
                  "review_status": "PRIORITY_REVIEW" if image_id in selected else "AUTO_APPROVE",
                  "reason_tags": tags,
                  "priority_boxes": [p for p in predictions if p["priority_review"]][:20],
                  "predictions": predictions}
        if image_id in selected:
            queue.append(record)
        elif image_id in audit:
            qa.append({**record, "review_status": "QA_AUDIT", "reason_tags": ["RANDOM_AUDIT"]})
        else:
            auto.append(record)
    _json(os.path.join(folder, "review_queue.json"), queue)
    _json(os.path.join(folder, "auto_approve.json"), auto)
    _json(os.path.join(folder, "qa_audit.json"), qa)
    from .visualization import write_image_artifacts
    write_image_artifacts(folder, queue, auto, qa)
    _json(os.path.join(folder, "metrics.json"), metrics)
    _json(os.path.join(folder, "calibration.json"), {
        "temperature_fits": metrics.get("temperature_fits"),
        "policy": policy,
        "temperature_scaling_is_monotonic": policy["score_key"] in {"global_risk", "raw_risk"}})
    slices = []
    for condition in sorted({r["condition_bucket"] for r in test_rows}):
        rows = [r for r in test_rows if r["condition_bucket"] == condition]
        ids = {r["sample_id"] for r in rows}
        slices.append({"method": name, "slice_kind": "condition", "value": condition,
                       **evaluate_selection(rows, selected & ids, events)})
    error_types = sorted({e["error_type"] for r in test_rows for e in events[r["sample_id"]]})
    for error_type in error_types:
        total = sum(e["error_type"] == error_type for r in test_rows for e in events[r["sample_id"]])
        caught = sum(e["error_type"] == error_type for r in test_rows if r["sample_id"] in selected
                     for e in events[r["sample_id"]])
        slices.append({"method": name, "slice_kind": "error_type", "value": error_type,
                       "error_count": total, "reviewed_error_count": caught,
                       "error_recall": caught / total if total else 1.0})
    class_counts = Counter(e.get("class_name", "unknown") for r in test_rows for e in events[r["sample_id"]])
    for cls, total in sorted(class_counts.items()):
        caught = sum(e.get("class_name", "unknown") == cls for r in test_rows if r["sample_id"] in selected
                     for e in events[r["sample_id"]])
        slices.append({"method": name, "slice_kind": "error_class", "value": cls,
                       "error_count": total, "reviewed_error_count": caught,
                       "error_recall": caught / total if total else 1.0})
    _csv(os.path.join(folder, "slice_analysis.csv"), slices)


def _write_comparison(output_root, result):
    rows = []
    for name, method in result["experiments"].items():
        test = method["test"]
        rows.append({"method": name, "policy": method["policy"]["policy"],
                     "threshold_or_budget": method["policy"].get("threshold", method["policy"].get("review_budget")),
                     "error_recall": test["error_recall"], "image_error_recall": test["image_error_recall"],
                     "review_precision": test["review_precision"], "workload_reduction": test["workload_reduction"],
                     "error_leakage_rate": test["error_leakage_rate"],
                     "auto_approve_error_rate": test["auto_approve_error_rate"],
                     "errors_leaked": test["error_event_count"] - test["reviewed_error_event_count"],
                     "inference_seconds_per_image": method["mean_inference_seconds_per_image"],
                     "validation_target_met": method["policy"].get("feasible_on_validation", "Top-K")})
    folder = os.path.join(output_root, "comparison")
    os.makedirs(folder, exist_ok=True)
    _csv(os.path.join(folder, "benchmark_summary.csv"), rows)
    sensitivity_rows = []
    for iou, methods in result["iou_sensitivity"].items():
        for name, metrics in methods.items():
            sensitivity_rows.append({"iou": float(iou), "method": name,
                                     "error_recall": metrics["error_recall"],
                                     "image_error_recall": metrics["image_error_recall"],
                                     "review_precision": metrics["review_precision"],
                                     "workload_reduction": metrics["workload_reduction"],
                                     "error_leakage_rate": metrics["error_leakage_rate"],
                                     "error_event_count": metrics["error_event_count"],
                                     "reviewed_error_event_count": metrics["reviewed_error_event_count"]})
    _csv(os.path.join(folder, "iou_sensitivity.csv"), sensitivity_rows)
    _json(os.path.join(folder, "benchmark_summary.json"), result)


def _write_report(output_root, result):
    lines = ["# Báo cáo benchmark M29", "", "## Thiết kế thực nghiệm", "",
             f"- Calibration: {result['protocol']['calibration_images']} ảnh; validation: {result['protocol']['validation_images']} ảnh; test độc lập: {result['protocol']['test_images']} ảnh.",
             "- Tách theo prefix video nguồn; detector chạy một lần; T fit trên calibration, ngưỡng chọn trên validation, kết quả cuối trên test.",
             f"- Global TS giữ nguyên Top-K thứ tự trên test: {result['protocol']['global_ts_order_equivalent_test']}.",
             "", "## Kết quả trên test", "",
             "| Phương pháp | Error Recall | Image Error Recall | Workload Reduction | Review Precision | Error Leakage | Lỗi lọt |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, method in result["experiments"].items():
        m = method["test"]
        lines.append(f"| {name} | {m['error_recall']:.3f} | {m['image_error_recall']:.3f} | {m['workload_reduction']:.3f} | {m['review_precision']:.3f} | {m['error_leakage_rate']:.3f} | {m['error_event_count'] - m['reviewed_error_event_count']} |")
    t = result["temperatures"]["global"]
    lines.extend(["", "## Calibration", "",
                  f"- Global T: {t.get('temperature')} ({t.get('status')}); NLL calibration trước/sau: {t.get('nll_before')} / {t.get('nll_after')}.",
                  "- Global binary TS là phép biến đổi đơn điệu; queue Top-K được đối chiếu với Raw Confidence.",
                  "- Không kết luận chỉ dựa trên ECE; ưu tiên Error Recall, workload và lỗi lọt.",
                  "", "## Độ nhạy theo IoU", "",
                  "Các policy/queue đã chọn tại IoU=0.70 được giữ cố định; chỉ tính lại số lỗi trên test tại từng IoU.",
                  "", "| IoU | Phương pháp | Error Recall | Workload Reduction | Error Leakage | Tổng lỗi | Lỗi lọt |",
                  "|---:|---|---:|---:|---:|---:|---:|"])
    for iou, methods in result["iou_sensitivity"].items():
        for name, m in methods.items():
            lines.append(f"| {iou} | {name} | {m['error_recall']:.3f} | {m['workload_reduction']:.3f} | {m['error_leakage_rate']:.3f} | {m['error_event_count']} | {m['error_event_count'] - m['reviewed_error_event_count']} |")
    lines.extend([
                  "", "## Giới hạn", "",
                  "- COCO stop sign chỉ ánh xạ một phần sang BDD traffic sign; BDD rider không có class detector riêng.",
                  "- FN được tính khi benchmark nhưng không có confidence để fit T; ảnh không có prediction luôn vào review.",
                  "- Chưa có số đo thời gian thao tác CVAT thực tế nên không suy ra Review Time Reduction.", ""])
    path = os.path.join(output_root, "comparison", "REPORT_VI.md")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def _json(path, value):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def _csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not rows:
        Path(path).write_text("\n", encoding="utf-8")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _mean(values):
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def _std(values):
    values = list(values)
    if len(values) < 2:
        return 0.0
    mean = _mean(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1))
