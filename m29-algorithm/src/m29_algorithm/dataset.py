"""BDD100K manifest construction and leakage-safe grouped splits."""

from __future__ import annotations

import csv
import glob
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

from .schema import RARE_BDD_CLASSES


def condition_bucket(attributes: dict) -> str:
    weather = str(attributes.get("weather", "unknown")).lower()
    timeofday = str(attributes.get("timeofday", "unknown")).lower()
    if timeofday == "night":
        return "night"
    if weather in {"rain", "rainy"}:
        return "rain"
    if weather in {"foggy", "snowy", "snow"}:
        return "fog_snow"
    if timeofday in {"dawn", "dusk"} or weather in {"overcast", "partly cloudy"}:
        return "dawn_dusk_overcast"
    if timeofday in {"day", "daytime"} and weather == "clear":
        return "day_clear"
    return "other"


def _read_label(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    frames = data.get("frames") or []
    frame = frames[0] if frames else {}
    return {
        "sample_id": str(data.get("name") or Path(path).stem),
        "attributes": data.get("attributes") or {},
        "objects": frame.get("objects") or [],
    }


def _stratum(record: dict) -> str:
    return f"{record['condition_bucket']}|rare={int(record['has_rare_class'])}"


def _ordered_groups(groups: dict[str, list[dict]], seed: int) -> list[tuple[str, list[dict]]]:
    rng = random.Random(seed)
    by_stratum: dict[str, list[tuple[str, list[dict]]]] = defaultdict(list)
    for group_id, records in groups.items():
        counts = Counter(_stratum(record) for record in records)
        stratum = sorted(counts, key=lambda key: (-counts[key], key))[0]
        by_stratum[stratum].append((group_id, records))
    for items in by_stratum.values():
        rng.shuffle(items)
    total_images = sum(len(records) for records in groups.values())
    stratum_images = {key: sum(len(records) for _, records in values)
                      for key, values in by_stratum.items()}
    used = Counter()
    used_total = 0
    ordered = []
    while any(by_stratum.values()):
        choices = [key for key, values in by_stratum.items() if values]
        # Deficit sampling interleaves condition/rare strata in proportion to
        # their available image counts before the exact-size subset solve.
        stratum = max(choices, key=lambda key: (
            stratum_images[key] * (used_total + 1) / max(1, total_images) - used[key], key))
        item = by_stratum[stratum].pop()
        ordered.append(item)
        used[stratum] += len(item[1])
        used_total += len(item[1])
    return ordered


def _choose_groups_exact(ordered: list[tuple[str, list[dict]]], target: int) -> tuple[list[tuple[str, list[dict]]], list[tuple[str, list[dict]]]]:
    if target == 0:
        return [], ordered[:]
    # Subset-sum predecessor table. Group units prevent source-video leakage.
    predecessor: list[tuple[int, int] | None] = [None] * (target + 1)
    predecessor[0] = (-1, -1)
    reached = 0
    for index, (_, records) in enumerate(ordered):
        size = len(records)
        for total in range(min(target, reached + size), size - 1, -1):
            if predecessor[total] is None and predecessor[total - size] is not None:
                predecessor[total] = (total - size, index)
        reached = min(target, reached + size)
        if predecessor[target] is not None:
            break
    if predecessor[target] is None:
        raise ValueError(f"Cannot choose exactly {target} images without splitting source groups")
    selected_indices = set()
    total = target
    while total:
        previous, index = predecessor[total]  # type: ignore[misc]
        selected_indices.add(index)
        total = previous
    chosen = [group for i, group in enumerate(ordered) if i in selected_indices]
    remaining = [group for i, group in enumerate(ordered) if i not in selected_indices]
    return chosen, remaining


def build_manifest(data_root: str, output_csv: str, calibration_count: int = 400,
                   validation_count: int = 100, test_count: int = 600,
                   test_cases_subdir: str = "cvat_cases", seed: int = 29) -> list[dict]:
    data_root = os.path.abspath(data_root)
    image_dir = os.path.join(data_root, "images", "100k", "val")
    label_dir = os.path.join(data_root, "labels", "100k", "val")
    cases_dir = os.path.join(data_root, test_cases_subdir)
    if not os.path.isdir(image_dir) or not os.path.isdir(label_dir) or not os.path.isdir(cases_dir):
        raise FileNotFoundError("Expected val images, val labels, and CVAT case directories under data_root")

    labels: dict[str, tuple[str, dict]] = {}
    for label_path in glob.glob(os.path.join(label_dir, "*.json")):
        parsed = _read_label(label_path)
        labels[parsed["sample_id"]] = (label_path, parsed)

    test_records = []
    case_files = sorted(glob.glob(os.path.join(cases_dir, "**", "*.jpg"), recursive=True))
    if len(case_files) != test_count:
        raise ValueError(f"Expected {test_count} CVAT case images, found {len(case_files)}")
    for image_path in case_files:
        sample_id = Path(image_path).stem
        if sample_id not in labels:
            raise ValueError(f"No BDD100K val Ground Truth for CVAT image {sample_id}")
        label_path, parsed = labels[sample_id]
        attrs = parsed["attributes"]
        categories = {str(obj.get("category", "")) for obj in parsed["objects"]}
        case_name = Path(image_path).parent.name
        test_records.append(_record(sample_id, image_path, label_path, parsed, "test", case_name, categories))

    test_ids = {row["sample_id"] for row in test_records}
    test_groups = {row["source_group"] for row in test_records}
    candidate_groups: dict[str, list[dict]] = defaultdict(list)
    for sample_id, (label_path, parsed) in labels.items():
        if sample_id in test_ids:
            continue
        source_group = sample_id.split("-", 1)[0]
        if source_group in test_groups:
            continue
        image_path = os.path.join(image_dir, sample_id + ".jpg")
        if not os.path.isfile(image_path):
            continue
        categories = {str(obj.get("category", "")) for obj in parsed["objects"]}
        candidate_groups[source_group].append(
            _record(sample_id, image_path, label_path, parsed, "", "", categories)
        )

    ordered = _ordered_groups(candidate_groups, seed)
    cal_groups, remaining_groups = _choose_groups_exact(ordered, calibration_count)
    remaining_ordered = _ordered_groups({key: rows for key, rows in remaining_groups}, seed + 1)
    val_groups, _ = _choose_groups_exact(remaining_ordered, validation_count)
    calibration = [dict(row, partition="calibration") for _, rows in cal_groups for row in rows]
    validation = [dict(row, partition="validation") for _, rows in val_groups for row in rows]
    if len(test_records) != test_count:
        raise AssertionError("CVAT test count changed during manifest creation")
    manifest = calibration + validation + test_records
    if len(calibration) != calibration_count or len(validation) != validation_count:
        raise AssertionError("Grouped split did not meet requested counts")
    group_partition: dict[str, set[str]] = defaultdict(set)
    for row in manifest:
        group_partition[row["source_group"]].add(row["partition"])
    leaked = {group: parts for group, parts in group_partition.items() if len(parts) > 1}
    if leaked:
        raise AssertionError(f"Source-video leakage across partitions: {list(leaked.items())[:5]}")
    id_counts = Counter(row["sample_id"] for row in manifest)
    if any(count != 1 for count in id_counts.values()):
        raise AssertionError("Duplicate image IDs in the manifest")

    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
    fields = ["sample_id", "image_path", "gt_path", "partition", "source_group", "condition_bucket",
              "weather", "timeofday", "scene", "cvat_case", "has_rare_class", "rare_classes", "stratum"]
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in manifest:
            writer.writerow({key: row.get(key, "") for key in fields})
    return manifest


def _record(sample_id: str, image_path: str, label_path: str, parsed: dict,
            partition: str, case_name: str, categories: set[str]) -> dict:
    attrs = parsed["attributes"]
    rare = sorted(categories & RARE_BDD_CLASSES)
    row = {
        "sample_id": sample_id,
        "image_path": os.path.abspath(image_path),
        "gt_path": os.path.abspath(label_path),
        "partition": partition,
        "source_group": sample_id.split("-", 1)[0],
        "condition_bucket": condition_bucket(attrs),
        "weather": attrs.get("weather", "unknown"),
        "timeofday": attrs.get("timeofday", "unknown"),
        "scene": attrs.get("scene", "unknown"),
        "cvat_case": case_name,
        "has_rare_class": bool(rare),
        "rare_classes": ";".join(rare),
    }
    row["stratum"] = _stratum(row)
    return row


def read_manifest(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["has_rare_class"] = str(row.get("has_rare_class", "")).lower() in {"true", "1"}
    return rows


def load_ground_truth(path: str) -> tuple[list[dict], dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    frame = (data.get("frames") or [{}])[0]
    boxes = []
    unsupported = Counter()
    for obj in frame.get("objects") or []:
        category = str(obj.get("category", ""))
        box = obj.get("box2d")
        if not box or not all(key in box for key in ("x1", "y1", "x2", "y2")):
            continue
        if category not in {"person", "rider", "bike", "car", "motor", "bus", "train", "truck", "traffic light", "traffic sign"}:
            unsupported[category] += 1
            continue
        boxes.append({"class_name": category,
                      "bbox": [float(box["x1"]), float(box["y1"]), float(box["x2"]), float(box["y2"])],
                      "attributes": obj.get("attributes", {})})
    return boxes, dict(unsupported)
