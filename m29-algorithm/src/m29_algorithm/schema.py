"""Explicit mapping between the pretrained COCO detector and BDD100K."""

from __future__ import annotations

COCO_TO_BDD = {
    "person": "person",
    "bicycle": "bike",
    "car": "car",
    "motorcycle": "motor",
    "bus": "bus",
    "train": "train",
    "truck": "truck",
    "traffic light": "traffic light",
    # Partial ontology mapping: COCO detects stop signs, BDD labels all traffic signs.
    "stop sign": "traffic sign",
}

PARTIAL_MAPPINGS = {"stop sign": "traffic sign"}
UNSUPPORTED_BDD_OBJECT_CLASSES = ["rider"]
OUT_OF_SCOPE_BDD_CATEGORIES = [
    "area/alternative",
    "area/drivable",
    "lane/crosswalk",
    "lane/double other",
    "lane/double white",
    "lane/double yellow",
    "lane/road curb",
    "lane/single other",
    "lane/single white",
    "lane/single yellow",
]
RARE_BDD_CLASSES = {"bike", "bus", "motor", "rider", "train"}


def coco_to_bdd(class_name: str) -> str | None:
    return COCO_TO_BDD.get(class_name)
