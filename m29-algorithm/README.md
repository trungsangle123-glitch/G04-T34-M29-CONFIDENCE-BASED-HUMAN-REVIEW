# M29 Confidence-Based Human Review

This package implements a reproducible BDD100K review benchmark around one fixed YOLO26s inference pass. It keeps calibration, threshold selection, and final test evaluation separate:

1. `prepare` makes a 400-image calibration set, 100-image validation set, and the existing 600-image CVAT case set as test. It checks image IDs and source-video prefixes across partitions.
2. `infer` saves all mapped-class candidates above the configured 0.001 candidate floor once. It also writes the official pre-label subset at confidence 0.25. Candidate predictions remain in `predictions`; matching, calibration, and review policies use only `prelabels`, the boxes that would actually enter CVAT.
3. `benchmark` fits temperatures on calibration only, selects thresholds on validation only, and reports final metrics on test only.

The VM copy is isolated under `/home/pc/tien_120/m29-algorithm`. Run it from that folder so generated files stay under the personal directory:

```bash
cd /home/pc/tien_120/m29-algorithm
source /home/pc/venv/bin/activate
python -m pip install -r requirements.txt
PYTHONPATH=src python -m m29_algorithm.cli prepare --config configs/experiment.yaml
PYTHONPATH=src python -m m29_algorithm.cli infer --config configs/experiment.yaml
PYTHONPATH=src python -m m29_algorithm.cli benchmark --config configs/experiment.yaml
```

The provided `.yaml` file uses JSON syntax, which is valid YAML 1.2 and can be read by the Python standard library. `prepare` writes the manifest under the configured personal output directory; data and model files are never copied into Git.

## Class schema

The supplied `yolo26s.pt` exposes COCO classes. The supported mapping is explicit: `person → person`, `bicycle → bike`, `motorcycle → motor`, `car/truck/bus/train/traffic light` retain their BDD names, and `stop sign → traffic sign` (a partial mapping because COCO only detects stop signs while BDD's `traffic sign` is broader). BDD's `rider` category has no dedicated COCO class and is unsupported. BDD lane/area labels are outside the bbox object scope. Counts of unsupported GT classes and these mapping limits are written to the benchmark report.

The detector wrapper does not expose original class logits for post-NMS boxes. Outputs therefore include raw confidence and a clearly named derived logit (`log(c/(1-c))`), never a claim that this is the model's original logit.

## Evaluation semantics

Correct detections require a one-to-one same-class match at IoU ≥ 0.70. Unmatched predictions are assigned one primary error type (wrong class, localization at IoU ≥ 0.10, or FP); remaining GT boxes are FN. This avoids counting one unmatched prediction as multiple errors. FN boxes have no confidence score, so they are included in benchmark recall but cannot directly train temperature or score an image. Empty prediction sets always enter review through `NO_DETECTION` for every policy.

Global binary temperature scaling is monotonic for T > 0. Its Top-K order must therefore match raw confidence exactly under the shared image-ID tie-break. The benchmark asserts this property and reports queue overlap. Class-wise scaling may change the order.

The 5% QA audit is sampled only from test Auto-Approve IDs with a fixed seed. Metrics are reported before and after adding those audit images to workload. Test GT is used only after the test queue has been formed, for evaluation and the separate QA audit metric.

## Outputs

Each experiment writes `calibration.json`, `threshold_results.csv`, `box_results.csv`, `image_results.csv`, `review_queue.json`, `auto_approve.json`, `qa_audit.json`, `metrics.json`, and `slice_analysis.csv`. The `priority_review_images/`, `auto_approve_images/`, and `qa_audit_images/` directories contain manifests that reference the original files. `visualized_predictions/` contains overlays for priority and audit images; source photos are not duplicated. Shared predictions are saved once under `predictions/`. Charts and a Vietnamese report are written under `comparison/`, including `iou_sensitivity.csv` which re-evaluates fixed policies at IoU 0.50, 0.70, and 0.75 without reselecting thresholds.
