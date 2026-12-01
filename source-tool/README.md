# M29 Source Tool (MVP)

Python prototype for running detector predictions on a local image batch and
creating a ranked human-review queue.

## MVP signals

- Raw confidence: predictions below `--low-confidence` receive `LOW_CONFIDENCE`.
- Geometry sanity: invalid/out-of-frame boxes are strong signals; tiny boxes
  are weak signals; cross-class overlap is checked only when both boxes have
  meaningful confidence.
- Candidate filtering: detections below `--min-scoring-confidence` are ignored
  by triage. The default YOLO inference floor is `0.05`, while the low-confidence
  review signal is `0.25`.
- Image-level triage: each image is one ticket; its score is the mean of its
  three highest box risks. Review is capped at `--review-rate` (default 50%),
  selecting the highest-risk images first. This is a workload budget, not a
  guarantee of error recall.
- BDD100K metadata: night/rain/snow/fog images receive a slice-priority marker
  used only as a tie-breaker. Metadata alone does not force review.

**Known limitation:** if the detector returns no box, this MVP cannot infer a
missed object (FN). Such an image is marked `NO_DETECTIONS_FN_NOT_ASSESSED`.
The optional independent-detector `POTENTIAL_FN` signal is not implemented yet.
The geometric thresholds are initial heuristics and must be tuned on a pilot
set. This tool does not change or delete detector predictions.

## Setup

Inference requires Ultralytics. Install it in a Python environment appropriate
for the machine (CPU/GPU):

```powershell
python -m pip install -r source-tool/requirements-inference.txt
```

Run the unit tests (no model or dataset required):

```powershell
python -m unittest discover -s source-tool -t source-tool -v
```

## Run on local BDD100K images

### Generate draft labels (YOLO format)

Run the local YOLO26 model to save annotated previews and one YOLO `.txt`
label file per image. Repeat with `train` or `test` as needed:

```powershell
yolo predict task=detect `
  model="source-tool/models/yolo26s.pt" `
  source="D:\data\bdd100k\images\100k\val" `
  conf=0.25 save=True save_txt=True save_conf=True `
  project="source-tool/prelabels" name="val"
```

Labels are saved under `source-tool/prelabels/val/labels/`; annotated preview
images are saved under `source-tool/prelabels/val/`. The `conf` value can be
lowered (for example, `0.1`) to retain more candidate boxes for human review.

**Class warning:** the downloaded `yolo26s.pt` is COCO-pretrained. Its class IDs
are not identical to BDD100K (for example, COCO `person` does not distinguish
BDD100K `pedestrian` from `rider`). Treat these as draft labels and correct the
class mapping during review, or use weights fine-tuned on BDD100K for a closer
match.

Start with a small pilot before running the full split. Provide a local model
weights file and, optionally, the matching BDD100K labels JSON for metadata.
Metadata is not required for inference or triage:

```powershell
python source-tool/run_triage.py `
  --images "D:\data\bdd100k\images\100k\val" `
  --model "D:\models\yolo26s.pt" `
  --metadata "D:\data\bdd100k\labels\bdd100k_labels_images_val.json" `
  --limit 500 `
  --output "source-tool\results\pilot.json" `
  --csv-output "source-tool\results\pilot.csv"
```

Use `--device cpu` to force CPU, or `--device 0` for the first CUDA GPU when
the installed PyTorch build supports it. `--infer-conf` controls what YOLO
returns; `--min-scoring-confidence` filters candidate noise; and
`--low-confidence` defines the weak-confidence signal.

Re-score a previous JSON output without running YOLO again (useful for
adjusting policy after a pilot):

```powershell
python source-tool/run_triage.py `
  --predictions-json "source-tool\results\pilot.json" `
  --review-rate 0.5 `
  --output "source-tool\results\pilot_adjusted.json"
```

## Output

JSON contains one record per image, including metadata, image risk, decision,
per-box risk and reason tags. CSV contains a compact queue view. Run results
are intentionally not committed to the repository.

## Next experiment

Use a labeled validation subset to compare baseline confidence-only against
confidence + geometry, measuring error recall and workload reduction. Keep
threshold-tuning images separate from the final held-out evaluation. FN recall
requires a separate candidate-generation signal and must be reported
separately until that signal is implemented.
