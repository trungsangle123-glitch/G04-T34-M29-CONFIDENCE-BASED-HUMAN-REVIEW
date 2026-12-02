import json
import os
import tempfile
import unittest

from m29_algorithm.dataset import _choose_groups_exact, load_ground_truth
from m29_algorithm.metrics import bootstrap_image_ci, evaluate_selection, ranking_metrics


class DatasetAndMetricsTests(unittest.TestCase):
    def test_group_subset_keeps_groups_whole_and_exact_count(self):
        groups = [
            ("v1", [{"id": "1"}, {"id": "2"}]),
            ("v2", [{"id": "3"}]),
            ("v3", [{"id": "4"}, {"id": "5"}]),
        ]
        chosen, remaining = _choose_groups_exact(groups, 3)
        self.assertEqual(sum(len(records) for _, records in chosen), 3)
        self.assertEqual(sum(len(records) for _, records in remaining), 2)
        self.assertEqual({key for key, _ in chosen} & {key for key, _ in remaining}, set())

    def test_rider_ground_truth_is_retained_for_fn_and_class_error_metrics(self):
        content = {
            "name": "video-frame",
            "attributes": {"weather": "clear"},
            "frames": [{"objects": [{"category": "rider", "box2d": {"x1": 0, "y1": 0, "x2": 10, "y2": 10}}]}],
        }
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "label.json")
            with open(path, "w", encoding="utf-8") as stream:
                json.dump(content, stream)
            boxes, unsupported = load_ground_truth(path)
        self.assertEqual(boxes[0]["class_name"], "rider")
        self.assertNotIn("rider", unsupported)

    def test_selection_and_bootstrap_metrics(self):
        rows = [{"sample_id": "a"}, {"sample_id": "b"}, {"sample_id": "c"}]
        events = {"a": [{"error_type": "fp"}], "b": [], "c": [{"error_type": "fn"}]}
        selected = {"a", "c"}
        metrics = evaluate_selection(rows, selected, events)
        self.assertEqual(metrics["error_recall"], 1.0)
        self.assertAlmostEqual(metrics["workload_reduction"], 1 / 3)
        ci = bootstrap_image_ci(rows, selected, events, seed=7, replicates=100)
        self.assertEqual(ci["replicates"], 100)
        self.assertEqual(ci["unit"], "image")
        self.assertEqual(ci["error_recall_95_ci"], [1.0, 1.0])

    def test_ranking_metrics(self):
        metrics = ranking_metrics([0.9, 0.8, 0.2, 0.1], [1, 0, 1, 0])
        self.assertAlmostEqual(metrics["auroc"], 0.75)
        self.assertGreater(metrics["auprc"], 0.5)


if __name__ == "__main__":
    unittest.main()
