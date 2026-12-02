import unittest

from m29_algorithm.policy import choose_threshold, random_sample_ids, top_k_ids


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"sample_id": "a", "prediction_count": 1},
            {"sample_id": "b", "prediction_count": 1},
            {"sample_id": "c", "prediction_count": 0},
            {"sample_id": "d", "prediction_count": 1},
        ]
        self.events = {"a": [{"error_type": "fp"}], "b": [], "c": [{"error_type": "fn"}], "d": []}
        self.scores = {"a": 0.8, "b": 0.1, "c": 1.0, "d": 0.2}

    def test_empty_detection_is_always_reviewed(self):
        self.assertIn("c", top_k_ids(self.rows, self.scores, 0.25))
        selected = random_sample_ids(self.rows, 0.25, 29)
        self.assertIn("c", selected)

    def test_threshold_selects_using_validation_labels(self):
        chosen = choose_threshold(self.rows, self.scores, self.events, 0.5)
        selected = {row["sample_id"] for row in self.rows
                    if self.scores[row["sample_id"]] >= chosen["threshold"] or row["prediction_count"] == 0}
        self.assertIn("c", selected)
        self.assertTrue(chosen["validation_metrics"]["error_recall"] >= 0.5)


if __name__ == "__main__":
    unittest.main()
