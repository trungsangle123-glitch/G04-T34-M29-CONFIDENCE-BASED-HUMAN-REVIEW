import unittest

from triage import apply_review_budget, box_iou, score_image


class TriageTests(unittest.TestCase):
    def test_box_iou(self):
        self.assertAlmostEqual(box_iou([0, 0, 10, 10], [5, 5, 15, 15]), 25 / 175)

    def test_low_confidence_flags_image(self):
        result = score_image(
            image="frame.jpg",
            width=1280,
            height=720,
            detections=[{"class_name": "car", "confidence": 0.1, "xyxy": [20, 20, 80, 60]}],
        )
        self.assertIn("LOW_CONFIDENCE", result["reason_tags"])
        self.assertGreater(result["risk_score"], 0.5)

    def test_geometry_flags_box(self):
        result = score_image(
            image="frame.jpg",
            width=1280,
            height=720,
            detections=[{"class_name": "car", "confidence": 0.99, "xyxy": [-1, 10, 2, 15]}],
        )
        self.assertEqual(result["risk_score"], 1.0)
        self.assertIn("INVALID_OR_OUT_OF_FRAME_BOX", result["reason_tags"])
        self.assertIn("TINY_BOX", result["reason_tags"])

    def test_metadata_prioritizes_but_does_not_flag(self):
        result = score_image(
            image="frame.jpg",
            width=1280,
            height=720,
            detections=[{"class_name": "car", "confidence": 0.9, "xyxy": [20, 20, 80, 60]}],
            metadata={"timeofday": "night", "weather": "clear"},
        )
        self.assertEqual(result["decision"], "AUTO_APPROVE")
        self.assertTrue(result["slice_priority"])

    def test_no_detections_warns_fn_not_assessed(self):
        result = score_image(image="empty.jpg", width=1280, height=720, detections=[])
        self.assertEqual(result["decision"], "AUTO_APPROVE")
        self.assertIn("NO_DETECTIONS_FN_NOT_ASSESSED", result["limitations"])

    def test_review_budget_caps_queue(self):
        records = [
            {"sample_id": str(i), "risk_score": 0.8 - i * 0.1, "slice_priority": False}
            for i in range(6)
        ]
        ranked = apply_review_budget(records, review_rate=0.5)
        self.assertEqual(sum(r["decision"] == "PRIORITY_REVIEW" for r in ranked), 3)
        self.assertEqual(ranked[0]["decision"], "PRIORITY_REVIEW")
        self.assertEqual(ranked[-1]["decision"], "AUTO_APPROVE")

    def test_review_budget_does_not_fill_with_zero_risk(self):
        records = [
            {"sample_id": "risk", "risk_score": 0.2, "slice_priority": False},
            {"sample_id": "safe", "risk_score": 0.0, "slice_priority": False},
        ]
        ranked = apply_review_budget(records, review_rate=0.5)
        self.assertEqual(sum(r["decision"] == "PRIORITY_REVIEW" for r in ranked), 1)

    def test_tiny_box_is_only_a_weak_signal(self):
        result = score_image(
            image="frame.jpg",
            width=1280,
            height=720,
            detections=[{"class_name": "car", "confidence": 0.9, "xyxy": [20, 20, 24, 24]}],
        )
        self.assertIn("TINY_BOX", result["reason_tags"])
        self.assertEqual(result["risk_score"], 0.15)


if __name__ == "__main__":
    unittest.main()
