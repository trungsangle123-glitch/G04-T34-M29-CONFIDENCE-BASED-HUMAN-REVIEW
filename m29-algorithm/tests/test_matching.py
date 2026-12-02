import unittest
from unittest.mock import patch

from m29_algorithm.benchmark import _events_at_iou
from m29_algorithm.matching import box_iou, match_image


def pred(cls, bbox, confidence=0.9):
    return {"mapped_class": cls, "bbox": bbox, "raw_confidence": confidence}


def gt(cls, bbox):
    return {"class_name": cls, "bbox": bbox}


class MatchingTests(unittest.TestCase):
    def test_iou_sensitivity_uses_prelabels_and_requested_threshold(self):
        manifest = [{"sample_id": "sample-1", "gt_path": "unused.json"}]
        predictions = {
            "sample-1": {
                "predictions": [pred("truck", [0, 0, 10, 10])],
                "prelabels": [pred("car", [0, 0, 10, 10])],
            }
        }
        config = {"matching": {"localization_iou": 0.10}}
        with patch("m29_algorithm.benchmark.load_ground_truth",
                   return_value=([gt("car", [0, 0, 5.88, 10])], {})):
            at_050 = _events_at_iou(manifest, predictions, 0.50, config)["sample-1"]
            at_070 = _events_at_iou(manifest, predictions, 0.70, config)["sample-1"]
            at_075 = _events_at_iou(manifest, predictions, 0.75, config)["sample-1"]

        self.assertEqual(at_050, [])
        self.assertEqual(at_070[0]["error_type"], "localization")
        self.assertEqual(at_075[0]["error_type"], "localization")

    def test_iou(self):
        self.assertAlmostEqual(box_iou(pred("car", [0, 0, 10, 10]), gt("car", [0, 0, 10, 10])), 1.0)

    def test_one_to_one_match_and_duplicate_fp(self):
        result = match_image(
            [pred("car", [0, 0, 10, 10]), pred("car", [0, 0, 10, 10], 0.8)],
            [gt("car", [0, 0, 10, 10])])
        self.assertEqual(result["correct_count"], 1)
        self.assertEqual(result["error_counts"]["fp"], 1)
        self.assertEqual(len(result["events"]), 1)

    def test_primary_error_type_does_not_double_count(self):
        result = match_image(
            [pred("truck", [0, 0, 10, 10])],
            [gt("car", [0, 0, 10, 10]), gt("bus", [20, 20, 30, 30])])
        self.assertEqual(result["error_counts"]["wrong_class"], 1)
        self.assertEqual(result["error_counts"]["fn"], 1)
        self.assertEqual(len(result["events"]), 2)

    def test_localization_error(self):
        result = match_image(
            [pred("car", [0, 0, 6, 10])],
            [gt("car", [0, 0, 10, 10])])
        self.assertEqual(result["error_counts"]["localization"], 1)


if __name__ == "__main__":
    unittest.main()
