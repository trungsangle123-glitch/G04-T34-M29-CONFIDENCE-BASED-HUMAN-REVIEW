import unittest

from m29_algorithm.calibration import apply_temperature, calibration_metrics, fit_temperature


class CalibrationTests(unittest.TestCase):
    def test_temperature_reduces_nll_on_overconfident_mixed_sample(self):
        scores = [0.95, 0.90, 0.80, 0.20, 0.10, 0.05]
        labels = [1, 0, 0, 1, 0, 0]
        fitted = fit_temperature(scores, labels)
        self.assertGreater(fitted["temperature"], 0)
        self.assertLessEqual(fitted["nll_after"], fitted["nll_before"])

    def test_global_transform_is_monotonic(self):
        scores = [0.03, 0.2, 0.5, 0.7, 0.98]
        calibrated = [apply_temperature(score, 2.3) for score in scores]
        self.assertEqual(sorted(range(len(scores)), key=scores.__getitem__),
                         sorted(range(len(calibrated)), key=calibrated.__getitem__))

    def test_calibration_bins_account_for_all_rows(self):
        metrics = calibration_metrics([0.1, 0.6, 0.9], [0, 1, 1], bins=10)
        self.assertEqual(sum(row["count"] for row in metrics["bins"]), 3)
        self.assertLessEqual(metrics["ece"], 1)


if __name__ == "__main__":
    unittest.main()
