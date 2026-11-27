import copy
import unittest

from george_cv.metrics import metrics_from_probabilities
from george_cv.reproduction import compare_evaluations
from george_cv.reporting import aggregate_evaluation, cohort_table, styled_metrics


def run(scores):
    return {"labels": [0, 1], "image_ids": ["a", "b"], "protocol": "historical_overlap",
            "threshold_policy": "fixed", "models": {"Example": {
                "model_sha256": "digest", "probabilities": scores,
                "metrics": metrics_from_probabilities([0, 1], scores)}}}


class ReportingTests(unittest.TestCase):
    def test_repeat_checks_ordered_cohort_and_probability_tolerance(self):
        reference = run([0.1, 0.9])
        self.assertTrue(compare_evaluations(reference, run([0.100003, 0.9]))["Example"]["passed"])
        self.assertFalse(compare_evaluations(reference, run([0.100003, 0.9]), 1e-6)["Example"]["passed"])
        reordered = copy.deepcopy(reference)
        reordered["image_ids"].reverse()
        with self.assertRaisesRegex(ValueError, "image_ids"):
            compare_evaluations(reference, reordered)

    def test_public_report_has_cohort_and_styled_table_without_sample_ids(self):
        record = aggregate_evaluation(run([0.1, 0.9]))
        self.assertNotIn("image_ids", record)
        self.assertEqual(cohort_table(record)["Georges"].tolist(), [1])
        self.assertIn("ROC-AUC", styled_metrics(record).to_html())
