import importlib.util
from pathlib import Path
import unittest


path = Path(__file__).resolve().parents[1] / "scripts/report_combinations.py"
spec = importlib.util.spec_from_file_location("report_combinations", path)
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


class PairedComparisonTest(unittest.TestCase):
    def queries(self, value):
        return [{"fold_id": work % 2, "query_id": f"w{work}v{version}", "work_id": f"w{work}",
                 "metrics": {"ap": value}} for work in range(4) for version in range(2)]

    def test_constant_work_effect_has_exact_interval_and_keeps_pairs_together(self):
        result = report.paired_by_work(self.queries(1), self.queries(0), "ap")
        self.assertEqual(result["delta"], 1)
        self.assertEqual(result["bootstrap_95_interval"], [1, 1])
        self.assertEqual(result["works"], 4)
        self.assertEqual(result["query_count"], 8)
        self.assertEqual(result["work_wins"], 4)

    def test_identical_scores_have_zero_effect_and_reordering_is_safe(self):
        result = report.paired_by_work(self.queries(.4), list(reversed(self.queries(.4))), "ap")
        self.assertEqual(result["delta"], 0)
        self.assertEqual(result["bootstrap_95_interval"], [0, 0])
        self.assertEqual(result["work_ties"], 4)

    def test_missing_queries_and_inconsistent_work_ids_are_rejected(self):
        with self.assertRaises(ValueError):
            report.paired_by_work(self.queries(1), self.queries(0)[:-1], "ap")
        other = self.queries(0)
        other[0]["work_id"] = "different"
        with self.assertRaises(ValueError):
            report.paired_by_work(self.queries(1), other, "ap")


if __name__ == "__main__":
    unittest.main()
