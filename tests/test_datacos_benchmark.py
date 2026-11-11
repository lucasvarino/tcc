"""Controles do benchmark externo, opcionais quando PyTorch não está instalado."""

import importlib.util
from pathlib import Path
import unittest

import numpy as np

HAS_TORCH = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("h5py") is not None
if HAS_TORCH:
    spec = importlib.util.spec_from_file_location("benchmark_move_datacos", Path(__file__).resolve().parents[1] / "scripts/benchmark_move_datacos.py")
    benchmark = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(benchmark)


@unittest.skipUnless(HAS_TORCH, "Requer dependências opcionais neural")
class DaTacosBenchmarkTest(unittest.TestCase):
    def test_distractors_are_candidates_but_not_queries_and_self_is_excluded(self):
        vectors = np.array([[0.], [.1], [5.], [5.1], [.05]], dtype=np.float32)
        result = benchmark.evaluate_embeddings(vectors, ["a", "a", "b", "b", "noise"], block_size=2)
        self.assertEqual(result["query_count"], 4)
        self.assertEqual(result["candidate_count"], 5)
        self.assertEqual(result["metrics"]["map"], .75)
        self.assertEqual(result["metrics"]["mr1"], 1.5)
        self.assertEqual(result["metrics"]["recall_at_1"], .5)
        self.assertEqual(result["metrics"]["mt_at_10"], 1.)

    def test_ap_with_multiple_relevant_candidates_matches_manual_ranks(self):
        vectors = np.array([[0.], [1.], [3.2], [2.1]], dtype=np.float32)
        # Três versões e um distrator; ranks relevantes [1,3], [1,3], [2,3].
        result = benchmark.evaluate_embeddings(vectors, ["a", "a", "a", "noise"], block_size=1)
        expected = ((1 + 2/3)/2 + (1 + 2/3)/2 + (.5 + 2/3)/2)/3
        self.assertAlmostEqual(result["metrics"]["map"], expected)
        self.assertEqual(result["query_count"], 3)


if __name__ == "__main__":
    unittest.main()
