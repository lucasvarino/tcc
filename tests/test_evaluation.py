from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import pyarrow.parquet as pq

from mirfusion.domain.models import QueryRanking, ScoreRecord, SimilarityScore, Track
from mirfusion.domain.protocols import Evaluator
from mirfusion.evaluation import RetrievalEvaluator, retrieval_metrics
from mirfusion.experiments import grouped_kfold
from mirfusion.domain.models import ScoreTable
from mirfusion.ranking import RankingBuilder
from mirfusion.storage import FilesystemEvaluationRepository, ParquetScoreRepository


def ranking(labels=(0, 1, 0, 1), *, query="q", branch="feature", fold=0, split="test"):
    records = tuple(ScoreRecord(
        branch, fold, split, "work-q", "work-q" if label else f"other-{index}", label, len(labels),
        SimilarityScore(query, f"candidate-{index}", "feature", "cosine", 1.0 / (index + 1), True),
    ) for index, label in enumerate(labels))
    return QueryRanking("experiment", records)


def score_table():
    tracks = [Track(f"w{work}-v{version}", Path("missing.wav"), f"w{work}")
              for work in range(4) for version in range(2)]
    folds = grouped_kfold(tracks, n_splits=2)
    records = []
    for fold in folds:
        for split in ("train", "test"):
            ids = getattr(fold, split).track_ids
            for query in ids:
                for candidate in ids:
                    if query == candidate:
                        continue
                    positive = fold.track_work_ids[query] == fold.track_work_ids[candidate]
                    for branch, higher in (("similarity", True), ("distance", False)):
                        score = float(positive) if higher else float(not positive)
                        records.append(ScoreRecord(
                            branch, fold.fold_id, split, fold.track_work_ids[query], fold.track_work_ids[candidate],
                            int(positive), len(ids) - 1,
                            SimilarityScore(query, candidate, "feature", branch, score, higher)))
    return ScoreTable("experiment", folds, tuple(records))


class RetrievalMetricsTest(unittest.TestCase):
    def test_multiple_relevants_have_analytical_ap_rr_and_fractional_recall(self):
        metrics = retrieval_metrics([0, 1, 1, 0], ks=(1, 2, 3, 5, 10))
        self.assertAlmostEqual(metrics["ap"], (1 / 2 + 2 / 3) / 2)
        self.assertEqual(metrics["rr"], 0.5)
        self.assertEqual(metrics["recall_at_1"], 0)
        self.assertEqual(metrics["recall_at_2"], 0.5)
        self.assertEqual(metrics["recall_at_3"], 1)
        self.assertEqual(metrics["recall_at_5"], 1)
        self.assertEqual(metrics["recall_at_10"], 1)

    def test_perfect_single_and_last_relevant(self):
        for labels in ([1], [1, 1, 0]):
            result = retrieval_metrics(labels)
            self.assertEqual(result["ap"], 1)
            self.assertEqual(result["rr"], 1)
        result = retrieval_metrics([0, 0, 1])
        self.assertEqual(result["ap"], 1 / 3)
        self.assertEqual(result["rr"], 1 / 3)

    def test_rejects_undefined_or_nonbinary_relevance_and_invalid_k(self):
        for labels in ([], [0, 0], [1, 2], [1, 0.2]):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                retrieval_metrics(labels)
        for ks in ((0,), (-1,), (True,), (1.0,), (1, 1)):
            with self.subTest(ks=ks), self.assertRaises(ValueError):
                retrieval_metrics([1], ks)


class RankingTest(unittest.TestCase):
    def test_builder_handles_both_directions_and_defaults_to_test_only(self):
        table = score_table()
        rankings = RankingBuilder().build(table)
        self.assertEqual(len(rankings), 16)
        for result in rankings:
            first = result.records[0]
            self.assertEqual(first.split, "test")
            self.assertEqual(first.label, 1)
            self.assertEqual(len(result.records), 3)
            self.assertTrue(all(r.score.query_id != r.score.candidate_id for r in result.records))
        train = RankingBuilder().build(table, "train")
        self.assertTrue(all(r.records[0].split == "train" for r in train))
        with self.assertRaises(ValueError):
            RankingBuilder().build(table, "validation")

    def test_ties_use_candidate_id_and_ignore_input_order_and_labels(self):
        table = score_table()
        tied = tuple(replace(r, score=replace(r.score, raw_score=0.0)) for r in table.records)
        first = RankingBuilder().build(replace(table, records=tied))
        second = RankingBuilder().build(replace(table, records=tuple(reversed(tied))))
        self.assertEqual(first, second)
        for result in first:
            ids = [r.score.candidate_id for r in result.records]
            self.assertEqual(ids, sorted(ids))

    def test_rejects_incomplete_unordered_duplicate_and_self_rankings(self):
        valid = ranking()
        r = valid.records[0]
        bad = (
            valid.records[:-1], tuple(reversed(valid.records)),
            (r,) + valid.records[:-1],
            (replace(r, score=replace(r.score, candidate_id="q")),) + valid.records[1:],
            (replace(r, label=1),) + valid.records[1:],
            (replace(r, branch="other"),) + valid.records[1:],
        )
        for records in bad:
            with self.subTest(records=records), self.assertRaises(ValueError):
                QueryRanking("experiment", records)
        with self.assertRaises(ValueError):
            ranking((0, 0))


class RetrievalEvaluatorTest(unittest.TestCase):
    def test_full_table_baselines_have_same_queries_and_perfect_metrics(self):
        evaluator: Evaluator = RetrievalEvaluator()
        report = evaluator.evaluate(RankingBuilder().build(score_table()))
        self.assertEqual(len(report.queries), 16)
        self.assertEqual(len(report.folds), 4)
        self.assertEqual(len(report.summaries), 2)
        for summary in report.summaries:
            self.assertEqual(summary.query_count, 8)
            self.assertTrue(all(value == 1 for value in summary.metrics.values()))
        self.assertTrue(all(query.gallery_size == 3 and query.relevant_count == 1 for query in report.queries))

    def test_aggregation_is_macro_by_query_not_unweighted_fold_mean(self):
        report = RetrievalEvaluator().evaluate([
            ranking((0, 1), query="a", fold=0),
            ranking((1, 0), query="b", fold=1),
            ranking((1, 0), query="c", fold=1),
        ])
        self.assertAlmostEqual(report.summaries[0].metrics["map"], 2.5 / 3)
        self.assertAlmostEqual(report.summaries[0].metrics["recall_at_1"], 2 / 3)
        self.assertEqual([fold.query_count for fold in report.folds], [1, 2])
        self.assertEqual([fold.metrics["map"] for fold in report.folds], [0.5, 1])

    def test_train_and_test_metrics_remain_separate(self):
        report = RetrievalEvaluator().evaluate([ranking((1, 0), split="train"), ranking((0, 1), split="test")])
        self.assertEqual({s.split: s.metrics["map"] for s in report.summaries}, {"train": 1, "test": 0.5})

    def test_rejects_empty_duplicate_mixed_experiments_or_incomparable_branches(self):
        first = ranking()
        other = ranking(branch="other")
        changed_records = tuple(replace(r, score=replace(r.score, candidate_id="different"))
                                if index == 0 else r for index, r in enumerate(other.records))
        different_gallery = replace(other, records=changed_records)
        for rankings in (
            [], [first, first], [first, replace(other, experiment_id="other")],
            [first, ranking(branch="other", query="missing")], [first, different_gallery],
        ):
            with self.subTest(rankings=rankings), self.assertRaises(ValueError):
                RetrievalEvaluator().evaluate(rankings)


class EvaluationPersistenceTest(unittest.TestCase):
    def test_parquet_source_to_report_preserves_rankings_queries_and_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "scores.parquet"
            ParquetScoreRepository().save(score_table(), source)
            report = RetrievalEvaluator().evaluate(RankingBuilder().build(ParquetScoreRepository().load(source)))
            target = root / "evaluation"
            provenance = {"source_scores": str(source), "folds": [f.to_dict() for f in score_table().folds]}
            FilesystemEvaluationRepository().save(report, target, provenance)
            document = json.loads((target / "metrics.json").read_text())
            rows = pq.ParquetFile(target / "rankings.parquet").read()
            self.assertEqual(len(rows), 48)
            self.assertEqual(len(document["queries"]), 16)
            self.assertEqual(document["provenance"], provenance)
            self.assertEqual(document["metadata"]["tie_break"], "candidate_id_ascending")
            actual = [(r["branch"], r["query_id"], r["rank"], r["candidate_id"], r["raw_score"], r["label"])
                      for r in rows.to_pylist()]
            expected = [(r.branch, r.score.query_id, rank, r.score.candidate_id, r.score.raw_score, r.label)
                        for ranking in report.rankings for rank, r in enumerate(ranking.records, 1)]
            self.assertEqual(actual, expected)
            before = (target / "metrics.json").read_bytes()
            with self.assertRaises(FileExistsError):
                FilesystemEvaluationRepository().save(report, target, provenance)
            self.assertEqual((target / "metrics.json").read_bytes(), before)

    def test_cli_defaults_to_test_and_records_source_checksum(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "scores.parquet"
            ParquetScoreRepository().save(score_table(), source)
            target = root / "evaluation"
            script = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_scores.py"
            command = [sys.executable, str(script), str(source), "--output", str(target)]
            completed = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            document = json.loads((target / "metrics.json").read_text())
            self.assertTrue(all(query["split"] == "test" for query in document["queries"]))
            self.assertEqual(document["provenance"]["source_scores_sha256"],
                             hashlib.sha256(source.read_bytes()).hexdigest())
            rejected = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("já existe", rejected.stderr)

    def test_failed_write_cleans_up_only_new_output_directory(self):
        report = RetrievalEvaluator().evaluate([ranking()])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            existing = root / "keep.txt"
            existing.write_text("keep")
            target = root / "evaluation"
            with patch("mirfusion.storage.evaluation_repository.pq.write_table", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    FilesystemEvaluationRepository().save(report, target, {})
            self.assertFalse(target.exists())
            self.assertEqual(existing.read_text(), "keep")


if __name__ == "__main__":
    unittest.main()
