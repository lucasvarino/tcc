from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from scipy.io import savemat
import pyarrow.parquet as pq

from mirfusion.domain.models import CrossListProtocol, RepresentationArtifact, ScoreTable
from mirfusion.evaluation import RetrievalEvaluator
from mirfusion.experiments import ScoreBranch, ScoreDatasetBuilder
from mirfusion.matching import CosineSimilarityMatcher
from mirfusion.ranking import RankingBuilder
from mirfusion.storage import ParquetScoreRepository
from mirfusion.storage.labrosa_reference import LabrosaMatrixImporter


def protocol(direction="list1_to_list2"):
    queries = tuple(f"w{i}/q.mp3" for i in range(3))
    candidates = tuple(f"w{i}/c.mp3" for i in range(3))
    assignments = {item: item.split("/")[0] for item in queries + candidates}
    if direction == "list2_to_list1":
        queries, candidates = candidates, queries
    return CrossListProtocol(queries, candidates, assignments, direction)


def table():
    p = protocol()
    branches = []
    for branch in ("first", "second"):
        artifacts = {item: RepresentationArtifact(item, "feature", "1", np.eye(3)[int(work[1:])],
                                                  "config", "audio") for item, work in p.track_work_ids.items()}
        branches.append(ScoreBranch(branch, CosineSimilarityMatcher(), artifacts))
    return ScoreDatasetBuilder().build_cross_list("cross-list", p, branches)


def matlab_document():
    p = protocol()
    return {"l1": np.array(["/old/features/" + str(Path(item).with_suffix(".mat")) for item in p.query_ids], dtype=object),
            "l2": np.array(["/old/features/" + str(Path(item).with_suffix(".mat")) for item in p.candidate_ids], dtype=object),
            "R": np.array([[9., 2., 3.], [1., 8., 4.], [5., 6., 7.]])}


class CrossListProtocolTest(unittest.TestCase):
    def test_preserves_list_order_and_roundtrips_both_directions(self):
        for direction in ("list1_to_list2", "list2_to_list1"):
            p = protocol(direction)
            self.assertEqual(p, CrossListProtocol.from_dict(json.loads(json.dumps(p.to_dict()))))
            self.assertFalse(p.to_dict()["training"])
            with self.assertRaises(TypeError):
                p.track_work_ids["other"] = "other"

    def test_rejects_overlap_duplicates_missing_work_and_misaligned_pairs(self):
        p = protocol()
        bad = ({"query_ids": p.candidate_ids}, {"query_ids": (p.query_ids[0],) * 3},
               {"candidate_ids": p.candidate_ids[::-1]}, {"candidate_ids": p.candidate_ids[:-1]},
               {"direction": "random"}, {"query_ids": "abc"})
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                replace(p, **kwargs)

    def test_rejects_serialized_training_or_fake_fold(self):
        for key, value in (("training", True), ("evaluation_unit_id", 1), ("evaluation_unit_id", False)):
            document = protocol().to_dict()
            document[key] = value
            with self.assertRaises(ValueError):
                CrossListProtocol.from_dict(document)


class CrossListScoresTest(unittest.TestCase):
    def test_complete_cross_product_has_no_training_and_uses_all_candidates(self):
        scores = table()
        self.assertEqual(len(scores.records), 18)
        self.assertEqual(scores.folds, ())
        self.assertTrue(all(record.split == "test" and record.gallery_size == 3 for record in scores.records))
        for record in scores.records:
            self.assertIn(record.score.query_id, scores.cross_list.query_ids)
            self.assertIn(record.score.candidate_id, scores.cross_list.candidate_ids)
        report = RetrievalEvaluator().evaluate(RankingBuilder().build(scores))
        self.assertEqual(len(report.queries), 6)
        self.assertTrue(all(s.metrics["map"] == 1 for s in report.summaries))
        with self.assertRaisesRegex(ValueError, "treino"):
            RankingBuilder().build(scores, split="train")

    def test_rejects_missing_duplicate_reversed_training_and_wrong_gallery_records(self):
        scores = table()
        first = scores.records[0]
        invalid = (
            scores.records[:-1], scores.records + (first,),
            (replace(first, split="train"),) + scores.records[1:],
            (replace(first, gallery_size=2),) + scores.records[1:],
            (replace(first, score=replace(first.score, query_id=first.score.candidate_id,
                                         candidate_id=first.score.query_id)),) + scores.records[1:],
        )
        for records in invalid:
            with self.subTest(records=records), self.assertRaises(ValueError):
                replace(scores, records=records)
        with self.assertRaises(ValueError):
            replace(scores, cross_list=None)

    def test_missing_artifacts_and_duplicate_branches_fail_before_matching(self):
        p = protocol()
        matcher = CosineSimilarityMatcher()
        for branches in ([], [ScoreBranch("missing", matcher, {})],
                         [ScoreBranch("duplicate", matcher, {}), ScoreBranch("duplicate", matcher, {})]):
            with self.subTest(branches=branches), self.assertRaises(ValueError):
                ScoreDatasetBuilder().build_cross_list("exp", p, branches)

    def test_parquet_v2_roundtrip_rejects_corrupted_protocol_and_supports_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "scores.parquet"
            repository = ParquetScoreRepository()
            repository.save(table(), path)
            self.assertEqual(repository.load(path), table())
            arrow = pq.ParquetFile(path).read()
            document = json.loads(arrow.schema.metadata[b"mirfusion.score_table"])
            self.assertEqual(document["schema_version"], 2)
            document["protocol"]["candidate_ids"].reverse()
            bad = arrow.replace_schema_metadata({b"mirfusion.score_table": json.dumps(document).encode()})
            pq.write_table(bad, root / "bad.parquet")
            with self.assertRaises(ValueError):
                repository.load(root / "bad.parquet")
            script = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_scores.py"
            output = root / "evaluation"
            run = subprocess.run([sys.executable, str(script), str(path), "--output", str(output)],
                                 capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            report = json.loads((output / "metrics.json").read_text())
            self.assertEqual(report["provenance"]["folds"], [])
            self.assertEqual(report["metadata"]["protocol"]["direction"], "list1_to_list2")
            self.assertIn("no_cross_validation", report["metadata"]["fold_id_semantics"])


class LabrosaMatrixTest(unittest.TestCase):
    def test_import_preserves_nonsymmetric_matrix_orientation_in_both_directions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reference.mat"
            savemat(path, matlab_document())
            importer = LabrosaMatrixImporter()
            for direction in ("list1_to_list2", "list2_to_list1"):
                p = protocol(direction)
                scores = importer.load(path, p, "reference")
                rows = {(r.score.query_id, r.score.candidate_id): r.score.raw_score for r in scores.records}
                expected = matlab_document()["R"] if direction == "list1_to_list2" else matlab_document()["R"].T
                for i, query in enumerate(p.query_ids):
                    for j, candidate in enumerate(p.candidate_ids):
                        self.assertEqual(rows[query, candidate], expected[i, j])
                self.assertFalse(scores.metadata["reference_import"]["source_execution_verified"])
                self.assertFalse(scores.metadata["reference_import"]["audio_checksums_verified"])

    def test_historical_directory_mismatch_is_reported_and_never_repaired(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reference.mat"
            document = matlab_document()
            document["l2"][0] = "/old/features/w1/c.mat"
            savemat(path, document)
            audit = LabrosaMatrixImporter().audit(path, protocol())
            self.assertFalse(audit["lists_match"])
            self.assertTrue(any(item.get("position_1_based") == 1 for item in audit["mismatches"]))
            with self.assertRaisesRegex(ValueError, "recusada"):
                LabrosaMatrixImporter().load(path, protocol(), "reference")

    def test_single_pair_survives_matlab_dimension_squeezing(self):
        p = CrossListProtocol(("w/q.mp3",), ("w/c.mp3",), {"w/q.mp3": "w", "w/c.mp3": "w"})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "single.mat"
            savemat(path, {"R": np.array([[0.7]]), "l1": np.array(["w/q.mat"], dtype=object),
                           "l2": np.array(["w/c.mat"], dtype=object)})
            result = LabrosaMatrixImporter().load(path, p, "single")
            self.assertEqual(len(result.records), 1)
            self.assertEqual(result.records[0].score.raw_score, 0.7)

    def test_rejects_nonfinite_complex_wrong_shape_or_missing_lists(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.mat"
            for change in ({"R": np.zeros((2, 3))}, {"R": np.full((3, 3), np.nan)},
                           {"R": np.eye(3, dtype=complex)}, {"l1": np.array([3, 4, 5])}):
                document = {**matlab_document(), **change}
                savemat(path, document)
                with self.subTest(change=change), self.assertRaises(ValueError):
                    LabrosaMatrixImporter().load(path, protocol(), "reference")
            savemat(path, {"R": np.eye(3)})
            with self.assertRaises(ValueError):
                LabrosaMatrixImporter().audit(path, protocol())


if __name__ == "__main__":
    unittest.main()
