from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from mirfusion.domain.models import RepresentationArtifact, ScoreTable, Track, RetrievalFold, RetrievalPartition
from mirfusion.domain.protocols import ScoreRepository
from mirfusion.experiments import ScoreBranch, ScoreDatasetBuilder, grouped_kfold
from mirfusion.matching import CosineSimilarityMatcher
from mirfusion.storage import ParquetScoreRepository


def tracks(n_works=4):
    return tuple(Track(f"w{work}-v{version}", Path(f"{work}-{version}.wav"), f"w{work}")
                 for work in range(n_works) for version in range(2))


def branches(selected):
    result = []
    for name in ("first", "second"):
        artifacts = {
            track.track_id: RepresentationArtifact(track.track_id, name, "1", np.array([1., index + 1]),
                                                    f"config-{track.track_id}", f"audio-{track.track_id}")
            for index, track in enumerate(selected)
        }
        result.append(ScoreBranch(name, CosineSimilarityMatcher(), artifacts))
    return result


def example_table():
    selected = tracks()
    return ScoreDatasetBuilder().build("exp-test", grouped_kfold(selected, n_splits=2), branches(selected),
                                       metadata={"dataset": "synthetic", "config": {"seed": 42}})


class SplittingTest(unittest.TestCase):
    def test_deterministic_independent_of_input_order_and_disjoint_by_work(self):
        selected = tracks(8)
        folds = grouped_kfold(selected, n_splits=3, seed=17)
        reversed_folds = grouped_kfold(reversed(selected), n_splits=3, seed=17)
        self.assertEqual([f.to_dict() for f in folds], [f.to_dict() for f in reversed_folds])
        tested = Counter()
        for fold in folds:
            train = {fold.track_work_ids[item] for item in fold.train.track_ids}
            test = {fold.track_work_ids[item] for item in fold.test.track_ids}
            self.assertFalse(train & test)
            self.assertEqual(train | test, {track.work_id for track in selected})
            tested.update(test)
            for partition in (fold.train, fold.test):
                self.assertEqual(partition.gallery_size, len(partition.track_ids) - 1)
                for query in partition.track_ids:
                    self.assertTrue(any(query != candidate and fold.track_work_ids[query] == fold.track_work_ids[candidate]
                                        for candidate in partition.track_ids))
        self.assertTrue(all(count == 1 for count in tested.values()))
        self.assertNotEqual([f.test for f in folds], [f.test for f in grouped_kfold(selected, 3, 18)])

    def test_covers80_size_has_16_test_works_per_fold(self):
        for fold in grouped_kfold(tracks(80)):
            self.assertEqual(len(fold.train.track_ids), 128)
            self.assertEqual(len(fold.test.track_ids), 32)

    def test_rejects_invalid_settings_duplicate_ids_and_singletons(self):
        for kwargs in ({"n_splits": 1}, {"n_splits": True}, {"n_splits": 5}, {"seed": -1}, {"seed": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                grouped_kfold(tracks(), **kwargs)
        for selected in ((), tracks() + (tracks()[0],), tracks()[1:]):
            with self.subTest(selected=selected), self.assertRaises(ValueError):
                grouped_kfold(selected, 2)

    def test_manual_protocol_rejects_leakage_unknown_ids_and_missing_positive(self):
        assignments = {track.track_id: track.work_id for track in tracks(2)}
        for train, test in (
            (("w0-v0", "w1-v0"), ("w0-v1", "w1-v1")),
            (("w0-v0", "w0-v1"), ("w1-v0", "missing")),
            (("w0-v0",), ("w0-v1", "w1-v0", "w1-v1")),
        ):
            with self.subTest(train=train), self.assertRaises(ValueError):
                RetrievalFold(0, 42, assignments, RetrievalPartition(train), RetrievalPartition(test))
        with self.assertRaises(ValueError):
            RetrievalPartition(("a", "a"))
        with self.assertRaises(ValueError):
            RetrievalPartition("abc")

    def test_fold_serialization_and_assignment_ownership(self):
        fold = grouped_kfold(tracks(), 2)[0]
        restored = RetrievalFold.from_dict(json.loads(json.dumps(fold.to_dict())))
        self.assertEqual(fold, restored)
        with self.assertRaises(TypeError):
            fold.track_work_ids["new"] = "new"


class ScoreDatasetTest(unittest.TestCase):
    def test_complete_directed_pairs_labels_and_same_gallery_across_branches(self):
        table = example_table()
        self.assertEqual(len(table.records), 96)  # 2 folds * 2 splits * 4*3 pairs * 2 branches
        galleries = {}
        labels = Counter()
        for record in table.records:
            score = record.score
            self.assertNotEqual(score.query_id, score.candidate_id)
            self.assertEqual(record.gallery_size, 3)
            self.assertEqual(record.label, int(record.query_work_id == record.candidate_work_id))
            labels[record.label] += 1
            galleries.setdefault((record.fold_id, record.split, record.branch), set()).add((score.query_id, score.candidate_id))
        self.assertEqual(labels, {1: 32, 0: 64})
        for fold in table.folds:
            for split in ("train", "test"):
                self.assertEqual(galleries[fold.fold_id, split, "first"], galleries[fold.fold_id, split, "second"])

    def test_missing_features_duplicate_branches_and_invalid_folds_fail_before_matching(self):
        selected = tracks()
        folds = grouped_kfold(selected, 2)
        available = branches(selected)
        spy = Mock(wraps=available[0].matcher)
        spy.name = "cosine"
        available[0] = replace(available[0], matcher=spy)
        missing = dict(available[1].artifacts)
        missing.pop(next(iter(missing)))
        for candidate_branches, candidate_folds in (
            ([available[0], replace(available[1], artifacts=missing)], folds),
            ([available[0], available[0]], folds),
            (available, (folds[0], folds[0])),
        ):
            with self.subTest(branches=candidate_branches), self.assertRaises(ValueError):
                ScoreDatasetBuilder().build("exp", candidate_folds, candidate_branches)
        spy.score.assert_not_called()

    def test_rejects_wrong_artifact_or_matcher_identity(self):
        selected = tracks()
        available = branches(selected)
        wrong = dict(available[0].artifacts)
        key = next(iter(wrong))
        wrong[key] = replace(wrong[key], track_id="wrong")
        with self.assertRaises(ValueError):
            ScoreDatasetBuilder().build("exp", grouped_kfold(selected, 2), [replace(available[0], artifacts=wrong)])
        matcher = Mock()
        matcher.name = "cosine"
        matcher.score.return_value = example_table().records[0].score
        with self.assertRaises(ValueError):
            ScoreDatasetBuilder().build("exp", grouped_kfold(selected, 2), [replace(available[0], matcher=matcher)])

    def test_rejects_duplicate_missing_mislabeled_and_cross_split_scores(self):
        table = example_table()
        record = table.records[0]
        other_fold = table.folds[0]
        outsider = other_fold.test.track_ids[0]
        bad_records = (
            table.records + (record,), table.records[1:],
            (replace(record, label=1 - record.label),) + table.records[1:],
            (replace(record, query_work_id="wrong"),) + table.records[1:],
            (replace(record, gallery_size=99),) + table.records[1:],
            (replace(record, score=replace(record.score, candidate_id=outsider)),) + table.records[1:],
            (replace(record, score=replace(record.score, candidate_id=record.score.query_id)),) + table.records[1:],
        )
        for records in bad_records:
            with self.subTest(first=records[0]), self.assertRaises(ValueError):
                replace(table, records=records)

    def test_no_extraction_or_audio_access_is_required(self):
        # Os caminhos de Track não existem: geração usa exclusivamente os artefatos fornecidos.
        selected = tracks()
        available = branches(selected)
        snapshot = available[0].artifacts[selected[0].track_id].values.copy()
        ScoreDatasetBuilder().build("exp", grouped_kfold(selected, 2), available)
        np.testing.assert_array_equal(snapshot, available[0].artifacts[selected[0].track_id].values)


class ParquetScoreRepositoryTest(unittest.TestCase):
    def test_roundtrip_preserves_scores_protocol_metadata_and_types(self):
        table = example_table()
        repository: ScoreRepository = ParquetScoreRepository()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "experiment" / "scores.parquet"
            repository.save(table, path)
            restored = repository.load(path)
            self.assertEqual(table, restored)
            arrow = pq.ParquetFile(path).read()
            self.assertEqual(arrow.schema.field("raw_score").type, pa.float64())
            self.assertEqual(arrow.schema.field("higher_is_better").type, pa.bool_())
            metadata = json.loads(arrow.schema.metadata[b"mirfusion.score_table"])
            self.assertFalse(metadata["protocol"]["negative_sampling"])
            self.assertTrue(metadata["protocol"]["exclude_self"])
            self.assertEqual(len(metadata["protocol"]["folds"]), 2)

    def test_existing_experiment_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scores.parquet"
            repository = ParquetScoreRepository()
            repository.save(example_table(), path)
            before = path.read_bytes()
            with self.assertRaises(FileExistsError):
                repository.save(example_table(), path)
            self.assertEqual(path.read_bytes(), before)

    def test_failed_write_publishes_no_partial_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scores.parquet"
            with patch("mirfusion.storage.parquet_repository.pq.write_table", side_effect=OSError("disk failure")):
                with self.assertRaises(OSError):
                    ParquetScoreRepository().save(example_table(), path)
            self.assertFalse(path.exists())
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_rejects_missing_protocol_wrong_schema_version_and_incomplete_data(self):
        with tempfile.TemporaryDirectory() as directory:
            repository = ParquetScoreRepository()
            original = Path(directory) / "original.parquet"
            repository.save(example_table(), original)
            arrow = pq.ParquetFile(original).read()
            document = json.loads(arrow.schema.metadata[b"mirfusion.score_table"])
            document["schema_version"] = 999
            bad_version = arrow.replace_schema_metadata({b"mirfusion.score_table": json.dumps(document).encode()})
            for index, corrupted in enumerate((arrow.replace_schema_metadata(None), bad_version,
                                                arrow.slice(1), arrow.drop(["label"]))):
                path = Path(directory) / f"corrupt-{index}.parquet"
                pq.write_table(corrupted, path)
                with self.subTest(index=index), self.assertRaises(ValueError):
                    repository.load(path)


if __name__ == "__main__":
    unittest.main()
