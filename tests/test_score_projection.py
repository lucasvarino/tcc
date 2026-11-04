from dataclasses import replace
from pathlib import Path
import unittest

from mirfusion.domain.models import ScoreTable, Track
from mirfusion.experiments import grouped_kfold
from mirfusion.experiments.score_projection import project_frozen_scores
from test_evaluation import score_table


class FrozenScoreProjectionTest(unittest.TestCase):
    def selection(self, source):
        ids = source.folds[0].train.track_ids
        tracks = [Track(track_id, Path('missing'), source.folds[0].track_work_ids[track_id]) for track_id in ids]
        return grouped_kfold(tracks, n_splits=2, seed=17)

    def test_reindexes_directed_scores_and_gallery_without_fitting(self):
        source = score_table()
        folds = self.selection(source)
        result = project_frozen_scores(source, folds, ["distance"], "projected")
        self.assertEqual(result.folds, folds)
        self.assertEqual(len(result.records), 8)
        for record in result.records:
            self.assertEqual(record.gallery_size, 1)
            self.assertEqual(record.label, 1)
            self.assertEqual(record.score.raw_score, 0)
            self.assertFalse(record.score.higher_is_better)

    def test_rejects_pairs_that_were_never_scored(self):
        source = score_table()
        with self.assertRaisesRegex(ValueError, "ausente"):
            project_frozen_scores(source, self.selection(source), ["missing"], "bad")

    def test_rejects_scores_that_change_by_fold(self):
        source = score_table()
        first = source.records[0]
        # O mesmo par está no treino de um fold e no teste do outro.
        repeated = next(record for record in source.records if record.fold_id != first.fold_id
                        and record.branch == first.branch and record.score == first.score)
        changed = replace(repeated, score=replace(repeated.score, raw_score=99))
        corrupted = replace(source, records=tuple(changed if r is repeated else r for r in source.records))
        assignments = source.folds[0].track_work_ids
        ids = source.folds[0].train.track_ids if first.score.query_id in source.folds[0].train.track_ids else source.folds[0].test.track_ids
        folds = grouped_kfold([Track(track_id, Path('missing'), assignments[track_id]) for track_id in ids], 2)
        with self.assertRaisesRegex(ValueError, "variam"):
            project_frozen_scores(corrupted, folds, [first.branch], "bad")

    def test_rejects_fusion_scores_for_repartition(self):
        source = score_table()
        records = tuple(replace(record, branch="fusion:mean", score=replace(record.score, representation="score_fusion"))
                        for record in source.records if record.branch == "distance")
        source = ScoreTable("fused", source.folds, records)
        with self.assertRaisesRegex(ValueError, "fusão"):
            project_frozen_scores(source, self.selection(source), ["fusion:mean"], "bad")


if __name__ == "__main__":
    unittest.main()
