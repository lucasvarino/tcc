from dataclasses import asdict
import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np

from mirfusion.domain.models import RepresentationArtifact, Track
from mirfusion.experiments import ScoreBranch, ScoreDatasetBuilder, grouped_kfold
from mirfusion.matching import CosineSimilarityMatcher, CosineConfig
from mirfusion.orchestration.checkpoints import CheckpointMatcher
from mirfusion.orchestration.score_warmup import warm_score_cache


class ScoreWarmupTest(unittest.TestCase):
    def test_processes_and_sequential_execution_produce_identical_directed_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            tracks = [Track(f"w{work}v{version}", Path("unused"), f"w{work}") for work in range(4) for version in range(2)]
            folds = grouped_kfold(tracks, 2)
            artifacts = {track.track_id: RepresentationArtifact(track.track_id, "fake", "1", np.array([index + 1., 2.]),
                                                               "config", "audio", {}) for index, track in enumerate(tracks)}
            keys = {key: hashlib.sha256(key.encode()).hexdigest() for key in artifacts}
            config = CosineConfig()
            branches = []
            for name in ("sequential", "parallel"):
                checkpoint = CheckpointMatcher(CosineSimilarityMatcher(config), keys, Path(directory) / name,
                                                {"name": "cosine", "configuration": asdict(config)}, 3)
                branches.append(ScoreBranch("feature", checkpoint, artifacts))
            first = warm_score_cache([branches[0]], folds, 1)
            second = warm_score_cache([branches[1]], folds, 2)
            self.assertEqual(first["new_scores"], 24)
            self.assertEqual(second["new_scores"], 24)
            tables = [ScoreDatasetBuilder().build("test", folds, [branch]) for branch in branches]
            self.assertEqual(tables[0].records, tables[1].records)
            loaded = ScoreDatasetBuilder().build_from_scores("test", folds, {"feature": branches[1].matcher.load_score})
            self.assertEqual(loaded.records, tables[0].records)
            self.assertEqual(loaded.folds, tables[0].folds)
            self.assertEqual(warm_score_cache([branches[1]], folds, 2)["new_scores"], 0)
            with self.assertRaises(ValueError):
                warm_score_cache([branches[0]], folds, 0)


if __name__ == "__main__":
    unittest.main()
