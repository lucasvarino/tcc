from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from mirfusion.domain.models import AudioArtifact, CrossListProtocol, RepresentationArtifact
from mirfusion.evaluation import RetrievalEvaluator
from mirfusion.experiments import ScoreBranch, ScoreDatasetBuilder
from mirfusion.matching import ChromaAlignmentConfig, ChromaAlignmentMatcher, MATCHER_REGISTRY
from mirfusion.matching.chroma_alignment import optimal_transposition
from mirfusion.ranking import RankingBuilder
from mirfusion.representations import BeatChromaConfig, BeatChromaExtractor
from mirfusion.representations.beat_chroma.extractor import interval_means, stack_beats


def tonal_artifact(track, sequence, shift=0):
    values = np.roll(np.eye(12)[sequence], shift, axis=1).astype(np.float32)
    return RepresentationArtifact(track, "beat_chroma_cqt", "1", values, "config", "audio", {
        "block_shape": [1, 12], "global_chroma": values.mean(axis=0).tolist(),
        "tempo_ranges": [{"start": 0, "stop": len(values)}], "axes": ["block", "stacked_time_pitch"]})


MELODY = [0, 2, 0, 4, 7, 0, 9, 11, 0, 5, 1, 0, 8, 6, 3, 0, 10]


class BeatPoolingTest(unittest.TestCase):
    def test_fractional_pooling_conserves_integral(self):
        values = np.tile(np.array([0., 2., 4., 6.]), (12, 1))
        boundaries = np.array([0., 1.5, 2.25, 4.])
        actual = interval_means(values, boundaries)
        reference = np.array([1 / 1.5, 2. / .75, 9. / 1.75])
        np.testing.assert_allclose(actual[:, 0], reference)
        self.assertAlmostEqual(float(np.dot(actual[:, 0], np.diff(boundaries))), float(values[0].sum()))

    def test_delay_blocks_keep_pitch_and_time_axes_and_beat_stride(self):
        frames = np.arange(8 * 12).reshape(8, 12)
        blocks = stack_beats(frames, beats_per_block=2, frames_per_beat=2)
        self.assertEqual(blocks.shape, (3, 48))
        np.testing.assert_array_equal(blocks[0].reshape(4, 12), frames[:4])
        np.testing.assert_array_equal(blocks[1].reshape(4, 12), frames[2:6])
        np.testing.assert_array_equal(blocks[-1].reshape(4, 12), frames[4:8])

    def test_invalid_intervals_are_rejected(self):
        for boundaries in ([0, 0, 1], [-1, 2], [0, 5], [0, np.nan]):
            with self.subTest(boundaries=boundaries), self.assertRaises(ValueError):
                interval_means(np.ones((12, 4)), np.asarray(boundaries))


class ChromaMatcherTest(unittest.TestCase):
    def test_pitch_shift_recovery_and_temporal_order(self):
        query = tonal_artifact("q", MELODY)
        candidate = tonal_artifact("c", MELODY, shift=5)
        matcher = ChromaAlignmentMatcher()
        self.assertEqual(optimal_transposition(np.asarray(query.metadata["global_chroma"]),
                                              np.asarray(candidate.metadata["global_chroma"])), 7)
        score = matcher.score(query, candidate)
        self.assertEqual(score.metadata["candidate_pitch_shift"], 7)
        self.assertEqual(score.raw_score, len(MELODY))
        no_shift = ChromaAlignmentMatcher(ChromaAlignmentConfig(transpose=False)).score(query, candidate)
        self.assertLess(no_shift.raw_score, score.raw_score)
        reverse = matcher.score(query, tonal_artifact("reverse", MELODY[::-1]))
        self.assertLess(reverse.raw_score, score.raw_score)

    def test_global_oti_ties_are_deterministic_and_silent_blocks_cannot_match(self):
        self.assertEqual(optimal_transposition(np.ones(12), np.ones(12)), 0)
        silent = tonal_artifact("silent", MELODY)
        silent = replace(silent, values=np.zeros_like(silent.values))
        score = ChromaAlignmentMatcher().score(tonal_artifact("q", MELODY), silent)
        self.assertEqual(score.raw_score, 0)
        with self.assertRaises(ValueError):
            optimal_transposition(np.zeros(12), np.ones(12))

    def test_guards_and_registry(self):
        q, c = tonal_artifact("q", MELODY), tonal_artifact("c", MELODY)
        with self.assertRaises(ValueError):
            ChromaAlignmentMatcher(ChromaAlignmentConfig(max_cells=2)).score(q, c)
        with self.assertRaises(ValueError):
            ChromaAlignmentMatcher().score(q, replace(c, metadata={**c.metadata, "block_shape": [2, 12]}))
        with self.assertRaises(ValueError):
            ChromaAlignmentMatcher().score(q, replace(c, metadata={**c.metadata, "tempo_ranges": [{"start": 0, "stop": 2}]}))
        self.assertIs(MATCHER_REGISTRY["chroma_local_alignment"], ChromaAlignmentMatcher)

    def test_same_queries_and_galleries_work_through_existing_pipeline(self):
        p = CrossListProtocol(("q0", "q1"), ("c0", "c1"), {"q0": "w0", "c0": "w0", "q1": "w1", "c1": "w1"})
        artifacts = {"q0": tonal_artifact("q0", MELODY), "c0": tonal_artifact("c0", MELODY, 5),
                     "q1": tonal_artifact("q1", MELODY[::-1]), "c1": tonal_artifact("c1", MELODY[::-1], 7)}
        table = ScoreDatasetBuilder().build_cross_list("tonal-test", p, [ScoreBranch("tonal", ChromaAlignmentMatcher(), artifacts)])
        report = RetrievalEvaluator().evaluate(RankingBuilder().build(table))
        self.assertEqual(report.summaries[0].metrics["recall_at_1"], 1)


class BeatChromaExtractorTest(unittest.TestCase):
    def test_shapes_provenance_and_duplicate_tempo_levels(self):
        samples = np.ones((8000, 1), dtype=np.float32) * .1
        audio = AudioArtifact("track", samples, 8000, Path("missing.wav"), "audio")
        raw = RepresentationArtifact("track", "chroma_cqt", "1", np.random.default_rng(4).random((12, 128)),
                                     "source-chroma", "audio")
        config = BeatChromaConfig(beats_per_block=2)
        with patch("mirfusion.representations.beat_chroma.extractor.ChromaExtractor.extract", return_value=raw), patch(
            "librosa.onset.onset_strength", return_value=np.ones(128)
        ), patch("librosa.beat.beat_track", return_value=(np.array([120.]), np.arange(0, 65, 8))):
            artifact = BeatChromaExtractor(config).extract(audio)
        self.assertEqual(artifact.values.shape, (7, 48))
        self.assertEqual(artifact.metadata["block_shape"], [4, 12])
        self.assertEqual(artifact.metadata["tempo_ranges"][1]["duplicate_of_bias"], 60)
        np.testing.assert_allclose(artifact.metadata["global_chroma"], raw.values.mean(axis=1))
        self.assertFalse(artifact.values.flags.writeable)
        np.testing.assert_array_equal(audio.samples, samples)

    def test_invalid_configs(self):
        for kwargs in ({"beats_per_block": 0}, {"frames_per_beat": True}, {"tempo_biases": (60, 60)}):
            with self.assertRaises(ValueError):
                BeatChromaConfig(**kwargs)
        for kwargs in ({"kappa": 0}, {"transpose": "yes"}):
            with self.assertRaises(ValueError):
                ChromaAlignmentConfig(**kwargs)


if __name__ == "__main__":
    unittest.main()
