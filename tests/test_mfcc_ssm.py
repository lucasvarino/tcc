from dataclasses import asdict, replace
from functools import lru_cache
from itertools import product
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.ndimage import zoom
from scipy.spatial.distance import cdist

from mirfusion.domain.models import AudioArtifact, CrossListProtocol, RepresentationArtifact
from mirfusion.experiments import ScoreBranch, ScoreDatasetBuilder
from mirfusion.evaluation import RetrievalEvaluator
from mirfusion.ranking import RankingBuilder
from mirfusion.matching import LocalAlignmentConfig, LocalAlignmentMatcher, MATCHER_REGISTRY
from mirfusion.matching.local_alignment import constrained_smith_waterman, mutual_neighbors
from mirfusion.representations import MFCCSSMConfig, MFCCSSMExtractor
from mirfusion.representations.mfcc.spectral import _compute_mfcc, _mel_filterbank
from mirfusion.representations.mfcc import MFCCConfig
from mirfusion.representations.mfcc_ssm.extractor import dense_window_mfcc
from mirfusion.representations.mfcc_ssm.shape import pack_symmetric, resized_ssm
from mirfusion.storage import CachedRepresentationMapping, NumpyRepresentationRepository


def brute_local(binary):
    @lru_cache(None)
    def path_ending(i, j):
        if i < 0 or j < 0:
            return 0.
        reward = 1. if binary[i, j] else -1.
        possibilities = [0.]
        for di, dj in ((1, 1), (2, 1), (1, 2)):
            pi, pj = i - di, j - dj
            previous = bool(binary[pi, pj]) if pi >= 0 and pj >= 0 else False
            penalty = 0 if binary[i, j] else (-.5 if previous else -.7)
            possibilities.append(path_ending(pi, pj) + reward + penalty)
        return max(possibilities)
    return max(path_ending(i, j) for i in range(len(binary)) for j in range(binary.shape[1]))


def artifact(track, values):
    return RepresentationArtifact(track, "ssm", "1", np.asarray(values), "config", "audio",
                                  {"tempo_ranges": [{"start": 0, "stop": len(values)}]})


class ShapeTest(unittest.TestCase):
    def test_sparse_resizing_equals_full_distance_image_and_bilinear_zoom(self):
        points = np.random.default_rng(42).normal(size=(31, 5))
        normalized = points - points.mean(axis=0)
        normalized /= np.linalg.norm(normalized, axis=1, keepdims=True)
        image = cdist(normalized, normalized)
        for size in (7, 31, 40):
            expected = zoom(image, size / len(points), order=1, prefilter=False)
            np.testing.assert_allclose(resized_ssm(points, size), expected, atol=3e-14)

    def test_translation_scaling_and_rotation_invariance(self):
        rng = np.random.default_rng(8)
        points = rng.normal(size=(45, 4))
        rotation = np.linalg.qr(rng.normal(size=(4, 4)))[0]
        np.testing.assert_allclose(resized_ssm(points, 10), resized_ssm(3 * points @ rotation + 12, 10), atol=2e-14)
        np.testing.assert_array_equal(resized_ssm(np.ones((10, 3)), 7), 0)

    def test_packed_triangle_preserves_frobenius_distances(self):
        a, b = [resized_ssm(np.random.default_rng(seed).normal(size=(21, 3)), 8) for seed in (1, 2)]
        self.assertAlmostEqual(np.linalg.norm(pack_symmetric(a) - pack_symmetric(b)), np.linalg.norm(a - b))

    def test_chunked_fft_mfcc_matches_direct_reference_with_global_db_clipping(self):
        # Window não potência de dois e uma região quase silenciosa exercitam
        # padding FFT e clipping global independente dos limites de lote.
        signal = np.random.default_rng(7).normal(size=9001) * 0.1
        signal[3000:6000] *= 1e-5
        window, hop = 1000, 37
        config = MFCCConfig(n_fft=1024, win_length=window, hop_length=hop, center=False)
        # Referência direta: janelas de W samples, FFT com zeros à direita.
        from mirfusion.representations.mfcc.spectral import _analysis_window, _dct_basis, _power_to_db
        frames = np.lib.stride_tricks.sliding_window_view(signal, window)[::hop]
        power = np.abs(np.fft.rfft(frames * _analysis_window(MFCCConfig(n_fft=window)), n=1024, axis=1)).T ** 2
        reference = _dct_basis(20, 128) @ _power_to_db(_mel_filterbank(config, 16000) @ power, config)
        for batch in (7, 39, 256):
            np.testing.assert_allclose(dense_window_mfcc(signal, 16000, window, hop, batch), reference, atol=1e-9, rtol=1e-11)


class LocalAlignmentTest(unittest.TestCase):
    def test_mutual_neighbors_hand_computed_and_threshold_ties(self):
        distance = np.array([[0., 4., 2.], [5., 1., 3.]])
        np.testing.assert_array_equal(mutual_neighbors(distance, .4), [[True, False, True], [False, True, False]])
        self.assertTrue(mutual_neighbors(np.zeros((3, 4)), .1).all())
        with self.assertRaises(ValueError):
            mutual_neighbors(distance, 0)

    def test_all_small_binary_matrices_match_independent_path_search(self):
        for entries in product((False, True), repeat=9):
            matrix = np.asarray(entries).reshape(3, 3)
            self.assertAlmostEqual(constrained_smith_waterman(matrix), brute_local(matrix))
        rng = np.random.default_rng(42)
        for _ in range(10):
            matrix = rng.random((9, 11)) < .3
            self.assertAlmostEqual(constrained_smith_waterman(matrix), brute_local(matrix))
            self.assertAlmostEqual(constrained_smith_waterman(matrix), constrained_smith_waterman(matrix.T))

    def test_locality_and_gap_penalty(self):
        self.assertEqual(constrained_smith_waterman(np.zeros((5, 8), dtype=bool)), 0)
        matrix = np.zeros((10, 15), dtype=bool)
        matrix[np.arange(4, 9), np.arange(7, 12)] = True
        self.assertEqual(constrained_smith_waterman(matrix), 5)
        diagonal = np.eye(11, dtype=bool)
        diagonal[5, 5] = False
        self.assertAlmostEqual(constrained_smith_waterman(diagonal), 8.5)

    def test_matcher_agrees_with_direct_float64_frobenius_csm_on_random_descriptors(self):
        rng = np.random.default_rng(4)
        first = rng.normal(size=(19, 36)).astype(np.float32)
        second = rng.normal(size=(21, 36)).astype(np.float32)
        reference_binary = mutual_neighbors(cdist(first, second), .1)
        expected = brute_local(reference_binary)
        actual = LocalAlignmentMatcher().score(artifact("q", first), artifact("c", second))
        self.assertAlmostEqual(actual.raw_score, expected)

    def test_matcher_max_over_tempo_ranges_and_guards(self):
        a = artifact("q", np.eye(6, dtype=np.float32))
        b = artifact("c", np.eye(6, dtype=np.float32))
        matcher = LocalAlignmentMatcher()
        self.assertEqual(matcher.score(a, b).raw_score, 6)
        self.assertTrue(matcher.score(a, b).higher_is_better)
        with self.assertRaises(ValueError):
            LocalAlignmentMatcher(LocalAlignmentConfig(max_cells=4)).score(a, b)
        with self.assertRaises(ValueError):
            matcher.score(a, replace(b, metadata={"tempo_ranges": [{"start": 0, "stop": 2}]}))
        repeated = artifact("c", np.concatenate([np.eye(6), np.eye(6)]))
        repeated.metadata["tempo_ranges"] = [{"start": 0, "stop": 6}, {"start": 6, "stop": 12}]
        score = matcher.score(a, repeated)
        self.assertEqual(score.raw_score, 6)
        self.assertEqual(score.metadata["tempo_combinations"], 2)
        self.assertIs(MATCHER_REGISTRY["ssm_local_alignment"], LocalAlignmentMatcher)


class ExtractorAndCacheTest(unittest.TestCase):
    def extract(self):
        config = MFCCSSMConfig(beats_per_block=2, image_size=8, windows_per_beat=8, beat_hop_length=128)
        sr = 8000
        samples = (np.sin(2 * np.pi * 220 * np.arange(sr * 3) / sr) * .1).astype(np.float32)[:, None]
        audio = AudioArtifact("track", samples, sr, Path("missing.wav"), "audio")
        with patch("librosa.onset.onset_strength", return_value=np.ones(100)), patch(
            "librosa.beat.beat_track", return_value=(np.array([120.]), np.arange(2, 90, 8))
        ):
            return MFCCSSMExtractor(config).extract(audio)

    def test_extractor_metadata_shape_duplicate_tempo_and_no_input_mutation(self):
        result = self.extract()
        self.assertEqual(result.values.shape, (9, 36))
        self.assertEqual(len(result.metadata["tempo_ranges"]), 3)
        self.assertEqual(result.metadata["tempo_ranges"][1]["duplicate_of_bias"], 60)
        self.assertEqual(result.metadata["tempo_ranges"][2]["stop"], 9)
        self.assertTrue(np.isfinite(result.values).all())
        self.assertFalse(result.values.flags.writeable)

    def test_cache_roundtrip_corruption_no_overwrite_and_byte_bounded_mapping(self):
        result = self.extract()
        with tempfile.TemporaryDirectory() as directory:
            repository = NumpyRepresentationRepository(Path(directory))
            key, other = "a" * 64, "b" * 64
            repository.save(key, result)
            restored = repository.load(key)
            np.testing.assert_array_equal(restored.values, result.values)
            self.assertEqual(restored.metadata, result.metadata)
            with self.assertRaises(FileExistsError):
                repository.save(key, result)
            repository.save(other, replace(result, track_id="other"))
            mapping = CachedRepresentationMapping({"track": key, "other": other}, repository, max_bytes=1)
            self.assertEqual(mapping["track"].track_id, "track")
            self.assertEqual(mapping["other"].track_id, "other")
            self.assertEqual(list(mapping._cache), ["other"])
            (Path(directory) / key / "values.npy").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "Checksum"):
                repository.load(key)
            with self.assertRaises(ValueError):
                repository.exists("../invalid")

    def test_new_branch_integrates_with_score_builder_cache_and_evaluation(self):
        p = CrossListProtocol(("q0", "q1"), ("c0", "c1"), {"q0": "w0", "q1": "w1", "c0": "w0", "c1": "w1"})
        artifacts = {name: artifact(name, np.eye(6)[::(-1 if name.endswith("1") else 1)]) for name in p.track_work_ids}
        with tempfile.TemporaryDirectory() as directory:
            repository = NumpyRepresentationRepository(Path(directory))
            keys = {name: str(index) * 64 for index, name in enumerate(artifacts)}
            for name, key in keys.items():
                repository.save(key, artifacts[name])
            mapping = CachedRepresentationMapping(keys, repository, max_bytes=512)
            scores = ScoreDatasetBuilder().build_cross_list("shape-e2e", p, [ScoreBranch("shape", LocalAlignmentMatcher(), mapping)])
            report = RetrievalEvaluator().evaluate(RankingBuilder().build(scores))
            self.assertEqual(len(scores.records), 4)
            self.assertEqual(report.summaries[0].metrics["recall_at_1"], 1)

    def test_checkpoint_reuses_score_and_refuses_inconsistent_identity(self):
        import json
        from unittest.mock import Mock
        from scripts.run_mfcc_ssm import CheckpointMatcher
        first, second = artifact("q", np.eye(5)), artifact("c", np.eye(5))
        base = LocalAlignmentMatcher()
        spy = Mock(wraps=base)
        spy.name, spy.config = base.name, base.config
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            matcher = CheckpointMatcher(spy, {"q": "q-key", "c": "c-key"}, root, {"version": "test"}, 10)
            original = matcher.score(first, second)
            self.assertEqual(matcher.score(first, second), original)
            self.assertEqual(matcher.hits, 1)
            self.assertEqual(spy.score.call_count, 1)
            path = next(root.glob("*.json"))
            document = json.loads(path.read_text())
            document["query_id"] = "wrong"
            path.write_text(json.dumps(document))
            with self.assertRaises(ValueError):
                matcher.score(first, second)

    def test_invalid_configs(self):
        for kwargs in ({"image_size": 1}, {"beats_per_block": True}, {"tempo_biases": (0.,)}, {"tempo_biases": (60., 60.)}):
            with self.assertRaises(ValueError):
                MFCCSSMConfig(**kwargs)
        for kwargs in ({"kappa": 0}, {"kappa": 2}, {"max_cells": True}):
            with self.assertRaises(ValueError):
                LocalAlignmentConfig(**kwargs)


if __name__ == "__main__":
    unittest.main()
