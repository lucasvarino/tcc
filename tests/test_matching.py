from dataclasses import replace
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from mirfusion.domain.models import AudioArtifact, RepresentationArtifact
from mirfusion.domain.protocols import Matcher
from mirfusion.matching import (
    CosineConfig, CosineSimilarityMatcher, DTWConfig, DTWMatcher, MATCHER_REGISTRY,
)
from mirfusion.representations import ChromaExtractor, MFCCExtractor


def artifact(values, track_id="q", **overrides) -> RepresentationArtifact:
    fields = dict(track_id=track_id, representation_name="test", representation_version="1",
                  values=np.asarray(values), extractor_config_hash=f"hash-{track_id}",
                  audio_checksum=f"audio-{track_id}")
    fields.update(overrides)
    return RepresentationArtifact(**fields)


class CosineTest(unittest.TestCase):
    def test_known_angles_and_gain_invariance(self) -> None:
        matcher: Matcher = CosineSimilarityMatcher()
        for candidate, expected in (([1, 0], 1), ([0, 1], 0), ([-1, 0], -1), ([4, 4], 2**-0.5)):
            with self.subTest(candidate=candidate):
                score = matcher.score(artifact([1, 0]), artifact(candidate, "c"))
                self.assertAlmostEqual(score.raw_score, expected)
                self.assertTrue(score.higher_is_better)
                self.assertEqual((score.query_id, score.candidate_id), ("q", "c"))
                self.assertEqual(score.matcher, "cosine")

    def test_extreme_finite_scales_do_not_overflow_or_underflow(self) -> None:
        for scale in (1e308, 1e-300):
            with self.subTest(scale=scale):
                score = CosineSimilarityMatcher().score(artifact([scale, scale]), artifact([1, 1], "c"))
                self.assertAlmostEqual(score.raw_score, 1)

    def test_mean_pooling_handles_variable_lengths_and_both_axis_layouts(self) -> None:
        query = np.array([[1, 3], [3, 1]])
        candidate = np.array([[2, 2, 2], [2, 2, 2]])
        for axis in (0, 1):
            matcher = CosineSimilarityMatcher(CosineConfig(pooling="mean", time_axis=axis))
            q, c = (query.T, candidate.T) if axis == 0 else (query, candidate)
            score = matcher.score(artifact(q), artifact(c, "c"))
            self.assertAlmostEqual(score.raw_score, 1)
            self.assertEqual(score.metadata["configuration"]["pooling"], "mean")

    def test_zero_vectors_and_cancelled_temporal_means_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "nulo"):
            CosineSimilarityMatcher().score(artifact([0, 0]), artifact([1, 0]))
        with self.assertRaisesRegex(ValueError, "pooling"):
            CosineSimilarityMatcher(CosineConfig(pooling="mean")).score(
                artifact([[1, -1], [2, -2]]), artifact([[1], [1]]))

    def test_rejects_implicit_flattening_and_incompatible_dimensions(self) -> None:
        for q, c in (([[1, 2]], [[1, 2]]), ([1, 2], [1, 2, 3])):
            with self.subTest(q=q), self.assertRaises(ValueError):
                CosineSimilarityMatcher().score(artifact(q), artifact(c))
        with self.assertRaises(ValueError):
            CosineSimilarityMatcher(CosineConfig(pooling="mean")).score(artifact([1]), artifact([1]))


class DTWTest(unittest.TestCase):
    def test_repeated_frames_align_at_zero_cost(self) -> None:
        q, c = artifact([[0, 1, 2]]), artifact([[0, 0, 1, 1, 2]], "c")
        score = DTWMatcher().score(q, c)
        self.assertEqual(score.raw_score, 0)
        self.assertFalse(score.higher_is_better)
        self.assertEqual(score.metadata["path_length"], 5)
        self.assertEqual(score.metadata["query_frames"], 3)
        self.assertEqual(score.metadata["candidate_frames"], 5)

    def test_analytical_cost_and_path_length_normalization(self) -> None:
        # Distância 5 em cada par de frames (triângulo 3-4-5).
        q, c = artifact([[0, 0], [0, 0]]), artifact([[3, 3], [4, 4]], "c")
        raw = DTWMatcher(DTWConfig(normalization="none")).score(q, c)
        normalized = DTWMatcher().score(q, c)
        self.assertEqual(raw.raw_score, 10)
        self.assertEqual(normalized.raw_score, 5)
        self.assertEqual(normalized.metadata["total_cost"], 10)
        self.assertEqual(normalized.metadata["path_length"], 2)

    def test_cost_matches_exhaustive_enumeration_on_tiny_sequences(self) -> None:
        rng = np.random.default_rng(5)

        def all_costs(costs, i=0, j=0):
            if (i, j) == (costs.shape[0] - 1, costs.shape[1] - 1):
                return [costs[i, j]]
            return [costs[i, j] + tail for di, dj in ((1, 1), (1, 0), (0, 1))
                    if i + di < costs.shape[0] and j + dj < costs.shape[1]
                    for tail in all_costs(costs, i + di, j + dj)]

        for n, m in ((1, 1), (1, 3), (3, 1), (3, 4), (4, 3)):
            q, c = rng.normal(size=(2, n)), rng.normal(size=(2, m))
            costs = np.sqrt(((q[:, :, None] - c[:, None, :]) ** 2).sum(axis=0))
            score = DTWMatcher(DTWConfig(normalization="none")).score(artifact(q), artifact(c, "c"))
            self.assertAlmostEqual(score.raw_score, min(all_costs(costs)))
            reverse = DTWMatcher(DTWConfig(normalization="none")).score(artifact(c), artifact(q, "c"))
            self.assertAlmostEqual(score.raw_score, reverse.raw_score)

    def test_axis_configuration_matches_transposed_sequences(self) -> None:
        q, c = np.array([[0, 1, 2], [2, 3, 4]]), np.array([[1, 2], [2, 4]])
        first = DTWMatcher().score(artifact(q), artifact(c))
        second = DTWMatcher(DTWConfig(time_axis=0)).score(artifact(q.T), artifact(c.T))
        self.assertEqual(first.raw_score, second.raw_score)

    def test_invalid_shapes_and_feature_dimensions_are_rejected(self) -> None:
        for q, c in (([1, 2], [1, 2]), ([[1, 2]], [[1], [2]]), ([[[1]]], [[[1]]])):
            with self.subTest(q=q), self.assertRaises(ValueError):
                DTWMatcher().score(artifact(q), artifact(c))

    def test_resource_limit_fails_before_backend_allocation(self) -> None:
        with patch("mirfusion.matching.dtw.librosa.sequence.dtw") as backend:
            with self.assertRaisesRegex(ValueError, "max_cells"):
                DTWMatcher(DTWConfig(max_cells=5)).score(artifact([[1, 2, 3]]), artifact([[1, 2]]))
            backend.assert_not_called()

    def test_unrepresentable_cost_is_rejected_instead_of_returning_infinity(self) -> None:
        with self.assertRaises(ValueError):
            DTWMatcher().score(artifact([[1e308]]), artifact([[-1e308]]))


class MatchingCompatibilityTest(unittest.TestCase):
    def test_rejects_different_representations_and_versions(self) -> None:
        for matcher, values in ((CosineSimilarityMatcher(), [1, 2]), (DTWMatcher(), [[1, 2]])):
            query = artifact(values)
            for fields in ({"representation_name": "other"}, {"representation_version": "2"}):
                with self.subTest(matcher=matcher.name, fields=fields), self.assertRaises(ValueError):
                    matcher.score(query, replace(query, **fields))

    def test_recording_provenance_can_differ_but_extraction_settings_must_match(self) -> None:
        query = artifact([[1, 2]], metadata={"configuration": {
            "extractor": {"hop_length": 512}, "input_pcm_checksum": "q", "input_shape": [100, 1]}})
        candidate = artifact([[1, 2, 3]], "c", metadata={"configuration": {
            "extractor": {"hop_length": 512}, "input_pcm_checksum": "c", "input_shape": [200, 1]}})
        score = DTWMatcher().score(query, candidate)
        self.assertEqual(score.metadata["query_extractor_config_hash"], "hash-q")
        self.assertEqual(score.metadata["candidate_extractor_config_hash"], "hash-c")
        incompatible = replace(candidate, metadata={"configuration": {"extractor": {"hop_length": 256}}})
        with self.assertRaisesRegex(ValueError, "Configurações"):
            DTWMatcher().score(query, incompatible)

    def test_declared_axes_prevent_accidental_transpose(self) -> None:
        query = artifact([[1, 2]], metadata={"axes": ["coefficient", "frame"]})
        with self.assertRaisesRegex(ValueError, "time_axis"):
            DTWMatcher(DTWConfig(time_axis=0)).score(query, query)
        with self.assertRaisesRegex(ValueError, "eixos"):
            DTWMatcher().score(query, replace(query, metadata={"axes": ["frame", "coefficient"]}))

    def test_invalid_matcher_configuration(self) -> None:
        for factory, fields in (
            (CosineConfig, {"pooling": "flatten"}), (CosineConfig, {"time_axis": True}),
            (DTWConfig, {"time_axis": -1}), (DTWConfig, {"time_axis": 1.0}),
            (DTWConfig, {"normalization": "unknown"}), (DTWConfig, {"max_cells": 0}),
            (DTWConfig, {"max_cells": True}),
        ):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                factory(**fields)

    def test_registry_instantiates_matchers(self) -> None:
        for name, factory in MATCHER_REGISTRY.items():
            matcher: Matcher = factory()
            self.assertEqual(matcher.name, name)
            self.assertEqual(matcher.version, "1.0.0")

    def test_extractors_feed_matchers_without_special_cases(self) -> None:
        samples = np.sin(2 * np.pi * 440 * np.arange(65536) / 16000).reshape(-1, 1)
        audio = AudioArtifact("q", samples, 16000, Path("q.wav"), "q-checksum")
        candidate = replace(audio, track_id="c", samples=samples[:49152], checksum="c-checksum")
        for extractor in (MFCCExtractor(), ChromaExtractor()):
            q, c = extractor.extract(audio), extractor.extract(candidate)
            before = q.values.copy()
            for matcher in (DTWMatcher(), CosineSimilarityMatcher(CosineConfig(pooling="mean"))):
                score = matcher.score(q, c)
                self.assertTrue(np.isfinite(score.raw_score))
                self.assertEqual(score.representation, extractor.name)
                self.assertEqual((score.query_id, score.candidate_id), ("q", "c"))
                json.dumps(score.metadata, allow_nan=False)
            np.testing.assert_array_equal(q.values, before)
