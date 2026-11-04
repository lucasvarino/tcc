from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest

import numpy as np

from mirfusion.domain.models import RepresentationArtifact, Track
from mirfusion.matching import DTWMatcher
from mirfusion.preprocessing import CanonicalPreprocessingConfig
from mirfusion.representations import MFCCConfig
from scripts.diagnose_mfcc import checksum, cosine_matrix, load_features, per_recording_zscore, summarize, temporal_blocks


class ExplicitMatcherChoiceTest(unittest.TestCase):
    def test_score_cli_requires_matcher_before_accessing_dataset(self):
        script = Path(__file__).resolve().parents[1] / "scripts" / "generate_scores.py"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "scores.parquet"
            result = subprocess.run([sys.executable, str(script), "--experiment-id", "test",
                                     "--output", str(output), "--dataset-root", str(Path(directory) / "missing")],
                                    capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("--matcher", result.stderr)
            self.assertIn("required", result.stderr)
            self.assertNotIn("Traceback", result.stderr)
            self.assertFalse(output.exists())


class DiagnosticMetricsTest(unittest.TestCase):
    def test_scores_use_descending_order_diagonal_truth_and_id_ties(self):
        result = summarize(np.array([[0.5, 0.5], [0.1, 0.9]]), ("z", "a"))
        self.assertEqual(result["relevant_ranks"], [2, 1])
        self.assertEqual(result["top1_count"], 1)
        self.assertEqual(result["mrr"], 0.75)
        with self.assertRaises(ValueError):
            summarize(np.array([[np.nan]]), ("a",))

    def test_cosine_independent_known_angles_and_zero_rejection(self):
        vectors = np.array([[1., 0.], [0., 1.], [-1., 0.]])
        np.testing.assert_allclose(cosine_matrix(vectors, vectors), [[1, 0, -1], [0, 1, 0], [-1, 0, 1]])
        with self.assertRaises(ValueError):
            cosine_matrix(np.zeros((1, 2)), vectors)


class TemporalControlsTest(unittest.TestCase):
    def test_blocks_cover_all_frames_including_uneven_remainder(self):
        values = np.arange(10, dtype=float)[None, :]
        blocks = temporal_blocks(values, 3)
        np.testing.assert_allclose(blocks, [[1., 4., 7.5]])
        self.assertAlmostEqual(float(np.average(blocks[0], weights=[3, 3, 4])), float(values.mean()))
        for count in (0, 1, 11, True):
            with self.subTest(count=count), self.assertRaises(ValueError):
                temporal_blocks(values, count)

    def test_normalization_is_within_recording_and_handles_constant_coefficients(self):
        a = np.array([[2., 4., 7.], [3., 3., 3.]])
        result = per_recording_zscore(a)
        np.testing.assert_allclose(result[0].mean(), 0, atol=1e-15)
        self.assertAlmostEqual(result[0].std(), 1)
        np.testing.assert_array_equal(result[1], 0)
        np.testing.assert_allclose(per_recording_zscore(a * 3 + 7), result, atol=1e-15)

    def test_temporal_permutation_is_invisible_to_means_but_visible_to_dtw(self):
        sequence = np.array([[1., 2., 4., 8.], [2., 2., 4., 6.]])
        reversed_sequence = sequence[:, ::-1]
        means = np.stack([sequence.mean(axis=1), reversed_sequence.mean(axis=1)])
        self.assertAlmostEqual(cosine_matrix(means[:1], means[1:])[0, 0], 1)
        query = RepresentationArtifact("query", "feature", "1", sequence, "config", "audio")
        candidate = RepresentationArtifact("candidate", "feature", "1", reversed_sequence, "config", "other")
        self.assertEqual(DTWMatcher().score(query, query).raw_score, 0)
        self.assertGreater(DTWMatcher().score(query, candidate).raw_score, 0)
        original = per_recording_zscore(sequence)
        permuted = original[:, np.random.default_rng(42).permutation(4)]
        np.testing.assert_allclose(np.sort(original, axis=1), np.sort(permuted, axis=1))


class DiagnosticFeatureIntegrityTest(unittest.TestCase):
    def make_fixture(self, root):
        audio = root / "audio.mp3"
        audio.write_bytes(b"synthetic audio identity only")
        track = Track("track", audio, "work")
        path = root / "feature.npz"
        np.savez(path, values=np.ones((20, 4)), track_id="track", representation_name="mfcc",
                 representation_version="1.0.0", extractor_config_hash="config", audio_checksum=checksum(audio),
                 metadata=json.dumps({"axes": ["coefficient", "frame"], "configuration": {
                     "extractor": asdict(MFCCConfig()),
                     "canonical_preprocessing": asdict(CanonicalPreprocessingConfig())}}))
        row = {"track_id": "track", "work_id": "work", "audio_checksum": checksum(audio),
               "feature_path": path.name, "feature_sha256": checksum(path)}
        (root / "tracks.jsonl").write_text(json.dumps(row) + "\n")
        return track, path, row

    def test_load_checks_both_audio_and_feature_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            track, path, _ = self.make_fixture(root)
            features, audit = load_features(root, [track])
            self.assertEqual(features["track"].values.shape, (20, 4))
            self.assertEqual(audit[0]["feature_sha256"], checksum(path))
            path.write_bytes(b"corrupt feature")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_features(root, [track])

    def test_rejects_changed_audio_duplicate_track_records_and_wrong_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            track, _, row = self.make_fixture(root)
            track.path.write_bytes(b"changed input")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_features(root, [track])
            track, _, row = self.make_fixture(root)
            manifest = root / "tracks.jsonl"
            manifest.write_text((json.dumps(row) + "\n") * 2)
            with self.assertRaises(ValueError):
                load_features(root, [track])
            row["work_id"] = "wrong"
            manifest.write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "Obra"):
                load_features(root, [track])


if __name__ == "__main__":
    unittest.main()
