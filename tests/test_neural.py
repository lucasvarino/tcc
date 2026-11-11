"""Contratos neurais testados sem download, PyTorch ou arquivos de áudio grandes."""

from dataclasses import replace
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from mirfusion.domain.models import AudioArtifact, RepresentationArtifact
from mirfusion.matching.euclidean import SquaredEuclideanConfig, SquaredEuclideanMatcher
from mirfusion.representations.neural import MOVEConfig, NeuralEmbeddingExtractor
from mirfusion.representations.neural.assets import ASSETS, verify_assets
from mirfusion.representations.neural.move import prepare_move_input


class FakeBackend:
    provenance = {"model": "fixture", "weights_sha256": "a" * 64, "frozen": True}

    def encode(self, audio):
        return np.array([audio.samples.mean(), audio.samples.std(), 1.], dtype=np.float32)


class NeuralTest(unittest.TestCase):
    def audio(self):
        return AudioArtifact("a", np.arange(100, dtype=np.float32)[:, None] / 100, 16000, Path("a.wav"), "sha")

    def test_extractor_preserves_identity_and_model_provenance(self):
        extractor = NeuralEmbeddingExtractor(backend=FakeBackend())
        audio = self.audio()
        artifact = extractor.extract(audio)
        self.assertEqual(artifact.values.shape, (3,))
        self.assertEqual((artifact.track_id, artifact.audio_checksum), (audio.track_id, audio.checksum))
        self.assertEqual(artifact.metadata["axes"], ["embedding"])
        self.assertTrue(artifact.metadata["frozen"])
        self.assertFalse(artifact.values.flags.writeable)
        self.assertEqual(artifact.extractor_config_hash, extractor.extract(audio).extractor_config_hash)
        self.assertNotEqual(artifact.extractor_config_hash,
                            extractor.extract(replace(audio, sample_rate=22050)).extractor_config_hash)
        changed = FakeBackend()
        changed.provenance = {**changed.provenance, "weights_sha256": "b" * 64}
        self.assertNotEqual(artifact.extractor_config_hash,
                            NeuralEmbeddingExtractor(backend=changed).extract(audio).extractor_config_hash)

    def test_invalid_backend_outputs_are_rejected(self):
        backend = FakeBackend()
        for values in (np.ones((12, 4)), np.array([]), np.array([np.nan]), np.array([np.inf])):
            backend.encode = lambda audio, values=values: values
            with self.subTest(values=values), self.assertRaises(ValueError):
                NeuralEmbeddingExtractor(backend=backend).extract(self.audio())

    def test_transposition_layout_and_explicit_short_audio_policy(self):
        pitch = np.tile(np.arange(12, dtype=np.float32) / 12, (320, 1))
        data = prepare_move_input(pitch)
        self.assertEqual(data.shape, (1, 1, 23, 320))
        np.testing.assert_array_equal(data[0, 0, :12], pitch.T)
        np.testing.assert_array_equal(data[0, 0, 12:], pitch.T[:11])
        with self.assertRaisesRegex(ValueError, "320 frames"):
            prepare_move_input(pitch[:10])
        padded = prepare_move_input(pitch[:10], "zero_pad")
        np.testing.assert_array_equal(padded[:, :, :, :10], data[:, :, :, :10])
        self.assertTrue(np.all(padded[:, :, :, 10:] == 0))
        for bad in (np.ones((320, 13)), np.full((320, 12), np.nan), np.full((320, 12), 1.1)):
            with self.assertRaises(ValueError):
                prepare_move_input(bad)

    def test_config_and_resource_validation(self):
        for params in ({"device": "cuda"}, {"short_audio": "repeat"}, {"model_dir": ""}):
            with self.assertRaises(ValueError):
                MOVEConfig(**params)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(MOVEConfig("weights").resolve(root).model_dir, str((root / "weights").resolve()))
            with self.assertRaisesRegex(ValueError, "ausente"):
                verify_assets(root)
            for name in ASSETS:
                (root / name).write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                verify_assets(root)

    def test_distance_matches_move_formula_and_keeps_direction(self):
        def artifact(track, values):
            return RepresentationArtifact(track, "neural", "1", np.array(values), "config", track)
        q, c = artifact("q", [1., 2., 3.]), artifact("c", [4., 6., 3.])
        score = SquaredEuclideanMatcher().score(q, c)
        self.assertAlmostEqual(score.raw_score, 25 / 3)
        self.assertFalse(score.higher_is_better)
        self.assertEqual(SquaredEuclideanMatcher().score(q, q).raw_score, 0)
        raw = SquaredEuclideanMatcher(SquaredEuclideanConfig(False)).score(q, c)
        self.assertEqual(raw.raw_score, 25)
        with self.assertRaises(ValueError):
            SquaredEuclideanMatcher().score(q, artifact("bad", [[1., 2., 3.]]))

    def test_traditional_registry_does_not_import_optional_dependencies(self):
        code = "import mirfusion.representations.registry; import sys; assert 'torch' not in sys.modules; assert 'h5py' not in sys.modules"
        subprocess.run([sys.executable, "-c", code], check=True, capture_output=True)


if __name__ == "__main__":
    unittest.main()
