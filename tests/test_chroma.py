from dataclasses import replace
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np

from mirfusion.domain.models import AudioArtifact
from mirfusion.domain.protocols import RepresentationExtractor
from mirfusion.preprocessing import CanonicalPreprocessingConfig
from mirfusion.representations import ChromaConfig, ChromaExtractor


def audio_artifact(frequency: float = 440, sample_rate: int = 16000) -> AudioArtifact:
    time = np.arange(sample_rate * 4 + 2048) / sample_rate
    samples = (0.2 * np.sin(2 * np.pi * frequency * time)).reshape(-1, 1)
    return AudioArtifact("tone", samples, sample_rate, Path("tone.wav"), "source-checksum")


class ChromaConfigTest(unittest.TestCase):
    def test_rejects_invalid_configuration(self) -> None:
        for fields in (
            {"hop_length": 0}, {"hop_length": True}, {"hop_length": 1.5},
            {"n_octaves": 0}, {"n_octaves": False}, {"bins_per_octave": 13},
            {"bins_per_octave": 0}, {"bins_per_octave": 12.0},
            {"fmin": 0}, {"fmin": -1}, {"fmin": float("inf")},
            {"fmin": True}, {"tuning": None}, {"tuning": float("nan")},
            {"threshold": -1}, {"threshold": float("inf")}, {"norm": "unknown"},
        ):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                ChromaConfig(**fields)


class ChromaExtractorTest(unittest.TestCase):
    def test_pitch_class_and_octave_equivalence(self) -> None:
        extractor = ChromaExtractor()
        # Médias somente no interior para excluir transientes de padding CQT.
        for frequency, expected_class in ((440, 9), (880, 9), (261.625565, 0), (466.163762, 10)):
            with self.subTest(frequency=frequency):
                values = extractor.extract(audio_artifact(frequency)).values
                self.assertEqual(values.shape, (12, 130))
                self.assertEqual(int(np.argmax(values[:, 8:-8].mean(axis=1))), expected_class)
                self.assertTrue(np.isfinite(values).all())
                self.assertGreaterEqual(float(values.min()), 0)
                np.testing.assert_allclose(values.max(axis=0), 1, atol=1e-12)

    def test_silence_produces_finite_zeros(self) -> None:
        audio = audio_artifact(0)
        values = ChromaExtractor().extract(audio).values
        np.testing.assert_array_equal(values, np.zeros((12, 130)))

    def test_frame_normalization_and_threshold(self) -> None:
        audio = audio_artifact()
        for norm, order in (("l1", 1), ("l2", 2)):
            with self.subTest(norm=norm):
                values = ChromaExtractor(ChromaConfig(norm=norm)).extract(audio).values
                np.testing.assert_allclose(np.linalg.norm(values, ord=order, axis=0), 1, atol=1e-12)
        raw = ChromaExtractor(ChromaConfig(norm=None)).extract(audio).values
        self.assertGreater(float(raw.max()), 1)
        zeros = ChromaExtractor(ChromaConfig(threshold=float(raw.max()) + 1)).extract(audio).values
        np.testing.assert_array_equal(zeros, np.zeros_like(raw))

    def test_composes_mono_and_preserves_input(self) -> None:
        mono = audio_artifact()
        samples = np.concatenate((mono.samples, mono.samples * 0.5), axis=1)
        stereo = replace(mono, samples=samples)
        preprocessing = CanonicalPreprocessingConfig(normalize_amplitude=True)
        artifact = ChromaExtractor(preprocessing_config=preprocessing).extract(stereo)
        np.testing.assert_array_equal(stereo.samples, samples)
        np.testing.assert_allclose(artifact.values.max(axis=0), 1, atol=1e-12)
        # Normalização por pico mantém o mesmo perfil tonal do sinal mono.
        np.testing.assert_allclose(artifact.values[:, 8:-8], ChromaExtractor().extract(mono).values[:, 8:-8],
                                   rtol=1e-5, atol=1e-6)
        with self.assertRaisesRegex(ValueError, "mono"):
            ChromaExtractor(preprocessing_config=CanonicalPreprocessingConfig(mono=False)).extract(stereo)

    def test_provenance_contract_and_immutable_values(self) -> None:
        audio = audio_artifact()
        extractor: RepresentationExtractor = ChromaExtractor()
        artifact = extractor.extract(audio)
        self.assertEqual(artifact.track_id, audio.track_id)
        self.assertEqual(artifact.audio_checksum, audio.checksum)
        self.assertEqual(artifact.representation_name, "chroma_cqt")
        self.assertEqual(artifact.representation_version, extractor.version)
        self.assertEqual(artifact.metadata["axes"], ["pitch_class", "frame"])
        self.assertEqual(artifact.metadata["pitch_classes"][9], "A")
        self.assertEqual(artifact.metadata["sample_rate"], 16000)
        self.assertEqual(artifact.metadata["hop_seconds"], 0.032)
        self.assertFalse(artifact.metadata["resampled"])
        self.assertEqual(artifact.metadata["configuration"]["librosa_version"], "0.11.0")
        serialized = json.dumps(artifact.metadata["configuration"], sort_keys=True, separators=(",", ":"))
        self.assertEqual(artifact.extractor_config_hash, hashlib.sha256(serialized.encode()).hexdigest())
        json.dumps(artifact.metadata, allow_nan=False)
        with self.assertRaises(ValueError):
            artifact.values[0, 0] = 0

    def test_hash_distinguishes_parameters_preprocessing_rate_and_pcm(self) -> None:
        audio = audio_artifact()
        base = ChromaExtractor().extract(audio)
        self.assertEqual(base.extractor_config_hash, ChromaExtractor().extract(audio).extractor_config_hash)
        variations = (
            ChromaExtractor(ChromaConfig(hop_length=256)).extract(audio),
            ChromaExtractor(ChromaConfig(tuning=0.25)).extract(audio),
            ChromaExtractor(preprocessing_config=CanonicalPreprocessingConfig(normalize_amplitude=True)).extract(audio),
            ChromaExtractor().extract(replace(audio, sample_rate=22050)),
            ChromaExtractor().extract(replace(audio, samples=audio.samples * 0.5)),
        )
        for artifact in variations:
            self.assertNotEqual(base.extractor_config_hash, artifact.extractor_config_hash)

    def test_native_22050_rate_and_custom_resolution(self) -> None:
        audio = audio_artifact(sample_rate=22050)
        artifact = ChromaExtractor(ChromaConfig(bins_per_octave=12, n_octaves=6)).extract(audio)
        self.assertEqual(artifact.values.shape, (12, 177))
        self.assertEqual(artifact.metadata["sample_rate"], 22050)
        self.assertEqual(int(np.argmax(artifact.values[:, 8:-8].mean(axis=1))), 9)

    def test_rejects_frequency_range_above_nyquist(self) -> None:
        with self.assertRaises(ValueError):
            ChromaExtractor(ChromaConfig(n_octaves=10)).extract(audio_artifact())


if __name__ == "__main__":
    unittest.main()
