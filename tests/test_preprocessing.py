from pathlib import Path
import unittest

import numpy as np

from mirfusion.domain.models import AudioArtifact
from mirfusion.preprocessing import CanonicalPreprocessingConfig, CanonicalPreprocessor


class CanonicalPreprocessorTest(unittest.TestCase):
    def audio(self, samples: list) -> AudioArtifact:
        return AudioArtifact("track", np.array(samples), 16000, Path("audio.wav"), "source_hash")

    def test_mono_averages_channels_and_preserves_source(self) -> None:
        audio = self.audio([[0.2, 0.6], [-0.4, 0.2]])
        result = CanonicalPreprocessor().process(audio)
        np.testing.assert_allclose(result.samples, [[0.4], [-0.1]], atol=1e-7)
        self.assertEqual(result.samples.shape, (2, 1))
        self.assertEqual(result.samples.dtype, np.float32)
        self.assertEqual(result.sample_rate, audio.sample_rate)
        self.assertEqual(result.duration_seconds, audio.duration_seconds)
        self.assertEqual(result.track_id, audio.track_id)
        self.assertEqual(result.source_path, audio.source_path)
        self.assertEqual(result.checksum, audio.checksum)
        np.testing.assert_allclose(audio.samples, [[0.2, 0.6], [-0.4, 0.2]])

    def test_disabled_steps_preserve_channels_and_amplitude(self) -> None:
        audio = self.audio([[0.2, -0.8], [0.4, 0.6]])
        result = CanonicalPreprocessor(CanonicalPreprocessingConfig(mono=False)).process(audio)
        np.testing.assert_array_equal(result.samples, audio.samples)
        self.assertFalse(np.shares_memory(result.samples, audio.samples))

    def test_normalization_uses_one_peak_for_all_channels(self) -> None:
        audio = self.audio([[0.2, -0.8], [0.4, 0.6]])
        config = CanonicalPreprocessingConfig(mono=False, normalize_amplitude=True)
        result = CanonicalPreprocessor(config).process(audio)
        np.testing.assert_allclose(result.samples, [[0.25, -1], [0.5, 0.75]])

    def test_mono_precedes_normalization(self) -> None:
        audio = self.audio([[0.2, 0.6], [-0.4, 0.2]])
        config = CanonicalPreprocessingConfig(normalize_amplitude=True)
        result = CanonicalPreprocessor(config).process(audio)
        np.testing.assert_allclose(result.samples, [[1], [-0.25]], atol=1e-7)

    def test_silence_and_opposite_phase_remain_finite(self) -> None:
        config = CanonicalPreprocessingConfig(normalize_amplitude=True)
        for samples in ([[0, 0], [0, 0]], [[1, -1], [-0.5, 0.5]]):
            with self.subTest(samples=samples):
                result = CanonicalPreprocessor(config).process(self.audio(samples))
                np.testing.assert_array_equal(result.samples, np.zeros((2, 1)))

    def test_mono_input_keeps_frame_channel_shape(self) -> None:
        result = CanonicalPreprocessor().process(self.audio([[0.2], [-0.4]]))
        np.testing.assert_allclose(result.samples, [[0.2], [-0.4]])

    def test_config_rejects_non_boolean_flags(self) -> None:
        for kwargs in ({"mono": "false"}, {"normalize_amplitude": 1}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    CanonicalPreprocessingConfig(**kwargs)


if __name__ == "__main__":
    unittest.main()
